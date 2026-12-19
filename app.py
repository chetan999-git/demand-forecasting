"""Demand Forecasting Studio (Streamlit dashboard). Run: streamlit run app.py"""
import calendar
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_processing import ROOT
from src.inventory import plan
from src.insights import recent_change, seasonality

st.set_page_config(page_title="Demand Forecasting Studio", page_icon="📈", layout="wide")

# ---------- look and feel ----------
PURPLE, BLUE, TEAL, AMBER, PINK = "#6D28D9", "#2563EB", "#0EA5A4", "#F59E0B", "#EC4899"
LAV, INK, GREY, GRID = "#C4B5FD", "#1F1B2E", "#6B6580", "#ECE8FA"
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [PURPLE, BLUE, TEAL, AMBER, PINK]

st.markdown("""
<style>
.stApp {background: linear-gradient(180deg,#F3F0FF 0%,#FBFAFF 320px,#FFFFFF 100%);}
.block-container {padding-top: 1.2rem; max-width: 1280px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {background: radial-gradient(circle at 92% 20%, rgba(255,255,255,.22), transparent 38%),
       linear-gradient(120deg,#6D28D9,#4F46E5 55%,#2563EB);
       border-radius: 24px; padding: 28px 34px; color: #fff; margin-bottom: 16px;
       box-shadow: 0 10px 30px rgba(79,70,229,.28);}
.hero h1 {color:#fff; font-size: 2rem; margin:0; padding:0; font-weight:800;}
.hero p {margin:6px 0 0 0; opacity:.9; font-size: 1rem;}
.hero .pill {display:inline-block; background:rgba(255,255,255,.18); border-radius:999px;
       padding:4px 12px; font-size:.8rem; margin-top:12px;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 18px; background:#fff;
       border: 1px solid #ECE8FA; box-shadow: 0 2px 10px rgba(60,30,120,.06);}
div[role="tablist"] {gap: 8px; flex-wrap: wrap; border-bottom: none !important;}
button[data-baseweb="tab"], div[data-testid="stTab"] {background:#fff; border:1px solid #E4DDF5 !important;
       border-radius:999px !important; padding: 8px 18px; height:auto;}
button[data-baseweb="tab"] p, div[data-testid="stTab"] p {font-weight:600; color:#4B4563; font-size:.95rem;}
button[data-baseweb="tab"][aria-selected="true"], div[data-testid="stTab"][aria-selected="true"] {
       background: linear-gradient(120deg,#6D28D9,#4F46E5) !important; border-color: transparent !important;}
button[data-baseweb="tab"][aria-selected="true"] p, div[data-testid="stTab"][aria-selected="true"] p {color:#fff;}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"],
div[data-testid="stTabsHighlight"], div[data-testid="stTabsBorder"] {display:none !important;}
.kpi {background:#fff; border:1px solid #ECE8FA; border-radius:18px; padding:16px 18px;
      box-shadow:0 2px 10px rgba(60,30,120,.06); min-height:150px;}
.kpi .badge {width:44px; height:44px; border-radius:13px; display:flex; align-items:center;
      justify-content:center; font-size:22px; margin-bottom:10px;}
.kpi .label {color:#6B6580; font-size:.85rem; font-weight:500;}
.kpi .value {color:#1F1B2E; font-size:1.8rem; font-weight:800; line-height:1.2;}
.chip {display:inline-block; margin-top:6px; padding:3px 10px; border-radius:999px;
      font-size:.78rem; font-weight:600;}
.chip.up {background:#DCFCE7; color:#15803D;} .chip.down {background:#FEE2E2; color:#B91C1C;}
.chip.flat {background:#EEEAF8; color:#4B4563;}
.ctitle {font-size:1.05rem; font-weight:700; color:#1F1B2E;}
.chint {font-size:.85rem; color:#6B6580; margin-bottom:4px;}
.insight {background: linear-gradient(120deg,#F3EEFF,#EAF1FF); border:1px solid #DDD3FA;
      border-radius:16px; padding:14px 18px; margin:14px 0; color:#1F1B2E; font-size:1.02rem;}
.rec {display:flex; gap:14px; align-items:flex-start;}
.rec .ic {font-size:26px;}
.rec .tt {font-weight:700; font-size:1.02rem;} .rec .tx {color:#4B4563; font-size:.93rem;}
.stDownloadButton button {border-radius:999px;}
</style>
""", unsafe_allow_html=True)

DB = ROOT / "outputs" / "demand.db"
if not DB.exists():
    st.error("No results yet. Run:  python train.py")
    st.stop()


@st.cache_data
def read(table, version):
    with sqlite3.connect(DB) as con:
        df = pd.read_sql(f"SELECT * FROM {table}", con)
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"])
    return df


version = DB.stat().st_mtime
sales, metrics, backtest, forecast = [read(t, version) for t in
                                      ["sales", "metrics", "backtest", "forecast"]]
low, high = sales["date"].min().date(), sales["date"].max().date()

# ---------- header and filters ----------
st.markdown(f"""
<div class="hero"><h1>📈 Demand Forecasting Studio</h1>
<p>See what is selling, what will sell next, and how much stock to keep.</p>
<span class="pill">Data: {low} to {high} &nbsp;•&nbsp; Forecasts start the day after the data ends, not today</span></div>
""", unsafe_allow_html=True)

with st.container(border=True):
    f1, f2, f3 = st.columns([1, 2, 3])
    store = f1.selectbox("🏬 Store", sorted(forecast["store_nbr"].unique()))
    families = sorted(forecast.loc[forecast["store_nbr"] == store, "family"].unique())
    family = f2.selectbox("🛍️ Product family", families)
    picked = f3.date_input("🗓️ History dates", (low, high), low, high)
start, end = picked if len(picked) == 2 else (low, high)

full = sales[(sales["store_nbr"] == store) & sales["family"].isin(families)]
view = full[full["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
one = view[view["family"] == family]
best = metrics[(metrics["store_nbr"] == store) & (metrics["best"] == 1)]
if view.empty or one.empty:
    st.warning("No data in the chosen dates. Please widen the date range.")
    st.stop()


# ---------- helpers ----------
def mine(df, name=None):
    return df[(df["store_nbr"] == store) & (df["family"] == (name or family))]


def fmt(x):
    return "n/a" if pd.isna(x) else f"{x:,.0f}"


def chip_for(change, text="vs same period last year"):
    if pd.isna(change):
        return ("not enough history", "flat")
    direction = "up" if change > 5 else "down" if change < -5 else "flat"
    arrow = {"up": "▲", "down": "▼", "flat": "●"}[direction]
    return (f"{arrow} {change:+.0f}% {text}", direction)


TONES = {"purple": "linear-gradient(135deg,#EDE7FF,#DCD0FF)", "blue": "linear-gradient(135deg,#E3EEFF,#CFE0FF)",
         "teal": "linear-gradient(135deg,#DDF6F5,#BFEDEB)", "amber": "linear-gradient(135deg,#FFF1D6,#FFE2A8)"}


def kpi(col, icon, label, value, chip=None, tone="purple"):
    chip_html = f'<span class="chip {chip[1]}">{chip[0]}</span>' if chip else ""
    col.markdown(f'<div class="kpi"><div class="badge" style="background:{TONES[tone]}">{icon}</div>'
                 f'<div class="label">{label}</div><div class="value">{value}</div>{chip_html}</div>',
                 unsafe_allow_html=True)


def style(fig, height=360, unified=True):
    fig.update_layout(height=height, margin=dict(t=10, b=10, l=10, r=10), title=None,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK), legend=dict(orientation="h", y=1.12, x=0),
                      hovermode="x unified" if unified else "closest")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def timeline(fig):
    """Adds quick-range buttons and a drag slider under a time chart."""
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.07), rangeselector=dict(
        buttons=[dict(count=1, label="1M", step="month", stepmode="backward"),
                 dict(count=3, label="3M", step="month", stepmode="backward"),
                 dict(count=6, label="6M", step="month", stepmode="backward"),
                 dict(count=1, label="1Y", step="year", stepmode="backward"),
                 dict(step="all", label="All")]))
    return fig


def panel(fig, title, hint, height=360, unified=True):
    with st.container(border=True):
        st.markdown(f'<div class="ctitle">{title}</div><div class="chint">{hint}</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(style(fig, height, unified), config=CONFIG)


def highlight_bar(labels, values, hover="%{x}: %{y:,.0f}"):
    top = max(values)
    return go.Figure(go.Bar(x=labels, y=values, hovertemplate=hover + "<extra></extra>",
                            marker=dict(color=[PURPLE if v == top else LAV for v in values],
                                        cornerradius=8)))


def download(df, name, key):
    st.download_button("⬇️ Download CSV", df.to_csv(index=False), name, "text/csv", key=key)


def best_row(name=None):
    rows = mine(best, name)
    return rows.iloc[0] if len(rows) else None


def product_summary():
    rows = []
    for name, g in full.groupby("family"):
        swing, peak = seasonality(g)
        rows.append({"family": name,
                     "total_sales": view.loc[view["family"] == name, "sales"].sum(),
                     "yearly_change_%": recent_change(g),
                     "season_swing_%": swing,
                     "peak_month": calendar.month_name[peak]})
    return pd.DataFrame(rows).sort_values("total_sales", ascending=False)


summary = product_summary()
mine_change = recent_change(full[full["family"] == family])
fc = mine(forecast)

tabs = st.tabs(["🏠 Overview", "📊 Sales Analysis", "🔮 Forecast", "🛍️ Products",
                "📦 Inventory", "🎯 Model Accuracy", "💡 Recommendations"])

# ---------- 1. Overview ----------
with tabs[0]:
    daily = view.groupby("date", as_index=False)["sales"].sum()
    daily["avg28"] = daily["sales"].rolling(28, min_periods=1).mean()
    next30 = forecast[forecast["store_nbr"] == store].groupby("family").head(30)["forecast"].sum()
    c = st.columns(4)
    kpi(c[0], "🛒", "Total units sold", fmt(view["sales"].sum()), tone="purple")
    kpi(c[1], "📅", "Average per day", fmt(daily["sales"].mean()), tone="blue")
    kpi(c[2], "📈", f"{family.title()} trend", f"{mine_change:+.0f}%" if pd.notna(mine_change) else "n/a",
        chip_for(mine_change, "last 90 days vs last year"), tone="teal")
    kpi(c[3], "🔮", "Forecast, next 30 days", fmt(next30), tone="amber")
    f30 = fc.head(30)["forecast"].sum()
    direction = "up" if mine_change > 0 else "down"
    trend_text = (f"is <b>{direction} {abs(mine_change):.0f}%</b> compared with the same period last year"
                  if pd.notna(mine_change) else "has too little history for a yearly comparison")
    st.markdown(f'<div class="insight">💬 <b>In short:</b> demand for <b>{family.title()}</b> {trend_text}. '
                f'We expect about <b>{f30:,.0f} units</b> over the next 30 days.</div>', unsafe_allow_html=True)
    left, right = st.columns([2, 1])
    with left:
        fig = go.Figure()
        fig.add_scatter(x=daily["date"], y=daily["sales"], name="Daily sales",
                        line=dict(color=LAV, width=1))
        fig.add_scatter(x=daily["date"], y=daily["avg28"], name="28-day average",
                        line=dict(color=PURPLE, width=3))
        panel(timeline(fig), "Daily sales, all products in the store",
              "Light line = each day. Dark line = smoother 28-day average, so the real trend is easy to see. "
              "Use the buttons or drag the slider to zoom.", 420)
    with right:
        share = view.groupby("family", as_index=False)["sales"].sum()
        pie = px.pie(share, names="family", values="sales", hole=0.6)
        pie.update_traces(textinfo="percent", hovertemplate="%{label}: %{value:,.0f}<extra></extra>")
        panel(pie, "Share of demand", "Which products make up your sales.", 420, unified=False)

# ---------- 2. Sales analysis ----------
with tabs[1]:
    st.markdown(f"### {family.title()}")
    monthly = one.resample("MS", on="date")["sales"].sum().reset_index()
    weekly = one.resample("W", on="date")["sales"].sum().reset_index()
    m1, m2 = st.columns(2)
    with m1:
        fig = go.Figure(go.Scatter(x=monthly["date"], y=monthly["sales"], mode="lines+markers",
                                   line=dict(color=PURPLE, width=3), fill="tozeroy",
                                   fillcolor="rgba(109,40,217,.10)", name="Monthly"))
        panel(timeline(fig), "Monthly sales", "Rising line = growing demand. First and last months may be partial.")
    with m2:
        fig = go.Figure(go.Scatter(x=weekly["date"], y=weekly["sales"], line=dict(color=BLUE, width=2.5),
                                   name="Weekly"))
        panel(timeline(fig), "Weekly sales", "Weekly totals smooth out day-to-day noise.")
    w = one.assign(wd=one["date"].dt.dayofweek).groupby("wd")["sales"].mean()
    mth = one.assign(m=one["date"].dt.month).groupby("m")["sales"].mean()
    s1, s2 = st.columns(2)
    with s1:
        names = [calendar.day_name[i] for i in w.index]
        panel(highlight_bar(names, w.round(0).tolist()), "Busiest days of the week",
              f"Dark bar = busiest day (<b>{names[int(np.argmax(w.values))]}</b>). Use it to plan daily stock.",
              300, unified=False)
    with s2:
        names = [calendar.month_abbr[i] for i in mth.index]
        panel(highlight_bar(names, mth.round(0).tolist()), "Seasonality: average sales by month",
              f"Dark bar = strongest month (<b>{names[int(np.argmax(mth.values))]}</b>).", 300, unified=False)
    p1, p2 = st.columns(2)
    promo = one.assign(k=np.where(one["onpromotion"] > 0, "Promotion", "No promotion")).groupby("k")["sales"].mean()
    hol = one.assign(k=np.where(one["is_holiday"] == 1, "National holiday", "Normal day")).groupby("k")["sales"].mean()
    with p1:
        panel(highlight_bar(promo.index.tolist(), promo.round(0).tolist()), "Promotion vs no promotion",
              "Only an association. Promotions often run on busy days, so this does not prove they cause the lift.",
              300, unified=False)
    with p2:
        panel(highlight_bar(hol.index.tolist(), hol.round(0).tolist()), "Holiday vs normal day",
              "Average sales on national holidays compared with normal days.", 300, unified=False)
    stores = sales[sales["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    stores = stores.groupby("store_nbr", as_index=False)["sales"].sum()
    panel(highlight_bar("Store " + stores["store_nbr"].astype(str), stores["sales"].round(0).tolist()),
          "Sales by store", "Total sales per store in the data you loaded.", 260, unified=False)

# ---------- 3. Forecast ----------
with tabs[2]:
    days = st.radio("Forecast period", [7, 30, 90], index=1, horizontal=True,
                    format_func=lambda d: f"Next {d} days")
    f = fc.head(days)
    row = best_row()
    err = float(row["RMSE"]) if row is not None else 0.0
    past = mine(sales).tail(days)["sales"].sum()
    change = (f["forecast"].sum() / past - 1) * 100 if past > 0 else np.nan
    c = st.columns(3)
    kpi(c[0], "🔮", f"Expected demand, next {days} days", fmt(f["forecast"].sum()),
        chip_for(change, f"vs the last {days} days"), tone="purple")
    kpi(c[1], "📆", "Average per day", fmt(f["forecast"].mean()), tone="blue")
    kpi(c[2], "🤖", "Model used", f["model"].iloc[0], tone="teal")
    st.write("")
    hist = mine(sales).tail(180)
    fig = go.Figure()
    fig.add_scatter(x=hist["date"], y=hist["sales"], name="Actual sales", line=dict(color=GREY, width=2))
    fig.add_scatter(x=f["date"], y=(f["forecast"] + 1.65 * err), line=dict(width=0), showlegend=False,
                    hoverinfo="skip")
    fig.add_scatter(x=f["date"], y=(f["forecast"] - 1.65 * err).clip(lower=0), line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(109,40,217,.15)", name="Likely range (approx.)",
                    hoverinfo="skip")
    fig.add_scatter(x=f["date"], y=f["forecast"], name="Forecast", line=dict(color=PURPLE, width=3, dash="dash"))
    panel(timeline(fig), f"Last 180 days and the next {days} days",
          "Grey = what really sold. Purple dashed = what the model expects. The shaded band is a rough "
          "range based on the model's typical error.", 440)
    st.info("Assumes no promotions and that past patterns continue. Errors usually grow the further ahead we look.")
    download(f, "forecast.csv", "dl_forecast")

# ---------- 4. Products ----------
with tabs[3]:
    order = summary.sort_values("total_sales", ascending=False)
    cols = st.columns(len(order))
    for col, (_, r) in zip(cols, order.iterrows()):
        kpi(col, "🛍️", r["family"].title(), fmt(r["total_sales"]), chip_for(r["yearly_change_%"], "yoy"),
            tone="purple")
    st.write("")
    bar = highlight_bar(order["family"].str.title().tolist(), order["total_sales"].round(0).tolist())
    panel(bar, "Demand by product family", "Dark bar = highest-demand product. 'yoy' = last 90 days vs same period last year.",
          300, unified=False)
    with st.container(border=True):
        st.markdown('<div class="ctitle">⚖️ Compare two products side by side</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        pa = a.selectbox("Product A", families, index=0, key="cmp_a")
        pb = b.selectbox("Product B", families, index=min(1, len(families) - 1), key="cmp_b")
        wk = view[view["family"].isin([pa, pb])].groupby("family").resample("W", on="date")["sales"].sum()
        wk = wk.reset_index()
        fig = px.line(wk, x="date", y="sales", color="family")
        fig.update_traces(line=dict(width=2.5))
        st.plotly_chart(timeline(style(fig, 380)), config=CONFIG)
        for col, name in zip(st.columns(2), [pa, pb]):
            with col:
                srow = summary[summary["family"] == name].iloc[0]
                brow = best_row(name)
                st.markdown(f"**{name.title()}**")
                st.metric("Total units sold", fmt(srow["total_sales"]))
                st.metric("Change vs last year", f"{srow['yearly_change_%']:+.0f}%" if pd.notna(srow["yearly_change_%"]) else "n/a")
                st.metric("Peak month", srow["peak_month"])
                st.metric("Forecast, next 30 days", fmt(mine(forecast, name).head(30)["forecast"].sum()))
                if brow is not None:
                    st.metric("Typical forecast error (MAPE)", f"{brow['MAPE']:.1f}%")
    download(summary, "product_performance.csv", "dl_products")

# ---------- 5. Inventory ----------
with tabs[4]:
    st.warning("The dataset has no stock or supplier data. Stock and lead time below are assumptions you can change.")
    fvals = fc["forecast"].to_numpy()
    row = best_row()
    err = float(row["RMSE"]) if row is not None else 0.0
    i1, i2 = st.columns(2)
    stock = i1.number_input("Current stock (units)", 0.0, value=float(round(fvals[:5].sum())),
                            key=f"stock{store}{family}")
    lead = i2.slider("Supplier lead time (days)", 1, 30, 5)
    r = plan(fvals, err, stock, lead)
    daily_need = max(float(np.mean(fvals[:14])), 1e-9)
    cover = stock / daily_need
    c = st.columns(4)
    kpi(c[0], "🚚", "Demand during lead time", fmt(r["lead_demand"]), tone="blue")
    kpi(c[1], "🛡️", "Safety stock", fmt(r["safety_stock"]), tone="teal")
    kpi(c[2], "🔁", "Reorder point", fmt(r["reorder_point"]), tone="purple")
    kpi(c[3], "📦", "Suggested order", fmt(r["order_qty"]), tone="amber")
    st.write("")
    top = max(stock, r["reorder_point"]) * 1.4 + 1
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=stock, number=dict(valueformat=",.0f"),
        gauge=dict(axis=dict(range=[0, top]), bar=dict(color=PURPLE, thickness=0.28),
                   steps=[dict(range=[0, r["reorder_point"]], color="#FECACA"),
                          dict(range=[r["reorder_point"], top], color="#BBF7D0")],
                   threshold=dict(line=dict(color="#B91C1C", width=4), value=r["reorder_point"]))))
    g1, g2 = st.columns([1, 1])
    with g1:
        with st.container(border=True):
            st.markdown('<div class="ctitle">Stock level</div><div class="chint">Purple needle = your stock. '
                        'Red line = reorder point. Red zone means order now.</div>', unsafe_allow_html=True)
            gauge.update_layout(height=280, margin=dict(t=20, b=10, l=30, r=30), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(gauge, config=CONFIG)
    with g2:
        with st.container(border=True):
            st.markdown('<div class="ctitle">How long will stock last?</div>'
                        '<div class="chint">Compared with how long your supplier takes to deliver.</div>',
                        unsafe_allow_html=True)
            st.metric("Stock covers about", f"{cover:.1f} days")
            st.progress(float(min(cover / (2 * lead), 1.0)), text=f"Supplier lead time: {lead} days "
                        "(full bar = twice the lead time)")
            if r["low_stock"]:
                st.error("🚨 LOW STOCK: reorder now.")
            else:
                st.success("✅ Stock is above the reorder point.")
    download(pd.DataFrame([{"family": family, "stock": stock, "lead_time": lead, **r}]),
             "inventory.csv", "dl_inventory")

# ---------- 6. Model accuracy ----------
with tabs[5]:
    m = mine(metrics)[["model", "valid_RMSE", "MAE", "RMSE", "MAPE", "best"]]
    row = best_row()
    acc = 100 - float(row["MAPE"]) if row is not None and pd.notna(row["MAPE"]) else np.nan
    g1, g2 = st.columns([1, 2])
    with g1:
        with st.container(border=True):
            st.markdown('<div class="ctitle">Typical accuracy</div><div class="chint">100% minus the average '
                        '% error on 90 days the model never saw.</div>', unsafe_allow_html=True)
            gauge = go.Figure(go.Indicator(mode="gauge+number", value=0 if pd.isna(acc) else acc,
                                           number=dict(suffix="%", valueformat=".1f"),
                                           gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=PURPLE, thickness=0.3),
                                                      steps=[dict(range=[0, 70], color="#FECACA"),
                                                             dict(range=[70, 85], color="#FDE68A"),
                                                             dict(range=[85, 100], color="#BBF7D0")])))
            gauge.update_layout(height=260, margin=dict(t=20, b=10, l=30, r=30), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(gauge, config=CONFIG)
            st.caption(f"Winning model: **{row['model']}**" if row is not None else "")
    with g2:
        ordered = m.sort_values("RMSE", ascending=False)
        fig = go.Figure(go.Bar(y=ordered["model"], x=ordered["RMSE"], orientation="h",
                               marker=dict(color=[PURPLE if b else LAV for b in ordered["best"]], cornerradius=8),
                               hovertemplate="%{y}: %{x:,.1f}<extra></extra>"))
        panel(fig, "Model comparison (lower error is better)",
              "RMSE on the 90-day test period. Dark bar = the model chosen on the earlier validation period. "
              "Simple models are included so we can check the complex ones are worth it.", 260, unified=False)
    with st.container(border=True):
        st.markdown('<div class="ctitle">Full scores</div><div class="chint">MAE and RMSE are in units. '
                    'MAPE is a percentage and skips zero-sales days.</div>', unsafe_allow_html=True)
        st.dataframe(m.round(2), hide_index=True)
    model = st.selectbox("Model to plot", m.sort_values("best", ascending=False)["model"])
    bt = mine(backtest)
    bt = bt[bt["model"] == model]
    fig = go.Figure()
    fig.add_scatter(x=bt["date"], y=bt["actual"], name="Actual", line=dict(color=GREY, width=2.5))
    fig.add_scatter(x=bt["date"], y=bt["predicted"], name="Predicted", line=dict(color=PURPLE, width=3, dash="dot"))
    panel(timeline(fig), "Actual vs predicted (unseen test period)",
          "The closer the purple line follows the grey line, the better the model.", 400)
    download(m, "model_comparison.csv", "dl_models")

# ---------- 7. Recommendations ----------
with tabs[6]:
    st.markdown("Calculated automatically from your data (nothing here is typed in by hand).")
    lines = []
    for r in summary.to_dict("records"):
        change = r["yearly_change_%"]
        if pd.isna(change):
            icon, head, text = "❔", "Not enough history", "Not enough history to judge the trend."
        elif change > 5:
            icon, head = "📈", f"Demand up {change:.0f}%"
            text = "Review stock levels and supplier capacity."
        elif change < -5:
            icon, head = "📉", f"Demand down {abs(change):.0f}%"
            text = "Order carefully to avoid overstock and check the cause."
        else:
            icon, head = "➡️", f"Stable ({change:+.0f}%)"
            text = "Keep the current replenishment routine."
        if r["season_swing_%"] > 20:
            text += f" Seasonal: plan extra supply before {r['peak_month']}."
        lines.append({"family": r["family"], "recommendation": f"{head}. {text}"})
        with st.container(border=True):
            st.markdown(f'<div class="rec"><div class="ic">{icon}</div><div><div class="tt">'
                        f'{r["family"].title()} &nbsp;·&nbsp; {head}</div><div class="tx">{text}</div></div></div>',
                        unsafe_allow_html=True)
    download(pd.DataFrame(lines), "recommendations.csv", "dl_recs")
