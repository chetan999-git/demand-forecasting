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

# ---------- look and feel: dark "control room" theme, every colour set explicitly ----------
ACCENT, VIOLET, BLUE, GREEN, AMBER, PINK = "#22D3EE", "#8B5CF6", "#3B82F6", "#34D399", "#FBBF24", "#F472B6"
DIM, TEXT, MUTED, GRID = "#41508F", "#EAF0FF", "#A5B1DB", "rgba(148,163,255,0.13)"
PURPLE, LAV, INK, GREY = ACCENT, DIM, TEXT, MUTED      # names used by the charts below
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = [ACCENT, VIOLET, PINK, AMBER, GREEN, BLUE]

st.markdown("""
<style>
:root {color-scheme: dark;}
html, body, .stApp {background:#060914 !important; color:#EAF0FF;}
.stApp {background:
    radial-gradient(900px 500px at 8% -5%, rgba(139,92,246,.28), transparent 60%),
    radial-gradient(800px 500px at 95% 0%, rgba(34,211,238,.20), transparent 60%),
    radial-gradient(700px 600px at 50% 110%, rgba(59,130,246,.15), transparent 60%),
    linear-gradient(rgba(148,163,255,.045) 1px, transparent 1px) 0 0/44px 44px,
    linear-gradient(90deg, rgba(148,163,255,.045) 1px, transparent 1px) 0 0/44px 44px,
    #060914 !important;}
.block-container {max-width:100% !important; padding:1rem 2.2rem 3rem 2.2rem !important;}
header[data-testid="stHeader"] {background:transparent !important;}
footer, #MainMenu, [data-testid="stDecoration"] {display:none !important;}
::-webkit-scrollbar {width:10px;height:10px} ::-webkit-scrollbar-thumb {background:#2A3568;border-radius:9px}

/* ---- all normal text readable ---- */
.stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stCaptionContainer"] * {color:#EAF0FF;}
.stApp [data-testid="stWidgetLabel"] p {color:#A5B1DB !important; font-weight:600; letter-spacing:.3px;}
.stApp h3 {font-weight:800; letter-spacing:.2px;}

/* ---- hero ---- */
.hero {position:relative; overflow:hidden; border-radius:26px; padding:30px 38px; margin-bottom:16px;
       background: linear-gradient(120deg, rgba(139,92,246,.35), rgba(34,211,238,.18) 60%, rgba(59,130,246,.30)), #0C1330;
       border:1px solid rgba(160,175,255,.28); box-shadow:0 0 60px rgba(139,92,246,.25), inset 0 1px 0 rgba(255,255,255,.08);}
.hero:before {content:""; position:absolute; right:-80px; top:-120px; width:420px; height:420px; border-radius:50%;
       background: conic-gradient(from 0deg, rgba(34,211,238,.0), rgba(34,211,238,.45), rgba(139,92,246,.0), rgba(244,114,182,.35), rgba(34,211,238,.0));
       filter: blur(38px); animation: spin 14s linear infinite;}
@keyframes spin {to {transform: rotate(360deg);}}
@keyframes pulse {0%,100% {box-shadow:0 0 0 0 rgba(52,211,153,.7);} 70% {box-shadow:0 0 0 9px rgba(52,211,153,0);}}
.hero .live {display:inline-flex; align-items:center; gap:8px; font-size:.72rem; font-weight:700; letter-spacing:2px;
       color:#6EE7B7; background:rgba(16,185,129,.14); border:1px solid rgba(52,211,153,.4); border-radius:999px; padding:4px 12px;}
.hero .live i {width:8px; height:8px; border-radius:50%; background:#34D399; animation:pulse 1.8s infinite;}
.hero h1 {position:relative; font-size:2.5rem; font-weight:800; margin:12px 0 0 0; padding:0; letter-spacing:-.5px;
       background:linear-gradient(90deg,#FFFFFF,#A5F3FC 55%,#C4B5FD); -webkit-background-clip:text; background-clip:text;
       -webkit-text-fill-color:transparent;}
.hero p {position:relative; margin:6px 0 0 0; color:#C7D2FE !important; font-size:1.05rem;}
.hero .pills {position:relative; margin-top:14px; display:flex; gap:10px; flex-wrap:wrap;}
.hero .pill {background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.18); color:#E0E7FF !important;
       border-radius:999px; padding:5px 14px; font-size:.82rem;}

/* ---- glass panels ---- */
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:20px; background:rgba(14,20,48,.72) !important;
       border:1px solid rgba(140,155,255,.20) !important; box-shadow:0 8px 30px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.05);
       backdrop-filter: blur(6px);}
.ctitle {font-size:1.08rem; font-weight:700; color:#FFFFFF; letter-spacing:.2px;}
.chint {font-size:.86rem; color:#A5B1DB; margin-bottom:4px;}

/* ---- tabs ---- */
div[role="tablist"] {gap:8px; flex-wrap:wrap; border-bottom:none !important; padding:4px 0 6px 0;}
button[data-baseweb="tab"], div[data-testid="stTab"] {background:rgba(20,28,64,.85) !important; border:1px solid rgba(140,155,255,.25) !important;
       border-radius:999px !important; padding:9px 20px; height:auto; transition:all .2s;}
button[data-baseweb="tab"]:hover {border-color:#22D3EE !important; box-shadow:0 0 16px rgba(34,211,238,.25);}
button[data-baseweb="tab"] p, div[data-testid="stTab"] p {font-weight:600; color:#B8C4F0 !important; font-size:.95rem;}
button[data-baseweb="tab"][aria-selected="true"], div[data-testid="stTab"][aria-selected="true"] {
       background:linear-gradient(120deg,#7C3AED,#2563EB 60%,#0891B2) !important; border-color:transparent !important;
       box-shadow:0 0 24px rgba(99,102,241,.55);}
button[data-baseweb="tab"][aria-selected="true"] p, div[data-testid="stTab"][aria-selected="true"] p {color:#FFFFFF !important;}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"],
div[data-testid="stTabsHighlight"], div[data-testid="stTabsBorder"] {display:none !important;}

/* ---- KPI cards ---- */
.kpi {position:relative; background:linear-gradient(160deg, rgba(24,33,76,.92), rgba(12,18,44,.92)); border:1px solid rgba(140,155,255,.22);
      border-radius:20px; padding:18px 20px; min-height:160px; overflow:hidden; box-shadow:0 8px 28px rgba(0,0,0,.35);}
.kpi:before {content:""; position:absolute; left:0; right:0; top:0; height:3px;
      background:linear-gradient(90deg, var(--c1), var(--c2));}
.kpi:after {content:""; position:absolute; right:-40px; top:-40px; width:130px; height:130px; border-radius:50%;
      background:radial-gradient(circle, var(--c1), transparent 65%); opacity:.22;}
.kpi .badge {width:46px; height:46px; border-radius:14px; display:flex; align-items:center; justify-content:center;
      font-size:23px; margin-bottom:12px; border:1px solid rgba(255,255,255,.18);}
.kpi .label {color:#A5B1DB; font-size:.86rem; font-weight:600; letter-spacing:.3px;}
.kpi .value {color:#FFFFFF; font-size:2rem; font-weight:800; line-height:1.2; text-shadow:0 0 22px var(--c1);}
.chip {display:inline-block; margin-top:8px; padding:3px 11px; border-radius:999px; font-size:.78rem; font-weight:700;}
.chip.up {background:rgba(16,185,129,.18); color:#6EE7B7; border:1px solid rgba(52,211,153,.4);}
.chip.down {background:rgba(248,113,113,.16); color:#FCA5A5; border:1px solid rgba(248,113,113,.4);}
.chip.flat {background:rgba(148,163,184,.16); color:#CBD5E1; border:1px solid rgba(148,163,184,.35);}

/* ---- insight, recommendations, callouts ---- */
.insight {background:linear-gradient(120deg, rgba(139,92,246,.22), rgba(34,211,238,.14)); border:1px solid rgba(160,175,255,.32);
      border-radius:16px; padding:15px 20px; margin:16px 0; color:#EAF0FF; font-size:1.04rem;}
.insight b {color:#FFFFFF;}
.rec {display:flex; gap:16px; align-items:flex-start;}
.rec .ic {font-size:28px;}
.rec .tt {font-weight:700; font-size:1.05rem; color:#FFFFFF;} .rec .tx {color:#B8C4F0; font-size:.94rem;}
.callout {border-radius:14px; padding:13px 18px; margin:10px 0; font-size:1rem; font-weight:500;}
.callout.warn {background:rgba(245,158,11,.13); border:1px solid rgba(251,191,36,.45); color:#FDE68A;}
.callout.info {background:rgba(59,130,246,.14); border:1px solid rgba(96,165,250,.45); color:#BFDBFE;}
.callout.bad  {background:rgba(239,68,68,.16); border:1px solid rgba(248,113,113,.55); color:#FECACA;}
.callout.good {background:rgba(16,185,129,.15); border:1px solid rgba(52,211,153,.5); color:#A7F3D0;}

/* ---- inputs: dark boxes, light text ---- */
.stApp div[data-baseweb="select"] > div, .stApp div[data-baseweb="input"], .stApp div[data-baseweb="base-input"],
.stApp .stNumberInput input, .stApp .stDateInput input, .stApp .stDateInput div[data-baseweb="input"] {
      background:#111A3D !important; color:#EAF0FF !important; border-color:rgba(140,155,255,.35) !important; border-radius:12px !important;}
.stApp div[data-baseweb="select"] *, .stApp .stDateInput *, .stApp .stNumberInput * {color:#EAF0FF !important;}
.stApp div[data-baseweb="select"] svg, .stApp .stDateInput svg {fill:#A5B1DB !important;}
.stApp button[data-testid="stNumberInputStepDown"], .stApp button[data-testid="stNumberInputStepUp"] {background:#18224F !important;}
/* drop-down lists and the calendar open in a separate layer, so style them here too */
div[data-baseweb="popover"], div[data-baseweb="popover"] > div, div[data-baseweb="popover"] ul, div[data-baseweb="menu"],
div[data-baseweb="calendar"], div[data-baseweb="calendar"] * {background-color:#0E1535 !important; color:#EAF0FF !important;}
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] {background-color:#223072 !important;}
div[data-baseweb="calendar"] [aria-selected="true"], div[data-baseweb="calendar"] [aria-selected="true"] * {background-color:#7C3AED !important;}
div[data-baseweb="calendar"] button:hover {background-color:#223072 !important;}
.stApp [data-testid="stRadio"] label p {color:#EAF0FF !important; font-weight:600;}
.stApp [data-testid="stRadio"] label {background:rgba(20,28,64,.8); border:1px solid rgba(140,155,255,.28); border-radius:999px; padding:4px 14px;}
.stApp [data-testid="stSlider"] [data-testid="stTickBarMin"], .stApp [data-testid="stSlider"] [data-testid="stTickBarMax"],
.stApp [data-testid="stSliderThumbValue"] {color:#EAF0FF !important;}
.stApp [data-testid="stProgress"] p {color:#EAF0FF !important;}
.stApp [data-testid="stProgress"] > div > div {background:rgba(148,163,255,.2) !important;}
.stApp [data-testid="stProgress"] > div > div > div {background:linear-gradient(90deg,#22D3EE,#8B5CF6) !important;}

/* ---- metrics, tables, buttons ---- */
.stApp [data-testid="stMetric"] {background:rgba(20,28,64,.7); border:1px solid rgba(140,155,255,.2); border-radius:14px; padding:10px 14px; margin-bottom:8px;}
.stApp [data-testid="stMetricLabel"] * {color:#A5B1DB !important;}
.stApp [data-testid="stMetricValue"] * {color:#FFFFFF !important; font-weight:800;}
.stApp [data-testid="stTable"] table {background:transparent !important; color:#EAF0FF !important; width:100%;}
.stApp [data-testid="stTable"] th {background:#18224F !important; color:#22D3EE !important; border-color:rgba(140,155,255,.25) !important;}
.stApp [data-testid="stTable"] td {background:transparent !important; color:#EAF0FF !important; border-color:rgba(140,155,255,.18) !important;}
.stApp [data-testid="stTable"] tr:hover td {background:rgba(34,211,238,.07) !important;}
.stDownloadButton button {border-radius:999px; background:rgba(34,211,238,.10) !important; border:1px solid rgba(34,211,238,.55) !important;
      color:#A5F3FC !important; font-weight:700;}
.stDownloadButton button:hover {background:rgba(34,211,238,.22) !important; box-shadow:0 0 18px rgba(34,211,238,.4);}
.stDownloadButton button p {color:#A5F3FC !important;}
.foot {text-align:center; color:#7C89BE; font-size:.82rem; margin-top:28px;}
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
<div class="hero"><span class="live"><i></i>AI FORECAST ENGINE · ONLINE</span>
<h1>Demand Forecasting Studio</h1>
<p>See what is selling, what will sell next, and how much stock to keep.</p>
<div class="pills"><span class="pill">📅 Data: {low} to {high}</span>
<span class="pill">🔮 Forecast starts the day after the data ends</span>
<span class="pill">🧠 5 models compared · best one chosen automatically</span></div></div>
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
    callout("warn", "No data in the chosen dates. Please widen the date range.")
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


TONES = {"purple": ("rgba(139,92,246,.45)", "#8B5CF6", "#C084FC"), "blue": ("rgba(59,130,246,.45)", "#3B82F6", "#22D3EE"),
         "teal": ("rgba(52,211,153,.40)", "#10B981", "#22D3EE"), "amber": ("rgba(251,191,36,.40)", "#F59E0B", "#F472B6")}


def kpi(col, icon, label, value, chip=None, tone="purple"):
    chip_html = f'<span class="chip {chip[1]}">{chip[0]}</span>' if chip else ""
    bg, c1, c2 = TONES[tone]
    col.markdown(f'<div class="kpi" style="--c1:{c1};--c2:{c2}"><div class="badge" style="background:{bg}">{icon}</div>'
                 f'<div class="label">{label}</div><div class="value">{value}</div>{chip_html}</div>',
                 unsafe_allow_html=True)


def style(fig, height=360, unified=True):
    fig.update_layout(height=height, margin=dict(t=10, b=10, l=10, r=10), title=None,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=TEXT, size=13), legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TEXT)),
                      hovermode="x unified" if unified else "closest",
                      hoverlabel=dict(bgcolor="#0B1128", bordercolor=ACCENT, font=dict(color=TEXT)))
    fig.update_xaxes(showgrid=False, tickfont=dict(color=MUTED), linecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED), automargin=True)
    return fig


def timeline(fig):
    """Adds quick-range buttons and a drag slider under a time chart."""
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.07, bgcolor="#0E1535", bordercolor="#2A3568"),
                     rangeselector=dict(bgcolor="#18224F", activecolor="#7C3AED", bordercolor="#2A3568", borderwidth=1,
                                        font=dict(color=TEXT),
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
        st.plotly_chart(style(fig, height, unified), config=CONFIG, theme=None)


def highlight_bar(labels, values, hover="%{x}: %{y:,.0f}"):
    top = max(values)
    return go.Figure(go.Bar(x=labels, y=values, hovertemplate=hover + "<extra></extra>",
                            marker=dict(color=[ACCENT if v == top else DIM for v in values],
                                        cornerradius=8)))


def callout(kind, text):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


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
                        line=dict(color="rgba(165,177,219,.45)", width=1))
        fig.add_scatter(x=daily["date"], y=daily["avg28"], name="28-day average",
                        line=dict(color=ACCENT, width=3))
        panel(timeline(fig), "Daily sales, all products in the store",
              "Faint line = each day. Bright line = smoother 28-day average, so the real trend is easy to see. "
              "Use the buttons or drag the slider to zoom.", 420)
    with right:
        share = view.groupby("family", as_index=False)["sales"].sum()
        pie = px.pie(share, names="family", values="sales", hole=0.6,
                     color_discrete_sequence=[ACCENT, VIOLET, PINK, AMBER, GREEN, BLUE])
        pie.update_traces(textinfo="percent", textfont=dict(color="#FFFFFF", size=13), marker=dict(line=dict(color="#060914", width=2)), hovertemplate="%{label}: %{value:,.0f}<extra></extra>")
        panel(pie, "Share of demand", "Which products make up your sales.", 420, unified=False)

# ---------- 2. Sales analysis ----------
with tabs[1]:
    st.markdown(f"### {family.title()}")
    monthly = one.resample("MS", on="date")["sales"].sum().reset_index()
    weekly = one.resample("W", on="date")["sales"].sum().reset_index()
    m1, m2 = st.columns(2)
    with m1:
        fig = go.Figure(go.Scatter(x=monthly["date"], y=monthly["sales"], mode="lines+markers",
                                   line=dict(color=ACCENT, width=3), fill="tozeroy",
                                   fillcolor="rgba(34,211,238,.12)", name="Monthly"))
        panel(timeline(fig), "Monthly sales", "Rising line = growing demand. First and last months may be partial.")
    with m2:
        fig = go.Figure(go.Scatter(x=weekly["date"], y=weekly["sales"], line=dict(color=VIOLET, width=2.5),
                                   name="Weekly"))
        panel(timeline(fig), "Weekly sales", "Weekly totals smooth out day-to-day noise.")
    w = one.assign(wd=one["date"].dt.dayofweek).groupby("wd")["sales"].mean()
    mth = one.assign(m=one["date"].dt.month).groupby("m")["sales"].mean()
    s1, s2 = st.columns(2)
    with s1:
        names = [calendar.day_name[i] for i in w.index]
        panel(highlight_bar(names, w.round(0).tolist()), "Busiest days of the week",
              f"Bright bar = busiest day (<b>{names[int(np.argmax(w.values))]}</b>). Use it to plan daily stock.",
              300, unified=False)
    with s2:
        names = [calendar.month_abbr[i] for i in mth.index]
        panel(highlight_bar(names, mth.round(0).tolist()), "Seasonality: average sales by month",
              f"Bright bar = strongest month (<b>{names[int(np.argmax(mth.values))]}</b>).", 300, unified=False)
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
    fig.add_scatter(x=hist["date"], y=hist["sales"], name="Actual sales", line=dict(color=MUTED, width=2))
    fig.add_scatter(x=f["date"], y=(f["forecast"] + 1.65 * err), line=dict(width=0), showlegend=False,
                    hoverinfo="skip")
    fig.add_scatter(x=f["date"], y=(f["forecast"] - 1.65 * err).clip(lower=0), line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(139,92,246,.25)", name="Likely range (approx.)",
                    hoverinfo="skip")
    fig.add_scatter(x=f["date"], y=f["forecast"], name="Forecast", line=dict(color=ACCENT, width=3, dash="dash"))
    panel(timeline(fig), f"Last 180 days and the next {days} days",
          "Grey = what really sold. Cyan dashed = what the model expects. The shaded band is a rough "
          "range based on the model's typical error.", 440)
    callout("info", "Assumes no promotions and that past patterns continue. Errors usually grow the further ahead we look.")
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
    panel(bar, "Demand by product family", "Bright bar = highest-demand product. 'yoy' = last 90 days vs same period last year.",
          300, unified=False)
    with st.container(border=True):
        st.markdown('<div class="ctitle">⚖️ Compare two products side by side</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        pa = a.selectbox("Product A", families, index=0, key="cmp_a")
        pb = b.selectbox("Product B", families, index=min(1, len(families) - 1), key="cmp_b")
        wk = view[view["family"].isin([pa, pb])].groupby("family").resample("W", on="date")["sales"].sum()
        wk = wk.reset_index()
        fig = px.line(wk, x="date", y="sales", color="family",
                      color_discrete_sequence=[ACCENT, PINK, VIOLET, AMBER, GREEN])
        fig.update_traces(line=dict(width=2.5))
        fig.update_layout(legend_title_text="")
        fig.update_xaxes(title=None)
        fig.update_yaxes(title=None)
        st.plotly_chart(timeline(style(fig, 380)), config=CONFIG, theme=None)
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
    callout("warn", "The dataset has no stock or supplier data. Stock and lead time below are assumptions you can change.")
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
        gauge=dict(axis=dict(range=[0, top], tickcolor=MUTED, tickfont=dict(color=MUTED)), bar=dict(color=ACCENT, thickness=0.28), bgcolor="rgba(0,0,0,0)", borderwidth=0,
                   steps=[dict(range=[0, r["reorder_point"]], color="rgba(239,68,68,.40)"),
                          dict(range=[r["reorder_point"], top], color="rgba(16,185,129,.35)")],
                   threshold=dict(line=dict(color="#F87171", width=4), value=r["reorder_point"]))))
    g1, g2 = st.columns([1, 1])
    with g1:
        with st.container(border=True):
            st.markdown('<div class="ctitle">Stock level</div><div class="chint">Cyan bar = your stock. '
                        'Red line = reorder point. Red zone means order now.</div>', unsafe_allow_html=True)
            gauge.update_layout(height=280, margin=dict(t=20, b=10, l=50, r=50), paper_bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=14))
            st.plotly_chart(gauge, config=CONFIG, theme=None)
    with g2:
        with st.container(border=True):
            st.markdown('<div class="ctitle">How long will stock last?</div>'
                        '<div class="chint">Compared with how long your supplier takes to deliver.</div>',
                        unsafe_allow_html=True)
            st.metric("Stock covers about", f"{cover:.1f} days")
            st.progress(float(min(cover / (2 * lead), 1.0)), text=f"Supplier lead time: {lead} days "
                        "(full bar = twice the lead time)")
            if r["low_stock"]:
                callout("bad", "🚨 LOW STOCK: reorder now.")
            else:
                callout("good", "✅ Stock is above the reorder point.")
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
                                           gauge=dict(axis=dict(range=[0, 100], tickcolor=MUTED, tickfont=dict(color=MUTED)), bar=dict(color=ACCENT, thickness=0.3), bgcolor="rgba(0,0,0,0)", borderwidth=0,
                                                      steps=[dict(range=[0, 70], color="rgba(239,68,68,.40)"),
                                                             dict(range=[70, 85], color="rgba(245,158,11,.40)"),
                                                             dict(range=[85, 100], color="rgba(16,185,129,.38)")])))
            gauge.update_layout(height=260, margin=dict(t=20, b=10, l=50, r=50), paper_bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=14))
            st.plotly_chart(gauge, config=CONFIG, theme=None)
            st.caption(f"Winning model: **{row['model']}**" if row is not None else "")
    with g2:
        ordered = m.sort_values("RMSE", ascending=False)
        fig = go.Figure(go.Bar(y=ordered["model"], x=ordered["RMSE"], orientation="h",
                               marker=dict(color=[ACCENT if b else DIM for b in ordered["best"]], cornerradius=8),
                               hovertemplate="%{y}: %{x:,.1f}<extra></extra>"))
        panel(fig, "Model comparison (lower error is better)",
              "RMSE on the 90-day test period. Bright bar = the model chosen on the earlier validation period. "
              "Simple models are included so we can check the complex ones are worth it.", 260, unified=False)
    with st.container(border=True):
        st.markdown('<div class="ctitle">Full scores</div><div class="chint">MAE and RMSE are in units. '
                    'MAPE is a percentage and skips zero-sales days.</div>', unsafe_allow_html=True)
        st.table(m.set_index("model").style.format({"valid_RMSE": "{:,.2f}", "MAE": "{:,.2f}", "RMSE": "{:,.2f}", "MAPE": "{:.2f}%", "best": "{:d}"}))
    model = st.selectbox("Model to plot", m.sort_values("best", ascending=False)["model"])
    bt = mine(backtest)
    bt = bt[bt["model"] == model]
    fig = go.Figure()
    fig.add_scatter(x=bt["date"], y=bt["actual"], name="Actual", line=dict(color=MUTED, width=2.5))
    fig.add_scatter(x=bt["date"], y=bt["predicted"], name="Predicted", line=dict(color=ACCENT, width=3, dash="dot"))
    panel(timeline(fig), "Actual vs predicted (unseen test period)",
          "The closer the cyan line follows the grey line, the better the model.", 400)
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

st.markdown('<div class="foot">Demand Forecasting Studio · Python · scikit-learn · Plotly · Streamlit</div>', unsafe_allow_html=True)
