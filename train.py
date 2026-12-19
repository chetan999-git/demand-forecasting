"""Run once: clean data, compare models, forecast 90 days, save results."""
import sqlite3
import joblib
import pandas as pd
from src.data_processing import ROOT, load_sales, load_holidays, clean_sales
from src.forecasting import MODELS, fit_model, predict
from src.evaluation import scores

HORIZON = 90


def main():
    holidays = load_holidays()
    data = clean_sales(load_sales(), holidays)
    metrics, backtest, forecasts = [], [], []

    for (store, family), g in data.groupby(["store_nbr", "family"]):
        g = g.reset_index(drop=True)
        if len(g) < 2 * HORIZON + 400:
            print("Skipped (not enough history):", store, family)
            continue
        print("Training:", store, family)
        key = {"store_nbr": store, "family": family}
        # Chronological split: train | validation (pick model) | test (report)
        train, valid = g[:-2 * HORIZON], g[-2 * HORIZON:-HORIZON]
        dev, test = g[:-HORIZON], g[-HORIZON:]

        valid_rmse = {}
        for name in MODELS:
            pred = predict(name, fit_model(name, train), train, valid)
            valid_rmse[name] = scores(valid["sales"], pred)["RMSE"]
        best = min(valid_rmse, key=valid_rmse.get)

        for name in MODELS:
            pred = predict(name, fit_model(name, dev), dev, test)
            metrics.append({**key, "model": name, "best": int(name == best),
                            "valid_RMSE": valid_rmse[name],
                            **scores(test["sales"], pred)})
            backtest.append(pd.DataFrame({**key, "model": name, "date": test["date"],
                                          "actual": test["sales"], "predicted": pred}))

        # Refit on all data and forecast the future (assumes no promotions)
        model = fit_model(best, g)
        dates = pd.date_range(g["date"].max() + pd.Timedelta(days=1), periods=HORIZON)
        future = pd.DataFrame({"date": dates, "onpromotion": 0,
                               "is_holiday": dates.isin(holidays).astype(int)})
        forecasts.append(pd.DataFrame({**key, "model": best, "date": dates,
                                       "forecast": predict(best, model, g, future)}))
        if model is not None:
            joblib.dump(model, ROOT / "models" / f"store{store}_{family}.joblib")

    if not metrics:
        raise ValueError("No product had enough history to train on.")
    tables = {"sales": data, "metrics": pd.DataFrame(metrics),
              "backtest": pd.concat(backtest), "forecast": pd.concat(forecasts)}
    with sqlite3.connect(ROOT / "outputs" / "demand.db") as con:
        for name, table in tables.items():
            table.to_sql(name, con, if_exists="replace", index=False)
    best_rows = tables["metrics"].query("best == 1")
    print(best_rows[["family", "model", "MAE", "RMSE", "MAPE"]].round(2).to_string(index=False))
    print("Done. Results saved in outputs/demand.db")


if __name__ == "__main__":
    main()
