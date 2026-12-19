"""Module 4-6: features, models and forecasting."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

LAGS = [1, 7, 14, 28]
MODELS = ["Naive", "Seasonal Naive", "Moving Average",
          "Linear Regression", "Random Forest"]


def calendar_features(date, promo, holiday):
    return {"year": date.year, "month": date.month, "day": date.day,
            "dayofweek": date.dayofweek, "weekofyear": int(date.isocalendar()[1]),
            "is_weekend": int(date.dayofweek >= 5),
            "onpromotion": promo, "is_holiday": holiday}


def history_features(past):
    """past = list of sales BEFORE the day being predicted (no leakage)."""
    row = {f"lag_{n}": past[-n] for n in LAGS}
    row["rolling_7"] = np.mean(past[-7:])
    row["rolling_28"] = np.mean(past[-28:])
    return row


def training_table(history):
    sales = history["sales"].tolist()
    rows = []
    for i in range(max(LAGS), len(history)):
        day = history.iloc[i]
        row = calendar_features(day["date"], day["onpromotion"], day["is_holiday"])
        row.update(history_features(sales[:i]))
        rows.append(row)
    return pd.DataFrame(rows), sales[max(LAGS):]


def fit_model(name, history):
    if name == "Linear Regression":
        model = LinearRegression()
    elif name == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                      random_state=42, n_jobs=-1)
    else:
        return None  # the simple methods need no training
    X, y = training_table(history)
    return model.fit(X, y)


def predict(name, model, history, future):
    """Forecast one day at a time; each prediction becomes the next day's past."""
    past = history["sales"].tolist()
    preds = []
    for day in future.itertuples():
        if name == "Naive":
            value = history["sales"].iloc[-1]
        elif name == "Seasonal Naive":
            value = past[-7]
        elif name == "Moving Average":
            value = np.mean(past[-28:])
        else:
            row = calendar_features(day.date, day.onpromotion, day.is_holiday)
            row.update(history_features(past))
            value = model.predict(pd.DataFrame([row]))[0]
        value = max(float(value), 0.0)
        past.append(value)
        preds.append(value)
    return np.array(preds)
