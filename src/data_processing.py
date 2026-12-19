"""Module 1-2: load and clean the sales data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
STORES = [1]
FAMILIES = ["GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY"]


def load_sales():
    """Read train_small.csv. If it does not exist, create it from train.csv."""
    small, full = DATA / "train_small.csv", DATA / "train.csv"
    if small.exists():
        return pd.read_csv(small)
    if not full.exists():
        raise FileNotFoundError(f"Put train.csv or train_small.csv inside {DATA}")
    df = pd.read_csv(full)
    df = df[df["store_nbr"].isin(STORES) & df["family"].isin(FAMILIES)]
    df.to_csv(small, index=False)
    return df


def load_holidays():
    """Dates of national holidays that were really celebrated (optional file)."""
    path = DATA / "supporting_data" / "holidays_events.csv"
    if not path.exists():
        print("holidays_events.csv not found: holiday feature will be 0")
        return set()
    h = pd.read_csv(path, parse_dates=["date"])
    real = ((h["locale"] == "National")
            & (h["transferred"].astype(str) == "False")
            & ~h["type"].isin(["Work Day", "Event"]))
    return set(h.loc[real, "date"])


def clean_sales(df, holidays):
    """Fix types, remove duplicates and fill missing calendar days."""
    needed = {"date", "store_nbr", "family", "sales", "onpromotion"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(["date", "store_nbr", "family"])
    df = df.dropna(subset=["sales"])
    df = df[df["sales"] >= 0]

    parts = []
    for (store, family), g in df.groupby(["store_nbr", "family"]):
        g = g.set_index("date")[["sales", "onpromotion"]].sort_index()
        days = pd.date_range(g.index.min(), g.index.max(), name="date")
        g = g.reindex(days, fill_value=0).reset_index()  # closed day = 0 sales
        g["store_nbr"], g["family"] = store, family
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["is_holiday"] = out["date"].isin(holidays).astype(int)
    return out
