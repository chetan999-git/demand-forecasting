"""Module 9: insights calculated from the data."""


def recent_change(g, days=90):
    """Last N days compared with the same N days a year earlier (%)."""
    s = g.set_index("date")["sales"]
    end = s.index.max()
    now = s[s.index > end - _days(days)].mean()
    then = s[(s.index > end - _days(days + 364)) & (s.index <= end - _days(364))].mean()
    return (now / then - 1) * 100 if then > 0 else float("nan")


def _days(n):
    import pandas as pd
    return pd.Timedelta(days=n)


def seasonality(g):
    """How far the strongest month is above the weakest (%), and its number."""
    month = g.groupby(g["date"].dt.month)["sales"].mean()
    if month.min() <= 0:
        return float("nan"), int(month.idxmax())
    return (month.max() / month.min() - 1) * 100, int(month.idxmax())
