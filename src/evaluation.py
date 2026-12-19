"""Accuracy measures."""
import numpy as np


def scores(actual, predicted):
    actual, predicted = np.array(actual, float), np.array(predicted, float)
    error = actual - predicted
    nonzero = actual != 0  # MAPE cannot divide by zero
    mape = (np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100
            if nonzero.any() else np.nan)
    return {"MAE": np.mean(np.abs(error)),
            "RMSE": np.sqrt(np.mean(error ** 2)),
            "MAPE": mape}
