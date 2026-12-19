"""Module 7: inventory planning. Stock and lead time are ASSUMPTIONS."""
import numpy as np


def plan(forecast, error, current_stock, lead_time=5, review_days=7, z=1.65):
    """forecast: daily values; error: forecast RMSE; z=1.65 is about 95% service."""
    safety = z * error * np.sqrt(lead_time)
    lead_demand = float(np.sum(forecast[:lead_time]))
    reorder_point = lead_demand + safety
    target = float(np.sum(forecast[:lead_time + review_days])) + safety
    low = current_stock <= reorder_point
    order = max(target - current_stock, 0) if low else 0
    return {"lead_demand": lead_demand, "safety_stock": float(safety),
            "reorder_point": float(reorder_point),
            "order_qty": float(np.ceil(order)), "low_stock": bool(low)}
