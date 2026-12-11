"""Perishable inventory simulation — Walmart's PRIMARY metrics (waste and
in-stock %), simulated on real demand with forecast-driven replenishment.

Policy: weekly review, 1-week lead time, 2-week shelf life, FIFO issuing.
Order-up-to level S = 2 * forecast + z * sigma * sqrt(2), where sigma is the
series' backtest residual std. Simulation is labelled as such: demand is
real M5 units; ordering/expiry are simulated (no public dataset publishes
stock positions alongside demand).
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def simulate(demand: np.ndarray, forecast: np.ndarray, z: float,
             sigma: np.ndarray, shelf_life: int = 2) -> dict:
    """demand/forecast: [series, week]. Returns fill rate, in-stock week %,
    waste % of units ordered, units lost."""
    n, T = demand.shape
    # age buckets: stock with 1..shelf_life weeks of life remaining
    stock = np.zeros((n, shelf_life))
    pipeline = np.zeros(n)  # arriving next week
    sold = lost = wasted = ordered = 0.0
    stockout_weeks = 0
    for t in range(T):
        stock[:, -1] += pipeline  # arrivals are freshest
        pipeline = np.zeros(n)
        on_hand = stock.sum(1)
        d = demand[:, t]
        # FIFO: consume shortest-life first
        remaining = d.copy()
        for a in range(shelf_life):
            take = np.minimum(stock[:, a], remaining)
            stock[:, a] -= take
            remaining -= take
        sold += float((d - remaining).sum())
        lost += float(remaining.sum())
        stockout_weeks += int((remaining > 0).sum())
        # expiry: shortest-life bucket dies at end of week, others age
        wasted += float(stock[:, 0].sum())
        stock = np.roll(stock, -1, axis=1)
        stock[:, -1] = 0.0
        # order for next week
        target = 2.0 * forecast[:, t] + z * sigma * np.sqrt(2.0)
        qty = np.maximum(target - stock.sum(1), 0.0)
        pipeline = qty
        ordered += float(qty.sum())
    total_demand = float(demand.sum())
    return {
        "fill_rate": sold / total_demand if total_demand else float("nan"),
        "in_stock_week_pct": 1.0 - stockout_weeks / (n * T),
        "waste_pct_of_ordered": wasted / ordered if ordered else float("nan"),
        "waste_units": wasted, "lost_units": lost, "ordered_units": ordered,
    }


def tradeoff_curve(bt: pd.DataFrame, forecast_col: str, z_grid) -> pd.DataFrame:
    """Pivot backtest to [series, week] matrices and sweep service factor z."""
    sub = bt.sort_values(["series", "week"])
    demand = sub.pivot(index="series", columns="week", values="actual").to_numpy()
    fc = sub.pivot(index="series", columns="week", values=forecast_col).to_numpy()
    resid = sub.assign(r=sub.actual - sub[forecast_col]).groupby("series")["r"].std()
    sigma = resid.reindex(sub.pivot(index="series", columns="week",
                                    values="actual").index).fillna(0).to_numpy()
    rows = []
    for z in z_grid:
        r = simulate(demand, fc, z, sigma)
        r.update({"forecast": forecast_col, "z": z})
        rows.append(r)
    return pd.DataFrame(rows)
