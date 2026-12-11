"""Load the M5 dataset (Walmart item x store daily unit sales, released for the
M5 Forecasting competition) and aggregate to Walmart weeks (Sat-Fri, wm_yr_wk).
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

MAJOR_EVENTS = ["Thanksgiving", "Christmas", "Easter", "SuperBowl",
                "IndependenceDay", "Halloween", "ValentinesDay",
                "Mother's day", "LaborDay", "MemorialDay", "NewYear",
                "StPatricksDay", "Cinco De Mayo", "Father's day"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_weekly_panel(data_dir: Path):
    """Return (meta, Y, weeks, cal_weekly).

    meta: one row per item x store series. Y: float32 weekly units [series, week].
    weeks: DataFrame with wm_yr_wk, week start date. cal_weekly: per-week
    event flags + SNAP day counts by state.
    """
    cal = pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])
    sales = pd.read_csv(data_dir / "sales_train_evaluation.csv")
    dcols = [c for c in sales.columns if c.startswith("d_")]
    cal = cal.iloc[: len(dcols)].copy()
    meta = sales[["item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
    X = sales[dcols].to_numpy(dtype=np.float32)
    uw, inv = np.unique(cal["wm_yr_wk"].to_numpy(), return_inverse=True)
    W = np.zeros((len(dcols), len(uw)), dtype=np.float32)
    W[np.arange(len(dcols)), inv] = 1.0
    Y = X @ W
    # drop final partial week if it has <7 days
    days_per_week = W.sum(axis=0)
    keep = days_per_week == 7
    Y, uw = Y[:, keep], uw[keep]
    cal["week_idx"] = inv
    cal = cal[cal["week_idx"] < len(uw)]
    weeks = (cal.groupby("wm_yr_wk")
             .agg(start=("date", "min"), snap_CA=("snap_CA", "sum"),
                  snap_TX=("snap_TX", "sum"), snap_WI=("snap_WI", "sum"))
             .reset_index())
    assert (weeks["wm_yr_wk"].to_numpy() == uw).all()
    ev = cal[cal["event_name_1"].isin(MAJOR_EVENTS) | cal["event_name_2"].isin(MAJOR_EVENTS)]
    event_weeks = set(ev["wm_yr_wk"])
    weeks["has_major_event"] = weeks["wm_yr_wk"].isin(event_weeks).astype(int)
    for name in ["Thanksgiving", "Christmas", "SuperBowl", "Easter"]:
        wk = set(cal[(cal["event_name_1"] == name) | (cal["event_name_2"] == name)]["wm_yr_wk"])
        weeks[f"ev_{name}"] = weeks["wm_yr_wk"].isin(wk).astype(int)
    weeks["weekofyear"] = weeks["start"].dt.isocalendar().week.astype(int)
    return meta, Y, weeks


def load_prices(data_dir: Path, meta: pd.DataFrame, weeks: pd.DataFrame) -> np.ndarray:
    """Weekly sell price per series, forward-filled; NaN where never priced."""
    prices = pd.read_csv(data_dir / "sell_prices.csv")
    wk_index = {w: i for i, w in enumerate(weeks["wm_yr_wk"])}
    series_index = {(r.store_id, r.item_id): i for i, r in meta.iterrows()}
    P = np.full((len(meta), len(weeks)), np.nan, dtype=np.float32)
    key = prices["store_id"].astype(str) + "|" + prices["item_id"].astype(str)
    lut = {f"{k[0]}|{k[1]}": v for k, v in series_index.items()}
    si = key.map(lut)
    wi = prices["wm_yr_wk"].map(wk_index)
    ok = si.notna() & wi.notna()
    P[si[ok].to_numpy().astype(int), wi[ok].to_numpy().astype(int)] = \
        prices.loc[ok, "sell_price"].to_numpy()
    # forward fill along weeks
    idx = np.where(~np.isnan(P), np.arange(P.shape[1])[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    P = np.take_along_axis(P, idx, axis=1)
    return P
