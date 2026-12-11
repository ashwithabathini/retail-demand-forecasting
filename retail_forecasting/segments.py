"""Segment item x store series into Walmart's model tracks using only
pre-backtest history: fast-moving, long-tail/intermittent, event-seasonal,
new/cold-start. Classification uses ADI + CV^2 (Syntetos-Boylan) and an
event-lift ratio, mirroring the blog's separate-tracks design.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def series_stats(Y: np.ndarray, end: int, event_week_mask: np.ndarray) -> pd.DataFrame:
    """Stats over weeks [0, end). Active window starts at first nonzero sale."""
    hist = Y[:, :end]
    nz = hist > 0
    first = np.where(nz.any(1), nz.argmax(1), end)
    active_len = np.maximum(end - first, 1)
    total = hist.sum(1)
    mean_active = total / active_len
    n_nz = nz.sum(1)
    adi = active_len / np.maximum(n_nz, 1)
    nz_mean = np.where(n_nz > 0, total / np.maximum(n_nz, 1), 0.0)
    sq = np.where(nz, (hist - nz_mean[:, None]) ** 2, 0.0).sum(1)
    nz_var = sq / np.maximum(n_nz, 1)
    cv2 = np.where(nz_mean > 0, nz_var / np.maximum(nz_mean, 1e-9) ** 2, 0.0)
    ev = event_week_mask[:end].astype(bool)
    ev_mean = hist[:, ev].mean(1) if ev.any() else np.zeros(len(Y))
    base_mean = hist[:, ~ev].mean(1) if (~ev).any() else mean_active
    event_lift = np.where(base_mean > 0.5, ev_mean / np.maximum(base_mean, 1e-9), 1.0)
    return pd.DataFrame({
        "first_sale_week": first, "mean_weekly": mean_active, "adi": adi,
        "cv2": cv2, "event_lift": event_lift, "total_units": total})


def assign_segments(stats: pd.DataFrame, backtest_start: int,
                    new_window: int = 26) -> pd.Series:
    """Priority: new > event-seasonal > fast-moving > long-tail."""
    seg = pd.Series("long_tail", index=stats.index)
    fast = (stats.adi < 1.32) & (stats.cv2 < 0.49) & (stats.mean_weekly >= 5)
    seg[fast] = "fast_moving"
    event = (stats.event_lift >= 1.5) & (stats.mean_weekly >= 2) & (stats.adi < 2.0)
    seg[event] = "event_seasonal"
    new = stats.first_sale_week >= backtest_start - new_window
    seg[new] = "new_item"
    return seg


def sample_series(meta: pd.DataFrame, seg: pd.Series, quotas: dict,
                  seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    picked = []
    for name, quota in quotas.items():
        idx = np.where(seg.to_numpy() == name)[0]
        take = rng.choice(idx, size=min(quota, len(idx)), replace=False)
        picked.append(take)
    return np.sort(np.concatenate(picked))
