"""52-week rolling-origin backtest, mirroring Walmart's validation design:
proxy metric = sales-weighted forecast accuracy (WAPE) per item x store,
aggregated with sales weights; primary metrics come from inventory.py.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import models


def wape(actual, forecast):
    denom = np.abs(actual).sum()
    return float(np.abs(actual - forecast).sum() / denom) if denom else float("nan")


def run_backtest(Y, P, meta, weeks, seg, sample_idx, backtest_weeks=52,
                 train_window=104):
    """One-step-ahead forecasts for the last `backtest_weeks` weeks.
    Returns long DataFrame: series, week, segment, actual, platform,
    seasonal_naive, moving_average."""
    T = Y.shape[1]
    start = T - backtest_weeks
    meta_s = meta.iloc[sample_idx].reset_index(drop=True)
    Ys, Ps = Y[sample_idx], P[sample_idx]
    seg_s = seg.iloc[sample_idx].to_numpy()
    codes = {
        "dept": pd.factorize(meta_s["dept_id"])[0],
        "store": pd.factorize(meta_s["store_id"])[0],
        "cat": pd.factorize(meta_s["cat_id"])[0],
        "state": meta_s["state_id"].to_numpy(),
    }
    # Precompute features once per track variant for every needed week
    feat_cache = {}
    for ev_feats in (False, True):
        blocks = {}
        for t in range(52, T):
            blocks[t] = models.build_features(Ys, Ps, weeks, codes, [t], ev_feats)
        feat_cache[ev_feats] = blocks
    records = []
    gbm_models = {}  # monthly retrain cadence, as in production platforms
    for t in range(start, T):
        platform = np.zeros(len(sample_idx))
        # --- GBM tracks (fast / event) ---
        for track, ev_feats in [("fast_moving", False), ("event_seasonal", True)]:
            rows = np.where(seg_s == track)[0]
            if len(rows) == 0:
                continue
            if track not in gbm_models or (t - start) % 4 == 0:
                train_weeks = np.arange(max(52, t - train_window), t)
                Xtr = np.vstack([feat_cache[ev_feats][tw][rows]
                                 for tw in train_weeks])
                ytr = np.concatenate([Ys[rows, tw] for tw in train_weeks])
                gbm_models[track] = models.fit_gbm(Xtr, ytr)
            model = gbm_models[track]
            Xte = feat_cache[ev_feats][t][rows]
            platform[rows] = models.predict_gbm(model, Xte)
        # --- long-tail: TSB shrunk to pooled rate ---
        rows = np.where(seg_s == "long_tail")[0]
        if len(rows):
            tsb = models.tsb_forecast(Ys, t)
            pool = models.pooled_rate(Ys[rows], meta_s.iloc[rows], t)
            # shrink TSB toward long-tail peer median; own history dominates
            own = Ys[rows][:, max(0, t - 26):t].mean(1)
            w = 0.75 + 0.25 * own / (own + pool + 1.0)
            platform[rows] = w * tsb[rows] + (1 - w) * pool
        # --- new items: hierarchical prior, blended with own history as it grows ---
        rows = np.where(seg_s == "new_item")[0]
        if len(rows):
            prior = models.new_item_prior(Ys, meta_s, t)
            hist_weeks = (Ys[:, :t] > 0).sum(1)
            own_rate = Ys[:, max(0, t - 4):t].mean(1)
            w = hist_weeks / (hist_weeks + 4.0)
            platform[rows] = (w * own_rate + (1 - w) * prior)[rows]
        records.append(pd.DataFrame({
            "series": sample_idx, "week": t, "segment": seg_s,
            "dept_id": meta_s["dept_id"].to_numpy(),
            "cat_id": meta_s["cat_id"].to_numpy(),
            "actual": Ys[:, t], "platform": np.maximum(platform, 0),
            "seasonal_naive": models.seasonal_naive(Ys, t),
            "moving_average": models.moving_average(Ys, t),
        }))
    return pd.concat(records, ignore_index=True)


def summarise(bt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in [("overall", bt)] + list(bt.groupby("segment")):
        row = {"segment": name, "series_weeks": len(g),
               "actual_units": float(g.actual.sum())}
        for m in ["platform", "seasonal_naive", "moving_average"]:
            row[f"wape_{m}"] = wape(g.actual.to_numpy(), g[m].to_numpy())
            row[f"bias_{m}"] = float((g[m] - g.actual).sum() / max(g.actual.sum(), 1))
            row[f"mae_{m}"] = float(np.abs(g[m] - g.actual).mean())
        row["wape_improvement_vs_legacy_bps"] = (
            (row["wape_seasonal_naive"] - row["wape_platform"]) * 10000)
        rows.append(row)
    return pd.DataFrame(rows)
