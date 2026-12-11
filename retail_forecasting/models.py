"""Track models + baselines.

- fast_moving / event_seasonal: global HistGradientBoosting per track
  (event track gets event-calendar + SNAP features; Walmart post notes
  SNAP/payroll and moving-event effects the legacy system missed).
- long_tail: TSB intermittent-demand estimator shrunk toward the
  department x store pooled rate (hierarchical pooling, per the post).
- new_item: hierarchical prior — item's mean in other stores x store factor,
  falling back to department x store mean per series.
- Baselines: seasonal naive (prior-year replication, the legacy approach
  the post criticises) and 4-week moving average.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LAGS = [1, 2, 3, 4, 8, 13, 26, 52]


def build_features(Y, P, weeks, meta_codes, t_idx, event_features: bool):
    """Feature matrix for predicting week t for every series (rows = series).
    t_idx: array of target weeks; returns stacked [series x len(t_idx)] rows
    in series-major order. Only data strictly before t is used, except
    known-in-advance calendar features for week t."""
    n = Y.shape[0]
    rows = []
    woy = weeks["weekofyear"].to_numpy()
    for t in t_idx:
        feats = [Y[:, t - lag] if t - lag >= 0 else np.zeros(n) for lag in LAGS]
        for w in (4, 13, 26):
            feats.append(Y[:, max(0, t - w):t].mean(1))
        feats.append(Y[:, max(0, t - 13):t].std(1))
        feats.append((Y[:, max(0, t - 13):t] > 0).mean(1))
        price = P[:, t - 1] if t >= 1 else np.full(n, np.nan)
        price_prev = P[:, t - 5] if t >= 5 else np.full(n, np.nan)
        feats.append(np.nan_to_num(price, nan=0.0))
        feats.append(np.nan_to_num(price / np.maximum(price_prev, 1e-9) - 1, nan=0.0))
        feats.append(np.full(n, np.sin(2 * np.pi * woy[t] / 52.0)))
        feats.append(np.full(n, np.cos(2 * np.pi * woy[t] / 52.0)))
        if event_features:
            for col in ["has_major_event", "ev_Thanksgiving", "ev_Christmas",
                        "ev_SuperBowl", "ev_Easter"]:
                feats.append(np.full(n, float(weeks[col].iloc[t])))
            snap = np.zeros(n)
            for state in ["CA", "TX", "WI"]:
                m = meta_codes["state"] == state
                snap[m] = weeks[f"snap_{state}"].iloc[t]
            feats.append(snap)
            # demand in same event window last year (lag 52 already there);
            # weeks since last major event
            ev = weeks["has_major_event"].to_numpy()
            last = np.where(ev[:t] > 0)[0]
            feats.append(np.full(n, float(t - last[-1]) if len(last) else 52.0))
        for key in ["dept", "store", "cat"]:
            feats.append(meta_codes[key].astype(float))
        rows.append(np.column_stack(feats))
    return np.vstack(rows) if len(rows) > 1 else rows[0]


def fit_gbm(X, y):
    model = HistGradientBoostingRegressor(
        loss="poisson", max_iter=200, learning_rate=0.06, max_leaf_nodes=63,
        min_samples_leaf=40, l2_regularization=1.0, random_state=42)
    model.fit(X, np.maximum(y, 0))
    return model


def predict_gbm(model, X):
    return np.maximum(model.predict(X), 0.0)


def tsb_forecast(Y, t, alpha=0.15, beta=0.15):
    """Teunter-Syntetos-Babai intermittent demand forecast for week t,
    using history strictly before t. Vectorised over series."""
    hist = Y[:, :t]
    nz = hist > 0
    # probability of demand occurrence, exponentially smoothed
    p = np.zeros(Y.shape[0])
    z = np.zeros(Y.shape[0])
    seen = np.zeros(Y.shape[0], dtype=bool)
    for w in range(hist.shape[1]):
        d = hist[:, w]
        hit = d > 0
        p = p + beta * (hit.astype(float) - p)
        upd = hit & seen
        z[upd] = z[upd] + alpha * (d[upd] - z[upd])
        first = hit & ~seen
        z[first] = d[first]
        seen |= hit
    return p * z


def pooled_rate(Y, meta, t, window=26):
    """Department x store mean weekly units per series over recent window."""
    recent = Y[:, max(0, t - window):t].mean(1)
    s = pd.Series(recent)
    key = meta["dept_id"].astype(str) + "|" + meta["store_id"].astype(str)
    return s.groupby(key.to_numpy()).transform("median").to_numpy()


def new_item_prior(Y, meta, t, window=26):
    """Hierarchical cold-start prior: item mean across other stores scaled by
    store's relative size; fallback department x store per-series mean."""
    recent = Y[:, max(0, t - window):t].mean(1)
    df = pd.DataFrame({"item": meta["item_id"].to_numpy(),
                       "store": meta["store_id"].to_numpy(),
                       "dept": meta["dept_id"].to_numpy(), "r": recent})
    item_mean = df.groupby("item")["r"].transform("mean").to_numpy()
    item_count = df.groupby("item")["r"].transform("count").to_numpy()
    # leave-own-store-out item mean
    own = recent
    loo = np.where(item_count > 1,
                   (item_mean * item_count - own) / np.maximum(item_count - 1, 1), 0.0)
    store_mean = df.groupby("store")["r"].transform("mean").to_numpy()
    global_mean = max(recent.mean(), 1e-9)
    store_factor = store_mean / global_mean
    dept_store = pooled_rate(Y, meta, t, window)
    prior = np.where(loo > 0, loo * np.maximum(store_factor, 0.2), dept_store)
    dept_mean = df.groupby("dept")["r"].transform("mean").to_numpy()
    prior = np.where(prior > 0, prior, dept_mean)
    return np.maximum(prior, 0.0)


def seasonal_naive(Y, t):
    if t >= 52:
        return Y[:, t - 52].copy()
    return Y[:, :t].mean(1)


def moving_average(Y, t, w=4):
    return Y[:, max(0, t - w):t].mean(1)
