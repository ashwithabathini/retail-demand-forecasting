import numpy as np
import pandas as pd
import pytest
from retail_forecasting import backtest, inventory, models, segments


def test_wape_perfect_and_zero():
    a = np.array([10.0, 20.0])
    assert backtest.wape(a, a) == 0.0
    assert backtest.wape(a, np.zeros(2)) == pytest.approx(1.0)


def test_segment_assignment_priority():
    stats = pd.DataFrame({
        "first_sale_week": [0, 0, 0, 220],
        "mean_weekly": [20.0, 1.0, 10.0, 20.0],
        "adi": [1.0, 5.0, 1.1, 1.0],
        "cv2": [0.2, 0.8, 0.3, 0.2],
        "event_lift": [1.0, 1.0, 2.5, 3.0],
        "total_units": [1000, 50, 800, 100],
    })
    seg = segments.assign_segments(stats, backtest_start=226)
    assert list(seg) == ["fast_moving", "long_tail", "event_seasonal", "new_item"]


def test_tsb_constant_demand():
    Y = np.full((3, 60), 4.0)
    f = models.tsb_forecast(Y, 60)
    assert np.allclose(f, 4.0, atol=0.5)


def test_tsb_intermittent_below_size():
    Y = np.zeros((1, 60)); Y[0, ::10] = 10.0
    f = models.tsb_forecast(Y, 60)
    assert 0 < f[0] < 3.0  # rate, not order size


def test_seasonal_naive_uses_prior_year():
    Y = np.arange(120, dtype=float)[None, :]
    assert models.seasonal_naive(Y, 100)[0] == 48.0


def test_new_item_prior_positive():
    meta = pd.DataFrame({
        "item_id": ["A", "A", "B"], "store_id": ["S1", "S2", "S1"],
        "dept_id": ["D", "D", "D"], "cat_id": ["C"] * 3,
        "state_id": ["CA"] * 3})
    Y = np.array([[10.0] * 30, [0.0] * 30, [6.0] * 30])
    prior = models.new_item_prior(Y, meta, 30)
    assert prior[1] > 0  # borrows strength from same item in S1


def test_inventory_perfect_forecast_low_waste():
    demand = np.full((5, 52), 10.0)
    r = inventory.simulate(demand, demand.copy(), z=0.0,
                           sigma=np.zeros(5))
    assert r["fill_rate"] > 0.95
    assert r["waste_pct_of_ordered"] < 0.05


def test_inventory_higher_z_more_stock_more_waste():
    rng = np.random.default_rng(0)
    demand = rng.poisson(10, size=(20, 52)).astype(float)
    fc = np.full_like(demand, 10.0)
    sigma = np.full(20, 3.0)
    lo = inventory.simulate(demand, fc, z=-1.0, sigma=sigma)
    hi = inventory.simulate(demand, fc, z=2.0, sigma=sigma)
    assert hi["fill_rate"] >= lo["fill_rate"]
    assert hi["waste_pct_of_ordered"] >= lo["waste_pct_of_ordered"]


def test_inventory_expiry_counts_waste():
    demand = np.zeros((2, 10)); demand[:, 0] = 0
    fc = np.full((2, 10), 10.0)  # forecast demand that never arrives
    r = inventory.simulate(demand, fc, z=0.0, sigma=np.zeros(2))
    assert r["waste_units"] > 0


def test_features_no_leakage_shape():
    weeks = pd.DataFrame({
        "weekofyear": np.arange(120) % 52 + 1,
        "has_major_event": np.zeros(120, dtype=int),
        "ev_Thanksgiving": np.zeros(120, dtype=int),
        "ev_Christmas": np.zeros(120, dtype=int),
        "ev_SuperBowl": np.zeros(120, dtype=int),
        "ev_Easter": np.zeros(120, dtype=int),
        "snap_CA": np.zeros(120), "snap_TX": np.zeros(120),
        "snap_WI": np.zeros(120)})
    Y = np.random.default_rng(1).poisson(5, size=(7, 120)).astype(float)
    P = np.full_like(Y, 2.0)
    codes = {"dept": np.zeros(7, dtype=int), "store": np.zeros(7, dtype=int),
             "cat": np.zeros(7, dtype=int), "state": np.array(["CA"] * 7)}
    X = models.build_features(Y, P, weeks, codes, [100], event_features=True)
    assert X.shape[0] == 7
    # changing future demand must not change features for week 100
    Y2 = Y.copy(); Y2[:, 100:] = 999
    X2 = models.build_features(Y2, P, weeks, codes, [100], event_features=True)
    assert np.allclose(X, X2)
