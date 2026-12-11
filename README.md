# Retail Demand Forecasting Platform

A tiny rebuild of Walmart Global Tech's demand forecasting platform, from their
engineering blog post
[**"Building a Machine Learning based demand forecasting platform"**](https://medium.com/walmartglobaltech/building-a-machine-learning-based-demand-forecasting-platform-d8c0841c1f07)
(Sasanka Katta & Abhinav Prateek, Walmart Global Tech Blog).

Walmart's problem: perishable waste and out-of-stocks across thousands of
stores. Their legacy system was exponential smoothing that replicated last
year's seasonal pattern — blind to moving holidays (Easter, Christmas weekday
effects), SNAP/payroll cycles, and local demand spikes. Their fix had three
design choices this project mirrors at small scale:

1. **Primary metrics are business outcomes** — waste and in-stock % — with
   forecast accuracy only as a *proxy* metric.
2. **No single model**: separate tracks for fast-moving, long-tail,
   event-seasonality, and new items.
3. **52-week backtesting** against the legacy system before launch
   (they reported ~300 bps accuracy improvement in backtest).

## Data

Real Walmart sales: the **M5 Forecasting** dataset (item × store daily unit
sales, 30,490 series, 10 stores in CA/TX/WI), aggregated to Walmart weeks
(Sat–Fri, `wm_yr_wk`): 277 weeks, Jan 2011 – Jun 2016. Downloaded from
Nixtla's public mirror, SHA-256 verified (`scripts_download_data.py`); raw
data is gitignored. Backtest uses a stratified sample of 1,800 series.

## Design

**Segmentation** (pre-backtest history only, ADI + CV² à la Syntetos–Boylan,
plus Thanksgiving/Christmas event lift):

| Track | Rule | Series (of 30,490) | Sampled |
|---|---|---:|---:|
| Fast-moving | ADI < 1.32, CV² < 0.49, ≥5 units/wk | 9,366 | 500 |
| Event-seasonal | Holiday-week lift ≥ 1.5×, ≥2 units/wk | 1,196 | 400 |
| Long-tail | Intermittent / slow (the rest) | 18,789 | 600 |
| New item | First sale within 26 wks of backtest | 1,139 | 300 |

**Track models**

- *Fast-moving / event-seasonal*: global gradient boosting (Poisson loss) per
  track — lag/rolling features, price, week-of-year; the event track adds
  event-calendar flags and state SNAP-day counts (the post calls out SNAP and
  moving-event effects explicitly). Monthly retrain cadence.
- *Long-tail*: TSB intermittent-demand estimator shrunk toward the
  department × store peer median (hierarchical pooling).
- *New item*: hierarchical cold-start prior — the item's rate in other stores
  × store-size factor, falling back to department × store — blended with the
  series' own rate as history accumulates.

**Baselines**: seasonal naive (prior-year replication — the legacy approach
the post criticises) and a 4-week moving average.

**Validation**: 52-week rolling-origin backtest, 1-week-ahead, 93,600
series-weeks. Proxy metric = sales-weighted WAPE per item × store, as in the
post. Primary metrics come from a **perishable inventory simulation** on real
FOODS demand (923 series): weekly review, 1-week lead time, 2-week shelf
life, FIFO, order-up-to policy driven by each forecast. Demand is real;
ordering/expiry are simulated (no public dataset publishes stock positions
alongside demand) and labelled as such.

## Results (actual runs; `results/summary.json`)

**Proxy metric — WAPE, lower is better**

| Segment | Platform | Seasonal naive (legacy) | 4-wk moving avg |
|---|---:|---:|---:|
| **Overall** | **38.3%** | 68.3% | 38.7% |
| Fast-moving | **31.9%** | 57.7% | 33.2% |
| Event-seasonal | **39.0%** | 72.2% | 41.9% |
| Long-tail | 54.2% | 86.7% | **50.9%** |
| New item | 50.8% | 94.2% | **45.7%** |

Platform bias is −1.7% overall (legacy: −12.5% — prior-year replication
systematically under-forecasts a growing assortment). Against the legacy
baseline the platform improves WAPE by ~30 points; that gap is far larger
than Walmart's reported ~300 bps because a raw seasonal-naive is a much
weaker stand-in than their production exponential-smoothing system — the
honest comparison is the moving average, which the platform beats overall
and on the fast/event tracks but **not** on long-tail or new items, where a
4-week average is hard to beat at weekly granularity.

![WAPE by segment](results/wape_by_segment.png)
![Weekly WAPE](results/weekly_wape.png)

**Primary metrics — waste vs in-stock (simulated replenishment, FOODS)**

At the same service factor (z = 1.0), platform-driven ordering reaches
**97.2% fill rate at 29.9% waste**, vs seasonal-naive-driven ordering at
93.7% fill and 41.2% waste. The full tradeoff curve dominates the legacy
curve at every service level — better forecasts buy in-stock *and* waste
simultaneously, which is exactly the post's thesis. (Waste % is high in
absolute terms because a 2-week shelf life on all FOODS series is a harsh
perishable assumption; the comparison between forecast sources is the point.)

![Waste vs in-stock](results/waste_vs_instock.png)

## Tiny version vs Walmart's platform

| | Walmart (post) | This project |
|---|---|---|
| Primary metrics | Waste $, in-stock % vs last year | Simulated waste %, fill rate / in-stock weeks |
| Proxy metric | Sales-weighted forecast accuracy | Sales-weighted WAPE |
| Tracks | Fast, long-tail, event, new, specialized | Same four tracks |
| Models | GBM, state-space, RF, hierarchical, GLM | GBM (Poisson), TSB + pooling, hierarchical prior |
| Validation | 52-week backtest, ~300 bps gain | 52-week rolling-origin backtest |
| Scale | All US departments by Jul 2020 | 1,800 sampled series of 30,490 |
| Stakeholder UI | Demand-planning app, manual-touch tracking | Charts + CSV/JSON (not built) |

## Limitations

- Sampled 1,800 of 30,490 series; weekly (not daily) granularity.
- Inventory layer is a simulation with assumed lead time/shelf life; no real
  stock, case-pack, or supplier constraints.
- Long-tail and new-item tracks lose to a 4-week moving average on WAPE —
  next step would be blending/ensembling rather than replacing it.
- No price/promo elasticity modelling beyond price features; no weather.

## Run it

```bash
pip install -r requirements.txt
python scripts_download_data.py   # M5 data, checksum-verified
python run_platform.py            # segment -> backtest -> inventory sim -> results/
python -m pytest tests/ -q        # 10 tests
```

## Layout

```
retail_forecasting/
  data.py        M5 load, weekly aggregation, prices, event/SNAP calendar
  segments.py    ADI/CV² + event-lift track assignment
  models.py      GBM tracks, TSB, hierarchical priors, baselines
  backtest.py    52-week rolling-origin evaluation, WAPE/bias/MAE
  inventory.py   perishable replenishment simulation (waste, in-stock)
  charts.py      result charts
results/         summary.json, backtest/inventory CSVs, charts
```
