"""End-to-end: segment -> 52-week backtest -> inventory simulation -> results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from retail_forecasting import backtest, charts, data, inventory, segments

ROOT = Path(__file__).parent
QUOTAS = {"fast_moving": 500, "event_seasonal": 400, "long_tail": 600, "new_item": 300}
BACKTEST_WEEKS = 52


def main():
    meta, Y, weeks = data.load_weekly_panel(ROOT / "data")
    P = data.load_prices(ROOT / "data", meta, weeks)
    start = Y.shape[1] - BACKTEST_WEEKS
    peak_mask = ((weeks["ev_Thanksgiving"] + weeks["ev_Christmas"]) > 0).to_numpy()
    stats = segments.series_stats(Y, start, peak_mask)
    seg = segments.assign_segments(stats, start)
    print("Segment counts (all 30,490 series):")
    print(seg.value_counts().to_string())
    sample = segments.sample_series(meta, seg, QUOTAS)
    print(f"Sampled {len(sample)} series for backtest")

    bt = backtest.run_backtest(Y, P, meta, weeks, seg, sample,
                               backtest_weeks=BACKTEST_WEEKS)
    summary = backtest.summarise(bt)
    print(summary.to_string(index=False))

    foods = bt[bt.cat_id == "FOODS"]
    z_grid = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    curves = pd.concat([inventory.tradeoff_curve(foods, "platform", z_grid),
                        inventory.tradeoff_curve(foods, "seasonal_naive", z_grid)],
                       ignore_index=True)
    print(curves[["forecast", "z", "fill_rate", "in_stock_week_pct",
                  "waste_pct_of_ordered"]].to_string(index=False))

    out = ROOT / "results"; out.mkdir(exist_ok=True)
    summary.to_csv(out / "backtest_summary.csv", index=False)
    curves.to_csv(out / "inventory_tradeoff.csv", index=False)
    bt.to_csv(out / "backtest_forecasts.csv.gz", index=False)
    charts.wape_by_segment(summary, out / "wape_by_segment.png")
    charts.tradeoff(curves, out / "waste_vs_instock.png")
    charts.weekly_wape(bt, weeks, out / "weekly_wape.png")

    overall = summary[summary.segment == "overall"].iloc[0]
    at_z1 = curves[np.isclose(curves.z, 1.0)].set_index("forecast")
    payload = {
        "dataset": "M5 Forecasting (Walmart item x store daily unit sales), "
                   "aggregated to Walmart weeks (Sat-Fri)",
        "series_total": int(len(meta)), "series_sampled": int(len(sample)),
        "weeks": int(Y.shape[1]), "backtest_weeks": BACKTEST_WEEKS,
        "segment_counts_all": seg.value_counts().to_dict(),
        "segment_counts_sampled": seg.iloc[sample].value_counts().to_dict(),
        "overall": {k: float(overall[k]) for k in
                    ["wape_platform", "wape_seasonal_naive", "wape_moving_average",
                     "bias_platform", "wape_improvement_vs_legacy_bps"]},
        "by_segment": summary[summary.segment != "overall"].to_dict("records"),
        "inventory_foods_at_z1": {
            f: {k: float(at_z1.loc[f, k]) for k in
                ["fill_rate", "in_stock_week_pct", "waste_pct_of_ordered"]}
            for f in ["platform", "seasonal_naive"]},
        "foods_series_in_sim": int(foods.series.nunique()),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2, default=float))
    print("Wrote results to", out)


if __name__ == "__main__":
    main()
