import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})


def wape_by_segment(summary: pd.DataFrame, path):
    s = summary[summary.segment != "overall"].copy()
    x = np.arange(len(s)); w = 0.27
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - w, s.wape_seasonal_naive * 100, w, label="Seasonal naive (legacy)")
    ax.bar(x, s.wape_moving_average * 100, w, label="4-week moving average")
    ax.bar(x + w, s.wape_platform * 100, w, label="Platform (track models)")
    ax.set_xticks(x, s.segment)
    ax.set_ylabel("WAPE % (lower is better)")
    ax.set_title("52-week backtest WAPE by model track")
    ax.legend()
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def tradeoff(curves: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, g in curves.groupby("forecast"):
        label = "Platform forecasts" if name == "platform" else "Seasonal-naive forecasts"
        ax.plot(g.waste_pct_of_ordered * 100, g.fill_rate * 100, "o-", label=label)
        for _, r in g.iterrows():
            ax.annotate(f"z={r.z:g}", (r.waste_pct_of_ordered * 100, r.fill_rate * 100),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Waste % of units ordered (simulated, 2-week shelf life)")
    ax.set_ylabel("Fill rate % (in-stock proxy)")
    ax.set_title("Primary metrics tradeoff: waste vs in-stock (FOODS, simulated replenishment)")
    ax.legend()
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def weekly_wape(bt: pd.DataFrame, weeks: pd.DataFrame, path):
    g = bt.groupby("week").apply(
        lambda d: pd.Series({
            "platform": np.abs(d.actual - d.platform).sum() / d.actual.sum(),
            "seasonal_naive": np.abs(d.actual - d.seasonal_naive).sum() / d.actual.sum(),
        }), include_groups=False)
    dates = weeks.set_index(weeks.index)["start"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(dates.loc[g.index], g.platform * 100, label="Platform")
    ax.plot(dates.loc[g.index], g.seasonal_naive * 100, label="Seasonal naive (legacy)")
    ax.set_ylabel("Weekly WAPE %")
    ax.set_title("Rolling-origin backtest: weekly sales-weighted WAPE")
    ax.legend()
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
