"""
Step 5: Direction 2 analyses (seasonal and diurnal variation of PM2.5).

Analysis 1: seasonal box-and-whisker of daily PM2.5, pooled across the 10
QA/QC'd stations, using the 4-season convention (winter/pre-monsoon/monsoon/
post-monsoon) (Rahman et al. 2019,
2020; Pavel et al. 2021), with a winter-vs-monsoon Kruskal-Wallis test
(nonparametric, appropriate for PM2.5's right-skewed distribution -- same
test used in Mahmood et al. 2019 on this exact DoE network).

Analysis 2: diurnal (hour-of-day) PM2.5 pattern, winter vs. monsoon, for the
station with the best hourly coverage (Darussalam), following the
diurnal-ribbon-plot style in Mahmood et al. 2019 (Figs 5-6) / Rahman et al.
2019 (Fig 6).

Run: python 04_direction2_seasonal_diurnal.py
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from qaqc_utils import CROSSWALK, clean_station_hourly, bangladesh_season

OUT_DIR = Path(__file__).resolve().parent / "outputs"
GROUND_DAILY_PATH = OUT_DIR / "ground_daily_clean.csv"
DIURNAL_STATION = "Darussalam"  # 62,548 hourly PM2.5 obs, the best coverage of the 10 stations

DIURNAL_ALL_STATIONS = True  # pool hourly data across all 10 stations for the diurnal analysis

SEASON_ORDER = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def analysis1_seasonal_distribution():
    print("=" * 60)
    print("RQ2, Analysis 1: seasonal distribution")
    print("=" * 60)

    daily = pd.read_csv(GROUND_DAILY_PATH, parse_dates=["date"])
    daily["season"] = daily["date"].dt.month.map(bangladesh_season)

    summary = daily.groupby("season")["pm25_mean"].agg(["mean", "std", "median", "count"]).reindex(SEASON_ORDER)
    print("\nSeasonal PM2.5 summary (pooled across 10 stations, daily means):")
    print(summary.to_string())
    summary.to_csv(OUT_DIR / "direction2_seasonal_summary.csv")

    winter = daily.loc[daily["season"] == "Winter", "pm25_mean"].dropna()
    monsoon = daily.loc[daily["season"] == "Monsoon", "pm25_mean"].dropna()
    kw_stat, kw_p = stats.kruskal(winter, monsoon)
    ratio = winter.mean() / monsoon.mean()
    print(f"\nWinter mean = {winter.mean():.1f} ug/m3, Monsoon mean = {monsoon.mean():.1f} ug/m3, "
          f"ratio = {ratio:.2f}x")
    print(f"Kruskal-Wallis winter vs monsoon: H = {kw_stat:.1f}, p = {kw_p:.2e}")

    print()
    print(f"Saved table: {OUT_DIR / 'direction2_seasonal_summary.csv'}")
    return summary


def analysis2_diurnal_pattern():
    scope_label = "all 10 stations pooled" if DIURNAL_ALL_STATIONS else DIURNAL_STATION
    print("\n" + "=" * 60)
    print(f"Direction 2, Analysis 2: diurnal pattern ({scope_label})")
    print("=" * 60)

    if DIURNAL_ALL_STATIONS:
        hourly = pd.concat(
            [clean_station_hourly(s)[0] for s in CROSSWALK], ignore_index=True
        )
    else:
        hourly, _ = clean_station_hourly(DIURNAL_STATION)
    hourly["hour"] = hourly["datetime"].dt.hour
    hourly["season"] = hourly["datetime"].dt.month.map(bangladesh_season)
    sub = hourly.loc[hourly["season"].isin(["Winter", "Monsoon"])].dropna(subset=["PM2.5_clean"])

    def hourly_stats(group):
        g = group.groupby("hour")["PM2.5_clean"]
        mean = g.mean()
        se = g.std() / np.sqrt(g.count())
        ci95 = 1.96 * se
        return mean, ci95

    fig, ax = plt.subplots(figsize=(8, 5.2))
    peak_info = {}
    for season, color in [("Winter", "#2b6cb0"), ("Monsoon", "#d97706")]:
        grp = sub.loc[sub["season"] == season]
        mean, ci95 = hourly_stats(grp)
        mean, ci95 = mean.reindex(range(24)), ci95.reindex(range(24))
        ax.plot(mean.index, mean.values, color=color, linewidth=2, label=f"{season} (n={grp['PM2.5_clean'].notna().sum():,} obs)")
        ax.fill_between(mean.index, mean - ci95, mean + ci95, color=color, alpha=0.2)
        peak_hour = mean.idxmax()
        peak_info[season] = (peak_hour, mean.max())
        print(f"{season}: peak hour = {peak_hour}:00, peak mean PM2.5 = {mean.max():.1f} ug/m3, "
              f"trough = {mean.min():.1f} ug/m3 at hour {mean.idxmin()}:00")

    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Mean PM2.5 (µg/m³) ± 95% CI")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(0, 23)
    ax.set_title(f"Diurnal PM2.5 pattern ({scope_label})\n"
                 "winter vs. monsoon", fontweight="bold", fontsize=11)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.9)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_diurnal_pattern.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {OUT_DIR / 'fig_diurnal_pattern.png'}")

    pd.DataFrame([
        dict(season=s, peak_hour=h, peak_pm25=v) for s, (h, v) in peak_info.items()
    ]).to_csv(OUT_DIR / "direction2_diurnal_summary.csv", index=False)
    print(f"Saved table: {OUT_DIR / 'direction2_diurnal_summary.csv'}")


def main():
    analysis1_seasonal_distribution()
    analysis2_diurnal_pattern()


if __name__ == "__main__":
    main()
