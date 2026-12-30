"""
Step 2: QA/QC the DoE CAMS ground station data for the 10 AOD-matched stations.

Produces one clean daily-mean PM2.5 (+ RH, temperature, wind speed) series per
station. QA/QC logic lives in qaqc_utils.py (shared with the Direction 2
diurnal analysis, which needs the hourly-level data before daily aggregation).

Run: python 01_qaqc_ground_data.py
"""
import pandas as pd
from pathlib import Path
from qaqc_utils import CROSSWALK, clean_station_hourly, daily_from_hourly

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def qaqc_station(sheet_name):
    hourly, hourly_stats = clean_station_hourly(sheet_name)
    daily_clean, daily_stats = daily_from_hourly(hourly, sheet_name)
    stats = {**hourly_stats, **daily_stats}
    return daily_clean, stats


def main():
    all_daily = []
    all_stats = []
    for sheet_name in CROSSWALK:
        daily_clean, stats = qaqc_station(sheet_name)
        daily_clean["aod_site"] = CROSSWALK[sheet_name]
        all_daily.append(daily_clean)
        all_stats.append(stats)

    daily_df = pd.concat(all_daily, ignore_index=True)
    stats_df = pd.DataFrame(all_stats)

    daily_df.to_csv(OUT_DIR / "ground_daily_clean.csv", index=False)
    stats_df.to_csv(OUT_DIR / "qaqc_summary.csv", index=False)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print(stats_df.to_string(index=False))
    print(f"\nTotal clean station-days written: {len(daily_df)}")
    print(f"Output: {OUT_DIR / 'ground_daily_clean.csv'}")


if __name__ == "__main__":
    main()
