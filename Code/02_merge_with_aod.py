"""
Step 3: Merge the QA/QC'd daily ground PM2.5 (+ meteorology) with the daily
MODIS AOD file, on (station, date), to build the analysis-ready dataset for
the regression progression.

Run: python 02_merge_with_aod.py
"""
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "Datasets"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

AOD_PATH = DATA_DIR / "AOD-14-21-daywise.csv"
GROUND_PATH = OUT_DIR / "ground_daily_clean.csv"


def main():
    ground = pd.read_csv(GROUND_PATH, parse_dates=["date"])

    aod_wide = pd.read_csv(AOD_PATH, encoding="utf-8-sig")
    aod_wide["date"] = pd.to_datetime(aod_wide["Time"], dayfirst=True)
    aod_sites = [c for c in aod_wide.columns if c not in ("Time", "month", "year", "date")]
    aod_long = aod_wide.melt(id_vars="date", value_vars=aod_sites, var_name="aod_site", value_name="aod")

    merged = ground.merge(aod_long, on=["aod_site", "date"], how="left")

    n_ground_days = len(merged)
    n_aod_present = merged["aod"].notna().sum()
    n_complete = merged.dropna(subset=["aod", "pm25_mean"]).shape[0]

    merged.to_csv(OUT_DIR / "analysis_dataset_full.csv", index=False)
    complete = merged.dropna(subset=["aod", "pm25_mean"])
    complete.to_csv(OUT_DIR / "analysis_dataset_complete_cases.csv", index=False)

    print("Per-station merge summary:")
    per_station = merged.groupby("station").agg(
        ground_days=("pm25_mean", "size"),
        aod_present=("aod", lambda s: s.notna().sum()),
        both_present=("aod", lambda s: (s.notna() & merged.loc[s.index, "pm25_mean"].notna()).sum()),
    )
    per_station["aod_missing_pct"] = (100 * (1 - per_station["aod_present"] / per_station["ground_days"])).round(1)
    pd.set_option("display.width", 160)
    print(per_station.to_string())

    print(f"\nTotal ground station-days (75%-complete PM2.5): {n_ground_days}")
    print(f"Of those, AOD present: {n_aod_present} ({100*n_aod_present/n_ground_days:.1f}%)")
    print(f"Complete cases (both PM2.5 and AOD present): {n_complete} ({100*n_complete/n_ground_days:.1f}%)")
    print(f"\nOutputs:")
    print(f"  {OUT_DIR / 'analysis_dataset_full.csv'} (all ground days, AOD merged where available)")
    print(f"  {OUT_DIR / 'analysis_dataset_complete_cases.csv'} (only rows with both PM2.5 and AOD)")


if __name__ == "__main__":
    main()
