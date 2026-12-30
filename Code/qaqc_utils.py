"""
Shared QA/QC utilities for the DoE CAMS ground station data.

Used by:
  - 01_qaqc_ground_data.py (daily aggregation, for Direction 1)
  - 04_direction2_seasonal_diurnal.py (needs hourly-level data for the
    diurnal analysis, which daily aggregation would otherwise discard)

QA/QC rules applied, following
Mahmood et al. 2019 (same DoE network): two-layout datetime reconstruction,
duplicate-timestamp resolution, blank-row removal, PM2.5>PM10 flagging,
extreme-value capping, 75%-daily-completeness threshold.
"""
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "Datasets"
EXCEL_PATH = DATA_DIR / "DoE CAMS Air Qualtiy Data.xlsx"

# CAMS sheet name -> AOD CSV column name (10 stations with an AOD match;
# Gazipur and the 4 short-record stations Rangpur/Mymansingh/Cumilla/Narsingdi
# have no AOD column, so they are out of scope for this analysis).
CROSSWALK = {
    "BARC": "Farmgate",
    "Darussalam": "Darus Salam",
    "Narayonganj": "Khanpur",
    "TV st-Chittagong": "Khulshi",
    "Agrabad Chittagong": "Agrabad",
    "Sylhet": "Red Crescent Office",
    "Khulna": "Baira",
    "Rajshahi": "Sopura",
    "Barishal": "Uttar Bagura Road",
    "Savar": "East Chandana",
}

PM25_EXTREME_CAP = 1000.0  # ug/m3
DAILY_COMPLETENESS = 0.75  # Mahmood et al. 2019 rule: >=75% of 24 hourly values required


def build_datetime(df):
    """Combine the Date (mixed real-datetime / DD-MM-YYYY text) and Time
    ('01:00'-'24:00', or blank when Date already carries the full timestamp)
    columns into one clean datetime column."""
    date_raw = df["Date"]
    time_raw = df["Time"]
    time_str = time_raw.astype(str).str.strip()

    is_str_date = date_raw.apply(lambda v: isinstance(v, str))
    date_part = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    date_part[~is_str_date] = pd.to_datetime(date_raw[~is_str_date]).dt.normalize()
    date_part[is_str_date] = pd.to_datetime(date_raw[is_str_date], dayfirst=True, errors="coerce")

    has_time = time_raw.notna() & time_str.str.contains(":", na=False)

    hour = pd.to_numeric(time_str.where(has_time).str.split(":").str[0], errors="coerce")
    is_24 = hour == 24
    hour = hour.where(~is_24, 0)
    dt_from_time = date_part + pd.to_timedelta(hour, unit="h")
    dt_from_time[is_24] = dt_from_time[is_24] + pd.Timedelta(days=1)

    dt_from_date = pd.to_datetime(date_raw.where(~is_str_date))

    dt = dt_from_time.where(has_time, dt_from_date)
    return dt


def clean_station_hourly(sheet_name):
    """Return (hourly_df, stats) for one station. hourly_df has columns:
    datetime, station, PM2.5_clean, RH_num, Temp_num, WS_num."""
    raw = pd.read_excel(EXCEL_PATH, sheet_name=sheet_name, header=1)
    raw = raw.iloc[1:].reset_index(drop=True)  # drop the units row
    n_read = len(raw)

    raw["datetime"] = build_datetime(raw)

    data_cols = [c for c in raw.columns if c not in ("Date", "Time", "datetime")]
    fully_blank = raw[data_cols].isna().all(axis=1)
    n_blank = int(fully_blank.sum())
    df = raw.loc[~fully_blank].copy()

    n_bad_dt = int(df["datetime"].isna().sum())
    df = df.dropna(subset=["datetime"])

    df = df.sort_values("datetime")
    dup_mask = df.duplicated(subset="datetime", keep=False)
    n_dup_rows = int(dup_mask.sum())
    if n_dup_rows:
        df["_nonnull"] = df[data_cols].notna().sum(axis=1)
        df = df.sort_values(["datetime", "_nonnull"]).drop_duplicates(subset="datetime", keep="last")
        df = df.drop(columns="_nonnull")

    pm25 = pd.to_numeric(df["PM2.5"], errors="coerce")
    pm10 = pd.to_numeric(df["PM10"], errors="coerce")
    n_total_pm25 = int(pm25.notna().sum())

    exceeds_pm10 = pm25 > pm10
    n_pm_violation = int(exceeds_pm10.sum())
    pm25 = pm25.mask(exceeds_pm10)

    is_extreme = pm25 > PM25_EXTREME_CAP
    n_extreme = int(is_extreme.sum())
    pm25 = pm25.mask(is_extreme)

    df["PM2.5_clean"] = pm25
    df["RH_num"] = pd.to_numeric(df.get("RH"), errors="coerce")
    df["Temp_num"] = pd.to_numeric(df.get("Temperature"), errors="coerce")
    df["WS_num"] = pd.to_numeric(df.get("Wind Speed"), errors="coerce")
    df["station"] = sheet_name

    stats = dict(
        station=sheet_name,
        rows_read=n_read,
        blank_rows_dropped=n_blank,
        bad_datetime_dropped=n_bad_dt,
        duplicate_timestamp_rows=n_dup_rows,
        hourly_pm25_obs=n_total_pm25,
        pm25_gt_pm10_flagged=n_pm_violation,
        extreme_pm25_flagged=n_extreme,
    )

    hourly = df[["datetime", "station", "PM2.5_clean", "RH_num", "Temp_num", "WS_num"]].reset_index(drop=True)
    return hourly, stats


def daily_from_hourly(hourly, station_name):
    """Aggregate an hourly-clean dataframe (from clean_station_hourly) to
    daily means, applying the 75%-completeness threshold."""
    h = hourly.copy()
    h["date_only"] = h["datetime"].dt.normalize()
    daily = h.groupby("date_only").agg(
        pm25_mean=("PM2.5_clean", "mean"),
        pm25_n=("PM2.5_clean", "count"),
        rh_mean=("RH_num", "mean"),
        temp_mean=("Temp_num", "mean"),
        ws_mean=("WS_num", "mean"),
    )
    n_days_total = len(daily)
    valid = daily["pm25_n"] >= DAILY_COMPLETENESS * 24
    n_days_valid = int(valid.sum())
    daily_clean = daily.loc[valid, ["pm25_mean", "rh_mean", "temp_mean", "ws_mean"]].reset_index()
    daily_clean = daily_clean.rename(columns={"date_only": "date"})
    daily_clean["station"] = station_name
    stats = dict(calendar_days_spanned=n_days_total, days_meeting_75pct_completeness=n_days_valid)
    return daily_clean, stats


def bangladesh_season(month):
    """4-season convention
    (Rahman et al. 2019/2020, Pavel et al. 2021): winter Dec-Feb,
    pre-monsoon Mar-May, monsoon Jun-Sep, post-monsoon Oct-Nov."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre-monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-monsoon"


def dry_wet_season(month):
    """2-season operational split used in Rana et al. 2016:
    dry = Nov-Apr, wet = May-Oct."""
    return "Dry (Nov-Apr)" if month in (11, 12, 1, 2, 3, 4) else "Wet (May-Oct)"
