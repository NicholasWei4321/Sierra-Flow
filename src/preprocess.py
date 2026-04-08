from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common import ensure_dir, load_yaml, water_year
from src.data_ingest import load_gauge_station_map


def _weekly_mean(frame: pd.DataFrame, value_col: str, group_col: str, freq: str) -> pd.DataFrame:
    return (
        frame.dropna(subset=["date"])
        .set_index("date")
        .groupby(group_col)[value_col]
        .resample(freq)
        .mean()
        .reset_index()
    )


def aggregate_weekly_streamflow(daily_streamflow: pd.DataFrame, freq: str) -> pd.DataFrame:
    weekly = _weekly_mean(daily_streamflow, "streamflow_cfs", "gauge_id", freq)
    weekly["water_year"] = water_year(weekly["date"])
    return weekly.rename(columns={"streamflow_cfs": "streamflow"})


def aggregate_weekly_swe(daily_swe: pd.DataFrame, freq: str) -> pd.DataFrame:
    weekly = _weekly_mean(daily_swe, "swe_in", "station_id", freq)
    weekly["water_year"] = water_year(weekly["date"])
    return weekly.rename(columns={"swe_in": "swe"})


def aggregate_weekly_meteorology(daily_met: pd.DataFrame, freq: str) -> pd.DataFrame:
    daily_met = daily_met.dropna(subset=["date"]).copy()
    grouped = daily_met.set_index("date").groupby("location_id")
    precip = grouped["precip_mm"].resample(freq).sum().reset_index()
    tmean = grouped["tmean_c"].resample(freq).mean().reset_index()
    tmin = grouped["tmin_c"].resample(freq).mean().reset_index()
    tmax = grouped["tmax_c"].resample(freq).mean().reset_index()

    weekly = precip.merge(tmean, on=["location_id", "date"]).merge(tmin, on=["location_id", "date"]).merge(
        tmax, on=["location_id", "date"]
    )
    weekly["water_year"] = water_year(weekly["date"])
    return weekly.rename(columns={"location_id": "gauge_id"})


def build_gauge_level_swe(weekly_swe: pd.DataFrame, gauge_map: pd.DataFrame) -> pd.DataFrame:
    records = []
    station_lookup = weekly_swe.rename(columns={"station_id": "snow_station_id"})

    for row in gauge_map.itertuples(index=False):
        primary = station_lookup[station_lookup["snow_station_id"] == row.primary_snow_station_id][
            ["date", "swe"]
        ].rename(columns={"swe": "swe_primary"})

        merged = primary.copy()
        if row.secondary_snow_station_id:
            secondary = station_lookup[station_lookup["snow_station_id"] == row.secondary_snow_station_id][
                ["date", "swe"]
            ].rename(columns={"swe": "swe_secondary"})
            merged = merged.merge(secondary, on="date", how="outer")
        else:
            merged["swe_secondary"] = np.nan

        merged["gauge_id"] = row.gauge_id
        merged["primary_station_id"] = row.primary_snow_station_id
        merged["secondary_station_id"] = row.secondary_snow_station_id
        merged["swe_mean"] = merged[["swe_primary", "swe_secondary"]].mean(axis=1, skipna=True)
        records.append(merged)

    gauge_swe = pd.concat(records, ignore_index=True)
    gauge_swe["water_year"] = water_year(pd.to_datetime(gauge_swe["date"]))
    return gauge_swe.sort_values(["gauge_id", "date"]).reset_index(drop=True)


def process_all(settings: dict) -> dict[str, Path]:
    raw_dir = Path(settings["paths"]["raw_dir"])
    processed_dir = ensure_dir(settings["paths"]["processed_dir"])
    gauge_map = load_gauge_station_map(settings["paths"]["gauge_station_map"])
    freq = settings["weekly"]["freq"]

    daily_streamflow = pd.read_csv(raw_dir / "daily_streamflow.csv", parse_dates=["date"])
    daily_swe = pd.read_csv(raw_dir / "daily_swe.csv", parse_dates=["date"])
    daily_met = pd.read_csv(raw_dir / "daily_gridmet.csv", parse_dates=["date"])

    print("Aggregating daily inputs to weekly tables...")
    weekly_streamflow = aggregate_weekly_streamflow(daily_streamflow, freq)
    weekly_swe = aggregate_weekly_swe(daily_swe, freq)
    weekly_met = aggregate_weekly_meteorology(daily_met, freq)
    gauge_swe = build_gauge_level_swe(weekly_swe, gauge_map)

    outputs = {
        "weekly_streamflow": processed_dir / "weekly_streamflow.csv",
        "weekly_swe": processed_dir / "weekly_swe.csv",
        "weekly_meteorology": processed_dir / "weekly_meteorology.csv",
        "weekly_gauge_swe": processed_dir / "weekly_gauge_swe.csv",
    }

    weekly_streamflow.to_csv(outputs["weekly_streamflow"], index=False)
    weekly_swe.to_csv(outputs["weekly_swe"], index=False)
    weekly_met.to_csv(outputs["weekly_meteorology"], index=False)
    gauge_swe.to_csv(outputs["weekly_gauge_swe"], index=False)
    print(f"Saved weekly processed tables to {processed_dir}")
    return outputs
