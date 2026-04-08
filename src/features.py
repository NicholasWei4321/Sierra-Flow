from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common import water_year


def _add_lags(frame: pd.DataFrame, group_col: str, columns: list[str], lag_weeks: int) -> pd.DataFrame:
    enriched = frame.sort_values([group_col, "date"]).copy()
    for column in columns:
        for lag in range(lag_weeks):
            enriched[f"{column}_lag_{lag}"] = enriched.groupby(group_col)[column].shift(lag)
    return enriched


def build_modeling_dataset(settings: dict) -> Path:
    processed_dir = Path(settings["paths"]["processed_dir"])
    lag_weeks = int(settings["modeling"]["lag_weeks"])
    horizons = settings["modeling"]["horizons"]

    print("Building lagged modeling dataset...")
    streamflow = pd.read_csv(processed_dir / "weekly_streamflow.csv", parse_dates=["date"])
    gauge_swe = pd.read_csv(processed_dir / "weekly_gauge_swe.csv", parse_dates=["date"])
    met = pd.read_csv(processed_dir / "weekly_meteorology.csv", parse_dates=["date"])

    dataset = streamflow.merge(gauge_swe, on=["gauge_id", "date"], how="left").merge(met, on=["gauge_id", "date"], how="left")
    dataset["water_year"] = water_year(dataset["date"])
    dataset["week_of_year"] = dataset["date"].dt.isocalendar().week.astype(int)
    dataset["swe_running_max"] = dataset.groupby(["gauge_id", "water_year"])["swe_mean"].cummax()

    lag_columns = ["swe_mean", "precip_mm", "tmean_c", "streamflow", "swe_running_max"]
    dataset = _add_lags(dataset, "gauge_id", lag_columns, lag_weeks)

    for horizon in horizons:
        dataset[f"target_t_plus_{horizon}"] = dataset.groupby("gauge_id")["streamflow"].shift(-horizon)

    dataset = dataset.sort_values(["gauge_id", "date"]).reset_index(drop=True)
    output_path = processed_dir / "modeling_dataset.csv"
    dataset.to_csv(output_path, index=False)
    print(f"Saved modeling dataset to {output_path}")
    return output_path
