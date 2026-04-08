from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODEL_COLUMNS = ["climatology", "persistence", "swe_linear", "flow_ar_linear", "antecedent_linear", "gradient_boosting"]


def _metric_row(frame: pd.DataFrame, truth_col: str, pred_col: str, split_name: str, gauge_id: str | None = None) -> dict:
    clean = frame[[truth_col, pred_col]].dropna()
    if clean.empty:
        return {
            "split": split_name,
            "gauge_id": gauge_id or "ALL",
            "model": pred_col,
            "rmse": np.nan,
            "mae": np.nan,
            "r2": np.nan,
        }
    truth = clean[truth_col]
    pred = clean[pred_col]
    rmse = float(np.sqrt(mean_squared_error(truth, pred)))
    mae = float(mean_absolute_error(truth, pred))
    r2 = float(r2_score(truth, pred))
    return {
        "split": split_name,
        "gauge_id": gauge_id or "ALL",
        "model": pred_col,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def evaluate_predictions(predictions: dict[str, pd.DataFrame], target_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    gauge_rows = []

    for split_name, frame in predictions.items():
        for model_col in MODEL_COLUMNS:
            overall_rows.append(_metric_row(frame, target_col, model_col, split_name))
            for gauge_id, group in frame.groupby("gauge_id"):
                if len(group) > 1:
                    gauge_rows.append(_metric_row(group, target_col, model_col, split_name, gauge_id))

    overall = pd.DataFrame(overall_rows)
    per_gauge = pd.DataFrame(gauge_rows)

    test_rmse = overall.pivot(index="split", columns="model", values="rmse").reset_index()
    if "test" in test_rmse["split"].values:
        test_slice = test_rmse[test_rmse["split"] == "test"].iloc[0]
        for baseline in ["climatology", "persistence", "flow_ar_linear", "antecedent_linear", "swe_linear"]:
            overall.loc[
                (overall["split"] == "test") & (overall["model"] == "gradient_boosting"),
                f"skill_vs_{baseline}",
            ] = 1.0 - (test_slice["gradient_boosting"] / test_slice[baseline])

    return overall, per_gauge


def write_evaluation_outputs(
    settings: dict,
    horizon: int,
    predictions: dict[str, pd.DataFrame],
    overall_metrics: pd.DataFrame,
    per_gauge_metrics: pd.DataFrame,
) -> dict[str, Path]:
    output_dir = Path(settings["paths"]["outputs_dir"])
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    prediction_path = tables_dir / f"predictions_h{horizon}.csv"
    overall_path = tables_dir / f"metrics_overall_h{horizon}.csv"
    gauge_path = tables_dir / f"metrics_by_gauge_h{horizon}.csv"

    pd.concat(predictions.values(), ignore_index=True).to_csv(prediction_path, index=False)
    overall_metrics.to_csv(overall_path, index=False)
    per_gauge_metrics.to_csv(gauge_path, index=False)
    print(f"Saved evaluation tables for h={horizon} to {tables_dir}")

    return {
        "predictions": prediction_path,
        "overall_metrics": overall_path,
        "per_gauge_metrics": gauge_path,
    }


def write_logo_outputs(
    settings: dict,
    horizon: int,
    predictions: pd.DataFrame,
    overall_metrics: pd.DataFrame,
    per_gauge_metrics: pd.DataFrame,
    summary: pd.DataFrame,
) -> dict[str, Path]:
    output_dir = Path(settings["paths"]["outputs_dir"])
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    prediction_path = tables_dir / f"predictions_logo_h{horizon}.csv"
    overall_path = tables_dir / f"metrics_overall_logo_h{horizon}.csv"
    gauge_path = tables_dir / f"metrics_by_gauge_logo_h{horizon}.csv"
    summary_path = tables_dir / f"logo_split_summary_h{horizon}.csv"

    predictions.to_csv(prediction_path, index=False)
    overall_metrics.to_csv(overall_path, index=False)
    per_gauge_metrics.to_csv(gauge_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved leave-one-gauge-out tables for h={horizon} to {tables_dir}")

    return {
        "predictions": prediction_path,
        "overall_metrics": overall_path,
        "per_gauge_metrics": gauge_path,
        "summary": summary_path,
    }
