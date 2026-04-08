from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path("outputs") / ".mpl-cache").resolve()))

import matplotlib.pyplot as plt
import pandas as pd


def plot_test_timeseries(
    predictions: pd.DataFrame,
    target_col: str,
    gauge_id: str,
    output_path: str | Path,
    model_columns: list[str] | None = None,
    title_prefix: str = "Observed vs predicted weekly streamflow",
) -> Path:
    subset = predictions[predictions["gauge_id"].astype(str) == str(gauge_id)].sort_values("date")
    if subset.empty:
        available = ", ".join(sorted(predictions["gauge_id"].astype(str).unique().tolist()))
        raise ValueError(f"No prediction rows found for gauge_id={gauge_id}. Available gauge_ids: {available}")
    path = Path(output_path)
    series_to_plot = model_columns or ["gradient_boosting", "climatology"]
    colors = {
        "gradient_boosting": "#d95f02",
        "antecedent_linear": "#1b9e77",
        "flow_ar_linear": "#7570b3",
        "persistence": "#66a61e",
        "climatology": "#7570b3",
        "swe_linear": "#e6ab02",
    }

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(subset["date"], subset[target_col], label="Observed", color="#1f2a44", linewidth=2.0)
    for column in series_to_plot:
        if column not in subset.columns:
            continue
        label = column.replace("_", " ").title()
        ax.plot(
            subset["date"],
            subset[column],
            label=label,
            color=colors.get(column, "#666666"),
            linewidth=1.6,
            alpha=0.95,
        )
    ax.set_title(f"{title_prefix}: gauge {gauge_id}")
    ax.set_ylabel("Streamflow (cfs)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_metric_bars(
    overall_metrics: pd.DataFrame,
    output_path: str | Path,
    split_name: str = "test",
    model_subset: list[str] | None = None,
    title: str | None = None,
) -> Path:
    subset = overall_metrics[overall_metrics["split"] == split_name].copy()
    if model_subset:
        subset = subset[subset["model"].isin(model_subset)]
    subset = subset.sort_values("rmse")
    path = Path(output_path)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    palette = ["#8da0cb", "#a6d854", "#ffd92f", "#66c2a5", "#fc8d62", "#e78ac3", "#a6761d"]
    colors = palette[: len(subset)]
    ax.bar(subset["model"], subset["rmse"], color=colors)
    ax.set_ylabel("RMSE")
    ax.set_title(title or f"Model comparison on {split_name} split")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_relative_rmse(
    overall_metrics: pd.DataFrame,
    output_path: str | Path,
    split_name: str,
    baseline_model: str,
    model_subset: list[str] | None = None,
    title: str | None = None,
) -> Path:
    subset = overall_metrics[overall_metrics["split"] == split_name].copy()
    if model_subset:
        subset = subset[subset["model"].isin(model_subset)]
    baseline_rows = subset[subset["model"] == baseline_model]
    if baseline_rows.empty:
        raise ValueError(f"Baseline model {baseline_model} not found for split {split_name}")
    baseline_rmse = float(baseline_rows["rmse"].iloc[0])
    subset["relative_rmse"] = subset["rmse"] / baseline_rmse
    subset = subset.sort_values("relative_rmse")
    path = Path(output_path)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    colors = ["#66c2a5" if model == baseline_model else "#8da0cb" for model in subset["model"]]
    ax.bar(subset["model"], subset["relative_rmse"], color=colors)
    ax.axhline(1.0, color="#444444", linewidth=1.0, linestyle="--")
    ax.set_ylabel(f"Relative RMSE vs {baseline_model}")
    ax.set_title(title or f"Relative RMSE on {split_name} split")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feature_importance(feature_columns: list[str], importances, output_path: str | Path, top_n: int = 12) -> Path:
    importance_frame = (
        pd.DataFrame({"feature": feature_columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .sort_values("importance")
    )
    path = Path(output_path)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.barh(importance_frame["feature"], importance_frame["importance"], color="#1b9e77")
    ax.set_title("Gradient boosting feature importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
