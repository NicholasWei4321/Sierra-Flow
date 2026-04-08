from __future__ import annotations

from pathlib import Path

from src.common import ensure_dir, load_yaml
from src.data_ingest import download_all_data
from src.evaluate import evaluate_predictions, write_evaluation_outputs, write_logo_outputs
from src.features import build_modeling_dataset
from src.preprocess import process_all
from src.train import run_leave_one_gauge_out, run_training_for_horizon
from src.visualize import plot_feature_importance, plot_metric_bars, plot_relative_rmse, plot_test_timeseries


def run_pipeline(config_path: str) -> dict:
    print(f"Loading config: {config_path}")
    settings = load_yaml(config_path)
    outputs_dir = ensure_dir(settings["paths"]["outputs_dir"])
    ensure_dir(outputs_dir / "figures")
    ensure_dir(outputs_dir / "tables")

    print("Starting data ingest...")
    raw_outputs = download_all_data(settings)
    print("Starting preprocessing...")
    processed_outputs = process_all(settings)
    print("Starting feature construction...")
    modeling_dataset = build_modeling_dataset(settings)

    run_horizons = settings["runtime"].get("run_horizons", settings["modeling"]["horizons"])
    core_plot_models = settings["runtime"].get(
        "core_plot_models",
        ["persistence", "flow_ar_linear", "antecedent_linear", "gradient_boosting"],
    )
    relative_baseline = settings["runtime"].get("relative_rmse_baseline", "antecedent_linear")
    results = {}
    for horizon in run_horizons:
        trained = run_training_for_horizon(settings, horizon)
        overall_metrics, per_gauge_metrics = evaluate_predictions(trained["predictions"], trained["target_col"])
        table_outputs = write_evaluation_outputs(
            settings,
            horizon,
            trained["predictions"],
            overall_metrics,
            per_gauge_metrics,
        )

        test_predictions = trained["predictions"]["test"]
        plot_gauge_id = settings["runtime"]["plot_gauge_id"]
        figures_dir = Path(settings["paths"]["outputs_dir"]) / "figures"
        print(f"Writing figures for {horizon}-week horizon...")
        ts_path = plot_test_timeseries(
            test_predictions,
            trained["target_col"],
            plot_gauge_id,
            figures_dir / f"test_timeseries_h{horizon}_{plot_gauge_id}.png",
        )
        bar_path = plot_metric_bars(overall_metrics, figures_dir / f"metric_comparison_h{horizon}.png")
        core_bar_path = plot_metric_bars(
            overall_metrics,
            figures_dir / f"metric_comparison_core_h{horizon}.png",
            model_subset=core_plot_models,
            title="Core model comparison on test split",
        )
        relative_bar_path = plot_relative_rmse(
            overall_metrics,
            figures_dir / f"relative_rmse_core_h{horizon}.png",
            split_name="test",
            baseline_model=relative_baseline,
            model_subset=core_plot_models,
            title="Relative RMSE on test split",
        )
        importance_path = plot_feature_importance(
            trained["design_columns"],
            trained["models"]["gradient_boosting"].feature_importances_,
            figures_dir / f"feature_importance_h{horizon}.png",
        )

        results[horizon] = {
            "training": trained,
            "tables": table_outputs,
            "figures": {
                "test_timeseries": ts_path,
                "metric_bars": bar_path,
                "core_metric_bars": core_bar_path,
                "relative_rmse": relative_bar_path,
                "feature_importance": importance_path,
            },
        }
        logo_results = run_leave_one_gauge_out(settings, horizon)
        logo_overall, logo_by_gauge = evaluate_predictions(logo_results["predictions"], logo_results["target_col"])
        logo_tables = write_logo_outputs(
            settings,
            horizon,
            logo_results["predictions"]["logo"],
            logo_overall,
            logo_by_gauge,
            logo_results["summary"],
        )
        logo_predictions = logo_results["predictions"]["logo"]
        logo_ts_path = plot_test_timeseries(
            logo_predictions,
            logo_results["target_col"],
            plot_gauge_id,
            figures_dir / f"logo_timeseries_h{horizon}_{plot_gauge_id}.png",
            model_columns=["gradient_boosting", "antecedent_linear", "flow_ar_linear"],
            title_prefix="Leave-one-gauge-out observed vs predicted weekly streamflow",
        )
        logo_core_bar_path = plot_metric_bars(
            logo_overall,
            figures_dir / f"metric_comparison_logo_core_h{horizon}.png",
            split_name="logo",
            model_subset=core_plot_models,
            title="Core model comparison on leave-one-gauge-out split",
        )
        logo_relative_bar_path = plot_relative_rmse(
            logo_overall,
            figures_dir / f"relative_rmse_logo_core_h{horizon}.png",
            split_name="logo",
            baseline_model=relative_baseline,
            model_subset=core_plot_models,
            title="Relative RMSE on leave-one-gauge-out split",
        )
        results[horizon]["leave_one_gauge_out"] = {
            "tables": logo_tables,
            "overall_metrics": logo_overall,
            "per_gauge_metrics": logo_by_gauge,
            "figures": {
                "timeseries": logo_ts_path,
                "core_metric_bars": logo_core_bar_path,
                "relative_rmse": logo_relative_bar_path,
            },
        }
        print(f"Finished horizon {horizon}")

    print("Pipeline complete.")
    return {
        "config": config_path,
        "raw_outputs": raw_outputs,
        "processed_outputs": processed_outputs,
        "modeling_dataset": modeling_dataset,
        "results": results,
    }
