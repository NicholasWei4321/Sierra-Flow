from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression


BASE_COLUMNS = ["date", "gauge_id", "week_of_year"]


@dataclass
class SplitFrames:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_dataset(settings: dict) -> pd.DataFrame:
    return pd.read_csv(Path(settings["paths"]["processed_dir"]) / "modeling_dataset.csv", parse_dates=["date"])


def split_dataset(dataset: pd.DataFrame, settings: dict, target_col: str) -> SplitFrames:
    split = settings["split"]
    frame = dataset.dropna(subset=[target_col]).copy()
    train = frame[frame["date"] <= pd.Timestamp(split["train_end"])].copy()
    val = frame[(frame["date"] > pd.Timestamp(split["train_end"])) & (frame["date"] <= pd.Timestamp(split["val_end"]))].copy()
    test = frame[(frame["date"] > pd.Timestamp(split["val_end"])) & (frame["date"] <= pd.Timestamp(split["test_end"]))].copy()
    return SplitFrames(train=train, val=val, test=test)


def make_feature_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    design = frame[feature_columns + ["gauge_id"]].copy()
    design = pd.get_dummies(design, columns=["gauge_id"], drop_first=False)
    return design.fillna(0.0)


def feature_columns_for_model(
    dataset: pd.DataFrame,
    minimal: bool = False,
    antecedent: bool = False,
    flow_only: bool = False,
) -> list[str]:
    if minimal:
        return ["swe_mean_lag_0"]
    if flow_only:
        candidate_columns = [
            "streamflow_lag_0",
            "streamflow_lag_1",
            "streamflow_lag_2",
            "streamflow_lag_3",
            "week_of_year",
        ]
        return [column for column in candidate_columns if column in dataset.columns]
    if antecedent:
        candidate_columns = [
            "swe_mean_lag_0",
            "swe_mean_lag_1",
            "streamflow_lag_0",
            "streamflow_lag_1",
            "precip_mm_lag_0",
            "precip_mm_lag_1",
            "tmean_c_lag_0",
            "tmean_c_lag_1",
            "week_of_year",
        ]
        return [column for column in candidate_columns if column in dataset.columns]
    prefixes = (
        "swe_mean_lag_",
        "precip_mm_lag_",
        "tmean_c_lag_",
        "streamflow_lag_",
        "swe_running_max_lag_",
    )
    return sorted([column for column in dataset.columns if column.startswith(prefixes)]) + ["week_of_year"]


def fit_climatology(train: pd.DataFrame, target_col: str) -> pd.DataFrame:
    climatology = (
        train.groupby(["gauge_id", "week_of_year"])[target_col]
        .mean()
        .reset_index()
        .rename(columns={target_col: "prediction"})
    )
    fallback = train.groupby("gauge_id")[target_col].mean().rename("gauge_mean").reset_index()
    global_mean = float(train[target_col].mean())
    climatology = climatology.merge(fallback, on="gauge_id", how="left")
    climatology["global_mean"] = global_mean
    return climatology


def predict_climatology(model: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    merged = frame[["gauge_id", "week_of_year"]].merge(model, on=["gauge_id", "week_of_year"], how="left")
    global_mean = float(model["global_mean"].iloc[0]) if "global_mean" in model.columns and not model.empty else 0.0
    return merged["prediction"].fillna(merged["gauge_mean"]).fillna(global_mean).to_numpy()


def predict_persistence(frame: pd.DataFrame) -> np.ndarray:
    return frame["streamflow_lag_0"].fillna(0.0).clip(lower=0.0).to_numpy()


def fit_linear_baseline(train: pd.DataFrame, target_col: str, feature_cols: list[str]) -> LinearRegression:
    model = LinearRegression()
    model.fit(train[feature_cols].fillna(0.0), train[target_col])
    return model


def fit_main_model(train: pd.DataFrame, target_col: str, feature_cols: list[str]) -> GradientBoostingRegressor:
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        random_state=42,
        loss="squared_error",
    )
    X_train = make_feature_matrix(train, feature_cols)
    model.fit(X_train, train[target_col])
    return model


def predict_linear(model: LinearRegression, frame: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    predictions = model.predict(frame[feature_cols].fillna(0.0))
    return np.clip(predictions, a_min=0.0, a_max=None)


def predict_main(model: GradientBoostingRegressor, train: pd.DataFrame, frame: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    train_matrix = make_feature_matrix(train, feature_cols)
    frame_matrix = make_feature_matrix(frame, feature_cols)
    frame_matrix = frame_matrix.reindex(columns=train_matrix.columns, fill_value=0.0)
    predictions = model.predict(frame_matrix)
    return np.clip(predictions, a_min=0.0, a_max=None)


def _fit_models(train: pd.DataFrame, target_col: str, dataset: pd.DataFrame) -> tuple[dict[str, object], list[str], list[str], list[str], list[str]]:
    swe_only_cols = feature_columns_for_model(dataset, minimal=True)
    flow_only_cols = feature_columns_for_model(dataset, flow_only=True)
    antecedent_cols = feature_columns_for_model(dataset, antecedent=True)
    full_cols = feature_columns_for_model(dataset)

    models = {
        "climatology": fit_climatology(train, target_col),
        "persistence": None,
        "swe_linear": fit_linear_baseline(train, target_col, swe_only_cols),
        "flow_ar_linear": fit_linear_baseline(train, target_col, flow_only_cols),
        "antecedent_linear": fit_linear_baseline(train, target_col, antecedent_cols),
        "gradient_boosting": fit_main_model(train, target_col, full_cols),
    }
    return models, swe_only_cols, flow_only_cols, antecedent_cols, full_cols


def _predict_frame(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    target_col: str,
    horizon: int,
    models: dict[str, object],
    swe_only_cols: list[str],
    flow_only_cols: list[str],
    antecedent_cols: list[str],
    full_cols: list[str],
) -> pd.DataFrame:
    split_predictions = frame[BASE_COLUMNS + [target_col]].copy()
    split_predictions["climatology"] = predict_climatology(models["climatology"], frame)
    split_predictions["persistence"] = predict_persistence(frame)
    split_predictions["swe_linear"] = predict_linear(models["swe_linear"], frame, swe_only_cols)
    split_predictions["flow_ar_linear"] = predict_linear(models["flow_ar_linear"], frame, flow_only_cols)
    split_predictions["antecedent_linear"] = predict_linear(models["antecedent_linear"], frame, antecedent_cols)
    split_predictions["gradient_boosting"] = predict_main(models["gradient_boosting"], train, frame, full_cols)
    split_predictions["horizon_weeks"] = horizon
    return split_predictions


def run_training_for_horizon(settings: dict, horizon: int) -> dict[str, object]:
    dataset = load_dataset(settings)
    target_col = f"target_t_plus_{horizon}"
    print(f"Training models for {horizon}-week horizon...")
    splits = split_dataset(dataset, settings, target_col)

    models, swe_only_cols, flow_only_cols, antecedent_cols, full_cols = _fit_models(splits.train, target_col, dataset)
    print(
        "Finished training "
        f"(train={len(splits.train)}, val={len(splits.val)}, test={len(splits.test)})"
    )
    design_columns = make_feature_matrix(splits.train, full_cols).columns.tolist()

    predictions = {}
    for split_name, frame in {"val": splits.val, "test": splits.test}.items():
        predictions[split_name] = _predict_frame(
            frame,
            splits.train,
            target_col,
            horizon,
            models,
            swe_only_cols,
            flow_only_cols,
            antecedent_cols,
            full_cols,
        )

    return {
        "horizon": horizon,
        "target_col": target_col,
        "splits": splits,
        "models": models,
        "feature_columns": full_cols,
        "design_columns": design_columns,
        "predictions": predictions,
    }


def run_leave_one_gauge_out(settings: dict, horizon: int) -> dict[str, object]:
    dataset = load_dataset(settings)
    target_col = f"target_t_plus_{horizon}"
    split = settings["split"]
    frame = dataset.dropna(subset=[target_col]).copy()
    frame = frame[frame["date"] <= pd.Timestamp(split["test_end"])].copy()

    print(f"Running leave-one-gauge-out evaluation for {horizon}-week horizon...")
    gauge_predictions: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    design_columns: list[str] = []

    for gauge_id in sorted(frame["gauge_id"].unique()):
        train = frame[frame["gauge_id"] != gauge_id].copy()
        test = frame[frame["gauge_id"] == gauge_id].copy()
        if train.empty or test.empty:
            continue

        models, swe_only_cols, flow_only_cols, antecedent_cols, full_cols = _fit_models(train, target_col, dataset)
        if not design_columns:
            design_columns = make_feature_matrix(train, full_cols).columns.tolist()
        preds = _predict_frame(
            test,
            train,
            target_col,
            horizon,
            models,
            swe_only_cols,
            flow_only_cols,
            antecedent_cols,
            full_cols,
        )
        preds["evaluation_mode"] = "leave_one_gauge_out"
        gauge_predictions.append(preds)
        summary_rows.append({"held_out_gauge_id": gauge_id, "train_rows": len(train), "test_rows": len(test)})

    prediction_frame = pd.concat(gauge_predictions, ignore_index=True)
    summary_frame = pd.DataFrame(summary_rows)
    return {
        "horizon": horizon,
        "target_col": target_col,
        "predictions": {"logo": prediction_frame},
        "summary": summary_frame,
        "design_columns": design_columns,
    }
