from __future__ import annotations

from pathlib import Path
import copy
import json
import math
import random
import sys
import os
import platform
import sklearn

# Training/CLI mode must never initialize a GUI toolkit. On Windows the default
# Matplotlib backend can be TkAgg; Tk objects created during parallel training
# may then be destroyed from a worker thread at interpreter shutdown.
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg", force=True)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from data import FEATURE_COLUMNS, TARGETS, make_model_features, write_processed_dataset, dataset_fingerprint
from models import build_model

SEED = 42
MODEL_NAMES = ["RandomForest", "CompactMLP", "DeepMLP"]
TARGET_NAMES = list(TARGETS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


def make_splits(data: pd.DataFrame, strategy: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(data))
    if strategy == "random_stratified":
        train_val, test = train_test_split(
            idx, test_size=0.20, random_state=SEED,
            stratify=data["Model"].to_numpy(),
        )
        train, val = train_test_split(
            train_val, test_size=0.1875, random_state=SEED + 1,
            stratify=data.iloc[train_val]["Model"].to_numpy(),
        )
        return np.asarray(train), np.asarray(val), np.asarray(test)

    if strategy == "unseen_condition":
        groups = data["Generation_Condition"].astype(str).to_numpy()
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        train_val_rel, test_rel = next(gss1.split(idx, groups=groups))
        train_val = idx[train_val_rel]
        test = idx[test_rel]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1875, random_state=SEED + 1)
        train_rel, val_rel = next(gss2.split(train_val, groups=groups[train_val]))
        train = train_val[train_rel]
        val = train_val[val_rel]
        return np.asarray(train), np.asarray(val), np.asarray(test)

    raise ValueError(f"Unknown split strategy: {strategy}")


def transform_target(values: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.log1p(np.maximum(values, 0.0)) if transform == "log1p" else values


def inverse_target(values: np.ndarray, transform: str, target: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    result = np.expm1(np.clip(values, -10, 25)) if transform == "log1p" else values
    result = np.maximum(result, 0.0)
    if target == "Reduction_Percent":
        result = np.clip(result, 0.0, 100.0)
    return result


def enforce_physical_bounds(predictions: np.ndarray, target: str, rows: pd.DataFrame) -> np.ndarray:
    """Apply known physical bounds for the two bounded MOHO targets."""
    pred = np.maximum(np.asarray(predictions, dtype=float), 0.0)
    if target == "RemovedEdges":
        pred = np.minimum(pred, rows["Edges"].to_numpy(dtype=float))
    elif target == "ReducedValue":
        pred = np.minimum(pred, rows["FullAmount"].to_numpy(dtype=float))
    elif target == "Reduction_Percent":
        pred = np.clip(pred, 0.0, 100.0)
    return pred


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "MedianAE": float(np.median(np.abs(np.asarray(y_true) - np.asarray(y_pred)))),
    }


def train_torch_model(
    model_name: str,
    X_train: np.ndarray,
    y_train_t: np.ndarray,
    X_val: np.ndarray,
    y_val_t: np.ndarray,
    target: str,
    transform: str,
    learning_rate: float = 1e-3,
    max_epochs: int = 200,
    patience: int = 20,
) -> tuple[nn.Module, list[dict[str, float]], int]:
    # Full-batch training is efficient and stable for this small tabular dataset.
    set_seed(SEED + (0 if model_name == "CompactMLP" else 100))
    model = build_model(model_name, X_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-5)
    loss_fn = nn.MSELoss()

    Xt = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y_train_t, dtype=torch.float32, device=DEVICE)
    Xv = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
    yv = torch.tensor(y_val_t, dtype=torch.float32, device=DEVICE)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred = model(Xt)
        train_loss = loss_fn(pred, yt)
        train_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xv), yv).item())
        train_value = float(train_loss.item())
        history.append({"epoch": epoch, "train_loss": train_value, "val_loss": val_loss})
        scheduler.step(val_loss)

        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def torch_predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        return model(x).detach().cpu().numpy().astype(float)


def plot_learning_curve(history: list[dict[str, float]], title: str, path: Path) -> None:
    if not history:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="Training loss")
    ax.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (transformed target space)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_plots(metrics: pd.DataFrame, predictions: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    # Test MAE comparison for each target and split.
    for split in metrics["Split"].unique():
        for target in metrics["Target"].unique():
            sub = metrics[(metrics["Split"] == split) & (metrics["Target"] == target)]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 4.8))
            ax.bar(sub["Architecture"], sub["MAE"])
            ax.set_ylabel("MAE")
            ax.set_title(f"Test MAE – {target} ({split})")
            ax.tick_params(axis="x", rotation=12)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(figures_dir / f"mae_{target}_{split}.png", dpi=180)
            plt.close(fig)

    # Prediction vs actual plots for all architectures in the primary split.
    for target in predictions["Target"].unique():
        sub = predictions[(predictions["Split"] == "random_stratified") & (predictions["Target"] == target)]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 6))
        for arch, g in sub.groupby("Architecture"):
            ax.scatter(g["Actual"], g["Predicted"], alpha=0.45, s=14, label=arch)
        lo = float(min(sub["Actual"].min(), sub["Predicted"].min()))
        hi = float(max(sub["Actual"].max(), sub["Predicted"].max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"Actual vs. predicted – {target}")
        ax.legend()
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(figures_dir / f"actual_vs_predicted_{target}.png", dpi=180)
        plt.close(fig)


def write_data_audit(data: pd.DataFrame, checks: pd.DataFrame, reports_dir: Path, raw_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_summary = data.groupby("Model").agg(
        Samples=("Sample_ID", "count"),
        Vertices_Min=("Vertices", "min"), Vertices_Max=("Vertices", "max"),
        Edges_Min=("Edges", "min"), Edges_Max=("Edges", "max"),
        M_Min=("M parameter", "min"), M_Max=("M parameter", "max"),
        Cycles_Mean=("CyclesFound", "mean"), Cycles_Median=("CyclesFound", "median"),
        Reduction_Mean=("Reduction_Percent", "mean"), Reduction_Median=("Reduction_Percent", "median"),
        RemovedEdges_Mean=("RemovedEdges", "mean"),
    ).reset_index()
    model_summary.to_csv(reports_dir / "dataset_summary_by_model.csv", sep=";", decimal=",", index=False)
    condition_summary = data.groupby(["Model", "Vertices", "M parameter"]).size().reset_index(name="Samples")
    condition_summary.to_csv(reports_dir / "sample_counts_by_condition.csv", sep=";", decimal=",", index=False)

    zero_rows = []
    for model, g in data.groupby("Model"):
        zero_rows.append({
            "Model": model,
            "Samples": len(g),
            "Zero_Cycles": int((g["CyclesFound"] == 0).sum()),
            "Zero_Cycles_Percent": float((g["CyclesFound"] == 0).mean() * 100),
            "Unique_Conditions": int(g["Generation_Condition"].nunique()),
            "Min_Repetitions_Per_Condition": int(g.groupby("Generation_Condition").size().min()),
            "Median_Repetitions_Per_Condition": float(g.groupby("Generation_Condition").size().median()),
            "Max_Repetitions_Per_Condition": int(g.groupby("Generation_Condition").size().max()),
        })
    pd.DataFrame(zero_rows).to_csv(reports_dir / "dataset_coverage.csv", sep=";", decimal=",", index=False)

    md = [
        "# Dataset audit",
        "",
        f"- Total valid rows: **{len(data):,}**",
        f"- Source files: {', '.join(sorted(p.name for p in raw_dir.glob('*.csv')))}",
        f"- Graph families: {', '.join(sorted(data['Model'].unique()))}",
        f"- Distinct generation conditions (Model × Vertices × M): **{data['Generation_Condition'].nunique()}**",
        "",
        "## Source mapping",
        "| File | Graph family | Rows in CSV | Workbook register note |",
        "|---|---:|---:|---:|",
        "| 12.csv | ER | 1,063 | dataset 12: 1,062 iterations |",
        "| 13.csv | BA | 1,535 | dataset 13: 1,535 iterations |",
        "| 14.csv | MBA | 1,416 | dataset 14: 1,415 iterations |",
        "",
        "The one-row differences for 12.csv and 14.csv are retained rather than silently discarded. The CSV rows are sequentially identified; the workbook's iteration notes appear to be off by one for those two entries.",
        "",
        "## Model-level coverage",
        model_summary.to_markdown(index=False),
        "",
        "## Quality checks",
        checks.to_markdown(index=False),
        "",
        "## Observed issues and decisions",
        "1. **Directed density correction.** The graph generators are documented as directed. The supplied `Density` column for ER/BA generally follows `2E/[V(V−1)]×100`, i.e. the undirected-equivalent formula. MBA also contains at least one inconsistent source value. The modeling pipeline therefore recalculates directed density as `E/[V(V−1)]×100` and retains the supplied density only for audit.",
        "2. **No edge lists in the supplied files.** The CSVs contain aggregate graph parameters and MOHO outcomes, not node/edge identities or edge weights. This supports tabular prediction (MLP) but not a genuine GNN. A GNN must be treated as a future extension after each graph's edge list is exported and keyed by `Sample_ID`.",
        "3. **Repeated conditions.** Each graph family includes repeated stochastic runs for many `(Vertices, M)` conditions. A normal stratified split estimates performance on new random realizations from conditions already represented in training; a second group holdout evaluates generalization to unseen `(Model, Vertices, M)` conditions.",
        "4. **Exact duplicate result rows.** Exact duplicate metric signatures are retained because distinct generated graphs can produce the same aggregate outcomes, and no graph fingerprint is present to prove they are duplicate graph instances. Their counts are recorded in the quality-check table.",
        "5. **Input/target separation.** `ID`, `ExecutionTime_ms`, all MOHO outcomes, and all target-derived metrics are excluded from inputs. `FullAmount` is treated as a pre-MOHO aggregate of initial edge weights, subject to confirmation from the generator's semantics.",
        "",
        "## Modeling limitations",
        "The current model can estimate expected MOHO outcomes from generator family and aggregate pre-run parameters. It cannot infer the outcome for a specific graph from its exact topology because the edge list is absent. Results must not be described as GNN results or as topology-aware node/edge predictions.",
    ]
    (reports_dir / "dataset_audit.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    results_dir = root / "results"
    figures_dir = results_dir / "figures"
    models_dir = results_dir / "models"
    reports_dir = root / "reports"
    for p in [results_dir, figures_dir, models_dir, reports_dir]:
        p.mkdir(parents=True, exist_ok=True)

    set_seed()
    print(f"Matplotlib backend: {matplotlib.get_backend()} (non-interactive)", flush=True)
    print("Random Forest parallel workers: 4 (non-interactive Agg backend inherited by workers)", flush=True)
    data, checks = write_processed_dataset(raw_dir, processed_dir)
    write_data_audit(data, checks, reports_dir, raw_dir)
    fingerprint = dataset_fingerprint(data)

    X_df = make_model_features(data)
    X_all = X_df.to_numpy(dtype=np.float32)
    metrics_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    validation_rows: list[dict] = []
    primary_best: dict[str, dict] = {}

    for split_strategy in ["random_stratified", "unseen_condition"]:
        print(f"\n=== Split: {split_strategy} ===", flush=True)
        train_idx, val_idx, test_idx = make_splits(data, split_strategy)
        split_manifest = pd.DataFrame({
            "Sample_ID": data["Sample_ID"],
            "Split": np.where(data.index.isin(train_idx), "train", np.where(data.index.isin(val_idx), "validation", np.where(data.index.isin(test_idx), "test", "unused"))),
            "Generation_Condition": data["Generation_Condition"],
        })
        split_manifest.to_csv(processed_dir / f"split_{split_strategy}.csv", sep=";", index=False)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_all[train_idx]).astype(np.float32)
        X_val = scaler.transform(X_all[val_idx]).astype(np.float32)
        X_test = scaler.transform(X_all[test_idx]).astype(np.float32)

        for target in TARGET_NAMES:
            print(f"  target={target}", flush=True)
            transform = TARGETS[target]
            y = data[target].to_numpy(dtype=np.float64)
            y_t = transform_target(y, transform)
            y_train_t, y_val_t, y_test = y_t[train_idx], y_t[val_idx], y[test_idx]
            target_mean = float(np.mean(y_train_t))
            target_scale = float(np.std(y_train_t))
            if target_scale < 1e-8:
                target_scale = 1.0
            y_train_scaled = (y_train_t - target_mean) / target_scale
            y_val_scaled = (y_val_t - target_mean) / target_scale
            candidates: list[dict] = []

            # Classical non-neural baseline.
            rf = RandomForestRegressor(
                n_estimators=120, min_samples_leaf=2, max_features=0.9,
                random_state=SEED, n_jobs=4,
            )
            rf.fit(X_train, y_train_scaled)
            train_pred = enforce_physical_bounds(inverse_target(rf.predict(X_train) * target_scale + target_mean, transform, target), target, data.iloc[train_idx])
            val_pred = enforce_physical_bounds(inverse_target(rf.predict(X_val) * target_scale + target_mean, transform, target), target, data.iloc[val_idx])
            test_pred = enforce_physical_bounds(inverse_target(rf.predict(X_test) * target_scale + target_mean, transform, target), target, data.iloc[test_idx])
            train_metric = regression_metrics(y[train_idx], train_pred)
            val_metric = regression_metrics(y[val_idx], val_pred)
            test_metric = regression_metrics(y_test, test_pred)
            candidates.append({
                "name": "RandomForest", "model": rf, "kind": "sklearn",
                "train": train_metric, "val": val_metric, "train_pred": train_pred,
                "test_pred": test_pred, "best_epoch": None, "history": [],
            })

            # Two meaningfully different neural architectures.
            for arch in ["CompactMLP", "DeepMLP"]:
                print(f"    training {arch}", flush=True)
                nn_model, history, best_epoch = train_torch_model(
                    arch, X_train, y_train_scaled, X_val, y_val_scaled, target, transform,
                )
                train_pred = enforce_physical_bounds(inverse_target(torch_predict(nn_model, X_train) * target_scale + target_mean, transform, target), target, data.iloc[train_idx])
                val_pred = enforce_physical_bounds(inverse_target(torch_predict(nn_model, X_val) * target_scale + target_mean, transform, target), target, data.iloc[val_idx])
                test_pred = enforce_physical_bounds(inverse_target(torch_predict(nn_model, X_test) * target_scale + target_mean, transform, target), target, data.iloc[test_idx])
                train_metric = regression_metrics(y[train_idx], train_pred)
                val_metric = regression_metrics(y[val_idx], val_pred)
                candidates.append({
                    "name": arch, "model": nn_model, "kind": "torch",
                    "train": train_metric, "val": val_metric, "train_pred": train_pred,
                    "test_pred": test_pred, "best_epoch": best_epoch, "history": history,
                })
                if split_strategy == "random_stratified":
                    plot_learning_curve(
                        history,
                        f"{arch} learning curve – {target}",
                        figures_dir / f"learning_{arch}_{target}.png",
                    )

            # Architecture selection is based on validation MAE only; test data is not used.
            best = min(candidates, key=lambda c: c["val"]["MAE"])
            if split_strategy == "random_stratified":
                primary_best[target] = {**best, "scaler": scaler, "feature_columns": FEATURE_COLUMNS, "transform": transform, "target_mean": target_mean, "target_scale": target_scale}

            for candidate in candidates:
                pred = candidate["test_pred"]
                test_metric = regression_metrics(y_test, pred)
                metrics_rows.append({
                    "Split": split_strategy,
                    "Target": target,
                    "Architecture": candidate["name"],
                    "Train_N": len(train_idx), "Validation_N": len(val_idx), "Test_N": len(test_idx),
                    "Train_MAE": candidate["train"]["MAE"],
                    "Train_RMSE": candidate["train"]["RMSE"],
                    "Train_R2": candidate["train"]["R2"],
                    "Validation_MAE": candidate["val"]["MAE"],
                    **test_metric,
                    "Best_Epoch": candidate["best_epoch"],
                    "Selected_By_Validation": candidate["name"] == best["name"],
                })
                prediction_frames.append(pd.DataFrame({
                    "Sample_ID": data.iloc[test_idx]["Sample_ID"].to_numpy(),
                    "Graph_Model": data.iloc[test_idx]["Model"].to_numpy(),
                    "Vertices": data.iloc[test_idx]["Vertices"].to_numpy(),
                    "Edges": data.iloc[test_idx]["Edges"].to_numpy(),
                    "M_parameter": data.iloc[test_idx]["M parameter"].to_numpy(),
                    "Density_Directed": data.iloc[test_idx]["Density_Directed"].to_numpy(),
                    "Split": split_strategy,
                    "Target": target,
                    "Architecture": candidate["name"],
                    "Actual": y_test,
                    "Predicted": pred,
                    "Absolute_Error": np.abs(y_test - pred),
                }))

            validation_rows.append({
                "Split": split_strategy,
                "Target": target,
                "Selected_Architecture": best["name"],
                "Validation_MAE": best["val"]["MAE"],
            })

            # Save all candidate artifacts for both evaluation protocols.
            # The two splits answer different inference questions, so they must not
            # share model files: random_stratified is for new realizations under
            # represented conditions; unseen_condition is for new (Model, V, M)
            # combinations.
            artifact_root = models_dir if split_strategy == "random_stratified" else models_dir / "unseen_condition"
            artifact_dir = artifact_root / target
            artifact_dir.mkdir(parents=True, exist_ok=True)
            for candidate in candidates:
                artifact = {
                    "architecture": candidate["name"],
                    "target": target,
                    "split_strategy": split_strategy,
                    "transform": transform,
                    "target_mean": target_mean,
                    "target_scale": target_scale,
                    "scaler": scaler,
                    "feature_columns": FEATURE_COLUMNS,
                    "dataset_fingerprint": fingerprint,
                    "model_type": candidate["kind"],
                }
                if candidate["kind"] == "torch":
                    artifact["state_dict"] = candidate["model"].state_dict()
                    artifact["n_features"] = X_train.shape[1]
                else:
                    artifact["estimator"] = candidate["model"]
                joblib.dump(artifact, artifact_dir / f"{candidate['name']}.joblib")

    # Controlled learning-rate ablation for CompactMLP on the primary target.
    # The same train/validation/test indices and scaler are reused across settings.
    lr_train_idx, lr_val_idx, lr_test_idx = make_splits(data, "random_stratified")
    lr_scaler = StandardScaler()
    lr_X_train = lr_scaler.fit_transform(X_all[lr_train_idx]).astype(np.float32)
    lr_X_val = lr_scaler.transform(X_all[lr_val_idx]).astype(np.float32)
    lr_X_test = lr_scaler.transform(X_all[lr_test_idx]).astype(np.float32)
    lr_y = data["Reduction_Percent"].to_numpy(dtype=np.float64)
    lr_y_t = transform_target(lr_y, "identity")
    lr_mean = float(np.mean(lr_y_t[lr_train_idx]))
    lr_scale = float(np.std(lr_y_t[lr_train_idx])) or 1.0
    lr_y_train = (lr_y_t[lr_train_idx] - lr_mean) / lr_scale
    lr_y_val = (lr_y_t[lr_val_idx] - lr_mean) / lr_scale
    lr_ablation_rows = []
    lr_ablation_models = []
    for lr in [3e-4, 1e-3, 3e-3]:
        ablation_model, ablation_history, ablation_epoch = train_torch_model(
            "CompactMLP", lr_X_train, lr_y_train, lr_X_val, lr_y_val,
            "Reduction_Percent", "identity", learning_rate=lr,
        )
        ablation_val = enforce_physical_bounds(
            inverse_target(torch_predict(ablation_model, lr_X_val) * lr_scale + lr_mean, "identity", "Reduction_Percent"),
            "Reduction_Percent", data.iloc[lr_val_idx],
        )
        ablation_test = enforce_physical_bounds(
            inverse_target(torch_predict(ablation_model, lr_X_test) * lr_scale + lr_mean, "identity", "Reduction_Percent"),
            "Reduction_Percent", data.iloc[lr_test_idx],
        )
        val_stats = regression_metrics(lr_y[lr_val_idx], ablation_val)
        test_stats = regression_metrics(lr_y[lr_test_idx], ablation_test)
        lr_ablation_rows.append({
            "Architecture": "CompactMLP", "LearningRate": lr, "BestEpoch": ablation_epoch,
            "Validation_MAE": val_stats["MAE"], **test_stats,
        })
        lr_ablation_models.append((val_stats["MAE"], lr, ablation_model, ablation_epoch))
        plot_learning_curve(
            ablation_history,
            f"CompactMLP learning-rate ablation – lr={lr:g}",
            figures_dir / f"learning_rate_ablation_{lr:g}.png",
        )
    lr_ablation = pd.DataFrame(lr_ablation_rows).sort_values("Validation_MAE")
    lr_ablation.to_csv(results_dir / "hyperparameter_ablation.csv", sep=";", decimal=",", index=False)
    best_lr_row = min(lr_ablation_models, key=lambda item: item[0])
    tuned_artifact = {
        "architecture": "CompactMLP", "display_name": "CompactMLP_tuned",
        "target": "Reduction_Percent", "transform": "identity",
        "target_mean": lr_mean, "target_scale": lr_scale,
        "scaler": lr_scaler, "feature_columns": FEATURE_COLUMNS,
        "dataset_fingerprint": fingerprint, "model_type": "torch",
        "state_dict": best_lr_row[2].state_dict(), "n_features": lr_X_train.shape[1],
        "learning_rate": best_lr_row[1], "best_epoch": best_lr_row[3],
    }
    joblib.dump(tuned_artifact, models_dir / "Reduction_Percent" / "CompactMLP_tuned.joblib")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(lr_ablation["LearningRate"], lr_ablation["Validation_MAE"], marker="o", label="Validation MAE")
    ax.plot(lr_ablation["LearningRate"], lr_ablation["MAE"], marker="s", label="Test MAE")
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("MAE (percentage points)")
    ax.set_title("Learning-rate ablation – CompactMLP / Reduction_Percent")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "learning_rate_ablation.png", dpi=180)
    plt.close(fig)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(results_dir / "model_metrics.csv", sep=";", decimal=",", index=False)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(results_dir / "test_predictions.csv", sep=";", decimal=",", index=False)
    pd.DataFrame(validation_rows).to_csv(results_dir / "validation_model_selection.csv", sep=";", decimal=",", index=False)
    make_plots(metrics, predictions, figures_dir)

    # Error analysis by graph family and graph size for validation-selected models.
    selected = metrics[metrics["Selected_By_Validation"]][["Split", "Target", "Architecture"]]
    selected_preds = predictions.merge(selected, on=["Split", "Target", "Architecture"], how="inner")
    group_error = selected_preds.groupby(["Split", "Target", "Architecture", "Graph_Model"]).agg(
        Samples=("Sample_ID", "count"), MAE=("Absolute_Error", "mean"), MedianAE=("Absolute_Error", "median")
    ).reset_index()
    group_error.to_csv(reports_dir / "error_by_graph_family.csv", sep=";", decimal=",", index=False)
    size_error = selected_preds.groupby(["Split", "Target", "Architecture", "Vertices"]).agg(
        Samples=("Sample_ID", "count"), MAE=("Absolute_Error", "mean"), MedianAE=("Absolute_Error", "median")
    ).reset_index()
    size_error.to_csv(reports_dir / "error_by_graph_size.csv", sep=";", decimal=",", index=False)

    # Error stratification by directed density quartile.
    density_bins = pd.qcut(selected_preds["Density_Directed"], q=4, duplicates="drop")
    selected_preds = selected_preds.assign(Density_Quartile=density_bins.astype(str))
    density_error = selected_preds.groupby(["Split", "Target", "Architecture", "Density_Quartile"], observed=False).agg(
        Samples=("Sample_ID", "count"), MAE=("Absolute_Error", "mean"), MedianAE=("Absolute_Error", "median")
    ).reset_index()
    density_error.to_csv(reports_dir / "error_by_density_quartile.csv", sep=";", decimal=",", index=False)

    # Save representative hard cases for the percentage-reduction task.
    hard_cases = selected_preds[selected_preds["Target"] == "Reduction_Percent"].sort_values("Absolute_Error", ascending=False).head(30)
    hard_cases.to_csv(reports_dir / "hard_cases_reduction_percent.csv", sep=";", decimal=",", index=False)

    # Permutation importance on the primary holdout for Reduction_Percent.
    target = "Reduction_Percent"
    chosen = primary_best[target]
    train_idx, val_idx, test_idx = make_splits(data, "random_stratified")
    X_test_raw = X_all[test_idx].copy()
    X_test_scaled = chosen["scaler"].transform(X_test_raw).astype(np.float32)
    y_test = data.iloc[test_idx][target].to_numpy(float)
    if chosen["kind"] == "torch":
        base_pred = enforce_physical_bounds(inverse_target(torch_predict(chosen["model"], X_test_scaled) * chosen["target_scale"] + chosen["target_mean"], chosen["transform"], target), target, data.iloc[test_idx])
        predict_fn = lambda z: enforce_physical_bounds(inverse_target(torch_predict(chosen["model"], chosen["scaler"].transform(z).astype(np.float32)) * chosen["target_scale"] + chosen["target_mean"], chosen["transform"], target), target, data.iloc[test_idx])
    else:
        base_pred = enforce_physical_bounds(inverse_target(chosen["model"].predict(X_test_scaled) * chosen["target_scale"] + chosen["target_mean"], chosen["transform"], target), target, data.iloc[test_idx])
        predict_fn = lambda z: enforce_physical_bounds(inverse_target(chosen["model"].predict(chosen["scaler"].transform(z)) * chosen["target_scale"] + chosen["target_mean"], chosen["transform"], target), target, data.iloc[test_idx])
    base_mae = mean_absolute_error(y_test, base_pred)
    imp_rows = []
    rng = np.random.default_rng(SEED)
    for j, feature in enumerate(FEATURE_COLUMNS):
        increases = []
        for _ in range(5):
            permuted = X_test_raw.copy()
            permuted[:, j] = rng.permutation(permuted[:, j])
            pred = predict_fn(permuted)
            increases.append(float(mean_absolute_error(y_test, pred) - base_mae))
        imp_rows.append({"Feature": feature, "MAE_Increase_Mean": float(np.mean(increases)), "MAE_Increase_Std": float(np.std(increases)), "Baseline_MAE": float(base_mae)})
    importance = pd.DataFrame(imp_rows).sort_values("MAE_Increase_Mean", ascending=False)
    importance.to_csv(reports_dir / "permutation_importance_reduction_percent.csv", sep=";", decimal=",", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    imp_plot = importance.sort_values("MAE_Increase_Mean")
    ax.barh(imp_plot["Feature"], imp_plot["MAE_Increase_Mean"], xerr=imp_plot["MAE_Increase_Std"])
    ax.set_xlabel("Increase in test MAE after permutation")
    ax.set_title(f"Permutation importance – Reduction_Percent ({chosen['name']})")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures_dir / "permutation_importance_reduction_percent.png", dpi=180)
    plt.close(fig)

    # Neural-network interpretability counterpart: permutation importance for DeepMLP.
    deep_artifact = joblib.load(models_dir / target / "DeepMLP.joblib")
    deep_model = build_model("DeepMLP", deep_artifact["n_features"])
    deep_model.load_state_dict(deep_artifact["state_dict"])
    deep_model.eval()
    deep_scaler = deep_artifact["scaler"]
    deep_mean = deep_artifact["target_mean"]
    deep_scale = deep_artifact["target_scale"]
    deep_transform = deep_artifact["transform"]
    deep_X_test = deep_scaler.transform(X_test_raw).astype(np.float32)
    deep_base = enforce_physical_bounds(inverse_target(torch_predict(deep_model, deep_X_test) * deep_scale + deep_mean, deep_transform, target), target, data.iloc[test_idx])
    deep_base_mae = mean_absolute_error(y_test, deep_base)
    deep_imp_rows = []
    rng = np.random.default_rng(SEED + 1)
    for j, feature in enumerate(FEATURE_COLUMNS):
        increases = []
        for _ in range(5):
            permuted = X_test_raw.copy()
            permuted[:, j] = rng.permutation(permuted[:, j])
            scaled = deep_scaler.transform(permuted).astype(np.float32)
            pred = enforce_physical_bounds(inverse_target(torch_predict(deep_model, scaled) * deep_scale + deep_mean, deep_transform, target), target, data.iloc[test_idx])
            increases.append(float(mean_absolute_error(y_test, pred) - deep_base_mae))
        deep_imp_rows.append({"Feature": feature, "MAE_Increase_Mean": float(np.mean(increases)), "MAE_Increase_Std": float(np.std(increases)), "Baseline_MAE": float(deep_base_mae)})
    deep_importance = pd.DataFrame(deep_imp_rows).sort_values("MAE_Increase_Mean", ascending=False)
    deep_importance.to_csv(reports_dir / "permutation_importance_reduction_percent_deepmlp.csv", sep=";", decimal=",", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    deep_plot = deep_importance.sort_values("MAE_Increase_Mean")
    ax.barh(deep_plot["Feature"], deep_plot["MAE_Increase_Mean"], xerr=deep_plot["MAE_Increase_Std"])
    ax.set_xlabel("Increase in test MAE after permutation")
    ax.set_title("Permutation importance – Reduction_Percent (DeepMLP)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures_dir / "permutation_importance_reduction_percent_deepmlp.png", dpi=180)
    plt.close(fig)

    # Machine-readable run metadata.
    metadata = {
        "seed": SEED,
        "device": str(DEVICE),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "pytorch_version": torch.__version__,
        "n_samples": int(len(data)),
        "n_features": int(len(FEATURE_COLUMNS)),
        "features": FEATURE_COLUMNS,
        "targets": TARGETS,
        "split_strategies": ["random_stratified", "unseen_condition"],
        "architectures": MODEL_NAMES,
        "dataset_fingerprint_sha256": fingerprint,
        "note": "No node/edge lists were supplied; this is an aggregate-feature MLP study, not a GNN study.",
    }
    (results_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Human-readable experiment report.
    selected_test = metrics[metrics["Selected_By_Validation"]].copy()
    report = [
        "# Experiment results",
        "",
        f"- Samples: **{len(data):,}**",
        f"- Input features: **{len(FEATURE_COLUMNS)}**",
        f"- Targets: {', '.join(TARGET_NAMES)}",
        f"- Device: `{DEVICE}`",
        "- Model selection: validation MAE only; final test set is not used for selection.",
        "",
        "## Validation-selected models and test performance",
        selected_test[["Split", "Target", "Architecture", "Validation_MAE", "MAE", "RMSE", "R2", "Test_N"]].to_markdown(index=False),
        "",
        "## All model comparisons",
        metrics[["Split", "Target", "Architecture", "Train_MAE", "Validation_MAE", "MAE", "RMSE", "R2", "Selected_By_Validation"]].to_markdown(index=False),
        "",
        "## Learning-rate ablation (CompactMLP, Reduction_Percent)",
        lr_ablation.to_markdown(index=False),
        "",
        "## Interpretation",
        "The `random_stratified` split estimates performance on independent stochastic graph realizations drawn from generator conditions that also occur in training. The `unseen_condition` split is more demanding: whole (graph family, vertex count, M parameter) conditions are held out, so it measures interpolation/generalization to conditions not represented in training.",
        "",
        "The models use only pre-MOHO aggregate inputs: graph family, vertex count, initial edge count, directed density recalculated from V and E, generation parameter M, total initial edge weight, and average initial edge weight per edge. They do not use the MOHO outcomes or execution time as features.",
        "",
        "Because the edge lists are absent, the models predict expected aggregate outcomes from generator settings and initial aggregate values. They cannot distinguish two individual graphs with identical supplied inputs but different hidden topology.",
        "",
        "See `reports/error_by_graph_family.csv`, `reports/error_by_graph_size.csv`, `reports/error_by_density_quartile.csv`, `reports/hard_cases_reduction_percent.csv`, and the RandomForest/DeepMLP permutation-importance reports for diagnostic analyses.",
    ]
    (reports_dir / "experiment_results.md").write_text("\n".join(report), encoding="utf-8")

    print(f"Finished. Device={DEVICE}. Rows={len(data)}. Metrics={results_dir / 'model_metrics.csv'}")
    print(selected_test[["Split", "Target", "Architecture", "MAE", "RMSE", "R2"]].to_string(index=False))


if __name__ == "__main__":
    main()
