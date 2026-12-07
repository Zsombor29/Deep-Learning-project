from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import pandas as pd
import numpy as np

MODEL_FILES = {
    "12.csv": "ER",
    "13.csv": "BA",
    "14.csv": "MBA",
}

NUMERIC_COLUMNS = [
    "ID", "Vertices", "Edges", "M parameter", "ReducedValue",
    "FullAmount", "RemovedEdges", "CyclesFound", "ExecutionTime_ms",
    "Density", "Reduction_Percent", "RemovedEdges_Percent",
]

TARGETS = {
    "CyclesFound": "log1p",
    "RemovedEdges": "log1p",
    "ReducedValue": "log1p",
    "Reduction_Percent": "identity",
}

FEATURE_COLUMNS = [
    "log_vertices",
    "log_edges",
    "density_directed_pct",
    "m_parameter",
    "log_full_amount",
    "mean_edge_value",
    "model_ER",
    "model_BA",
    "model_MBA",
]


def load_raw_data(raw_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for filename, model in MODEL_FILES.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing source CSV: {path}")
        df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
        df["Model"] = model
        df["SourceFile"] = filename
        df["Sample_ID"] = model + "_" + df["ID"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    for col in NUMERIC_COLUMNS:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    required = [
        "ID", "Vertices", "Edges", "M parameter", "ReducedValue",
        "FullAmount", "RemovedEdges", "CyclesFound", "ExecutionTime_ms",
        "Model", "Sample_ID",
    ]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    # Keep the original density field for audit only. The source generators are
    # directed, therefore the correct simple directed-graph density is E/[V(V-1)].
    data = data.rename(columns={"Density": "Density_Source"})
    denom = data["Vertices"] * (data["Vertices"] - 1)
    data["Density_Directed"] = np.where(denom > 0, data["Edges"] / denom * 100.0, np.nan)
    data["Density_Undirected_Equivalent"] = np.where(denom > 0, 2.0 * data["Edges"] / denom * 100.0, np.nan)
    data["MeanEdgeValue"] = np.where(data["Edges"] > 0, data["FullAmount"] / data["Edges"], np.nan)
    data["CycleHit"] = (data["CyclesFound"] > 0).astype(int)
    data["Generation_Condition"] = (
        data["Model"].astype(str) + "_V" + data["Vertices"].astype(int).astype(str)
        + "_M" + data["M parameter"].astype(int).astype(str)
    )

    return data


def validate_and_clean(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    checks: list[dict] = []
    n0 = len(data)
    required_for_model = [
        "Vertices", "Edges", "M parameter", "FullAmount", "ReducedValue",
        "RemovedEdges", "CyclesFound", "Reduction_Percent", "Model",
    ]
    missing_rows = int(data[required_for_model].isna().any(axis=1).sum())
    checks.append({"check": "rows_with_missing_required_values", "count": missing_rows, "status": "PASS" if missing_rows == 0 else "FAIL"})

    # Rows with incomplete modeling fields are excluded; raw source files remain untouched.
    clean = data.dropna(subset=required_for_model).copy()
    logical_checks = {
        "vertices_le_1": clean["Vertices"] <= 1,
        "negative_edges": clean["Edges"] < 0,
        "edges_exceed_simple_directed_capacity": clean["Edges"] > clean["Vertices"] * (clean["Vertices"] - 1),
        "nonpositive_full_amount": clean["FullAmount"] <= 0,
        "negative_reduced_value": clean["ReducedValue"] < 0,
        "reduced_value_exceeds_full_amount": clean["ReducedValue"] > clean["FullAmount"],
        "negative_removed_edges": clean["RemovedEdges"] < 0,
        "removed_edges_exceed_initial_edges": clean["RemovedEdges"] > clean["Edges"],
        "negative_cycle_count": clean["CyclesFound"] < 0,
        "negative_execution_time": clean["ExecutionTime_ms"] < 0,
    }
    for name, mask in logical_checks.items():
        count = int(mask.sum())
        checks.append({"check": name, "count": count, "status": "PASS" if count == 0 else "REVIEW"})

    # Verify existing derived columns against their algebraic definitions.
    red_expected = clean["ReducedValue"] / clean["FullAmount"] * 100.0
    red_err = (red_expected - clean["Reduction_Percent"]).abs()
    checks.append({"check": "reduction_percent_max_abs_error", "count": float(red_err.max()) if len(red_err) else 0.0, "status": "PASS" if (red_err < 1e-5).all() else "REVIEW"})
    removed_expected = clean["RemovedEdges"] / clean["Edges"] * 100.0
    rm_err = (removed_expected - clean["RemovedEdges_Percent"]).abs()
    checks.append({"check": "removed_edges_percent_max_abs_error", "count": float(rm_err.max()) if len(rm_err) else 0.0, "status": "PASS" if (rm_err < 1e-5).all() else "REVIEW"})

    # Density source field is not used as a model input. Check whether it matches
    # the common undirected-equivalent formula, which was used by the earlier analyzer.
    if "Density_Source" in clean.columns:
        density_err = (clean["Density_Source"] - clean["Density_Undirected_Equivalent"]).abs()
        checks.append({"check": "density_source_max_abs_error_vs_2E_over_VVminus1", "count": float(density_err.max()) if len(density_err) else 0.0, "status": "PASS" if (density_err < 1e-5).all() else "REVIEW"})

    # Keep all valid observations; exact duplicate metric rows are counted but not
    # automatically removed because different generated graphs can share outcomes.
    duplicate_columns = [c for c in clean.columns if c not in {"ID", "Sample_ID", "SourceFile"}]
    exact_duplicate_count = int(clean.duplicated(subset=duplicate_columns, keep="first").sum())
    checks.append({"check": "exact_duplicate_metric_rows_excluding_ids", "count": exact_duplicate_count, "status": "REVIEW" if exact_duplicate_count else "PASS"})

    invalid_mask = pd.Series(False, index=clean.index)
    for mask in logical_checks.values():
        invalid_mask |= mask
    invalid_count = int(invalid_mask.sum())
    checks.append({"check": "invalid_logical_rows", "count": invalid_count, "status": "PASS" if invalid_count == 0 else "FAIL"})

    # Keep valid data, but fail loudly for invalid physical/statistical values.
    if invalid_count:
        clean = clean.loc[~invalid_mask].copy()

    summary = pd.DataFrame(checks)
    summary.attrs["rows_initial"] = n0
    summary.attrs["rows_after_missing_drop"] = int(data.dropna(subset=required_for_model).shape[0])
    summary.attrs["rows_final"] = len(clean)
    return clean, summary


def make_model_features(data: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=data.index)
    features["log_vertices"] = np.log1p(data["Vertices"].astype(float))
    features["log_edges"] = np.log1p(data["Edges"].astype(float))
    features["density_directed_pct"] = data["Density_Directed"].astype(float)
    features["m_parameter"] = data["M parameter"].astype(float)
    features["log_full_amount"] = np.log1p(data["FullAmount"].astype(float))
    features["mean_edge_value"] = data["MeanEdgeValue"].astype(float)
    for model in ("ER", "BA", "MBA"):
        features[f"model_{model}"] = (data["Model"] == model).astype(float)
    return features[FEATURE_COLUMNS]


def write_processed_dataset(raw_dir: Path, processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data(raw_dir)
    clean, checks = validate_and_clean(raw)
    # Persist the enriched row-level data with the original values preserved.
    clean.to_csv(processed_dir / "combined_dataset.csv", sep=";", decimal=",", index=False)
    features = make_model_features(clean)
    model_data = pd.concat(
        [clean[["Sample_ID", "Model", "SourceFile", "ID", "Vertices", "Edges", "M parameter", "FullAmount", "MeanEdgeValue", "Density_Directed", "Generation_Condition", *TARGETS.keys()]], features],
        axis=1,
    )
    model_data.to_csv(processed_dir / "modeling_dataset.csv", sep=";", decimal=",", index=False)
    checks.to_csv(processed_dir / "data_quality_checks.csv", sep=";", index=False)
    return clean, checks


def dataset_fingerprint(data: pd.DataFrame) -> str:
    payload = data.sort_values("Sample_ID")[['Sample_ID', 'Vertices', 'Edges', 'M parameter', 'FullAmount', 'CyclesFound', 'RemovedEdges', 'ReducedValue', 'Reduction_Percent']].to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
