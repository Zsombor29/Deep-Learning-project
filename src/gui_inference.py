"""Inference helpers shared by the graphical UI and test suite."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import torch

from data import make_model_features
from experiment import inverse_target
from models import build_model

TARGET_LABELS = {
    "CyclesFound": "Detektált körök száma",
    "RemovedEdges": "Eltávolított élek száma",
    "ReducedValue": "Redukált összérték",
    "Reduction_Percent": "Redukció aránya",
}
TARGET_UNITS = {
    "CyclesFound": "kör",
    "RemovedEdges": "él",
    "ReducedValue": "értékegység",
    "Reduction_Percent": "%",
}


def load_prediction_artifact(artifact_path: Path):
    artifact = joblib.load(artifact_path)
    if artifact["model_type"] == "torch":
        model = build_model(artifact["architecture"], artifact["n_features"])
        model.load_state_dict(artifact["state_dict"])
        model.eval()
        return artifact, model
    return artifact, artifact["estimator"]


def load_validation_selected_models(root: Path, split_strategy: str = "unseen_condition") -> dict[str, str]:
    """Return the architecture selected by validation for each target.

    Selection is read from the experiment output, never from the test metrics.
    RandomForest is used as a safe fallback if the report is unavailable.
    """
    report = root / "results" / "validation_model_selection.csv"
    if not report.is_file():
        return {target: "RandomForest" for target in TARGET_LABELS}
    try:
        table = pd.read_csv(report, sep=";", decimal=",", encoding="utf-8-sig")
        table = table[table["Split"] == split_strategy]
        mapping = dict(zip(table["Target"], table["Selected_Architecture"]))
        return {target: mapping.get(target, "RandomForest") for target in TARGET_LABELS}
    except Exception:
        return {target: "RandomForest" for target in TARGET_LABELS}



def infer_generator_defaults(root: Path, family: str, vertices: int, m_value: int) -> tuple[int, float]:
    """Infer a coherent edge count and typical edge value from the source data.

    This is a UI convenience only: the returned values summarize the supplied
    generator records and do not execute the graph generator itself.
    """
    dataset_path = root / "data" / "processed" / "modeling_dataset.csv"
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Hiányzó modellezési adathalmaz: {dataset_path}")
    data = pd.read_csv(dataset_path, sep=";", decimal=",", encoding="utf-8-sig")
    family_data = data[data["Model"] == family]
    if family_data.empty:
        raise ValueError(f"Nincs tanítóadat a(z) {family} gráfcsaládhoz.")
    if int(m_value) not in set(family_data["M parameter"].astype(int).unique()):
        allowed = ", ".join(str(x) for x in sorted(family_data["M parameter"].astype(int).unique()))
        raise ValueError(f"A(z) {family} gráfcsaládnál a rendelkezésre álló M értékek: {allowed}.")
    if not int(family_data["Vertices"].min()) <= int(vertices) <= int(family_data["Vertices"].max()):
        raise ValueError("A csúcsszám kívül esik a vizsgált gráfcsalád tartományán.")

    m_data = family_data[family_data["M parameter"].astype(int) == int(m_value)]
    edge_by_vertices = m_data.groupby("Vertices")["Edges"].median().sort_index()
    if len(edge_by_vertices) < 2:
        raise ValueError("A megadott M értékhez nincs elegendő adat az élszám becsléséhez.")
    slope, intercept = np.polyfit(
        edge_by_vertices.index.to_numpy(dtype=float),
        edge_by_vertices.to_numpy(dtype=float), 1,
    )
    expected_edges = max(1, int(round(slope * float(vertices) + intercept)))
    typical_edge_value = float(m_data["MeanEdgeValue"].median())
    return expected_edges, typical_edge_value


def validate_generator_configuration(
    root: Path, family: str, vertices: int, edges: int, m_value: float, full_amount: float
) -> None:
    """Reject generator inputs that contradict the supplied experiment data.

    In the supplied dataset, Edges is determined by graph family, Vertices and
    M. FullAmount/Edges also stays in a narrow observed edge-weight interval.
    Independent arbitrary edits to these correlated parameters create inputs
    that the models have never seen and can yield nonsensical outputs.
    """
    dataset_path = root / "data" / "processed" / "modeling_dataset.csv"
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Hiányzó modellezési adathalmaz: {dataset_path}")
    data = pd.read_csv(dataset_path, sep=";", decimal=",", encoding="utf-8-sig")
    family_data = data[data["Model"] == family]
    if family_data.empty:
        raise ValueError(f"Nincs tanítóadat a(z) {family} gráfcsaládhoz.")

    if not float(m_value).is_integer():
        raise ValueError("A generátor M paramétere egész szám legyen.")
    m_value = int(m_value)
    if m_value not in set(family_data["M parameter"].astype(int).unique()):
        allowed = ", ".join(str(x) for x in sorted(family_data["M parameter"].astype(int).unique()))
        raise ValueError(f"A(z) {family} gráfcsaládnál a rendelkezésre álló M értékek: {allowed}.")

    min_vertices = int(family_data["Vertices"].min())
    max_vertices = int(family_data["Vertices"].max())
    if not min_vertices <= vertices <= max_vertices:
        raise ValueError(f"A csúcsszám a vizsgált {family} adatokban {min_vertices} és {max_vertices} közé esik.")

    expected_edges, _ = infer_generator_defaults(root, family, int(vertices), int(m_value))
    tolerance = max(1, int(round(expected_edges * 0.001)))
    if abs(int(edges) - expected_edges) > tolerance:
        raise ValueError(
            f"A megadott paraméterek nem illeszkednek a vizsgált {family} generátorhoz: "
            f"V={vertices} és M={m_value} mellett az adatbázis alapján E≈{expected_edges}. "
            "Az Edges és az M értékét ne változtasd egymástól függetlenül."
        )

    if edges <= 0:
        raise ValueError("A jelenlegi tanítóadatok csak pozitív élszámú gráfokat tartalmaznak.")
    mean_edge_value = float(full_amount) / float(edges)
    observed_min = float(family_data["MeanEdgeValue"].min())
    observed_max = float(family_data["MeanEdgeValue"].max())
    if not observed_min * 0.99 <= mean_edge_value <= observed_max * 1.01:
        raise ValueError(
            f"A FullAmount/Edges átlagos élérték {mean_edge_value:.3f}, de a(z) {family} "
            f"adatokban {observed_min:.2f}–{observed_max:.2f} közötti értékek szerepelnek. "
            "Állítsd a FullAmount értékét ehhez a tartományhoz."
        )

def resolve_prediction_split(
    root: Path, family: str, vertices: int, edges: int, m_value: float, full_amount: float, requested: str = "auto"
) -> str:
    """Choose the evaluation protocol best matching the requested graph inputs.

    If (family, vertices, M) exists and both Edges and FullAmount fall inside
    that condition's observed interval, use random_stratified. Otherwise use
    unseen_condition, which was evaluated on fully held-out generator settings.
    """
    if requested in {"random_stratified", "unseen_condition"}:
        return requested
    if requested != "auto":
        raise ValueError("A split_strategy csak auto, random_stratified vagy unseen_condition lehet.")

    dataset_path = root / "data" / "processed" / "modeling_dataset.csv"
    if not dataset_path.is_file():
        return "unseen_condition"
    try:
        data = pd.read_csv(dataset_path, sep=";", decimal=",", encoding="utf-8-sig")
        condition = data[
            (data["Model"] == family)
            & (data["Vertices"] == int(vertices))
            & (np.isclose(data["M parameter"].astype(float), float(m_value)))
        ]
        if condition.empty:
            return "unseen_condition"
        edges_known = float(condition["Edges"].min()) <= edges <= float(condition["Edges"].max())
        amount_known = float(condition["FullAmount"].min()) <= full_amount <= float(condition["FullAmount"].max())
        return "random_stratified" if edges_known and amount_known else "unseen_condition"
    except Exception:
        return "unseen_condition"

def make_prediction(
    root: Path,
    family: str,
    vertices: int,
    edges: int,
    m_value: float,
    full_amount: float,
    architectures: list[str] | None = None,
    predictor_loader: Callable[[str], tuple[dict, object]] | None = None,
    split_strategy: str = "auto",
) -> pd.DataFrame:
    """Predict four aggregate MOHO targets using saved model artifacts."""
    if family not in {"ER", "BA", "MBA"}:
        raise ValueError("A gráfcsalád csak ER, BA vagy MBA lehet.")
    if vertices <= 1:
        raise ValueError("A csúcsok száma legalább 2 legyen.")
    if edges < 0 or edges > vertices * (vertices - 1):
        raise ValueError("Az élek száma nem lehet negatív, és nem haladhatja meg a V × (V−1) értéket.")
    if full_amount <= 0:
        raise ValueError("A FullAmount értékének pozitívnak kell lennie.")
    if architectures is not None and not architectures:
        raise ValueError("Legalább egy modellt ki kell választani.")

    validate_generator_configuration(root, family, vertices, edges, m_value, full_amount)
    split_strategy = resolve_prediction_split(root, family, vertices, edges, m_value, full_amount, split_strategy)
    recommended = load_validation_selected_models(root, split_strategy) if architectures is None else None

    input_row = pd.DataFrame([{
        "Vertices": int(vertices),
        "Edges": int(edges),
        "M parameter": float(m_value),
        "FullAmount": float(full_amount),
        "Density_Directed": edges / (vertices * (vertices - 1)) * 100.0,
        "MeanEdgeValue": full_amount / max(edges, 1),
        "Model": family,
    }])
    features = make_model_features(input_row)
    rows: list[dict] = []
    direct_reduced_value: float | None = None

    for target in TARGET_LABELS:
        target_architectures = [recommended[target]] if recommended is not None else architectures
        for architecture in target_architectures:
            model_root = "results/models" if split_strategy == "random_stratified" else "results/models/unseen_condition"
            relative_path = f"{model_root}/{target}/{architecture}.joblib"
            absolute_path = root / relative_path
            if not absolute_path.is_file():
                continue
            if predictor_loader is None:
                artifact, model = load_prediction_artifact(absolute_path)
            else:
                artifact, model = predictor_loader(relative_path)

            x = artifact["scaler"].transform(
                features[artifact["feature_columns"]].to_numpy(dtype=np.float32)
            ).astype(np.float32)
            if artifact["model_type"] == "torch":
                with torch.no_grad():
                    raw = model(torch.tensor(x, dtype=torch.float32)).cpu().numpy()
            else:
                raw = model.predict(x)

            raw_unscaled = raw * artifact["target_scale"] + artifact["target_mean"]
            predicted = float(inverse_target(raw_unscaled, artifact["transform"], target)[0])
            if target == "CyclesFound":
                predicted = max(0.0, predicted)
            elif target == "RemovedEdges":
                predicted = float(np.clip(predicted, 0.0, edges))
            elif target == "ReducedValue":
                predicted = float(np.clip(predicted, 0.0, full_amount))
                if recommended is not None:
                    direct_reduced_value = predicted
                    continue
            elif target == "Reduction_Percent":
                predicted = float(np.clip(predicted, 0.0, 100.0))

            rows.append({
                "Célváltozó": TARGET_LABELS[target],
                "target": target,
                "Modell": architecture,
                "Becslés": predicted,
                "Mértékegység": TARGET_UNITS[target],
                "Kiválasztás": "Validáció alapján ajánlott" if recommended is not None else "Kísérleti összehasonlítás",
                "Felosztás": split_strategy,
            })

    if recommended is not None:
        percentage_row = next(row for row in rows if row["target"] == "Reduction_Percent")
        removed_row = next(row for row in rows if row["target"] == "RemovedEdges")
        percentage_selection = "Reduction_Percent modell alapján"
        # The source dataset has a strict zero-state relation: no removed edges
        # means no reduced value/percentage. Conversely, positive RemovedEdges
        # never co-occurs with zero ReducedValue in the supplied observations.
        if removed_row["Becslés"] <= 0.0:
            percentage_row["Becslés"] = 0.0
            percentage_selection = "0 él eltávolítása miatt 0%-ra igazítva"
        elif percentage_row["Becslés"] <= 0.0 and direct_reduced_value is not None:
            percentage_row["Becslés"] = float(np.clip(direct_reduced_value / full_amount * 100.0, 0.0, 100.0))
            percentage_selection = "Random Forest ReducedValue tartalékbecsléséből levezetve"
        derived_value = float(np.clip(full_amount * percentage_row["Becslés"] / 100.0, 0.0, full_amount))
        rows.append({
            "Célváltozó": TARGET_LABELS["ReducedValue"],
            "target": "ReducedValue",
            "Modell": "Származtatott",
            "Becslés": derived_value,
            "Mértékegység": TARGET_UNITS["ReducedValue"],
            "Kiválasztás": percentage_selection + "; ReducedValue a százalékból levezetve",
            "Felosztás": split_strategy,
        })
        target_order = {target: i for i, target in enumerate(TARGET_LABELS)}
        rows.sort(key=lambda row: target_order[row["target"]])

    return pd.DataFrame(rows)
