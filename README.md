# Deep Learning for Economic Graph Cycle-Reduction Prediction

**Project version: 2.3**

**Mélytanulás projekt – Neurális hálózati előrejelzés MOHO körmentesítési eredményekre**

This repository implements a reproducible tabular deep-learning study using the supplied ER, BA and MBA graph-generation experiments. The models estimate aggregate MOHO outcomes from graph-generation settings and pre-run aggregate inputs.

> **Important scope note:** the supplied CSV files contain graph metadata and MOHO measurements, but not graph edge lists. The current implementation is therefore a tabular MLP study, **not a Graph Neural Network (GNN)** and not a prediction from the exact topology of an individual graph. A GNN extension is specified separately. The graphical interface communicates this limitation next to the prediction workflow.

## Results at a glance

- **4,014** valid graph-run records from three graph families.
- **136** distinct `(Model, Vertices, M parameter)` generation conditions.
- Three compared approaches: Random Forest baseline, Compact MLP, Deep MLP.
- Four regression targets: cycle count, removed-edge count, reduced value and reduction percentage.
- Two evaluation protocols: stratified random holdout and strict unseen-condition holdout.
- Test-set performance is documented using MAE, RMSE and R²; learning curves, error breakdowns and permutation importance are included.
- A controlled CompactMLP learning-rate ablation (0.0003 / 0.001 / 0.003) is included; its best model is saved separately.

## Project layout

```text
deep_learning_economic_graphs/
├── data/
│   ├── raw/                  # Original supplied CSVs and experiment register workbook
│   └── processed/            # Enriched dataset, modeling matrix, quality checks, split manifests
├── src/
│   ├── data.py               # Loading, validation, derived features, density correction
│   ├── models.py             # CompactMLP and DeepMLP architectures
│   ├── experiment.py         # Reproducible training, validation, testing and analysis
│   ├── predict.py            # CLI demonstration for a new generator configuration
│   └── gui_inference.py      # Shared prediction logic, domain checks and consistency rules
├── app.py                    # Streamlit graphical interface
├── run_gui.bat               # Windows one-click GUI launcher
├── results/
│   ├── figures/              # Learning curves, predictions, MAE comparisons, importance
│   ├── models/               # Trained model artifacts for each target and architecture
│   ├── model_metrics.csv
│   ├── test_predictions.csv
│   ├── validation_model_selection.csv
│   └── run_metadata.json
├── reports/
│   ├── PROJECT_REPORT.md
│   ├── PROJECT_PLAN.md
│   ├── DATA_DICTIONARY.md
│   ├── GNN_EXTENSION_PLAN.md
│   ├── dataset_audit.md
│   └── diagnostic CSV files
├── tests/
├── requirements.txt
└── run_project.py
```

## Quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_project.py
```

The run regenerates the processed datasets, quality checks, data splits, trained models, metrics, predictions and figures. The default seed is `42`. The command-line training script forces Matplotlib's non-interactive `Agg` backend while retaining four Random Forest workers for reasonable training speed. The `Agg` setting is inherited by worker processes and avoids Tkinter/Tcl shutdown crashes that can occur on Windows with the default TkAgg GUI backend.

To run the automated checks without retraining the models, use `python run_project.py --test` (or double-click `run_tests.bat`). This checks the dataset pipeline, splits, prediction bounds and saved-model inference.

## Start the graphical interface

After installing the requirements, run the following command from the project root:

```powershell
streamlit run app.py
```

The application opens in the browser on the local machine. On Windows, `run_gui.bat` can also be double-clicked. The interface contains five areas: overview, MOHO prediction, dataset exploration, model evaluation and usage guide. It uses the existing trained artifacts under `results/models/` and does not start a new training run.

The prediction view defaults to automatic protocol selection. When the family / vertex / M condition and the amount range are represented in the supplied data, it uses the `random_stratified` artifacts; for a new `(Model, Vertices, M)` condition, it uses the separate `unseen_condition` artifacts. The selected architecture is read from validation results, not from the test set. In the current run, Random Forest won for all four targets under `random_stratified`; CompactMLP won validation for CyclesFound, RemovedEdges and Reduction_Percent under `unseen_condition`, while Random Forest won for ReducedValue. The UI can optionally display all candidates side-by-side for research comparison.

The GUI calculates a coherent default edge count from the selected family, V and M using the supplied generator records. `FullAmount` is initialized from the median observed mean edge value. Manual edge-count overrides are marked as advanced and are checked against the data before prediction. In the recommended inference mode, `ReducedValue` is derived from `Reduction_Percent × FullAmount / 100`; the inference layer also enforces the zero-state relation observed in every supplied row (`RemovedEdges = 0` implies zero reduction). This prevents contradictory aggregate outputs. These checks do not turn the estimates into exact graph-level MOHO results.

## Run the prediction demonstration

Example using a hypothetical ER configuration:

```powershell
python src\predict.py --model ER --vertices 1000 --edges 1000 --m 1 --full-amount 55000
```

By default, the CLI uses `--split-strategy auto`: it selects `random_stratified` for represented conditions and `unseen_condition` for new generator settings. It prints only the architecture selected by validation for each target. To force a protocol, use `--split-strategy random_stratified` or `--split-strategy unseen_condition`. To display all candidate architectures for research comparison, add `--compare-all`. The program validates the relationship between family, V, M and E; it rejects arbitrary, inconsistent edge counts. These are estimates of expected aggregate results for that generator setting; they do not replace a MOHO run on a known edge list. The same prediction logic is available in the graphical interface.

## Dataset provenance

The workbook `data/raw/tesztbázis_kódok.xlsx` maps the files as follows:

| File | Graph family | Generator | Records in supplied CSV |
|---|---|---|---:|
| `12.csv` | ER | `GEN_ER_03` | 1,063 |
| `13.csv` | BA | `GEN_BA_02` | 1,535 |
| `14.csv` | MBA | `GEN_MBA_02` | 1,416 |

The workbook's iteration notes are one lower than the CSV row count for `12.csv` and `14.csv`. All actual CSV records are retained and this discrepancy is documented in `reports/dataset_audit.md`.

## Method summary

### Inputs available before MOHO

- graph family (ER / BA / MBA; one-hot encoded)
- vertex count
- initial edge count
- directed graph density recomputed as `E / [V(V-1)] × 100`
- generator parameter `M`
- `FullAmount` (treated as the initial aggregate edge weight)
- mean initial edge value (`FullAmount / Edges`)

### Targets produced by MOHO

- `CyclesFound`
- `RemovedEdges`
- `ReducedValue`
- `Reduction_Percent`

`ID`, `ExecutionTime_ms`, and all MOHO outcome fields are excluded from the input feature matrix. This prevents target leakage. `ExecutionTime_ms` is not a target in the main experiments because it depends heavily on implementation and execution environment.

### Models

1. **Random Forest** – classical non-neural baseline.
2. **CompactMLP** – two hidden layers (64, 32), ReLU, 0.05 dropout.
3. **DeepMLP** – four hidden layers (128, 96, 64, 32), LayerNorm, GELU and dropout.

### Training

- AdamW, learning rate `0.001`, weight decay `0.0001`.
- MSE loss on standardized transformed targets.
- `log1p` target transformation for counts and `ReducedValue`; identity transform for reduction percentage.
- StandardScaler is fit on training data only, separately for each split.
- Full-batch optimization (the tabular dataset is small enough to fit in memory).
- Maximum 200 epochs, early stopping patience 20, ReduceLROnPlateau scheduler, gradient clipping.

### Evaluation

- `random_stratified`: 65% train / 15% validation / 20% test, stratified by graph family. It tests independent random realizations when the generation conditions also occur in training.
- `unseen_condition`: groups entire `(Model, Vertices, M parameter)` conditions into train, validation and test. No condition group overlaps between splits. This is a stricter test of generalization to parameter settings not seen during training.

Model selection uses validation MAE only. The test set is used only for final reporting.

## Important findings

- The Random Forest baseline performs extremely well on the random holdout. This indicates that the aggregate MOHO outcomes are strongly structured by the known generation configuration.
- On unseen conditions, CompactMLP is selected by validation for three of the four targets and performs strongly. This provides evidence that a neural model can interpolate across held-out parameter combinations.
- The deeper architecture does not consistently improve results. More layers are not automatically better for this relatively small tabular dataset.
- The `M parameter` is the dominant feature in the reduction-percentage permutation analysis. Results should be interpreted alongside correlated inputs and the specific synthetic generator design.

See [`reports/PROJECT_REPORT.md`](reports/PROJECT_REPORT.md) for the detailed results and interpretation.

## Reproducibility and responsible interpretation

- Original source files are preserved under `data/raw/`.
- Processed datasets and split manifests are generated by code.
- A fixed seed (`42`) is used throughout.
- The scaler is fit on training data only.
- Test records do not participate in model selection.
- Predictions are restricted to the parameter/domain ranges represented in the supplied data; extrapolation beyond them is not validated.
- The synthetic ER/BA/MBA networks are experimental proxies, not direct observations of real firms or real payment networks.
- The inference layer checks empirical generator consistency and reconciles linked outputs. It does not claim that an MLP prediction is exact for a parameter combination absent from the source data.

## Current limitation and next extension

A genuine GNN requires the node and directed weighted edge list for every generated graph, e.g. `graph_id, source, target, weight`, with `graph_id` matching `Sample_ID`. The current files do not contain those structures. The recommended next step for the TDK extension is to modify the C++ generator/output pipeline to save each graph's edge list and its random seed, then train graph-level GCN / GraphSAGE / GAT models.

## Model selection and interpreting MLP results

The saved model candidates are retained so the project can compare a classical baseline with two neural architectures. The two split strategies answer different questions. `random_stratified` estimates performance on new stochastic realizations under conditions represented in the training set; Random Forest has the lowest validation MAE for all four targets in this protocol. `unseen_condition` withholds entire `(Model, Vertices, M)` groups; CompactMLP is selected for `CyclesFound`, `RemovedEdges` and `Reduction_Percent`, while Random Forest is selected for `ReducedValue`. The interactive prediction view and default CLI choose the split automatically: known conditions use `random_stratified`, while new generator settings use `unseen_condition`.

The input-range warning is important: staying inside the minimum and maximum of each individual parameter does not guarantee that a particular combination is well represented in the dataset. The automatic protocol selection and generator-parameter checks reduce accidental misuse, but estimates for rare or unseen combinations remain uncertain. The default graph-UI settings derive E and the initial FullAmount from the selected generator configuration; advanced users may override E, but the input must remain consistent with the source records.

Terminal commands:

```powershell
# Automated checks, without retraining
python run_project.py --test

# Rebuild data and retrain all candidates
python run_project.py --train

# Automatic protocol selection: random_stratified for known conditions,
# unseen_condition for new (Model, V, M) conditions
python src\predict.py --model ER --vertices 1000 --edges 1000 --m 1 --full-amount 55000

# New stochastic realization under already represented conditions
python src\predict.py --model ER --vertices 1000 --edges 1000 --m 1 --full-amount 55000 --split-strategy random_stratified

# Optional comparison with all architectures
python src\predict.py --model ER --vertices 1000 --edges 1000 --m 1 --full-amount 55000 --compare-all
```


## Windows training shutdown error (Tkinter / Tcl_AsyncDelete)

If training ends with messages such as `Image.__del__`, `Variable.__del__`, `RuntimeError: main thread is not in main loop`, or `Tcl_AsyncDelete: async handler deleted by the wrong thread`, the problem is the GUI plotting backend during Python shutdown, not a neural-network loss or target error. The CLI now explicitly selects Matplotlib `Agg` before importing `pyplot` and disables Random Forest worker processes. Start training with `python run_project.py --train` from the project root. The first lines should include `Matplotlib backend: Agg (non-interactive)`. If an older copy still prints `TkAgg`, it is not the corrected version.

Do not set `MPLBACKEND=TkAgg` for command-line training. The Streamlit interface uses Plotly and is independent from the Matplotlib backend used by the training report generator.
