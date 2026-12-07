# Project implementation plan and completion status

## Project question

Can the expected cycle count and debt-reduction outcomes of the MOHO algorithm be predicted from pre-run graph-generation settings and aggregate input values for directed ER, BA and MBA graph families?

## Delivered work

| Requirement | Implementation | Status |
|---|---|---|
| Problem definition | Prediction of MOHO's aggregate outputs | Done |
| Own dataset | 4,014 generated experiment rows from ER/BA/MBA | Done |
| Dataset provenance | Workbook-to-CSV mapping recorded | Done |
| Data cleaning | Type conversion, missing-value and logical checks | Done |
| Feature engineering | Corrected directed density, mean initial edge value, log transforms, model one-hot encoding | Done |
| Leakage prevention | Post-MOHO fields, IDs and runtime excluded from inputs | Done |
| Train/validation/test | Random stratified and unseen-condition splits | Done |
| Baseline | Random Forest regressor | Done |
| Neural models | CompactMLP and DeepMLP in PyTorch | Done |
| Training | AdamW, MSE, target scaling, scheduler, early stopping, learning curves | Done |
| Hyperparameter/architecture comparison | Two neural architectures plus a controlled CompactMLP learning-rate ablation (0.0003 / 0.001 / 0.003) | Done |
| Evaluation | MAE, RMSE, R² on independent test data | Done |
| Error analysis | By graph family, graph size, density quartile; hard cases exported | Done |
| Interpretability | Permutation importance for Random Forest and DeepMLP on reduction percentage | Done |
| Reproducibility | Fixed seed, scripts, raw data, processed data, manifests, saved artifacts | Done |
| Demonstration | CLI predictor compares all fitted models | Done |
| Transfer learning | Not applied; no suitable pretrained model for this custom tabular target/domain | Justified omission |
| GNN | Not trained because edge lists are absent | Data export needed |

## Methodological decisions

1. The primary target set is regression: `CyclesFound`, `RemovedEdges`, `ReducedValue`, and `Reduction_Percent`.
2. Counts and absolute reduced value are log-transformed before standardization to reduce skew; percentage is kept on its original scale.
3. Feature scaling and target scaling are estimated on training rows only.
4. The first split tests new stochastic samples from known conditions. The second split holds out entire `(Model, Vertices, M)` conditions and therefore tests a more demanding form of generalization.
5. The model architecture is selected by validation MAE. The test set is not used for model selection.
6. The current result is a parameter-conditioned expected-outcome predictor, not a graph-topology-aware predictor for an individual edge list.

## Next steps for the TDK extension

- Export each generated graph's directed, weighted edge list and random seed.
- Store `Sample_ID`, `source`, `target`, `weight`; use an identical graph ID in metadata and graph storage.
- Add topological features such as in/out-degree distribution, reciprocity, weak/strong component counts, clustering proxies and centrality statistics.
- Train a graph-level GCN / GraphSAGE / GAT model and compare it against the existing MLP under identical graph-level splits.
- Consider cross-generator transfer: train on two graph families, test on the third, with careful domain-shift interpretation.
- Validate the predictor on real transaction-network data only if lawful, anonymized and sufficiently documented records become available.
