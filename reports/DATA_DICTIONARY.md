# Data dictionary and feature policy

## Source mapping

| Source file | Family | Workbook generator ID | CSV rows |
|---|---|---|---:|
| `12.csv` | ER | `GEN_ER_03` | 1,063 |
| `13.csv` | BA | `GEN_BA_02` | 1,535 |
| `14.csv` | MBA | `GEN_MBA_02` | 1,416 |

The three files together contain 4,014 observations. `ID` is unique only within each source file; the pipeline creates a globally unique `Sample_ID` such as `ER_00001`.

## Original CSV columns

| Column | Meaning / use | Modeling role |
|---|---|---|
| `ID` | Within-file row identifier | Metadata only; excluded from inputs |
| `Vertices` | Number of graph vertices | Input |
| `Edges` | Number of initial directed edges | Input |
| `M parameter` | Graph-generator parameter | Input |
| `ReducedValue` | Total value reduced by MOHO | Target |
| `FullAmount` | Initial aggregate edge value, as represented by the source data | Input (verify semantic definition against the generator implementation) |
| `RemovedEdges` | Number of removed edges | Target |
| `CyclesFound` | Number of cycles recorded by MOHO | Target |
| `ExecutionTime_ms` | Measured execution time | Metadata / optional future target; excluded from inputs |
| `Density` | Supplied density field | Audit only; recalculated for modeling |
| `Reduction_Percent` | `ReducedValue / FullAmount × 100` | Target |
| `RemovedEdges_Percent` | `RemovedEdges / Edges × 100` | Derived target-side metric; excluded from inputs |

## Derived fields

| Field | Definition |
|---|---|
| `Density_Directed` | `Edges / [Vertices × (Vertices − 1)] × 100` |
| `Density_Undirected_Equivalent` | `2 × Edges / [Vertices × (Vertices − 1)] × 100`; retained for diagnostic comparison only |
| `MeanEdgeValue` | `FullAmount / Edges` |
| `CycleHit` | 1 if `CyclesFound > 0`, otherwise 0; diagnostic only in the current regression experiments |
| `Generation_Condition` | `Model + Vertices + M parameter`; used for group-based splitting, never as a model input |

## Final input feature vector

- `log_vertices = log1p(Vertices)`
- `log_edges = log1p(Edges)`
- `density_directed_pct`
- `m_parameter`
- `log_full_amount = log1p(FullAmount)`
- `mean_edge_value`
- one-hot flags `model_ER`, `model_BA`, `model_MBA`

## Leakage exclusions

The following are not used as features: `ID`, `Sample_ID`, `ExecutionTime_ms`, `CyclesFound`, `RemovedEdges`, `ReducedValue`, `Reduction_Percent`, `RemovedEdges_Percent`, and other fields derived from MOHO outputs. This prevents the model from being given the answer it is supposed to predict.

## Important semantic limitation

The current CSV does not include a graph fingerprint, node list, edge endpoints or edge weights individually. `FullAmount` is therefore treated as a pre-MOHO total known before the algorithm runs. This assumption should be checked against the generator code and retained as an explicit data-definition statement in the final TDK methodology.
