# Dataset audit

- Total valid rows: **4,014**
- Source files: 12.csv, 13.csv, 14.csv
- Graph families: BA, ER, MBA
- Distinct generation conditions (Model × Vertices × M): **136**

## Source mapping
| File | Graph family | Rows in CSV | Workbook register note |
|---|---:|---:|---:|
| 12.csv | ER | 1,063 | dataset 12: 1,062 iterations |
| 13.csv | BA | 1,535 | dataset 13: 1,535 iterations |
| 14.csv | MBA | 1,416 | dataset 14: 1,415 iterations |

The one-row differences for 12.csv and 14.csv are retained rather than silently discarded. The CSV rows are sequentially identified; the workbook's iteration notes appear to be off by one for those two entries.

## Model-level coverage
| Model   |   Samples |   Vertices_Min |   Vertices_Max |   Edges_Min |   Edges_Max |   M_Min |   M_Max |   Cycles_Mean |   Cycles_Median |   Reduction_Mean |   Reduction_Median |   RemovedEdges_Mean |
|:--------|----------:|---------------:|---------------:|------------:|------------:|--------:|--------:|--------------:|----------------:|-----------------:|-------------------:|--------------------:|
| BA      |      1535 |           1000 |          10000 |        1000 |       79945 |       1 |      10 |       6513.37 |          3532   |          40.9307 |            48.3508 |            10357.1  |
| ER      |      1063 |           1000 |           6000 |        1000 |       59945 |       1 |      10 |       3946.5  |          2300   |          37.3623 |            44.503  |             6071.63 |
| MBA     |      1416 |           1000 |           8000 |        1998 |       71955 |       1 |      10 |       7056.97 |          5025.5 |          53.5498 |            57.1985 |            12819.5  |

## Quality checks
| check                                            |        count | status   |
|:-------------------------------------------------|-------------:|:---------|
| rows_with_missing_required_values                |  0           | PASS     |
| vertices_le_1                                    |  0           | PASS     |
| negative_edges                                   |  0           | PASS     |
| edges_exceed_simple_directed_capacity            |  0           | PASS     |
| nonpositive_full_amount                          |  0           | PASS     |
| negative_reduced_value                           |  0           | PASS     |
| reduced_value_exceeds_full_amount                |  0           | PASS     |
| negative_removed_edges                           |  0           | PASS     |
| removed_edges_exceed_initial_edges               |  0           | PASS     |
| negative_cycle_count                             |  0           | PASS     |
| negative_execution_time                          |  0           | PASS     |
| reduction_percent_max_abs_error                  |  4.99944e-09 | PASS     |
| removed_edges_percent_max_abs_error              |  4.99929e-09 | PASS     |
| density_source_max_abs_error_vs_2E_over_VVminus1 |  4.6         | REVIEW   |
| exact_duplicate_metric_rows_excluding_ids        | 11           | REVIEW   |
| invalid_logical_rows                             |  0           | PASS     |

## Observed issues and decisions
1. **Directed density correction.** The graph generators are documented as directed. The supplied `Density` column for ER/BA generally follows `2E/[V(V−1)]×100`, i.e. the undirected-equivalent formula. MBA also contains at least one inconsistent source value. The modeling pipeline therefore recalculates directed density as `E/[V(V−1)]×100` and retains the supplied density only for audit.
2. **No edge lists in the supplied files.** The CSVs contain aggregate graph parameters and MOHO outcomes, not node/edge identities or edge weights. This supports tabular prediction (MLP) but not a genuine GNN. A GNN must be treated as a future extension after each graph's edge list is exported and keyed by `Sample_ID`.
3. **Repeated conditions.** Each graph family includes repeated stochastic runs for many `(Vertices, M)` conditions. A normal stratified split estimates performance on new random realizations from conditions already represented in training; a second group holdout evaluates generalization to unseen `(Model, Vertices, M)` conditions.
4. **Exact duplicate result rows.** Exact duplicate metric signatures are retained because distinct generated graphs can produce the same aggregate outcomes, and no graph fingerprint is present to prove they are duplicate graph instances. Their counts are recorded in the quality-check table.
5. **Input/target separation.** `ID`, `ExecutionTime_ms`, all MOHO outcomes, and all target-derived metrics are excluded from inputs. `FullAmount` is treated as a pre-MOHO aggregate of initial edge weights, subject to confirmation from the generator's semantics.

## Modeling limitations
The current model can estimate expected MOHO outcomes from generator family and aggregate pre-run parameters. It cannot infer the outcome for a specific graph from its exact topology because the edge list is absent. Results must not be described as GNN results or as topology-aware node/edge predictions.