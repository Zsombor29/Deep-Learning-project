# Experiment results

- Samples: **4,014**
- Input features: **9**
- Targets: CyclesFound, RemovedEdges, ReducedValue, Reduction_Percent
- Device: `cpu`
- Model selection: validation MAE only; final test set is not used for selection.

## Validation-selected models and test performance
| Split             | Target            | Architecture   |   Validation_MAE |          MAE |          RMSE |       R2 |   Test_N |
|:------------------|:------------------|:---------------|-----------------:|-------------:|--------------:|---------:|---------:|
| random_stratified | CyclesFound       | RandomForest   |        67.2536   |    73.7788   |    144.848    | 0.999497 |      803 |
| random_stratified | RemovedEdges      | RandomForest   |        95.0957   |    96.9324   |    201.645    | 0.999668 |      803 |
| random_stratified | ReducedValue      | RandomForest   |      5200.54     |  5568.8      |  10419.6      | 0.999759 |      803 |
| random_stratified | Reduction_Percent | RandomForest   |         0.491105 |     0.495607 |      0.693304 | 0.998859 |      803 |
| unseen_condition  | CyclesFound       | CompactMLP     |       506.668    |   629.128    |    925.778    | 0.986392 |      840 |
| unseen_condition  | RemovedEdges      | CompactMLP     |       831.055    |  1113.62     |   1699.79     | 0.983197 |      840 |
| unseen_condition  | ReducedValue      | RandomForest   |     68488.2      | 67527.1      | 108636        | 0.981084 |      840 |
| unseen_condition  | Reduction_Percent | CompactMLP     |         1.10135  |     1.40659  |      2.23172  | 0.989202 |      840 |

## All model comparisons
| Split             | Target            | Architecture   |     Train_MAE |   Validation_MAE |           MAE |          RMSE |       R2 | Selected_By_Validation   |
|:------------------|:------------------|:---------------|--------------:|-----------------:|--------------:|--------------:|---------:|:-------------------------|
| random_stratified | CyclesFound       | RandomForest   |     41.0313   |        67.2536   |     73.7788   |    144.848    | 0.999497 | True                     |
| random_stratified | CyclesFound       | CompactMLP     |    502.051    |       466.054    |    520.54     |    783.98     | 0.985256 | False                    |
| random_stratified | CyclesFound       | DeepMLP        |    559.802    |       499.539    |    564.455    |   1134.57     | 0.969121 | False                    |
| random_stratified | RemovedEdges      | RandomForest   |     56.0882   |        95.0957   |     96.9324   |    201.645    | 0.999668 | True                     |
| random_stratified | RemovedEdges      | CompactMLP     |    882.13     |       815.339    |    901.778    |   1368.52     | 0.984716 | False                    |
| random_stratified | RemovedEdges      | DeepMLP        |   1016.27     |       912.48     |   1020.22     |   1915.65     | 0.970053 | False                    |
| random_stratified | ReducedValue      | RandomForest   |   3199        |      5200.54     |   5568.8      |  10419.6      | 0.999759 | True                     |
| random_stratified | ReducedValue      | CompactMLP     |  75109.8      |     68202        |  78667.6      | 117657        | 0.969236 | False                    |
| random_stratified | ReducedValue      | DeepMLP        |  61948.5      |     54303.7      |  64453.7      | 138691        | 0.957252 | False                    |
| random_stratified | Reduction_Percent | RandomForest   |      0.304231 |         0.491105 |      0.495607 |      0.693304 | 0.998859 | True                     |
| random_stratified | Reduction_Percent | CompactMLP     |      0.988644 |         1.00467  |      0.983817 |      1.47707  | 0.994821 | False                    |
| random_stratified | Reduction_Percent | DeepMLP        |      0.735668 |         0.717733 |      0.703613 |      0.949432 | 0.99786  | False                    |
| unseen_condition  | CyclesFound       | RandomForest   |     37.9451   |       912.86     |   1082.57     |   1840.24     | 0.946233 | False                    |
| unseen_condition  | CyclesFound       | CompactMLP     |    372.304    |       506.668    |    629.128    |    925.778    | 0.986392 | True                     |
| unseen_condition  | CyclesFound       | DeepMLP        |   1153.84     |      1183.44     |   1623.73     |   3449.64     | 0.811064 | False                    |
| unseen_condition  | RemovedEdges      | RandomForest   |     52.3674   |      1474.27     |   1320.44     |   1880.63     | 0.979432 | False                    |
| unseen_condition  | RemovedEdges      | CompactMLP     |    666.553    |       831.055    |   1113.62     |   1699.79     | 0.983197 | True                     |
| unseen_condition  | RemovedEdges      | DeepMLP        |   1982.56     |      1936.86     |   2604.21     |   5452.14     | 0.827128 | False                    |
| unseen_condition  | ReducedValue      | RandomForest   |   3072.52     |     68488.2      |  67527.1      | 108636        | 0.981084 | True                     |
| unseen_condition  | ReducedValue      | CompactMLP     |  51914.6      |     69618.5      |  61020.7      |  81408.4      | 0.989378 | False                    |
| unseen_condition  | ReducedValue      | DeepMLP        | 145540        |    142106        | 174886        | 333940        | 0.82126  | False                    |
| unseen_condition  | Reduction_Percent | RandomForest   |      0.289587 |         1.94991  |      1.73242  |      2.33058  | 0.988224 | False                    |
| unseen_condition  | Reduction_Percent | CompactMLP     |      0.988409 |         1.10135  |      1.40659  |      2.23172  | 0.989202 | True                     |
| unseen_condition  | Reduction_Percent | DeepMLP        |      0.885669 |         1.75272  |      2.55     |      3.63427  | 0.971365 | False                    |

## Learning-rate ablation (CompactMLP, Reduction_Percent)
| Architecture   |   LearningRate |   BestEpoch |   Validation_MAE |      MAE |    RMSE |       R2 |   MedianAE |
|:---------------|---------------:|------------:|-----------------:|---------:|--------:|---------:|-----------:|
| CompactMLP     |         0.003  |         200 |         0.815095 | 0.777748 | 1.17905 | 0.9967   |   0.51707  |
| CompactMLP     |         0.001  |         200 |         1.00467  | 0.983817 | 1.47707 | 0.994821 |   0.654956 |
| CompactMLP     |         0.0003 |         200 |         2.64708  | 2.59067  | 3.748   | 0.966653 |   1.6757   |

## Interpretation
The `random_stratified` split estimates performance on independent stochastic graph realizations drawn from generator conditions that also occur in training. The `unseen_condition` split is more demanding: whole (graph family, vertex count, M parameter) conditions are held out, so it measures interpolation/generalization to conditions not represented in training.

The models use only pre-MOHO aggregate inputs: graph family, vertex count, initial edge count, directed density recalculated from V and E, generation parameter M, total initial edge weight, and average initial edge weight per edge. They do not use the MOHO outcomes or execution time as features.

Because the edge lists are absent, the models predict expected aggregate outcomes from generator settings and initial aggregate values. They cannot distinguish two individual graphs with identical supplied inputs but different hidden topology.

See `reports/error_by_graph_family.csv`, `reports/error_by_graph_size.csv`, `reports/error_by_density_quartile.csv`, `reports/hard_cases_reduction_percent.csv`, and the RandomForest/DeepMLP permutation-importance reports for diagnostic analyses.