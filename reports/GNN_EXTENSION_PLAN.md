# GNN extension: required data and experimental design

## Why a GNN is not part of the current trained models

The supplied CSV files contain only aggregate graph and MOHO measurements. They do not include edge endpoints, node attributes or individual edge weights. Reconstructing a graph from `(Vertices, Edges, M)` would invent topology and invalidate the experiment. Therefore the current project correctly limits itself to tabular MLP models.

## Required export format

For every generated graph, save an edge-list file with at least:

```csv
graph_id,source,target,weight
ER_00001,4,8,120
ER_00001,8,21,75
...
```

The metadata row should be keyed by the exact same `graph_id` / `Sample_ID`. Also save:

- graph generator family and version;
- all graph-generation parameters;
- random seed;
- vertex count;
- initial edge count;
- aggregate initial edge value;
- the MOHO target measurements.

Node-level features can initially be structural only: in-degree, out-degree, weighted in-strength and out-strength. Edge direction and weight must be preserved.

## Proposed GNN task

Graph-level multi-target regression:

`directed weighted graph → GNN encoder → graph embedding → regression head → MOHO outputs`

Targets: `CyclesFound`, `RemovedEdges`, `ReducedValue`, and `Reduction_Percent`.

## Models to compare

- MLP on the current aggregate feature vector (existing baseline).
- GCN graph encoder.
- GraphSAGE graph encoder.
- Optional GAT attention-based graph encoder.

A fair comparison must use the same graph IDs in each train/validation/test split. Keep whole graph instances isolated between splits. For topology generalization, include a second test protocol with unseen generator conditions or a held-out graph family.

## Interpretability

For GNNs, investigate edge/node attribution and compare the most influential subgraphs with domain expectations. Treat explanations as model-attribution evidence, not as proof of economic causality.
