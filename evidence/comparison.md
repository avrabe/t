# Run comparison

Descriptive smoke-run comparison only; no judge, acceptance decision, or research verdict is produced.

| Run | Data SHA-256 | Arm | Seed | Test PR-AUC | Test recall | Test FPR |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| f43eaec363086c0d | 349c0a26b360… | supervised_mlp | 42 | 1.000000 | 1.000000 | 0.000000 |
| f43eaec363086c0d | 349c0a26b360… | temporal_jepa | 42 | 1.000000 | 0.875000 | 0.000000 |
| 014525625ef012e1 | 74382ace3eb9… | supervised_linear | 42 | 1.000000 | 1.000000 | 0.000000 |
| 014525625ef012e1 | 74382ace3eb9… | supervised_mlp | 42 | 1.000000 | 1.000000 | 0.000000 |
| 014525625ef012e1 | 74382ace3eb9… | supervised_temporal | 42 | 1.000000 | 1.000000 | 0.000000 |
| 014525625ef012e1 | 74382ace3eb9… | random_temporal | 42 | 0.542122 | 0.000000 | 0.000000 |
| 014525625ef012e1 | 74382ace3eb9… | temporal_jepa | 42 | 1.000000 | 1.000000 | 0.000000 |
| 6ea1c2c921f8718d | 0e5eed85f956… | supervised_mlp | 42 | 0.852350 | 0.960000 | 0.173913 |
| 6ea1c2c921f8718d | 0e5eed85f956… | temporal_jepa | 42 | 0.545493 | 0.000000 | 0.043478 |

Different data hashes are not scientifically comparable; the table is an inventory, not a controlled cross-dataset benchmark.
