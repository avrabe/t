# Smoke comparison

Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.

| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/sequence | Throughput sequences/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised_mlp | 42 | 0.852350 | 0.960000 | 0.173913 | 0.003487 | 286803.456056 |
| temporal_jepa | 42 | 0.545493 | 0.000000 | 0.043478 | 0.005017 | 199304.096838 |

Thresholds were selected on validation only. False-alerts/day and detection delay are null because the input lacks the required timestamps and observation window.
The temporal arm is a simplified stop-gradient latent-prediction prototype; parameter counts and training budgets are recorded but not controlled as a scientific ablation.
