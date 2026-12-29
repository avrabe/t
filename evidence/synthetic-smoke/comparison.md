# Smoke comparison

Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.

| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/sequence | Throughput sequences/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised_mlp | 42 | 1.000000 | 1.000000 | 0.000000 | 0.004047 | 247085.167018 |
| temporal_jepa | 42 | 1.000000 | 0.875000 | 0.000000 | 0.006981 | 143240.823428 |

Thresholds were selected on validation only. False-alerts/day and detection delay are null because the input lacks the required timestamps and observation window.
The temporal arm is a simplified stop-gradient latent-prediction prototype; parameter counts and training budgets are recorded but not controlled as a scientific ablation.
