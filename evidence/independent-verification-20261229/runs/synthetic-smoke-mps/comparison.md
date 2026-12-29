# Smoke comparison

Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.

| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/sequence | Throughput sequences/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised_mlp | 42 | 1.000000 | 1.000000 | 0.000000 | 0.029329 | 34095.434819 |
| temporal_jepa | 42 | 1.000000 | 0.875000 | 0.000000 | 0.032730 | 30552.574430 |

Thresholds were selected only on the configured validation or calibration split. False-alerts/day and detection delay are null because the input lacks the required timestamps and observation window.
The temporal arm is a simplified stop-gradient latent-prediction prototype; parameter counts and training budgets are recorded but not controlled as a scientific ablation.
