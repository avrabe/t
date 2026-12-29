# Smoke comparison

Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.

| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/sequence | Throughput sequences/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised_linear | 42 | 1.000000 | 1.000000 | 0.000000 | 0.000911 | 1097128.664317 |
| supervised_mlp | 42 | 1.000000 | 1.000000 | 0.000000 | 0.001074 | 930909.095953 |
| supervised_temporal | 42 | 1.000000 | 1.000000 | 0.000000 | 0.001513 | 660938.966900 |
| random_temporal | 42 | 0.542122 | 0.000000 | 0.000000 | 0.001516 | 659793.541578 |
| temporal_jepa | 42 | 1.000000 | 1.000000 | 0.000000 | 0.001419 | 704596.540417 |

Thresholds were selected only on the configured validation or calibration split. False-alerts/day and detection delay are null because the input lacks the required timestamps and observation window.
The temporal arm is a simplified stop-gradient latent-prediction prototype; parameter counts and training budgets are recorded but not controlled as a scientific ablation.
