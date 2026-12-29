# Smoke comparison

Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.

| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/sequence | Throughput sequences/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised_linear | 42 | 1.000000 | 1.000000 | 0.000000 | 0.004048 | 247018.410279 |
| supervised_linear_train_threshold | 42 | 1.000000 | 1.000000 | 0.000000 | 0.005266 | 189905.342864 |
| supervised_linear_class_weight | 42 | 1.000000 | 1.000000 | 0.000000 | 0.003424 | 292090.731607 |
| supervised_linear_ros | 42 | 1.000000 | 1.000000 | 0.000000 | 0.003615 | 276601.262466 |
| quantile_control | 42 | 0.582238 | 0.250000 | 0.125000 | 0.004552 | 219673.096679 |
| random_temporal | 42 | 0.448224 | 0.000000 | 0.062500 | 0.005826 | 171631.463461 |
| temporal_latent_zero | 42 | 0.986225 | 0.437500 | 0.000000 | 0.005726 | 174630.547873 |
| temporal_value_only | 42 | 1.000000 | 1.000000 | 0.000000 | 0.012397 | 80666.710300 |
| temporal_jepa | 42 | 1.000000 | 1.000000 | 0.000000 | 0.005404 | 185064.165307 |
| supervised_linear | 43 | 1.000000 | 1.000000 | 0.000000 | 0.003049 | 327946.135164 |
| supervised_linear_train_threshold | 43 | 1.000000 | 1.000000 | 0.000000 | 0.003538 | 282678.018173 |
| supervised_linear_class_weight | 43 | 1.000000 | 1.000000 | 0.000000 | 0.003106 | 321918.640506 |
| supervised_linear_ros | 43 | 1.000000 | 1.000000 | 0.000000 | 0.003302 | 302818.100310 |
| quantile_control | 43 | 0.582238 | 0.250000 | 0.125000 | 0.005237 | 190963.829198 |
| random_temporal | 43 | 0.748169 | 0.312500 | 0.062500 | 0.006086 | 164320.815780 |
| temporal_latent_zero | 43 | 0.739048 | 0.125000 | 0.000000 | 0.008236 | 121425.074974 |
| temporal_value_only | 43 | 1.000000 | 1.000000 | 0.000000 | 0.006430 | 155521.750501 |
| temporal_jepa | 43 | 1.000000 | 1.000000 | 0.000000 | 0.005942 | 168280.228350 |
| supervised_linear | 44 | 1.000000 | 1.000000 | 0.000000 | 0.003383 | 295581.974025 |
| supervised_linear_train_threshold | 44 | 1.000000 | 1.000000 | 0.000000 | 0.003918 | 255218.009096 |
| supervised_linear_class_weight | 44 | 1.000000 | 1.000000 | 0.000000 | 0.005645 | 177132.229769 |
| supervised_linear_ros | 44 | 1.000000 | 1.000000 | 0.000000 | 0.003238 | 308841.555414 |
| quantile_control | 44 | 0.582238 | 0.250000 | 0.125000 | 0.003468 | 288324.652427 |
| random_temporal | 44 | 1.000000 | 1.000000 | 0.000000 | 0.005668 | 176429.074627 |
| temporal_latent_zero | 44 | 0.996324 | 0.937500 | 0.062500 | 0.005717 | 174906.397626 |
| temporal_value_only | 44 | 1.000000 | 1.000000 | 0.000000 | 0.005739 | 174246.385611 |
| temporal_jepa | 44 | 1.000000 | 0.937500 | 0.000000 | 0.005661 | 176632.608866 |

Thresholds were selected only on each record's configured training, validation, or calibration split. False-alerts/day and detection delay are null because the input lacks the required timestamps and observation window.
The temporal arm is a simplified stop-gradient latent-prediction prototype. Named paired controls are matched only as documented; other arms are not capacity- or compute-matched scientific ablations.
