# Smoke comparison

Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.

| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/event | Throughput events/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised_linear | 42 | 1.000000 | 1.000000 | 0.000000 | 0.003950 | 253184.588544 |
| supervised_mlp | 42 | 0.910714 | 0.833333 | 0.076923 | 0.004614 | 216722.879013 |
| quantile_control | 42 | 0.958333 | 1.000000 | 0.076923 | 0.003863 | 258887.109541 |
| frequency_control | 42 | 0.187500 | 0.000000 | 0.000000 | 0.012959 | 77163.656979 |
| pca_control | 42 | 0.645751 | 0.333333 | 0.000000 | 0.006370 | 156988.952014 |
| dependency_control | 42 | 0.601984 | 0.166667 | 0.000000 | 0.026855 | 37236.666967 |
| supervised_linear | 43 | 0.213794 | 0.000000 | 0.038462 | 0.003674 | 272164.389706 |
| supervised_mlp | 43 | 1.000000 | 1.000000 | 0.038462 | 0.006349 | 157512.872655 |
| quantile_control | 43 | 0.958333 | 1.000000 | 0.076923 | 0.006702 | 149211.279270 |
| frequency_control | 43 | 0.187500 | 0.000000 | 0.000000 | 0.004026 | 248383.565518 |
| pca_control | 43 | 0.645751 | 0.333333 | 0.000000 | 0.005177 | 193167.891751 |
| dependency_control | 43 | 0.601984 | 0.166667 | 0.000000 | 0.033971 | 29436.520600 |
| supervised_linear | 44 | 1.000000 | 1.000000 | 0.000000 | 0.003948 | 253270.753685 |
| supervised_mlp | 44 | 0.976190 | 1.000000 | 0.153846 | 0.004763 | 209946.199163 |
| quantile_control | 44 | 0.958333 | 1.000000 | 0.076923 | 0.003900 | 256387.657718 |
| frequency_control | 44 | 0.187500 | 0.000000 | 0.000000 | 0.006847 | 146040.699319 |
| pca_control | 44 | 0.645751 | 0.333333 | 0.000000 | 0.005101 | 196052.001602 |
| dependency_control | 44 | 0.601984 | 0.166667 | 0.000000 | 0.033631 | 29734.664608 |

Thresholds were selected only on each record's configured training, validation, or calibration split.
Offline event-to-alert latency and operational false-alerts/day are null. Campaign delays are synthetic timestamp differences, not streaming measurements; grouped fixtures are not campaign-disjoint holdouts.
The temporal arm is a simplified stop-gradient latent-prediction prototype. Named paired controls are matched only as documented; other arms are not capacity- or compute-matched scientific ablations.
