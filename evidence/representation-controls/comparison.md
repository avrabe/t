# Smoke comparison

Software smoke evidence only. This is not a frozen experiment, a state-of-the-art claim, or an operational IDS verdict.

| Arm | Seed | Test PR-AUC | Test recall | Test FPR | Latency ms/sequence | Throughput sequences/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised_temporal | 42 | 1.000000 | 1.000000 | 0.000000 | 0.006996 | 142948.401523 |
| random_temporal | 42 | 0.938341 | 0.687500 | 0.000000 | 0.006084 | 164372.303033 |
| temporal_latent_zero | 42 | 0.996324 | 0.812500 | 0.000000 | 0.005901 | 169469.982305 |
| temporal_value_only | 42 | 1.000000 | 1.000000 | 0.000000 | 0.008927 | 112022.067123 |
| temporal_jepa | 42 | 1.000000 | 1.000000 | 0.000000 | 0.005736 | 174343.217479 |
| temporal_hybrid | 42 | 1.000000 | 1.000000 | 0.000000 | 0.007036 | 142118.002163 |
| temporal_target_intermediate | 42 | 1.000000 | 1.000000 | 0.000000 | 0.005755 | 173762.887840 |
| temporal_target_multidepth | 42 | 1.000000 | 1.000000 | 0.000000 | 0.006136 | 162961.831879 |
| supervised_temporal | 43 | 1.000000 | 1.000000 | 0.000000 | 0.020098 | 49755.266311 |
| random_temporal | 43 | 0.993056 | 1.000000 | 0.125000 | 0.005837 | 171312.632397 |
| temporal_latent_zero | 43 | 0.647092 | 0.312500 | 0.187500 | 0.007339 | 136253.705903 |
| temporal_value_only | 43 | 1.000000 | 1.000000 | 0.000000 | 0.005827 | 171621.338617 |
| temporal_jepa | 43 | 0.788478 | 0.125000 | 0.125000 | 0.005607 | 178336.566083 |
| temporal_hybrid | 43 | 1.000000 | 1.000000 | 0.000000 | 0.006955 | 143775.637813 |
| temporal_target_intermediate | 43 | 1.000000 | 1.000000 | 0.000000 | 0.007060 | 141647.449703 |
| temporal_target_multidepth | 43 | 0.515704 | 0.000000 | 0.000000 | 0.005744 | 174106.073384 |
| supervised_temporal | 44 | 1.000000 | 1.000000 | 0.000000 | 0.009446 | 105860.714050 |
| random_temporal | 44 | 0.727412 | 0.062500 | 0.000000 | 0.007369 | 135697.869239 |
| temporal_latent_zero | 44 | 1.000000 | 1.000000 | 0.062500 | 0.006166 | 162177.229927 |
| temporal_value_only | 44 | 1.000000 | 1.000000 | 0.000000 | 0.007351 | 136038.227362 |
| temporal_jepa | 44 | 1.000000 | 0.875000 | 0.000000 | 0.007625 | 131140.553414 |
| temporal_hybrid | 44 | 1.000000 | 1.000000 | 0.000000 | 0.005785 | 172852.443549 |
| temporal_target_intermediate | 44 | 1.000000 | 1.000000 | 0.000000 | 0.006389 | 156515.188498 |
| temporal_target_multidepth | 44 | 1.000000 | 1.000000 | 0.000000 | 0.006467 | 154631.203421 |

Thresholds were selected only on each record's configured training, validation, or calibration split.
False-alerts/day and detection delay are null because the input lacks the required timestamps and observation window.
The temporal arm is a simplified stop-gradient latent-prediction prototype. Named paired controls are matched only as documented; other arms are not capacity- or compute-matched scientific ablations.
