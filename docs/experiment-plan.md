# JEPA-IDS experiment and evidence plan

## Decision frame

The initial milestone is a **detector evaluation**, not an autonomous-response demonstration.

| Claim level | Question | Minimum evidence | What it does not prove |
| --- | --- | --- | --- |
| Representation | Does latent prediction learn stable, useful features? | Frozen probes, ablations, collapse checks, drift curves | Operational detection or causal understanding |
| Detection | Does the representation improve unseen-attack detection at a fixed alert budget? | Held-out predictions, thresholds fixed before test, operational metrics, baselines, seeds | Action-conditioned prediction or safe response |
| Response | Can an action-conditioned model predict defensive interventions and improve simulated control? | Simulator interventions, counterfactual/held-out actions, Dreamer/CyberWorld and PPO baselines | Real-world safety or production readiness |

The primary card is `EXP-002`. `EXP-001` is a prerequisite data and baseline audit. `EXP-003` tests whether any gain comes from temporal latent prediction rather than capacity or a supervised head. `EXP-004` is optional and separately gated.

## Data gate

Prefer MAWIFlow or another approved dataset with real temporal structure, but do not assume its labels are correct. Before model comparison, record:

- dataset version, source URL, license/usage approval, and SHA-256 hashes;
- raw-to-flow preprocessing and feature definitions;
- label meaning, labeling process, class balance, and known inconsistencies;
- entity/network identifiers and attack-family taxonomy;
- exact train/validation/test membership and a leakage review;
- missing-value, encoding, normalization, and sequence-window rules.

If labels cannot be reconciled, the result is a data-quality finding, not a model ranking.

## Split protocol

1. **Training:** earliest period and approved training entities/attack families.
2. **Validation:** later period and/or held-out attack families for model selection and threshold selection.
3. **Final test:** future period, unseen attack families, and unseen networks/entities, touched once for the reported comparison.
4. **Stress tests:** separate future shifts, rare attacks, and entity transfer; never recycle the final test set for tuning.

All preprocessing, feature selection, class weighting, sequence construction, and threshold calibration must be fit only on the permitted training/validation partitions. The alert threshold and false-alert budget are frozen before final testing.

## Baseline matrix

Include the baselines appropriate to the data and claim; do not drop a strong baseline because it is inconvenient.

- XGBoost and Random Forest;
- TabICL;
- T-JEPA (`REF-004`);
- autoencoder/VAE and DeepSVDD;
- CNN-BiLSTM;
- DeepLog/LogBERT for sequence/log data where applicable;
- supervised Transformer where applicable;
- SAFE and non-contrastive SSL as adjacent self-supervised baselines (`REF-007`, `REF-008`);
- a simple frequency/nearest-neighbor or signature baseline for operational context.

For the optional response card only, use Dreamer/CyberWorld-style RSSM and model-free PPO baselines in CyberWheel or another approved defensive simulator.

## Metrics and acceptance rules

Report per-seed and aggregate results with confidence intervals:

- PR-AUC and, secondarily, ROC-AUC with class imbalance context;
- recall at a fixed false-positive rate;
- **false alerts per day** at the pre-registered operating point;
- time-to-detection and detection delay distribution;
- temporal degradation and performance-over-time curves;
- calibration error and reliability diagrams;
- streaming latency, memory, and throughput;
- rare-attack and unseen-family recall;
- representation-probe metrics and collapse/drift diagnostics separately.

A detector is not operationally interesting if a small average PR-AUC gain requires an unacceptable number of false alerts. The acceptance rule must state the budget numerically before the run; the current cards intentionally leave the final numeric budget to the approved data/operations review rather than inventing one.

## Evidence package

Each completed run should produce:

- the frozen card and full run commit SHA;
- exact configs, seeds, software environment, and data hashes;
- per-arm/per-seed predictions or sufficient score files;
- split manifests and leakage-check output;
- metrics, confidence intervals, calibration, and resource measurements;
- judge output and hashed evidence files;
- failures, exclusions, and deviations from the card;
- a verdict of `keep`, `tie`, `inconclusive`, or `invalid` with a human review record.

Rivet can validate the shape and hashes of this package. It cannot establish that the data labels are correct or that the judge is semantically sound.

## Card-specific decisions

### `EXP-001`: baseline reproduction and data audit

**Keep:** all planned baseline arms produce auditable per-seed outputs, the data/label report is complete, and no split leakage is found.
**Invalid/kill:** unapproved data use, unreconciled labels, future leakage, or missing predictions.
**Evidence:** data audit plus baseline reproduction report; no JEPA superiority claim.

### `EXP-002`: temporal JEPA detection comparison

**Keep:** temporal JEPA beats every pre-registered comparator on the primary operational metric at the fixed alert budget on the final unseen conditions, with uncertainty intervals and no leakage.
**Tie/negative:** overlapping intervals, a gain only on a probe metric, or a gain that disappears under temporal/entity holdouts.
**Invalid/kill:** test-set threshold tuning, future leakage, unverified labels, or missing per-seed evidence.

### `EXP-003`: ablation and representation evidence

Compare the full temporal JEPA with no temporal context, no latent predictor, a frozen/random encoder, and a supervised Transformer. Test collapse, probe performance, detection transfer, and drift. A full-model gain without a corresponding ablation difference is not evidence for the proposed mechanism.

### `EXP-004`: optional simulator response

Only after a separate safety and simulator review. Compare an action-conditioned JEPA world model with Dreamer/CyberWorld-style RSSM and model-free PPO. Measure defensive success at a fixed false-action budget, sample efficiency, and robustness to attacker/topology shifts. Never connect the agent to live infrastructure.

## Interpreting outcomes

- **Positive operational evidence:** reproducible detection improvement at the alert budget on unseen future attacks/entities, with ablations supporting the mechanism.
- **Representation-only evidence:** better probes or latent prediction without operational detection improvement; publish as a boundary result.
- **Negative/boundary evidence:** no gain, worse drift, unacceptable alerts, or high variance; retain the null result and identify the conditions tested.
- **Separate response evidence:** simulator control improvement only; never relabel it as IDS detection evidence.
- **Invalid evidence:** leakage, label failure, missing hashes, unapproved data, or judge failure; do not convert it into a negative scientific result.
