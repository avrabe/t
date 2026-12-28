# Idea backlog

Ideas are hypotheses, not committed features. The first three items are the shortest path to useful evidence; later items depend on `EXP-001` and `EXP-002` completing without leakage or data-quality failures.

## Priority order

| Priority | Idea / artifact | Hypothesis | Next evidence | Kill or boundary condition |
| --- | --- | --- | --- | --- |
| Now | `EXP-001` data and baseline audit | A credible comparison is possible only after labels, splits, and strong baselines are reproducible. | Data/label report, split manifests, per-seed baseline outputs. | Stop model ranking if labels or usage rights cannot be reconciled. |
| Now | `EXP-002` temporal JEPA vs strong baselines | Latent temporal prediction may help when attacks and traffic drift. | Fixed-budget recall, PR-AUC, false alerts/day, delay, drift curves, confidence intervals. | Negative or tie result is valid; do not tune on final test data. |
| Now | `EXP-003` mechanism ablations | Any gain should come from temporal latent prediction, not extra capacity or a supervised head. | No-context, no-predictor, random/frozen encoder, and supervised Transformer comparisons. | If ablations do not isolate the mechanism, narrow the claim. |
| Next | `FEAT-008` uncertainty-aware JEPA | Calibrated latent uncertainty could reduce false alerts under distribution shift. | Calibration and selective-prediction curves at fixed coverage. | If uncertainty is unrelated to error or drift, do not use it as a safety gate. |
| Next | `FEAT-009` continual adaptation | Limited adaptation may recover performance without catastrophic forgetting. | Forward/backward transfer, forgetting, alert-rate stability, and rollback tests. | Stop if adaptation increases false alerts or forgets prior attack families. |
| Next | `FEAT-010` poisoning and evasion robustness | Latent predictors may be manipulated by contaminated unlabeled data or adversarial flows. | Poisoning rate sweep, evasion transfer, detection at fixed alert budget. | No robustness claim without an explicit threat model and adaptive attacker. |
| Later | `FEAT-011` explainable latent evidence | Latent change points could help analysts triage multi-stage behavior. | Analyst agreement, faithfulness tests, and time-to-triage. | A visually plausible explanation is not enough; test faithfulness and usefulness. |
| Later | `FEAT-012` graph-context JEPA | Topology and dependency context may improve entity transfer and multi-stage detection. | Graph ablations on unseen topologies and attacker strategies. | If graph features merely memorize entities, reject the claimed generalization. |
| Later | `FEAT-013` Intervention-JEPA for cloud control | Action-conditioned latent prediction may generalize beyond physical world models. | Simulator-only intervention prediction and counterfactual holdouts. | No production experiments; no causal claim from observational flows alone. |
| Later | `FEAT-014` multimodal flow/log/trace JEPA | Complementary telemetry may reveal behavior absent from flows alone. | Modality ablations, missing-modality tests, latency/memory cost. | If added modalities do not improve fixed-budget detection, keep the simpler model. |
| Separate track | `EXP-004` simulator response | A world model may improve sample-efficient defensive planning. | CyberWheel or approved simulator, RSSM/Dreamer and PPO baselines, false-action budget. | Never use live infrastructure; keep response claims separate from detection. |

## Idea notes

### Uncertainty and selective detection

Predict latent discrepancy or ensemble disagreement, then measure whether low-confidence cases can be routed to a human without exceeding the alert budget. Evaluate calibration under temporal and entity shift, not only random held-out rows.

### Continual adaptation with rollback

Compare frozen, periodic-update, and continual JEPA arms. Measure both forward transfer and backward forgetting. Every adaptation arm needs a rollback trigger based on validation-only alert rates and a poisoning review.

### Poisoning and adversarial evasion

Define who can modify training data, features, or traffic. Test both non-adaptive and adaptive attackers. Report the threat model alongside any robustness number; adversarial training can itself change the operating point.

### Explainability for analysts

Use latent change points or counterfactual feature interventions only after testing whether they identify the evidence analysts actually need. Measure triage time and agreement, and check for plausible-but-false explanations.

### Graph context and generalized world models

Start with network topology as an observed context variable. For Intervention-JEPA, use an approved cloud simulator with explicit actions and held-out interventions. This is the proposed route for testing a generalized, non-physical world model without confusing architecture generality with universal understanding.

## Backlog hygiene

- Link each approved idea to a requirement and a draft experiment card before implementation.
- Record negative results and killed ideas rather than deleting them.
- Do not freeze a card until its configurations, judge, data hashes, and split manifests are committed and reviewed.
- Re-scan AlphaXiv and primary sources before citing a preprint as settled evidence, especially withdrawn or non-peer-reviewed work.
