# Biology and chemistry analogies for JEPA-IDS controls

Date: **2026-12-29**. This memo records a focused AlphaXiv review and the small synthetic controls approved from it. It is not a systematic review, a frozen experiment, or evidence that a biological/chemical result transfers to network intrusion detection.

## Approval and claim boundary

The approved work is limited to synthetic shift/deduplication/granularity checks and small **CPU-only** objective, target-layer, and robustness comparisons using the existing NumPy/PyTorch environment. No Phase C causal dense-event JEPA, MPS run, external dataset, external checkpoint, new dependency, managed workload, or live-network action is approved. EXP-001 and representative-data gates remain prerequisites for any frozen research comparison.

## Evidence and limitations

| Source | Actual claim and evidence | Limitation and project consequence |
| --- | --- | --- |
| [ProteinJEPA](https://www.alphaxiv.org/abs/2605.07554?utm_source=alphaxiv-mcp&utm_medium=mcp), `2605.07554v2` preprint | Adding latent prediction to masked-token training beat compute-matched token-only training in 78/114 comparisons. Gains concentrated on structure/homology tasks. JEPA-only training degraded every pretrained backbone and lost 17/19 ESM2-35M tasks; adding shallower targets removed much of the gain. Random-initialization gains were inconsistent. | Supports hybrid-objective and target-layer ablations, not a claim that pure JEPA helps IDS. Pretraining loss did not track downstream quality. Our controlled arms therefore preserve value-only, pure-latent, hybrid, final/intermediate/multi-depth, and skipped-pretext controls with operational metrics. |
| [PS-JEPA](https://www.alphaxiv.org/abs/10.64898/2026.11.25.769343?utm_source=alphaxiv-mcp&utm_medium=mcp), bioRxiv preprint | Masked residue-embedding prediction improved remote-homology macro F1 to 72.24 versus 67.12 for the strongest baseline, while functional and flexibility results were slightly below their best baselines. A separate decoder recovered backbone geometry without a coordinate-reconstruction objective. | Reconstruction and downstream utility are different claims; global context helped some tasks more than others. The authors disclose that pretraining proteins were not filtered against evaluation proteins. We therefore audit pretraining-to-evaluation overlap and local/global claims separately. |
| [RetroOOD](https://www.alphaxiv.org/abs/2312.10900?utm_source=alphaxiv-mcp&utm_medium=mcp), `2312.10900v1`, AAAI-copyright 2024 paper | Separating molecular covariate shift from reaction-strategy label shift exposed large performance drops. Strict minimal-template holdouts approached total failure, and IRM gains were inconsistent under selection bias/concept drift. | Covariate, label/prior, and concept shift must be separate axes. Taxonomy granularity can change the conclusion. We report source overlap, fine/coarse family overlap, and concept shift as `not_evaluated` when no independent fixture or verified time exists. |
| [Biomedical seq-JEPA-dense](https://www.alphaxiv.org/abs/2612.05651?utm_source=alphaxiv-mcp&utm_medium=mcp), `2612.05651v1`, workshop proof of concept | Dense causal next-representation prediction improved aggregated tissue classification from 88.3% to 91.9%, approaching SimCLR at 93.3%, and improved cross-image retrieval. | One run per method, different supervision/architecture, and deterministic point predictions prevent attributing the gain to dense supervision alone. This does not approve our Phase C. Any later dense causal test needs matched supervision/compute, repeated seeds, and a stochastic-future control. |
| [Cracks in Embeddings](https://www.alphaxiv.org/abs/2611.17905?utm_source=alphaxiv-mcp&utm_medium=mcp), `2611.17905v1` preprint | Four chest-x-ray JEPA encoders showed model-dependent degradation under attacks and corruptions. Embedding cosine fell as low as 0.33; AUROC dropped by as much as 0.12. A clean-trained vector-quantized bottleneck degraded all four models. | Embedding stability and task robustness are not interchangeable, and discretization is not a robustness guarantee. Our audit reloads checkpoints and reports embedding drift beside recall, FPR, PR-AUC, and per-family metrics at frozen thresholds. |

These sources motivate falsifiable controls. They do not prove that JEPA works for our data.

## Implemented synthetic protocol

### Shift, deduplication, and granularity

`src/jepa_ids/shift.py` and `shift-audit.json` report:

- exact transformed-vector duplicates and cross-split overlap, including train/pretraining to validation/calibration/test;
- source-group and row-ID overlap as a covariate/entity-leakage warning, not proof of network identity;
- attack-family overlap at configured fine and coarse granularities;
- concept/temporal shift as `not_evaluated` unless an independent fixture or verified ordering exists;
- `confirmatory: false` with explicit reasons.

The current fixture has zero exact vector overlap, overlapping synthetic source names, disjoint fine-grained attack-family names, and shared coarse `attack` labels. This demonstrates why family granularity changes the apparent label shift. It does **not** provide entity-disjoint, cross-network, verified temporal, concept-shift, campaign-disjoint, or sealed-holdout evidence.

### Objective and target-layer controls

`configs/representation-controls.json` uses the existing temporal architecture and checkpoint keys for:

- value-only prediction;
- pure final-layer latent prediction;
- hybrid latent plus value-target prediction;
- intermediate-layer latent targets;
- multi-depth latent targets;
- an explicit skipped-pretext latent-zero control;
- supervised and random-frozen context arms that are not represented as compute-matched controls.

Controlled temporal objective arms share architecture, data, seeds, the maximum epoch budget, and plateau settings; early stopping is applied independently to each arm's loss history, so completed epochs and steps are not matched. Exact wall-clock and FLOP matching is **not** claimed; measured seconds and parameter counts are preserved. These runs do not execute or freeze EXP-002, EXP-003, EXP-005, or Phase C.

### Robustness and independent recomputation

`src/jepa_ids/representation.py` reloads every checkpoint on CPU and recomputes clean test evidence before evaluating:

- seeded Gaussian noise;
- a fixed last-feature covariate drift;
- offline attack-signal interpolation toward a **training-only** benign centroid.

Thresholds remain frozen from the source run's configured selection split. Test attack labels are used only to construct the offline signal-suppression fixture, never as model inputs or for threshold selection. This is not packet-level or problem-space attacker realizability. `representation-predictions.csv`, `representation-embeddings.json`, and `representation-manifest.json` allow independent recomputation and consistency checks. Embedding drift and operational metrics remain separate.

## Acceptance and kill rules for any later frozen experiment

1. **Hybrid objective:** retain the hypothesis only if hybrid training improves pre-registered per-family recall at the same frozen alert budget over both pure-latent and value-only arms across grouped repeated splits and seeds under an exact compute budget. Kill or narrow the claim if only latent loss improves, if rare-family recall is suppressed, or if any test result influences selection.
2. **Target layer:** pre-register final, intermediate, and multi-depth arms with identical downstream capacity. Retain a target-layer claim only if it replicates across seeds and grouped splits against both single-layer controls. Kill the multi-depth hypothesis if it merely adds capacity or supervision, or if shallower targets remove the gain as ProteinJEPA reported.
3. **Robustness:** require operational improvement at unchanged thresholds, with embedding drift reported as a separate diagnostic. Kill any claim based only on stable cosine, high effective rank, low latent loss, or a discrete bottleneck. Preserve cases where embedding similarity and detection metrics move in different directions.
4. **Dense causal prediction:** remains outside this approval. A later card must separately approve causal labels, matched dense/final-step supervision, stochastic futures, repeated grouped splits, and first-event versus campaign metrics.

Clean measured outputs and negative results are preserved in `evidence/representation-controls/` and summarized in `evidence/README.md`. Run `1f1da98312d7b74f` at `9ccea6a21335a914bcdace87337e4a74b4efab72` records perfect clean scores for hybrid and intermediate targets but zero mean signal-suppression recall for both; multi-depth also trails on clean PR-AUC/recall. No result in this package is a research verdict or an operational IDS claim.
