# Research landscape and evidence register

Snapshot: **2026-12-29**. This is a focused scan, not a systematic review or a claim of exhaustive coverage. The latest prioritized findings and data protocol are in the [2026-12-29 focused research memo](research-2026-12-29.md).

## 1. GEPA is not JEPA

**GEPA** (`arXiv:2507.19457`) is *Genetic-Pareto*, a reflective prompt-evolution method for compound AI systems. It uses natural-language reflection and Pareto-front search to improve prompts. It is not a world model and is not a joint-embedding architecture.

**JEPA** is a representation-learning objective: encode observations into latent variables and predict a target latent representation from context, optionally conditioned on actions. The loss is in representation space rather than a requirement to reconstruct every pixel or token. This can discard unpredictable detail, but it does not automatically produce a causal model, a universal model of reality, or a useful detector.

The distinction matters for the backlog: GEPA could later be investigated as a prompt-optimization tool around an experiment harness, but it is not evidence for or against JEPA-IDS.

## 2. What AMI Labs is doing

[AMI Labs](https://amilabs.xyz/) describes Advanced Machine Intelligence as a frontier lab building systems that understand the real world, maintain persistent memory, reason and plan, and remain controllable and safe. Its public description emphasizes abstract representations of continuous, noisy sensor data, prediction in representation space, and action-conditioned world models for planning with guardrails. Its listed locations are Paris, New York, Montreal, and Singapore.

### Public timeline

| Date | Public signal | Interpretation for this project |
| --- | --- | --- |
| 2026-03-10 | [Official launch update](https://amilabs.xyz/updates): $1.03B USD round, co-led by Cathay Innovation, Greycroft, Hiro Capital, HV Capital, and Bezos Expeditions; team operating across four locations. | AMI is a well-funded world-model research lab, not an IDS vendor announcement. |
| 2026-06-30 | AlphaXiv organization listing includes **AdaJEPA: An Adaptive Latent World Model**. | Adaptation and recalibration are relevant to drift, but visual-world-model results do not transfer automatically to network telemetry. |
| 2026-07-20 | Listing includes **Patch Policy: Efficient Embodied Control via Dense Visual Representations**. | Frozen representations can be useful for control; this is not IDS evidence. |
| 2026-08-24 | Listing includes **LpWM: A Case for Sparse Representations in World Models**. | Sparsity and planning are possible design axes for later experiments. |
| 2026-09-20 | Listing includes **MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space**. | Temporal collapse is a relevant failure mode to test in sequential network data. |
| 2026-09-28 | Listing includes **AD-E2E-JEPA: A Joint-Embedding Predictive Architecture For End-to-End Autonomous Driving**. | Action-conditioned planning is distinct from detection. |
| 2026-10-05 | Listing includes **H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning**. | Hierarchy is a candidate ablation, not a prerequisite for the first IDS test. |
| 2026-10-06 | Listing includes **Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models**. | Dynamics preservation may matter for response models; it is separate from detection metrics. |
| 2026-10-11 | Listing includes **LeHami: Symplectic Latent Dynamics Toward Long-Horizon Rollouts in World Models**. | Long-horizon latent dynamics are a response-model research direction. |
| 2026-10-29 | Listing includes **Proving and Improving the Platonic Representation Hypothesis with JEPAs**. | Representation alignment is a representation-level claim, not an operational IDS result. |
| 2026-11-08 | Listing includes **Self-Supervised Collapse Prevention with Score-Based Entropy Maximization**. | Collapse prevention belongs in the ablation plan. |
| 2026-11-18 | Listing includes **Counterfactual World Models: JEPAs That Reason About "What If"** and **The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps**. | Counterfactual and geometry claims require action/intervention data; observational IDS flows alone cannot establish them. |
| 2026-12-03 | Listing includes **Scaling Laws for End-to-End LeVJEPA Pretraining** and **DOLA: Latent Action Representation Learning from Delta Observations**. | Compute scaling and latent actions are possible later optimizations. |
| 2026-12-08 | Listing includes **EgoExoWM: Agent-Environment Factorization for World Models**. | Factorizing agent and environment may inspire graph/context models. |
| 2026-12-17 | Listing includes **Multiple Shooting for Gradient-Based Planning with World Models**. | Planning optimization is outside the initial detector-only milestone. |

The paper titles and dates above come from the [AlphaXiv AMI organization page](https://www.alphaxiv.org/organizations/ami), which listed 20 papers and 38 researchers when captured. The page is a discovery index, not a substitute for reading each paper or confirming affiliations, peer review, and reproducibility. The official [AMI updates page](https://amilabs.xyz/updates) is the source for the launch and funding statement.

**Direction:** AMI's public trajectory is toward general real-world perception, latent dynamics, adaptation, hierarchical planning, and action-conditioned control. Nothing in this snapshot establishes that AMI is building an intrusion-detection product or that its visual/robotics results solve network security.

## 3. JEPA and other world-model approaches

| Effort | Approach identified in the scan | What would count as relevant evidence |
| --- | --- | --- |
| AMI Labs | Latent prediction, action-conditioned world models, adaptation and planning | Peer-reviewed or replicated results on the target modality and task |
| Meta FAIR | JEPA/I-JEPA/V-JEPA research lineage | Representation and downstream results with controlled baselines |
| Primate Intelligence | JEPA-oriented world-model/robotics effort identified in the landscape scan | Public technical evidence and independent replication |
| PhAI Labs | Physics/AI hybrid world-model effort identified in the scan | Evidence that physical constraints improve prediction or control |
| Z Robotics | Robotics/world-model effort identified in the scan | Task-level results, not only a latent-space visualization |
| World Labs | Generative/spatial world models, including Marble | 3D consistency, interaction, and downstream task evidence |
| Wayve | GAIA-3 generative world-model approach for driving | Future-frame or action-conditioned evaluation in driving |
| Runway | GWM-1 generative world-model approach | Controllability and generalization evidence |
| CyberWorld | Dreamer-style RSSM for autonomous cyber defense | Simulator response results; it is not a JEPA-IDS detection result |

Useful reference points include [World Labs Marble](https://worldlabs.ai/blog/marble-world-model), [Wayve GAIA-3](https://wayve.ai/thinking/gaia-3/), and [Runway GWM-1](https://runway.com/research/introducing-runway-gwm-1). These are contrasting architectures, not direct competitors in an IDS benchmark.

## 4. Generalized world models beyond the physical world

JEPA is domain-agnostic as an architecture: the encoder and predictor can operate on text, tabular flows, graphs, or sensor streams. That does not make it a universal model of the world. A world model needs a defined state, observations, actions or interventions, dynamics, and a task on which predictions are tested.

A useful non-physical prototype is **Intervention-JEPA** for cloud infrastructure control:

- state: latent service and dependency state;
- observations: metrics, logs, traces, and topology;
- actions: simulated traffic shifts, feature flags, or defensive controls;
- prediction: latent consequences of an action;
- test: counterfactual or held-out intervention prediction in an approved simulator.

This is a research hypothesis only. It must not be tested by experimenting on production systems.

## 5. IDS evidence and state of the art

| Reference | What it supports | Limitation / caution |
| --- | --- | --- |
| `REF-002` JA4-JEPA, `arXiv:2607.08465` | Direct JEPA-style network-fingerprint representation experiment | Uses protocol-family probes and synthetic anomaly proxies, not labeled operational intrusions. **v2 was withdrawn** for substantial revision and further validation; do not cite its numbers as reliable evidence. |
| `REF-003` Bekhzod Anvarov thesis, Politecnico di Torino, 2026 | Direct JEPA representation-learning investigation on drifting network traffic | Not peer-reviewed; author reports better linear separation but no reduction in cross-year performance drop, plus label-meaning and benchmark-metric inconsistencies. PDF was not retrieved for this baseline. |
| `REF-004` T-JEPA, ICLR 2025 | Augmentation-free tabular JEPA and strong general tabular results | Not an IDS-specific evaluation; use as a baseline, not proof of IDS benefit. |
| `REF-005` Tabular representation learning for NIDS, `arXiv:2605.02519` | TabICL best on CIDDS for supervised classification; autoencoders and end-to-end Transformers competitive on average rank | No universal winner; supervised methods substantially outperformed unsupervised anomaly detection; transfer varies and rare attacks remain problematic. |
| `REF-006` MAWIFlow, `arXiv:2506.17041` | Real trans-Pacific backbone traffic from January 2011, 2016, and 2021; tree classifiers degrade over time and CNN-BiLSTM generalized better in its experiments | Benchmark labels and preprocessing must be audited before using it as a decisive test. |
| `REF-007` SAFE, `arXiv:2502.07119` | Masked-autoencoder self-supervised IDS baseline | MAE is adjacent representation learning, not JEPA evidence. |
| `REF-008` Non-contrastive SSL for NIDS, `arXiv:2510.02349` | Compares non-contrastive SSL, encoders, augmentations, DeepSVDD, and autoencoders | Augmentation and dataset choices strongly affect conclusions. |
| `REF-009` CND-IDS, `arXiv:2502.14094` | Continual novelty detection under changing streams and scarce labels | Continual adaptation introduces forgetting, poisoning, and evaluation-protocol risks. |
| `REF-010` CyberWorld, `arXiv:2609.31893` | Dreamer-style latent dynamics for simulator-based autonomous cyber defense | Response/model-based RL evidence, not detection SOTA and not JEPA. |

The IEEE paper at DOI `10.1109/TNSM.2024.3454777` was also noted. Its public description mentions positive/negative pairs, suggesting a contrastive acronym collision rather than LeCun-style JEPA. The full text was inaccessible during the scan, so it is not used as evidence here.

**Current conclusion:** no convincing replicated evidence was found that LeCun-style JEPA is currently IDS state of the art. The strongest near-term opportunity is a rigorous test on temporal, drifting, label-scarce, multi-stage behavior with strong baselines and an explicit false-alert budget. A result that JEPA only improves a probe or reconstruction metric would be representation evidence, not operational detection evidence.

## 6. Focused update — 2026-12-29

| New evidence | Decision impact |
| --- | --- |
| `REF-011` tabular JEPA-PFN recipe, `arXiv:2609.25541` | Encoder-read wiring avoided collapse in the authors' recipe, but the JEPA arm still trailed value-only at convergence and cost more compute. Require matched latent-zero controls and collapse diagnostics. |
| `REF-012`/`REF-013` TabICL and TabICLv2 | Strong general tabular baselines with different versions and compute profiles. The NIDS TabICL result used v1 and random splits; do not attribute it to v2. |
| `REF-014` LeJEPA/SIGReg | A distinct regularization mechanism to ablate, not a universal fix. Current code is CC BY-NC 4.0 and needs license review. |
| `REF-015` prior shift and `REF-016` shortcut learning | De-duplicate before splitting, use capture/group holdouts, exclude host/timestamp shortcuts as predictors, and include threshold-only and reweighting controls. |
| `REF-017` multi-tier CIC benchmark | Tree ensembles saturate binary/coarse CIC tasks; rare classes and cross-dataset transfer are the useful research problems. |
| `REF-018` anomaly-benchmark critique | Include a trivial per-feature quantile baseline and declare scenario-specific metrics before model comparison. |
| `REF-019` cross-network transfer | Use a common exporter and feature audit; transfer remains dataset-pair dependent. |
| `REF-020` feature suppression | Low latent loss does not prove task-relevant information was retained; visual/robotics TD/CARE results are not NIDS proof. |
| Beyond IID `arXiv:2606.30410` and TabPFN-3.5 `arXiv:2609.17895` | Modern foundation models are important comparators, but grouped/temporal protocol, group-ID exposure, weight licenses, and compute can change both results and claims. |

The focused search still found no new replicated operational JEPA-IDS winner. MAWIFlow is a conditional temporal-data lead: the arXiv v1 random-split protocol and the current repository's newer time-split claims must be reconciled, and raw MAWILab rights are separate from the pipeline's MIT license. No dataset or checkpoint was downloaded for this update.

## 7. Source register

- [GEPA paper](https://arxiv.org/abs/2507.19457)
- [JA4-JEPA paper and withdrawal notice](https://arxiv.org/abs/2607.08465)
- [Politecnico di Torino 2026 thesis listing](https://webthesis.biblio.polito.it/view/classes/CLASSE=5FLM-32/2026.html)
- [Thesis author summary](https://github.com/virtsudo/virtsudo)
- [T-JEPA](https://arxiv.org/abs/2410.05016)
- [Tabular representation learning for NIDS](https://arxiv.org/abs/2605.02519)
- [MAWIFlow](https://arxiv.org/abs/2506.17041)
- [SAFE](https://arxiv.org/abs/2502.07119)
- [Non-contrastive SSL for NIDS](https://arxiv.org/abs/2510.02349)
- [CND-IDS](https://arxiv.org/abs/2502.14094)
- [CyberWorld](https://arxiv.org/abs/2609.31893)
- [Tabular JEPA-PFN recipe](https://arxiv.org/abs/2609.25541)
- [TabICL](https://arxiv.org/abs/2502.05564) and [TabICLv2](https://arxiv.org/abs/2602.11139)
- [LeJEPA](https://arxiv.org/abs/2511.08544)
- [Prior Shift in Disguise](https://arxiv.org/abs/2612.00810)
- [Unmasking Shortcut Learning](https://arxiv.org/abs/2609.28725)
- [Multi-Class, Multi-Tier NIDS](https://arxiv.org/abs/2609.36039)
- [Rethinking Anomaly Detection Benchmarks](https://arxiv.org/abs/2507.15584)
- [Generalizing Across Networks](https://arxiv.org/abs/2612.17143)
- [Mitigating Feature Suppression in JEPA](https://arxiv.org/abs/2612.16728)
- [Beyond IID](https://arxiv.org/abs/2606.30410) and [TabPFN-3.5](https://arxiv.org/abs/2609.17895)
