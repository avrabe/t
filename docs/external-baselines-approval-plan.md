# External-baseline dependency, license, memory, and cost approval plan

## Status and recommendation

**Proposed only.** No package has been installed, no checkpoint or dataset has been downloaded, no API has been called, and no external training has started. The synthetic P0 package continues to use only NumPy and optional PyTorch.

Recommended order:

1. Approve and reproduce local Random Forest and XGBoost baselines with exact pinned versions.
2. If their data protocol is sound, approve one small TabICL inference-only spike with an explicit checkpoint license and memory limit.
3. Defer TabPFN, LeJEPA/SIGReg, JEPA-PFN pretraining, TabICLv2 pretraining, and large benchmark reproduction unless a separate card justifies them.

## Dependency and license review

Exact package versions, source hashes, licenses, and transitive dependencies must be pinned and reviewed before installation. Random Forest and XGBoost license details are **not yet verified in this plan**; do not treat their names as approval.

TabICL's inspected `pyproject.toml` declares:

```text
torch>=2.2
scikit-learn>=1.3.0
numpy
scipy
einops>=0.7
psutil
tqdm>=4.64.0
huggingface-hub
tokenizers>=0.20
```

This is a dependency inventory, not an installed or approved environment. Checkpoint auto-download must remain disabled until its exact terms are approved.

| Method | Known evidence | Approval consequence |
| --- | --- | --- |
| Random Forest / XGBoost | Strong simple tabular comparators; exact pinned package and license review remains outstanding. | First external candidate, local CPU only after approval. |
| TabICL v1 | Code identified as BSD-3-Clause; checkpoint terms still require review. The NIDS study used v1, not TabICLv2, and 60/20/20 stratified random splits. | Small inference-only spike after code, dependency, and checkpoint approval; do not claim the NIDS random-split result transfers to our protocol. |
| TabICLv2 | General tabular ICML 2026 evidence; reported pretraining cost is 24.5 H100 GPU-days per pretrained model. | No pretraining proposed. Any inference use needs a new version-specific license and memory review. |
| TabPFN / TabPFN-3.5 | Code and weights have different terms. Reported weights permit research/evaluation but restrict commercial/production use, including internal commercial decision-making; Plus/Thinking variants use separate proprietary channels. | Defer. No API call, weight download, or production/internal-commercial use under this plan. |
| LeJEPA / SIGReg | Current repository license is CC BY-NC 4.0. | Defer pending explicit non-commercial scope and license review; do not relabel it as permissively licensed. |
| Tabular JEPA-PFN | Code/weights reported Apache-2.0 with vendored TabICL prior BSD-3-Clause; repository reports 79 GB GPU memory for the JEPA training arm. | Exceeds the available local hardware; no pretraining proposed. |
| BeyondArena-style full benchmark | Estimated approximately $50k and 16.25 wall-clock years for the full benchmark. | Do not reproduce. Extract only a small falsifiable protocol after separate approval. |

## Memory and cost envelope

Reported reference points are planning inputs, not measurements on our data:

- TabICL paper: about 100K samples/500 features within 5 GB GPU; 500K samples/500 features around 20 GB GPU and 32 GB RAM.
- TabICLv2 million-scale inference references: under 24 GB CPU and 50 GB GPU. These do not authorize pretraining or establish NIDS memory use.
- The available targets are a Mac mini M4 with 16 GB and an M1 MacBook with 32 GB. CPU comes first; MPS remains unverified until issue #2 receives an actual hardware report.

Every proposed run must record peak CPU RAM, peak GPU/MPS memory where measurable, runtime, hardware, software versions, and actual cost. Cloud cost remains null for local-only work. Any managed job, paid API, or cloud spend requires separate explicit approval with a hard budget.

## Minimum experimental contract

After dependency/checkpoint approval and a separate data approval where required:

1. Run the smallest synthetic software spike first; do not interpret it as NIDS evidence.
2. Use the same de-duplicated capture/entity-disjoint and chronological splits for every arm, with separate validation and calibration and a sealed final holdout.
3. Compare at fixed validation/calibration alert budgets using per-family recall, PR-AUC, false positives per 10,000 benign flows, calibration, latency, memory, and throughput.
4. Use at least three, preferably five, grouped repeated development splits and multiple seeds; report grouped uncertainty and cross-network/temporal transfer where supported.
5. Keep capture/host/entity IDs and absolute timestamps out of predictors. Keep any group-ID-exposed setting separate from the inductive unseen-entity protocol.
6. Match capacity/compute where feasible and preserve negative, degenerate, and inconclusive outcomes. Do not tune on the final test set.

## Approval record to complete

```text
Method and exact implementation/repository commit:
Package versions, transitive dependencies, and source hashes:
Code license reviewer/decision:
Checkpoint exact URL, SHA-256, license, and auto-download decision:
Data approval reference (separate when required):
Device, CPU RAM, GPU/MPS memory limit:
Maximum rows/features/runtime and hard cost budget:
Baseline/split/alert-budget card:
Actual measured memory/runtime/cost after an approved run:
Kill conditions and reviewer:
```

Stop if a license is unclear, a checkpoint attempts an unapproved download, memory or cost exceeds the approved envelope, the implementation version is misidentified, or the evaluation would expose entity identifiers or tune on the final holdout.
