# MAWIFlow metadata-first approval plan

## Status and boundary

**Proposed only; no data approval has been granted.** This plan does not download MAWIFlow, MAWILab, CICFlowMeter output, or any processed subset; it does not train a model or start a paid workload. The approximately 6.5 TB raw MAWILab corpus is explicitly out of scope for the first step.

The immediate deliverable is a reviewable metadata and rights audit. A later, separately approved small processed sample is optional, not implied by this document.

## Source versions that must be reconciled

| Source | What is currently known | Required caution |
| --- | --- | --- |
| MAWIFlow paper, arXiv `2506.17041v1` | Reports random 80/20 splits, heuristic labels, and a pipeline that assigns unlabeled flows to benign. | These choices can inflate random-split results and do not satisfy our temporal/entity holdout protocol. |
| Current MAWIFlow repository, commit `d7910039ac7849705b2d3c6bcfd80db8a47d1189` | The README separately claims ICISSP 2026, strictly time-respecting splits, 2007–2024 experiments, nAUT, and 2–3-year training windows. | These claims have not been reproduced or reconciled with arXiv v1. Do not merge the two descriptions into one assumed protocol. |
| Pipeline code | MIT terms were identified for the pipeline. | Code license does not grant rights in raw flows, annotations, labels, or derived datasets. |
| Raw MAWILab data and annotations | Rights are reserved separately. | Exact redistribution, research, derivative, and citation terms require review. |
| CICFlowMeter | Feature-export terms are separate. | Review the exact exporter version and license before generating or redistributing features. |

## Stage 0 — metadata-only audit

Inspect only public repository documentation, license files, DVC/configuration manifests, and small metadata listings at the pinned commit. Record exact URLs and commit SHA; do not follow DVC remote links to payload data.

The audit must produce:

1. **Rights register:** pipeline, raw capture, annotation, label, feature-export, and derived-sample terms; attribution and redistribution constraints; reviewer and decision.
2. **Version register:** arXiv version, repository commit, DVC manifest IDs, exporter version, and a written reconciliation of random-split versus time-split claims.
3. **Label semantics:** heuristic/nAUT rules, unknown-flow handling, benign assignment, attack-family definitions, label confidence, and cases where labels are unavailable.
4. **Feature-role register:** numeric predictors, capture/host/entity identifiers, absolute timestamps, and label-derived fields. Identifiers and absolute timestamps must not be exposed as predictors in the inductive unseen-entity protocol.
5. **Grouping and time register:** capture ID, host/entity ID, start/end time, timezone, collection window, and known missingness. If these cannot be established, temporal and entity claims remain blocked.
6. **Split manifest proposal:** de-duplication before splitting; earliest-period train; later validation; separate calibration; capture/entity-disjoint groups; unseen-family evaluation where supported; and one sealed final future/entity holdout touched once.
7. **Hash manifest proposal:** exact payload URL, expected SHA-256, byte size, row count, DVC hash where available, and parent manifest hash for every later-approved file.

## Stage 1 — optional small processed sample, requiring new approval

Do not start with the raw corpus. If Stage 0 identifies a rights-cleared processed artifact, request approval for one minimal sample with:

- exact HTTPS URL and pinned parent commit;
- SHA-256, bytes, rows, features, captures/entities, classes, and time range;
- license/redistribution basis and citation text;
- storage, egress, memory, CPU/MPS runtime, and cost estimate;
- a deterministic sampling manifest and all split hashes;
- confirmation that the sample can support both classes in every required development partition without using the final holdout for design.

Any hash, size, rights, or split mismatch stops before fitting. Approval for metadata inspection is not approval for payload download; approval for a sample is not approval for expanded training or deployment.

## Evaluation requirements after separate data approval

- Use at least three, preferably five, grouped repeated development splits and multiple seeds; report grouped uncertainty rather than row-wise intervals alone.
- Keep threshold and alert-budget selection on validation/calibration only. Never recycle the final test set for tuning.
- Compare trivial quantile/threshold controls, class-weight/ROS controls, strong local trees, and approved representation arms at the same alert budget.
- Report per-family recall, PR-AUC, false positives per 10,000 benign flows, calibration, cross-period degradation, and cross-network/entity transfer where the metadata supports them.
- Preserve negative, degenerate, and inconclusive results. Synthetic fixtures remain software tests, not MAWIFlow evidence.

## Cost and kill rules

Stage 0 should use local metadata inspection only; its cost is staff/agent time, with no dataset egress or training spend. Stage 1 cost is **TBD** until exact bytes and runtime are supplied. No managed or paid workload is authorized.

Stop and return for review if rights are unclear, arXiv/repository protocols remain materially unreconciled, labels are not fit for the intended claim, timestamps or entity groups are unavailable, only random-flow splits are supported, a hash differs, or the proposed sample exceeds the approved memory/budget.

## Approval record to complete

```text
Stage: metadata-only / processed-sample
Reviewer:
Decision and date:
Exact source URL and commit:
Payload URL, SHA-256, bytes, rows (Stage 1 only):
Rights and citation decision:
Label and feature-role review:
Capture/entity/time audit:
Split and final-holdout manifest hashes:
Memory, runtime, egress, and cost approval:
Remaining restrictions and kill conditions:
```
