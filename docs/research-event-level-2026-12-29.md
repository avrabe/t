# Event-level intrusion detection research memo

Date: **2026-12-29**
Scope: primary papers and preprints reviewed for the JEPA-IDS prototype; no new dataset, checkpoint, dependency, or external training was used.

## Decision

The current prototype evaluates labeled **windows**, not proven single-event detection. The next useful step is not a larger JEPA model. It is an event-centric label and evaluation protocol with simple controls, followed by a causal dense-event JEPA comparison only if the controls and data protocol support it.

The literature supports four different questions that must not be collapsed into one accuracy number:

| Label/evaluation level | Question | Minimum evidence |
| --- | --- | --- |
| Event anomaly | Is this event unusual relative to approved benign behavior? | Event-level scores, a training-only normal model, and a fixed alert budget. |
| Single-event attack classification | Which attack family, if any, does this event represent? | Event-level family labels and per-family recall; an anomaly score alone is insufficient. |
| Contextual event/entity risk | Does this event matter given its entity, history, and relationship context? | Entity/capture-disjoint context, k-hop or temporal history where applicable, and a separate contextual label. |
| Campaign detection | Did a related sequence of events constitute an attack campaign? | Campaign IDs or independently verified campaign labels, first-detection delay, and campaign-level false alerts. |

Per-event scoring is not necessarily streaming detection. A model can score each event offline after buffering a window and still be unable to alert as events arrive. Campaign correlation is a separate evaluator and must not be inferred from per-event PR-AUC.

## What the primary evidence says

All arXiv identifiers below are preprints unless a peer-reviewed venue is explicitly named. Numerical results are claims from the cited paper, not results reproduced by this repository.

### Evaluation and label semantics

- **PIDSBench, `2612.12181`**: DARPA E3 was separable by a context-free single-event lookup. Layered ground truth changed ADP by up to **63 percentage points**, and the benign scenario changed detector rankings. This is direct evidence that a high score can be a dataset shortcut rather than contextual detection. Falsification test for us: include a frequency/triple lookup control and report whether it explains the apparent gain.
- **GIDS-Eval, `2609.12263`**: none of 18 detector–dataset replays could alert as events arrived; median buffering delay at 1× ingest was **40 minutes**. Snapshot windowing produced a mean **38.3% relative AP swing**, and preprocessing alignment moved AP by up to **61.8 percentage points**. An encoder-free PCA control ranked first on 2/4 datasets with up to **575× lower runtime**. At 0.1% FPR, recall was 34% on LANL and below 4% elsewhere. Test arrival unit, buffering, preprocessing, and PCA separately before attributing gains to an encoder.
- **Evaluating ML-based IDS, `2609.02469`** and **SoK: Pragmatic Assessment, `2305.00550`**: unseen-attack and pragmatic evaluations expose structural weaknesses in closed-world benchmark claims. Use unseen families, entities, and periods rather than random-row averages.
- **Outside the Closed World, DOI `10.1109/SP.2010.25`** and **Dos and Don'ts, `2010.09470`**: classical security-ML evaluation warnings remain relevant: benign data, deployment priors, and attacker adaptation can invalidate apparently strong laboratory results.
- **Generalisation assessment, `2605.04407`**: the abstract and table are not consistent. The abstract says cross-dataset accuracy below 40%, while the table reports **77.79%** for logistic regression in one direction. Use table-level evidence and preserve the discrepancy; do not repeat the headline as a settled result.

### Context, graphs, and shortcuts

- **Contextual NetFlow, `2602.05594`**: evidence for attacks is often distributed across flows, hosts, and time. Context can help, but it changes the label and the evaluation unit; it is not a free improvement to single-event classification.
- **TGN-SVDD, `2508.12885`**: Thursday precision was **0.035**, recall **0.997**, and ROC-AUC **0.994**, while the paper also exposed a source-node identity shortcut. A high ROC-AUC can coexist with an operationally unusable alert precision. Test entity-disjoint transfer and source-identity ablations.
- **Adversarial challenges, `2409.18736`**: adaptive evasion and threat models must be explicit. A detector evaluated only against static attacks does not establish robustness.
- **Deep Learning-based IDS survey, `2504.07839`**: architectural surveys are useful for baseline inventory, not proof that a particular architecture wins on our data.

### Simple and streaming controls

- **XION, `2608.26831`**: dependency-violation scoring matches or exceeds its Isolation Forest comparison in the reported scenarios and uses up to **7× lower inference time**, approximately **0.008–0.02 ms per flow**. Threshold sensitivity remains and the paper does not establish a causal JEPA advantage. Our dependency control therefore tests a real adjacent baseline, not a straw man.
- **NOS-Gate, `2601.00389`**: uses **250 ms flow windows** and K-of-M persistence. Incident recall was **0.952** versus **0.857** at achieved 0.1% FPR. Multi-flow evasion remains unevaluated; its queue mitigation is outside our detector-only scope. Test persistence and alert budget separately from the event score.
- **DeepLog, DOI `10.1145/3133956.3134015`**, **LogAnomaly, DOI `10.24963/ijcai.2019/658`**, and **LogBERT, `2103.04475`**: log sequence models are relevant adjacent baselines. In the online comparison reported for LogAnomaly, DeepLog generated **3.15× as many false alarms**. Log templates, sequence context, and alert counts must be reported rather than only anomaly loss.
- **HIDBench, `2605.21773`**: LLM host-log performance degrades on noisy data, sometimes with MCC below 0.5 and sharply increased FPR. Attack-chain reconstruction needs k-hop provenance context and adds cost. Do not substitute an LLM or a large context window for a measured event-level baseline.

### Drift, observability, and adaptation

- **Benign encrypted OPC UA connectivity, `2607.09659`**: FPR increased from **3.53–4.88%** to **8.02–9.15%** without attacks. Benign connectivity shift alone can consume an alert budget; include benign-shift tests.
- **Residual observability, `2607.17809`**: PSC Exhaustion had SLS **0.101** and median recall **0.693**; PubFlood had SLS **0.077** and median recall **0.923**. Structural signal magnitude does not rank cross-family detectability. Report per-family results rather than one aggregate.
- **Candidate promotion, `2609.04388`**: increasing candidate evidence from 512 to 2,000/class changed promotion by **+0.53, +1.67, +0.38 balanced-accuracy points**. No update policy globally dominated. Adaptation/promotion is a separate experiment with candidate-comparability controls.
- **Unlabeled disagreement drift, `2605.12803`** and **FIRCE, `2605.01962`**: drift detection and conformal evaluation are useful adjacent mechanisms, but a drift alarm is not proof that a challenger should be promoted. Keep adaptation, calibration, and rollback evidence separate.
- **Emperor/TRUSTEE, DOI `10.1145/3548606.3560609`**: provenance-based detection adds important context and evaluation lessons, but its system assumptions and data labels must be checked before transferring its results to flow events.

## Consequences for the prototype

### Phase A — event semantics and simple controls

Event-P1 uses synthetic single events only. It adds arrival timestamps, event type, source/destination groups, campaign IDs/labels, and attack-start metadata to the split manifest and prediction CSV. It implements:

1. a training-only smoothed negative-log frequency lookup over `(event_type, source_group, destination_group)` as a **shortcut audit**, not an inductive candidate;
2. training-only PCA reconstruction error;
3. training-only median/IQR scaling and pairwise dependency-residual error;
4. the existing quantile, linear, and MLP controls where compatible with `sequence_length: 1`.

Temporal JEPA, value-only temporal, and random temporal arms are deliberately excluded from this single-event config. They remain window-model comparators for a later, separately configured experiment. Synthetic grouped fixtures are software checks, not sealed confirmatory holdouts.

Event metrics distinguish per-event classification from campaign detection. They report campaign detection rate, synthetic detection-delay differences, false positives before the first true positive, and undetected campaign IDs. `event_to_alert_latency_seconds` remains `null`: offline batch scoring cannot measure streaming inference or alert-delivery latency.

### Phase B — falsifiable next experiment

Draft **EXP-005** asks:

> Does causal dense-event JEPA improve first-event and campaign detection at a fixed alert budget over frequency, quantile, PCA, supervised, and temporal baselines under unseen attacks, entities, and benign shift?

The card remains draft. Before freezing it, approve representative data and labels, repair de-duplication and entity/capture/temporal splits, create an untouched holdout, pre-register capacity/compute-matched arms and alert budgets, and implement an independent judge. Complete EXP-001 before EXP-002; EXP-005 does not bypass that order.

Acceptance requires a reproducible improvement at the frozen budget with per-family and campaign metrics, grouped uncertainty, and no test-set tuning. A tie, negative, or inconclusive result is retained. Kill rules include label ambiguity, entity/future leakage, test-set threshold tuning, missing predictions, unapproved data or dependencies, and treating offline scores as streaming evidence.

### Phase C — Mac mini handoff

The local Mac agent should first validate Event-P1 on CPU and MPS, then implement causal dense-event JEPA with matched controls on a separate branch. The cloud package intentionally does not implement Phase C. The handoff must name the exact base SHA, use one writer per branch, and leave the existing MPS issue and its old base untouched.

## Source register

The research register entries `REF-023` onward record the primary links, provenance, claims, and limitations used here. In particular, the memo relies on `2609.02469`, `2609.12263`, `2602.05594`, `2508.12885`, `2612.12181`, `2504.07839`, `2409.18736`, `2605.04407`, `2608.26831`, `2605.21773`, `2609.04388`, `2605.12803`, `2607.17809`, `2607.09659`, `2605.01962`, `2601.00389`, `2010.09470`, `2103.04475`, and `2305.00550`, plus the four DOI primary sources named above. These sources motivate tests; they do not prove that JEPA works for our data.
