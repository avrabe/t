# argwohn

**Does a model that learns to predict its own hidden states (a JEPA) notice unseen attacks and future network traffic better than simpler detectors, at the same false-alert budget?**

We don't know yet. This repository holds the code, controls and evidence to find out. It is offline research software, not an intrusion detector you can deploy.

## What exists

- A Python/PyTorch prototype that trains linear, MLP and temporal models, simple statistical controls, and a simplified temporal JEPA.
- Checks that recompute saved results and look for data leakage.
- Requirements, designs and draft experiments, linked with [Rivet](https://github.com/pulseengine/rivet).

## What is measured

Five small runs on synthetic data and one on 256 rows of the public CIC-IDS2017 data. From the synthetic comparison of eight models, three seeds each:

| Model | Mean PR-AUC | Mean recall | Mean recall with attack signal suppressed |
| --- | ---: | ---: | ---: |
| Supervised temporal | 1.000 | 1.000 | 0.063 |
| Value prediction only | 1.000 | 1.000 | 0.000 |
| Temporal JEPA | 0.929 | 0.667 | 0.021 |

In no saved run does the temporal JEPA beat the best supervised model on clean test data. On the CIC rows it found none of the attacks. These runs test the software; they don't answer the question. In a later test with few labels, on synthetic data made for it, pre-training on hidden states did help the same network, but predicting plain values helped more. In a second one, with strong noise added, hidden states beat values, but weighing the errors of the value predictions, without labels, beat both. All numbers, including weak seeds: [evidence](evidence/README.md).

## What isn't measured

Representative real traffic, unseen attacks at a pre-registered false-alert budget, drift over time, detection delay, live use. All experiments are drafts. Current P0 head remains CPU-verified only.

## Quick start

With Python 3.12 to 3.15 and Bash, from the repository root:

```bash
root="$(bash scripts/private-env.sh)" &&
  bash scripts/boot.sh &&
  bash scripts/install-rivet.sh &&
  export RIVET="${JEPA_IDS_TOOLS:-$root/tools}/rivet" &&
  bash scripts/check.sh &&
  bash scripts/smoke.sh "${TMPDIR:-/tmp}/jepa-ids-smoke-output"
```

`check.sh` runs all checks; `smoke.sh` trains two small models on synthetic data.

## More

- [Getting started](docs/getting-started.md), [runbook](docs/prototype-runbook.md), [repository map and limits](docs/repository-map.md), [hazard analysis](docs/hazard-analysis.md)
- Plans: [experiments](docs/experiment-plan.md), [Event-P1](docs/release-plan-event-p1.md), [runtime](docs/integrated-runtime-research-plan.md), [MAWIFlow data](docs/mawiflow-approval-plan.md), [external baselines](docs/external-baselines-approval-plan.md)
- Research: [December 2026](docs/research-2026-12-29.md), [events](docs/research-event-level-2026-12-29.md), [biology and chemistry](docs/research-biology-chemistry-2026-12-29.md)
- [Contributing](CONTRIBUTING.md), [agent handoffs](docs/agent-handoff.md)

Apache-2.0, see [LICENSE](LICENSE).
