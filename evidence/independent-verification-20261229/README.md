# Independent verification pass — 2026-12-29 (Apple Silicon macOS)

An independent re-verification of the cloud agent branch `vibe/jepa-ids-tests-8d42d3`,
executed from a different machine and OS than the original evidence environment
(macOS 27.3.1 arm64 with MPS available, versus the committed runs' Linux x86_64
CPU-only host). Work was done on the separate branch
`vibe/independent-verification-20261229`; the cloud agent's branch was not pushed
to and is not this branch's upstream. The base advanced during the session: the
full gate suite was first run at `1155b164afcfb0a515fd02f7edb501243810d955` and
re-run after rebasing onto `792478153c574504938a3ad38b1e4586967876e0` (`docs: add
agent handoff protocol`); both runs are green — see the addendum at the end.

No service, tunnel, listener, autonomous loop, or managed job was started. The
pinned reference CSV was never downloaded and no reference-data training was run;
no approval flags were used. All training below is synthetic, local, and
seconds-scale. `evidence/reference-smoke` was re-verified from its committed
artifacts only (`evaluate` recomputes metrics from saved predictions; it does not
retrain).

## Environment

| Component | Primary run | Secondary probe | Committed evidence environment |
| --- | --- | --- | --- |
| Python | 3.12.13 | 3.15.2 (machine default `python3`) | 3.12.16 |
| NumPy | 2.6.0 | 2.6.0 | 2.6.0 |
| PyTorch | 2.16.0 | 2.16.0 | 2.16.0+cpu |
| Platform | macOS 27.3.1 arm64, MPS available | same | Linux x86_64, CPU-only |
| Rivet | pinned 0.44.1 (`0ab5ee10`, SHA-256 verified by `scripts/install-rivet.sh`) | same | 0.44.1 per CI pin |

The `rivet` on this machine's PATH is a different, unpinned install: npm
`@pulseengine/rivet` 0.44.0 (`a3fa50e6`, 2026-12-10), a Node wrapper spawning a
Mach-O arm64 binary. All gate results below used the pinned 0.44.1 via `RIVET`.
See the caveats section for the comparison.

## What was run and what happened

| Step | Result |
| --- | --- |
| `scripts/boot.sh` (Python 3.12.13) | exit 0; hardware report: `mps_available: true`, `auto` would select `mps` |
| `scripts/install-rivet.sh` | exit 0; SHA-256 OK; `rivet 0.44.1 (0ab5ee10 HEAD 2026-12-23)` |
| `scripts/check.sh` (py3.12, `JEPA_IDS_DEVICE=cpu`, pinned `RIVET`) | exit 0 |
| — config check | `config_sha256 3c834ecb…`; `data_sha256 349c0a26…` (matches the committed legacy run exactly) |
| — unit/contract tests | 22/22 OK (2.368s) |
| — `evaluate evidence/synthetic-smoke` | PASS, 9 artifacts, run `f43eaec363086c0d` |
| — `evaluate evidence/synthetic-comparison` | PASS, 12 artifacts, run `014525625ef012e1` |
| — `evaluate evidence/reference-smoke` | PASS, 9 artifacts, run `6ea1c2c921f8718d` |
| — `compare` over the three committed runs | exit 0, inventory written |
| — `rivet validate` | PASS (0 warnings, 0 errors) |
| — `rivet check bidirectional` | OK (no missing inverses) |
| — `rivet check gaps-json` | total 0 |
| — `rivet coverage --strict-empty` | 100.0% overall weighted |
| — `rivet coverage --tests` | 21/21 requirements with test coverage (100.0%) |
| `scripts/check.sh` (py3.15.2, same flags) | exit 0; 22/22 OK (2.286s); identical oracle results |
| `train` + `evaluate` `configs/smoke.json --device cpu` | PASS, run `6297f501e76f8ea7` (9 artifacts, 128 predictions, 2 records) |
| `train` + `evaluate` `configs/comparison.json --device cpu` | PASS, run `a1e6e6d3a3dee817` (12 artifacts, 480 predictions, 5 records) |
| `train` + `evaluate` `configs/smoke.json --device mps` | PASS, run `df0a58fbcaa18905`; manifest records `mps_tested: true` |
| `evaluate` on the three committed copies in `runs/` | PASS ×3 (hashes intact after copy) |

Raw logs are in `logs/` (home and temp paths redacted to `$HOME`/`$TMPDIR`;
unredacted originals stayed on the local machine).

## Cross-platform reproducibility findings

1. **Synthetic data generation is bit-deterministic across platforms.**
   `data_sha256` is `349c0a26b36066b9…` (smoke) and `74382ace3eb954b4…`
   (comparison) in every fresh run and in the committed evidence — identical
   across Linux x86_64 and macOS arm64.
2. **All discrete metrics are identical across substrates.** Thresholds (at full
   recorded float precision), selection split, test/validation recall, FPR, F1,
   PR-AUC, ROC-AUC, and confusion matrices match exactly between fresh macOS CPU,
   fresh macOS MPS, and the committed Linux CPU runs — see
   `logs/discrete-metrics-table.log`. This includes exact reproduction of the
   preserved negative results: `temporal_jepa` smoke test recall 0.875 (2 FN) and
   `random_temporal` zero recall (16 FN) with PR-AUC `0.5421216804029304`
   identical in the fresh run.
3. **Continuous values differ only in low-order bits.** Training losses differ at
   ~1e-7 relative, Brier scores at ~1e-9, and checkpoint SHA-256 values differ
   (the expected consequence of different weights in the last bits). Bitwise
   weight reproducibility across CPU/MPS and across OS/architecture is **not**
   achieved; metric-level reproducibility **is**. No document reviewed claims
   bitwise weight identity, so no existing claim is violated — but the runbook's
   "Data generation is deterministic" is confirmed for data only, not weights.
4. **`config_sha256` differences are explained by schema evolution, not drift.**
   The committed legacy smoke run records its *effective* pre-phase-2 config
   (device resolved to `cpu`, null reference fields, no `min_validation_recall`);
   today's `configs/smoke.json` carries `device: "auto"` and the explicit
   `min_validation_recall: 0.0` legacy exception. The fresh CPU run's config hash
   equals the `check.sh` config-check hash; the MPS run's differs (device field).
   The comparison config hash `66b3fa47…` is identical fresh vs committed.

## Negative results, caveats, and instrument notes (preserved)

1. **No step failed on either Python.** The negative content of this pass is
   limits and observations, not red tests; everything above is recorded as
   measured, including the items below.
2. **Bitwise weight non-reproducibility across devices/platforms** (finding 3
   above) is the main negative technical result.
3. **The unpinned PATH rivet 0.44.0 satisfied all five oracles with byte-identical
   output to pinned 0.44.1 on this repo today** (`logs/rivet-version-compare.log`).
   `scripts/check.sh` falls back to `command -v rivet` when `RIVET` is unset, so
   on this machine an unpinned binary (different version, different commit) would
   silently satisfy the gate. Currently benign here; the pin exists for a reason.
4. **Instrument false alarm, recorded for honesty.** An early probe appeared to
   show PATH rivet 0.44.0 rejecting `check bidirectional`, `check gaps-json`, and
   `coverage --strict-empty` (exit 2, "unrecognized subcommand"). Root cause was
   the probe harness delivering a multi-word argument as a single argv element
   (confirmed with an argv-echo test), not a rivet defect. Re-tested with literal
   arguments, both versions exit 0 with identical output. The early probe must not
   be cited as a rivet 0.44.0 incompatibility.
5. **MPS is a single data point, not a validation.** Run `df0a58fbcaa18905`
   completed on one Apple Silicon machine with `mps_tested: true` in its manifest
   and metric parity with CPU. Its loss trajectory differs from the CPU run in
   low-order bits, consistent with genuinely distinct backend compute (no silent
   CPU fallback observed). Single seed, single machine, synthetic data only;
   deferred gate 6 (Apple Silicon MPS validation) remains a process gate.
6. **Python 3.15.2 works.** This machine's default `python3` (homebrew 3.15.2)
   bootstraps via `scripts/boot.sh` and passes the full `check.sh`. Note the
   system `/usr/bin/python3` here is 3.9.6, below the documented 3.10 minimum.
7. **Reference data untouched.** No download, no training, no approval flags;
   reference evidence was verified from committed artifacts only.

## Questions for the cloud agent

1. Should `scripts/check.sh` fail closed when `RIVET` is unset instead of falling
   back to whatever `rivet` is on PATH? Here the fallback silently selected an
   unpinned 0.44.0 and it passed everything — the gate did not catch the skew.
2. Is metric-level (not bitwise) cross-device reproducibility the intended claim?
   If so, should the runbook state it explicitly, given checkpoint SHA-256s differ
   across CPU/MPS and OS/arch while every discrete metric matches?
3. May run `df0a58fbcaa18905` (`runs/synthetic-smoke-mps/`, `mps_tested: true`)
   be cited from `evidence/README.md` as partial evidence toward deferred gate 6,
   or does that gate require a pre-registered multi-seed protocol first?
4. May these verification run directories stay committed under
   `evidence/independent-verification-20261229/`, and should `check.sh`/CI also
   `evaluate` them (today only the three original run dirs are verified)?
5. `configs/smoke.json` now defaults to `device: "auto"`, which selects MPS on
   Apple Silicon while the committed legacy evidence was produced on CPU. Should
   new evidence runs pin `--device cpu` explicitly to keep substrate comparability
   with the committed runs?

## Re-verify this directory

```bash
export PYTHONPATH="$PWD/src"
PY="${JEPA_IDS_VENV:-${TMPDIR:-/tmp}/jepa-ids-venv}/bin/python"   # after scripts/boot.sh
"$PY" -m jepa_ids evaluate --run-dir evidence/independent-verification-20261229/runs/synthetic-smoke-cpu
"$PY" -m jepa_ids evaluate --run-dir evidence/independent-verification-20261229/runs/synthetic-smoke-mps
"$PY" -m jepa_ids evaluate --run-dir evidence/independent-verification-20261229/runs/synthetic-comparison-cpu
```

Expected: PASS with run IDs `6297f501e76f8ea7`, `df0a58fbcaa18905`,
`a1e6e6d3a3dee817`; 9 / 9 / 12 artifacts checked; 128 / 128 / 480 predictions
checked. All three runs record code commit `1155b16…` with `dirty: false`,
Python 3.12.13, NumPy 2.6.0, PyTorch 2.16.0, macOS 27.3.1 arm64, seed 42, and
`claim_level: software_smoke_only` — software smoke evidence only, not a research
verdict.

## Addendum — exact base SHAs (per `docs/agent-handoff.md`)

The handoff protocol added in `7924781` requires recording the exact base commit.
This session verified two tips of `vibe/jepa-ids-tests-8d42d3`:

- **Base `1155b164afcfb0a515fd02f7edb501243810d955`** (initial tip): full
  `scripts/check.sh` exit 0 — 22/22 tests, 21/21 requirements with test coverage,
  all five pinned-Rivet oracles green, all three committed evidence runs
  re-verified. Log: `logs/check-py312-cpu.log`. The fresh training runs in
  `runs/` were executed at this code commit (recorded in their manifests).
- **Base `792478153c574504938a3ad38b1e4586967876e0`** (`docs: add agent handoff
  protocol`, pushed mid-session): this branch was rebased onto it and the full
  suite re-run — `scripts/check.sh` exit 0, **23/23 tests** (new
  `test_agent_handoff_contract` ok), **22/22 requirements** covered including the
  new REQ-021, all oracles green, all three committed evidence runs re-verified,
  and the three `runs/` directories re-verified with `evaluate` (PASS).
  Log: `logs/check-py312-cpu-7924781.log`. `7924781` did not touch `src/`, so the
  recorded training runs remain valid; `evaluate` re-verification at the new tip
  passed.

No negative results at either tip; nothing was hidden or tuned between runs.
