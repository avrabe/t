# Locked Python dependencies

This directory pins the complete Python environment for CI and `scripts/boot.sh`.
Every package is pinned to an exact version and every emitted artifact hash is
SHA-256. Installation always runs with
`pip --require-hashes --only-binary=:all:` through the single shared consumer
`scripts/install-python.sh`. No source build, floating install, or unlocked
`pip install` remains in CI or in the scripts.

## Supported Python range

The project promises **Python `>=3.12,<3.16`** (`pyproject.toml`
`requires-python`) and the CI matrix covers exactly the four regular CPython
interpreters **3.12, 3.13, 3.14, and 3.15**. No 3.10/3.11 or `>=3.16` support is
claimed. The range is grounded in artifact metadata: NumPy 2.6.0 declares
`Requires-Python: >=3.12` and Torch 2.16.0 declares `>=3.11`, and published
wheels exist for CPython 3.12–3.15.

## Files

- `requirements.in` — the direct project input: pip 26.2.2, setuptools 78.1.0,
  NumPy 2.6.0, and Torch 2.16.0 with platform markers (`+cpu` on Linux and
  Windows, standard wheel on macOS).
- `constraints.txt` — the explicit transitive constraint `markupsafe==3.0.4`.
  This is not a new direct project dependency and is therefore deliberately not
  added to `pyproject.toml`.
- `py312.lock`, `py313.lock`, `py314.lock`, `py315.lock` — one **universal**
  (platform-independent, marker-carrying) hashed lock per supported
  interpreter. Each currently has 13 requirement entries and 277 artifact
  hashes, including 151 for MarkupSafe 3.0.4. Separate files make interpreter
  selection and the CI matrix explicit; equal totals do not mean every artifact
  is compatible with every interpreter.

`scripts/install-python.sh` selects `locks/py<major><minor>.lock` from the
**actual** interpreter it is given and fails closed on any other version.

### Why MarkupSafe is constrained

Clean-room verification found that uv 0.13.13 emitted only the host macOS wheel
hash for MarkupSafe 3.0.3 in this universal resolution. Simulated Linux and
Windows installs then failed hash enforcement on the 3.12/3.13/3.14 locks;
fresh-cache regeneration and an explicit 3.0.3 pin reproduced the same result.
The root cause was not determined. MarkupSafe 3.0.4 declares
`Requires-Python: >=3.9`, publishes CPython 3.12–3.15 wheels, and emitted the
complete 151-artifact hash set for every supported interpreter in independent
candidate verification, with no fabricated hashes. The patch-level change is
supply-chain relevant and is called out for review rather than hidden in a
transitive update.

## Regeneration

Regenerate from the repository root with **uv 0.13.13** (the version used for
these locks), using repo-relative paths so generated headers and `# via`
comments contain no absolute or scratch paths. Generated comments echo the
invocation paths, so running from the repository root is load-bearing:

```bash
uv pip compile locks/requirements.in --constraints locks/constraints.txt --output-file locks/py312.lock --generate-hashes --only-binary=:all: --universal --no-strip-markers --python-version 3.12 --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-first-match --emit-index-url --no-python-downloads --no-cache
uv pip compile locks/requirements.in --constraints locks/constraints.txt --output-file locks/py313.lock --generate-hashes --only-binary=:all: --universal --no-strip-markers --python-version 3.13 --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-first-match --emit-index-url --no-python-downloads --no-cache
uv pip compile locks/requirements.in --constraints locks/constraints.txt --output-file locks/py314.lock --generate-hashes --only-binary=:all: --universal --no-strip-markers --python-version 3.14 --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-first-match --emit-index-url --no-python-downloads --no-cache
uv pip compile locks/requirements.in --constraints locks/constraints.txt --output-file locks/py315.lock --generate-hashes --only-binary=:all: --universal --no-strip-markers --python-version 3.15 --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-first-match --emit-index-url --no-python-downloads --no-cache
```

Index policy: PyPI (`https://pypi.org/simple`) is the default index and the
PyTorch CPU index (`https://download.pytorch.org/whl/cpu`) is the extra index,
combined with `--index-strategy unsafe-first-match` so the `+cpu` Torch builds
resolve from the PyTorch index. `--no-cache` avoids stale resolver metadata.
`--universal` keeps platform markers instead of resolving for one platform, and
`--no-strip-markers` preserves them. Review every regenerated diff before
committing; hash or version changes are supply-chain relevant events.

At regeneration, `--only-binary=:all:` restricts resolution to wheels. uv can
still emit source-artifact hashes for completeness. At installation, the shared
consumer repeats `--only-binary=:all:` together with `--require-hashes`, so
those source artifacts cannot trigger a source build or execute an unpinned
build backend. `--emit-index-url` records the index URLs inside each lock.

## Platform compatibility boundary

The universal locks retain official artifacts beyond the CI platform: standard
Torch wheels for **macOS arm64** (including cp311 and free-threaded artifacts
emitted by the resolver), and `+cpu` Torch wheels for **Linux x86_64, aarch64,
and s390x** plus **Windows AMD64 and ARM64**. Extra cp tags do not widen the
project's promised Python range. Torch 2.16.0 publishes **no macOS x86_64
(Intel) wheel**, so `scripts/install-python.sh` refuses that platform explicitly
instead of silently resolving an older Torch. Other unsupported systems or
architectures fail when pip cannot find a compatible hashed wheel. In
particular, the presence of a Torch s390x or Windows ARM64 artifact is **not** a
full-stack support claim: every dependency must have a compatible wheel.
Primary artifact coverage is checked for macOS arm64, Linux x86_64/aarch64, and
Windows AMD64.

The CI matrix runs **Ubuntu Linux with regular CPython 3.12–3.15 only**. macOS,
other Linux architectures, Windows, and free-threaded markers are retained for
universal resolution and are **not tested platform-support claims**.

## Negative controls and coverage

- Always-on tests assert minimum per-entry hash counts and the exact official
  Ubuntu CI wheel digests for MarkupSafe, NumPy, and Torch on every matrix
  interpreter. Minimums allow additional artifacts; the digest pins prevent a
  macOS-only or otherwise incomplete lock from passing by count alone.
- `tests/test_ci_pinning.py` builds a tiny `py3-none-any` wheel with the
  standard library and drives the **real** `scripts/install-python.sh`
  hermetically (fresh venv, `--no-index`, local artifact directory): the correct
  hash installs, **one changed hash character** fails with a hash-mismatch
  diagnostic, and **all hashes removed** fails because `--require-hashes`
  demands them. This is the issue #20 criterion "a changed hash in the lock file
  makes the installation fail".
- A second hermetic control builds a source-only artifact with a self-contained
  PEP 517 backend that writes a marker when executed. The corrected consumer
  rejects it with `No matching distribution` before the marker appears. The
  preserved negative result is that the consumer without `--only-binary=:all:`
  built and installed the same artifact successfully.
- Two opt-in controls run with `JEPA_IDS_NETWORK_TESTS=1`: mutation of all 74
  NumPy hashes in the real lock must fail, and live official metadata must
  authenticate every lock hash and cover every entry's regular-CPython wheels
  on Linux x86_64/aarch64, macOS arm64, and Windows AMD64, respecting platform
  markers. Actual Ubuntu CI installation remains the end-to-end oracle.
- Nuance preserved from validation: changing one hash in a **multi-wheel**
  package did **not** fail because pip fell back to another compatible wheel
  whose hash was still valid. Removing **all** valid NumPy hashes **did** fail.
  Earlier one-hash attempts on multi-wheel packages were therefore invalid
  negative controls and are not claimed as such; the hermetic single-wheel
  control above is the valid one-changed-hash test.
