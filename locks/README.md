# Locked Python packages

Every package CI and `scripts/boot.sh` install comes from here, with an exact
version and SHA-256 hashes. Both go through `scripts/install-python.sh`, which
runs `pip --require-hashes --only-binary=:all:`: a changed hash stops the
installation, and nothing is built from source.

- `requirements.in`: the direct packages. NumPy and Torch must match `pyproject.toml`.
- `constraints.txt`: one indirect package that needs a fixed version, with the reason.
- `py312.lock` to `py315.lock`: one lock for each supported Python version.
  Today they differ only in their first comment.

Supported are Python 3.12 to 3.15. CI tests all four on Ubuntu x86_64 only. The
locks also hold hashes for macOS arm64, Linux aarch64 and Windows, which CI
doesn't test. Torch 2.16.0 has no wheel for Intel Macs, so the script refuses them.

## Regenerate

With uv 0.13.13, from the repository root, once for each version:

```bash
for v in 3.12 3.13 3.14 3.15; do
  uv pip compile locks/requirements.in --constraints locks/constraints.txt \
    --output-file "locks/py${v/./}.lock" --generate-hashes --only-binary=:all: \
    --universal --no-strip-markers --python-version "$v" \
    --default-index https://pypi.org/simple \
    --index https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-first-match --emit-index-url \
    --no-python-downloads --no-cache
done
```

Read the whole diff before committing: each changed hash or version is a change
of what runs in CI. To compare every hash with the official package indexes, run
`JEPA_IDS_NETWORK_TESTS=1 python3 tests/test_ci_pinning.py`. CI doesn't run that part.
