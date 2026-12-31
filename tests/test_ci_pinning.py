#!/usr/bin/env python3
"""Contract tests for chief work order #20 (issue #20): pinned CI actions,
hashed per-interpreter locks, the shared locked installer, the private default
environment, job timeout/shellcheck wiring, and hermetic good/bad hash
controls driven through the REAL scripts/install-python.sh consumer.

Traceability decision, flagged for the chief/Agent A: no rivet requirement in
artifacts/requirements.yaml exactly covers these CI supply-chain checks
(REQ-013 covers the isolated boot/check path and device selection, not action
pinning, locks, or hash enforcement). This file therefore deliberately carries
NO `# rivet:` markers instead of word-matching markers onto an unrelated
requirement. If the chief wants these checks tracked, a new requirement plus
links must be authored first.

Everything here is standard-library only and hermetic by default: the good/bad
controls build tiny wheel and source artifacts and install them with --no-index
from a local directory into fresh venvs. The two network-dependent controls
(real-lock all-valid-hashes-removed and live-metadata platform coverage) are
opt-in via JEPA_IDS_NETWORK_TESTS=1 and are skipped otherwise.
"""

import base64
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "verify.yml"
LOCKS = ROOT / "locks"
SCRIPTS = ROOT / "scripts"
PYPROJECT = ROOT / "pyproject.toml"

CHECKOUT_SHA = "11d5960a326750d5838078e36cf38b85af677262"
SETUP_PYTHON_SHA = "a26af69be951a213d495a4c3e4e4022e16d87065"
EXPECTED_MATRIX = ["3.12", "3.13", "3.14", "3.15"]
LOCK_FOR_VERSION = {
    "3.12": "py312.lock",
    "3.13": "py313.lock",
    "3.14": "py314.lock",
    "3.15": "py315.lock",
}
MINIMUM_ENTRY_HASH_COUNTS = {
    ("filelock", "4.6.1"): 2,
    ("fsspec", "2026.9.0"): 2,
    ("jinja2", "3.1.6"): 1,
    ("markupsafe", "3.0.4"): 151,
    ("mpmath", "1.3.0"): 2,
    ("networkx", "3.7"): 2,
    ("numpy", "2.6.0"): 74,
    ("pip", "26.2.2"): 2,
    ("setuptools", "78.1.0"): 1,
    ("sympy", "1.14.0"): 2,
    ("torch", "2.16.0"): 7,
    ("torch", "2.16.0+cpu"): 29,
    ("typing-extensions", "4.16.0"): 2,
}
EXPECTED_LINUX_CI_HASHES = {
    "3.12": {
        ("markupsafe", "3.0.4"): "8e124f974786f831d6043728e38296969d3579db8896fe004682f5758e613581",
        ("numpy", "2.6.0"): "9c1737987e8ec612b39a357447e3a6a4d5dbb385b05aa234ea913b2dacd3ecf4",
        ("torch", "2.16.0+cpu"): "3fbb45061f100b1ecc181ae0f4cae84f485569b51b59d069dff1127e2afb199e",
    },
    "3.13": {
        ("markupsafe", "3.0.4"): "434139499bb20b502ed3baa1f169e618f924a97e7a777fea1a49446d80106cf6",
        ("numpy", "2.6.0"): "f70aa880e06c55d07ad9b0575a524204309cbe16e19daf37c15e064e397f4e78",
        ("torch", "2.16.0+cpu"): "fc57e4c0ab24a187090e631e778c9519cdd3ed2ebf8950444e3daa8648ee2595",
    },
    "3.14": {
        ("markupsafe", "3.0.4"): "a8e9f292fcda89b324f2f5c91d13f1424a153e40fc2756f38ee23b15835ff300",
        ("numpy", "2.6.0"): "36bd76d5de4638a9e9557e867de74853b309235e7fb4861a41ad8cc88b8c800a",
        ("torch", "2.16.0+cpu"): "829879eec072385f61e5bd371a2e55fd8e6e23068e58eb6562ea5c933a3fd47e",
    },
    "3.15": {
        ("markupsafe", "3.0.4"): "925f929d6b59a8b3f8b8c6ac363cd0af7eecc81efb3071770b3c6717c450a369",
        ("numpy", "2.6.0"): "a4dee695afd03c6d593db7aed91dfbfae00b7eb3d4381cf3ce3e751291f08213",
        ("torch", "2.16.0+cpu"): "c04dcb9e8ec0660a8f71424c22969d3ac023a5f0e216d085aef4d4f80f139b9c",
    },
}
EXPECTED_ENTRY_COUNT = 13
ENTRY_RE = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)")
USES_RE = re.compile(r"^\s*-?\s*uses:\s*(\S+)")
PINNED_USES_RE = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")


def read(path):
    return path.read_text(encoding="utf-8")


def clean_env(**overrides):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("JEPA_IDS_", "PIP_"))
    }
    for name in ("TMPDIR", "PIP_CACHE_DIR", "UV_CACHE_DIR"):
        if name in os.environ:
            env[name] = os.environ[name]
    env.update(overrides)
    return env


def run_command(arguments, **kwargs):
    return subprocess.run(
        arguments, cwd=ROOT, text=True, capture_output=True, **kwargs
    )


def lock_entries(text):
    """Return list of (name, version, block_text) for each requirement entry."""
    entries = []
    current = None
    for line in text.splitlines():
        match = ENTRY_RE.match(line)
        if match:
            current = [match.group(1), match.group(2), [line]]
            entries.append(current)
        elif current is not None:
            current[2].append(line)
    return [(name, version, "\n".join(block)) for name, version, block in entries]


def build_tiny_wheel(directory):
    """Build a minimal, valid py3-none-any wheel using only the stdlib."""
    wheel_dir = directory / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    dist_info = "tinypkg-1.0.0.dist-info"
    files = {
        "tinypkg/__init__.py": b'VALUE = "tinypkg-1.0.0"\n',
        f"{dist_info}/METADATA": (
            b"Metadata-Version: 2.1\nName: tinypkg\nVersion: 1.0.0\n"
        ),
        f"{dist_info}/WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: test_ci_pinning\n"
            b"Root-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    record_lines = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        record_lines.append(
            f"{name},sha256={digest.rstrip(b'=').decode()},{len(data)}"
        )
    record_lines.append(f"{dist_info}/RECORD,,")
    files[f"{dist_info}/RECORD"] = ("\n".join(record_lines) + "\n").encode()
    wheel_path = wheel_dir / "tinypkg-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return wheel_path



def build_tiny_sdist(directory):
    """Build a source-only artifact with a hermetic, marking PEP 517 backend."""
    sdist_dir = directory / "sdist"
    sdist_dir.mkdir(parents=True, exist_ok=True)
    path = sdist_dir / "tinypkg-1.0.0.tar.gz"
    marker = directory / "source-build-executed"
    backend = '''import zipfile
from pathlib import Path

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    Path(__MARKER__).write_text("executed")
    dist_info = "tinypkg-1.0.0.dist-info"
    files = {
        "tinypkg.py": b'VALUE = "tinypkg-sdist-1.0.0"\\n',
        f"{dist_info}/METADATA": b'Metadata-Version: 2.1\\nName: tinypkg\\nVersion: 1.0.0\\n',
        f"{dist_info}/WHEEL": b'Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n',
        f"{dist_info}/RECORD": b'',
    }
    path = Path(wheel_directory) / "tinypkg-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path.name
'''.replace("__MARKER__", repr(str(marker)))
    files = {
        "pyproject.toml": (
            b"[build-system]\nrequires = []\nbuild-backend = 'backend'\n"
            b"backend-path = ['.']\n"
        ),
        "backend.py": backend.encode(),
        "PKG-INFO": b"Metadata-Version: 2.1\nName: tinypkg\nVersion: 1.0.0\n",
    }
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(f"tinypkg-1.0.0/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def write_test_lock(path, wheel_path, hash_hex):
    """Write a hermetic single-requirement lock (no index, local wheel dir)."""
    lines = [
        "--no-index",
        f"--find-links {wheel_path.parent}",
    ]
    if hash_hex is None:
        lines.append("tinypkg==1.0.0")
    else:
        lines.append("tinypkg==1.0.0 \\")
        lines.append(f"    --hash=sha256:{hash_hex}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_consumer_copy(workdir):
    """Copy the REAL installer into a temp root so it selects temp locks."""
    scripts_dir = workdir / "scripts"
    locks_dir = workdir / "locks"
    scripts_dir.mkdir(parents=True)
    locks_dir.mkdir(parents=True)
    shutil.copy2(SCRIPTS / "install-python.sh", scripts_dir / "install-python.sh")
    return scripts_dir / "install-python.sh", locks_dir


def fresh_venv(workdir, name):
    venv = workdir / name
    result = run_command([sys.executable, "-m", "venv", str(venv)])
    if result.returncode != 0:
        raise AssertionError(f"venv creation failed: {result.stderr}")
    return venv / "bin" / "python"


def running_lock_name():
    return f"py{sys.version_info.major}{sys.version_info.minor}.lock"


class ActionPinningTests(unittest.TestCase):
    def test_every_action_uses_is_pinned_to_a_full_commit_hash(self):
        text = read(WORKFLOW)
        uses_lines = [
            line for line in text.splitlines() if USES_RE.match(line)
        ]
        self.assertGreaterEqual(len(uses_lines), 2)
        values = [USES_RE.match(line).group(1) for line in uses_lines]
        for value in values:
            self.assertRegex(
                value,
                PINNED_USES_RE,
                f"uses: entry is not pinned to a full 40-hex commit: {value}",
            )
        self.assertIn(f"actions/checkout@{CHECKOUT_SHA}", values)
        self.assertIn(f"actions/setup-python@{SETUP_PYTHON_SHA}", values)
        checkout_line = next(l for l in uses_lines if CHECKOUT_SHA in l)
        setup_line = next(l for l in uses_lines if SETUP_PYTHON_SHA in l)
        self.assertIn("# v4.4.0", checkout_line)
        self.assertIn("# v5.6.0", setup_line)

    def test_python_matrix_matches_project_range(self):
        text = read(WORKFLOW)
        match = re.search(r"python-version:\s*\[([^\]]+)\]", text)
        self.assertIsNotNone(match, "no matrix python-version list found")
        matrix = re.findall(r"'([^']+)'", match.group(1))
        self.assertEqual(EXPECTED_MATRIX, matrix)
        self.assertIn("python-version: ${{ matrix.python-version }}", text)
        pyproject = read(PYPROJECT)
        requires = re.search(r'requires-python = "([^"]+)"', pyproject)
        self.assertIsNotNone(requires)
        self.assertEqual(">=3.12,<3.16", requires.group(1))

    def test_timeout_and_shellcheck_wiring(self):
        text = read(WORKFLOW)
        timeout = re.search(r"timeout-minutes:\s*(\d+)", text)
        self.assertIsNotNone(timeout, "job has no timeout-minutes")
        self.assertGreater(int(timeout.group(1)), 0)
        self.assertIn("bash -n scripts/*.sh", text)
        self.assertIn("shellcheck scripts/*.sh", text)


class RequiredCheckTests(unittest.TestCase):
    def job_block(self, name):
        match = re.search(
            rf"(?ms)^  {re.escape(name)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)",
            read(WORKFLOW),
        )
        self.assertIsNotNone(match, f"missing job {name}")
        return match.group(1)

    def test_required_verify_aggregates_non_fail_fast_matrix(self):
        tests = self.job_block("tests")
        verify = self.job_block("verify")
        self.assertIn("strategy:\n      fail-fast: false\n      matrix:", tests)
        self.assertIn("if: always()", verify)
        self.assertIn("needs: tests", verify)
        self.assertIn("timeout-minutes: 5", verify)
        self.assertIn(
            'run: test "${{ needs.tests.result }}" = "success"', verify
        )
        self.assertNotIn("matrix:", verify)


class LockFileTests(unittest.TestCase):
    def test_four_locks_present_with_exact_pins_and_hashes(self):
        for version, filename in LOCK_FOR_VERSION.items():
            with self.subTest(version=version):
                path = LOCKS / filename
                self.assertTrue(path.is_file(), f"missing lock {filename}")
                text = read(path)
                entries = lock_entries(text)
                self.assertEqual(EXPECTED_ENTRY_COUNT, len(entries))
                blocks = {
                    (name, package_version): block
                    for name, package_version, block in entries
                }
                for name, _version, block in entries:
                    self.assertRegex(
                        block,
                        r"--hash=sha256:[0-9a-f]{64}",
                        f"{filename}: entry {name} has no SHA-256 hash",
                    )
                for key, minimum in MINIMUM_ENTRY_HASH_COUNTS.items():
                    self.assertIn(key, blocks, f"{filename}: missing entry {key}")
                    self.assertGreaterEqual(
                        blocks[key].count("--hash=sha256:"),
                        minimum,
                        f"{filename}: {key} lost artifact hashes",
                    )
                for key, digest in EXPECTED_LINUX_CI_HASHES[version].items():
                    self.assertIn(
                        f"--hash=sha256:{digest}",
                        blocks[key],
                        f"{filename}: official Ubuntu CI wheel for {key} is not hash-covered",
                    )
                self.assertIn("pip==26.2.2", text)
                self.assertIn("setuptools==78.1.0", text)
                self.assertIn("numpy==2.6.0", text)
                self.assertIn("markupsafe==3.0.4", text)
                self.assertRegex(
                    text, r"torch==2\.16\.0 ; sys_platform == 'darwin'"
                )
                self.assertRegex(
                    text,
                    r"torch==2\.16\.0\+cpu ; sys_platform == 'linux' or "
                    r"sys_platform == 'win32'",
                )

    def test_lock_headers_are_repo_relative(self):
        constraints = read(LOCKS / "constraints.txt")
        self.assertIn("markupsafe==3.0.4", constraints)
        self.assertNotIn("/Users/", constraints)
        self.assertNotIn("/Volumes/", constraints)
        for filename in LOCK_FOR_VERSION.values():
            with self.subTest(lock=filename):
                text = read(LOCKS / filename)
                self.assertIn("uv pip compile locks/requirements.in", text)
                self.assertIn("--constraints locks/constraints.txt", text)
                self.assertNotIn("/Users/", text)
                self.assertNotIn("/Volumes/", text)
                self.assertNotIn(str(ROOT), text)

    def test_pyproject_matches_lock_input(self):
        pyproject = read(PYPROJECT)
        self.assertIn('requires = ["setuptools==78.1.0"]', pyproject)
        self.assertNotIn("numpy>=", pyproject)
        self.assertNotIn("torch>=", pyproject)
        self.assertNotIn(">=3.10", pyproject)
        required = [
            line.strip()
            for line in read(LOCKS / "requirements.in").splitlines()
            if line.strip()
        ]
        self.assertEqual(6, len(required))
        normalized_pyproject = pyproject.replace("'", '"')
        for line in required:
            if line.startswith(("pip==", "setuptools==")):
                continue
            self.assertIn(
                line,
                normalized_pyproject,
                f"pyproject.toml does not match lock input line: {line}",
            )


class SharedConsumerTests(unittest.TestCase):
    def test_ci_and_boot_share_the_locked_consumer(self):
        workflow = read(WORKFLOW)
        boot = read(SCRIPTS / "boot.sh")
        installer = read(SCRIPTS / "install-python.sh")
        self.assertIn("scripts/install-python.sh", workflow)
        self.assertIn("install-python.sh", boot)
        self.assertIn("--require-hashes", installer)
        self.assertIn("--only-binary=:all:", installer)
        self.assertIn("--timeout 60", installer)
        self.assertIn("--retries 2", installer)
        self.assertIn('locks/py${MAJOR}${MINOR}.lock', installer)

    def test_no_floating_install_remains(self):
        workflow = read(WORKFLOW)
        self.assertNotIn("pip install", workflow)
        self.assertNotIn("--upgrade pip", workflow)
        for script in sorted(SCRIPTS.glob("*.sh")):
            with self.subTest(script=script.name):
                text = read(script)
                self.assertNotIn("--upgrade pip", text)
                self.assertNotIn("numpy>=", text)
                self.assertNotIn("torch>=", text)
                if script.name != "install-python.sh":
                    self.assertNotIn(
                        "pip install",
                        text,
                        f"{script.name} still performs a floating pip install",
                    )

    def test_private_default_root_wired_into_all_consumers(self):
        consumers = [
            "boot.sh",
            "check.sh",
            "install-rivet.sh",
            "smoke.sh",
            "compare.sh",
            "p0-controls.sh",
            "event-controls.sh",
            "representation-controls.sh",
            "reference-smoke.sh",
            "audit-reference.sh",
        ]
        for name in consumers:
            with self.subTest(script=name):
                text = read(SCRIPTS / name)
                self.assertIn("private-env.sh", text)
                self.assertNotIn("jepa-ids-venv", text)
                self.assertNotIn("jepa-ids-tools", text)
        rivet = read(SCRIPTS / "install-rivet.sh")
        self.assertIn("--connect-timeout", rivet)
        self.assertIn("--max-time", rivet)

    def test_docs_carry_no_stale_version_or_path_claims(self):
        targets = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
        for path in targets:
            with self.subTest(doc=path.name):
                text = read(path)
                self.assertIsNone(
                    re.search(r"3\.1[01]", text),
                    f"{path.name} still mentions Python 3.10/3.11",
                )
                self.assertNotIn("jepa-ids-venv", text)
                self.assertNotIn("jepa-ids-tools", text)


class PrivateEnvTests(unittest.TestCase):
    def run_private_env(self, tmpdir, path_prepend=None):
        env = clean_env(TMPDIR=str(tmpdir))
        if path_prepend is not None:
            env["PATH"] = str(path_prepend) + os.pathsep + env.get("PATH", "")
        return subprocess.run(
            ["bash", str(SCRIPTS / "private-env.sh")],
            text=True,
            capture_output=True,
            env=env,
        )

    def expected_root(self, tmpdir):
        return Path(str(tmpdir)) / f"jepa-ids-uid{os.getuid()}"

    def test_fresh_root_is_created_private_and_reusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_private_env(tmp)
            self.assertEqual(0, result.returncode, result.stderr)
            root = self.expected_root(tmp)
            self.assertEqual(str(root), result.stdout.strip())
            mode = stat.S_IMODE(os.stat(root).st_mode)
            self.assertEqual(0o700, mode)
            self.assertEqual(os.getuid(), os.stat(root).st_uid)
            again = self.run_private_env(tmp)
            self.assertEqual(0, again.returncode, again.stderr)
            self.assertEqual(str(root), again.stdout.strip())

    def test_symlink_root_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "elsewhere"
            target.mkdir()
            os.symlink(target, self.expected_root(tmp))
            result = self.run_private_env(tmp)
            self.assertNotEqual(0, result.returncode)
            self.assertIn("symlink", result.stderr)

    def test_non_directory_root_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.expected_root(tmp).touch()
            result = self.run_private_env(tmp)
            self.assertNotEqual(0, result.returncode)
            self.assertIn("not a directory", result.stderr)

    def test_insecure_mode_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.expected_root(tmp)
            root.mkdir()
            os.chmod(root, 0o755)
            result = self.run_private_env(tmp)
            self.assertNotEqual(0, result.returncode)
            self.assertIn("insecure", result.stderr)

    def test_gnu_stat_branch_and_foreign_ownership_via_stat_seam(self):
        # Real foreign ownership cannot be produced without root on this host,
        # so the GNU-stat (Linux) branch and the ownership/mode refusals are
        # exercised through a fake `stat` earlier in PATH. The BSD branch is
        # exercised by the tests above on this macOS host.
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()

            def write_fake_stat(uid, mode):
                fake = bin_dir / "stat"
                fake.write_text(
                    "#!/usr/bin/env bash\n"
                    'if [[ "${1:-}" == "-c" ]]; then\n'
                    f'  printf "%s %s\\n" "{uid}" "{mode}"\n'
                    "  exit 0\n"
                    "fi\n"
                    "exit 1\n",
                    encoding="utf-8",
                )
                fake.chmod(0o755)

            write_fake_stat(os.getuid(), 700)
            ok = self.run_private_env(tmp, path_prepend=bin_dir)
            self.assertEqual(0, ok.returncode, ok.stderr)
            self.assertEqual(
                str(self.expected_root(tmp)), ok.stdout.strip()
            )

            write_fake_stat(os.getuid() + 1, 700)
            foreign = self.run_private_env(tmp, path_prepend=bin_dir)
            self.assertNotEqual(0, foreign.returncode)
            self.assertIn("owned by uid", foreign.stderr)

            write_fake_stat(os.getuid(), 755)
            insecure = self.run_private_env(tmp, path_prepend=bin_dir)
            self.assertNotEqual(0, insecure.returncode)
            self.assertIn("insecure", insecure.stderr)


class QuickStartTests(unittest.TestCase):
    def test_private_env_refusal_stops_before_boot(self):
        sections = (
            ("README.md", "## Quick start"),
            ("docs/getting-started.md", "## Fastest local check"),
            (
                "docs/prototype-runbook.md",
                "## Bootstrap, check, and synthetic smoke",
            ),
        )
        for relative, heading in sections:
            with self.subTest(document=relative):
                document = read(ROOT / relative)
                section = document.split(heading, 1)[1]
                block = section.split("```bash", 1)[1].split("```", 1)[0].strip()
                with tempfile.TemporaryDirectory() as tmp:
                    workdir = Path(tmp)
                    scripts = workdir / "scripts"
                    scripts.mkdir()
                    private_root = workdir / f"jepa-ids-uid{os.getuid()}"
                    private_root.mkdir()
                    os.chmod(private_root, 0o755)
                    real_private = SCRIPTS / "private-env.sh"
                    (scripts / "private-env.sh").write_text(
                        f'#!/usr/bin/env bash\nexec bash "{real_private}"\n',
                        encoding="utf-8",
                    )
                    calls = workdir / "calls.log"
                    for name in (
                        "boot.sh",
                        "install-rivet.sh",
                        "check.sh",
                        "smoke.sh",
                        "compare.sh",
                        "p0-controls.sh",
                        "event-controls.sh",
                        "representation-controls.sh",
                    ):
                        (scripts / name).write_text(
                            f'#!/usr/bin/env bash\nprintf "%s\\n" "{name}" >> "{calls}"\n',
                            encoding="utf-8",
                        )
                    result = subprocess.run(
                        ["bash", "-c", block],
                        cwd=workdir,
                        text=True,
                        capture_output=True,
                        env=clean_env(TMPDIR=str(workdir)),
                    )
                    output = result.stdout + result.stderr
                    self.assertNotEqual(0, result.returncode, output)
                    self.assertIn("insecure", output)
                    self.assertIn("Quick start stopped", output)
                    self.assertFalse(
                        calls.exists(),
                        "boot or a later quick-start command ran after private-env refusal",
                    )
                    self.assertIn(
                        'if root="$(bash scripts/private-env.sh)"; then', block
                    )
                    self.assertNotIn('export JEPA_IDS_VENV="$(bash', block)
                    self.assertNotIn('export JEPA_IDS_TOOLS="$(bash', block)


class InstallerFailClosedTests(unittest.TestCase):
    def make_fake_python(self, directory, name, probe_line):
        fake = directory / name
        log_path = str(fake) + ".calls.log"
        fake.write_text(
            "#!/usr/bin/env bash\n"
            f'echo "$*" >> "{log_path}"\n'
            f'echo "{probe_line}"\n',
            encoding="utf-8",
        )
        fake.chmod(0o755)
        return fake

    def assert_fails_closed(self, fake, expected_message):
        log = Path(str(fake) + ".calls.log")
        result = run_command(
            ["bash", str(SCRIPTS / "install-python.sh"), str(fake)],
            env=clean_env(),
        )
        self.assertNotEqual(0, result.returncode)
        self.assertIn(expected_message, result.stderr)
        calls = log.read_text(encoding="utf-8") if log.exists() else ""
        self.assertNotIn(
            "pip", calls, "pip must not be invoked for a refused interpreter"
        )

    def test_unsupported_versions_and_platforms_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            cases = [
                ("py311", "3 11 Linux x86_64", "unsupported Python 3.11"),
                ("py316", "3 16 Linux x86_64", "unsupported Python 3.16"),
                (
                    "pyintel",
                    "3 15 Darwin x86_64",
                    "no macOS x86_64 wheel",
                ),
                ("pybsd", "3 15 FreeBSD amd64", "unsupported platform"),
            ]
            for name, probe, message in cases:
                with self.subTest(case=name):
                    fake = self.make_fake_python(directory, name, probe)
                    self.assert_fails_closed(fake, message)

    def test_missing_interpreter_fails_closed(self):
        result = run_command(
            ["bash", str(SCRIPTS / "install-python.sh"), "/nonexistent/python"],
            env=clean_env(),
        )
        self.assertNotEqual(0, result.returncode)
        self.assertIn("interpreter not found", result.stderr)


class HermeticHashControlTests(unittest.TestCase):
    """Good/bad single-wheel controls through the REAL shared consumer."""

    def run_consumer(self, installer, venv_python):
        return run_command(
            ["bash", str(installer), str(venv_python)], env=clean_env()
        )

    def test_good_hash_installs_and_changed_hash_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            wheel = build_tiny_wheel(workdir)
            good_hash = hashlib.sha256(wheel.read_bytes()).hexdigest()
            installer, locks_dir = make_consumer_copy(workdir)
            lock = locks_dir / running_lock_name()

            write_test_lock(lock, wheel, good_hash)
            good_venv = fresh_venv(workdir, "venv-good")
            good = self.run_consumer(installer, good_venv)
            self.assertEqual(
                0, good.returncode, good.stdout + good.stderr
            )
            imported = run_command(
                [str(good_venv), "-c", "import tinypkg; print(tinypkg.VALUE)"]
            )
            self.assertEqual(0, imported.returncode, imported.stderr)
            self.assertIn("tinypkg-1.0.0", imported.stdout)

            bad_hash = ("0" if good_hash[0] != "0" else "1") + good_hash[1:]
            write_test_lock(lock, wheel, bad_hash)
            bad_venv = fresh_venv(workdir, "venv-bad")
            bad = self.run_consumer(installer, bad_venv)
            output = bad.stdout + bad.stderr
            self.assertNotEqual(0, bad.returncode, output)
            self.assertRegex(output, r"(?i)do not match the hashes")
            self.assertIn("tinypkg", output)

    def test_all_hashes_removed_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            wheel = build_tiny_wheel(workdir)
            installer, locks_dir = make_consumer_copy(workdir)
            lock = locks_dir / running_lock_name()
            write_test_lock(lock, wheel, None)
            venv_python = fresh_venv(workdir, "venv-nohash")
            result = self.run_consumer(installer, venv_python)
            output = result.stdout + result.stderr
            self.assertNotEqual(0, result.returncode, output)
            self.assertRegex(
                output, r"(?i)hashes are required in --require-hashes mode"
            )

    def test_source_only_artifact_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            artifact = build_tiny_sdist(workdir)
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            installer, locks_dir = make_consumer_copy(workdir)
            lock = locks_dir / running_lock_name()
            write_test_lock(lock, artifact, digest)
            venv_python = fresh_venv(workdir, "venv-source-only")
            result = self.run_consumer(installer, venv_python)
            output = result.stdout + result.stderr
            self.assertNotEqual(0, result.returncode, output)
            self.assertRegex(output, r"(?i)no matching distribution")
            self.assertFalse(
                (workdir / "source-build-executed").exists(),
                "PEP 517 backend executed despite --only-binary=:all:",
            )

    @unittest.skipUnless(
        os.environ.get("JEPA_IDS_NETWORK_TESTS") == "1",
        "opt-in live-metadata control: set JEPA_IDS_NETWORK_TESTS=1 to run",
    )
    def test_live_metadata_covers_primary_platform_wheels(self):
        def fetch(url):
            request = urllib.request.Request(
                url, headers={"User-Agent": "jepa-ids-ci-pinning-test/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()

        def pypi_files(name, version):
            data = json.loads(
                fetch(f"https://pypi.org/pypi/{name}/{version}/json")
            )
            return {
                item["filename"]: item["digests"]["sha256"]
                for item in data.get("urls", [])
            }

        cpu_html = fetch("https://download.pytorch.org/whl/cpu/torch/").decode(
            "utf-8", "replace"
        )
        cpu_files = {}
        for match in re.finditer(
            r'href="([^"]+\.whl)#sha256=([0-9a-f]{64})"', cpu_html
        ):
            filename = match.group(1).rsplit("/", 1)[-1].replace("%2B", "+")
            cpu_files[filename] = match.group(2)

        cache = {}

        def files_for(name, version):
            key = (name, version)
            if key not in cache:
                if name == "torch" and version.endswith("+cpu"):
                    cache[key] = {
                        filename: digest
                        for filename, digest in cpu_files.items()
                        if filename.startswith(f"torch-{version}-")
                    }
                else:
                    cache[key] = pypi_files(name, version)
            return cache[key]

        platforms = {
            "linux_x86_64": (
                "linux",
                lambda filename: "manylinux" in filename
                and "x86_64" in filename,
            ),
            "linux_aarch64": (
                "linux",
                lambda filename: "manylinux" in filename
                and "aarch64" in filename,
            ),
            "macos_arm64": (
                "darwin",
                lambda filename: "macosx" in filename
                and "arm64" in filename,
            ),
            "win_amd64": ("win32", lambda filename: "win_amd64" in filename),
        }
        for version, lock_name in LOCK_FOR_VERSION.items():
            cptag = "cp" + version.replace(".", "")
            for name, package_version, block in lock_entries(
                read(LOCKS / lock_name)
            ):
                first_line = block.splitlines()[0]
                marker = first_line.split(";", 1)[1] if ";" in first_line else ""
                files = files_for(name, package_version)
                hashes = set(
                    re.findall(r"--hash=sha256:([0-9a-f]{64})", block)
                )
                self.assertEqual(
                    set(),
                    hashes - set(files.values()),
                    f"{lock_name}: {name}=={package_version} has a non-official hash",
                )
                for platform, (marker_name, predicate) in platforms.items():
                    if "sys_platform" in marker and marker_name not in marker:
                        continue
                    candidates = []
                    for filename, digest in files.items():
                        if not filename.endswith(".whl"):
                            continue
                        pure_python = (
                            "-py3-none-any" in filename
                            or "-py2.py3-none-any" in filename
                        )
                        if not pure_python and not predicate(filename):
                            continue
                        if f"-{cptag}-" in filename or pure_python:
                            candidates.append((filename, digest))
                    self.assertTrue(
                        candidates,
                        f"{lock_name}: no published {platform} candidates for {name}",
                    )
                    missing = [
                        (filename, digest)
                        for filename, digest in candidates
                        if digest not in hashes
                    ]
                    self.assertEqual(
                        [],
                        missing,
                        f"{lock_name}: {name}=={package_version} lacks {platform} wheel hashes",
                    )

    @unittest.skipUnless(
        os.environ.get("JEPA_IDS_NETWORK_TESTS") == "1",
        "opt-in network control: set JEPA_IDS_NETWORK_TESTS=1 to run",
    )
    def test_real_lock_all_numpy_hashes_removed_fails(self):
        """Real-lock negative control: mutate every NumPy hash in the real
        lock for the running interpreter and drive the REAL consumer. Needs
        network (bounded by pip --timeout/--retries in the consumer)."""
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            installer, locks_dir = make_consumer_copy(workdir)
            source = read(LOCKS / running_lock_name())
            lines = source.splitlines(keepends=True)
            start = next(
                i for i, line in enumerate(lines) if line.startswith("numpy==")
            )
            end = next(
                (
                    i
                    for i in range(start + 1, len(lines))
                    if ENTRY_RE.match(lines[i])
                ),
                len(lines),
            )
            block = "".join(lines[start:end])
            count = block.count("--hash=sha256:")
            self.assertGreater(count, 1)

            def mutate(match):
                value = match.group(1)
                first = "0" if value[0] != "0" else "1"
                return "--hash=sha256:" + first + value[1:]

            mutated_block = re.sub(
                r"--hash=sha256:([0-9a-f]{64})", mutate, block
            )
            mutated = "".join(lines[:start]) + mutated_block + "".join(lines[end:])
            (locks_dir / running_lock_name()).write_text(
                mutated, encoding="utf-8"
            )
            venv_python = fresh_venv(workdir, "venv-reallock-bad")
            result = subprocess.run(
                ["bash", str(installer), str(venv_python)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                env=clean_env(),
                timeout=280,
            )
            output = result.stdout + result.stderr
            self.assertNotEqual(0, result.returncode, output)
            self.assertRegex(output, r"(?i)do not match the hashes")
            self.assertIn("numpy", output)


if __name__ == "__main__":
    unittest.main()
