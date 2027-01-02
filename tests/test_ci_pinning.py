"""What CI runs is pinned: actions, Python packages and Python versions (issue #20).

Standard library only, and offline except for one opt-in test. The hash tests
drive the real scripts/install-python.sh with a tiny wheel built here.
"""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github" / "workflows" / "verify.yml").read_text()
INSTALLER = ROOT / "scripts" / "install-python.sh"
VERSIONS = ["3.12", "3.13", "3.14", "3.15"]


def lock_name(version):
    return f"py{version.replace('.', '')}.lock"


def lock_entries(version):
    """Map (name, version) to its set of hashes."""
    entries = {}
    for line in (ROOT / "locks" / lock_name(version)).read_text().splitlines():
        entry = re.match(r"([A-Za-z0-9_.-]+)==([^\s;\\]+)", line)
        if entry:
            hashes = entries.setdefault(entry.groups(), set())
        elif "--hash=" in line:
            hashes.add(re.fullmatch(r"\s+--hash=sha256:([0-9a-f]{64})( \\)?", line).group(1))
    return entries


def install(installer, python):
    environment = {key: value for key, value in os.environ.items() if not key.startswith("PIP_")}
    return subprocess.run(
        ["bash", str(installer), str(python)],
        env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    )


class PinningTests(unittest.TestCase):
    def test_actions_are_pinned_by_commit(self):
        uses = re.findall(r"uses:\s*(.+)", WORKFLOW)
        self.assertEqual(2, len(uses))
        for value in uses:
            self.assertRegex(value, r"^[\w.-]+/[\w.-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+$")

    def test_ci_tests_exactly_the_promised_python_versions(self):
        matrix = re.search(r"python-version: \[(.+)\]", WORKFLOW).group(1)
        self.assertEqual(VERSIONS, re.findall(r"'([^']+)'", matrix))
        self.assertIn('requires-python = ">=3.12,<3.16"', (ROOT / "pyproject.toml").read_text())
        self.assertEqual(
            [lock_name(version) for version in VERSIONS],
            sorted(path.name for path in (ROOT / "locks").glob("*.lock")),
        )

    def test_required_check_verify_needs_every_python_version(self):
        tests, verify = WORKFLOW.split("\n  verify:\n")
        self.assertIn("\n  tests:\n", tests)
        self.assertIn("fail-fast: false", tests)
        self.assertIn("    if: always()\n    needs: tests\n", verify)
        self.assertIn('run: test "${{ needs.tests.result }}" = "success"', verify)

    def test_packages_are_installed_only_from_the_locks(self):
        self.assertIn("bash scripts/install-python.sh python3", WORKFLOW)
        self.assertNotIn("pip install", WORKFLOW)
        for script in (ROOT / "scripts").glob("*.sh"):
            if script != INSTALLER:
                self.assertNotIn("pip install", script.read_text(), script.name)

    def test_locks_match_the_direct_packages_and_have_hashes(self):
        project = (ROOT / "pyproject.toml").read_text().replace("'", '"')
        direct = set()
        for line in (ROOT / "locks" / "requirements.in").read_text().splitlines():
            direct.add(tuple(line.split(";")[0].split("==")))
            if not line.startswith("pip=="):
                self.assertIn(line, project)
        for version in VERSIONS:
            entries = lock_entries(version)
            self.assertEqual(13, len(entries), version)
            self.assertTrue(all(entries.values()), version)
            self.assertLessEqual(direct, set(entries), version)


class InstallerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_unsupported_python_or_platform_is_refused_before_pip(self):
        cases = {
            "3 11 Linux x86_64": "unsupported Python 3.11",
            "3 16 Linux x86_64": "unsupported Python 3.16",
            "3 15 Darwin x86_64": "no macOS x86_64 wheel",
            "3 15 FreeBSD amd64": "unsupported platform",
        }
        for answer, message in cases.items():
            with self.subTest(answer=answer):
                calls = self.directory / "calls"
                calls.write_text("")
                python = self.directory / "python"
                python.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{calls}"\necho "{answer}"\n')
                python.chmod(0o755)
                result = install(INSTALLER, python)
                self.assertEqual(2, result.returncode, result.stdout)
                self.assertIn(message, result.stdout)
                self.assertNotIn("pip", calls.read_text())

    def build_wheel(self):
        info = "tinypkg-1.0.0.dist-info"
        files = {
            "tinypkg.py": "",
            f"{info}/METADATA": "Metadata-Version: 2.1\nName: tinypkg\nVersion: 1.0.0\n",
            f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        record = ""
        for name, text in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
            record += f"{name},sha256={digest},{len(text)}\n"
        files[f"{info}/RECORD"] = record + f"{info}/RECORD,,\n"
        wheel = self.directory / "tinypkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, text in files.items():
                archive.writestr(name, text)
        return hashlib.sha256(wheel.read_bytes()).hexdigest()

    def test_changed_or_missing_hash_stops_the_installation(self):
        digest = self.build_wheel()
        changed = ("1" if digest[0] == "0" else "0") + digest[1:]
        for name in ("scripts", "locks"):
            (self.directory / name).mkdir()
        installer = shutil.copy2(INSTALLER, self.directory / "scripts")
        lock = self.directory / "locks" / lock_name("%d.%d" % sys.version_info[:2])
        cases = [
            (f" --hash=sha256:{digest}", 0, "Successfully installed tinypkg-1.0.0"),
            (f" --hash=sha256:{changed}", 1, "DO NOT MATCH THE HASHES"),
            ("", 1, "Hashes are required in --require-hashes mode"),
        ]
        for index, (option, code, message) in enumerate(cases):
            with self.subTest(message=message):
                lock.write_text(f"--no-index\n--find-links {self.directory}\ntinypkg==1.0.0{option}\n")
                environment = self.directory / f"venv{index}"
                subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
                result = install(installer, environment / "bin" / "python")
                self.assertEqual(code, result.returncode, result.stdout)
                self.assertIn(message, result.stdout)

    @unittest.skipUnless(os.environ.get("JEPA_IDS_NETWORK_TESTS") == "1", "set JEPA_IDS_NETWORK_TESTS=1")
    def test_every_lock_hash_is_official(self):
        def fetch(url):
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read().decode()

        cpu_index = fetch("https://download.pytorch.org/whl/cpu/torch/").replace("%2B", "+")
        for (name, version), hashes in lock_entries("3.12").items():
            if version.endswith("+cpu"):
                pattern = rf"{name}-{re.escape(version)}-[^\"#]+#sha256=([0-9a-f]{{64}})"
                official = set(re.findall(pattern, cpu_index))
            else:
                release = json.loads(fetch(f"https://pypi.org/pypi/{name}/{version}/json"))
                official = {item["digests"]["sha256"] for item in release["urls"]}
            self.assertEqual(set(), hashes - official, name)
        for version in VERSIONS:
            self.assertEqual(lock_entries("3.12"), lock_entries(version))


if __name__ == "__main__":
    unittest.main()
