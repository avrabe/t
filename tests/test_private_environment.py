"""The default environment folder is private, and the quick starts stop if it is not (issue #20)."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


class PrivateEnvironmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.folder = self.directory / f"jepa-ids-uid{os.getuid()}"

    def bash(self, *arguments, path="", **variables):
        environment = {k: v for k, v in os.environ.items() if not k.startswith("JEPA_IDS_") and k != "RIVET"}
        environment.update(variables, TMPDIR=str(self.directory), PATH=path + os.environ["PATH"])
        return subprocess.run(
            ["bash", *map(str, arguments)], cwd=self.directory, env=environment,
            text=True, capture_output=True, check=False,
        )

    def assert_refused(self, **options):
        result = self.bash(SCRIPTS / "private-env.sh", **options)
        self.assertEqual(2, result.returncode, result.stdout)
        self.assertEqual("", result.stdout)
        self.assertIn("Refused", result.stderr)

    def test_folder_is_created_private_and_used_again(self):
        # rivet: verifies REQ-013
        for _ in range(2):
            result = self.bash("-c", f'umask 000; bash "{SCRIPTS}/private-env.sh"')
            self.assertEqual((0, f"{self.folder}\n"), (result.returncode, result.stdout), result.stderr)
            self.assertEqual(0o700, self.folder.stat().st_mode & 0o777)

    def test_unsafe_folder_is_refused(self):
        # rivet: verifies REQ-013
        target = self.directory / "target"
        target.mkdir(mode=0o700)
        self.folder.symlink_to(target)
        self.assert_refused()
        self.folder.unlink()
        self.folder.touch()
        self.assert_refused()
        self.folder.unlink()
        self.folder.mkdir()
        for mode in (0o755, 0o770, 0o701):
            self.folder.chmod(mode)
            self.assert_refused()
        self.folder.chmod(0o700)
        # Another owner needs root, so a stand-in for ls reports one.
        fake = self.directory / "bin"
        fake.mkdir()
        (fake / "ls").write_text(f'#!/usr/bin/env bash\necho "drwx------ 2 {os.getuid() + 1} 0 64 x"\n')
        (fake / "ls").chmod(0o755)
        self.assert_refused(path=f"{fake}:")

    def test_every_script_uses_the_private_folder_and_stops_if_refused(self):
        # rivet: verifies REQ-013
        self.folder.mkdir()
        self.folder.chmod(0o755)
        users = 0
        for script in sorted(SCRIPTS.glob("*.sh")):
            text = script.read_text()
            self.assertNotRegex(text, r"jepa-ids-(venv|tools)", script.name)
            if "JEPA_IDS_VENV" in text or "JEPA_IDS_TOOLS" in text:
                users += 1
                result = self.bash(script, "argument", JEPA_IDS_APPROVE_REAL_DATA="1", JEPA_IDS_APPROVAL_NOTE="unit test")
                self.assertEqual(2, result.returncode, script.name + result.stderr)
                self.assertIn("Refused", result.stderr, script.name)
        self.assertEqual(10, users)

    def test_quick_starts_stop_at_the_first_failure(self):
        scripts = self.directory / "scripts"
        scripts.mkdir()
        calls = self.directory / "calls"
        for name in ("README.md", "docs/getting-started.md", "docs/prototype-runbook.md"):
            text = (ROOT / name).read_text()
            block = next(b for b in re.findall(r"```bash\n(.*?)```", text, re.DOTALL) if "scripts/boot.sh" in b)
            steps = re.findall(r"bash scripts/([\w-]+\.sh)", block)
            self.assertEqual(["private-env.sh", "boot.sh", "install-rivet.sh", "check.sh", "smoke.sh"], steps[:5])
            for step in steps:
                (scripts / step).write_text(f'echo {step} >> "{calls}"\n[[ "$FAIL_ON" != {step} ]]\n')
            shutil.copy2(SCRIPTS / "private-env.sh", scripts)
            for mode, fail_on, expected in (
                (0o755, "", []),
                (0o700, "boot.sh", steps[1:2]),
                (0o700, "check.sh", steps[1:4]),
                (0o700, "", steps[1:]),
            ):
                with self.subTest(document=name, mode=oct(mode), fail_on=fail_on):
                    self.folder.mkdir(exist_ok=True)
                    self.folder.chmod(mode)
                    calls.write_text("")
                    result = self.bash("-c", block, FAIL_ON=fail_on)
                    self.assertEqual(expected, calls.read_text().split())
                    self.assertEqual(expected == steps[1:], result.returncode == 0)


if __name__ == "__main__":
    unittest.main()
