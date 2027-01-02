"""The package only reads and reports: a guard against adding an action on a network by mistake (issue #14).

It reads the source and finds an honest mistake, not a hidden one. It can't see what numpy or torch do,
code outside src/, a call built from strings at run time, or a renamed import in the two allowed files.
"""

import ast
import sys
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"

# Standard modules that reach a network or start another program or code.
FORBIDDEN = {
    "asyncio", "asyncore", "ctypes", "ftplib", "http", "imaplib", "importlib", "multiprocessing", "nntplib", "poplib", "pty",
    "runpy", "smtplib", "socket", "socketserver", "ssl", "subprocess", "telnetlib", "urllib", "webbrowser", "xmlrpc",
}
# Any other package must be named here first, so requests, scapy and the like are found too.
PACKAGES = {"numpy", "torch"}
CALLS = {"__import__", "compile", "eval", "exec"}
OS_CALLS = ("exec", "fork", "popen", "posix_spawn", "spawn", "startfile", "system")
# The only places, each with its reason.
ALLOWED = {
    ("jepa_ids/reference.py", "urllib"),  # downloads the public reference file
    ("jepa_ids/runner.py", "subprocess"),  # asks git for the commit
}


def findings(text):
    found = set()
    for node in ast.walk(ast.parse(text)):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module]
            if node.module == "os":
                found |= {f"os.{alias.name}" for alias in node.names if alias.name.startswith(OS_CALLS)}
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os" and node.attr.startswith(OS_CALLS):
            found.add(f"os.{node.attr}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CALLS:
            found.add(node.func.id)
        for name in {name.split(".")[0] for name in names}:
            if name in FORBIDDEN or name not in sys.stdlib_module_names | PACKAGES:
                found.add(name)
    return found


def calls_of(text, module):
    calls = [node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Call)]
    return [ast.unparse(call) for call in calls if ast.unparse(call.func).startswith(module + ".") and "(" not in ast.unparse(call.func)]


class ObserveOnlyTests(unittest.TestCase):
    def test_only_the_named_places_can_reach_out(self):
        # rivet: verifies REQ-016
        files = sorted(SOURCE.rglob("*.py"))
        self.assertGreater(len(files), 10)
        found = {(path.relative_to(SOURCE).as_posix(), name) for path in files for name in findings(path.read_text())}
        self.assertEqual(ALLOWED, found, "a new way out of the package, or an exception that is no longer needed")

    def test_the_named_places_do_only_what_they_are_allowed_for(self):
        # rivet: verifies REQ-016
        programs = calls_of((SOURCE / "jepa_ids/runner.py").read_text(), "subprocess")
        self.assertEqual(2, len(programs))
        for call in programs:
            self.assertTrue(call.startswith("subprocess.run(['git', "), call)
        requests = calls_of((SOURCE / "jepa_ids/reference.py").read_text(), "urllib")
        self.assertEqual(["urllib.request.urlopen(url, timeout=60)"], requests)

    def test_each_way_out_is_found(self):
        for text in (
            "import socket", "import urllib.request as web", "from http.client import HTTPConnection", "import requests",
            "from scapy.all import send", "def block():\n    import subprocess", "import os\nos.system('x')", "from os import popen",
            "import os\nos.execv('x', [])", "__import__('socket')", "exec('import socket')", "import importlib",
        ):
            self.assertTrue(findings(text), text)
        for text in ("import json, os.path", "from torch import nn", "from .errors import GateError", "import os\nos.environ.get('x')", "model.eval()"):
            self.assertEqual(set(), findings(text), text)


if __name__ == "__main__":
    unittest.main()
