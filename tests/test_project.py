#!/usr/bin/env python3
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RIVET = os.environ.get("RIVET") or shutil.which("rivet") or "rivet"


def run_command(arguments, cwd=ROOT):
    return subprocess.run(arguments, cwd=cwd, text=True, capture_output=True)


def rivet_json(*arguments):
    result = run_command([RIVET, "--quiet", *arguments])
    if result.returncode != 0:
        raise AssertionError(
            f"rivet {' '.join(arguments)} exited {result.returncode}\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise AssertionError(
            f"rivet {' '.join(arguments)} returned invalid JSON: {result.stdout!r}"
        ) from error


def get_artifact(artifact_id):
    return rivet_json("get", artifact_id, "--format", "json")


def list_artifacts(artifact_type):
    return rivet_json(
        "list", "--type", artifact_type, "--format", "json", "--full"
    )["artifacts"]


def link_targets(artifact, link_type):
    return {
        link["target"]
        for link in artifact.get("links", [])
        if link.get("type") == link_type
    }


def normalized(value):
    return json.dumps(value, sort_keys=True).lower()


class ProjectContractTests(unittest.TestCase):
    maxDiff = None

    def test_validation_and_graph_oracles(self):
        # rivet: verifies REQ-008
        validation = rivet_json("validate", "--format", "json")
        self.assertEqual("PASS", validation["result"])
        self.assertEqual(0, validation["errors"])
        self.assertEqual(0, validation["warnings"])
        self.assertEqual(0, validation["infos"])
        self.assertEqual([], validation["diagnostics"])

        bidirectional = rivet_json("check", "bidirectional", "--format", "json")
        self.assertEqual([], bidirectional["violations"])
        gaps = rivet_json("check", "gaps-json", "--format", "json")
        self.assertEqual(0, gaps["total"])
        self.assertEqual([], gaps["gaps"])

        stats = rivet_json("stats", "--format", "json")
        listing = rivet_json("list", "--format", "json")
        orphans = rivet_json("list", "--orphans", "--format", "json")
        self.assertEqual(0, stats["broken_links"])
        self.assertEqual([], stats["orphans"])
        self.assertEqual(stats["total"], listing["count"])
        ids = [artifact["id"] for artifact in listing["artifacts"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(0, orphans["count"])

        coverage = rivet_json("coverage", "--strict-empty", "--format", "json")
        self.assertFalse(coverage["overall"]["empty_scope"])
        self.assertEqual(100.0, coverage["overall"]["percentage"])

    def test_primary_detection_and_baseline_contract(self):
        card = get_artifact("EXP-002")
        fields = card["fields"]
        question = fields["question"].lower()
        self.assertIn("unseen", question)
        self.assertIn("future", question)
        self.assertIn("false-alert", question)

        metric = fields["metric"].lower()
        for term in (
            "pr-auc",
            "false-alerts/day",
            "time-to-detection",
            "calibration",
            "latency",
            "memory",
            "throughput",
            "confidence intervals",
        ):
            self.assertIn(term, metric)

        arm_ids = {arm["id"] for arm in fields["arms"]}
        self.assertTrue(
            {
                "temporal-jepa",
                "t-jepa",
                "xgboost",
                "tabicl",
                "cnn-bilstm",
                "autoencoder",
                "deepsvdd",
            }.issubset(arm_ids)
        )
        self.assertGreaterEqual(len(fields["seeds"]), 2)
        self.assertTrue(
            all(
                isinstance(seed, int) and not isinstance(seed, bool)
                for seed in fields["seeds"]
            )
        )
        self.assertTrue(fields["acceptance-rule"].strip())
        self.assertTrue(fields["kill-rule"].strip())
        self.assertTrue((ROOT / fields["judge"]["path"]).is_file())
        self.assertTrue(
            {"REQ-001", "REQ-003", "REQ-005", "REQ-007"}.issubset(
                link_targets(card, "informs")
            )
        )

    def test_temporal_holdout_and_drift_contract(self):
        card_text = normalized(get_artifact("EXP-002"))
        for term in ("unseen", "future", "leakage", "attack families"):
            self.assertIn(term, card_text)
        plan = (ROOT / "docs" / "experiment-plan.md").read_text().lower()
        for term in ("earliest period", "final test", "threshold", "mawiflow"):
            self.assertIn(term, plan)
        self.assertIn("never recycle the final test set for tuning", plan)
        dataset_reference = normalized(get_artifact("REF-006"))
        for year in ("2011", "2016", "2021"):
            self.assertIn(year, dataset_reference)

    def test_claim_separation_and_evidence_provenance(self):
        detector = get_artifact("EXP-002")
        response = get_artifact("EXP-004")
        self.assertNotIn("REQ-011", link_targets(detector, "informs"))
        self.assertIn("REQ-011", link_targets(response, "informs"))

        for card_id in ("EXP-001", "EXP-002", "EXP-003", "EXP-004"):
            card = get_artifact(card_id)
            self.assertEqual("draft", card["status"])
            self.assertIsNone(card.get("frozen"))
            self.assertTrue(card["fields"]["judge"]["path"])
        stats = rivet_json("stats", "--format", "json")
        self.assertNotIn("experiment-verdict", stats["types"])

        withdrawn = normalized(get_artifact("REF-002"))
        self.assertIn("withdrawn", withdrawn)
        self.assertIn("do not cite", withdrawn)
        self.assertIn("may not hold", withdrawn)
        thesis = normalized(get_artifact("REF-003"))
        self.assertIn("not peer-reviewed", thesis)
        self.assertIn("no reduction", thesis)
        self.assertIn("inconsistencies", thesis)

    def test_followup_and_deployment_safety_contract(self):
        features = list_artifacts("feature")
        idea_ids = {
            feature["id"]
            for feature in features
            if "idea" in feature.get("tags", [])
        }
        self.assertTrue(
            {"FEAT-008", "FEAT-009", "FEAT-010", "FEAT-011", "FEAT-012", "FEAT-013", "FEAT-014"}.issubset(idea_ids)
        )

        response = get_artifact("EXP-004")
        response_text = normalized(response)
        self.assertIn("live-infrastructure", response_text)
        self.assertIn("stop immediately", response_text)
        self.assertTrue(
            {"dreamer-rssm", "model-free-ppo"}.issubset(
                {arm["id"] for arm in response["fields"]["arms"]}
            )
        )
        verification = get_artifact("VER-006")
        self.assertTrue(
            {"REQ-011", "REQ-012"}.issubset(link_targets(verification, "verifies"))
        )
        plan = (ROOT / "docs" / "experiment-plan.md").read_text().lower()
        self.assertIn("human review", plan)
        deployment_requirement = normalized(get_artifact("REQ-012"))
        self.assertIn("rollback", deployment_requirement)
        self.assertIn("human security review", deployment_requirement)

    def test_security_traceability_contract(self):
        requirement = get_artifact("SECREQ-001")
        design = get_artifact("SECDESIGN-001")
        verification = get_artifact("SECVER-001")
        self.assertIn("SECGOAL-001", link_targets(requirement, "derives-from"))
        self.assertIn("SECREQ-001", link_targets(design, "satisfies"))
        self.assertTrue(
            {"SECREQ-001", "SECDESIGN-001"}.issubset(
                link_targets(verification, "verifies")
            )
        )

    def test_draft_judge_fails_closed(self):
        # rivet: verifies REQ-008
        judge = ROOT / "tools" / "judge.py"
        existing = run_command(
            [
                sys.executable,
                str(judge),
                "--card",
                str(ROOT / "artifacts" / "experiments.yaml"),
                "--evidence",
                str(ROOT / "artifacts" / "experiments.yaml"),
            ]
        )
        self.assertEqual(2, existing.returncode)
        self.assertEqual("", existing.stdout.strip())
        self.assertIn("No verdict produced", existing.stderr)

        missing = run_command(
            [
                sys.executable,
                str(judge),
                "--card",
                str(ROOT / "missing-card.yaml"),
                "--evidence",
                str(ROOT / "missing-evidence.json"),
            ]
        )
        self.assertEqual(2, missing.returncode)
        self.assertIn("Missing draft judge inputs", missing.stderr)

    def test_source_marker_coverage_is_nonempty(self):
        # rivet: verifies REQ-008
        coverage = rivet_json("coverage", "--tests", "--format", "json")
        self.assertGreater(coverage["total_markers"], 0)
        self.assertEqual([], coverage["broken_refs"])
        # Chief issue #12: requirements whose only markers sat on word-matching
        # document tests are intentionally uncovered until a real run produces
        # their result; the drop from 26/26 is the intended outcome.
        # REQ-009 also stays uncovered: judge fail-closed behavior does not
        # verify research-source quality and citation limitations.
        self.assertEqual(
            {
                "REQ-001",
                "REQ-003",
                "REQ-004",
                "REQ-005",
                "REQ-006",
                "REQ-007",
                "REQ-009",
                "REQ-011",
                "REQ-012",
                "REQ-021",
                "SECREQ-001",
            },
            set(coverage["uncovered"]),
        )

    def test_card_word_mutation_changes_no_coverage(self):
        # Negative control for chief issue #12: adding the word "pr-auc" to the
        # EXP-002 card must not change any requirement's test coverage.
        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / "repo"
            copy.mkdir()
            shutil.copy2(ROOT / "rivet.yaml", copy / "rivet.yaml")
            for name in ("artifacts", "schemas", "src", "tests"):
                shutil.copytree(
                    ROOT / name,
                    copy / name,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )

            def coverage_at(directory):
                result = run_command(
                    [RIVET, "--quiet", "coverage", "--tests", "--format", "json"],
                    cwd=directory,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                return json.loads(result.stdout)

            def exp002_question(directory):
                result = run_command(
                    [RIVET, "--quiet", "get", "EXP-002", "--format", "json"],
                    cwd=directory,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                return json.loads(result.stdout)["fields"]["question"]

            baseline = coverage_at(copy)
            # The scratch copy must measure the same coverage as the repository.
            self.assertEqual(
                rivet_json("coverage", "--tests", "--format", "json"), baseline
            )
            # Pre-condition: the word is absent from the card's question field.
            self.assertNotIn("pr-auc", exp002_question(copy).lower())

            card = copy / "artifacts" / "experiments.yaml"
            text = card.read_text()
            anchor = "and temporal baselines?"
            self.assertEqual(1, text.count(anchor))
            card.write_text(text.replace(anchor, "and temporal baselines pr-auc?"))
            # The mutation really took effect in the scratch copy.
            self.assertIn("pr-auc", exp002_question(copy).lower())

            # Control: no requirement's coverage changed.
            self.assertEqual(baseline, coverage_at(copy))
            # Teeth: the word-matching requirement from the issue stays uncovered.
            self.assertIn("REQ-001", baseline["uncovered"])

    def test_python_sources_compile(self):
        # rivet: verifies REQ-008
        for path in (ROOT / "tools" / "judge.py", Path(__file__)):
            compile(path.read_text(), str(path), "exec")

    def test_agent_handoff_contract(self):
        handoff = (ROOT / "docs" / "agent-handoff.md").read_text()
        lowered = handoff.lower()
        for term in (
            "separate branch",
            "one writer per branch",
            "exact base commit sha",
            "a human triggers each handoff",
            "no background listener",
            "public service",
            "tunnel",
            "autonomous/timed work loop",
            "separate explicit approval",
            "## goal",
            "## scope and non-goals",
            "## changes",
            "## verification",
            "## risks and approvals",
            "## questions for the receiving agent",
            "## receiving-agent response",
        ):
            self.assertIn(term, lowered)
        self.assertIn(
            "docs/agent-handoff.md",
            (ROOT / "README.md").read_text(),
        )
        self.assertIn(
            "REQ-021",
            link_targets(get_artifact("FEAT-023"), "satisfies"),
        )
        self.assertIn(
            "REQ-021",
            link_targets(get_artifact("VER-015"), "verifies"),
        )

    def test_focused_research_plan_contract(self):
        memo = (ROOT / "docs" / "research-2026-12-29.md").read_text()
        lowered = memo.lower()
        for term in (
            "2609.25541",
            "2502.05564",
            "2602.11139",
            "2511.08544",
            "2612.00810",
            "2609.28725",
            "2606.30410",
            "2609.17895",
            "32:70",
            "1.66",
            "effective rank",
            "latent-weight-zero",
            "threshold-only",
            "capture-level holdout",
            "final confirmatory test",
            "common exporter",
            "cc by-nc 4.0",
            "no dataset or model checkpoint was downloaded",
            "d7910039ac7849705b2d3c6bcfd80db8a47d1189",
        ):
            self.assertIn(term, lowered)
        plan = (ROOT / "docs" / "experiment-plan.md").read_text().lower()
        for term in (
            "de-duplicate",
            "capture",
            "calibration",
            "never recycle the final test set for tuning",
            "threshold-only",
            "quantile",
        ):
            self.assertIn(term, plan)
        self.assertIn(
            "docs/research-2026-12-29.md",
            (ROOT / "README.md").read_text(),
        )
        self.assertIn(
            "research-2026-12-29.md",
            (ROOT / "docs" / "improvement-plan.md").read_text(),
        )
        for number in range(11, 23):
            reference = get_artifact(f"REF-{number:03d}")
            self.assertTrue(reference["fields"]["url"].startswith("https://"))
            self.assertTrue(reference["fields"]["key-finding"].strip())
            self.assertTrue(reference["fields"]["relevance"].strip())
        exp001_arms = {arm["id"] for arm in get_artifact("EXP-001")["fields"]["arms"]}
        self.assertTrue(
            {"quantile-control", "threshold-only", "random-forest"}.issubset(exp001_arms)
        )
        exp002_arms = {arm["id"] for arm in get_artifact("EXP-002")["fields"]["arms"]}
        self.assertTrue(
            {"quantile-control", "threshold-only", "random-forest", "value-only", "tabpfn"}.issubset(exp002_arms)
        )
        exp003_arms = {arm["id"] for arm in get_artifact("EXP-003")["fields"]["arms"]}
        self.assertTrue({"value-only", "lejepa-sigreg"}.issubset(exp003_arms))
        self.assertTrue(
            {"REQ-002", "REQ-005", "REQ-009"}.issubset(
                link_targets(get_artifact("DD-005"), "satisfies")
            )
        )
        self.assertIn(
            "REQ-009",
            link_targets(get_artifact("VER-016"), "verifies"),
        )

    def test_p0_and_approval_plan_contract(self):
        config = json.loads((ROOT / "configs" / "p0-controls.json").read_text())
        self.assertEqual(9, len(config["arms"]))
        self.assertEqual([42, 43, 44], config["seeds"])
        self.assertEqual(3, config["controls"]["grouped_folds"])
        self.assertEqual(
            "training",
            config["evaluation"]["threshold_source_overrides"]["supervised_linear_train_threshold"],
        )
        self.assertTrue((ROOT / "scripts" / "p0-controls.sh").is_file())
        self.assertIn("configs/p0-controls.json", (ROOT / ".github" / "workflows" / "verify.yml").read_text())
        mawi = (ROOT / "docs" / "mawiflow-approval-plan.md").read_text().lower()
        for term in (
            "metadata-only",
            "d7910039ac7849705b2d3c6bcfd80db8a47d1189",
            "2506.17041v1",
            "6.5 tb",
            "sha-256",
            "sealed final",
            "no data approval",
        ):
            self.assertIn(term, mawi)
        external = (ROOT / "docs" / "external-baselines-approval-plan.md").read_text().lower()
        for term in (
            "no package has been installed",
            "huggingface-hub",
            "24.5 h100 gpu-days",
            "79 gb",
            "cc by-nc 4.0",
            "checkpoint auto-download",
            "hard budget",
        ):
            self.assertIn(term, external)
        readme = (ROOT / "README.md").read_text()
        self.assertIn("docs/mawiflow-approval-plan.md", readme)
        self.assertIn("docs/external-baselines-approval-plan.md", readme)
        self.assertIn("REQ-022", link_targets(get_artifact("FEAT-024"), "satisfies"))
        self.assertIn("REQ-023", link_targets(get_artifact("FEAT-025"), "satisfies"))
        self.assertIn("REQ-022", link_targets(get_artifact("VER-017"), "verifies"))
        self.assertIn("REQ-023", link_targets(get_artifact("VER-018"), "verifies"))

    def test_apple_silicon_handoff_status_contract(self):
        plan = (ROOT / "docs" / "improvement-plan.md").read_text().lower()
        for term in (
            "bc5318322f42c709",
            "0ea6b16e7b5e1b42",
            "792478153c574504938a3ad38b1e4586967876e0",
            "does not close",
            "current p0 head",
        ):
            self.assertIn(term, plan)
        runbook = (ROOT / "docs" / "prototype-runbook.md").read_text().lower()
        for term in (
            "byte identity",
            "same platform",
            "environment difference",
            "discrete-metric parity",
        ):
            self.assertIn(term, runbook)
        self.assertIn("current p0 head remains cpu-verified only", (ROOT / "README.md").read_text().lower())

    def test_event_level_research_and_release_contract(self):
        memo = (ROOT / "docs" / "research-event-level-2026-12-29.md").read_text()
        lowered = memo.lower()
        for term in (
            "event anomaly",
            "single-event attack classification",
            "contextual event/entity risk",
            "campaign detection",
            "2612.12181",
            "63 percentage points",
            "2609.12263",
            "40 minutes",
            "38.3%",
            "61.8 percentage points",
            "575×",
            "2508.12885",
            "0.035",
            "2608.26831",
            "7× lower inference time",
            "2607.09659",
            "8.02–9.15%",
            "2607.17809",
            "0.101",
            "2609.04388",
            "+0.53",
            "2601.00389",
            "250 ms",
            "2605.21773",
            "77.79%",
            "event_to_alert_latency_seconds",
            "exp-005",
        ):
            self.assertIn(term, lowered)
        config = json.loads((ROOT / "configs" / "event-controls.json").read_text())
        self.assertEqual("event", config["data"]["unit"])
        self.assertEqual(1, config["data"]["sequence_length"])
        self.assertEqual([42, 43, 44], config["seeds"])
        self.assertEqual(6, len(config["arms"]))
        self.assertNotIn("temporal_jepa", config["arms"])
        self.assertTrue((ROOT / "scripts" / "event-controls.sh").is_file())
        self.assertIn("configs/event-controls.json", (ROOT / ".github" / "workflows" / "verify.yml").read_text())
        self.assertEqual("draft", get_artifact("EXP-005")["status"])
        self.assertEqual("verified", get_artifact("REQ-024")["status"])
        self.assertEqual("implemented", get_artifact("FEAT-026")["status"])
        self.assertEqual("implemented", get_artifact("VER-019")["status"])
        self.assertIn("REQ-024", link_targets(get_artifact("FEAT-026"), "satisfies"))
        self.assertIn("REQ-024", link_targets(get_artifact("VER-019"), "verifies"))
        self.assertIn("REQ-024", link_targets(get_artifact("DD-006"), "satisfies"))
        self.assertIn("REQ-024", link_targets(get_artifact("EXP-005"), "informs"))
        for number in range(23, 46):
            reference = get_artifact(f"REF-{number:03d}")
            self.assertTrue(reference["fields"]["url"].startswith("https://"))
            self.assertTrue(reference["fields"]["key-finding"].strip())
            self.assertTrue(reference["fields"]["relevance"].strip())
        status = json.loads((ROOT / "evidence" / "rivet-release-status-v0.2.0-event-p1.json").read_text())
        self.assertFalse(status["cuttable"])
        self.assertEqual(12, status["total"])
        self.assertEqual({"draft": 1, "implemented": 8, "verified": 3}, status["by_status"])
        notes = (ROOT / "evidence" / "rivet-release-notes-v0.2.0-event-p1.md").read_text()
        self.assertIn("12 artifact(s) in scope: 3 delivered, 9 withheld.", notes)
        self.assertIn("docs/research-event-level-2026-12-29.md", (ROOT / "README.md").read_text())
        self.assertIn("docs/release-plan-event-p1.md", (ROOT / "README.md").read_text())

    def test_representation_research_and_controls_contract(self):
        memo = (ROOT / "docs" / "research-biology-chemistry-2026-12-29.md").read_text().lower()
        for term in (
            "proteinjepa",
            "jepa-only",
            "17/19",
            "ps-jepa",
            "pretraining proteins were not filtered",
            "retroood",
            "covariate",
            "label shift",
            "concept shift",
            "seq-jepa-dense",
            "one run per method",
            "cracks in embeddings",
            "0.33",
            "not packet-level",
            "exact wall-clock and flop matching is **not** claimed",
        ):
            self.assertIn(term, memo)
        config = json.loads((ROOT / "configs" / "representation-controls.json").read_text())
        self.assertEqual("cpu", config["device"])
        self.assertEqual([42, 43, 44], config["seeds"])
        self.assertEqual(8, len(config["arms"]))
        self.assertTrue(config["controls"]["representation"]["enabled"])
        self.assertEqual(
            {"noise", "covariate_drift", "signal_suppression"},
            set(config["controls"]["representation"]["conditions"]),
        )
        self.assertEqual(
            {"fine", "coarse"},
            set(config["controls"]["representation"]["family_granularities"]),
        )
        self.assertTrue((ROOT / "scripts" / "representation-controls.sh").is_file())
        workflow = (ROOT / ".github" / "workflows" / "verify.yml").read_text()
        self.assertIn("configs/representation-controls.json", workflow)
        self.assertIn("representation-audit", workflow)
        self.assertIn("representation-audit", (ROOT / "scripts" / "check.sh").read_text())
        self.assertEqual("verified", get_artifact("REQ-025")["status"])
        self.assertEqual("implemented", get_artifact("FEAT-027")["status"])
        self.assertEqual("implemented", get_artifact("VER-020")["status"])
        self.assertEqual("draft", get_artifact("EXP-003")["status"])
        self.assertIn("REQ-025", link_targets(get_artifact("FEAT-027"), "satisfies"))
        self.assertIn("REQ-025", link_targets(get_artifact("VER-020"), "verifies"))
        self.assertIn("REQ-025", link_targets(get_artifact("DD-007"), "satisfies"))
        self.assertIn("REQ-025", link_targets(get_artifact("EXP-003"), "informs"))
        experiment_arms = {arm["id"] for arm in get_artifact("EXP-003")["fields"]["arms"]}
        self.assertTrue({"hybrid-latent-value", "intermediate-target", "multi-depth-target", "robustness-stress"}.issubset(experiment_arms))
        for number in range(46, 51):
            reference = get_artifact(f"REF-{number:03d}")
            self.assertTrue(reference["fields"]["url"].startswith("https://"))
            self.assertTrue(reference["fields"]["key-finding"].strip())
            self.assertTrue(reference["fields"]["relevance"].strip())
            self.assertIn("REQ-025", link_targets(reference, "traces-to"))
        self.assertIn("docs/research-biology-chemistry-2026-12-29.md", (ROOT / "README.md").read_text())
        self.assertTrue((ROOT / "evidence" / "representation-controls" / "representation-manifest.json").is_file())

    def test_integrated_runtime_research_plan_contract(self):
        # rivet: verifies REQ-026
        # rivet: verifies REQ-027
        # rivet: verifies REQ-013
        # rivet: verifies REQ-016
        # rivet: verifies REQ-010
        # rivet: verifies REQ-017
        # rivet: verifies REQ-008
        plan = (ROOT / "docs" / "integrated-runtime-research-plan.md").read_text().lower()
        for term in (
            "rust-only",
            "no python",
            "zwinger",
            "raspberry pi 5",
            "mac mini m4",
            "macbook m1",
            "linux x86_64 cloud",
            "nf3-unsw-nb15",
            "genis",
            "mawiflow-approval-plan.md",
            "external-baselines-approval-plan.md",
            "exp-006",
            "2612.17030",
            "2612.01796",
            "2611.00713",
            "2612.39747",
            "2612.12931",
            "planted bugs",
            "cargo-mutants",
            "kani",
            "verus",
            "stateright",
            "spar",
            "sbom",
            "slsa",
            "pr #6",
            "731aa89501c12a47d47ef13e0ef609efba5d46f4",
            "no tolerance",
            "copilot",
        ):
            self.assertIn(term, plan)
        for artifact_id in (
            "REQ-026", "REQ-027",
            "DD-008", "DD-009", "DD-010", "DD-011",
            "FEAT-028", "FEAT-029", "FEAT-030", "FEAT-031", "FEAT-032",
            "VER-021", "VER-022", "VER-023", "VER-024", "VER-025", "VER-026",
            "EXP-006",
        ):
            self.assertEqual("draft", get_artifact(artifact_id)["status"], artifact_id)
        self.assertIn("REQ-026", link_targets(get_artifact("FEAT-028"), "satisfies"))
        self.assertIn("REQ-026", link_targets(get_artifact("VER-022"), "verifies"))
        self.assertIn("REQ-027", link_targets(get_artifact("FEAT-032"), "satisfies"))
        self.assertIn("REQ-027", link_targets(get_artifact("VER-024"), "verifies"))
        self.assertIn("REQ-010", link_targets(get_artifact("EXP-006"), "informs"))
        self.assertEqual(
            "test_integrated_runtime_research_plan_contract",
            get_artifact("VER-021")["fields"]["test-name"],
        )
        filename = "integrated-runtime-research-plan.md"
        self.assertIn(f"docs/{filename}", (ROOT / "README.md").read_text())
        self.assertIn(filename, (ROOT / "docs" / "improvement-plan.md").read_text())


if __name__ == "__main__":
    unittest.main()
