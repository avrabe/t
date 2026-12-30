#!/usr/bin/env python3
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RIVET = os.environ.get("RIVET") or shutil.which("rivet") or "rivet"


def run_command(arguments):
    return subprocess.run(arguments, cwd=ROOT, text=True, capture_output=True)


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
        # rivet: verifies REQ-001
        # rivet: verifies REQ-003
        # rivet: verifies REQ-005
        # rivet: verifies REQ-007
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
        # rivet: verifies REQ-002
        # rivet: verifies REQ-004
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
        # rivet: verifies REQ-006
        # rivet: verifies REQ-008
        # rivet: verifies REQ-009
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
        # rivet: verifies REQ-010
        # rivet: verifies REQ-011
        # rivet: verifies REQ-012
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
        # rivet: verifies SECREQ-001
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
        # rivet: verifies REQ-009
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
        self.assertEqual([], coverage["uncovered"])

    def test_python_sources_compile(self):
        # rivet: verifies REQ-008
        for path in (ROOT / "tools" / "judge.py", Path(__file__)):
            compile(path.read_text(), str(path), "exec")

    def test_agent_handoff_contract(self):
        # rivet: verifies REQ-021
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
        # rivet: verifies REQ-009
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
        # rivet: verifies REQ-022
        # rivet: verifies REQ-023
        # rivet: verifies REQ-016
        # rivet: verifies REQ-005
        # rivet: verifies REQ-009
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
        # rivet: verifies REQ-013
        # rivet: verifies REQ-021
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
        # rivet: verifies REQ-024
        # rivet: verifies REQ-009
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
        # rivet: verifies REQ-025
        # rivet: verifies REQ-009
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

    def test_ci_learning_check_workflow_pinning(self):
        # chief issue #13 done-when item 1: one CI step asserts a coarse learning
        # result on the easy fixture. No "rivet: verifies" marker is added here:
        # chief #12 removed the word-matching markers, and this test pins the
        # step mechanically (presence, stated threshold, ordering) instead.
        script = ROOT / "scripts" / "learning-check.sh"
        self.assertTrue(script.is_file())
        self.assertTrue(os.access(script, os.X_OK), "scripts/learning-check.sh must be executable like the other scripts/*.sh")
        script_text = script.read_text()
        match = re.search(r"^PR_AUC_THRESHOLD=([0-9.]+)$", script_text, re.MULTILINE)
        self.assertIsNotNone(match, "scripts/learning-check.sh must state PR_AUC_THRESHOLD as a single coarse bound")
        threshold = match.group(1)

        workflow = (ROOT / ".github" / "workflows" / "verify.yml").read_text()
        step_name = f"Assert coarse learning floor on the easy fixture (trained PR-AUC >= {threshold}, untrained < {threshold})"
        self.assertIn(step_name, workflow)
        self.assertIn('scripts/learning-check.sh "$RUNNER_TEMP/synthetic-comparison"', workflow)
        train_step = workflow.index("Run calibration and local baseline comparison")
        check_step = workflow.index(step_name)
        following_step = workflow.index("Run synthetic P0 evaluation controls")
        self.assertLess(train_step, check_step, "the learning check must run after the easy-fixture training step")
        self.assertLess(check_step, following_step)

        check_sh = (ROOT / "scripts" / "check.sh").read_text()
        self.assertIn("scripts/learning-check.sh evidence/synthetic-comparison", check_sh)
        self.assertLess(
            check_sh.index("evaluate --run-dir evidence/synthetic-comparison"),
            check_sh.index("scripts/learning-check.sh"),
            "check.sh must evaluate the run directory before asserting the coarse floor on it",
        )

    def test_learning_check_script_green_and_red(self):
        # Potency proof for the chief #13 CI step: the script passes on the
        # committed easy-fixture evidence and goes red on doctored runs, so the
        # gate is shown to be able to fail, not merely to exist.
        script = ROOT / "scripts" / "learning-check.sh"

        def run_check(run_dir):
            env = dict(os.environ)
            env["JEPA_IDS_PYTHON"] = sys.executable
            return subprocess.run(
                [str(script), str(run_dir)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                env=env,
            )

        green = run_check(ROOT / "evidence" / "synthetic-comparison")
        self.assertEqual(0, green.returncode, green.stdout + green.stderr)
        self.assertIn("learning-check PASS", green.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            def write_metrics(name, records):
                run_dir = tmp_path / name
                run_dir.mkdir()
                (run_dir / "metrics.json").write_text(json.dumps({"records": records}))
                return run_dir

            trained_below = write_metrics("trained-below", [
                {"arm": "supervised_mlp", "seed": 42, "test": {"pr_auc_average_precision": 0.5}},
                {"arm": "random_temporal", "seed": 42, "test": {"pr_auc_average_precision": 0.54}},
            ])
            red_trained = run_check(trained_below)
            self.assertEqual(1, red_trained.returncode, red_trained.stdout + red_trained.stderr)
            self.assertIn("below the stated coarse threshold", red_trained.stderr)

            untrained_above = write_metrics("untrained-above", [
                {"arm": "supervised_mlp", "seed": 42, "test": {"pr_auc_average_precision": 1.0}},
                {"arm": "random_temporal", "seed": 42, "test": {"pr_auc_average_precision": 0.9}},
            ])
            red_untrained = run_check(untrained_above)
            self.assertEqual(1, red_untrained.returncode, red_untrained.stdout + red_untrained.stderr)
            self.assertIn("not below the stated coarse threshold", red_untrained.stderr)

            no_untrained = write_metrics("no-untrained", [
                {"arm": "supervised_mlp", "seed": 42, "test": {"pr_auc_average_precision": 1.0}},
            ])
            missing_arm = run_check(no_untrained)
            self.assertEqual(2, missing_arm.returncode, missing_arm.stdout + missing_arm.stderr)

            missing_file = run_check(tmp_path / "no-such-run")
            self.assertEqual(2, missing_file.returncode, missing_file.stdout + missing_file.stderr)


if __name__ == "__main__":
    unittest.main()
