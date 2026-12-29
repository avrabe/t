"""Phase C controls slice tests (draft EXP-005) — matched controls for the causal dense-event JEPA.

Documented decisions and honest outcomes (see the implementation report for exact values):

1. RULE EXTENSION (plan section 13 open decision, resolved consciously): frequency/PCA/
   dependency controls and the supervised comparators are allowed on unit "dense_event"
   (arms.py DENSE_EVENT_UNIT_ARMS + config.py unit rule extended to {"event",
   "dense_event"}). The runner feeds metadata-consuming controls the target-position row
   view (runner._target_position_metadata). The alternative — separate target-position
   event-unit views — was rejected because it would generate DIFFERENT data (different
   data_sha256) and break the matched-control requirement. quantile_control is
   deliberately NOT extended and stays fail-closed on dense_event.

2. ZERO RECALL FLOOR in configs/exp-005/causal-dense-event-controls.json is an EXPLICIT
   smoke exception (the configs/README.md pattern for keeping weak arms visible):
   frequency_control cannot satisfy a 0.05 recall floor at target FPR 0.05 on the
   calibration split and fails closed there. target_fpr 0.05 and the calibration
   threshold source are unchanged, and the run test below proves the causal arm's
   operating point (threshold + every prediction row) is identical to the primary
   config's, so the exception did not move the frozen budget for the arm under test.

3. HONEST NEGATIVE RESULTS, preserved as measured, never tuned away:
   - The shuffled-context kill test does NOT uniformly destroy performance: seed 42
     degrades on every shuffle seed, but seeds 43/44 are mixed and seed 44 IMPROVES.
     The target-position score keeps substantial signal from the scored event's own
     features (stop-gradient target encoder path), so context shuffle sensitivity is
     seed-dependent at smoke scale.
   - The future-leak canary is flagged by the structural future-permutation invariance
     check on every seed (detection works), but is NOT detectably better in performance
     at config-scale training (worse than the causal arm on all three seeds).
   - The capacity-matched supervised comparators (supervised_linear, supervised_mlp)
     exceed the causal arm's mean test PR-AUC on this fixture, so EXP-005's acceptance
     rule (beat EVERY applicable control) is NOT met at smoke scale; the negative is
     retained. The frequency-triple shortcut does not explain the gain (PR-AUC 0.22).
"""

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.arms import DENSE_EVENT_UNIT_ARMS, EVENT_UNIT_ARMS, SUPPORTED_BASE_ARMS
from jepa_ids.config import load_config, validate_config
from jepa_ids.data import SplitData, load_dataset
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.event import EVENT_METADATA_FIELDS
from jepa_ids.metrics import classification_metrics, select_validation_threshold
from jepa_ids.models import build_model, load_state_dict_json
from jepa_ids.phasec_controls import (
    benign_shift_fixture,
    entity_source_ablation_report,
    shuffled_context_split,
)
from jepa_ids.runner import (
    _batches,
    _predict,
    _seed_everything,
    _target_position_metadata,
    _train_temporal_jepa,
    run_training,
)
from jepa_ids.shift import embedding_drift, perturb_split

PHASE_C_CONFIG = ROOT / "configs" / "exp-005" / "causal-dense-event-jepa.json"
CONTROLS_CONFIG = ROOT / "configs" / "exp-005" / "causal-dense-event-controls.json"

# Conscious rule extension (see module docstring): the dense_event compatibility set
# now includes the matched comparator/control arms. EVENT_UNIT_ARMS is untouched.
EXPECTED_DENSE_EVENT_UNIT_ARMS = {
    "causal_dense_event_jepa",
    "supervised_linear",
    "supervised_mlp",
    "frequency_control",
    "pca_control",
    "dependency_control",
}
EXPECTED_EVENT_UNIT_ARMS = {
    "supervised_linear",
    "supervised_mlp",
    "quantile_control",
    "frequency_control",
    "pca_control",
    "dependency_control",
}
CONTROLS_ARMS = [
    "causal_dense_event_jepa",
    "supervised_linear",
    "supervised_mlp",
    "frequency_control",
    "pca_control",
    "dependency_control",
]
# Parameter-count pins (total, trainable-after-training). Event-P1 reference points at
# W=1 were supervised_linear 9 / supervised_mlp 161; at the Phase C window W=4 the same
# arms scale to features*W+1 = 33 and (features*W)*hidden+hidden + hidden+1 = 545.
# The causal arm totals 850 with 10 trainable after the dispatch freezes encoder and
# predictor (score_detector 9 + null_context_logit 1). Non-iterative controls have 0.
EXPECTED_PARAMETER_COUNTS = {
    "causal_dense_event_jepa": (850, 10),
    "supervised_linear": (33, 33),
    "supervised_mlp": (545, 545),
    "frequency_control": (0, 0),
    "pca_control": (0, 0),
    "dependency_control": (0, 0),
}
SHUFFLE_SEEDS = (123, 7, 2024)


def _reload_record_model(output, record):
    checkpoint = json.loads((output / record["checkpoint"]["path"]).read_text())
    model = build_model(
        record["arm"],
        len(checkpoint["feature_names"]),
        checkpoint["data_config"]["sequence_length"],
        checkpoint["model_config"],
        checkpoint["data_config"]["event"],
    )
    load_state_dict_json(model, checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def _csv_scores(output, arm, seed, split):
    with (output / "predictions.csv").open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["arm"] == arm and row["seed"] == str(seed) and row["split"] == split
        ]
    return [float(row["score"]) for row in rows], rows


def _canary_class(model_config, feature_count, window):
    """FUTURE-LEAK CANARY (test-local falsification instrument, NOT a selectable arm).

    Same architecture and same pretext/detector training as the causal arm, but every
    position's score also reads the LAST window position's raw features through a
    leak head: for positions < W-1 that is future access (position W-1 > t), and at
    the target position it is direct access to the scored event's own features,
    bypassing the stop-gradient error path. The structural future-permutation
    invariance check must flag this model; the performance comparison is measured and
    reported honestly either way.
    """
    import torch
    from torch import nn

    base = type(build_model("causal_dense_event_jepa", feature_count, window, model_config))

    class LeakyFutureJEPA(base):
        def __init__(self):
            super().__init__()
            self.leak_head = nn.Linear(feature_count, 1)

        def forward_dense(self, values, metadata=None):
            self._reject_metadata(metadata)
            values = self._validate_values(values)
            errors, _, _ = self._causal_errors(values)
            logits = self.score_detector(errors).squeeze(-1)
            leak = self.leak_head(values[:, -1, :]).squeeze(-1)
            null = self.null_context_logit.expand(values.shape[0], 1)
            return torch.cat([null, logits + leak.unsqueeze(1).expand(-1, values.shape[1] - 1)], dim=1)

    return LeakyFutureJEPA


def _train_canary(config, train, seed):
    """Config-scale canary training: identical temporal path as the causal arm, then
    the leak head fine-tuned alone for the config's baseline_epochs (no expanded
    training beyond the smoke-scale configs)."""
    import torch
    from torch import nn

    device = torch.device("cpu")
    _seed_everything(seed)
    model = _canary_class(config["model"], config["data"]["features"], config["data"]["sequence_length"])()
    _train_temporal_jepa(model, train, config, seed, device, "latent")
    model.to(device)
    model.train()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.leak_head.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(model.leak_head.parameters(), lr=config["model"]["learning_rate"])
    values = torch.from_numpy(train.x).to(device)
    labels = torch.from_numpy(train.y.astype(np.float32)).to(device)
    loss_function = nn.BCEWithLogitsLoss()
    for epoch in range(config["model"]["baseline_epochs"]):
        for batch_values, batch_labels in _batches(
            torch, values, labels, config["model"]["batch_size"], seed + 5000 + epoch, device
        ):
            optimizer.zero_grad()
            loss = loss_function(model(batch_values), batch_labels)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


class PhaseCControlsConfigTests(unittest.TestCase):
    def test_controls_config_validates_on_identical_phase_c_data(self):
        # rivet: verifies REQ-005
        # rivet: verifies REQ-016
        primary = load_config(PHASE_C_CONFIG)
        controls = load_config(CONTROLS_CONFIG)
        validate_config(controls)
        # Identical Phase C data: the whole data section is equal, so the generated
        # dataset (and its data_sha256) is identical — a controlled comparison.
        self.assertEqual(primary["data"], controls["data"])
        self.assertEqual(primary["seeds"], controls["seeds"])
        self.assertEqual([42, 43, 44], controls["seeds"])
        primary_dataset = load_dataset(primary, ROOT)
        controls_dataset = load_dataset(controls, ROOT)
        self.assertEqual(primary_dataset.data_sha256, controls_dataset.data_sha256)
        # Same frozen alert-budget mechanism: target FPR 0.05, calibration-selected.
        self.assertEqual(0.05, controls["evaluation"]["target_fpr"])
        self.assertEqual("calibration", controls["evaluation"]["threshold_source"])
        self.assertEqual(primary["evaluation"]["target_fpr"], controls["evaluation"]["target_fpr"])
        self.assertEqual(primary["evaluation"]["threshold_source"], controls["evaluation"]["threshold_source"])
        # The zero recall floor is the documented explicit smoke exception (module
        # docstring item 2); the primary config keeps its 0.05 floor.
        self.assertEqual(0.05, primary["evaluation"]["min_validation_recall"])
        self.assertEqual(0.0, controls["evaluation"]["min_validation_recall"])
        self.assertEqual(CONTROLS_ARMS, controls["arms"])
        self.assertEqual(["causal_dense_event_jepa"], primary["arms"])
        self.assertEqual("smoke", controls["data"]["quality_gate"])
        self.assertEqual(0, controls["controls"]["grouped_folds"])
        # Rule-extension pins: dense_event set extended consciously; Event-P1's set
        # and the supported-arm registry are unchanged.
        self.assertEqual(EXPECTED_DENSE_EVENT_UNIT_ARMS, DENSE_EVENT_UNIT_ARMS)
        self.assertEqual(EXPECTED_EVENT_UNIT_ARMS, EVENT_UNIT_ARMS)
        self.assertEqual(6, len(EVENT_UNIT_ARMS))
        for arm in CONTROLS_ARMS:
            self.assertIn(arm, SUPPORTED_BASE_ARMS)

    def test_rule_extension_fail_closed_surface(self):
        # rivet: verifies REQ-016
        # rivet: verifies REQ-024
        controls = load_config(CONTROLS_CONFIG)

        def invalid(mutator):
            config = json.loads(json.dumps(controls))
            mutator(config)
            return config

        # unit=window still fails closed for frequency/PCA/dependency controls.
        with self.assertRaisesRegex(GateError, "require data.unit"):
            validate_config(invalid(lambda c: c["data"].update(unit="window")))
        # Arms deliberately NOT extended to dense_event stay fail-closed.
        for arm in ("quantile_control", "temporal_jepa", "supervised_temporal", "random_temporal"):
            with self.assertRaisesRegex(GateError, "dense-event-compatible"):
                validate_config(invalid(lambda c, arm=arm: c.update(arms=[arm])))
        # Event-P1 contract untouched: unit=event still forces sequence_length 1.
        with self.assertRaisesRegex(GateError, "must be 1"):
            validate_config(invalid(lambda c: (c["data"].update(unit="event", sequence_length=2), c.update(arms=["supervised_linear"]))))
        # Existing configs still validate exactly as before the extension.
        for name in ("event-controls.json", "smoke.json", "representation-controls.json", "p0-controls.json", "comparison.json"):
            validate_config(load_config(ROOT / "configs" / name))
        # The canary is not a selectable arm: unknown arms fail closed at build time.
        import torch  # noqa: F401  (build_model requires torch)
        with self.assertRaisesRegex(GateError, "Unknown model arm"):
            build_model("leaky_future_jepa", 8, 4, controls["model"])

    def test_target_position_view_value_identity_and_fail_closed(self):
        # rivet: verifies REQ-024
        # rivet: verifies REQ-016
        # The runner edit feeds metadata-consuming controls the target-position row
        # view. For unit=event the view must be VALUE-IDENTICAL to the raw metadata
        # (this is the in-test half of the A/B proof that existing arms are
        # unchanged; the external half is the event-controls predictions SHA pin).
        event_config = load_config(ROOT / "configs" / "event-controls.json")
        event_dataset = load_dataset(event_config, ROOT)
        for name, split in event_dataset.splits.items():
            view = _target_position_metadata(split)
            self.assertEqual(sorted(EVENT_METADATA_FIELDS), sorted(view))
            for key in EVENT_METADATA_FIELDS:
                self.assertTrue(np.array_equal(np.asarray(split.metadata[key]), np.asarray(view[key])), f"{name}/{key}")
        # For dense_event the view is exactly the target (last) position slice.
        dense_dataset = load_dataset(load_config(PHASE_C_CONFIG), ROOT)
        for name, split in dense_dataset.splits.items():
            view = _target_position_metadata(split)
            for key in EVENT_METADATA_FIELDS:
                self.assertTrue(
                    np.array_equal(np.asarray(split.metadata[key])[:, -1], np.asarray(view[key])), f"{name}/{key}"
                )
        # Fail closed when a metadata field has no well-defined per-row view.
        split = dense_dataset.splits["test"]
        broken = SplitData(
            split.name, split.x, split.y, split.families, split.sources, split.row_ids,
            {key: np.zeros((len(split.y), 4, 2)) for key in EVENT_METADATA_FIELDS},
        )
        with self.assertRaisesRegex(GateError, "no well-defined per-row view"):
            _target_position_metadata(broken)
        wrong_length = SplitData(
            split.name, split.x, split.y, split.families, split.sources, split.row_ids,
            {key: np.zeros(len(split.y) + 1) for key in EVENT_METADATA_FIELDS},
        )
        with self.assertRaisesRegex(GateError, "no well-defined per-row view"):
            _target_position_metadata(wrong_length)


class PhaseCShiftReuseTests(unittest.TestCase):
    def test_entity_source_ablation_reuses_shift_reports(self):
        # rivet: verifies REQ-025
        # rivet: verifies REQ-002
        dataset = load_dataset(load_config(PHASE_C_CONFIG), ROOT)
        report = entity_source_ablation_report(dataset)
        self.assertEqual("jepa-ids-phasec-entity-source-ablation-v1", report["format"])
        # Provenance: the ablation COMPOSES the cloud's shift.py reports; no shift
        # logic is reimplemented (no duplication of the existing shift controls).
        self.assertEqual(
            {
                "deduplication": "jepa_ids.shift.deduplication_report",
                "covariate": "jepa_ids.shift.covariate_report",
            },
            report["reused_reports"],
        )
        self.assertIn("whole window", report["deduplication_granularity"])
        dedup = report["deduplication"]
        self.assertEqual("SHA-256 over dtype, shape, and raw transformed feature bytes", dedup["method"])
        # Measured on the pinned fixture: no exact duplicate windows within splits and
        # no cross-split window overlap at whole-window granularity.
        self.assertEqual("pass", dedup["status"])
        self.assertEqual(0, dedup["duplicate_rows_beyond_first"])
        self.assertEqual(0, dedup["cross_split_rows_with_overlap"])
        # HONEST BLOCKED RESULT: the dense_event fixture restarts capture-group
        # cycling per split, so every evaluation split shares all six synthetic
        # capture names with train — source identity is NOT entity-disjoint and
        # entity-generalization claims are blocked by the fixture, precisely stated.
        self.assertEqual("blocked_source_overlap", report["entity_disjoint_status"])
        covariate = report["covariate"]
        self.assertEqual({"validation", "calibration", "test"}, set(covariate["evaluations"]))
        for name, evaluation in covariate["evaluations"].items():
            self.assertEqual("overlap_not_entity_disjoint", evaluation["status"], name)
            self.assertEqual(
                [f"capture_{index:02d}" for index in range(6)], evaluation["shared_sources"], name
            )
            self.assertEqual(0, evaluation["row_id_overlap"], name)
        self.assertIn("synthetic", covariate["caution"])
        self.assertIn("blocked", report["caution"])


class PhaseCControlsRunTests(unittest.TestCase):
    """End-to-end CPU runs of the primary and controls configs (shared setUpClass)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="phasec-controls-test-"))
        cls.config = load_config(PHASE_C_CONFIG)
        cls.controls_config = load_config(CONTROLS_CONFIG)
        cls.dataset = load_dataset(cls.config, ROOT)
        cls.primary_dir = cls.tmp / "primary"
        cls.controls_dir = cls.tmp / "controls"
        cls.primary_manifest = run_training(cls.config, ROOT, cls.primary_dir, device_override="cpu")
        cls.controls_manifest = run_training(cls.controls_config, ROOT, cls.controls_dir, device_override="cpu")
        cls.primary_metrics = json.loads((cls.primary_dir / "metrics.json").read_text())
        cls.controls_metrics = json.loads((cls.controls_dir / "metrics.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_controls_run_end_to_end_and_causal_arm_invariance(self):
        # rivet: verifies REQ-005
        # rivet: verifies REQ-020
        # rivet: verifies REQ-001
        primary_verify = verify_run(self.primary_dir)
        controls_verify = verify_run(self.controls_dir)
        self.assertEqual("PASS", primary_verify["result"])
        self.assertEqual("PASS", controls_verify["result"])
        self.assertEqual(3, primary_verify["records_checked"])
        self.assertEqual(18, controls_verify["records_checked"])
        self.assertEqual("cpu", self.controls_manifest["hardware"]["device"])
        self.assertFalse(self.controls_manifest["hardware"]["mps_tested"])
        # Identical Phase C data in both runs (controlled comparison).
        self.assertEqual(self.primary_manifest["data_sha256"], self.controls_manifest["data_sha256"])
        self.assertEqual(self.dataset.data_sha256, self.controls_manifest["data_sha256"])
        # The zero-floor smoke exception did NOT move the causal arm's frozen budget:
        # every causal prediction row (threshold included) is identical between the
        # primary config (floor 0.05) and the controls config (floor 0.0).
        with (self.primary_dir / "predictions.csv").open(newline="") as handle:
            primary_causal = [row for row in csv.DictReader(handle) if row["arm"] == "causal_dense_event_jepa"]
        with (self.controls_dir / "predictions.csv").open(newline="") as handle:
            controls_causal = [row for row in csv.DictReader(handle) if row["arm"] == "causal_dense_event_jepa"]
        self.assertEqual(288, len(primary_causal))
        self.assertEqual(primary_causal, controls_causal)
        # Parameter-count pins per arm (total, trainable-after-training).
        for record in self.controls_metrics["records"]:
            expected = EXPECTED_PARAMETER_COUNTS[record["arm"]]
            self.assertEqual(expected, (record["parameter_count"], record["trainable_parameter_count"]), record["arm"])
        # The frequency control fit on the target-position view: 96 training events
        # (train rows), not 96 * W window positions.
        for record in self.controls_metrics["records"]:
            if record["arm"] == "frequency_control":
                self.assertEqual(96, record["control_report"]["training_events"])
                self.assertEqual(0, record["control_report"]["trainable_parameters"])
                self.assertIn("shortcut audit only", record["control_report"]["role"])
        # Non-iterative controls are seed-independent on the pinned data: identical
        # thresholds and test PR-AUC across seeds.
        for arm in ("frequency_control", "pca_control", "dependency_control"):
            records = [r for r in self.controls_metrics["records"] if r["arm"] == arm]
            self.assertEqual(3, len(records))
            self.assertEqual(1, len({r["threshold_selection"]["threshold"] for r in records}), arm)
            self.assertEqual(1, len({r["test"]["pr_auc_average_precision"] for r in records}), arm)
        # Campaign evaluator covers every arm at the frozen calibration budget.
        campaign = self.controls_metrics["campaign_evaluation"]
        self.assertEqual(set(CONTROLS_ARMS), set(campaign["arms"]))
        self.assertEqual("calibration", campaign["budget"]["threshold_source"])
        self.assertEqual(0.05, campaign["budget"]["target_fpr"])
        self.assertTrue(campaign["budget"]["frozen_before_test_evaluation"])
        # HONEST NEGATIVE RESULTS (module docstring item 3), asserted directionally on
        # the pinned fixture: the frequency-triple shortcut and PCA-only control do
        # NOT explain the causal arm's gain, but the capacity-matched supervised
        # comparators DO exceed it — EXP-005's acceptance rule (beat EVERY applicable
        # control) is not met at smoke scale and the negative is retained.
        aggregates = self.controls_metrics["aggregates"]
        mean_pr = {arm: aggregates[arm]["pr_auc_average_precision"]["mean"] for arm in CONTROLS_ARMS}
        causal_mean = mean_pr["causal_dense_event_jepa"]
        self.assertLess(mean_pr["frequency_control"], causal_mean)
        self.assertLess(mean_pr["pca_control"], causal_mean)
        self.assertLess(mean_pr["dependency_control"], causal_mean)
        self.assertGreater(mean_pr["supervised_linear"], causal_mean)
        self.assertGreater(mean_pr["supervised_mlp"], causal_mean)

    def test_control_checkpoints_reload_and_reproduce_scores(self):
        # rivet: verifies REQ-020
        # rivet: verifies REQ-024
        import torch

        device = torch.device("cpu")
        test = self.dataset.splits["test"]
        for record in self.controls_metrics["records"]:
            model, checkpoint = _reload_record_model(self.controls_dir, record)
            self.assertEqual(record["arm"], checkpoint["arm"])
            scores, _ = _predict(model, test, device, self.controls_config["model"]["batch_size"])
            expected, _ = _csv_scores(self.controls_dir, record["arm"], record["seed"], "test")
            self.assertEqual(len(expected), len(scores))
            np.testing.assert_allclose(np.asarray(scores), np.asarray(expected), rtol=0, atol=1e-6,
                                       err_msg=f'{record["arm"]} seed {record["seed"]}')

    def test_latent_collapse_diagnostics_via_existing_tooling(self):
        # rivet: verifies REQ-023
        required = {
            "samples", "latent_dim", "constant_map", "effective_rank", "standard_rank",
            "mean_pairwise_cosine", "dimension_variance_mean", "dimension_variance_min",
            "dimension_zero_variance_fraction", "singular_value_energy", "caution",
        }
        for record in self.controls_metrics["records"]:
            diagnostics = record["representation_diagnostics"]
            if record["arm"] == "causal_dense_event_jepa":
                # Existing tooling (runner._representation_report + controls.
                # representation_diagnostics) already covers the causal arm: no new
                # diagnostics code was needed for this control.
                self.assertIsNotNone(diagnostics)
                self.assertEqual("validation", diagnostics["split"])
                self.assertEqual("latent", diagnostics["objective"])
                for side in ("target", "predictor"):
                    self.assertEqual(required, set(diagnostics[side]) - {"constant_rank_convention"})
                    self.assertFalse(diagnostics[side]["constant_map"])
                    self.assertGreaterEqual(diagnostics[side]["effective_rank"], 1.0)
                    self.assertTrue(np.isfinite(diagnostics[side]["effective_rank"]))
                self.assertTrue(-1.0 <= diagnostics["paired_cosine_mean"] <= 1.0)
            else:
                # Arms without diagnostic_outputs report None — diagnostics exist
                # only where the existing tooling can compute them.
                self.assertIsNone(diagnostics, record["arm"])

    def test_shuffled_context_kill_test(self):
        # rivet: verifies REQ-002
        """Shuffled-context causality kill test, measured honestly.

        Outcome on the pinned fixture (module docstring item 3): the control is
        ACTIVE (shuffled scores differ from clean scores for every seed and shuffle
        seed) and seed 42 degrades on every shuffle seed, but seeds 43/44 are mixed
        and seed 44 IMPROVES — the kill test does NOT uniformly destroy performance
        at smoke scale. Within-window context permutation leaves scores exactly
        unchanged (documented mean-pooling invariance), which is why the operative
        kill test is the cross-row shuffle.
        """
        import torch

        device = torch.device("cpu")
        test = self.dataset.splits["test"]
        window = self.config["data"]["sequence_length"]
        # Fixture mechanics: deterministic, target position and row fields preserved.
        first = shuffled_context_split(test, 123)
        second = shuffled_context_split(test, 123)
        other = shuffled_context_split(test, 7)
        np.testing.assert_array_equal(first.x, second.x)
        self.assertFalse(np.array_equal(first.x, other.x))
        np.testing.assert_array_equal(first.y, test.y)
        np.testing.assert_array_equal(first.row_ids, test.row_ids)
        np.testing.assert_array_equal(first.x[:, -1, :], test.x[:, -1, :])
        self.assertFalse(np.array_equal(first.x[:, :-1, :], test.x[:, :-1, :]))
        np.testing.assert_array_equal(first.metadata["arrival_timestamp"][:, -1], test.metadata["arrival_timestamp"][:, -1])
        with self.assertRaisesRegex(GateError, "dense_event windows"):
            shuffled_context_split(SplitData("bad", test.x[:, 0, :], test.y, test.families, test.sources, test.row_ids, None), 1)
        with self.assertRaisesRegex(GateError, "at least two rows"):
            shuffled_context_split(SplitData("one", test.x[:1], test.y[:1], test.families[:1], test.sources[:1], test.row_ids[:1], None), 1)
        for record in self.primary_metrics["records"]:
            seed = record["seed"]
            threshold = record["threshold_selection"]["threshold"]
            model, _ = _reload_record_model(self.primary_dir, record)
            clean_scores, _ = _predict(model, test, device, self.config["model"]["batch_size"])
            clean = classification_metrics(test.y, clean_scores, threshold)
            # Documented architectural fact: mean-pooled context is invariant to
            # within-window position permutation (exactly zero score change).
            permuted = test.x.copy()
            rng = np.random.default_rng(5)
            for index in range(len(permuted)):
                order = rng.permutation(window - 1)
                permuted[index, :window - 1, :] = permuted[index, :window - 1, :][order]
            within = SplitData("within", permuted, test.y, test.families, test.sources, test.row_ids, test.metadata)
            within_scores, _ = _predict(model, within, device, self.config["model"]["batch_size"])
            self.assertEqual(0.0, float(np.max(np.abs(within_scores - clean_scores))), f"seed {seed}")
            for shuffle_seed in SHUFFLE_SEEDS:
                shuffled = shuffled_context_split(test, shuffle_seed)
                scores, _ = _predict(model, shuffled, device, self.config["model"]["batch_size"])
                # The control is active: the shuffle really changes the scores.
                self.assertGreater(float(np.max(np.abs(scores - clean_scores))), 0.0, f"seed {seed} shuffle {shuffle_seed}")
                metrics = classification_metrics(shuffled.y, scores, threshold)
                self.assertTrue(np.isfinite(metrics["pr_auc_average_precision"]))
                if seed == 42:
                    # Measured on the pinned fixture: seed 42 degrades on every
                    # shuffle seed (seeds 43/44 are mixed — see docstring).
                    self.assertLess(metrics["pr_auc_average_precision"], clean["pr_auc_average_precision"])
                    self.assertLess(metrics["roc_auc"], clean["roc_auc"])

    def test_future_leak_canary(self):
        # rivet: verifies REQ-002
        # rivet: verifies REQ-016
        """Future-leak canary, measured honestly (module docstring item 3).

        The canary MUST FAIL the structural causality check — and it does on every
        seed (future-permutation invariance violation 0.92-1.46 vs the honest model's
        exact 0.0), so the detection surface has potency. The performance surface is
        reported as measured: at config-scale training the canary is NOT detectably
        better than the causal arm (raw test PR-AUC 0.43/0.86/0.56 vs 0.69/0.91/0.92
        for seeds 42/43/44) — a leak that does not help would not be caught by
        performance comparison alone at this scale; the structural check catches it.
        """
        import torch

        device = torch.device("cpu")
        train = self.dataset.splits["train"]
        calibration = self.dataset.splits["calibration"]
        test = self.dataset.splits["test"]
        values = torch.from_numpy(test.x[:8])
        for record in self.primary_metrics["records"]:
            seed = record["seed"]
            honest, _ = _reload_record_model(self.primary_dir, record)
            canary = _train_canary(self.config, train, seed)
            with torch.no_grad():
                honest_base = honest.forward_dense(values)
                canary_base = canary.forward_dense(values)
                permuted = values.clone()
                permuted[:, 2:, :] = values[:, 2:, :].flip(dims=[1])
                honest_perm = honest.forward_dense(permuted)
                canary_perm = canary.forward_dense(permuted)
            # Potency control: the honest trained model passes the invariance check.
            self.assertLessEqual(float((honest_perm[:, :2] - honest_base[:, :2]).abs().max()), 1e-6, f"seed {seed}")
            # The canary MUST FAIL the same check (detection works).
            self.assertGreater(float((canary_perm[:, :2] - canary_base[:, :2]).abs().max()), 0.5, f"seed {seed}")
            # The leak is active in the scored target-position output.
            self.assertGreater(float((canary_base[:, -1] - honest_base[:, -1]).abs().max()), 0.1, f"seed {seed}")
            # Performance surface at the frozen budget (controls-config rule):
            # selection succeeds and metrics are finite; the measured outcome (canary
            # not detectably better at config scale) is documented in the docstring.
            calibration_scores, _ = _predict(canary, calibration, device, self.config["model"]["batch_size"])
            test_scores, _ = _predict(canary, test, device, self.config["model"]["batch_size"])
            selection = select_validation_threshold(
                calibration.y, calibration_scores, 0.05, 0.0, "calibration"
            )
            metrics = classification_metrics(test.y, test_scores, selection["threshold"])
            self.assertTrue(np.isfinite(metrics["pr_auc_average_precision"]))
            self.assertTrue(np.isfinite(metrics["roc_auc"]))

    def test_benign_shift_fixture_reuses_perturb_split(self):
        # rivet: verifies REQ-025
        # rivet: verifies REQ-010
        """Benign-shift fixture reusing shift.perturb_split, measured honestly.

        Measured on the pinned fixture at noise severity 0.5: the frozen-threshold
        benign FPR is insensitive (0.0 clean vs 0.0 perturbed) while the embedding
        drift is measurable (mean L2 ~0.41, mean cosine ~0.75) — reported as measured,
        not tuned. The fixture's perturbation is proven to BE shift.py's
        perturb_split output (direct call comparison), not a reimplementation.
        """
        import torch

        device = torch.device("cpu")
        test = self.dataset.splits["test"]
        train = self.dataset.splits["train"]
        clean, perturbed, report = benign_shift_fixture(test, train, 0.5, 99)
        self.assertEqual("jepa-ids-phasec-benign-shift-fixture-v1", report["format"])
        self.assertEqual("jepa_ids.shift.perturb_split", report["reused_report"])
        self.assertEqual("noise", report["condition"])
        self.assertEqual(0.5, report["severity"])
        self.assertEqual(99, report["seed"])
        # Benign rows only.
        self.assertTrue((clean.y == 0).all())
        self.assertEqual(int((test.y == 0).sum()), report["benign_rows"])
        self.assertEqual(report["benign_rows"], len(clean.y))
        # Reuse proof: the fixture output IS shift.perturb_split's output.
        direct = perturb_split(clean, train, "noise", 0.5, 99)
        np.testing.assert_array_equal(direct.x, perturbed.x)
        # Determinism: same seed identical, different seed different.
        _, perturbed_again, _ = benign_shift_fixture(test, train, 0.5, 99)
        _, perturbed_other, _ = benign_shift_fixture(test, train, 0.5, 100)
        np.testing.assert_array_equal(perturbed.x, perturbed_again.x)
        self.assertFalse(np.array_equal(perturbed.x, perturbed_other.x))
        with self.assertRaisesRegex(GateError, "benign rows"):
            benign_shift_fixture(
                SplitData("all-attack", test.x, np.ones_like(test.y), test.families, test.sources, test.row_ids, None),
                train, 0.5, 99,
            )
        # Measured outcome with the reloaded causal checkpoint at the frozen threshold.
        record = self.primary_metrics["records"][0]
        threshold = record["threshold_selection"]["threshold"]
        model, _ = _reload_record_model(self.primary_dir, record)
        clean_scores, _ = _predict(model, clean, device, self.config["model"]["batch_size"])
        perturbed_scores, _ = _predict(model, perturbed, device, self.config["model"]["batch_size"])
        clean_metrics = classification_metrics(clean.y, clean_scores, threshold)
        perturbed_metrics = classification_metrics(perturbed.y, perturbed_scores, threshold)
        self.assertTrue(np.isfinite(clean_metrics["false_positive_rate"]))
        self.assertTrue(np.isfinite(perturbed_metrics["false_positive_rate"]))
        with torch.no_grad():
            clean_encoding = model.encode(torch.from_numpy(clean.x)).numpy()
            perturbed_encoding = model.encode(torch.from_numpy(perturbed.x)).numpy()
        drift = embedding_drift(clean_encoding, perturbed_encoding)
        self.assertEqual({"mean_cosine", "median_cosine", "min_cosine", "mean_l2", "rows"}, set(drift))
        self.assertEqual(report["benign_rows"], drift["rows"])
        # Representations measurably move under the perturbation.
        self.assertGreater(drift["mean_l2"], 0.0)


if __name__ == "__main__":
    unittest.main()
