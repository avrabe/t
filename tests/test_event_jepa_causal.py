import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_ids.arms import DENSE_EVENT_UNIT_ARMS, EVENT_UNIT_ARMS, SUPPORTED_BASE_ARMS
from jepa_ids.config import load_config, validate_config
from jepa_ids.data import load_dataset, split_manifest
from jepa_ids.errors import GateError
from jepa_ids.evidence import verify_run
from jepa_ids.event import EVENT_METADATA_FIELDS
from jepa_ids.models import (
    build_model,
    load_state_dict_json,
    parameter_count,
    state_dict_json,
    trainable_parameter_count,
)
from jepa_ids.runner import run_training

PHASE_C_CONFIG = ROOT / "configs" / "exp-005" / "causal-dense-event-jepa.json"



class CausalDenseEventJepaFoundationTests(unittest.TestCase):
    def focused_config(self):
        config = load_config(PHASE_C_CONFIG)
        config["seed"] = 7
        config["seeds"] = [7]
        config["data"].update({
            "train_sequences": 48,
            "validation_sequences": 16,
            "calibration_sequences": 16,
            "test_sequences": 16,
        })
        config["model"].update({
            "hidden_dim": 8,
            "latent_dim": 4,
            "pretrain_epochs": 1,
            "detector_epochs": 1,
            "baseline_epochs": 1,
            "batch_size": 8,
        })
        config["controls"]["grouped_folds"] = 0
        validate_config(config)
        return config

    def test_phase_c_config_loads_and_validates(self):
        # rivet: verifies REQ-016
        config = load_config(PHASE_C_CONFIG)
        validate_config(config)
        self.assertEqual("dense_event", config["data"]["unit"])
        self.assertEqual(4, config["data"]["sequence_length"])
        self.assertEqual(8, config["data"]["features"])
        self.assertEqual(42, config["seed"])
        self.assertEqual([42, 43, 44], config["seeds"])
        self.assertEqual(["causal_dense_event_jepa"], config["arms"])
        self.assertIn("causal_dense_event_jepa", SUPPORTED_BASE_ARMS)
        self.assertEqual({"causal_dense_event_jepa"}, DENSE_EVENT_UNIT_ARMS)
        self.assertNotIn("causal_dense_event_jepa", EVENT_UNIT_ARMS)
        self.assertEqual(6, len(EVENT_UNIT_ARMS))
        self.assertEqual("calibration", config["evaluation"]["threshold_source"])
        self.assertEqual(0.05, config["evaluation"]["target_fpr"])
        self.assertEqual(0.05, config["evaluation"]["min_validation_recall"])
        self.assertEqual("smoke", config["data"]["quality_gate"])
        self.assertEqual(0, config["controls"]["grouped_folds"])
        self.assertEqual(6, config["data"]["capture_groups"])
        dataset = load_dataset(config, ROOT)
        expected = {"train": 96, "validation": 32, "calibration": 32, "test": 32}
        self.assertEqual(set(expected), set(dataset.splits))
        manifest = split_manifest(dataset)
        for name, count in expected.items():
            split = dataset.splits[name]
            self.assertEqual((count, 4, 8), split.x.shape)
            self.assertEqual(count, len(split.y))
            self.assertEqual(count, manifest[name]["sequences"])
            self.assertIn("event_metadata", manifest[name])
            self.assertEqual(
                {"context_window": 4, "target_position": "last", "metadata_per_position": True},
                manifest[name]["dense_event"],
            )

    def test_dense_event_shapes_and_per_position_metadata(self):
        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        window = config["data"]["sequence_length"]
        features = config["data"]["features"]
        expected = {"train": 48, "validation": 16, "calibration": 16, "test": 16}
        self.assertEqual(set(expected), set(dataset.splits))
        for name, count in expected.items():
            split = dataset.splits[name]
            self.assertEqual((count, window, features), split.x.shape)
            self.assertEqual(count, len(split.y))
            self.assertEqual(count, len(split.families))
            self.assertEqual(count, len(split.sources))
            self.assertEqual(count, len(split.row_ids))
            self.assertEqual(EVENT_METADATA_FIELDS, set(split.metadata))
            for key in EVENT_METADATA_FIELDS:
                self.assertEqual((count, window), split.metadata[key].shape, key)
            # Row-level labels and families describe the LAST (target) position only.
            self.assertEqual((split.y == 0).tolist(), (split.families == "benign").tolist())
            attack_rows = split.y == 1
            self.assertTrue(attack_rows.any(), name)
            self.assertTrue((~attack_rows).any(), name)
            # Target-position campaign metadata stays consistent with the target label.
            self.assertTrue((split.metadata["campaign_label"][attack_rows, -1] == 1).all(), name)
            self.assertTrue(
                (split.metadata["attack_start_timestamp"][attack_rows, -1]
                 <= split.metadata["arrival_timestamp"][attack_rows, -1]).all(),
                name,
            )
            audit = dataset.audit["event_splits"][name]
            self.assertEqual("dense_event", audit["unit"])
            self.assertEqual(window, audit["context_window"])
            self.assertEqual(count, audit["windows"])
            self.assertEqual("last", audit["target_position"])

    def test_dense_event_generation_is_deterministic(self):
        config = self.focused_config()
        first = load_dataset(config, ROOT)
        second = load_dataset(config, ROOT)
        self.assertEqual(first.data_sha256, second.data_sha256)
        self.assertEqual(split_manifest(first), split_manifest(second))
        for name in first.splits:
            np.testing.assert_array_equal(first.splits[name].x, second.splits[name].x)
            np.testing.assert_array_equal(first.splits[name].y, second.splits[name].y)
            np.testing.assert_array_equal(first.splits[name].row_ids, second.splits[name].row_ids)
            for key in EVENT_METADATA_FIELDS:
                np.testing.assert_array_equal(
                    first.splits[name].metadata[key], second.splits[name].metadata[key]
                )
        other = self.focused_config()
        other["seed"] = 8
        other["seeds"] = [8]
        validate_config(other)
        self.assertNotEqual(first.data_sha256, load_dataset(other, ROOT).data_sha256)

    def test_dense_event_windows_are_past_only_and_splits_are_disjoint(self):
        # rivet: verifies REQ-002
        config = self.focused_config()
        dataset = load_dataset(config, ROOT)
        for name, split in dataset.splits.items():
            arrival = split.metadata["arrival_timestamp"]
            # Context positions never include the future: within a window arrivals are
            # nondecreasing and the target (last position) is the latest event.
            self.assertTrue((np.diff(arrival, axis=1) >= 0).all(), name)
            self.assertTrue((arrival[:, -1] >= arrival[:, :-1].max(axis=1)).all(), name)
            # Windows slide over ONE consecutive event stream (stride 1): adjacent
            # windows share their overlapping positions exactly.
            if len(split.y) > 1:
                np.testing.assert_array_equal(arrival[1:, :-1], arrival[:-1, 1:])
                np.testing.assert_array_equal(split.x[1:, :-1], split.x[:-1, 1:])
            self.assertEqual(split.row_ids.tolist(), sorted(split.row_ids.tolist()))
        names = list(dataset.splits)
        for index, name in enumerate(names):
            for other in names[index + 1:]:
                left = dataset.splits[name]
                right = dataset.splits[other]
                self.assertFalse(set(left.row_ids.tolist()) & set(right.row_ids.tolist()))
                left_arrival = left.metadata["arrival_timestamp"]
                right_arrival = right.metadata["arrival_timestamp"]
                self.assertTrue(
                    left_arrival.max() < right_arrival.min()
                    or right_arrival.max() < left_arrival.min(),
                    f"{name} vs {other}",
                )

    def test_dense_event_invalid_configs_fail_closed(self):
        # rivet: verifies REQ-016
        config = self.focused_config()
        invalid = json.loads(json.dumps(config))
        invalid["data"]["sequence_length"] = 1
        with self.assertRaisesRegex(GateError, "at least 2 for dense_event"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["kind"] = "reference"
        with self.assertRaisesRegex(GateError, "approved synthetic event fixture"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["arms"] = ["temporal_jepa"]
        with self.assertRaisesRegex(GateError, "dense-event-compatible"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["arms"] = ["supervised_linear"]
        with self.assertRaisesRegex(GateError, "dense-event-compatible"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["capture_groups"] = 7
        with self.assertRaisesRegex(GateError, "cannot exceed"):
            validate_config(invalid)
        invalid = json.loads(json.dumps(config))
        invalid["data"]["unit"] = "dense"
        with self.assertRaisesRegex(GateError, "data.unit must be window, event, or dense_event"):
            validate_config(invalid)
        # Regression guard: the Event-P1 contract is untouched — unit=event still
        # forces sequence_length exactly 1 and fails closed on length 2.
        invalid = json.loads(json.dumps(config))
        invalid["data"]["unit"] = "event"
        invalid["data"]["sequence_length"] = 2
        invalid["arms"] = ["supervised_linear"]
        with self.assertRaisesRegex(GateError, "must be 1"):
            validate_config(invalid)
        # Regression guard: unit=window rules are unchanged.
        invalid = json.loads(json.dumps(config))
        invalid["data"]["unit"] = "window"
        invalid["data"]["sequence_length"] = 1
        invalid["arms"] = ["supervised_mlp"]
        with self.assertRaisesRegex(GateError, "at least 2 for window data"):
            validate_config(invalid)
        # Regression guard: existing units keep their manifest shape (no dense_event key).
        event_config = load_config(ROOT / "configs" / "event-controls.json")
        event_manifest = split_manifest(load_dataset(event_config, ROOT))
        for name in event_manifest:
            self.assertNotIn("dense_event", event_manifest[name])
            self.assertIn("event_metadata", event_manifest[name])


class CausalDenseEventJepaModelTests(unittest.TestCase):
    """Phase C model + runner-dispatch slices: the causal_dense_event_jepa contract.

    The runner dispatch slice is implemented (runner.py): the arm trains end-to-end
    through the model's read-only temporal-path aliases, and
    test_causal_model_runner_training_end_to_end pins the operative contract on the
    draft EXP-005 config (it consciously replaces the foundation-era fail-closed pin).
    """

    def build_causal(self, features=8, window=4, hidden=8, latent=4):
        return build_model(
            "causal_dense_event_jepa",
            features,
            window,
            {"hidden_dim": hidden, "latent_dim": latent},
        )

    def build_temporal(self, features=8, window=4, hidden=8, latent=4):
        return build_model(
            "temporal_jepa",
            features,
            window,
            {"hidden_dim": hidden, "latent_dim": latent},
        )

    def test_causal_model_has_distinct_class_and_state_dict_namespace(self):
        # rivet: verifies REQ-020
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        temporal = self.build_temporal()
        self.assertEqual("CausalDenseEventJEPA", type(model).__name__)
        self.assertEqual("TemporalJEPA", type(temporal).__name__)
        self.assertIsNot(type(model), type(temporal))
        causal_keys = set(model.state_dict())
        self.assertTrue(causal_keys)
        # No key collisions with the TemporalJEPA state-dict namespace.
        self.assertEqual(set(), causal_keys & set(temporal.state_dict()))
        # W (the past-context window) comes from data.sequence_length at build time.
        self.assertEqual(4, model.context_window)
        self.assertEqual(8, model.feature_count)
        # Learned values are nn.Parameters, never buffers.
        self.assertEqual([], list(model.buffers()))
        named = dict(model.named_parameters())
        self.assertIsInstance(named["null_context_logit"], torch.nn.Parameter)
        for key in (
            "context_encoder.0.weight",
            "target_context_encoder.0.weight",
            "latent_predictor.0.weight",
            "score_detector.weight",
            "null_context_logit",
        ):
            self.assertIn(key, named)
        # The model consumes values only; event metadata is never required.
        self.assertFalse(model.requires_event_metadata)

    def test_causal_model_scores_every_position_with_documented_null_prior(self):
        # rivet: verifies REQ-002
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(5, 4, 8)
        with torch.no_grad():
            dense = model.forward_dense(values)
            row_logits = model(values)
        # DENSE per-position outputs: one logit for EVERY position in the window.
        self.assertEqual((5, 4), tuple(dense.shape))
        self.assertTrue(torch.isfinite(dense).all())
        # forward returns one logit per row: the target (last) position score.
        self.assertEqual((5,), tuple(row_logits.shape))
        np.testing.assert_allclose(row_logits.numpy(), dense[:, -1].numpy(), rtol=0, atol=1e-6)
        # Null/prior policy: position 0 has no in-window past context and receives the
        # learned prior logit (initialized to 0.0, i.e. a sigmoid prior of 0.5) — never
        # future data.
        self.assertEqual(0.0, float(model.null_context_logit.detach()))
        self.assertEqual(0.5, float(torch.sigmoid(model.null_context_logit.detach())))
        np.testing.assert_allclose(dense[:, 0].numpy(), np.zeros(5), rtol=0, atol=1e-6)

    def test_causal_model_scores_are_invariant_to_future_positions(self):
        # rivet: verifies REQ-002
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(6, 4, 8)
        with torch.no_grad():
            baseline = model.forward_dense(values)
            for position in range(4):
                permuted = values.clone()
                if position + 1 < 4:
                    permuted[:, position + 1:, :] = values[:, position + 1:, :].flip(dims=[1])
                scores = model.forward_dense(permuted)
                # Positions <= t never see positions > t: no future leakage.
                np.testing.assert_allclose(
                    scores[:, :position + 1].numpy(),
                    baseline[:, :position + 1].numpy(),
                    rtol=0,
                    atol=1e-5,
                    err_msg=f"score at position {position} changed when future positions were permuted",
                )
            # Negative controls: the past context and the scored event's own features DO
            # influence its score (a constant model would vacuously pass the invariance
            # above), while later positions still cannot move earlier scores.
            shifted = values.clone()
            shifted[:, 0, :] += 5.0
            self.assertFalse(torch.allclose(model.forward_dense(shifted)[:, -1], baseline[:, -1]))
            own = values.clone()
            own[:, 2, :] += 5.0
            scores = model.forward_dense(own)
            self.assertFalse(torch.allclose(scores[:, 2], baseline[:, 2]))
            np.testing.assert_allclose(scores[:, 1].numpy(), baseline[:, 1].numpy(), rtol=0, atol=1e-5)

    def test_causal_model_pretext_loss_is_stop_gradient_latent_prediction(self):
        # rivet: verifies REQ-020
        # rivet: verifies REQ-016
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(7, 4, 8)
        loss = model.pretext_loss(values, "latent")
        self.assertEqual((), tuple(loss.shape))
        self.assertTrue(torch.isfinite(loss.detach()))
        loss.backward()
        # Gradients flow to the context encoder and the predictor only.
        for parameter in model.context_encoder.parameters():
            self.assertIsNotNone(parameter.grad)
        for parameter in model.latent_predictor.parameters():
            self.assertIsNotNone(parameter.grad)
        # Stop-gradient target encoder (DD-001): frozen and gradient-free.
        for parameter in model.target_context_encoder.parameters():
            self.assertIsNone(parameter.grad)
            self.assertFalse(parameter.requires_grad)
        # DD-001: reconstruction-style objectives fail closed.
        for objective in ("value", "hybrid", "supervised_bce"):
            with self.assertRaisesRegex(GateError, "latent objective"):
                model.pretext_loss(values, objective)
            with self.assertRaisesRegex(GateError, "latent objective"):
                model.diagnostic_outputs(values, objective)
        # Temporal-path interface shapes (the runner dispatch slice may reuse
        # _train_temporal_jepa via the encoder/predictor/detector aliases).
        with torch.no_grad():
            encoded = model.encode(values)
            self.assertEqual((7, 4), tuple(encoded.shape))
            self.assertEqual((7,), tuple(model.detector(encoded).squeeze(-1).shape))
            target, predicted = model.diagnostic_outputs(values, "latent")
            self.assertEqual((7, 4), tuple(target.shape))
            self.assertEqual((7, 4), tuple(predicted.shape))
        # Momentum target-encoder update moves target weights toward the encoder.
        before = [parameter.detach().clone() for parameter in model.target_context_encoder.parameters()]
        source = [parameter.detach().clone() for parameter in model.context_encoder.parameters()]
        model.update_target_encoder(momentum=0.5)
        for old, new, src in zip(before, model.target_context_encoder.parameters(), source):
            np.testing.assert_allclose(new.detach().numpy(), (0.5 * old + 0.5 * src).numpy(), rtol=1e-5, atol=1e-6)

    def test_causal_model_checkpoint_roundtrip_and_cross_load_fail_closed(self):
        # rivet: verifies REQ-020
        # rivet: verifies REQ-016
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(3, 4, 8)
        with torch.no_grad():
            expected = model(values).numpy()
        state = state_dict_json(model)
        self.assertIn("null_context_logit", state)
        restored = self.build_causal()
        load_state_dict_json(restored, state)
        with torch.no_grad():
            np.testing.assert_allclose(restored(values).numpy(), expected, rtol=0, atol=1e-6)
        # Total vs trainable parameters: the stop-gradient target encoder is frozen.
        total = parameter_count(model)
        trainable = trainable_parameter_count(model)
        self.assertGreater(total, trainable)
        frozen = sum(parameter.numel() for parameter in model.target_context_encoder.parameters())
        self.assertEqual(total - frozen, trainable)
        # Distinct namespace: TemporalJEPA checkpoints do not load into this model and
        # vice versa (legacy reload contracts stay intact on both sides).
        temporal = self.build_temporal()
        with self.assertRaisesRegex(GateError, "state keys do not match"):
            load_state_dict_json(model, state_dict_json(temporal))
        with self.assertRaisesRegex(GateError, "state keys do not match"):
            load_state_dict_json(temporal, state)

    def test_causal_model_rejects_invalid_inputs_and_metadata(self):
        # rivet: verifies REQ-016
        import torch
        torch.manual_seed(0)
        model = self.build_causal()
        values = torch.randn(2, 4, 8)
        metadata = {"campaign_label": np.zeros(2, dtype=np.int64)}
        # Evaluation-only metadata must never reach the model (inference-safe allowlist
        # is empty: values only).
        with self.assertRaisesRegex(GateError, "must never be passed"):
            model(values, metadata)
        with self.assertRaisesRegex(GateError, "must never be passed"):
            model.forward_dense(values, metadata)
        with self.assertRaisesRegex(GateError, "context window"):
            model(torch.randn(2, 3, 8))
        with self.assertRaisesRegex(GateError, "context window"):
            model.pretext_loss(torch.randn(2, 5, 8), "latent")
        with self.assertRaisesRegex(GateError, "feature count"):
            model(torch.randn(2, 4, 6))
        with self.assertRaisesRegex(GateError, "shape"):
            model(torch.randn(2, 8))
        with self.assertRaisesRegex(GateError, "shape"):
            model(np.zeros((2, 4, 8), dtype=np.float32))

    def test_causal_model_runner_training_end_to_end(self):
        # rivet: verifies REQ-020
        # rivet: verifies REQ-002
        """Runner dispatch slice: the arm trains end-to-end on CPU.

        Consciously replaces the foundation-era pin that asserted "Unsupported
        training arm" (the dispatch branch now exists). Runs the draft EXP-005 config
        itself — a shrunk 1-epoch variant cannot satisfy the config's
        min_validation_recall 0.05 floor, so shrinking epochs would tune the test
        rather than exercise the real training path. Asserts the operative contract:
        latent objective, calibration-only threshold selection (REQ-002: the final
        test split never tunes the threshold), target-position metadata views in
        predictions.csv, event metrics recomputed from those views, a verify_run
        PASS, and a checkpoint that reloads and reproduces the saved scores
        (REQ-020). The conscious dense-training limitations are asserted as recorded
        facts, not silent behavior.
        """
        import torch
        config = load_config(PHASE_C_CONFIG)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            manifest = run_training(config, ROOT, output, device_override="cpu")
            self.assertEqual("jepa-ids-run-manifest-v1", manifest["format"])
            self.assertTrue(manifest["run_id"])
            self.assertEqual("cpu", manifest["hardware"]["device"])
            self.assertFalse(manifest["hardware"]["mps_tested"])
            dataset = load_dataset(config, ROOT)
            self.assertEqual(dataset.data_sha256, manifest["data_sha256"])

            verification = verify_run(output)
            self.assertEqual("PASS", verification["result"])
            self.assertEqual(manifest["run_id"], verification["run_id"])
            self.assertEqual(len(config["seeds"]), verification["records_checked"])

            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(len(config["seeds"]), len(metrics["records"]))
            for record in metrics["records"]:
                self.assertEqual("causal_dense_event_jepa", record["arm"])
                self.assertEqual("causal_dense_event_jepa", record["base_arm"])
                self.assertEqual("latent", record["objective"])
                self.assertEqual("latent", record["losses"]["pretrain"]["objective"])
                # The reused detector stage, recorded consciously.
                self.assertEqual(
                    "supervised_bce_on_frozen_latent", record["losses"]["detector"]["objective"]
                )
                # REQ-002: the threshold is selected on the calibration split only.
                self.assertEqual("calibration", record["threshold_selection"]["selection_split"])
                self.assertEqual({"validation", "calibration", "test"}, set(record["event_metrics"]))
                # Conscious dense-training limitations, recorded in the run record by
                # the dispatch slice (runner.py) — asserted here so they cannot go silent.
                note = record["losses"]["dense_event_training"]
                self.assertIn("target (last) position", note["detector_scope"])
                self.assertIn("null_context_logit", note)
                # Frozen target encoder plus frozen encoder/predictor after training:
                # trainable < total (REQ-020 parameter semantics).
                self.assertLess(record["trainable_parameter_count"], record["parameter_count"])

            with (output / "predictions.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertTrue(EVENT_METADATA_FIELDS.issubset(set(reader.fieldnames)))
                rows = list(reader)
            per_seed = sum(
                len(dataset.splits[name].y) for name in ("validation", "calibration", "test")
            )
            self.assertEqual(per_seed * len(config["seeds"]), len(rows))
            float_fields = {"arrival_timestamp", "attack_start_timestamp"}
            for row in rows:
                self.assertIn(row["split"], {"validation", "calibration", "test"})
                for key in EVENT_METADATA_FIELDS:
                    # Scalar cells only: a raw 2D per-position cell would not parse.
                    float(row[key]) if key in float_fields else int(row[key])
                # Target-position view: each CSV metadata cell equals the target
                # (last) position of the row's window, consistent with the row label.
                split = dataset.splits[row["split"]]
                index = int(np.flatnonzero(split.row_ids == int(row["row_id"]))[0])
                self.assertEqual(int(row["label"]), int(split.y[index]))
                for key in EVENT_METADATA_FIELDS:
                    expected = float(np.asarray(split.metadata[key])[index, -1])
                    actual = float(row[key]) if key in float_fields else int(row[key])
                    if key in float_fields:
                        self.assertAlmostEqual(expected, float(actual), places=9, msg=key)
                    else:
                        self.assertEqual(int(expected), int(actual), key)

            # Checkpoint reload (REQ-020): the saved state reproduces the saved scores.
            record = metrics["records"][0]
            checkpoint = json.loads((output / record["checkpoint"]["path"]).read_text())
            self.assertEqual("latent", checkpoint["objective"])
            self.assertIn("null_context_logit", checkpoint["state_dict"])
            model = build_model(
                record["arm"],
                len(checkpoint["feature_names"]),
                checkpoint["data_config"]["sequence_length"],
                checkpoint["model_config"],
                checkpoint["data_config"]["event"],
            )
            load_state_dict_json(model, checkpoint["state_dict"])
            test = dataset.splits["test"]
            model.eval()
            scores = []
            with torch.no_grad():
                for start in range(0, len(test.y), config["model"]["batch_size"]):
                    batch = torch.from_numpy(test.x[start:start + config["model"]["batch_size"]])
                    scores.extend(torch.sigmoid(model(batch)).numpy().tolist())
            csv_scores = [
                float(row["score"])
                for row in rows
                if row["seed"] == str(record["seed"]) and row["split"] == "test"
            ]
            np.testing.assert_allclose(np.asarray(scores), np.asarray(csv_scores), rtol=0, atol=1e-6)
            # Conscious caveat (b), pinned: null_context_logit is not part of
            # model.detector.parameters(), so the reused detector stage never optimizes
            # it and it stays at its initialized prior. A future dense-aware slice must
            # update this assertion consciously.
            self.assertEqual(
                0.0, float(checkpoint["state_dict"]["null_context_logit"]["values"][0])
            )
            # Conscious caveat (a) counter-check: the detector stage DID train
            # score_detector on target-position errors — the weights moved from init.
            torch.manual_seed(record["seed"])
            fresh = build_model(
                record["arm"],
                len(checkpoint["feature_names"]),
                checkpoint["data_config"]["sequence_length"],
                checkpoint["model_config"],
                checkpoint["data_config"]["event"],
            )
            saved = checkpoint["state_dict"]["score_detector.weight"]
            trained_weight = np.asarray(saved["values"]).reshape(saved["shape"])
            fresh_weight = fresh.state_dict()["score_detector.weight"].detach().numpy()
            self.assertFalse(np.allclose(trained_weight, fresh_weight))


if __name__ == "__main__":
    unittest.main()
