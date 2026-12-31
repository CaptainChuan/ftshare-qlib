"""Offline research-flow contract tests; no network, Qlib, LightGBM, or LLM."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ftshare_qlib.expansion import research_flow as research_flow_module
from ftshare_qlib.expansion.research_flow import (  # noqa: E402
    RESEARCH_FLOW_SCHEMA_VERSION,
    STAGES,
    STAGE_FILENAMES,
    create_specification,
    create_synthesis,
    run_candidate,
)


TAIL = ["2026-12-24", "2026-12-25", "2026-12-28", "2026-12-29", "2026-12-30"]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ResearchFlowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        self.feature_file = self.dataset / "day_features.json"
        self.feature_file.write_text(json.dumps({"rows": [{"instrument": "510300.SH", "ret_1": 0.01}]}), encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def config(self, kind="day"):
        features = {
            "day": ["ret_1", "log_amount"],
            "minute": ["minute_realized_vol", "bar_amount_cv"],
            "day_minute": ["ret_1", "minute_realized_vol"],
        }[kind]
        return {
            "schema_version": RESEARCH_FLOW_SCHEMA_VERSION,
            "universe": ["510300.SH", "159915.SZ"],
            "start_date": "20260101",
            "end_date": "20261230",
            "minute": {"start": "20261101", "end": "20261230"},
            "research": {"train_end": "20261030", "validation_end": "20261130", "test_end": "20261230", "label_horizon": 5},
            "seed": 20261230,
            "rebalance": "daily",
            "top_k": 5,
            "commission": 0.0002,
            "slippage_bps": 2,
            "orders_enabled": False,
            "external_publish_enabled": False,
            "dataset_dir": str(self.dataset),
            "feature_files": {"features": str(self.feature_file)},
            "source_as_of": "20261230",
            "candidates": [{"candidate_id": f"{kind}_local", "kind": kind, "model": "lightgbm", "features": features}],
        }

    def result(self, candidate, artifact_dir: Path):
        rows = 120
        coverage = {"day_only": 0, "minute_only": 0, "day_minute": 0}
        coverage[{"day": "day_only", "minute": "minute_only", "day_minute": "day_minute"}[candidate["kind"]]] = rows
        return {
            "rows": rows,
            "feature_columns": list(candidate["feature_columns"]),
            "train_range": {"start": "2026-01-02", "end": "2026-10-30"},
            "validation_range": {"start": "2026-11-02", "end": "2026-11-30"},
            "test_range": {"start": "2026-12-01", "end": "2026-12-30"},
            "label_tail_report": [{"date": day, "instrument_rows": 2, "non_null_labels": 0} for day in TAIL],
            "metrics": {"train_rows": 80, "validation_rows": 20, "test_rows": 20, "feature_null_rate": 0.0},
            "coverage_report": coverage,
        }

    def callback(self, specification, candidate, artifact_dir, mutate=None):
        result = self.result(candidate, artifact_dir)
        if mutate:
            mutate(result)
        artifact = artifact_dir / "implementation_evidence.json"
        artifact.write_text(json.dumps({key: value for key, value in result.items() if key != "coverage_report"}, sort_keys=True), encoding="utf-8")
        result["artifacts"] = [{"path": str(artifact), "role": "model_data_diagnostics", "sha256": file_hash(artifact)}]
        return result

    def test_all_three_candidate_kinds_complete_real_five_stage_flow(self):
        for kind in ("day", "minute", "day_minute"):
            with self.subTest(kind=kind):
                out = self.root / f"run_{kind}"
                spec = create_specification(self.config(kind), out, today="20261231")
                calls = []

                def implementation(specification, candidate, artifact_dir):
                    calls.append((specification["source_hash"], candidate["candidate_id"]))
                    self.assertEqual(specification["split"], candidate["split"])
                    return self.callback(specification, candidate, artifact_dir)

                report = run_candidate(spec, f"{kind}_local", implementation, out)
                self.assertTrue(report["pass"])
                self.assertEqual(calls, [(spec.source_hash, f"{kind}_local")])
                self.assertEqual([entry["stage"] for entry in report["stages"]], list(STAGES))
                self.assertTrue(all(entry["completed"] for entry in report["stages"]))
                self.assertFalse(report["auto_selected"])
                self.assertNotIn("selected_candidate", report)
                self.assertEqual(report["diagnostics"]["data_diagnostics"]["rows"], 120)
                self.assertEqual(report["diagnostics"]["shared_split"]["label_column"], "return_5")
                for stage in STAGES:
                    path = out / STAGE_FILENAMES[stage]
                    self.assertTrue(path.is_file())
                    content = json.loads(path.read_text(encoding="utf-8"))
                    self.assertTrue(content["completed"])
                    self.assertEqual(content["source_hash"], spec.source_hash)
                    self.assertEqual(report["files"][stage]["sha256"], file_hash(path))
                    self.assertTrue(content["evidence"] if stage != "Analysis" else content["new_evidence"])
                self.assertFalse((out / "failure.json").exists())

    def test_synthesis_uses_only_existing_candidates_and_shared_split(self):
        config = self.config("day")
        second = copy.deepcopy(config["candidates"][0])
        second["candidate_id"] = "second_linear"
        second["model"] = "linear"
        config["candidates"].append(second)
        spec = create_specification(config, self.root / "spec", today="20261231")
        synthesis = create_synthesis(spec)
        self.assertEqual(synthesis["candidate_count"], 2)
        self.assertEqual({row["candidate_id"] for row in synthesis["candidate_plans"]}, {"day_local", "second_linear"})
        self.assertTrue(all(row["split"] == spec.split for row in synthesis["candidate_plans"]))
        self.assertTrue(all(row["selection_status"] == "declared_existing_candidate_only" for row in synthesis["candidate_plans"]))

    def test_config_rejects_live_orders_and_external_publish(self):
        for flag in ("orders_enabled", "external_publish_enabled"):
            with self.subTest(flag=flag):
                config = self.config()
                config[flag] = True
                with self.assertRaisesRegex(ValueError, flag):
                    create_specification(config, today="20261231")

    def test_config_rejects_future_and_inverted_ranges(self):
        config = self.config()
        config["end_date"] = config["research"]["test_end"] = "20270101"
        with self.assertRaisesRegex(ValueError, "Future"):
            create_specification(config, today="20261231")
        config = self.config()
        config["start_date"] = "20261231"
        with self.assertRaisesRegex(ValueError, "start_date"):
            create_specification(config, today="20261231")

    def test_config_rejects_bad_split_and_missing_minute_range(self):
        config = self.config()
        config["research"]["train_end"] = "20261201"
        with self.assertRaisesRegex(ValueError, "split"):
            create_specification(config, today="20261231")
        config = self.config("minute")
        config["minute"] = {}
        with self.assertRaisesRegex(ValueError, "minute.start/end"):
            create_specification(config, today="20261231")

    def test_config_rejects_missing_or_nonpositive_label(self):
        for value in (0, -2, None):
            with self.subTest(horizon=value):
                config = self.config()
                config["research"]["label_horizon"] = value
                with self.assertRaisesRegex(ValueError, "label_horizon"):
                    create_specification(config, today="20261231")
        config = self.config()
        config["label_column"] = ""
        with self.assertRaisesRegex(ValueError, "label_column"):
            create_specification(config, today="20261231")

    def test_config_rejects_disallowed_models_features_l2_and_stale_declarations(self):
        for model in ("RD-Agent", "AlphaLab", "GRU", "unknown_remote_model"):
            with self.subTest(model=model):
                config = self.config()
                config["candidates"][0]["model"] = model
                with self.assertRaisesRegex(ValueError, "allowlist"):
                    create_specification(config, today="20261231")
        for feature in ("l2_bid_price", "ask_vol_1", "trade_count", "ex_adj_factor", "adjustment_factor", "mystery_feature"):
            with self.subTest(feature=feature):
                config = self.config()
                config["candidates"][0]["features"] = [feature]
                with self.assertRaises(ValueError):
                    create_specification(config, today="20261231")
        config = self.config()
        config["schema"] = {"l2_fields": ["bid_price_1"]}
        with self.assertRaisesRegex(ValueError, "L2"):
            create_specification(config, today="20261231")

    def test_specification_redacts_secrets_and_hashes_real_sources(self):
        config = self.config()
        config["api_key"] = "super-secret-token"
        config["nested"] = {"authorization": "Bearer super-secret-token"}
        out = self.root / "redacted"
        spec = create_specification(config, out, today="20261231")
        text = (out / STAGE_FILENAMES["Specification"]).read_text(encoding="utf-8")
        self.assertNotIn("super-secret-token", text)
        self.assertNotIn("Bearer", text)
        self.assertIn("[REDACTED]", text)
        self.assertEqual(spec["source"]["feature_files"][0]["sha256"], file_hash(self.feature_file))
        self.assertEqual(spec["restoredFrames"], {"status": "not_used", "count": 0, "frames": [], "reason": "Only declared source files are used; no hidden downstream or restored frames are injected."})
        self.assertEqual(spec["provenance"]["module"]["sha256"], file_hash(Path(research_flow_module.__file__).resolve()))

    def test_missing_label_tail_fails_and_persists_no_analysis(self):
        spec = create_specification(self.config(), self.root / "missing_label", today="20261231")
        report = run_candidate(spec, "day_local", lambda specification, candidate, artifact_dir: self.callback(specification, candidate, artifact_dir, lambda result: result.pop("label_tail_report")), self.root / "missing_label")
        self.assertFalse(report["pass"])
        self.assertFalse(report["analysis_performed"])
        self.assertEqual(report["failure_reasons"][0]["code"], "missing_label_tail_report")
        self.assertTrue((self.root / "missing_label/failure.json").is_file())
        self.assertFalse((self.root / "missing_label/05_analysis.json").exists())
        self.assertEqual(json.loads((self.root / "missing_label/04_validation.json").read_text(encoding="utf-8"))["state"], "failed")

    def test_non_null_or_short_label_tail_fails(self):
        def corrupt(result):
            result["label_tail_report"][-1]["non_null_labels"] = 1
        spec = create_specification(self.config(), self.root / "bad_tail", today="20261231")
        report = run_candidate(spec, "day_local", lambda specification, candidate, artifact_dir: self.callback(specification, candidate, artifact_dir, corrupt), self.root / "bad_tail")
        self.assertEqual(report["failure_reasons"][0]["code"], "non_null_label_tail")

    def test_callback_exception_is_saved_and_redacted(self):
        config = self.config()
        config["api_key"] = "do-not-leak-this"
        spec = create_specification(config, self.root / "callback_failure", today="20261231")
        calls = []

        def broken(specification, candidate, artifact_dir):
            calls.append(True)
            raise RuntimeError("training failed with do-not-leak-this")

        report = run_candidate(spec, "day_local", broken, self.root / "callback_failure")
        self.assertEqual(calls, [True])
        self.assertEqual(report["failure_reasons"][0]["code"], "implementation_callback_failed")
        saved = (self.root / "callback_failure/failure.json").read_text(encoding="utf-8")
        self.assertIn("training failed", saved)
        self.assertNotIn("do-not-leak-this", saved)
        self.assertEqual(json.loads((self.root / "callback_failure/03_implementation.json").read_text(encoding="utf-8"))["callback"]["invoked"], True)

    def test_zero_rows_or_file_existence_is_not_a_pass(self):
        spec = create_specification(self.config(), self.root / "zero_rows", today="20261231")
        report = run_candidate(spec, "day_local", lambda specification, candidate, artifact_dir: self.callback(specification, candidate, artifact_dir, lambda result: result.update(rows=0)), self.root / "zero_rows")
        self.assertFalse(report["pass"])
        self.assertEqual(report["failure_reasons"][0]["code"], "rows_positive")

        def file_only(specification, candidate, artifact_dir):
            path = artifact_dir / "exists.txt"
            path.write_text("file existence is not evidence", encoding="utf-8")
            return {"status": "success", "exit_code": 0, "artifacts": [str(path)]}

        report = run_candidate(spec, "day_local", file_only, self.root / "file_only")
        self.assertFalse(report["pass"])
        self.assertTrue((self.root / "file_only/failure.json").exists())

    def test_missing_artifact_and_wrong_hash_fail_implementation(self):
        spec = create_specification(self.config(), self.root / "artifact_fail", today="20261231")

        def no_artifact(specification, candidate, artifact_dir):
            result = self.result(candidate, artifact_dir)
            return result

        report = run_candidate(spec, "day_local", no_artifact, self.root / "no_artifact")
        self.assertEqual(report["failure_reasons"][0]["code"], "missing_artifacts")

        def wrong_hash(specification, candidate, artifact_dir):
            result = self.callback(specification, candidate, artifact_dir)
            result["artifacts"][0]["sha256"] = "0" * 64
            return result

        report = run_candidate(spec, "day_local", wrong_hash, self.root / "wrong_hash")
        self.assertEqual(report["failure_reasons"][0]["code"], "artifact_hash_mismatch")
        self.assertFalse((self.root / "wrong_hash/04_validation.json").exists())

    def test_json_artifact_content_disagreement_fails_even_with_valid_hash(self):
        def inconsistent(specification, candidate, artifact_dir):
            result = self.result(candidate, artifact_dir)
            path = artifact_dir / "evidence.json"
            # Artifact has its own real, correctly declared hash but false content.
            path.write_text(json.dumps({"rows": 999, "feature_columns": ["ret_1"], "metrics": {"rows": 999}}), encoding="utf-8")
            result["artifacts"] = [{"path": str(path), "sha256": file_hash(path)}]
            return result

        spec = create_specification(self.config(), self.root / "content_tamper", today="20261231")
        report = run_candidate(spec, "day_local", inconsistent, self.root / "content_tamper")
        self.assertEqual(report["failure_reasons"][0]["code"], "artifact_content_mismatch")
        self.assertIn("rows", report["failure_reason"])

    def test_source_or_specification_content_tampering_is_rejected(self):
        spec = create_specification(self.config(), self.root / "source_tamper", today="20261231")
        self.feature_file.write_text('{"rows": [{"instrument": "510300.SH", "ret_1": 0.99}]}', encoding="utf-8")
        calls = []
        report = run_candidate(spec, "day_local", lambda *args: calls.append(args), self.root / "source_tamper_run")
        self.assertFalse(report["pass"])
        self.assertEqual(calls, [])
        self.assertIn("differs", report["failure_reason"])

        out = self.root / "spec_tamper"
        create_specification(self.config(), out, today="20261231")
        path = out / STAGE_FILENAMES["Specification"]
        content = json.loads(path.read_text(encoding="utf-8"))
        content["candidates"][0]["model"] = "linear"
        path.write_text(json.dumps(content), encoding="utf-8")
        report = run_candidate(path, "day_local", lambda *args: calls.append(args), out)
        self.assertFalse(report["pass"])
        self.assertIn("source_hash mismatch", report["failure_reason"])

    def test_unknown_candidate_and_non_diagnostic_metrics_are_rejected(self):
        spec = create_specification(self.config(), self.root / "unknown", today="20261231")
        calls = []
        report = run_candidate(spec, "not_declared", lambda *args: calls.append(args), self.root / "unknown_run")
        self.assertEqual(report["failure_reasons"][0]["code"], "unknown_candidate")
        self.assertEqual(calls, [])

        report = run_candidate(spec, "day_local", lambda specification, candidate, artifact_dir: self.callback(specification, candidate, artifact_dir, lambda result: result["metrics"].update(guaranteed_return=9.9)), self.root / "bad_metric")
        self.assertEqual(report["failure_reasons"][0]["code"], "non_diagnostic_metric")
        self.assertFalse(report["analysis_performed"])

    def test_filesystem_locations_are_not_feature_declarations(self):
        directory = self.dataset / "tmpml26yct0"
        directory.mkdir()
        path = directory / "day_features.json"
        path.write_text(self.feature_file.read_text(encoding="utf-8"), encoding="utf-8")
        config = self.config()
        config["feature_files"] = {"features": str(path)}
        spec = create_specification(config, self.root / "unrelated_directory_name", today="20261231")
        self.assertTrue(spec.report["source"]["feature_files"][0]["path"].endswith("day_features.json"))
        for forbidden in ("l2", "order_book"):
            with self.subTest(forbidden=forbidden):
                config["candidates"][0]["features"] = [forbidden]
                with self.assertRaises(ValueError):
                    create_specification(config, self.root / f"real_{forbidden}_rejected", today="20261231")


if __name__ == "__main__":
    unittest.main()
