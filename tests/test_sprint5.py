"""Failure records, one-parameter isolation, and small-sample conclusions."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from investigation import (
    ASSOCIATED,
    INCONCLUSIVE,
    NOT_REPRODUCED,
    REPRODUCED,
    apply_parameter,
    base_profile,
    changed_keys,
    compare_conditions,
    episode_kind,
    failure_view,
    isolation_command,
    isolation_profiles,
    load_investigation,
    load_report,
    manifest_for_report,
    save_investigation,
)
from replay import build_manifest, compare_reports

ROOT = Path(__file__).resolve().parents[1]
PANDA_REPORT = ROOT / "reports" / "check_panda_reach_safety.json"


def _episode(seed: int, outcome: str) -> dict:
    task = outcome in {"success", "safety_only"}
    safety = outcome in {"safety_only", "both"}
    return {
        "episode": seed,
        "seed": seed,
        "outcome": outcome,
        "failed": safety,
        "task_success": task,
        "safety_failure": safety,
        "kp": 40.0,
        "kd": 3.0,
        "sensor_noise_level": 0.0,
        "friction": 1.0,
        "min_z": 0.2,
        "final_z": 0.2,
        "saturation_frac": 0.0,
        "max_abs_roll": 0.0,
        "max_abs_pitch": 0.0,
        "contact_slip_m": 0.0,
        "performance_metrics": {"ee_target_distance": 0.1},
    }


class ManifestTests(unittest.TestCase):
    def test_manifest_records_reset_and_solver(self) -> None:
        model = ROOT / "models" / "simple_arm.urdf"
        report = {
            "robot_model": str(model),
            "controller": "pd",
            "controller_version": "pd-1",
            "kp": 40.0,
            "kd": 3.0,
            "seed": 42,
            "scenario": "slip_only",
            "sensor_noise_level": 0.0,
            "mission": "hold",
            "n_episodes": 1,
            "simulator": "MuJoCo 4.0.1",
            "friction_configuration": {"nominal": True},
            "external_force_configuration": {"range": [0.0, 0.0]},
            "episodes": [],
        }
        manifest = manifest_for_report(report)
        self.assertTrue(manifest["model_sha256"])
        self.assertIn("simple_arm.urdf", manifest["asset_hashes"])
        self.assertEqual(manifest["asset_hashes"]["simple_arm.urdf"], manifest["model_sha256"])
        self.assertEqual(manifest["controller"], "pd")
        self.assertEqual(manifest["controller_version"], "pd-1")
        self.assertEqual(manifest["controller_configuration"]["kp"], 40.0)
        self.assertEqual(manifest["seed"], 42)
        self.assertIsInstance(manifest["timestep"], float)
        self.assertTrue(manifest["solver"])
        self.assertEqual(manifest["reproduction"], "reset")
        self.assertFalse(manifest["exact_continuation"])
        self.assertFalse(manifest["initial_state"]["captured"])
        self.assertIsNone(manifest["initial_state"]["qpos"])
        self.assertIsNone(manifest["initial_state"]["qvel"])

    def test_missing_model_does_not_claim_continuation(self) -> None:
        manifest = build_manifest(
            {"config": {"model": "missing.xml", "controller": "pd"}},
            {"episodes": [], "simulator": "MuJoCo 4.0.1"},
        )
        self.assertFalse(manifest["exact_continuation"])
        self.assertEqual(manifest["reproduction"], "reset")
        self.assertIsNone(manifest["model_sha256"])
        self.assertIsNone(manifest["timestep"])


class IsolationTests(unittest.TestCase):
    def test_only_the_selected_parameter_changes(self) -> None:
        profile = {
            "kp": 40.0,
            "kd": 3.0,
            "sensor_noise_level": 0.0,
            "task": "reach",
            "target_xyz": [0.8, 0.5, 0.5],
        }
        modified = apply_parameter(profile, "sensor_noise_level", 0.02)
        self.assertEqual(changed_keys(profile, modified), ["sensor_noise_level"])
        self.assertEqual(modified["kp"], 40.0)
        self.assertEqual(modified["kd"], 3.0)
        self.assertEqual(modified["target_xyz"], [0.8, 0.5, 0.5])

    def test_unknown_parameter_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            apply_parameter({"kp": 40.0}, "lateral_force", 10.0)

    def test_outcomes_stay_separate(self) -> None:
        rows = [
            _episode(1, "task_only"),
            _episode(2, "safety_only"),
            _episode(3, "both"),
            _episode(4, "success"),
            _episode(5, "success"),
        ]
        self.assertEqual(episode_kind(rows[0]), "task_only")
        self.assertEqual(episode_kind(rows[1]), "safety_only")
        self.assertEqual(episode_kind(rows[2]), "both")
        result = compare_conditions(rows, rows)
        self.assertEqual(result["rates"]["task"]["original_count"], 2)
        self.assertEqual(result["rates"]["safety"]["original_count"], 2)
        self.assertEqual(result["rates"]["success"]["original_count"], 2)
        self.assertEqual(result["observation"], REPRODUCED)
        self.assertEqual(result["conclusion"], REPRODUCED)
        self.assertFalse(result["proven_root_cause"])

    def test_one_pair_is_inconclusive(self) -> None:
        row = _episode(1, "task_only")
        result = compare_conditions([row], [row])
        self.assertEqual(result["n_pairs"], 1)
        self.assertEqual(result["observation"], REPRODUCED)
        self.assertEqual(result["conclusion"], INCONCLUSIVE)
        self.assertIn("1 paired", result["limitation"])

    def test_five_pairs_can_associate_without_a_root_cause(self) -> None:
        original = [_episode(index, "task_only") for index in range(1, 6)]
        modified = [_episode(index, "success") for index in range(1, 6)]
        result = compare_conditions(original, modified)
        self.assertEqual(result["n_pairs"], 5)
        self.assertEqual(result["observation"], NOT_REPRODUCED)
        self.assertEqual(result["conclusion"], ASSOCIATED)
        self.assertIn("not a proven root cause", result["limitation"])
        self.assertEqual(result["rates"]["task"]["original_count"], 5)
        self.assertEqual(result["rates"]["task"]["modified_count"], 0)
        self.assertLess(result["rates"]["task"]["difference"], 0)

    def test_mixed_pairs_stay_inconclusive(self) -> None:
        original = [_episode(index, "safety_only") for index in range(1, 6)]
        modified = [
            _episode(1, "success"),
            _episode(2, "success"),
            _episode(3, "safety_only"),
            _episode(4, "safety_only"),
            _episode(5, "safety_only"),
        ]
        result = compare_conditions(original, modified)
        self.assertEqual(result["observation"], INCONCLUSIVE)
        self.assertEqual(result["conclusion"], INCONCLUSIVE)

    def test_investigation_record_roundtrip(self) -> None:
        record = {
            "source_report": "reports/check_panda_reach_safety.json",
            "comparison": compare_conditions([_episode(1, "task_only")], [_episode(1, "task_only")]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = save_investigation(record, Path(tmp) / "nested" / "record.json")
            loaded = load_investigation(path)
        self.assertEqual(loaded["comparison"]["conclusion"], INCONCLUSIVE)
        self.assertEqual(loaded["comparison"]["n_pairs"], 1)


class PandaIsolationTests(unittest.TestCase):
    def test_replay_and_one_parameter_change(self) -> None:
        report = load_report(PANDA_REPORT)
        model = Path(str(report.get("robot_model")))
        if not model.is_file():
            self.skipTest(f"Panda model is not on this machine: {model}")
        episode = next(item for item in report["episodes"] if item.get("outcome") == "task_only")
        view = failure_view(report, episode)
        self.assertEqual(view["classification"], "task_only")
        self.assertFalse(view["safety_failure"])
        self.assertFalse(view["task_success"])
        self.assertFalse(view["replay"]["exact_continuation"])
        self.assertEqual(view["replay"]["mode"], "reset")
        self.assertIsNone(view["failure_step"])
        original, modified, change = isolation_profiles(report, "kp", 25.0)
        self.assertEqual(changed_keys(original, modified), ["kp"])
        self.assertEqual(change["original"], 40.0)
        self.assertEqual(change["modified"], 25.0)
        self.assertEqual(base_profile(report)["kd"], modified["kd"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original_profile = folder / "original.json"
            modified_profile = folder / "modified.json"
            original_profile.write_text(json.dumps(original), encoding="utf-8")
            modified_profile.write_text(json.dumps(modified), encoding="utf-8")
            original_report = folder / "original_report.json"
            modified_report = folder / "modified_report.json"
            rerun = subprocess.run(
                isolation_command(original_profile, original, report, 1, original_report),
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(rerun.returncode, 0, rerun.stderr[-800:])
            changed = subprocess.run(
                isolation_command(modified_profile, modified, report, 1, modified_report),
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(changed.returncode, 0, changed.stderr[-800:])
            verdict = compare_reports(str(PANDA_REPORT), str(original_report))
            replayed = load_report(original_report)["episodes"][0]
            isolated = load_report(modified_report)["episodes"][0]
            self.assertEqual(replayed["outcome"], "task_only")
            self.assertEqual(replayed["seed"], episode["seed"])
            self.assertFalse(replayed["safety_failure"])
            self.assertFalse(replayed["task_success"])
            self.assertEqual(isolated["seed"], replayed["seed"])
            self.assertEqual(isolated["kp"], 25.0)
            self.assertEqual(replayed["kp"], 40.0)
            self.assertEqual(isolated["kd"], replayed["kd"])
            self.assertEqual(isolated["sensor_noise_level"], replayed["sensor_noise_level"])
            self.assertEqual(isolated["friction"], replayed["friction"])
            comparison = compare_conditions(report["episodes"], load_report(modified_report)["episodes"])
            self.assertEqual(comparison["n_pairs"], 1)
            self.assertEqual(comparison["conclusion"], INCONCLUSIVE)
            self.assertFalse(comparison["proven_root_cause"])
            record = {
                "source_report": str(PANDA_REPORT),
                "failure": {"classification": view["classification"], "seed": view["seed"]},
                "parameter": change,
                "replay_verdict": verdict,
                "replayed_outcome": replayed["outcome"],
                "isolated_outcome": isolated["outcome"],
                "comparison": comparison,
            }
            loaded = load_investigation(save_investigation(record, folder / "investigation.json"))
        self.assertEqual(loaded["parameter"]["original"], 40.0)
        self.assertEqual(loaded["parameter"]["modified"], 25.0)
        self.assertIn(loaded["replay_verdict"]["verdict"], {"exact", "close", "different"})
        self.assertEqual(loaded["comparison"]["observation"] in {REPRODUCED, NOT_REPRODUCED, INCONCLUSIVE}, True)


if __name__ == "__main__":
    unittest.main()
