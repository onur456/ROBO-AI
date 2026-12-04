"""The report names the run, and the replay command uses those values."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import step3_batch_stress as s3
from dashboard.workspace import reproduce_command

ROOT = Path(__file__).resolve().parents[1]


class ExperimentMetadataTest(unittest.TestCase):
    def test_the_record_and_the_replay_command_carry_the_same_run(self) -> None:
        meta = s3.experiment_metadata(s3.SCENARIOS["slip_only"], 4, 40.0, 3.0, None, "job1")
        expected = (
            "job_id",
            "robot_model",
            "simulator",
            "mission",
            "task",
            "controller_version",
            "config_path",
            "target_xyz",
            "walk_distance_m",
            "tolerance_m",
            "friction_configuration",
            "sensor_noise_level",
            "external_force_configuration",
            "episode_count",
            "seed",
            "kp",
            "kd",
        )
        for key in expected:
            self.assertIn(key, meta)
        self.assertEqual(meta["job_id"], "job1")
        self.assertEqual(meta["episode_count"], 4)
        self.assertEqual(meta["kp"], 40.0)
        self.assertEqual(meta["kd"], 3.0)
        self.assertTrue(str(meta["simulator"]).startswith("MuJoCo "))
        row = pd.Series(
            {
                "episode": 3,
                "seed": 42 * 1_000_003 + 3,
                "scenario": "slip_only",
                "pd": "baseline",
                "controller": "pd",
                "param_id": "quick_run",
                "mission": "hold",
                "config_path": meta["config_path"],
                "run_seed": 42,
                "sensor_noise_level": 0.0,
                "nominal_friction": True,
            }
        )
        command = reproduce_command(row)
        self.assertIn("--task hold", command)
        self.assertIn("--controller pd", command)
        self.assertIn("--seed 42", command)
        self.assertIn("--episodes 3", command)
        self.assertIn("--sensor-noise 0.0", command)
        self.assertIn("--nominal-friction", command)
        self.assertIn("--config", command)

    def test_a_one_episode_report_stores_the_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "one.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "step3_batch_stress.py"),
                    "--mode",
                    "quick",
                    "--config",
                    str(ROOT / "configs" / "go2.json"),
                    "--episodes",
                    "1",
                    "--scenario",
                    "slip_only",
                    "--task",
                    "hold",
                    "--sensor-noise",
                    "0",
                    "--nominal-friction",
                    "--job-id",
                    "meta1",
                    "--seed",
                    "42",
                    "--report",
                    str(report),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, (result.stderr or result.stdout)[-800:])
            payload = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(payload["job_id"], "meta1")
        self.assertEqual(payload["mission"], "hold")
        self.assertEqual(payload["episode_count"], 1)
        self.assertEqual(payload["n_episodes"], 1)
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["sensor_noise_level"], 0.0)
        self.assertTrue(payload["friction_configuration"]["nominal"])
        self.assertEqual(payload["external_force_configuration"]["range"], [0.0, 0.0])
        self.assertEqual(payload["kp"], 40.0)
        self.assertEqual(payload["kd"], 3.0)
        self.assertIn("MuJoCo", payload["simulator"])
        self.assertEqual(len(payload["episodes"]), 1)
        self.assertEqual(payload["episodes"][0]["sensor_noise_level"], 0.0)


if __name__ == "__main__":
    unittest.main()
