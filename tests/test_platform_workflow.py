"""Job queue, outcome counts, and controller versions."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import job_queue
from controllers import controller_version_of, make_controller
from dashboard.workspace import (
    apply_filters,
    attach_outcomes,
    controller_spec_for,
    controller_version_from_source,
    enqueue_builtin_go2,
    enqueue_stress_job,
    failure_heatmap,
    load_data,
    outcome_chart_frame,
    outcome_totals,
)

ROOT = Path(__file__).resolve().parents[1]


class ControllerVersionTest(unittest.TestCase):
    def test_built_in_controllers_declare_a_version_and_a_blank_one_is_unknown(self) -> None:
        self.assertEqual(controller_version_of(make_controller("pd", 40.0, 3.0)), "pd-1")
        self.assertEqual(controller_version_of(make_controller("stance_shift", 40.0, 3.0)), "stance-shift-1")
        self.assertEqual(controller_version_of(make_controller("walk", 40.0, 3.0)), "walk-1")
        self.assertEqual(controller_version_of(make_controller("reach", 40.0, 3.0)), "reach-1")
        self.assertEqual(controller_version_of(object()), "unknown")

    def test_an_uploaded_file_is_checked_before_a_job_exists(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / "bad.py"
            broken.write_text("value = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                controller_spec_for(broken)
            self.assertEqual(controller_version_from_source(broken), "unknown")
            good = Path(folder) / "good.py"
            good.write_text(
                "class Hold:\n"
                "    version = 'hold-7'\n"
                "    def act(self, obs, step, dt, task_action):\n"
                "        return obs['q']\n",
                encoding="utf-8",
            )
            self.assertTrue(controller_spec_for(good).endswith("good.py:Hold"))
            self.assertEqual(controller_version_from_source(good), "hold-7")


class OutcomeAggregationTest(unittest.TestCase):
    def test_the_four_outcomes_stay_separate_and_legacy_failed_stays_a_safety_flag(self) -> None:
        legacy = pd.DataFrame(
            [
                {"param_id": "quick_run", "level_label": "slip_only", "failed": True},
                {"param_id": "quick_run", "level_label": "slip_only", "failed": False},
            ]
        )
        heat = failure_heatmap(legacy)
        self.assertEqual(float(heat.loc["quick_run", "slip_only"]), 50.0)
        fresh = pd.DataFrame(
            [
                {"param_id": "quick_run", "failed": False, "task_success": True, "safety_failure": False, "outcome": "success"},
                {"param_id": "quick_run", "failed": False, "task_success": False, "safety_failure": False, "outcome": "task_only"},
                {"param_id": "quick_run", "failed": True, "task_success": True, "safety_failure": True, "outcome": "safety_only"},
                {"param_id": "quick_run", "failed": True, "task_success": False, "safety_failure": True, "outcome": "both"},
            ]
        )
        attached = attach_outcomes(fresh)
        self.assertEqual(
            outcome_totals(attached),
            {"success": 1, "task_only": 1, "safety_only": 1, "both": 1},
        )
        task_miss = apply_filters(attached, ["quick_run"], "Task Failure")
        self.assertEqual(list(task_miss["outcome"]), ["task_only"])
        chart = outcome_chart_frame(attached)
        self.assertEqual(int(chart["Episodes"].sum()), 4)
        self.assertEqual(set(chart["Outcome"]), {
            "Task Success",
            "Task Failure",
            "Safety Failure",
            "Both Task and Safety Failure",
        })

    def test_a_saved_report_still_loads_its_outcome_field(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.json"
            path.write_text(
                json.dumps(
                    {
                        "scenario": "slip_only",
                        "controller": "walk",
                        "controller_version": "walk-1",
                        "episodes": [
                            {
                                "episode": 1,
                                "seed": 1,
                                "failed": False,
                                "task_success": True,
                                "safety_failure": False,
                                "outcome": "success",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            frame = load_data(str(path))
        self.assertEqual(list(frame["outcome"]), ["success"])
        self.assertEqual(outcome_totals(frame)["success"], 1)
        self.assertEqual(frame.iloc[0]["controller_version"], "walk-1")


class JobLifecycleTest(unittest.TestCase):
    def test_builtin_go2_is_queued_from_the_shipped_profile(self) -> None:
        previous_dir = job_queue.QUEUE_DIR
        previous_lock = job_queue.LOCK_PATH
        previous_last = job_queue.LAST_COMPLETED_PATH
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                job_queue.QUEUE_DIR = root / "jobs"
                job_queue.LOCK_PATH = root / "jobs.lock"
                job_queue.LAST_COMPLETED_PATH = root / "last_completed.json"
                job = enqueue_builtin_go2(episodes=1, start_runner=False)
                self.assertEqual(job["state"], "queued")
                self.assertEqual(job["config"]["controller_version"], "pd-1")
                self.assertTrue(any("go2.json" in part for part in job["argv"]))
                stored = json.loads(
                    (job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8")
                )
                self.assertEqual(stored["state"], "queued")
                self.assertEqual(stored["config"]["model"].endswith("scene.xml"), True)
        finally:
            job_queue.QUEUE_DIR = previous_dir
            job_queue.LOCK_PATH = previous_lock
            job_queue.LAST_COMPLETED_PATH = previous_last

    def test_a_real_episode_is_saved_as_completed_and_can_be_read_again(self) -> None:
        previous_dir = job_queue.QUEUE_DIR
        previous_lock = job_queue.LOCK_PATH
        previous_last = job_queue.LAST_COMPLETED_PATH
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                job_queue.QUEUE_DIR = root / "jobs"
                job_queue.LOCK_PATH = root / "jobs.lock"
                job_queue.LAST_COMPLETED_PATH = root / "last_completed.json"
                job = enqueue_stress_job(
                    ROOT / "models" / "simple_arm.urdf",
                    1,
                    task="track_ee",
                    mission="hold",
                    ee_tracking_limit_m=0.05,
                    saturation_frac_limit=0.9,
                    kp=40.0,
                    kd=3.0,
                    test_friction=False,
                    test_impact=False,
                    sensor_noise_level=0.0,
                    start_runner=False,
                )
                self.assertEqual(job["state"], "queued")
                self.assertEqual(job["config"]["controller"], "pd")
                self.assertEqual(job["config"]["controller_version"], "pd-1")
                self.assertEqual(job["config"]["seed"], 42)
                self.assertIn("--seed", job["argv"])
                completed = subprocess.run(
                    job["argv"], cwd=ROOT, capture_output=True, text=True
                )
                self.assertEqual(
                    completed.returncode,
                    0,
                    (completed.stderr or completed.stdout)[-800:],
                )
                stored = json.loads(
                    (job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8")
                )
                stored["state"] = "running"
                stored["pid"] = None
                job_queue.save_job(stored)
                job_queue.pump_once()
                finished = {item["id"]: item for item in job_queue.list_jobs()}[job["id"]]
                self.assertEqual(finished["state"], "completed")
                self.assertIsNone(finished["error"])
                report = json.loads(Path(finished["report_path"]).read_text(encoding="utf-8"))
                episode = report["episodes"][0]
                self.assertEqual(report["controller_version"], "pd-1")
                self.assertEqual(episode["controller"], "pd")
                self.assertEqual(episode["controller_version"], "pd-1")
                self.assertEqual(episode["run_seed"], 42)
                self.assertIn("MuJoCo", str(episode["simulator"]))
                self.assertEqual(finished["result"]["controller_version"], "pd-1")
                self.assertEqual(finished["result"]["n_episodes"], 1)
                reread = json.loads(
                    (job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8")
                )
                self.assertEqual(reread["state"], "completed")
                self.assertEqual(reread["result"]["seed"], 42)
        finally:
            job_queue.QUEUE_DIR = previous_dir
            job_queue.LOCK_PATH = previous_lock
            job_queue.LAST_COMPLETED_PATH = previous_last


if __name__ == "__main__":
    unittest.main()
