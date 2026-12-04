"""Upload blocking, replay comparison, and the job timeout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

import job_queue
from controller_policy import controller_is_trusted
from dashboard.workspace import enqueue_replay, enqueue_stress_job
from replay import compare_reports

ROOT = Path(__file__).resolve().parents[1]


def _report(episodes: list[dict]) -> dict:
    return {"episodes": episodes, "simulator": "MuJoCo 4.0.1", "seed": 42}


def _episode(**overrides) -> dict:
    row = {
        "outcome": "success",
        "failed": False,
        "task_success": True,
        "safety_failure": False,
        "seed": 42000127,
        "controller_version": "pd-1",
        "simulator": "MuJoCo 4.0.1",
        "min_z": 0.27,
        "final_z": 0.27,
        "z_end": 0.27,
        "saturation_frac": 0.1,
        "max_abs_roll": 0.01,
        "max_abs_pitch": 0.02,
        "contact_slip_m": 0.0,
        "y_end": 0.0,
    }
    row.update(overrides)
    return row


class ReplayComparisonTest(unittest.TestCase):
    def test_exact_close_different_and_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "original.json"
            same = root / "same.json"
            near = root / "near.json"
            other = root / "other.json"
            original.write_text(json.dumps(_report([_episode()])), encoding="utf-8")
            same.write_text(json.dumps(_report([_episode()])), encoding="utf-8")
            near.write_text(
                json.dumps(_report([_episode(min_z=0.27 + 1e-8)])),
                encoding="utf-8",
            )
            other.write_text(
                json.dumps(_report([_episode(outcome="safety_only", safety_failure=True, failed=True)])),
                encoding="utf-8",
            )
            self.assertEqual(compare_reports(str(original), str(same))["verdict"], "exact")
            self.assertEqual(compare_reports(str(original), str(near))["verdict"], "close")
            self.assertEqual(compare_reports(str(original), str(other))["verdict"], "different")
            missing = compare_reports(str(original), str(root / "gone.json"))
            self.assertEqual(missing["verdict"], "unavailable")
            self.assertIn("missing", missing["detail"])


class ControllerGateTest(unittest.TestCase):
    def test_an_outside_python_file_is_refused_before_a_job_exists(self) -> None:
        previous_dir = job_queue.QUEUE_DIR
        previous_lock = job_queue.LOCK_PATH
        previous_last = job_queue.LAST_COMPLETED_PATH
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                job_queue.QUEUE_DIR = root / "jobs"
                job_queue.LOCK_PATH = root / "jobs.lock"
                job_queue.LAST_COMPLETED_PATH = root / "last_completed.json"
                controller = root / "hold.py"
                controller.write_text(
                    "class Hold:\n    version = 'hold-9'\n    def act(self, obs):\n        return obs\n",
                    encoding="utf-8",
                )
                allowed, reason = controller_is_trusted(f"{controller}:Hold")
                self.assertFalse(allowed)
                self.assertIn("not executed", reason)
                with self.assertRaises(ValueError) as caught:
                    enqueue_stress_job(
                        ROOT / "models" / "simple_arm.urdf",
                        1,
                        controller_path=controller,
                        task="track_ee",
                        mission="hold",
                        test_friction=False,
                        test_impact=False,
                        sensor_noise_level=0.0,
                        start_runner=False,
                    )
                self.assertIn("not executed", str(caught.exception))
                self.assertEqual(list((root / "jobs").glob("*.json")), [])
        finally:
            job_queue.QUEUE_DIR = previous_dir
            job_queue.LOCK_PATH = previous_lock
            job_queue.LAST_COMPLETED_PATH = previous_last

    def test_a_built_in_name_is_allowed(self) -> None:
        allowed, _reason = controller_is_trusted("pd")
        self.assertTrue(allowed)
        allowed, _reason = controller_is_trusted("walk")
        self.assertTrue(allowed)


class JobTimeoutTest(unittest.TestCase):
    def test_a_job_that_runs_too_long_is_stopped(self) -> None:
        previous_dir = job_queue.QUEUE_DIR
        previous_lock = job_queue.LOCK_PATH
        previous_last = job_queue.LAST_COMPLETED_PATH
        previous_timeout = os.environ.get("ROBO_JOB_TIMEOUT_S")
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                job_queue.QUEUE_DIR = root / "jobs"
                job_queue.LOCK_PATH = root / "jobs.lock"
                job_queue.LAST_COMPLETED_PATH = root / "last_completed.json"
                os.environ["ROBO_JOB_TIMEOUT_S"] = "1"
                script = root / "sleep_job.py"
                script.write_text(
                    textwrap.dedent(
                        """
                        import time
                        time.sleep(30)
                        """
                    ),
                    encoding="utf-8",
                )
                report = root / "report.json"
                job = job_queue.blank_job(
                    job_id="slow",
                    episodes=1,
                    argv=[sys.executable, str(script)],
                    report_path=report,
                    progress_path=root / "progress.json",
                    log_path=root / "log.txt",
                    label="slow",
                )
                job_queue.enqueue_record(job, start_runner=False)
                job_queue.pump_once()
                time.sleep(1.2)
                job_queue.pump_once()
                finished = {item["id"]: item for item in job_queue.list_jobs()}["slow"]
                self.assertEqual(finished["state"], "failed")
                self.assertIn("Stopped after", finished["error"])
        finally:
            for process in list(job_queue._PROCS.values()):
                if process.poll() is None:
                    process.kill()
            job_queue._PROCS.clear()
            job_queue.QUEUE_DIR = previous_dir
            job_queue.LOCK_PATH = previous_lock
            job_queue.LAST_COMPLETED_PATH = previous_last
            if previous_timeout is None:
                os.environ.pop("ROBO_JOB_TIMEOUT_S", None)
            else:
                os.environ["ROBO_JOB_TIMEOUT_S"] = previous_timeout


class RealReplayTest(unittest.TestCase):
    def test_a_second_arm_episode_is_compared_with_the_first(self) -> None:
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
                self.assertEqual(job["config"]["controller"], "pd")
                first = subprocess.run(job["argv"], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(first.returncode, 0, (first.stderr or first.stdout)[-800:])
                stored = json.loads((job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8"))
                stored["state"] = "running"
                stored["pid"] = None
                job_queue.save_job(stored)
                job_queue.pump_once()
                finished = {item["id"]: item for item in job_queue.list_jobs()}[job["id"]]
                self.assertEqual(finished["state"], "completed")
                self.assertEqual(finished["manifest"]["controller_version"], "pd-1")
                self.assertTrue(finished["manifest"]["model_sha256"])
                self.assertIn("MuJoCo", str(finished["manifest"]["simulator"]))
                replay = enqueue_replay(finished)
                second = subprocess.run(replay["argv"], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(second.returncode, 0, (second.stderr or second.stdout)[-800:])
                stored = json.loads((job_queue.QUEUE_DIR / f"{replay['id']}.json").read_text(encoding="utf-8"))
                stored["state"] = "running"
                stored["pid"] = None
                job_queue.save_job(stored)
                job_queue.pump_once()
                again = {item["id"]: item for item in job_queue.list_jobs()}[replay["id"]]
                self.assertEqual(again["state"], "completed")
                self.assertIn(again["replay"]["verdict"], {"exact", "close"})
                self.assertEqual(again["replay"]["source_job_id"], job["id"])
                self.assertEqual(again["manifest"]["seed"], finished["manifest"]["seed"])
        finally:
            job_queue.QUEUE_DIR = previous_dir
            job_queue.LOCK_PATH = previous_lock
            job_queue.LAST_COMPLETED_PATH = previous_last


if __name__ == "__main__":
    unittest.main()
