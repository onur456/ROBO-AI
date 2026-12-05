"""Sprint 11: actuator-limit accounting, regression text, and the queue runner."""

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

import numpy as np

import job_queue
import step3_batch_stress as s3
from application.campaign_summary import STATUS_INCONCLUSIVE, STATUS_NO_CHANGE, STATUS_REGRESSION

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "tests" / "example.yaml"
PYTHON = sys.executable


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, "-m", "roboai", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _job_id(stdout: str) -> str:
    return next(line.split()[1] for line in stdout.splitlines() if line.startswith("Job "))


def _report(queue: Path, stdout: str) -> dict:
    job_id = _job_id(stdout)
    job = json.loads((queue / f"{job_id}.json").read_text(encoding="utf-8"))
    return json.loads(Path(job["report_path"]).read_text(encoding="utf-8"))


class ActuatorLimitTest(unittest.TestCase):
    def test_inactive_zero_ctrlrange_is_not_a_limit(self) -> None:
        flags = np.array([0, 0])
        bounds = np.array([[0.0, 0.0], [0.0, 0.0]])
        command = np.array([4.0, -2.0])
        self.assertFalse(bool(np.any(s3.active_limit_mask(flags, bounds))))
        self.assertIsNone(s3.peak_over_active_limit(command, flags, bounds))
        self.assertFalse(s3.active_limit_exceeded(command, flags, bounds))
        self.assertFalse(s3.control_step_saturated(command, np.zeros(2), flags, bounds))

    def test_active_ctrlrange_counts_only_flagged_actuators(self) -> None:
        flags = np.array([1, 0])
        bounds = np.array([[-1.0, 1.0], [0.0, 0.0]])
        inside = np.array([0.4, 9.0])
        outside = np.array([2.0, 0.0])
        self.assertFalse(s3.control_step_saturated(inside, inside, flags, bounds))
        self.assertTrue(s3.control_step_saturated(outside, np.array([1.0, 0.0]), flags, bounds))
        self.assertAlmostEqual(s3.peak_over_active_limit(outside, flags, bounds), 2.0)

    def test_missing_ranges_stay_inactive(self) -> None:
        flags = np.array([1])
        self.assertIsNone(s3.peak_over_active_limit(np.array([3.0]), flags, None))
        self.assertFalse(s3.active_limit_exceeded(np.array([3.0]), flags, None))
        self.assertFalse(s3.control_step_saturated(np.array([3.0]), np.array([3.0]), flags, None))

    def test_zero_active_range_does_not_divide_by_epsilon(self) -> None:
        flags = np.array([1])
        bounds = np.array([[0.0, 0.0]])
        command = np.array([5.0])
        self.assertIsNone(s3.peak_over_active_limit(command, flags, bounds))
        self.assertTrue(s3.active_limit_exceeded(command, flags, bounds))
        self.assertTrue(s3.control_step_saturated(command, np.zeros(1), flags, bounds))
        ratio = s3.peak_over_active_limit(command, flags, bounds)
        self.assertNotEqual(ratio, 5.0 / 1e-9)

    def test_simple_arm_effort_becomes_forcerange_and_ctrl_stays_unlimited(self) -> None:
        efforts = s3.urdf_joint_efforts(ROOT / "models" / "simple_arm.urdf")
        self.assertEqual(efforts["joint1"], 30.0)
        self.assertEqual(efforts["joint2"], 20.0)
        model = s3.load_robot_model(ROOT / "models" / "simple_arm.urdf", announce=False)
        self.assertEqual(int(model.actuator_ctrllimited[0]), 0)
        self.assertEqual(int(model.actuator_ctrllimited[1]), 0)
        self.assertEqual(model.actuator_ctrlrange[0].tolist(), [0.0, 0.0])
        self.assertEqual(int(model.actuator_forcelimited[0]), 1)
        self.assertEqual(int(model.actuator_forcelimited[1]), 1)
        self.assertEqual(model.actuator_forcerange[0].tolist(), [-30.0, 30.0])
        self.assertEqual(model.actuator_forcerange[1].tolist(), [-20.0, 20.0])
        go2 = s3.mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        self.assertEqual(set(int(flag) for flag in go2.actuator_ctrllimited), {1})
        self.assertEqual(set(int(flag) for flag in go2.actuator_forcelimited), {0})


class NominalArmLimitTest(unittest.TestCase):
    def test_nominal_episode_has_no_placeholder_torque_failure(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            queue = Path(folder) / "jobs"
            ran = _run("test", "--config", str(EXAMPLE), "--queue-dir", str(queue), "--wait")
            self.assertEqual(ran.returncode, 0, ran.stderr[-800:])
            episode = _report(queue, ran.stdout)["episodes"][0]
        self.assertEqual(episode["control_limit"], "n/a")
        self.assertIsNone(episode["control_saturation_frac"])
        self.assertIsNone(episode["saturation_frac"])
        self.assertEqual(episode["force_limit"], "active")
        self.assertIsNotNone(episode["force_saturation_frac"])
        self.assertLess(episode["force_saturation_frac"], 0.9)
        self.assertIsNotNone(episode["max_tau_over_limit"])
        self.assertLess(episode["max_tau_over_limit"], 10.0)
        self.assertNotEqual(episode.get("fail_reason"), "torque_saturation")
        self.assertFalse(episode["safety_failure"])
        self.assertTrue(episode["task_success"])


class RealRegressionControlTest(unittest.TestCase):
    def test_same_controller_is_not_a_regression_and_a_shifted_target_is(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base_yaml = root / "base.yaml"
            text = EXAMPLE.read_text(encoding="utf-8").replace("episodes: 1", "episodes: 8")
            base_yaml.write_text(text, encoding="utf-8")
            shifted = root / "shift.yaml"
            shifted.write_text(text.replace("controller: pd", "controller: stance_shift"), encoding="utf-8")
            base_queue = root / "base"
            copy_queue = root / "copy"
            shift_queue = root / "shift"
            first = _run("test", "--config", str(base_yaml), "--queue-dir", str(base_queue), "--wait")
            second = _run("test", "--config", str(base_yaml), "--queue-dir", str(copy_queue), "--wait")
            third = _run("test", "--config", str(shifted), "--queue-dir", str(shift_queue), "--wait")
            self.assertEqual(first.returncode, 0, first.stderr[-800:])
            self.assertEqual(second.returncode, 0, second.stderr[-800:])
            self.assertEqual(third.returncode, 0, third.stderr[-800:])
            base_report = _report(base_queue, first.stdout)
            copy_report = _report(copy_queue, second.stdout)
            shift_report = _report(shift_queue, third.stdout)
            self.assertEqual(
                [row["seed"] for row in base_report["episodes"]],
                [row["seed"] for row in copy_report["episodes"]],
            )
            self.assertEqual(
                [row["seed"] for row in base_report["episodes"]],
                [row["seed"] for row in shift_report["episodes"]],
            )
            self.assertEqual(base_report["model_sha256"], copy_report["model_sha256"])
            self.assertEqual(base_report["model_sha256"], shift_report["model_sha256"])
            negative = _run(
                "compare",
                str(Path(json.loads((base_queue / f"{_job_id(first.stdout)}.json").read_text(encoding="utf-8"))["report_path"])),
                str(Path(json.loads((copy_queue / f"{_job_id(second.stdout)}.json").read_text(encoding="utf-8"))["report_path"])),
            )
            positive = _run(
                "compare",
                str(Path(json.loads((base_queue / f"{_job_id(first.stdout)}.json").read_text(encoding="utf-8"))["report_path"])),
                str(Path(json.loads((shift_queue / f"{_job_id(third.stdout)}.json").read_text(encoding="utf-8"))["report_path"])),
            )
            self.assertEqual(negative.returncode, 0, negative.stderr)
            self.assertIn("Shared seeds: 8", negative.stdout)
            self.assertIn("p_mcnemar=", negative.stdout)
            self.assertIn("p_holm=", negative.stdout)
            self.assertNotIn("Different robot models", negative.stdout)
            self.assertIn(f"Regression status:\n  {STATUS_NO_CHANGE}", negative.stdout)
            self.assertEqual(positive.returncode, 0, positive.stderr)
            self.assertIn("Shared seeds: 8", positive.stdout)
            self.assertIn("p_mcnemar=", positive.stdout)
            self.assertIn("p_holm=", positive.stdout)
            self.assertIn(f"Regression status:\n  {STATUS_REGRESSION}", positive.stdout)
            one = EXAMPLE
            one_a = root / "one-a"
            one_b = root / "one-b"
            ran_a = _run("test", "--config", str(one), "--queue-dir", str(one_a), "--wait")
            ran_b = _run("test", "--config", str(one), "--queue-dir", str(one_b), "--wait")
            self.assertEqual(ran_a.returncode, 0, ran_a.stderr[-400:])
            self.assertEqual(ran_b.returncode, 0, ran_b.stderr[-400:])
            small = _run(
                "compare",
                str(Path(json.loads((one_a / f"{_job_id(ran_a.stdout)}.json").read_text(encoding="utf-8"))["report_path"])),
                str(Path(json.loads((one_b / f"{_job_id(ran_b.stdout)}.json").read_text(encoding="utf-8"))["report_path"])),
            )
            self.assertEqual(small.returncode, 0, small.stderr)
            self.assertIn("Shared seeds: 1", small.stdout)
            self.assertIn(f"Regression status:\n  {STATUS_INCONCLUSIVE}", small.stdout)


class RunnerLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.previous = (
            job_queue.QUEUE_DIR,
            job_queue.LOCK_PATH,
            job_queue.PID_PATH,
            job_queue.LAST_COMPLETED_PATH,
        )
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        job_queue.QUEUE_DIR = root / "jobs"
        job_queue.LOCK_PATH = root / "jobs.lock"
        job_queue.PID_PATH = root / "runner.pid"
        job_queue.LAST_COMPLETED_PATH = root / "last_completed.json"
        job_queue.QUEUE_DIR.mkdir()
        self.root = root

    def tearDown(self) -> None:
        self._stop()
        (
            job_queue.QUEUE_DIR,
            job_queue.LOCK_PATH,
            job_queue.PID_PATH,
            job_queue.LAST_COMPLETED_PATH,
        ) = self.previous
        self.folder.cleanup()

    def _stop(self) -> None:
        path = job_queue.PID_PATH
        if not path.is_file():
            return
        try:
            pid = int(path.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            return
        if pid <= 0 or not job_queue.pid_alive(pid):
            return
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
        )
        for _ in range(50):
            if not job_queue.pid_alive(pid):
                break
            time.sleep(0.1)
        job_queue._retire_runner_handle()

    def _wait_completed(self, job_id: str) -> dict:
        deadline = time.time() + 15
        latest = None
        while time.time() < deadline:
            latest = json.loads((job_queue.QUEUE_DIR / f"{job_id}.json").read_text(encoding="utf-8"))
            if latest.get("state") in {"completed", "failed"}:
                return latest
            time.sleep(0.2)
        self.fail(f"runner did not finish {job_id}: {latest}")

    def test_parent_closes_the_log_and_a_second_start_reuses_the_runner(self) -> None:
        script = self.root / "ok_job.py"
        script.write_text(
            textwrap.dedent(
                """
                import argparse
                from pathlib import Path
                parser = argparse.ArgumentParser()
                parser.add_argument("--report", required=True)
                parser.add_argument("--progress")
                parser.add_argument("--max-workers")
                args, _unknown = parser.parse_known_args()
                Path(args.report).write_text("{}", encoding="utf-8")
                """
            ),
            encoding="utf-8",
        )
        report = self.root / "job-a" / "report.json"
        report.parent.mkdir()
        job = job_queue.blank_job(
            job_id="job-a",
            episodes=1,
            argv=[PYTHON, str(script), "--report", str(report)],
            report_path=report,
            progress_path=self.root / "job-a" / "progress.json",
            log_path=self.root / "job-a" / "log.txt",
            label="lifecycle",
            config={
                "controller": "pd",
                "model": str(ROOT / "models" / "simple_arm.urdf"),
                "episodes": 1,
            },
        )
        job_queue.enqueue_record(job)
        self.assertTrue(job_queue.runner_alive())
        pid = int(job_queue.PID_PATH.read_text(encoding="utf-8").strip())
        self.assertTrue(job_queue.pid_alive(pid))
        finished = self._wait_completed("job-a")
        self.assertEqual(finished["state"], "completed")
        job_queue.ensure_runner()
        self.assertEqual(int(job_queue.PID_PATH.read_text(encoding="utf-8").strip()), pid)
        from dashboard.workspace import enqueue_replay

        replay = enqueue_replay(finished)
        self.assertEqual(int(job_queue.PID_PATH.read_text(encoding="utf-8").strip()), pid)
        self.assertTrue(replay["id"])
        log_path = job_queue.runner_log_path()
        with self.assertRaises(OSError):
            os.replace(log_path, self.root / "runner-locked.log")
        self._stop()
        self.assertFalse(job_queue.pid_alive(pid))
        released = self.root / "runner-released.log"
        os.replace(log_path, released)
        self.assertTrue(released.is_file())
        job_queue.ensure_runner()
        again = int(job_queue.PID_PATH.read_text(encoding="utf-8").strip())
        self.assertNotEqual(again, pid)
        self.assertTrue(job_queue.pid_alive(again))
        self.assertTrue(job_queue.runner_log_path().is_file())


if __name__ == "__main__":
    unittest.main()
