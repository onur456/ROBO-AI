"""One Simulation Testing form over the existing queue."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import job_queue
from dashboard.workspace import (
    enqueue_builtin_go2,
    enqueue_stress_job,
    estimated_price,
    load_data,
    model_choices,
    outcome_totals,
    simulation_settings,
    validate_episode_count,
)
from investigation import failure_view, load_report
from replay import compare_reports, replay_block

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "dashboard" / "workspace.py").read_text(encoding="utf-8")


class QueueIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = job_queue.QUEUE_DIR
        self._lock = job_queue.LOCK_PATH
        self._last = job_queue.LAST_COMPLETED_PATH
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        job_queue.QUEUE_DIR = root / "jobs"
        job_queue.LOCK_PATH = root / "jobs.lock"
        job_queue.LAST_COMPLETED_PATH = root / "last_completed.json"

    def tearDown(self) -> None:
        job_queue.QUEUE_DIR = self._dir
        job_queue.LOCK_PATH = self._lock
        job_queue.LAST_COMPLETED_PATH = self._last
        self._tmp.cleanup()


class SettingTests(unittest.TestCase):
    def test_quick_keeps_disturbances_off_and_the_selected_controller(self) -> None:
        settings = simulation_settings("quick", "reach", True, True, True)
        self.assertEqual(settings["controller_name"], "reach")
        self.assertFalse(settings["test_friction"])
        self.assertFalse(settings["test_impact"])
        self.assertEqual(settings["sensor_noise_level"], 0.0)
        self.assertEqual(validate_episode_count("quick", 1), 1)
        with self.assertRaises(ValueError):
            validate_episode_count("quick", 21)

    def test_stress_preserves_the_disturbance_settings_and_pd(self) -> None:
        settings = simulation_settings("stress", "walk", True, True, True)
        self.assertEqual(settings["controller_name"], "pd")
        self.assertTrue(settings["test_friction"])
        self.assertTrue(settings["test_impact"])
        self.assertEqual(settings["sensor_noise_level"], 0.03)
        self.assertEqual(validate_episode_count("stress", 1000), 1000)
        self.assertEqual(estimated_price(100), 5.0)
        self.assertEqual(estimated_price(1000), 20.0)
        with self.assertRaises(ValueError):
            validate_episode_count("stress", 50)

    def test_custom_passes_the_selected_controller_and_toggles(self) -> None:
        settings = simulation_settings("custom", "stance_shift", False, False, True)
        self.assertEqual(settings["controller_name"], "stance_shift")
        self.assertFalse(settings["test_friction"])
        self.assertTrue(settings["test_impact"])
        self.assertEqual(settings["sensor_noise_level"], 0.0)
        self.assertEqual(validate_episode_count("custom", 7), 7)
        with self.assertRaises(ValueError):
            validate_episode_count("custom", 5001)

    def test_a_missing_robot_folder_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            model_choices(ROOT / "missing-robot-folder")
        names = model_choices(ROOT / "models")
        self.assertIn("simple_arm.urdf", names)

    def test_the_page_has_no_python_controller_fields(self) -> None:
        self.assertNotIn("Controller file path", SOURCE)
        self.assertNotIn("Controller (Python)", SOURCE)
        self.assertIn("Custom Python controllers are not supported.", SOURCE)
        self.assertIn("controller_is_trusted", SOURCE)
        self.assertIn("Simulation Testing", SOURCE)


class JobTests(QueueIsolation):
    def test_quick_test_submits_and_runs_one_episode(self) -> None:
        settings = simulation_settings("quick", "pd")
        job = enqueue_stress_job(
            ROOT / "models" / "simple_arm.urdf",
            validate_episode_count("quick", 1),
            mission="hold",
            task="track_ee",
            ee_tracking_limit_m=0.05,
            saturation_frac_limit=0.9,
            kp=40.0,
            kd=3.0,
            start_runner=False,
            **settings,
        )
        self.assertEqual(job["state"], "queued")
        self.assertIn("--nominal-friction", job["argv"])
        self.assertIn("--nominal-baseline", job["argv"])
        self.assertTrue(job["config"]["nominal_baseline"])
        self.assertIn("--sensor-noise", job["argv"])
        self.assertEqual(job["argv"][job["argv"].index("--sensor-noise") + 1], "0.0")
        self.assertEqual(job["argv"][job["argv"].index("--episodes") + 1], "1")
        self.assertEqual(job["config"]["controller"], "pd")
        self.assertTrue(job["config"]["nominal_friction"])
        self.assertEqual(job["config"]["scenario"], "slip_only")
        ran = subprocess.run(job["argv"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(ran.returncode, 0, (ran.stderr or ran.stdout)[-800:])
        stored = json.loads((job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8"))
        stored["state"] = "running"
        stored["pid"] = None
        job_queue.save_job(stored)
        job_queue.pump_once()
        finished = {item["id"]: item for item in job_queue.list_jobs()}[job["id"]]
        self.assertEqual(finished["state"], "completed")
        self.assertTrue(Path(finished["report_path"]).is_file())
        report = json.loads(Path(finished["report_path"]).read_text(encoding="utf-8"))
        self.assertTrue(report["nominal_baseline"])
        rows = {row["name"]: row for row in report["episodes"][0]["domain"]["parameters"]}
        self.assertEqual(rows["torso_mass_scale"]["status"], "disabled")
        self.assertIsNone(rows["torso_mass_scale"]["sampled"])
        self.assertEqual(rows["torso_mass_scale"]["applied"], 1.0)
        self.assertFalse(rows["torso_mass_scale"]["enabled"])
        self.assertEqual(rows["joint_position_perturbation"]["status"], "disabled")
        self.assertIsNone(rows["joint_position_perturbation"]["sampled"])
        self.assertFalse(any(rows["joint_position_perturbation"]["applied"]))
        self.assertEqual(rows["ground_friction"]["status"], "disabled")
        self.assertEqual(rows["joint_position_noise"]["status"], "disabled")
        self.assertEqual(rows["joint_position_noise"]["applied"], 0.0)
        self.assertEqual(rows["lateral_impact"]["applied"], 0.0)
        self.assertNotEqual(rows["lateral_impact"]["status"], "applied")
        self.assertFalse(rows["lateral_impact"]["enabled"])
        self.assertFalse(report["model_capabilities"]["external_impact"]["supported"])

    def test_stress_job_keeps_friction_noise_and_impact(self) -> None:
        settings = simulation_settings("stress", "reach", True, True, True)
        job = enqueue_stress_job(
            ROOT / "models" / "simple_arm.urdf",
            validate_episode_count("stress", 1000),
            mission="hold",
            task="track_ee",
            ee_tracking_limit_m=0.05,
            saturation_frac_limit=0.9,
            kp=40.0,
            kd=3.0,
            start_runner=False,
            **settings,
        )
        self.assertEqual(job["config"]["controller"], "pd")
        self.assertEqual(job["config"]["episodes"], 1000)
        self.assertFalse(job["config"]["nominal_friction"])
        self.assertEqual(job["config"]["scenario"], "default")
        self.assertEqual(job["config"]["sensor_noise_level"], 0.03)
        self.assertEqual(job["config"]["kp"], 40.0)
        self.assertEqual(job["config"]["kd"], 3.0)
        self.assertNotIn("--nominal-friction", job["argv"])
        self.assertNotIn("--nominal-baseline", job["argv"])
        self.assertFalse(job["config"]["nominal_baseline"])
        self.assertEqual(job["argv"][job["argv"].index("--sensor-noise") + 1], "0.03")
        reloaded = json.loads((job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8"))
        self.assertEqual(reloaded["id"], job["id"])
        self.assertEqual(reloaded["state"], "queued")

    def test_custom_job_passes_one_controller_and_the_toggles(self) -> None:
        settings = simulation_settings("custom", "stance_shift", False, False, True)
        job = enqueue_stress_job(
            ROOT / "models" / "simple_arm.urdf",
            validate_episode_count("custom", 2),
            mission="hold",
            task="track_ee",
            ee_tracking_limit_m=0.05,
            saturation_frac_limit=0.9,
            kp=25.0,
            kd=1.5,
            start_runner=False,
            **settings,
        )
        self.assertEqual(job["config"]["controller"], "stance_shift")
        self.assertEqual(job["config"]["controller_version"], "stance-shift-1")
        self.assertEqual(job["config"]["episodes"], 2)
        self.assertEqual(job["config"]["kp"], 25.0)
        self.assertEqual(job["config"]["kd"], 1.5)
        self.assertTrue(job["config"]["nominal_friction"])
        self.assertEqual(job["config"]["scenario"], "default")
        self.assertEqual(job["config"]["sensor_noise_level"], 0.0)
        self.assertFalse(job["config"]["nominal_baseline"])
        self.assertNotIn("--nominal-baseline", job["argv"])

    def test_custom_run_keeps_configured_mass_perturbation(self) -> None:
        settings = simulation_settings("custom", "pd", True, False, True)
        job = enqueue_stress_job(
            ROOT / "models" / "simple_arm.urdf",
            validate_episode_count("custom", 1),
            mission="hold",
            task="track_ee",
            ee_tracking_limit_m=0.05,
            saturation_frac_limit=0.9,
            kp=40.0,
            kd=3.0,
            start_runner=False,
            **settings,
        )
        ran = subprocess.run(job["argv"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(ran.returncode, 0, (ran.stderr or ran.stdout)[-800:])
        stored = json.loads((job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8"))
        stored["state"] = "running"
        stored["pid"] = None
        job_queue.save_job(stored)
        job_queue.pump_once()
        finished = {item["id"]: item for item in job_queue.list_jobs()}[job["id"]]
        self.assertEqual(finished["state"], "completed")
        report = json.loads(Path(finished["report_path"]).read_text(encoding="utf-8"))
        self.assertFalse(report["nominal_baseline"])
        rows = {row["name"]: row for row in report["episodes"][0]["domain"]["parameters"]}
        self.assertEqual(rows["torso_mass_scale"]["status"], "applied")
        self.assertIsNotNone(rows["torso_mass_scale"]["sampled"])
        self.assertEqual(rows["torso_mass_scale"]["sampled"], rows["torso_mass_scale"]["applied"])
        self.assertNotEqual(rows["joint_position_perturbation"]["status"], "disabled")
        self.assertEqual(rows["lateral_impact"]["status"], "unsupported")
        self.assertEqual(rows["lateral_impact"]["applied"], 0.0)
        self.assertFalse(rows["lateral_impact"]["enabled"])
        self.assertIn("lateral_impact", report["episodes"][0]["domain"]["audit"]["unsupported"])

    def test_built_in_go2_uses_the_shipped_profile(self) -> None:
        job = enqueue_builtin_go2(episodes=1, start_runner=False)
        self.assertEqual(job["state"], "queued")
        self.assertEqual(job["config"]["controller"], "pd")
        self.assertEqual(job["config"]["mission"], "hold")
        self.assertEqual(job["config"]["episodes"], 1)
        self.assertTrue(job["config"]["nominal_friction"])
        self.assertEqual(job["config"]["sensor_noise_level"], 0.0)
        self.assertTrue(str(job["config"]["config_path"]).endswith("go2.json"))
        self.assertNotIn("--nominal-baseline", job["argv"])
        self.assertTrue(Path(job["config"]["model"]).is_file())

    def test_an_uploaded_python_controller_is_still_blocked(self) -> None:
        with self.assertRaises(ValueError):
            enqueue_stress_job(
                ROOT / "models" / "simple_arm.urdf",
                1,
                controller_path=ROOT / "temp" / "untrusted_hold.py",
                start_runner=False,
            )
        self.assertEqual(list(job_queue.QUEUE_DIR.glob("*.json")), [])


class PreservedWorkflowTests(unittest.TestCase):
    def test_historical_reports_batch_failures_and_replay_still_load(self) -> None:
        frame = load_data(str(ROOT / "reports" / "check_go2_walk_safety.json"))
        totals = outcome_totals(frame)
        self.assertEqual(totals["success"], 12)
        self.assertEqual(totals["task_only"] + totals["safety_only"] + totals["both"], 0)
        report = load_report(ROOT / "reports" / "check_panda_reach_safety.json")
        view = failure_view(report, report["episodes"][0])
        self.assertEqual(view["classification"], "task_only")
        self.assertFalse(view["safety_failure"])
        verdict = compare_reports(
            str(ROOT / "reports" / "check_go2_walk_safety.json"),
            str(ROOT / "reports" / "check_go2_walk_safety.json"),
        )
        self.assertEqual(verdict["verdict"], "exact")
        reason = replay_block({"state": "queued", "config": {}, "argv": []})
        self.assertIn("not completed", reason or "")


if __name__ == "__main__":
    unittest.main()
