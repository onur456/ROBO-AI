"""RunSpec and the Streamlit-free job builder."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import job_queue
import step3_batch_stress as s3
from application.job_builder import build_simulation_job
from application.run_spec import RunSpec

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / "models" / "simple_arm.urdf"
HISTORICAL = ROOT / "reports" / "check_go2_walk_safety.json"
SOURCE = (ROOT / "dashboard" / "workspace.py").read_text(encoding="utf-8")
STABLE_REPORT_KEYS = (
    "run_mode",
    "scenario",
    "seed",
    "kp",
    "kd",
    "controller",
    "mission",
    "episode_count",
    "n_episodes",
    "failure_rate",
    "episodes",
)


def _arm_spec(**overrides) -> RunSpec:
    payload = {
        "workflow": "quick",
        "model_path": str(ARM),
        "controller": "pd",
        "episodes": 1,
        "seed": 42,
        "mission": "hold",
        "profile_task": "track_ee",
        "kp": 40.0,
        "kd": 3.0,
        "test_friction": False,
        "test_impact": False,
        "sensor_noise_level": 0.0,
        "nominal_baseline": True,
        "ee_tracking_limit_m": 0.05,
        "saturation_frac_limit": 0.9,
    }
    payload.update(overrides)
    return RunSpec(**payload)


class RunSpecContractTest(unittest.TestCase):
    def test_round_trip_keeps_every_field(self) -> None:
        spec = _arm_spec()
        restored = RunSpec.from_json(spec.to_json())
        self.assertEqual(restored.to_dict(), spec.to_dict())
        self.assertEqual(restored.schema_version, 1)
        self.assertFalse(restored.initial_perturbation)
        self.assertEqual(json.loads(spec.to_json())["simulator"], "mujoco")

    def test_missing_optional_fields_keep_the_current_defaults(self) -> None:
        raw = _arm_spec(workflow="custom", episodes=2, nominal_baseline=False, test_friction=True).to_dict()
        for key in ("sensor_noise_level", "nominal_baseline", "initial_perturbation", "seed", "simulator"):
            raw.pop(key)
        restored = RunSpec.from_dict(raw)
        self.assertEqual(restored.sensor_noise_level, 0.0)
        self.assertFalse(restored.nominal_baseline)
        self.assertTrue(restored.initial_perturbation)
        self.assertEqual(restored.seed, 42)
        self.assertEqual(restored.simulator, "mujoco")

    def test_validation_rejects_contradictions_and_unknown_fields(self) -> None:
        with self.assertRaises(ValueError):
            _arm_spec(episodes=21).validate()
        with self.assertRaises(ValueError):
            _arm_spec(workflow="stress", episodes=50, nominal_baseline=False).validate()
        with self.assertRaises(ValueError):
            _arm_spec(simulator="gazebo").validate()
        with self.assertRaises(ValueError):
            _arm_spec(schema_version=2).validate()
        raw = _arm_spec().to_dict()
        raw["initial_perturbation"] = True
        with self.assertRaises(ValueError):
            RunSpec.from_dict(raw)
        raw = _arm_spec().to_dict()
        raw["solver"] = "Newton"
        with self.assertRaises(ValueError):
            RunSpec.from_dict(raw)
        with self.assertRaises(ValueError):
            _arm_spec(sensor_noise_level=-0.1).validate()

    def test_builtin_go2_spec_does_not_request_nominal_baseline(self) -> None:
        spec = RunSpec.builtin_go2(episodes=1)
        spec.validate()
        self.assertFalse(spec.nominal_baseline)
        self.assertTrue(spec.initial_perturbation)
        self.assertFalse(spec.test_friction)
        self.assertFalse(spec.test_impact)
        self.assertTrue(str(spec.profile_path).endswith("go2.json"))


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


class JobBuilderTest(QueueIsolation):
    def test_builder_enqueues_the_existing_job_record(self) -> None:
        job = build_simulation_job(_arm_spec(), start_runner=False)
        self.assertEqual(job["state"], "queued")
        self.assertEqual(len(job["id"]), 12)
        self.assertIn("--mode", job["argv"])
        self.assertEqual(job["argv"][job["argv"].index("--mode") + 1], "quick")
        self.assertIn("--nominal-baseline", job["argv"])
        self.assertEqual(job["argv"][job["argv"].index("--seed") + 1], "42")
        self.assertEqual(job["config"]["seed"], 42)
        self.assertEqual(job["config"]["run_spec"]["schema_version"], 1)
        self.assertEqual(job["config"]["run_spec"]["workflow"], "quick")
        stored = json.loads((job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["state"], "queued")
        self.assertEqual(stored["argv"], job["argv"])
        self.assertTrue((job_queue.job_dir(job["id"]) / "run_spec.json").is_file())

    def test_stress_spec_keeps_disturbances_and_omits_baseline(self) -> None:
        spec = _arm_spec(
            workflow="stress",
            episodes=100,
            test_friction=True,
            test_impact=True,
            sensor_noise_level=0.03,
            nominal_baseline=False,
        )
        job = build_simulation_job(spec, start_runner=False)
        self.assertNotIn("--nominal-baseline", job["argv"])
        self.assertNotIn("--nominal-friction", job["argv"])
        self.assertEqual(job["argv"][job["argv"].index("--sensor-noise") + 1], "0.03")
        self.assertEqual(job["argv"][job["argv"].index("--scenario") + 1], "default")
        self.assertEqual(job["config"]["episodes"], 100)
        self.assertFalse(job["config"]["nominal_baseline"])


class WorkerConfigurationTest(unittest.TestCase):
    def test_chunk_payload_overrides_process_globals_including_zero_force(self) -> None:
        saved = {
            name: getattr(s3, name)
            for name in (
                "SENSOR_NOISE_LEVEL",
                "NOMINAL_FRICTION",
                "SEED",
                "NOMINAL_BASELINE",
                "ACTIVE_FRICTION_RANGE",
                "ACTIVE_FORCE_RANGE",
            )
        }
        try:
            s3.ACTIVE_FORCE_RANGE = (-350.0, 350.0)
            s3.SENSOR_NOISE_LEVEL = 0.03
            jitter = s3.apply_chunk_configuration(
                {
                    "sensor_noise_level": 0.0,
                    "nominal_friction": True,
                    "friction_range": [0.05, 1.0],
                    "force_range": [0.0, 0.0],
                    "seed": 42,
                    "jitter": False,
                    "nominal_baseline": True,
                }
            )
            self.assertFalse(jitter)
            self.assertEqual(s3.ACTIVE_FORCE_RANGE, (0.0, 0.0))
            self.assertEqual(s3.SENSOR_NOISE_LEVEL, 0.0)
            self.assertTrue(s3.NOMINAL_FRICTION)
            self.assertTrue(s3.NOMINAL_BASELINE)
            self.assertEqual(s3.SEED, 42)
            jitter = s3.apply_chunk_configuration(
                {
                    "sensor_noise_level": 0.03,
                    "nominal_friction": False,
                    "friction_range": [0.05, 1.0],
                    "force_range": [-350.0, 350.0],
                    "seed": 42,
                    "jitter": True,
                    "nominal_baseline": False,
                }
            )
            self.assertTrue(jitter)
            self.assertEqual(s3.SENSOR_NOISE_LEVEL, 0.03)
            self.assertFalse(s3.NOMINAL_FRICTION)
            self.assertFalse(s3.NOMINAL_BASELINE)
            self.assertEqual(s3.ACTIVE_FORCE_RANGE, (-350.0, 350.0))
        finally:
            for name, value in saved.items():
                setattr(s3, name, value)

    def test_parallel_payload_carries_nominal_baseline(self) -> None:
        source = (ROOT / "step3_batch_stress.py").read_text(encoding="utf-8")
        self.assertIn('"nominal_baseline": bool(NOMINAL_BASELINE)', source)
        self.assertIn("def apply_chunk_configuration", source)


class CompatibilityTest(unittest.TestCase):
    def test_cli_help_still_lists_the_existing_flags(self) -> None:
        ran = subprocess.run(
            [sys.executable, str(ROOT / "step3_batch_stress.py"), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr[-400:])
        for flag in ("--mode", "--nominal-baseline", "--nominal-friction", "--sensor-noise", "--scenario", "--seed"):
            self.assertIn(flag, ran.stdout)

    def test_historical_report_still_has_the_stable_fields(self) -> None:
        payload = json.loads(HISTORICAL.read_text(encoding="utf-8"))
        for key in STABLE_REPORT_KEYS:
            self.assertIn(key, payload)
        self.assertIsInstance(payload["episodes"], list)
        self.assertGreater(len(payload["episodes"]), 0)

    def test_dashboard_submits_through_the_job_builder(self) -> None:
        button = SOURCE.split("def render_simulation_testing", 1)[1].split("def cached_failure_view", 1)[0]
        self.assertIn("RunSpec(", button)
        self.assertIn("build_simulation_job", button)
        self.assertNotIn("argv=simulation_command", SOURCE)
        self.assertIn("controller_is_trusted", SOURCE)

    def test_job_builder_and_dashboard_do_not_cycle(self) -> None:
        ran = subprocess.run(
            [
                sys.executable,
                "-c",
                "import application.job_builder, application.run_spec, dashboard.workspace",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr[-800:])

    def test_acceptance_script_runs_without_streamlit(self) -> None:
        ran = subprocess.run(
            [sys.executable, str(ROOT / "tests" / "sprint8_accept.py"), "quick"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ran.returncode, 0, (ran.stderr or ran.stdout)[-1200:])
        payload = json.loads(ran.stdout)
        self.assertFalse(payload["streamlit_imported"])
        self.assertEqual(payload["state"], "completed")
        self.assertTrue(payload["nominal_baseline"])
        self.assertEqual(payload["episodes"], 1)
        for key in STABLE_REPORT_KEYS:
            self.assertIn(key, payload["report_keys"])
