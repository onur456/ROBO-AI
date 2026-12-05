"""Command-line init, validate, test, and report."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import job_queue
from application.project_config import load_project, project_to_run_spec, validate_project
from roboai.cli import cmd_test, main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "tests" / "example.yaml"
PYTHON = sys.executable


class _TtyInput(io.StringIO):
    def isatty(self) -> bool:
        return True


def _run(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, "-m", "roboai", *args],
        cwd=cwd or ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class CliStartTest(unittest.TestCase):
    def test_import_does_not_load_streamlit(self) -> None:
        ran = subprocess.run(
            [
                PYTHON,
                "-c",
                "import sys; import roboai.cli; raise SystemExit(1 if 'streamlit' in sys.modules else 0)",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr)
        help_run = _run("--help")
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertIn("init", help_run.stdout)
        self.assertIn("validate", help_run.stdout)
        self.assertIn("test", help_run.stdout)
        self.assertIn("report", help_run.stdout)
        missing = _run()
        self.assertEqual(missing.returncode, 2)

    def test_step3_help_still_runs(self) -> None:
        ran = subprocess.run(
            [PYTHON, str(ROOT / "step3_batch_stress.py"), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr[-400:])
        self.assertIn("--nominal-baseline", ran.stdout)


class InitValidateTest(unittest.TestCase):
    def test_init_writes_a_config_that_validates(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            code = main(["init", "--dir", str(root), "--non-interactive"])
            self.assertEqual(code, 0)
            path = root / "roboai.json"
            self.assertTrue(path.is_file())
            document = load_project(path)
            spec = project_to_run_spec(document, config_path=path)
            self.assertEqual(spec.workflow, "quick")
            self.assertTrue(spec.nominal_baseline)
            self.assertEqual(spec.controller, "pd")
            check = validate_project(document, config_path=path)
            self.assertEqual(check.errors, [])

    def test_init_does_not_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "roboai.json"
            original = '{"keep": true}\n'
            path.write_text(original, encoding="utf-8")
            code = main(["init", "--dir", str(root), "--non-interactive"])
            self.assertEqual(code, 2)
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_init_answer_n_keeps_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "roboai.json"
            original = '{"keep": true}\n'
            path.write_text(original, encoding="utf-8")
            before = path.read_bytes()
            with patch("sys.stdin", _TtyInput("n\n")):
                code = main(["init", "--dir", str(root)])
            self.assertEqual(code, 2)
            self.assertEqual(path.read_bytes(), before)

    def test_init_empty_answer_keeps_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "roboai.json"
            original = '{"keep": true}\n'
            path.write_text(original, encoding="utf-8")
            before = path.read_bytes()
            with patch("sys.stdin", _TtyInput("\n")):
                code = main(["init", "--dir", str(root)])
            self.assertEqual(code, 2)
            self.assertEqual(path.read_bytes(), before)

    def test_init_eof_keeps_the_file_without_a_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "roboai.json"
            original = '{"keep": true}\n'
            path.write_text(original, encoding="utf-8")
            ran = subprocess.run(
                [PYTHON, "-m", "roboai", "init", "--dir", str(root)],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ran.returncode, 2, ran.stderr)
            self.assertNotIn("Traceback", ran.stderr)
            self.assertNotIn("EOFError", ran.stderr)
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            empty = subprocess.run(
                [PYTHON, "-m", "roboai", "init", "--dir", str(root)],
                cwd=ROOT,
                input="",
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(empty.returncode, 2, empty.stderr)
            self.assertNotIn("Traceback", empty.stderr)
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_init_force_replaces_without_a_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "roboai.json"
            path.write_text('{"keep": true}\n', encoding="utf-8")
            ran = subprocess.run(
                [PYTHON, "-m", "roboai", "init", "--dir", str(root), "--force"],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ran.returncode, 0, ran.stderr)
            self.assertNotIn("Traceback", ran.stderr)
            self.assertNotIn("Overwrite?", ran.stdout)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn('"keep"', text)
            self.assertIn("simple_arm", text)

    def test_validate_rejects_an_unknown_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.yaml"
            path.write_text(
                "schema_version: 1\nsimulator: mujoco\nworkflow: banana\ncontroller: pd\n",
                encoding="utf-8",
            )
            ran = _run("validate", "--config", str(path))
            self.assertEqual(ran.returncode, 1)
            self.assertIn("Unknown simulation mode", ran.stderr)

    def test_validate_rejects_a_missing_model(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing.yaml"
            path.write_text(
                "\n".join(
                    [
                        "schema_version: 1",
                        "simulator: mujoco",
                        "workflow: quick",
                        "model: models/missing-robot.urdf",
                        "controller: pd",
                        "mission: hold",
                        "profile_task: track_ee",
                        "episodes: 1",
                        "test_friction: false",
                        "test_impact: false",
                        "test_noise: false",
                        "nominal_baseline: true",
                        "sensor_noise_level: 0.0",
                    ]
                ),
                encoding="utf-8",
            )
            ran = _run("validate", "--config", str(path))
            self.assertEqual(ran.returncode, 1)
            self.assertIn("Model file not found", ran.stderr)

    def test_validate_rejects_a_python_controller(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "python.yaml"
            path.write_text(
                "schema_version: 1\nsimulator: mujoco\nworkflow: custom\ncontroller: evil.py\n",
                encoding="utf-8",
            )
            ran = _run("validate", "--config", str(path))
            self.assertEqual(ran.returncode, 1)
            self.assertIn("not supported", ran.stderr.lower())

    def test_example_config_validates(self) -> None:
        ran = _run("validate", "--config", str(EXAMPLE))
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertIn("Valid:", ran.stdout)
        self.assertIn("Workflow: quick", ran.stdout)


class JobCommandTest(unittest.TestCase):
    def test_test_builds_the_quick_spec_and_calls_the_job_builder(self) -> None:
        seen: dict = {}

        def fake(spec, *, start_runner=True):
            seen["spec"] = spec
            seen["start_runner"] = start_runner
            return {"id": "abc123456789", "state": "queued"}

        with tempfile.TemporaryDirectory() as folder:
            args_config = str(EXAMPLE)
            with patch("application.job_builder.build_simulation_job", fake):
                code = cmd_test(
                    type("Args", (), {"config": args_config, "queue_dir": str(Path(folder) / "jobs"), "wait": False})()
                )
        self.assertEqual(code, 0)
        self.assertEqual(seen["spec"].workflow, "quick")
        self.assertEqual(seen["spec"].episodes, 1)
        self.assertEqual(seen["spec"].controller, "pd")
        self.assertTrue(seen["spec"].nominal_baseline)
        self.assertFalse(seen["spec"].test_friction)
        self.assertFalse(seen["spec"].test_impact)
        self.assertEqual(seen["spec"].sensor_noise_level, 0.0)
        self.assertFalse(seen["start_runner"])

    def test_no_wait_enqueues_a_real_job_record(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            jobs = Path(folder) / "jobs"
            ran = _run("test", "--config", str(EXAMPLE), "--queue-dir", str(jobs), "--no-wait")
            self.assertEqual(ran.returncode, 0, ran.stderr)
            self.assertIn("Job ", ran.stdout)
            records = list(jobs.glob("*.json"))
            self.assertEqual(len(records), 1)
            job = json.loads(records[0].read_text(encoding="utf-8"))
            self.assertEqual(job["state"], "queued")
            self.assertEqual(job["config"]["run_spec"]["workflow"], "quick")
            self.assertIn("--nominal-baseline", job["argv"])
            self.assertTrue(any(part.endswith("step3_batch_stress.py") for part in job["argv"]))
            self.assertFalse(Path(job["report_path"]).is_file())

    def test_wait_runs_mujoco_and_report_reads_the_job(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            jobs = Path(folder) / "jobs"
            ran = _run("test", "--config", str(EXAMPLE), "--queue-dir", str(jobs), "--wait")
            self.assertEqual(ran.returncode, 0, (ran.stderr or ran.stdout)[-1200:])
            job_id = next(line.split()[1] for line in ran.stdout.splitlines() if line.startswith("Job "))
            self.assertIn("Task success:", ran.stdout)
            self.assertIn("Safety failures:", ran.stdout)
            self.assertIn("State: completed", ran.stdout)
            report = _run("report", job_id, "--queue-dir", str(jobs))
            self.assertEqual(report.returncode, 0, report.stderr)
            self.assertIn(f"Job {job_id}", report.stdout)
            self.assertIn("State: completed", report.stdout)
            self.assertIn("Task success:", report.stdout)
            self.assertIn("Safety failures:", report.stdout)
            self.assertIn("Report:", report.stdout)
            stored = json.loads((jobs / f"{job_id}.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["state"], "completed")
            self.assertTrue(Path(stored["report_path"]).is_file())

    def test_report_reads_a_historical_file_and_a_missing_id(self) -> None:
        historical = ROOT / "reports" / "check_go2_walk_safety.json"
        ran = _run("report", str(historical))
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertIn("Task success:", ran.stdout)
        self.assertIn("Safety failures:", ran.stdout)
        self.assertNotIn("not recorded", ran.stdout)
        missing = _run("report", "does-not-exist")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("No job or report found", missing.stderr)

    def test_report_of_a_queued_job_does_not_invent_metrics(self) -> None:
        previous = (job_queue.QUEUE_DIR, job_queue.LOCK_PATH, job_queue.LAST_COMPLETED_PATH, job_queue.PID_PATH)
        try:
            with tempfile.TemporaryDirectory() as folder:
                jobs = Path(folder) / "jobs"
                jobs.mkdir()
                job_queue.QUEUE_DIR = jobs
                job_queue.LOCK_PATH = Path(folder) / "jobs.lock"
                job_queue.LAST_COMPLETED_PATH = Path(folder) / "last_completed.json"
                job_queue.PID_PATH = Path(folder) / "runner.pid"
                queued = _run("test", "--config", str(EXAMPLE), "--queue-dir", str(jobs), "--no-wait")
                self.assertEqual(queued.returncode, 0, queued.stderr)
                job_id = next(line.split()[1] for line in queued.stdout.splitlines() if line.startswith("Job "))
                report = _run("report", job_id, "--queue-dir", str(jobs))
                self.assertEqual(report.returncode, 2)
                self.assertIn("not ready", report.stdout)
                self.assertNotIn("Task success:", report.stdout)
        finally:
            (
                job_queue.QUEUE_DIR,
                job_queue.LOCK_PATH,
                job_queue.LAST_COMPLETED_PATH,
                job_queue.PID_PATH,
            ) = previous
