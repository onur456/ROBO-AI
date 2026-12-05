"""Stress campaigns and regression comparison on top of the existing batch runner."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import step3_batch_stress as batch
from application.campaign_summary import (
    STATUS_IMPROVED,
    STATUS_INCONCLUSIVE,
    STATUS_NO_CHANGE,
    STATUS_REGRESSION,
    regression_status,
    regression_text,
)
from roboai.cli import format_report, main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "tests" / "example.yaml"
STRESS = ROOT / "tests" / "stress.yaml"
PYTHON = sys.executable
RUN_SEED = 42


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


def _report_json(queue: Path, stdout: str) -> dict:
    job_id = _job_id(stdout)
    job = json.loads((queue / f"{job_id}.json").read_text(encoding="utf-8"))
    return json.loads(Path(job["report_path"]).read_text(encoding="utf-8"))


def _episode(index: int, *, failed: bool, reason: str | None, task: bool = True, safety: bool | None = None) -> dict:
    safety_failure = failed if safety is None else safety
    if task and not safety_failure:
        outcome = "success"
    elif not task and not safety_failure:
        outcome = "task_only"
    elif task and safety_failure:
        outcome = "safety_only"
    else:
        outcome = "both"
    return {
        "episode": index,
        "seed": RUN_SEED * 1_000_003 + index,
        "failed": failed,
        "fail_reason": reason,
        "task_success": task,
        "safety_failure": safety_failure,
        "outcome": outcome,
        "min_z": 0.2 + index * 0.01,
    }


def _run_report(rows: list[dict], **extra) -> dict:
    failures = [row for row in rows if row.get("failed")]
    reasons: dict[str, int] = {}
    for row in failures:
        key = str(row.get("fail_reason") or "unknown")
        reasons[key] = reasons.get(key, 0) + 1
    n = len(rows)
    n_task = sum(1 for row in rows if row.get("task_success"))
    n_safety = sum(1 for row in rows if row.get("safety_failure"))
    report = {
        "n_episodes": n,
        "n_failures": len(failures),
        "failure_rate": len(failures) / n,
        "n_task_success": n_task,
        "task_success_rate": n_task / n,
        "n_safety_failure": n_safety,
        "safety_failure_rate": n_safety / n,
        "fail_reasons": reasons,
        "episodes": rows,
        "robot_model": "simple_arm",
        "mission": "hold",
        "controller": "pd",
    }
    report.update(extra)
    return report


class CampaignSummaryTest(unittest.TestCase):
    def test_stress_config_validates(self) -> None:
        ran = _run("validate", "--config", str(STRESS))
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertIn("Workflow: stress", ran.stdout)
        self.assertIn("Episodes: 100", ran.stdout)

    def test_import_does_not_load_streamlit(self) -> None:
        ran = subprocess.run(
            [
                PYTHON,
                "-c",
                "import sys; import roboai.cli; import application.campaign_summary; "
                "raise SystemExit(1 if 'streamlit' in sys.modules else 0)",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr)

    def test_episode_id_is_stamped_without_replacing_metrics(self) -> None:
        report = {
            "job_id": "abc",
            "controller": "pd",
            "episodes": [{"episode": 3, "seed": 99, "min_z": 0.21, "episode_id": "keep"}],
        }
        batch.stamp_report_episodes(report)
        self.assertEqual(report["episodes"][0]["episode_id"], "keep")
        self.assertEqual(report["episodes"][0]["min_z"], 0.21)
        fresh = {"job_id": "abc", "episodes": [{"episode": 3, "seed": 99}]}
        batch.stamp_report_episodes(fresh)
        self.assertEqual(fresh["episodes"][0]["episode_id"], "abc:3")

    def test_a_failed_chunk_keeps_the_finished_episodes(self) -> None:
        good = {
            "episode": 1,
            "seed": 11,
            "failed": False,
            "task_success": True,
            "safety_failure": False,
            "outcome": "success",
            "min_z": 0.24,
        }
        finished = batch.summarize_episode_lists(40.0, 3.0, [good], [], [], [], [1.0], [0.0])
        broken = batch._chunk_error_part(
            {"specs": [(2, 0.4, 0.0)], "kp": 40.0, "kd": 3.0},
            RuntimeError("boom"),
        )
        merged = batch.merge_batch_parts([finished, broken], 40.0, 3.0)
        by_id = {row["episode"]: row for row in merged["episodes"]}
        self.assertEqual(set(by_id), {1, 2})
        self.assertEqual(by_id[1]["min_z"], 0.24)
        self.assertTrue(str(by_id[2]["error"]).startswith("RuntimeError"))
        self.assertNotIn("min_z", by_id[2])
        self.assertIsNone(by_id[2].get("task_success"))
        self.assertEqual(merged["n_episode_errors"], 1)
        self.assertEqual(merged["n_episodes"], 2)

    def test_partial_text_does_not_fill_missing_metrics(self) -> None:
        text = format_report(
            {
                "n_episodes": 2,
                "episodes": [
                    {
                        "episode": 1,
                        "seed": 1,
                        "task_success": True,
                        "safety_failure": False,
                        "outcome": "success",
                        "failed": False,
                        "min_z": 0.25,
                    },
                    {"episode": 2, "seed": 2, "error": "RuntimeError: boom"},
                ],
                "n_episode_errors": 1,
                "fail_reasons": {},
            }
        )
        self.assertIn("Completed: 1", text)
        self.assertIn("Episode errors: 1", text)
        self.assertIn("min_z: min 0.25 max 0.25", text)
        self.assertNotIn("min 0 max 0", text)

    def test_failure_classifications_and_aggregation_use_stored_counts(self) -> None:
        rows = [
            _episode(1, failed=False, reason=None),
            _episode(2, failed=True, reason="fall", task=True),
            _episode(3, failed=False, reason="ee_tracking_error", task=False, safety=False),
            _episode(4, failed=True, reason="stance_loss", task=False, safety=True),
        ]
        report = _run_report(rows)
        text = format_report(report)
        self.assertIn("Task success: 2", text)
        self.assertIn("Safety failures: 2", text)
        self.assertIn("fall 1", text)
        self.assertIn("stance_loss 1", text)
        self.assertIn("Completed: 4", text)
        self.assertAlmostEqual(report["task_success_rate"], 0.5)
        self.assertAlmostEqual(report["failure_rate"], 0.5)


class RegressionStatusTest(unittest.TestCase):
    def test_identical_runs_are_not_a_change(self) -> None:
        rows = [_episode(i, failed=False, reason=None) for i in range(1, 7)]
        text = regression_text(_run_report(rows), _run_report(rows), baseline_id="base", candidate_id="next")
        self.assertIn(f"Regression status:\n  {STATUS_NO_CHANGE}", text)
        self.assertIn("New failure modes:", text)
        self.assertIn("  none", text)

    def test_a_paired_worsening_is_a_regression(self) -> None:
        base = [_episode(i, failed=False, reason=None) for i in range(1, 7)]
        worse = [_episode(i, failed=True, reason="fall") for i in range(1, 7)]
        text = regression_text(_run_report(base), _run_report(worse), baseline_id="base", candidate_id="worse")
        self.assertIn(f"Regression status:\n  {STATUS_REGRESSION}", text)
        self.assertIn("fall", text.split("New failure modes:")[1])
        self.assertIn("Change: ", text)

    def test_a_paired_improvement_is_improved(self) -> None:
        base = [_episode(i, failed=True, reason="stance_loss") for i in range(1, 7)]
        better = [_episode(i, failed=False, reason=None) for i in range(1, 7)]
        text = regression_text(_run_report(base), _run_report(better), baseline_id="base", candidate_id="better")
        self.assertIn(f"Regression status:\n  {STATUS_IMPROVED}", text)
        self.assertIn("Disappeared failure modes:", text)
        self.assertIn("stance_loss", text.split("Disappeared failure modes:")[1])

    def test_fewer_than_five_pairs_is_inconclusive(self) -> None:
        base = [_episode(1, failed=False, reason=None)]
        worse = [_episode(1, failed=True, reason="fall")]
        text = regression_text(_run_report(base), _run_report(worse), baseline_id="base", candidate_id="one")
        self.assertIn(f"Regression status:\n  {STATUS_INCONCLUSIVE}", text)
        self.assertNotIn(f"Regression status:\n  {STATUS_REGRESSION}", text)

    def test_different_models_are_warned_and_still_compared(self) -> None:
        rows = [_episode(i, failed=False, reason=None) for i in range(1, 7)]
        left = _run_report(rows, robot_model="arm", mission="hold", model_sha256="aaa")
        right = _run_report(rows, robot_model="go2", mission="walk", model_sha256="bbb")
        text = regression_text(left, right, baseline_id="arm", candidate_id="go2")
        self.assertIn("Different robot models", text)
        self.assertIn("Different missions", text)
        self.assertIn("p_mcnemar=", text)
        self.assertIn("p_holm=", text)
        self.assertIn("Shared seeds: 6", text)
        self.assertIn(f"Regression status:\n  {STATUS_NO_CHANGE}", text)

    def test_matching_model_hashes_skip_the_path_warning(self) -> None:
        rows = [_episode(i, failed=False, reason=None) for i in range(1, 7)]
        left = _run_report(rows, robot_model=r"C:\jobs\a\simple_arm.urdf", model_sha256="same-hash")
        right = _run_report(rows, robot_model=r"C:\jobs\b\simple_arm.urdf", model_sha256="same-hash")
        text = regression_text(left, right, baseline_id="a", candidate_id="b")
        self.assertNotIn("Different robot models", text)
        copied = regression_text(
            _run_report(rows, robot_model=r"C:\jobs\a\simple_arm.urdf"),
            _run_report(rows, robot_model=r"C:\jobs\b\simple_arm.urdf"),
            baseline_id="a",
            candidate_id="b",
        )
        self.assertNotIn("Different robot models", copied)

    def test_an_old_episode_record_still_compares(self) -> None:
        def old(fail_on: int, reason: str) -> dict:
            rows = []
            for index in range(1, 7):
                failed = index == fail_on
                rows.append(
                    {
                        "episode": index,
                        "seed": 1000 + index,
                        "failed": failed,
                        "fail_fall": failed,
                        "fail_stance_loss": False,
                        "fail_reason": reason if failed else None,
                    }
                )
            return {
                "n_episodes": 6,
                "n_failures": 1,
                "failure_rate": 1 / 6,
                "fail_reasons": {reason: 1},
                "episodes": rows,
                "robot_model": "go2",
            }

        text = regression_text(old(1, "fall"), old(2, "stance_loss"), baseline_id="old-a", candidate_id="old-b")
        self.assertIn("Task success rate:", text)
        self.assertIn("not recorded", text)
        self.assertIn("fall", text)
        self.assertIn("stance_loss", text)
        self.assertIn(f"Regression status:\n  {STATUS_NO_CHANGE}", text)
        from paired_compare import compare_runs

        self.assertEqual(
            STATUS_NO_CHANGE,
            regression_status(compare_runs(old(1, "fall"), old(2, "stance_loss"))),
        )

    def test_compare_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            good = root / "good.json"
            rows = [_episode(i, failed=False, reason=None) for i in range(1, 7)]
            good.write_text(json.dumps(_run_report(rows)), encoding="utf-8")
            same = main(["compare", str(good), str(good)])
            self.assertEqual(same, 0)
            missing = main(["compare", str(good), str(root / "missing.json")])
            self.assertEqual(missing, 2)
            broken = root / "broken.json"
            broken.write_text("{", encoding="utf-8")
            damaged = main(["compare", str(good), str(broken)])
            self.assertEqual(damaged, 1)


class RealCampaignTest(unittest.TestCase):
    def test_one_and_ten_episode_campaigns_keep_seeds_and_repeat(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = root / "jobs-a"
            second = root / "jobs-b"
            ran_a = _run("test", "--config", str(EXAMPLE), "--queue-dir", str(first), "--wait")
            ran_b = _run("test", "--config", str(EXAMPLE), "--queue-dir", str(second), "--wait")
            self.assertEqual(ran_a.returncode, 0, ran_a.stderr[-800:])
            self.assertEqual(ran_b.returncode, 0, ran_b.stderr[-800:])
            self.assertNotIn("Robo AI Stress Test", ran_a.stdout)
            report_a = _report_json(first, ran_a.stdout)
            report_b = _report_json(second, ran_b.stdout)
            self.assertEqual(report_a["simulator"], "MuJoCo 4.0.1")
            self.assertEqual(len(report_a["episodes"]), 1)
            episode_a = report_a["episodes"][0]
            episode_b = report_b["episodes"][0]
            self.assertEqual(episode_a["seed"], RUN_SEED * 1_000_003 + 1)
            self.assertEqual(episode_b["seed"], episode_a["seed"])
            self.assertEqual(episode_b["min_z"], episode_a["min_z"])
            self.assertTrue(episode_a.get("episode_id"))
            self.assertEqual(episode_a["outcome"] in {"success", "task_only", "safety_only", "both"}, True)
            compared = _run(
                "compare",
                _job_id(ran_a.stdout),
                _job_id(ran_b.stdout),
                "--queue-dir",
                str(first),
            )
            # The second job lives in another queue, so compare the report files.
            file_compare = _run(
                "compare",
                str(Path(json.loads((first / f"{_job_id(ran_a.stdout)}.json").read_text(encoding="utf-8"))["report_path"])),
                str(Path(json.loads((second / f"{_job_id(ran_b.stdout)}.json").read_text(encoding="utf-8"))["report_path"])),
            )
            self.assertEqual(file_compare.returncode, 0, file_compare.stderr)
            self.assertIn(f"Regression status:\n  {STATUS_INCONCLUSIVE}", file_compare.stdout)
            ten_config = root / "ten.yaml"
            ten_config.write_text(EXAMPLE.read_text(encoding="utf-8").replace("episodes: 1", "episodes: 10"), encoding="utf-8")
            ten_queue = root / "jobs-ten"
            ten = _run("test", "--config", str(ten_config), "--queue-dir", str(ten_queue), "--wait")
            self.assertEqual(ten.returncode, 0, ten.stderr[-800:])
            ten_report = _report_json(ten_queue, ten.stdout)
            seeds = [row["seed"] for row in ten_report["episodes"]]
            self.assertEqual(seeds, [RUN_SEED * 1_000_003 + index for index in range(1, 11)])
            self.assertEqual(len(set(seeds)), 10)
            self.assertEqual(len({row["episode_id"] for row in ten_report["episodes"]}), 10)
            self.assertIn("Completed: 10", ten.stdout)
            self.assertEqual(compared.returncode, 2)

    def test_one_hundred_episode_mujoco_campaign(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            queue = Path(folder) / "jobs"
            ran = _run("test", "--config", str(STRESS), "--queue-dir", str(queue), "--wait")
            self.assertEqual(ran.returncode, 0, ran.stderr[-1200:])
            self.assertIn("Robo AI Stress Test", ran.stdout)
            self.assertIn("Episodes: 100", ran.stdout)
            self.assertIn("Completed: 100", ran.stdout)
            report = _report_json(queue, ran.stdout)
            self.assertEqual(report.get("simulator"), "MuJoCo 4.0.1")
            self.assertEqual(report["n_episodes"], 100)
            self.assertEqual(len(report["episodes"]), 100)
            seeds = [row["seed"] for row in report["episodes"]]
            self.assertEqual(len(set(seeds)), 100)
            self.assertEqual(seeds, [RUN_SEED * 1_000_003 + index for index in range(1, 101)])
            for row in report["episodes"]:
                self.assertTrue(row.get("episode_id"))
                self.assertIn(row.get("outcome"), {"success", "task_only", "safety_only", "both"})
                self.assertIn("seed", row)
                self.assertIsNotNone(row.get("task_success"))
                self.assertIsNotNone(row.get("safety_failure"))
            self.assertIn("n_task_success", report)
            self.assertIn("n_safety_failure", report)
            self.assertIn("failure_rate", report)
            self.assertIsInstance(report.get("fail_reasons"), dict)
            self.assertGreaterEqual(int(report.get("n_workers") or 1), 1)
            self.assertTrue(report.get("used_process_pool"))
            shown = _run("report", _job_id(ran.stdout), "--queue-dir", str(queue))
            self.assertEqual(shown.returncode, 0, shown.stderr)
            self.assertIn("Episodes: 100", shown.stdout)
            self.assertIn("Task success:", shown.stdout)
            self.assertIn("Failure classifications:", shown.stdout)
