"""Enqueue a real MuJoCo job without importing Streamlit.

Usage:
    python tests/sprint8_accept.py quick
    python tests/sprint8_accept.py custom
    python tests/sprint8_accept.py stress
    python tests/sprint8_accept.py builtin
    python tests/sprint8_accept.py all
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import application.job_builder as job_builder
import job_queue
from application.run_spec import RunSpec

ARM = ROOT / "models" / "simple_arm.urdf"


def _spec(kind: str) -> RunSpec:
    if kind == "builtin":
        return RunSpec.builtin_go2(episodes=1)
    common = {
        "model_path": str(ARM),
        "mission": "hold",
        "profile_task": "track_ee",
        "kp": 40.0,
        "kd": 3.0,
        "ee_tracking_limit_m": 0.05,
        "saturation_frac_limit": 0.9,
        "seed": 42,
        "simulator": "mujoco",
    }
    if kind == "quick":
        return RunSpec(
            workflow="quick",
            controller="pd",
            episodes=1,
            test_friction=False,
            test_impact=False,
            sensor_noise_level=0.0,
            nominal_baseline=True,
            **common,
        )
    if kind == "custom":
        return RunSpec(
            workflow="custom",
            controller="pd",
            episodes=1,
            test_friction=True,
            test_impact=True,
            sensor_noise_level=0.0,
            nominal_baseline=False,
            **common,
        )
    if kind == "stress":
        return RunSpec(
            workflow="stress",
            controller="pd",
            episodes=100,
            test_friction=True,
            test_impact=True,
            sensor_noise_level=0.03,
            nominal_baseline=False,
            **common,
        )
    raise SystemExit(f"Unknown acceptance kind: {kind}")


def _run_one(kind: str) -> dict:
    spec = _spec(kind)
    job = job_builder.build_simulation_job(spec, start_runner=False)
    ran = subprocess.run(job["argv"], cwd=ROOT, capture_output=True, text=True, check=False)
    if ran.returncode != 0:
        sys.stderr.write((ran.stderr or ran.stdout)[-2000:])
        raise SystemExit(ran.returncode or 1)
    stored = json.loads((job_queue.QUEUE_DIR / f"{job['id']}.json").read_text(encoding="utf-8"))
    stored["state"] = "running"
    stored["pid"] = None
    job_queue.save_job(stored)
    job_queue.pump_once()
    finished = {item["id"]: item for item in job_queue.list_jobs()}[job["id"]]
    report = json.loads(Path(finished["report_path"]).read_text(encoding="utf-8"))
    return {
        "kind": kind,
        "job_id": finished["id"],
        "state": finished["state"],
        "error": finished.get("error"),
        "episodes": report.get("n_episodes"),
        "nominal_baseline": report.get("nominal_baseline"),
        "scenario": report.get("scenario"),
        "controller": report.get("controller"),
        "failure_rate": report.get("failure_rate"),
        "report_path": finished.get("report_path"),
        "report_keys": sorted(report.keys()),
        "streamlit_imported": "streamlit" in sys.modules,
    }


def main(argv: list[str]) -> int:
    if "streamlit" in sys.modules:
        sys.stderr.write("streamlit was imported\n")
        return 1
    kind = argv[1] if len(argv) > 1 else "quick"
    kinds = ["quick", "custom", "stress", "builtin"] if kind == "all" else [kind]
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        job_queue.QUEUE_DIR = root / "jobs"
        job_queue.LOCK_PATH = root / "jobs.lock"
        job_queue.LAST_COMPLETED_PATH = root / "last_completed.json"
        results = [_run_one(item) for item in kinds]
    payload = results[0] if len(results) == 1 else results
    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    failed = [item for item in results if item["state"] != "completed" or item["streamlit_imported"]]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
