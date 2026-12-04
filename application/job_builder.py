"""Build and enqueue a simulation job from a RunSpec.

This module does not import Streamlit and does not read session state.
The argv shape matches the dashboard jobs that already call
``step3_batch_stress.py --mode quick``.
"""

from __future__ import annotations

import ast
import json
import shutil
import sys
from pathlib import Path

from application.run_spec import RunSpec

ROOT = Path(__file__).resolve().parents[1]


def disturbance_plan(test_friction: bool, test_impact: bool) -> dict:
    """Friction and impact are independent. Impact uses the full ±350 N range."""
    from step3_batch_stress import FRICTION_RANGE, LATERAL_FORCE_RANGE

    friction = bool(test_friction)
    impact = bool(test_impact)
    return {
        "scenario": "default" if impact else "slip_only",
        "nominal_friction": not friction,
        "friction_range": None if not friction else tuple(FRICTION_RANGE),
        "force_range": tuple(LATERAL_FORCE_RANGE) if impact else (0.0, 0.0),
    }


def simulation_command(
    config_path: Path,
    episodes: int,
    scenario: str,
    controller: str,
    report_path: Path,
    mission: str = "hold",
    sensor_noise_level: float = 0.0,
    nominal_friction: bool = False,
    job_id: str | None = None,
    nominal_baseline: bool = False,
    seed: int = 42,
) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "step3_batch_stress.py"),
        "--mode",
        "quick",
        "--config",
        str(config_path),
        "--episodes",
        str(int(episodes)),
        "--scenario",
        scenario,
        "--controller",
        controller,
        "--task",
        mission,
        "--sensor-noise",
        str(float(sensor_noise_level)),
        "--report",
        str(report_path),
        "--seed",
        str(int(seed)),
    ]
    if nominal_friction or nominal_baseline:
        command.append("--nominal-friction")
    if nominal_baseline:
        command.append("--nominal-baseline")
    if job_id:
        command.extend(["--job-id", str(job_id)])
    return command


def write_uploaded_profile(
    model_path: Path,
    dest: Path,
    task: str | None = None,
    *,
    target_height: float | None = None,
    ee_tracking_limit_m: float | None = None,
    saturation_frac_limit: float | None = None,
    kp: float | None = None,
    kd: float | None = None,
    target_xyz: list[float] | None = None,
    walk_distance_m: float | None = None,
    sensor_noise_level: float | None = None,
) -> Path:
    """Profile JSON the batch runner already understands."""
    from robot_package import build_package

    payload = build_package(
        model_path,
        task,
        target_height=target_height,
        ee_tracking_limit_m=ee_tracking_limit_m,
        saturation_frac_limit=saturation_frac_limit,
        kp=kp,
        kd=kd,
    )
    if target_xyz is not None:
        payload["target_xyz"] = [float(value) for value in target_xyz]
    if walk_distance_m is not None:
        payload["walk_distance_m"] = float(walk_distance_m)
    if sensor_noise_level is not None:
        payload["sensor_noise_level"] = float(sensor_noise_level)
    if ee_tracking_limit_m is not None:
        payload["tolerance_m"] = float(ee_tracking_limit_m)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def controller_version_from_source(controller_path: Path) -> str:
    """A version string written in the file. Anything else is unknown."""
    try:
        tree = ast.parse(controller_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return "unknown"
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        methods = {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
        if "act" not in methods:
            continue
        for item in node.body:
            target = None
            value = None
            if isinstance(item, ast.Assign) and len(item.targets) == 1:
                target = item.targets[0]
                value = item.value
            elif isinstance(item, ast.AnnAssign):
                target = item.target
                value = item.value
            if not isinstance(target, ast.Name) or target.id != "version":
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.strip():
                return value.value.strip()
    return "unknown"


def controller_spec_for(controller_path: Path) -> str:
    """``file.py:Name`` for a class with act() or a compute() function."""
    try:
        tree = ast.parse(controller_path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        raise ValueError(f"Controller file is not valid Python: {exc}") from exc
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
            if "act" in methods:
                return f"{controller_path.resolve()}:{node.name}"
        if isinstance(node, ast.FunctionDef) and node.name == "compute":
            return f"{controller_path.resolve()}:compute"
    raise ValueError(
        "Controller file needs a class with act() or a function named compute()."
    )


def builtin_controller_version(name: str, kp: float | None, kd: float | None) -> str:
    from controllers import controller_version_of, make_controller

    policy = make_controller(name, 40.0 if kp is None else float(kp), 3.0 if kd is None else float(kd))
    version = controller_version_of(policy)
    return version if version != "unknown" else "unknown"


def build_simulation_job(run_spec: RunSpec | dict, *, start_runner: bool = True) -> dict:
    """Validate a RunSpec, build the existing queue record, and enqueue it."""
    spec = run_spec if isinstance(run_spec, RunSpec) else RunSpec.from_dict(run_spec)
    spec.validate()
    if spec.workflow == "builtin_go2":
        return _enqueue_builtin(spec, start_runner=start_runner)
    return _enqueue_model(spec, start_runner=start_runner)


def _resolve_controller(spec: RunSpec) -> tuple[str, str, Path | None]:
    from controller_policy import controller_is_trusted

    controller_copy_source = None
    if spec.controller_path:
        path = Path(spec.controller_path)
        chosen = controller_spec_for(path)
        allowed, reason = controller_is_trusted(chosen)
        if not allowed:
            raise ValueError(reason)
        version = controller_version_from_source(path)
        controller_copy_source = path
        return chosen, version, controller_copy_source
    chosen = str(spec.controller or "pd")
    allowed, reason = controller_is_trusted(chosen)
    if not allowed:
        raise ValueError(reason)
    return chosen, builtin_controller_version(chosen, spec.kp, spec.kd), None


def _enqueue_model(spec: RunSpec, *, start_runner: bool) -> dict:
    import job_queue
    from robot_package import validate_profile
    from robot_profile import RobotProfile

    chosen, controller_version, controller_path = _resolve_controller(spec)
    job_id = job_queue.new_job_id()
    folder = job_queue.job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        source = Path(spec.model_path or "").resolve()
        robot_dest = folder / "robot"
        shutil.copytree(source.parent, robot_dest)
        model_copy = robot_dest / source.name
        controller_copy = None
        if controller_path is not None:
            controller_copy = folder / controller_path.name
            shutil.copy2(controller_path, controller_copy)
        profile_path = write_uploaded_profile(
            model_copy,
            folder / "profile.json",
            spec.profile_task,
            target_height=spec.target_height,
            ee_tracking_limit_m=spec.ee_tracking_limit_m,
            saturation_frac_limit=spec.saturation_frac_limit,
            kp=spec.kp,
            kd=spec.kd,
            target_xyz=spec.target_xyz,
            walk_distance_m=spec.walk_distance_m,
            sensor_noise_level=spec.sensor_noise_level,
        )
        validate_profile(RobotProfile(profile_path))
        (folder / "run_spec.json").write_text(spec.to_json(), encoding="utf-8")
        report = folder / "report.json"
        plan = disturbance_plan(spec.test_friction, spec.test_impact)
        recorded_noise = 0.0 if spec.nominal_baseline else float(spec.sensor_noise_level)
        job = job_queue.blank_job(
            job_id=job_id,
            episodes=int(spec.episodes),
            argv=simulation_command(
                profile_path,
                int(spec.episodes),
                plan["scenario"],
                chosen,
                report,
                spec.mission,
                float(spec.sensor_noise_level),
                bool(plan["nominal_friction"]) or bool(spec.nominal_baseline),
                job_id,
                bool(spec.nominal_baseline),
                int(spec.seed),
            ),
            report_path=report,
            progress_path=folder / "progress.json",
            log_path=folder / "log.txt",
            label=source.name,
            config={
                "controller": chosen,
                "controller_file": None if controller_copy is None else str(controller_copy),
                "controller_version": controller_version,
                "mission": spec.mission,
                "task": spec.profile_task,
                "episodes": int(spec.episodes),
                "scenario": plan["scenario"],
                "nominal_friction": bool(plan["nominal_friction"]),
                "sensor_noise_level": recorded_noise,
                "nominal_baseline": bool(spec.nominal_baseline),
                "kp": None if spec.kp is None else float(spec.kp),
                "kd": None if spec.kd is None else float(spec.kd),
                "seed": int(spec.seed),
                "model": str(model_copy),
                "target_xyz": spec.target_xyz,
                "walk_distance_m": spec.walk_distance_m,
                "run_spec": spec.to_dict(),
            },
        )
        return job_queue.enqueue_record(job, start_runner=start_runner)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _enqueue_builtin(spec: RunSpec, *, start_runner: bool) -> dict:
    """Use the shipped profile in place. The package is not copied or rebuilt."""
    import job_queue

    profile_path = Path(spec.profile_path or "")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    model = Path(str(profile.get("model_path") or ""))
    if not model.is_file():
        raise ValueError(f"Built-in Go2 model was not found: {model}")
    chosen, controller_version, _source = _resolve_controller(spec)
    job_id = job_queue.new_job_id()
    folder = job_queue.job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / "report.json"
    plan = disturbance_plan(spec.test_friction, spec.test_impact)
    try:
        (folder / "run_spec.json").write_text(spec.to_json(), encoding="utf-8")
        recorded_noise = 0.0 if spec.nominal_baseline else float(spec.sensor_noise_level)
        job = job_queue.blank_job(
            job_id=job_id,
            episodes=int(spec.episodes),
            argv=simulation_command(
                profile_path,
                int(spec.episodes),
                plan["scenario"],
                chosen,
                report,
                spec.mission,
                float(spec.sensor_noise_level),
                bool(plan["nominal_friction"]) or bool(spec.nominal_baseline),
                job_id,
                bool(spec.nominal_baseline),
                int(spec.seed),
            ),
            report_path=report,
            progress_path=folder / "progress.json",
            log_path=folder / "log.txt",
            label=profile_path.name,
            config={
                "controller": chosen,
                "controller_version": controller_version,
                "mission": spec.mission,
                "task": spec.profile_task or "stance",
                "episodes": int(spec.episodes),
                "scenario": plan["scenario"],
                "nominal_friction": bool(plan["nominal_friction"]),
                "sensor_noise_level": recorded_noise,
                "kp": float(profile.get("kp") or 40.0),
                "kd": float(profile.get("kd") or 3.0),
                "seed": int(spec.seed),
                "model": str(model),
                "config_path": str(profile_path),
                "run_spec": spec.to_dict(),
            },
        )
        return job_queue.enqueue_record(job, start_runner=start_runner)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
