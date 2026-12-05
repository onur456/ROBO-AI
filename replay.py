"""Experiment manifest and a comparison of two finished reports.

Matching seeds are recorded. They are not treated as a deterministic match.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

EXACT_FIELDS = (
    "outcome",
    "failed",
    "task_success",
    "safety_failure",
    "seed",
    "controller_version",
    "simulator",
)
FLOAT_FIELDS = (
    "min_z",
    "final_z",
    "z_end",
    "saturation_frac",
    "max_abs_roll",
    "max_abs_pitch",
    "contact_slip_m",
    "y_end",
)
CLOSE_REL = 1e-5
CLOSE_ABS = 1e-6
STATE_NOTE = (
    "Full simulation-state identity is not verified. "
    "Stored results do not include the MuJoCo trajectory of qpos, qvel, actuator state, and time."
)
OUTCOME_FIELDS = ("outcome", "failed", "task_success", "safety_failure")
CONFIG_FIELDS = ("seed", "scenario", "controller", "sensor_noise_level")


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def asset_names(model_path: str | None) -> list[str]:
    if not model_path:
        return []
    path = Path(model_path)
    if not path.is_file():
        return []
    folder = path.parent
    if not folder.is_dir():
        return []
    names = [
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file()
    ]
    names.sort()
    return names


def asset_hashes(model_path: str | None) -> dict[str, str | None]:
    if not model_path:
        return {}
    folder = Path(model_path).parent
    return {name: file_sha256(folder / name) for name in asset_names(model_path)}


def _enum_name(module, enum_name: str, value: int) -> str:
    enum = getattr(module, enum_name, None)
    if enum is not None:
        for name in dir(enum):
            if name.startswith("_"):
                continue
            try:
                if int(getattr(enum, name)) == value:
                    return name
            except (TypeError, ValueError):
                continue
    return str(value)


def model_settings(model_path: str | None) -> dict:
    """Compiled solver settings. This is not a saved mjData state."""
    blank = {
        "timestep": None,
        "solver": None,
        "iterations": None,
        "ls_iterations": None,
        "tolerance": None,
        "integrator": None,
    }
    path = Path(model_path) if model_path else None
    if path is None or not path.is_file():
        return blank
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(path))
    except Exception:
        return blank
    return {
        "timestep": float(model.opt.timestep),
        "solver": _enum_name(mujoco, "mjtSolver", int(model.opt.solver)),
        "iterations": int(model.opt.iterations),
        "ls_iterations": int(model.opt.ls_iterations),
        "tolerance": float(model.opt.tolerance),
        "integrator": _enum_name(mujoco, "mjtIntegrator", int(model.opt.integrator)),
    }


CONTINUATION_NOTE = (
    "Reproducible from reset. MuJoCo qpos, qvel, actuator state, and time at the "
    "failure step are not stored, so this is not an exact mid-episode continuation."
)


def build_manifest(job: dict, report: dict) -> dict:
    config = dict(job.get("config") or {})
    model = str(config.get("model") or report.get("robot_model") or "")
    version = report.get("controller_version") or config.get("controller_version")
    if not isinstance(version, str) or not version.strip():
        version = "unknown"
    simulator = report.get("simulator")
    if not isinstance(simulator, str) or not simulator.strip():
        simulator = "unknown"
    settings = model_settings(model)
    friction = report.get("friction_configuration") if isinstance(report.get("friction_configuration"), dict) else {}
    nominal = config.get("nominal_friction")
    if nominal is None:
        nominal = friction.get("nominal")
    noise = config.get("sensor_noise_level")
    if noise is None:
        noise = report.get("sensor_noise_level")
    return {
        "model_path": model,
        "model_sha256": file_sha256(Path(model)) if model else None,
        "asset_names": asset_names(model),
        "asset_hashes": asset_hashes(model),
        "controller": report.get("controller") or config.get("controller"),
        "controller_version": version,
        "controller_configuration": {
            "kp": config.get("kp") if config.get("kp") is not None else report.get("kp"),
            "kd": config.get("kd") if config.get("kd") is not None else report.get("kd"),
        },
        "simulator": simulator,
        "timestep": settings["timestep"],
        "solver": settings["solver"],
        "solver_iterations": settings["iterations"],
        "solver_ls_iterations": settings["ls_iterations"],
        "solver_tolerance": settings["tolerance"],
        "integrator": settings["integrator"],
        "seed": report.get("seed", config.get("seed")),
        "scenario": config.get("scenario") or report.get("scenario"),
        "nominal_friction": nominal,
        "sensor_noise_level": noise,
        "external_forces": report.get("external_force_configuration"),
        "domain_randomization": report.get("domain_randomization"),
        "mission": config.get("mission") or report.get("mission"),
        "episodes": config.get("episodes") if config.get("episodes") is not None else report.get("n_episodes"),
        "replay_of": config.get("replay_of"),
        "initial_state": {
            "captured": False,
            "qpos": None,
            "qvel": None,
        },
        "reproduction": "reset",
        "exact_continuation": False,
        "continuation": CONTINUATION_NOTE,
    }


def _load_report(path: str | None) -> tuple[dict | None, str | None]:
    if not path or not Path(path).is_file():
        return None, "Replay unavailable: a report file is missing."
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Replay unavailable: {exc}"
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        return None, "Replay unavailable: the report has no episode list."
    return payload, None


def _numbers_close(left: float, right: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=CLOSE_REL, abs_tol=CLOSE_ABS)


def _enabled_map(config: dict) -> dict:
    rows = config.get("parameters") if isinstance(config, dict) else None
    if not isinstance(rows, list):
        return {}
    return {
        str(row.get("name")): bool(row.get("enabled"))
        for row in rows
        if isinstance(row, dict) and row.get("name")
    }


def _parameter_map(episode: dict) -> dict:
    domain = episode.get("domain") if isinstance(episode, dict) else None
    rows = domain.get("parameters") if isinstance(domain, dict) else None
    if not isinstance(rows, list):
        return {}
    return {str(row.get("name")): row for row in rows if isinstance(row, dict) and row.get("name")}


def _sample_status(left: list, right: list) -> str:
    recorded = False
    for before, after in zip(left, right):
        original = _parameter_map(before)
        replay = _parameter_map(after)
        if not original and not replay:
            continue
        if not original or not replay:
            return "not_recorded"
        recorded = True
        names = set(original) | set(replay)
        for name in names:
            old = original.get(name) or {}
            new = replay.get(name) or {}
            if old.get("sampled") != new.get("sampled") or old.get("applied") != new.get("applied"):
                return "different"
            if old.get("status") != new.get("status") and (old.get("status") or new.get("status")):
                return "different"
    return "match" if recorded else "not_recorded"


def _config_status(original: dict, replay: dict) -> str:
    seen = False
    for field in CONFIG_FIELDS:
        if field not in original and field not in replay:
            continue
        seen = True
        if original.get(field) != replay.get(field):
            return "different"
    left = original.get("domain_randomization") if isinstance(original.get("domain_randomization"), dict) else {}
    right = replay.get("domain_randomization") if isinstance(replay.get("domain_randomization"), dict) else {}
    if left or right:
        seen = True
        if _enabled_map(left) != _enabled_map(right):
            return "different"
    return "match" if seen else "not_recorded"


def _outcome_status(left: list, right: list) -> str:
    for before, after in zip(left, right):
        for field in OUTCOME_FIELDS:
            if field not in before and field not in after:
                continue
            if before.get(field) != after.get(field):
                return "different"
    return "match"


def _comparison_detail(outcome: str, physical: str, samples: str, configuration: str) -> str:
    return (
        f"Outcomes {outcome}. "
        f"Physical metrics {physical}. "
        f"Parameter samples {samples}. "
        f"Configuration {configuration}. "
        f"{STATE_NOTE}"
    )


def compare_reports(original_path: str | None, replay_path: str | None) -> dict:
    """Separate outcome, metric, sample, and configuration matches.

    Seed equality is not the verdict. Full trajectory identity is not claimed.
    """
    blank = {
        "simulation_state": "unavailable",
        "simulation_state_note": STATE_NOTE,
    }
    original, error = _load_report(original_path)
    if error:
        return {"verdict": "unavailable", "detail": error, **blank}
    replay, error = _load_report(replay_path)
    if error:
        return {"verdict": "unavailable", "detail": error, **blank}
    left = original["episodes"]
    right = replay["episodes"]
    if len(left) != len(right):
        return {
            "verdict": "different",
            "detail": f"Episode count {len(left)} then {len(right)}. {STATE_NOTE}",
            "outcome": "different",
            "physical_metrics": "not_recorded",
            "parameter_samples": "not_recorded",
            "configuration": _config_status(original, replay),
            **blank,
        }
    exact = True
    close = True
    notes: list[str] = []
    for index, (before, after) in enumerate(zip(left, right), start=1):
        for field in EXACT_FIELDS:
            if before.get(field) != after.get(field):
                exact = False
                close = False
                notes.append(f"episode {index} {field}")
        for field in FLOAT_FIELDS:
            if field not in before and field not in after:
                continue
            try:
                old = float(before[field])
                new = float(after[field])
            except (TypeError, ValueError):
                if before.get(field) != after.get(field):
                    exact = False
                    close = False
                    notes.append(f"episode {index} {field}")
                continue
            if old != new:
                exact = False
                if not _numbers_close(old, new):
                    close = False
                    notes.append(f"episode {index} {field}")
    outcome = _outcome_status(left, right)
    samples = _sample_status(left, right)
    configuration = _config_status(original, replay)
    if exact:
        physical = "match"
    elif close:
        physical = "close"
    else:
        physical = "different"
    if samples == "different":
        exact = False
        close = False
        notes.append("parameter samples")
    if exact:
        verdict = "exact"
    elif close:
        verdict = "close"
    else:
        verdict = "different"
    detail = _comparison_detail(outcome, physical, samples.replace("_", " "), configuration.replace("_", " "))
    if notes and verdict == "different":
        detail = f"{detail} Fields: {', '.join(notes[:6])}."
    return {
        "verdict": verdict,
        "detail": detail,
        "outcome": outcome,
        "physical_metrics": physical,
        "parameter_samples": samples,
        "configuration": configuration,
        **blank,
    }


def replay_block(job: dict) -> str | None:
    """Why a completed job cannot be run again. None means the files are still there."""
    from controller_policy import controller_is_trusted

    state = str(job.get("state") or "")
    if state not in {"completed", "done"}:
        return "Replay unavailable: the job is not completed."
    config = dict(job.get("config") or {})
    spec = str(config.get("controller") or "")
    if not spec:
        return "Replay unavailable: the job has no stored controller."
    allowed, reason = controller_is_trusted(spec)
    if not allowed:
        return f"Replay unavailable: {reason}"
    model = str(config.get("model") or "")
    if not model or not Path(model).is_file():
        return "Replay unavailable: the robot model file is missing."
    if not job.get("argv"):
        return "Replay unavailable: the original command was not stored."
    return None
