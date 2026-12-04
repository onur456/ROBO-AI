"""Project file for the command-line interface.

The file is not a second RunSpec. It records the workflow and the paths an
engineer edits. ``project_to_run_spec`` is the only conversion into the
simulation contract. JSON is the canonical format. A flat YAML subset is
accepted so a config can be written without adding a dependency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from application.run_spec import (
    BUILT_IN_CONTROLLERS,
    MISSIONS,
    PROFILE_TASKS,
    SCHEMA_VERSION,
    SIMULATOR,
    WORKFLOWS,
    RunSpec,
)

ROOT = Path(__file__).resolve().parents[1]
PROJECT_NAMES = ("roboai.json", "roboai.yaml", "roboai.yml")

PROJECT_FIELDS = (
    "schema_version",
    "simulator",
    "workflow",
    "model",
    "profile",
    "controller",
    "controller_path",
    "episodes",
    "seed",
    "mission",
    "profile_task",
    "kp",
    "kd",
    "test_friction",
    "test_impact",
    "test_noise",
    "sensor_noise_level",
    "nominal_baseline",
    "target_height",
    "ee_tracking_limit_m",
    "saturation_frac_limit",
    "target_xyz",
    "walk_distance_m",
)


@dataclass
class ProjectCheck:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    spec: RunSpec | None = None


def default_project() -> tuple[dict, list[str]]:
    """A quick arm run when ``models/simple_arm.urdf`` is present."""
    notes: list[str] = []
    model = ROOT / "models" / "simple_arm.urdf"
    document = {
        "schema_version": SCHEMA_VERSION,
        "simulator": SIMULATOR,
        "workflow": "quick",
        "model": "models/simple_arm.urdf" if model.is_file() else None,
        "controller": "pd",
        "mission": "hold",
        "profile_task": "track_ee",
        "episodes": 1,
        "seed": 42,
        "kp": 40.0,
        "kd": 3.0,
        "test_friction": False,
        "test_impact": False,
        "test_noise": False,
        "nominal_baseline": True,
        "ee_tracking_limit_m": 0.05,
        "saturation_frac_limit": 0.9,
    }
    if not model.is_file():
        notes.append(
            "No compatible model was found at models/simple_arm.urdf. "
            "Set model to an existing .xml or .urdf file before validate or test. "
            "workflow builtin_go2 uses configs/go2.json and does not create a model."
        )
    return document, notes


def find_project(start: Path | None = None) -> Path | None:
    folder = Path.cwd() if start is None else Path(start)
    for name in PROJECT_NAMES:
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def load_project(path: Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        payload = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        payload = _load_flat_yaml(text)
    else:
        raise ValueError(f"Config must be .json, .yaml, or .yml: {path}")
    if not isinstance(payload, dict):
        raise ValueError("Project config must be a mapping.")
    return payload


def dump_project(document: dict) -> str:
    return json.dumps(document, indent=2) + "\n"


def project_to_run_spec(document: dict, *, config_path: Path) -> RunSpec:
    """Apply workflow rules, then build a RunSpec. Does not enqueue a job."""
    _reject_unknown(document)
    workflow = str(document.get("workflow") or "")
    if workflow not in WORKFLOWS:
        raise ValueError(f"Unknown simulation mode: {workflow or '(missing)'}")
    filled = _with_workflow_defaults(document, workflow)
    _reject_workflow_conflicts(document, workflow)
    if workflow == "builtin_go2":
        profile = filled.get("profile") or str(ROOT / "configs" / "go2.json")
        spec = RunSpec(
            workflow="builtin_go2",
            profile_path=str(_resolve_path(str(profile), config_path)),
            controller="pd",
            episodes=int(filled["episodes"]),
            seed=int(filled["seed"]),
            mission="hold",
            profile_task="stance",
            test_friction=False,
            test_impact=False,
            sensor_noise_level=0.0,
            nominal_baseline=False,
            simulator=str(filled.get("simulator") or SIMULATOR),
            schema_version=int(filled.get("schema_version") or SCHEMA_VERSION),
        )
        spec.validate()
        return spec
    model = filled.get("model")
    spec = RunSpec(
        workflow=workflow,
        episodes=int(filled["episodes"]),
        model_path=None if model in (None, "") else str(_resolve_path(str(model), config_path)),
        simulator=str(filled.get("simulator") or SIMULATOR),
        schema_version=int(filled.get("schema_version") or SCHEMA_VERSION),
        controller=str(filled.get("controller") or "pd"),
        seed=int(filled.get("seed") if filled.get("seed") is not None else 42),
        mission=str(filled.get("mission") or "hold"),
        profile_task=filled.get("profile_task"),
        kp=filled.get("kp"),
        kd=filled.get("kd"),
        test_friction=bool(filled.get("test_friction")),
        test_impact=bool(filled.get("test_impact")),
        sensor_noise_level=float(filled.get("sensor_noise_level") or 0.0),
        nominal_baseline=bool(filled.get("nominal_baseline")),
        target_height=filled.get("target_height"),
        ee_tracking_limit_m=filled.get("ee_tracking_limit_m"),
        saturation_frac_limit=filled.get("saturation_frac_limit"),
        target_xyz=filled.get("target_xyz"),
        walk_distance_m=filled.get("walk_distance_m"),
    )
    spec.validate()
    return spec


def validate_project(document: dict, *, config_path: Path) -> ProjectCheck:
    """Check the file, the model, and the built-in controller. Does not enqueue."""
    check = ProjectCheck()
    try:
        _reject_unknown(document)
        if document.get("controller_path") or str(document.get("controller") or "").lower().endswith(".py"):
            from controller_policy import BLOCKED_REASON

            check.errors.append("Custom Python controllers are not supported. " + BLOCKED_REASON)
            return check
        spec = project_to_run_spec(document, config_path=config_path)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        check.errors.append(str(exc))
        return check
    check.spec = spec
    if spec.simulator != SIMULATOR:
        check.errors.append(f"Unsupported simulator: {spec.simulator}")
    from controller_policy import controller_is_trusted

    allowed, reason = controller_is_trusted(spec.controller)
    if not allowed:
        check.errors.append(reason)
        return check
    if spec.workflow == "builtin_go2":
        impulse = _check_builtin(spec, check)
    else:
        impulse = _check_model_package(spec, check)
    if check.errors:
        return check
    _check_mission(spec, check)
    _check_capabilities(spec, check, impulse or "base")
    return check


def _check_builtin(spec: RunSpec, check: ProjectCheck) -> str | None:
    profile_path = Path(spec.profile_path or "")
    if not profile_path.is_file():
        check.errors.append(f"Profile file not found: {profile_path}")
        return
    try:
        from robot_package import PackageError, validate_profile
        from robot_profile import RobotProfile

        profile = RobotProfile(profile_path)
        validate_profile(profile)
    except (OSError, ValueError, PackageError) as exc:
        check.errors.append(str(exc))
        return
    model = Path(str(profile.raw.get("model_path") or profile.model_path))
    if not model.is_file():
        check.errors.append(f"Built-in Go2 model was not found: {model}")
        return None
    return str(profile.raw.get("impulse_mode") or "base")


def _check_model_package(spec: RunSpec, check: ProjectCheck) -> str | None:
    model = Path(spec.model_path or "")
    if not spec.model_path or not model.is_file():
        check.errors.append(
            f"Model file not found: {model}. Set model to an existing .xml or .urdf file."
        )
        return
    try:
        from robot_package import PackageError, build_package

        package = build_package(
            model,
            spec.profile_task,
            target_height=spec.target_height,
            ee_tracking_limit_m=spec.ee_tracking_limit_m,
            saturation_frac_limit=spec.saturation_frac_limit,
            kp=spec.kp,
            kd=spec.kd,
        )
    except (OSError, PackageError, ValueError) as exc:
        check.errors.append(str(exc))
        return None
    return str(package.get("impulse_mode") or "none")


def _check_mission(spec: RunSpec, check: ProjectCheck) -> None:
    from controllers import make_controller, require_task_support

    controller = spec.controller
    mission = spec.mission
    if mission in ("walk", "reach") and controller in ("pd", "stance_shift"):
        check.warnings.append(
            f"Mission {mission} with controller {controller} is executed by the built-in {mission} controller."
        )
        controller = mission
    try:
        policy = make_controller(controller, 40.0 if spec.kp is None else float(spec.kp), 3.0 if spec.kd is None else float(spec.kd))
        require_task_support(policy, mission)
    except ValueError as exc:
        check.errors.append(str(exc))


def _check_capabilities(spec: RunSpec, check: ProjectCheck, impulse: str) -> None:
    from domain_randomization import model_capabilities

    capabilities = model_capabilities(impulse)
    impact = capabilities["external_impact"]
    if spec.test_impact and not impact["supported"]:
        check.warnings.append("External impact is unsupported on this model. " + str(impact["reason"]))
    if spec.nominal_baseline:
        check.warnings.append(
            "Nominal baseline keeps original mass, unperturbed joints, nominal friction, "
            "no impact, and no sensor noise."
        )


def _with_workflow_defaults(document: dict, workflow: str) -> dict:
    filled = dict(document)
    filled.setdefault("schema_version", SCHEMA_VERSION)
    filled.setdefault("simulator", SIMULATOR)
    filled.setdefault("seed", 42)
    filled.setdefault("controller", "pd")
    filled.setdefault("mission", "hold")
    if workflow == "quick":
        filled.setdefault("episodes", 1)
        filled.setdefault("test_friction", False)
        filled.setdefault("test_impact", False)
        filled.setdefault("test_noise", False)
        filled.setdefault("sensor_noise_level", 0.0)
        filled.setdefault("nominal_baseline", True)
        filled.setdefault("profile_task", "track_ee")
    elif workflow == "stress":
        filled.setdefault("episodes", 100)
        filled.setdefault("controller", "pd")
        filled.setdefault("test_friction", True)
        filled.setdefault("test_impact", True)
        filled.setdefault("test_noise", True)
        filled.setdefault("nominal_baseline", False)
        filled.setdefault("profile_task", "track_ee")
    elif workflow == "custom":
        filled.setdefault("episodes", 1)
        filled.setdefault("test_friction", True)
        filled.setdefault("test_impact", True)
        filled.setdefault("test_noise", True)
        filled.setdefault("nominal_baseline", False)
    elif workflow == "builtin_go2":
        filled.setdefault("episodes", 1)
        filled.setdefault("test_friction", False)
        filled.setdefault("test_impact", False)
        filled.setdefault("test_noise", False)
        filled.setdefault("nominal_baseline", False)
        filled.setdefault("mission", "hold")
        filled.setdefault("profile_task", "stance")
        filled.setdefault("controller", "pd")
    if "sensor_noise_level" not in filled:
        from step3_batch_stress import SENSOR_NOISE_WHEN_ENABLED

        filled["sensor_noise_level"] = float(SENSOR_NOISE_WHEN_ENABLED) if filled.get("test_noise") else 0.0
    return filled


def _reject_workflow_conflicts(document: dict, workflow: str) -> None:
    """Refuse a file that would disagree with the named workflow."""
    if workflow == "quick":
        expected = {
            "test_friction": False,
            "test_impact": False,
            "test_noise": False,
            "nominal_baseline": True,
            "sensor_noise_level": 0.0,
        }
        _expect(document, expected, "Quick Test")
    elif workflow == "stress":
        if "controller" in document and str(document["controller"]) != "pd":
            raise ValueError("Stress Test uses the pd controller.")
        if document.get("nominal_baseline") is True:
            raise ValueError("Stress Test does not use nominal baseline.")
        _expect_noise(document)
    elif workflow == "custom":
        if document.get("nominal_baseline") is True:
            raise ValueError("Custom Test does not use nominal baseline. Quick Test does.")
        _expect_noise(document)
    elif workflow == "builtin_go2":
        expected = {
            "test_friction": False,
            "test_impact": False,
            "test_noise": False,
            "nominal_baseline": False,
            "controller": "pd",
            "mission": "hold",
        }
        _expect(document, expected, "Built-in Go2")


def _expect(document: dict, expected: dict, label: str) -> None:
    for key, value in expected.items():
        if key not in document:
            continue
        if document[key] != value:
            raise ValueError(f"{label} requires {key}={value}.")


def _expect_noise(document: dict) -> None:
    if "sensor_noise_level" not in document or "test_noise" not in document:
        return
    from step3_batch_stress import SENSOR_NOISE_WHEN_ENABLED

    wanted = float(SENSOR_NOISE_WHEN_ENABLED) if document.get("test_noise") else 0.0
    if float(document["sensor_noise_level"]) != wanted:
        raise ValueError(
            f"sensor_noise_level must be {wanted} when test_noise is {bool(document.get('test_noise'))}."
        )


def _reject_unknown(document: dict) -> None:
    if int(document.get("schema_version") or SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported project schema_version: {document.get('schema_version')}")
    unknown = sorted(set(document) - set(PROJECT_FIELDS))
    if unknown:
        raise ValueError(f"Unknown project fields: {unknown}")
    simulator = document.get("simulator", SIMULATOR)
    if simulator != SIMULATOR:
        raise ValueError(f"Unsupported simulator: {simulator}")
    mission = document.get("mission", "hold")
    if mission not in MISSIONS:
        raise ValueError(f"Unknown mission: {mission}")
    task = document.get("profile_task", None)
    if task is not None and task not in PROFILE_TASKS:
        raise ValueError(f"Unknown profile task: {task}")
    controller = document.get("controller", "pd")
    if controller not in BUILT_IN_CONTROLLERS and not str(controller).lower().endswith(".py"):
        raise ValueError(f"Unknown built-in controller: {controller}")


def _resolve_path(value: str, config_path: Path) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        return raw
    beside = (Path(config_path).parent / raw).resolve()
    if beside.is_file():
        return beside
    return (ROOT / raw).resolve()


def _load_flat_yaml(text: str) -> dict:
    """Read the flat project files this CLI writes. Not a general YAML parser."""
    payload: dict = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if line[:1].isspace() or stripped.startswith("-"):
            raise ValueError(f"Line {line_number}: only a flat mapping is supported.")
        if ":" not in stripped:
            raise ValueError(f"Line {line_number}: expected key: value.")
        key, raw_value = stripped.split(":", 1)
        name = key.strip()
        if not name:
            raise ValueError(f"Line {line_number}: missing key.")
        payload[name] = _yaml_scalar(raw_value.strip(), line_number)
    return payload


def _yaml_scalar(value: str, line_number: int):
    if value in {"", "null", "~"}:
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_yaml_scalar(part.strip(), line_number) for part in inner.split(",")]
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    try:
        if any(mark in value for mark in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value
