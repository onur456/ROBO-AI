"""Swappable Go2 stance-controller interface.

The step command is computed here. Sensor noise and bias, command hold,
delay, and the torque limit stay outside, in the episode loop.

Spec: ``pd``, ``stance_shift``, ``path/to/file.py:Name``, or ``package.module:Name``.
Workers receive the spec string; the controller object is created inside the process.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Protocol

import numpy as np

STANCE_SHIFT_RAD = 0.20
CONTROLLER_NAMES = ("pd", "stance_shift", "walk", "reach")
CONTROLLER_IMPORT_ROOT: str | None = None
_ATTR_CACHE: dict[tuple[str, str, int], object] = {}


class StanceController(Protocol):
    name: str

    def reset(self) -> None:
        """Reset internal state before an episode."""

    def act(
        self,
        obs: dict,
        step: int,
        dt: float,
        task_action,
    ) -> np.ndarray:
        """Actuator command. task_action is the task goal, or a joint-target array."""


class JointPDController:
    """Current joint PD: kp * (q_target - q) - kd * v.

    task_action may be the joint target array, or a dict with key q.
    """

    accepts_task_action = True
    tasks = ("hold",)
    version = "pd-1"

    def __init__(self, kp: float, kd: float, name: str = "pd", q_shift: float = 0.0):
        self.kp = float(kp)
        self.kd = float(kd)
        self.name = name
        self.q_shift = float(q_shift)

    def reset(self) -> None:
        return None

    def _target_q(self, task_action) -> np.ndarray:
        if isinstance(task_action, dict):
            if task_action.get("q") is None:
                raise ValueError("task_action for a joint PD controller needs q")
            return np.asarray(task_action["q"], dtype=float)
        return np.asarray(task_action, dtype=float)

    def act(
        self,
        obs: dict,
        step: int,
        dt: float,
        task_action,
    ) -> np.ndarray:
        del step, dt
        q = np.asarray(obs["q"], dtype=float)
        v = np.asarray(obs["v"], dtype=float)
        target = self._target_q(task_action) + self.q_shift
        return self.kp * (target - q) - self.kd * v


class StanceShiftController(JointPDController):
    """The same PD, with the target stance shifted by a constant angle."""

    version = "stance-shift-1"

    def __init__(self, kp: float, kd: float, shift: float = STANCE_SHIFT_RAD):
        super().__init__(kp, kd, name="stance_shift", q_shift=float(shift))


class CallableController:
    """Wrapper around compute(obs, step, dt, target_qpos)."""

    def __init__(self, fn, name: str, kp: float, kd: float):
        self.fn = fn
        self.name = name
        self.kp = float(kp)
        self.kd = float(kd)

    def reset(self) -> None:
        return None

    def act(
        self,
        obs: dict,
        step: int,
        dt: float,
        target_qpos: np.ndarray,
    ) -> np.ndarray:
        try:
            return self.fn(obs, step, dt, target_qpos)
        except TypeError as exc:
            raise TypeError(
                f"controller function {self.name!r} was not called as "
                f"compute(obs, step, dt, target_qpos): {exc}"
            ) from exc


def _spec_parts(spec: str) -> tuple[str, str | None]:
    text = str(spec).strip()
    if not text:
        raise ValueError(
            "empty controller spec: expected pd, stance_shift, "
            "path.py:Name, or module:Name"
        )
    if text in CONTROLLER_NAMES:
        return text, None
    if ":" not in text:
        if text.endswith(".py"):
            return text, "__auto__"
        known = ", ".join(CONTROLLER_NAMES)
        raise ValueError(
            f"invalid controller spec {text!r}: missing ':'. "
            f"Expected {known}, path.py:ClassOrFunction, or module:Attr"
        )
    location, attr = text.rsplit(":", 1)
    location = location.strip().strip('"').strip("'")
    attr = attr.strip()
    if not location or not attr:
        raise ValueError(
            f"invalid controller spec {text!r}: "
            "both a location and an attribute name are required (for example file.py:MyController)"
        )
    if not attr.isidentifier():
        raise ValueError(
            f"invalid controller attribute name {attr!r} in spec {text!r}"
        )
    return location, attr


def _looks_like_file(location: str) -> bool:
    if location.endswith(".py") or "/" in location or "\\" in location:
        return True
    return Path(location).expanduser().is_file()


def _load_file_module(path: Path):
    resolved = Path(path).resolve()
    mtime = int(resolved.stat().st_mtime_ns)
    module_name = f"external_controller_{abs(hash((str(resolved), mtime)))}"
    loaded = importlib.util.spec_from_file_location(module_name, resolved)
    if loaded is None or loaded.loader is None:
        raise ValueError(f"could not read controller file: {resolved}")
    module = importlib.util.module_from_spec(loaded)
    try:
        loaded.loader.exec_module(module)
    except Exception as exc:
        raise ValueError(
            f"could not load controller file {resolved}: {type(exc).__name__}: {exc}"
        ) from exc
    return module


def _infer_controller_attr(module) -> str:
    """One class with act(), or a compute() function, when the spec is a bare .py path."""
    classes = [
        name
        for name, obj in vars(module).items()
        if inspect.isclass(obj)
        and obj.__module__ == module.__name__
        and callable(getattr(obj, "act", None))
    ]
    if len(classes) == 1:
        return classes[0]
    compute = getattr(module, "compute", None)
    if callable(compute):
        return "compute"
    raise ValueError(
        f"controller file {getattr(module, '__file__', '')} needs one class with act() "
        "or a function named compute()"
    )


def canonical_controller_spec(spec: str) -> str:
    """Built-in name, absolute path.py:Attr, or module:Attr."""
    location, attr = _spec_parts(spec)
    if attr == "__auto__":
        path = Path(location).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file():
            raise ValueError(f"controller file not found: {path}")
        loaded = _load_file_module(path.resolve())
        attr = _infer_controller_attr(loaded)
        return f"{path.resolve()}:{attr}"
    if attr is None:
        return location
    if _looks_like_file(location):
        path = Path(location).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file():
            raise ValueError(
                f"controller file not found: {path} "
                f"(spec {location}:{attr})"
            )
        return f"{path.resolve()}:{attr}"
    return f"{location}:{attr}"


def _path_entry(entry: str) -> Path:
    if entry in ("", "."):
        return Path.cwd()
    return Path(entry)


def locate_module_root(module_name: str) -> str:
    """sys.path directory from which the module is imported."""
    try:
        found = importlib.util.find_spec(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"controller module not found: {module_name!r} ({exc}). "
            "Add the module directory to sys.path or pass path.py:Name"
        ) from exc
    origin = None if found is None else getattr(found, "origin", None)
    if found is None or not origin or origin == "namespace":
        raise ValueError(
            f"controller module not found: {module_name!r}. "
            "Add the module directory to sys.path or pass path.py:Name"
        )
    origin_path = Path(origin).resolve()
    matches: list[str] = []
    for entry in sys.path:
        try:
            entry_path = _path_entry(entry).resolve()
        except OSError:
            continue
        try:
            origin_path.relative_to(entry_path)
        except ValueError:
            continue
        matches.append(str(entry_path))
    if matches:
        matches.sort(key=len, reverse=True)
        return matches[0]
    parts = module_name.split(".")
    up = len(parts) if origin_path.name == "__init__.py" else len(parts) - 1
    return str(origin_path.parents[up])


def apply_import_root(root: str | None) -> None:
    """Add the module directory to sys.path of the current process, including a worker."""
    global CONTROLLER_IMPORT_ROOT
    if not root:
        return
    folder = str(Path(root).resolve())
    CONTROLLER_IMPORT_ROOT = folder
    if folder not in sys.path:
        sys.path.insert(0, folder)


def prepare_controller_spec(spec: str) -> tuple[str, str | None]:
    """Canonical spec and import directory for workers."""
    global CONTROLLER_IMPORT_ROOT
    canonical = canonical_controller_spec(spec)
    location, attr = _spec_parts(canonical)
    if attr is None or _looks_like_file(location):
        CONTROLLER_IMPORT_ROOT = None
        return canonical, None
    root = locate_module_root(location)
    apply_import_root(root)
    module = importlib.import_module(location)
    if not hasattr(module, attr):
        raise ValueError(f"module {location!r} has no attribute {attr!r}")
    return canonical, root


def _load_attribute(location: str, attr: str):
    if _looks_like_file(location):
        path = Path(location).expanduser()
        if not path.is_file():
            raise ValueError(
                f"controller file not found: {path} "
                f"(spec {location}:{attr})"
            )
        resolved = path.resolve()
        mtime = int(resolved.stat().st_mtime_ns)
        key = (str(resolved), attr, mtime)
        cached = _ATTR_CACHE.get(key)
        if cached is not None:
            return cached
        module_name = f"external_controller_{abs(hash(key))}"
        loaded = importlib.util.spec_from_file_location(module_name, resolved)
        if loaded is None or loaded.loader is None:
            raise ValueError(f"could not read controller file: {resolved}")
        module = importlib.util.module_from_spec(loaded)
        try:
            loaded.loader.exec_module(module)
        except Exception as exc:
            raise ValueError(
                f"could not load controller file {resolved}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not hasattr(module, attr):
            raise ValueError(
                f"file {resolved} has no attribute {attr!r}"
            )
        obj = getattr(module, attr)
        _ATTR_CACHE[key] = obj
        return obj
    key = (location, attr, 0)
    cached = _ATTR_CACHE.get(key)
    if cached is not None:
        return cached
    apply_import_root(CONTROLLER_IMPORT_ROOT)
    try:
        module = importlib.import_module(location)
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"controller module not found: {location!r} ({exc}). "
            "For a file, pass path.py:Name"
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"could not import controller module {location!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not hasattr(module, attr):
        raise ValueError(f"module {location!r} has no attribute {attr!r}")
    obj = getattr(module, attr)
    _ATTR_CACHE[key] = obj
    return obj


def _is_policy_callable(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    params = [p for name, p in sig.parameters.items() if name != "self"]
    names = [
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if names and names[0] in {"obs", "observation", "state"}:
        return True
    required = [
        p
        for p in params
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(required) >= 4:
        return True
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params) and len(names) >= 4:
        return True
    return False


def _call_with_gains(fn, kp: float, kd: float, label: str):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(kp, kd)
    params = [p for name, p in sig.parameters.items() if name != "self"]
    names = {p.name for p in params}
    required = [
        p.name
        for p in params
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if "kp" in names and "kd" in names:
        return fn(kp=float(kp), kd=float(kd))
    if not required:
        return fn()
    unknown = [name for name in required if name not in {"kp", "kd"}]
    if unknown:
        raise ValueError(
            f"cannot construct controller {label}: required arguments {unknown}. "
            "A class or factory may accept only kp and kd"
        )
    kwargs = {}
    if "kp" in names:
        kwargs["kp"] = float(kp)
    if "kd" in names:
        kwargs["kd"] = float(kd)
    return fn(**kwargs)


def _build_external(obj, kp: float, kd: float, label: str):
    if inspect.isclass(obj):
        try:
            inst = _call_with_gains(obj, kp, kd, label)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"could not construct controller class {label}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not callable(getattr(inst, "act", None)):
            raise ValueError(
                f"class {label} was constructed, but the instance has no method "
                "act(obs, step, dt, target_qpos)"
            )
        if not getattr(inst, "name", None):
            inst.name = label
        return inst
    if callable(obj):
        if _is_policy_callable(obj):
            return CallableController(obj, label, kp, kd)
        try:
            produced = _call_with_gains(obj, kp, kd, label)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"controller factory {label} did not return an object: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if callable(getattr(produced, "act", None)):
            if not getattr(produced, "name", None):
                try:
                    produced.name = label
                except Exception:
                    pass
            return produced
        raise ValueError(
            f"attribute {label} is a function, but it is not compute(obs, step, dt, target_qpos) "
            "and not a factory that returns an object with an act method"
        )
    if callable(getattr(obj, "act", None)):
        return obj
    raise ValueError(
        f"attribute {label} cannot be used as a controller: "
        "need a class with act, a compute(obs, step, dt, target_qpos) function, "
        "or a factory (kp, kd)"
    )


def _load_task_controller(filename: str, attr: str, kp: float, kd: float):
    path = Path(__file__).resolve().parent / "controllers" / filename
    if not path.is_file():
        raise ValueError(f"controller file not found: {path}")
    module = _load_file_module(path)
    obj = getattr(module, attr, None)
    if obj is None:
        raise ValueError(f"file {path} has no attribute {attr!r}")
    return _build_external(obj, kp, kd, f"{path}:{attr}")


def controller_tasks(controller) -> tuple[str, ...]:
    """Tasks this controller can execute. A legacy controller only holds a joint pose."""
    listed = getattr(controller, "tasks", None)
    if listed:
        return tuple(listed)
    return ("hold",)


def require_task_support(controller, mission: str) -> None:
    """Stop before a batch if this controller cannot execute the mission."""
    supported = controller_tasks(controller)
    if mission in supported:
        return
    name = getattr(controller, "name", None) or type(controller).__name__
    raise ValueError(
        f"controller {name!r} does not implement task {mission!r} "
        f"(it implements {', '.join(supported)}). The run was not started."
    )


def controller_version_of(controller) -> str:
    """Version string declared by the controller. Missing versions stay unknown."""
    raw = getattr(controller, "version", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "unknown"


def make_controller(name: str, kp: float, kd: float):
    spec = canonical_controller_spec(name)
    if spec == "pd":
        return JointPDController(kp, kd, name="pd")
    if spec == "stance_shift":
        return StanceShiftController(kp, kd)
    if spec == "walk":
        return _load_task_controller("scripted_walker.py", "ScriptedWalker", kp, kd)
    if spec == "reach":
        return _load_task_controller("scripted_reacher.py", "ScriptedReacher", kp, kd)
    location, attr = _spec_parts(spec)
    if attr is None:
        known = ", ".join(CONTROLLER_NAMES)
        raise ValueError(f"unknown controller: {spec!r} (expected {known})")
    if not _looks_like_file(location):
        apply_import_root(CONTROLLER_IMPORT_ROOT)
    obj = _load_attribute(location, attr)
    return _build_external(obj, kp, kd, f"{location}:{attr}")
