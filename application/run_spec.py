"""Versioned run configuration for one simulation job.

Only fields the current batch runner and dashboard already apply are stored.
Solver settings and the timestep stay on the compiled MuJoCo model. Mass and
joint perturbation stay tied to ``nominal_baseline``: they are off when that
flag is set, and on otherwise. There is no separate range for them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA_VERSION = 1
WORKFLOWS = ("quick", "stress", "custom", "builtin_go2")
MISSIONS = ("hold", "walk", "reach")
PROFILE_TASKS = ("stance", "track_ee")
BUILT_IN_CONTROLLERS = ("pd", "stance_shift", "walk", "reach")
SIMULATOR = "mujoco"

ROOT = Path(__file__).resolve().parents[1]


def validate_episode_count(mode: str, episodes: int) -> int:
    """Reject counts the selected mode cannot submit."""
    if isinstance(episodes, bool) or not isinstance(episodes, int):
        raise ValueError("Episodes must be an integer.")
    count = int(episodes)
    if mode == "quick":
        if 1 <= count <= 20:
            return count
        raise ValueError("Quick Test episodes must be from 1 to 20.")
    if mode == "stress":
        if 100 <= count <= 5000 and count % 100 == 0:
            return count
        raise ValueError("Stress Test episodes must be from 100 to 5000 in steps of 100.")
    if mode == "custom":
        if 1 <= count <= 5000:
            return count
        raise ValueError("Custom Test episodes must be from 1 to 5000.")
    if mode == "builtin_go2":
        if count >= 1:
            return count
        raise ValueError("Built-in Go2 episodes must be at least 1.")
    raise ValueError(f"Unknown simulation mode: {mode}")


@dataclass
class RunSpec:
    """Everything a current simulation job needs, without UI state."""

    workflow: str
    episodes: int
    model_path: str | None = None
    profile_path: str | None = None
    schema_version: int = SCHEMA_VERSION
    simulator: str = SIMULATOR
    controller: str = "pd"
    controller_path: str | None = None
    seed: int = 42
    mission: str = "hold"
    profile_task: str | None = None
    kp: float | None = None
    kd: float | None = None
    test_friction: bool = True
    test_impact: bool = True
    sensor_noise_level: float = 0.0
    nominal_baseline: bool = False
    target_height: float | None = None
    ee_tracking_limit_m: float | None = None
    saturation_frac_limit: float | None = None
    target_xyz: list[float] | None = None
    walk_distance_m: float | None = None

    @property
    def initial_perturbation(self) -> bool:
        """Mass scale and joint perturbation. Off only for a nominal baseline."""
        return not bool(self.nominal_baseline)

    def validate(self) -> None:
        if isinstance(self.schema_version, bool) or int(self.schema_version) != SCHEMA_VERSION:
            raise ValueError(f"Unsupported RunSpec schema_version: {self.schema_version}")
        if self.simulator != SIMULATOR:
            raise ValueError(f"Unsupported simulator: {self.simulator}")
        if self.workflow not in WORKFLOWS:
            raise ValueError(f"Unknown simulation mode: {self.workflow}")
        if self.mission not in MISSIONS:
            raise ValueError(f"Unknown mission: {self.mission}")
        if self.profile_task not in (None, *PROFILE_TASKS):
            raise ValueError(f"Unknown profile task: {self.profile_task}")
        validate_episode_count(self.workflow, self.episodes)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("Seed must be an integer.")
        noise = float(self.sensor_noise_level)
        if noise < 0.0 or noise != noise:
            raise ValueError("Sensor noise standard deviation cannot be negative.")
        for name, value in (("kp", self.kp), ("kd", self.kd)):
            if value is None:
                continue
            number = float(value)
            if number != number or number in (float("inf"), float("-inf")):
                raise ValueError(f"{name} must be a finite number.")
        if self.target_xyz is not None and len(list(self.target_xyz)) != 3:
            raise ValueError("target_xyz must contain three numbers.")
        if self.walk_distance_m is not None and float(self.walk_distance_m) <= 0.0:
            raise ValueError("walk_distance_m must be positive.")
        if self.workflow == "builtin_go2":
            if not self.profile_path:
                raise ValueError("Built-in Go2 requires profile_path.")
            return
        if self.controller_path:
            return
        if self.controller not in BUILT_IN_CONTROLLERS:
            raise ValueError(f"Unknown built-in controller: {self.controller}")
        if not self.model_path:
            raise ValueError("A model path is required.")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["schema_version"] = int(self.schema_version)
        payload["episodes"] = int(self.episodes)
        payload["seed"] = int(self.seed)
        payload["sensor_noise_level"] = float(self.sensor_noise_level)
        payload["initial_perturbation"] = self.initial_perturbation
        if self.target_xyz is not None:
            payload["target_xyz"] = [float(value) for value in self.target_xyz]
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> RunSpec:
        if not isinstance(data, dict):
            raise ValueError("RunSpec JSON must be an object.")
        raw = dict(data)
        initial = raw.pop("initial_perturbation", None)
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown RunSpec fields: {unknown}")
        if "episodes" in raw:
            if isinstance(raw["episodes"], bool):
                raise ValueError("Episodes must be an integer.")
            raw["episodes"] = int(raw["episodes"])
        if "seed" in raw:
            if isinstance(raw["seed"], bool):
                raise ValueError("Seed must be an integer.")
            raw["seed"] = int(raw["seed"])
        if "schema_version" in raw:
            raw["schema_version"] = int(raw["schema_version"])
        if "sensor_noise_level" in raw and raw["sensor_noise_level"] is not None:
            raw["sensor_noise_level"] = float(raw["sensor_noise_level"])
        for name in ("kp", "kd", "target_height", "ee_tracking_limit_m", "saturation_frac_limit", "walk_distance_m"):
            if raw.get(name) is not None:
                raw[name] = float(raw[name])
        spec = cls(**raw)
        if initial is not None and bool(initial) == bool(spec.nominal_baseline):
            raise ValueError(
                "initial_perturbation contradicts nominal_baseline. "
                "Mass and joint perturbation stay off only when nominal_baseline is set."
            )
        spec.validate()
        return spec

    @classmethod
    def from_json(cls, text: str) -> RunSpec:
        return cls.from_dict(json.loads(text))

    @classmethod
    def builtin_go2(cls, *, episodes: int = 1) -> RunSpec:
        """The shipped Go2 profile. It is not rebuilt and baseline mode stays off."""
        return cls(
            workflow="builtin_go2",
            profile_path=str(ROOT / "configs" / "go2.json"),
            controller="pd",
            episodes=int(episodes),
            seed=42,
            mission="hold",
            profile_task="stance",
            test_friction=False,
            test_impact=False,
            sensor_noise_level=0.0,
            nominal_baseline=False,
            simulator=SIMULATOR,
        )
