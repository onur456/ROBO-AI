"""Task goals and pass/fail rules. The batch still injects the same disturbances."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

TASK_NAMES = ("walk", "reach", "hold")


class BaseTask(ABC):
    """A goal the robot is scored against after a disturbed episode."""

    name = "task"

    @abstractmethod
    def get_target_action(self, step: int) -> dict:
        """Desired state at this step, such as a point to reach."""

    @abstractmethod
    def evaluate(self, episode_data: dict) -> tuple[bool, str]:
        """Return success and a short failure reason. The reason is empty on success."""


class WalkForwardTask(BaseTask):
    """Walk a straight distance. Short of the distance, or off the line, is a fail."""

    name = "walk"

    def __init__(self, distance_m: float = 1.0, max_deviation_m: float = 0.3) -> None:
        self.distance_m = float(distance_m)
        self.max_deviation_m = float(max_deviation_m)

    def get_target_action(self, step: int) -> dict:
        return {"x": self.distance_m, "y": 0.0}

    def evaluate(self, episode_data: dict) -> tuple[bool, str]:
        distance = float(episode_data.get("distance_m") or 0.0)
        deviation = float(episode_data.get("deviation_m") or 0.0)
        if distance < self.distance_m:
            return False, f"distance < {self.distance_m:g}m"
        if deviation > self.max_deviation_m:
            return False, f"deviation > {self.max_deviation_m:g}m"
        return True, ""


class ReachTargetTask(BaseTask):
    """Move a named body to a point. Farther than the tolerance at the end is a fail."""

    name = "reach"

    def __init__(
        self,
        target_xyz: list[float] | tuple[float, float, float],
        body_name: str = "gripper",
        tolerance_m: float = 0.05,
    ) -> None:
        self.target_xyz = [float(value) for value in target_xyz]
        self.body_name = str(body_name or "gripper")
        self.tolerance_m = float(tolerance_m)
        self.motion_variance = 1e-6

    def get_target_action(self, step: int) -> dict:
        return {"body": self.body_name, "xyz": list(self.target_xyz)}

    def evaluate(self, episode_data: dict) -> tuple[bool, str]:
        variance = episode_data.get("joint_position_variance")
        if variance is not None and float(variance) <= self.motion_variance:
            return False, "no motion"
        distance = episode_data.get("ee_target_distance")
        if distance is None:
            position = episode_data.get("ee_pos")
            if position is None:
                return False, "target missed"
            delta = [float(position[i]) - self.target_xyz[i] for i in range(3)]
            distance = math.sqrt(sum(value * value for value in delta))
        if float(distance) > self.tolerance_m:
            return False, "target missed"
        return True, ""


class HoldPoseTask(BaseTask):
    """Keep the body above 0.85 * z_ref and inside 45 degrees of upright."""

    name = "hold"

    def __init__(
        self,
        z_ref: float | None = None,
        height_frac: float = 0.85,
        tilt_deg: float = 45.0,
    ) -> None:
        self.z_ref = None if z_ref is None else float(z_ref)
        self.height_frac = float(height_frac)
        self.tilt_deg = float(tilt_deg)

    def get_target_action(self, step: int) -> dict:
        return {"z": self.z_ref}

    def evaluate(self, episode_data: dict) -> tuple[bool, str]:
        z_ref = episode_data.get("stance_ref_z")
        if z_ref is None:
            z_ref = self.z_ref
        height = episode_data.get("min_z")
        if height is None:
            height = episode_data.get("z_end", episode_data.get("z_settle"))
        if (
            z_ref is not None
            and height is not None
            and float(z_ref) > 1e-9
            and float(height) < self.height_frac * float(z_ref)
        ):
            return False, f"z < {self.height_frac:g} * z_ref"
        if _tilt_deg(episode_data) > self.tilt_deg:
            return False, f"tilt > {self.tilt_deg:g} deg"
        return True, ""


def _tilt_deg(episode_data: dict) -> float:
    roll = episode_data.get("max_abs_roll")
    pitch = episode_data.get("max_abs_pitch")
    if roll is not None or pitch is not None:
        tilt_rad = max(abs(float(roll or 0.0)), abs(float(pitch or 0.0)))
    else:
        tilt_rad = abs(float(episode_data.get("max_tilt") or 0.0))
    return math.degrees(tilt_rad)


def outcome_case(task_success: bool, safety_failure: bool) -> str:
    """Four results. A missed task is not a safety failure, and a fall is not a task miss."""
    if task_success and not safety_failure:
        return "success"
    if not task_success and not safety_failure:
        return "task_only"
    if task_success and safety_failure:
        return "safety_only"
    return "both"


def resolve_task_name(cli_name: str | None, profile_task: str | None) -> str:
    """CLI wins. A profile task of walk, reach, or hold is used when the flag is omitted."""
    if cli_name in TASK_NAMES:
        return str(cli_name)
    if profile_task in TASK_NAMES:
        return str(profile_task)
    return "hold"


def make_task(name: str, profile=None) -> BaseTask:
    """Build the scorer. Unknown names fall back to holding the pose."""
    chosen = name if name in TASK_NAMES else "hold"
    if chosen == "walk":
        distance = 1.0
        listed = getattr(profile, "walk_distance_m", None) if profile is not None else None
        if listed is not None:
            distance = float(listed)
        return WalkForwardTask(distance_m=distance)
    if chosen == "reach":
        target = [0.5, 0.2, 0.1]
        body = "gripper"
        tolerance = 0.05
        if profile is not None:
            listed = getattr(profile, "target_xyz", None)
            if listed:
                target = [float(value) for value in listed]
            body = str(getattr(profile, "ee_body", None) or "gripper")
            listed_tolerance = getattr(profile, "tolerance_m", None)
            if listed_tolerance is None:
                listed_tolerance = getattr(profile, "ee_tracking_limit_m", None)
            if listed_tolerance is not None:
                tolerance = float(listed_tolerance)
        return ReachTargetTask(target, body_name=body, tolerance_m=tolerance)
    z_ref = getattr(profile, "target_height", None) if profile is not None else None
    return HoldPoseTask(z_ref=z_ref)
