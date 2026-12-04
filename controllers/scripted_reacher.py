"""Resolved-rate reach. Joint commands come from the end-effector error, not from teleporting the hand."""

from __future__ import annotations

import numpy as np

_STEP_RAD = 0.08
_DAMP = 0.05


class ScriptedReacher:
    """One damped least-squares step toward target_xyz, or a torque if the motor is a torque motor."""

    accepts_task_action = True
    tasks = ("reach",)
    version = "reach-1"

    def __init__(self, kp: float = 40.0, kd: float = 3.0) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.name = "reach"

    def reset(self) -> None:
        return None

    def act(self, obs: dict, step: int, dt: float, task_action) -> np.ndarray:
        del step, dt
        if not isinstance(task_action, dict):
            raise ValueError("reach controller requires task_action")
        for key in ("q", "xyz", "ee_pos", "jacobian"):
            if task_action.get(key) is None:
                raise ValueError(f"reach task_action is missing {key}")
        q = np.asarray(obs["q"], dtype=float)
        v = np.asarray(obs["v"], dtype=float)
        home = np.asarray(task_action["q"], dtype=float)
        target = np.asarray(task_action["xyz"], dtype=float)
        ee = np.asarray(task_action["ee_pos"], dtype=float)
        jacobian = np.asarray(task_action["jacobian"], dtype=float)
        error = target - ee
        if str(task_action.get("command") or "position") == "torque":
            return jacobian.T @ (self.kp * error) - self.kd * v
        gram = jacobian @ jacobian.T + _DAMP * np.eye(3)
        delta = jacobian.T @ np.linalg.solve(gram, error)
        norm = float(np.linalg.norm(delta))
        if norm > _STEP_RAD:
            delta *= _STEP_RAD / norm
        command = q + delta
        if command.shape != home.shape:
            raise ValueError(
                f"reach command length {command.size} does not match joint target {home.size}"
            )
        return command
