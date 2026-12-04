"""Trot that tracks a forward target with joint torques. The base is not moved by hand."""

from __future__ import annotations

import math

import numpy as np

_TROT_HZ = 1.6
_STRIDE_RAD = 0.80
_LIFT_RAD = 0.60
_STANCE_DUTY = 0.70
_YAW_GAIN = -0.5
_LATERAL_GAIN = 0.2
# FL, FR, RL, RR. Diagonals share a phase.
_LEG_PHASE = (0.0, 0.5, 0.5, 0.0)


class ScriptedWalker:
    """PD trot toward the task's forward point.

    The thigh stroke is unchanged from the gait that could cover a meter. The
    push occupies 70 percent of the cycle so the stance foot is slower, and a
    heading term keeps the body from walking off the line. Tracking uses twice
    the supplied kp because 40 Nm/rad followed about half of a smaller swing.
    Once the base reaches the point, the pose is held.
    """

    accepts_task_action = True
    tasks = ("walk",)
    version = "walk-1"

    def __init__(self, kp: float = 40.0, kd: float = 3.0) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.name = "walk"

    def reset(self) -> None:
        return None

    def desired_pose(self, obs: dict, step: int, dt: float, task_action) -> np.ndarray:
        """Joint pose the trot is aiming at. obs is unused; the pose comes from the task."""
        del obs
        if not isinstance(task_action, dict) or task_action.get("q") is None:
            raise ValueError("walk controller requires task_action with q, x and base_x")
        home = np.asarray(task_action["q"], dtype=float)
        err_x = float(task_action.get("x", 0.0)) - float(task_action.get("base_x", 0.0))
        err_y = float(task_action.get("y", 0.0)) - float(task_action.get("base_y", 0.0))
        if err_x <= 0.0 and abs(err_y) < 0.05:
            return home.copy()
        if home.size < 12:
            phase = 2.0 * math.pi * _TROT_HZ * float(step) * float(dt)
            direction = 1.0 if err_x >= 0.0 else -1.0
            return home + direction * _STRIDE_RAD * np.sin(
                phase + np.linspace(0.0, math.pi, home.size)
            )
        yaw = float(task_action.get("base_yaw", 0.0))
        pose = home.copy()
        for leg, shift in enumerate(_LEG_PHASE):
            cycle = ((_TROT_HZ * float(step) * float(dt)) + shift) % 1.0
            base = leg * 3
            side = 1.0 if leg in (0, 2) else -1.0
            pose[base] = home[base] + _YAW_GAIN * yaw * side + _LATERAL_GAIN * math.tanh(err_y) * side
            if cycle < _STANCE_DUTY:
                progress = cycle / _STANCE_DUTY
                pose[base + 1] = home[base + 1] + _STRIDE_RAD * (2.0 * progress - 1.0)
                pose[base + 2] = home[base + 2]
            else:
                progress = (cycle - _STANCE_DUTY) / (1.0 - _STANCE_DUTY)
                pose[base + 1] = home[base + 1] + _STRIDE_RAD * (1.0 - 2.0 * progress)
                pose[base + 2] = home[base + 2] - _LIFT_RAD * math.sin(math.pi * progress)
        return pose

    def act(self, obs: dict, step: int, dt: float, task_action) -> np.ndarray:
        if not isinstance(task_action, dict) or task_action.get("q") is None:
            raise ValueError("walk controller requires task_action with q, x and base_x")
        q = np.asarray(obs["q"], dtype=float)
        v = np.asarray(obs["v"], dtype=float)
        home = np.asarray(task_action["q"], dtype=float)
        err_x = float(task_action.get("x", 0.0)) - float(task_action.get("base_x", 0.0))
        err_y = float(task_action.get("y", 0.0)) - float(task_action.get("base_y", 0.0))
        pose = self.desired_pose(obs, step, dt, task_action)
        if err_x <= 0.0 and abs(err_y) < 0.05:
            return self.kp * (home - q) - self.kd * v
        return (2.0 * self.kp) * (pose - q) - self.kd * v