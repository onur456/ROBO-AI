"""Task scorers. The default mission is hold, so stance batches keep their old failure flag."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from robot_profile import RobotProfile
from tasks import (
    HoldPoseTask,
    ReachTargetTask,
    WalkForwardTask,
    make_task,
    resolve_task_name,
)

ROOT = Path(__file__).resolve().parents[1]


class TaskScoreTest(unittest.TestCase):
    def test_hold_passes_above_the_height_line(self) -> None:
        success, reason = HoldPoseTask().evaluate(
            {
                "min_z": 0.22,
                "stance_ref_z": 0.2441,
                "max_abs_roll": 0.1,
                "max_abs_pitch": 0.1,
            }
        )
        self.assertTrue(success)
        self.assertEqual(reason, "")

    def test_hold_fails_when_the_body_sags(self) -> None:
        success, reason = HoldPoseTask().evaluate(
            {"min_z": 0.10, "stance_ref_z": 0.2441, "max_abs_roll": 0.0, "max_abs_pitch": 0.0}
        )
        self.assertFalse(success)
        self.assertEqual(reason, "z < 0.85 * z_ref")

    def test_hold_fails_past_45_degrees(self) -> None:
        success, reason = HoldPoseTask().evaluate(
            {
                "min_z": 0.24,
                "stance_ref_z": 0.2441,
                "max_abs_roll": 0.0,
                "max_abs_pitch": math.radians(50),
            }
        )
        self.assertFalse(success)
        self.assertEqual(reason, "tilt > 45 deg")

    def test_walk_fails_short_of_the_distance(self) -> None:
        success, reason = WalkForwardTask(distance_m=1.0).evaluate(
            {"distance_m": 0.4, "deviation_m": 0.05}
        )
        self.assertFalse(success)
        self.assertEqual(reason, "distance < 1m")

    def test_walk_fails_when_it_leaves_the_line(self) -> None:
        success, reason = WalkForwardTask().evaluate(
            {"distance_m": 1.2, "deviation_m": 0.31}
        )
        self.assertFalse(success)
        self.assertEqual(reason, "deviation > 0.3m")

    def test_walk_target_is_the_forward_point(self) -> None:
        self.assertEqual(WalkForwardTask(distance_m=2.0).get_target_action(10), {"x": 2.0, "y": 0.0})

    def test_reach_misses_beyond_5_cm(self) -> None:
        task = ReachTargetTask([0.5, 0.2, 0.1], body_name="gripper")
        self.assertEqual(task.get_target_action(1)["body"], "gripper")
        success, reason = task.evaluate({"ee_target_distance": 0.08})
        self.assertFalse(success)
        self.assertEqual(reason, "target missed")
        success, reason = task.evaluate({"ee_pos": [0.51, 0.2, 0.1]})
        self.assertTrue(success)
        self.assertEqual(reason, "")

    def test_omitted_flag_is_hold_unless_the_profile_names_a_mission(self) -> None:
        self.assertEqual(resolve_task_name(None, "stance"), "hold")
        self.assertEqual(resolve_task_name(None, "track_ee"), "hold")
        self.assertEqual(resolve_task_name(None, "reach"), "reach")
        self.assertEqual(resolve_task_name("hold", "reach"), "hold")
        self.assertIsInstance(make_task("hold"), HoldPoseTask)

    def test_arm_reach_profile_points_at_the_sample_target(self) -> None:
        profile = RobotProfile(ROOT / "configs" / "arm_reach.json")
        self.assertEqual(profile.task, "reach")
        self.assertEqual(profile.target_xyz, [0.8, 0.5, 0.5])
        self.assertEqual(profile.ee_body, "gripper")
        task = make_task(resolve_task_name(None, profile.task), profile)
        self.assertEqual(task.get_target_action(0)["xyz"], [0.8, 0.5, 0.5])

    def test_reach_fails_when_the_arm_never_moves(self) -> None:
        task = ReachTargetTask([0.8, 0.5, 0.5])
        success, reason = task.evaluate(
            {"ee_target_distance": 0.01, "joint_position_variance": 0.0}
        )
        self.assertFalse(success)
        self.assertEqual(reason, "no motion")


if __name__ == "__main__":
    unittest.main()
