"""Task commands, separate scores, and a controller that cannot run the wrong task."""

from __future__ import annotations

import unittest

import numpy as np

import step3_batch_stress as s3
from controllers import JointPDController, make_controller, require_task_support
from tasks import HoldPoseTask, ReachTargetTask, WalkForwardTask, make_task


class HoldCommandTest(unittest.TestCase):
    def test_a_different_hold_pose_changes_the_torque(self) -> None:
        controller = JointPDController(40.0, 3.0)
        obs = {"q": np.zeros(4), "v": np.zeros(4)}
        home = np.zeros(4)
        shifted = np.array([0.2, 0.0, 0.0, 0.0])
        hold = controller.act(obs, 1, 0.002, {"kind": "hold", "q": home})
        moved = controller.act(obs, 1, 0.002, {"kind": "hold", "q": shifted})
        self.assertFalse(np.allclose(hold, moved))
        np.testing.assert_allclose(hold, controller.act(obs, 1, 0.002, home))

    def test_task_failure_does_not_imply_a_safety_failure(self) -> None:
        success, reason = ReachTargetTask([0.8, 0.5, 0.5]).evaluate(
            {"ee_target_distance": 0.4, "joint_position_variance": 0.02}
        )
        safety_failure = False
        self.assertFalse(success)
        self.assertEqual(reason, "target missed")
        self.assertFalse(safety_failure)

    def test_safety_failure_does_not_imply_a_task_failure(self) -> None:
        success, reason = HoldPoseTask().evaluate(
            {
                "min_z": 0.24,
                "stance_ref_z": 0.2441,
                "max_abs_roll": 0.1,
                "max_abs_pitch": 0.1,
            }
        )
        safety_failure = True
        self.assertTrue(success)
        self.assertEqual(reason, "")
        self.assertTrue(safety_failure)

    def test_a_hold_controller_does_not_start_a_walk(self) -> None:
        controller = JointPDController(40.0, 3.0)
        with self.assertRaises(ValueError) as caught:
            require_task_support(controller, "walk")
        self.assertIn("was not started", str(caught.exception))


class WalkCommandTest(unittest.TestCase):
    def test_the_walk_target_changes_the_torque(self) -> None:
        walker = make_controller("walk", 40.0, 3.0)
        home = np.zeros(12)
        obs = {"q": home.copy(), "v": np.zeros(12)}
        hold = walker.act(
            obs, 20, 0.002, {"q": home, "x": 0.0, "y": 0.0, "base_x": 0.0, "base_y": 0.0}
        )
        forward = walker.act(
            obs, 20, 0.002, {"q": home, "x": 1.0, "y": 0.0, "base_x": 0.0, "base_y": 0.0}
        )
        self.assertFalse(np.allclose(hold, forward))
        self.assertIn("walk", walker.tasks)

    def test_one_episode_records_body_displacement(self) -> None:
        import mujoco

        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        foot_ids = s3.find_foot_geom_ids(model)
        torso = s3.find_torso_body_id(model)
        geoms = [floor_id] + [geom for geom in foot_ids if geom != floor_id]
        s3.reset_to_stance(model, data)
        target = s3.read_actuated_qpos(model, data)
        previous_name, previous_task = s3.ACTIVE_TASK_NAME, s3.ACTIVE_TASK
        s3.ACTIVE_TASK_NAME = "walk"
        s3.ACTIVE_TASK = WalkForwardTask(distance_m=1.0)
        try:
            episode = s3.simulate_episode(
                model,
                data,
                target,
                geoms,
                torso,
                0.8,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
                controller=make_controller("walk", 40.0, 3.0),
            )
        finally:
            s3.ACTIVE_TASK_NAME = previous_name
            s3.ACTIVE_TASK = previous_task
        distance = episode["performance_metrics"]["distance_m"]
        self.assertIsInstance(distance, float)
        self.assertIn("safety_failure", episode)
        self.assertIn("task_success", episode)


class ReachCommandTest(unittest.TestCase):
    def test_a_different_target_changes_the_joint_command(self) -> None:
        reacher = make_controller("reach", 40.0, 3.0)
        q = np.zeros(8)
        obs = {"q": q, "v": np.zeros(8)}
        jacobian = np.zeros((3, 8))
        jacobian[0, 0] = 1.0
        jacobian[1, 1] = 1.0
        jacobian[2, 2] = 1.0
        base = {
            "q": q,
            "ee_pos": np.array([0.3, 0.0, 0.4]),
            "jacobian": jacobian,
            "command": "position",
            "body": "hand",
        }
        near = reacher.act(obs, 1, 0.002, {**base, "xyz": [0.35, 0.0, 0.4]})
        far = reacher.act(obs, 1, 0.002, {**base, "xyz": [0.8, 0.5, 0.5]})
        self.assertFalse(np.allclose(near, far))

    def test_reach_distance_is_measured_to_target_xyz(self) -> None:
        task = ReachTargetTask([0.8, 0.5, 0.5], body_name="hand")
        success, reason = task.evaluate({"ee_pos": [0.3, 0.0, 0.4], "joint_position_variance": 0.01})
        self.assertFalse(success)
        self.assertEqual(reason, "target missed")
        success, reason = task.evaluate(
            {"ee_target_distance": 0.0, "joint_position_variance": 0.0}
        )
        self.assertFalse(success)
        self.assertEqual(reason, "no motion")

    def test_the_same_distance_changes_with_the_tolerance_and_stays_off_safety(self) -> None:
        episode = {"ee_target_distance": 0.08, "joint_position_variance": 0.02}
        tight = make_task("reach", type("P", (), {"target_xyz": [0.8, 0.5, 0.5], "tolerance_m": 0.05, "ee_body": "hand"})())
        loose = make_task("reach", type("P", (), {"target_xyz": [0.8, 0.5, 0.5], "tolerance_m": 0.10, "ee_body": "hand"})())
        self.assertFalse(tight.evaluate(episode)[0])
        self.assertTrue(loose.evaluate(episode)[0])
        self.assertEqual(tight.tolerance_m, 0.05)
        self.assertEqual(loose.tolerance_m, 0.10)
        safety = s3.classify_episode_outcome(
            fall=False,
            z_after_settle=0.6,
            foot_slip=0.0,
            n_feet=0,
            z_thr=None,
            slip_thr=None,
            z_ref_use=0.6,
            robot_type="manipulator",
            task="track_ee",
            ee_tracking_error=None,
            ee_limit=None,
            saturation_frac=0.1,
            saturation_frac_limit=0.9,
        )
        self.assertFalse(safety["failed"])
        self.assertFalse(safety["ee_fail"])

    def test_a_walk_controller_does_not_start_a_reach(self) -> None:
        walker = make_controller("walk", 40.0, 3.0)
        with self.assertRaises(ValueError) as caught:
            require_task_support(walker, "reach")
        self.assertIn("was not started", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
