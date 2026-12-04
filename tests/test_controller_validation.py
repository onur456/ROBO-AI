"""Controller evaluation: task and safety stay separate, and a seed repeats."""

from __future__ import annotations

import unittest
from pathlib import Path

import mujoco
import numpy as np

import controllers
import step3_batch_stress as s3
from robot_profile import RobotProfile
from tasks import ReachTargetTask, WalkForwardTask, outcome_case

ROOT = Path(__file__).resolve().parents[1]


class OutcomeCaseTest(unittest.TestCase):
    def test_the_four_results_stay_separate(self) -> None:
        self.assertEqual(outcome_case(True, False), "success")
        self.assertEqual(outcome_case(False, False), "task_only")
        self.assertEqual(outcome_case(True, True), "safety_only")
        self.assertEqual(outcome_case(False, True), "both")

    def test_a_short_walk_is_a_task_miss_and_a_fall_is_safety(self) -> None:
        success, reason = WalkForwardTask(distance_m=1.0).evaluate(
            {"distance_m": 0.22, "deviation_m": 0.02}
        )
        self.assertFalse(success)
        self.assertEqual(reason, "distance < 1m")
        fallen = s3.classify_episode_outcome(
            fall=True,
            z_after_settle=0.1,
            foot_slip=0.0,
            n_feet=4,
            z_thr=None,
            slip_thr=None,
            z_ref_use=0.24,
            robot_type="legged",
            task="stance",
        )
        self.assertTrue(fallen["failed"])
        self.assertEqual(fallen["fail_reason"], "fall")
        self.assertEqual(outcome_case(success, True), "both")
        self.assertEqual(outcome_case(success, False), "task_only")


class ReachDistanceTest(unittest.TestCase):
    def test_distance_is_the_euclidean_gap_and_tolerance_decides_success(self) -> None:
        actual = np.array([0.30, 0.00, 0.40])
        target = np.array([0.80, 0.50, 0.50])
        distance = float(np.linalg.norm(actual - target))
        self.assertAlmostEqual(distance, 0.7141428424, places=6)
        tight = ReachTargetTask(target.tolist(), tolerance_m=0.05)
        wide = ReachTargetTask(target.tolist(), tolerance_m=distance + 0.01)
        episode = {"ee_target_distance": distance, "joint_position_variance": 0.01}
        self.assertFalse(tight.evaluate(episode)[0])
        self.assertTrue(wide.evaluate(episode)[0])
        other = np.array([0.40, 0.10, 0.45])
        self.assertNotAlmostEqual(float(np.linalg.norm(other - target)), distance)


class EpisodeMetricTest(unittest.TestCase):
    def test_one_walk_episode_stores_motion_stability_and_slip(self) -> None:
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        torso = s3.find_torso_body_id(model)
        s3.reset_to_stance(model, data)
        previous = (
            s3.ACTIVE_TASK_NAME,
            s3.ACTIVE_TASK,
            s3.MAX_STEPS,
            s3.NOMINAL_FRICTION,
            s3.SENSOR_NOISE_LEVEL,
        )
        s3.ACTIVE_TASK_NAME = "walk"
        s3.ACTIVE_TASK = WalkForwardTask(distance_m=1.0)
        s3.MAX_STEPS = 30
        s3.NOMINAL_FRICTION = True
        s3.SENSOR_NOISE_LEVEL = 0.0
        try:
            episode = s3.simulate_episode(
                model,
                data,
                s3.read_actuated_qpos(model, data),
                [floor_id] + feet,
                torso,
                1.0,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
                controller=controllers.make_controller("walk", 40.0, 3.0),
            )
        finally:
            s3.ACTIVE_TASK_NAME, s3.ACTIVE_TASK, s3.MAX_STEPS, s3.NOMINAL_FRICTION, s3.SENSOR_NOISE_LEVEL = previous
        metrics = episode["performance_metrics"]
        self.assertIn("duration_s", metrics)
        self.assertIn("mean_forward_velocity_m_s", metrics)
        self.assertIn("foot_slip_m", metrics)
        self.assertIn("contact_slip_m", metrics)
        self.assertGreaterEqual(metrics["contact_slip_m"], 0.0)
        self.assertIn("max_abs_roll", metrics)
        self.assertIn("fall", metrics)
        self.assertGreater(metrics["duration_s"], 0.0)
        self.assertEqual(episode["safety_failure"], episode["failed"])
        if episode["safety_failure"]:
            self.assertTrue(episode["safety_failure_reason"])
        else:
            self.assertEqual(episode["safety_failure_reason"], "")
        self.assertEqual(
            episode["outcome"],
            outcome_case(episode["task_success"], episode["safety_failure"]),
        )

    def test_the_same_seed_repeats_the_walk_metrics(self) -> None:
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        torso = s3.find_torso_body_id(model)
        previous = (s3.ACTIVE_TASK_NAME, s3.ACTIVE_TASK, s3.MAX_STEPS, s3.SENSOR_NOISE_LEVEL)
        s3.ACTIVE_TASK_NAME = "walk"
        s3.ACTIVE_TASK = WalkForwardTask(distance_m=1.0)
        s3.MAX_STEPS = 20
        s3.SENSOR_NOISE_LEVEL = 0.0
        controller = controllers.make_controller("walk", 40.0, 3.0)

        def once():
            s3.reset_to_stance(model, data)
            return s3.simulate_episode(
                model,
                data,
                s3.read_actuated_qpos(model, data),
                [floor_id] + feet,
                torso,
                0.8,
                0.0,
                40.0,
                3.0,
                episode=4,
                jitter=True,
                controller=controller,
            )

        try:
            first = once()
            second = once()
        finally:
            s3.ACTIVE_TASK_NAME, s3.ACTIVE_TASK, s3.MAX_STEPS, s3.SENSOR_NOISE_LEVEL = previous
        self.assertEqual(first["seed"], second["seed"])
        self.assertEqual(first["task_success"], second["task_success"])
        self.assertEqual(first["safety_failure"], second["safety_failure"])
        self.assertEqual(first["performance_metrics"], second["performance_metrics"])
        self.assertEqual(first["friction"], second["friction"])
        self.assertEqual(first["lateral_force"], second["lateral_force"])

    def test_a_limited_joint_outside_its_range_is_measured(self) -> None:
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        s3.reset_to_stance(model, data)
        self.assertEqual(s3.joint_limit_excess(model, data), 0.0)
        joint_id = 1
        adr = int(model.jnt_qposadr[joint_id])
        original = float(data.qpos[adr])
        lo, hi = model.jnt_range[joint_id]
        data.qpos[adr] = float(hi) + 0.2
        self.assertGreater(s3.joint_limit_excess(model, data), 0.19)
        data.qpos[adr] = original


class PandaReachCauseTest(unittest.TestCase):
    def tearDown(self) -> None:
        s3.apply_robot_profile(RobotProfile(s3.DEFAULT_CONFIG))
        s3.activate_task("hold")

    def _panda(self):
        profile = RobotProfile(ROOT / "configs" / "arm_reach.json")
        s3.apply_robot_profile(profile)
        s3.activate_task("reach")
        model = s3.load_robot_model(profile.model_path, announce=False)
        data = mujoco.MjData(model)
        s3.reset_to_stance(model, data)
        mujoco.mj_forward(model, data)
        return model, data

    def test_the_gripper_tendon_is_not_a_copy_of_the_first_joint(self) -> None:
        model, data = self._panda()
        hand = s3.end_effector_body_id(model)
        jacobian = s3.actuator_point_jacobian(model, data, hand)
        self.assertEqual(jacobian.shape, (3, 8))
        self.assertGreater(float(np.linalg.norm(jacobian[:, 0])), 0.1)
        self.assertLess(float(np.linalg.norm(jacobian[:, 7])), 1e-12)
        self.assertFalse(np.allclose(jacobian[:, 0], jacobian[:, 7]))

    def test_two_targets_reach_the_controller_as_different_commands(self) -> None:
        model, data = self._panda()
        q_target = s3.read_actuated_qpos(model, data)
        policy = controllers.make_controller("reach", 40.0, 3.0)
        commands = []
        for target in ([0.8, 0.5, 0.5], [0.4, 0.0, 0.4]):
            action = s3._task_action_for_step(model, data, 1, q_target)
            action["xyz"] = np.array(target, dtype=float)
            commands.append(
                s3.command_from_controller(
                    model,
                    data,
                    policy,
                    q_target,
                    1,
                    float(model.opt.timestep),
                    None,
                    0.0,
                    0.0,
                    0.0,
                    task_action=action,
                )
            )
        self.assertFalse(np.allclose(commands[0], commands[1]))
        self.assertEqual(int(commands[0].size), int(model.nu))

    def test_the_scored_hand_is_the_pose_at_the_end_of_the_episode(self) -> None:
        model, data = self._panda()
        floor_id = s3.find_floor_geom_id(model)
        torso = s3.find_torso_body_id(model)
        previous = (s3.MAX_STEPS, s3.SENSOR_NOISE_LEVEL, s3.NOMINAL_FRICTION)
        s3.MAX_STEPS = 40
        s3.SENSOR_NOISE_LEVEL = 0.0
        s3.NOMINAL_FRICTION = True
        try:
            episode = s3.simulate_episode(
                model,
                data,
                s3.read_actuated_qpos(model, data),
                [floor_id],
                torso,
                1.0,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
                controller=controllers.make_controller("reach", 40.0, 3.0),
            )
        finally:
            s3.MAX_STEPS, s3.SENSOR_NOISE_LEVEL, s3.NOMINAL_FRICTION = previous
        ee = np.asarray(episode["performance_metrics"]["ee_pos"], dtype=float)
        zero_pose_hand = np.array([0.088, 0.0, 0.926])
        self.assertFalse(np.allclose(ee, zero_pose_hand, atol=0.02))
        self.assertEqual(episode["safety_failure"], episode["failed"])
        self.assertEqual(
            episode["outcome"],
            outcome_case(episode["task_success"], episode["safety_failure"]),
        )


class PandaWorkspaceTest(unittest.TestCase):
    def tearDown(self) -> None:
        s3.apply_robot_profile(RobotProfile(s3.DEFAULT_CONFIG))
        s3.activate_task("hold")

    def _gap(self, target: list[float]) -> float:
        profile = RobotProfile(ROOT / "configs" / "arm_reach.json")
        s3.apply_robot_profile(profile)
        model = s3.load_robot_model(profile.model_path, announce=False)
        data = mujoco.MjData(model)
        s3.reset_to_stance(model, data)
        mujoco.mj_forward(model, data)
        return s3.minimum_hand_gap(model, data, np.array(target), restarts=6, steps=50, seed=0)

    def test_the_near_target_is_inside_the_hand_workspace(self) -> None:
        gap = self._gap([0.4, 0.0, 0.4])
        self.assertLess(gap, 0.05)

    def test_the_far_target_is_outside_the_hand_workspace(self) -> None:
        gap = self._gap([0.8, 0.5, 0.5])
        self.assertGreater(gap, 0.05)
        self.assertLess(gap, 0.15)


class Go2WalkCauseTest(unittest.TestCase):
    def tearDown(self) -> None:
        s3.apply_robot_profile(RobotProfile(s3.DEFAULT_CONFIG))
        s3.activate_task("hold")

    def test_a_one_meter_goal_asks_for_more_than_the_old_short_stroke(self) -> None:
        walker = controllers.make_controller("walk", 40.0, 3.0)
        home = np.zeros(12)
        obs = {"q": home, "v": np.zeros(12)}
        action = {"q": home, "x": 1.0, "y": 0.0, "base_x": 0.0, "base_y": 0.0}
        command = walker.act(obs, 216, 0.002, action)
        self.assertEqual(int(command.size), 12)
        # The old stroke was 0.35 rad at 40 Nm/rad, which tops out at 14 Nm.
        self.assertGreater(float(np.max(np.abs(command))), 20.0)

    def test_the_trot_moves_the_base_forward_without_a_fall(self) -> None:
        s3.apply_robot_profile(RobotProfile(s3.DEFAULT_CONFIG))
        s3.activate_task("walk")
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        s3.reset_to_stance(model, data)
        home = s3.read_actuated_qpos(model, data)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        torso = s3.find_torso_body_id(model)
        previous = (s3.MAX_STEPS, s3.SENSOR_NOISE_LEVEL, s3.NOMINAL_FRICTION)
        s3.MAX_STEPS = 500
        s3.SENSOR_NOISE_LEVEL = 0.0
        s3.NOMINAL_FRICTION = True
        try:
            episode = s3.simulate_episode(
                model,
                data,
                home,
                [floor_id] + feet,
                torso,
                1.0,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
                controller=controllers.make_controller("walk", 40.0, 3.0),
            )
        finally:
            s3.MAX_STEPS, s3.SENSOR_NOISE_LEVEL, s3.NOMINAL_FRICTION = previous
        metrics = episode["performance_metrics"]
        self.assertGreater(metrics["distance_m"], 0.15)
        self.assertFalse(episode["safety_failure"])
        self.assertFalse(metrics["fall"])
        self.assertEqual(
            episode["outcome"],
            outcome_case(episode["task_success"], episode["safety_failure"]),
        )

    def test_a_thigh_command_past_the_motor_stop_is_saturated(self) -> None:
        limits = np.array([[-23.7, 23.7], [-45.43, 45.43]])
        hit = s3.command_hits_limit(np.array([40.0, 10.0]), limits)
        self.assertTrue(bool(hit[0]))
        self.assertFalse(bool(hit[1]))

    def test_peak_stance_asks_for_more_thigh_than_the_motor_can_hold(self) -> None:
        walker = controllers.make_controller("walk", 40.0, 3.0)
        home = np.zeros(12)
        action = {
            "q": home,
            "x": 1.0,
            "y": 0.0,
            "base_x": 0.0,
            "base_y": 0.0,
            "base_yaw": 0.0,
        }
        pose = walker.desired_pose({"q": home, "v": np.zeros(12)}, 216, 0.002, action)
        thigh_error = abs(float(pose[1] - home[1]))
        self.assertGreater(thigh_error, 0.35)
        self.assertGreater(s3.mean_abs_tracking_error(pose, home), 0.0)
        self.assertGreater(80.0 * thigh_error, 23.7)

    def test_seed_one_clears_one_meter_without_a_fall(self) -> None:
        s3.apply_robot_profile(RobotProfile(s3.DEFAULT_CONFIG))
        s3.activate_task("walk")
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        s3.reset_to_stance(model, data)
        home = s3.read_actuated_qpos(model, data)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        torso = s3.find_torso_body_id(model)
        previous = (s3.MAX_STEPS, s3.SENSOR_NOISE_LEVEL, s3.NOMINAL_FRICTION)
        s3.MAX_STEPS = 1500
        s3.SENSOR_NOISE_LEVEL = 0.0
        s3.NOMINAL_FRICTION = True
        try:
            episode = s3.simulate_episode(
                model,
                data,
                home,
                [floor_id] + feet,
                torso,
                1.0,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=True,
                controller=controllers.make_controller("walk", 40.0, 3.0),
            )
        finally:
            s3.MAX_STEPS, s3.SENSOR_NOISE_LEVEL, s3.NOMINAL_FRICTION = previous
        metrics = episode["performance_metrics"]
        self.assertGreaterEqual(metrics["distance_m"], 1.0)
        self.assertLess(metrics["deviation_m"], 0.3)
        self.assertLess(metrics["saturation_frac"], 0.45)
        self.assertLess(metrics["max_abs_roll"], 0.6)
        self.assertFalse(metrics["fall"])
        self.assertTrue(episode["task_success"])
        self.assertFalse(episode["safety_failure"])
        self.assertEqual(
            episode["outcome"],
            outcome_case(episode["task_success"], episode["safety_failure"]),
        )


def _safety_reason(z: float, roll: float, pitch: float) -> str | None:
    return s3.quadruped_safety_reason(
        z,
        roll,
        pitch,
        0,
        contact_z=s3.CONTACT_Z,
        tilt_rad=s3.TILT_FAIL_RAD,
        upright_needed=10_000,
    )


class SafetyThresholdTest(unittest.TestCase):
    def test_height_just_above_and_below_the_contact_line(self) -> None:
        self.assertAlmostEqual(s3.CONTACT_Z, 0.12)
        self.assertIsNone(_safety_reason(s3.CONTACT_Z + 1e-6, 0.0, 0.0))
        self.assertIsNone(_safety_reason(s3.CONTACT_Z, 0.0, 0.0))
        self.assertEqual(_safety_reason(s3.CONTACT_Z - 1e-6, 0.0, 0.0), "contact_z")

    def test_tilt_just_below_and_above_45_degrees(self) -> None:
        self.assertAlmostEqual(s3.TILT_FAIL_RAD, np.deg2rad(45.0))
        self.assertIsNone(_safety_reason(0.25, s3.TILT_FAIL_RAD - 1e-6, 0.0))
        self.assertIsNone(_safety_reason(0.25, 0.0, s3.TILT_FAIL_RAD))
        self.assertEqual(_safety_reason(0.25, s3.TILT_FAIL_RAD + 1e-6, 0.0), "tilt")
        self.assertEqual(_safety_reason(0.25, 0.0, -(s3.TILT_FAIL_RAD + 1e-6)), "tilt")

    def test_base_height_is_the_world_z_of_the_base(self) -> None:
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        s3.reset_to_stance(model, data)
        mujoco.mj_forward(model, data)
        base = s3.find_torso_body_id(model)
        self.assertTrue(s3.root_is_free(model))
        self.assertEqual(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, base), "base")
        self.assertAlmostEqual(s3.body_height(model, data), float(data.qpos[2]))
        self.assertAlmostEqual(float(data.xpos[base, 2]), float(data.qpos[2]))

    def test_a_height_below_the_line_stays_a_safety_failure(self) -> None:
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        torso = s3.find_torso_body_id(model)
        s3.reset_to_stance(model, data)
        previous = (
            s3.ACTIVE_TASK_NAME,
            s3.ACTIVE_TASK,
            s3.MAX_STEPS,
            s3.NOMINAL_FRICTION,
            s3.SENSOR_NOISE_LEVEL,
            s3.body_height,
        )
        calls = {"n": 0}
        dipped = s3.CONTACT_Z - 1e-4

        def low_on_the_first_step(model, data):
            calls["n"] += 1
            height = previous[5](model, data)
            if calls["n"] == 2:
                return dipped
            return height

        s3.ACTIVE_TASK_NAME = "walk"
        s3.ACTIVE_TASK = WalkForwardTask(distance_m=1.0)
        s3.MAX_STEPS = 8
        s3.NOMINAL_FRICTION = True
        s3.SENSOR_NOISE_LEVEL = 0.0
        s3.body_height = low_on_the_first_step
        try:
            episode = s3.simulate_episode(
                model,
                data,
                s3.read_actuated_qpos(model, data),
                [floor_id] + feet,
                torso,
                1.0,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
                controller=controllers.make_controller("walk", 40.0, 3.0),
            )
        finally:
            (
                s3.ACTIVE_TASK_NAME,
                s3.ACTIVE_TASK,
                s3.MAX_STEPS,
                s3.NOMINAL_FRICTION,
                s3.SENSOR_NOISE_LEVEL,
                s3.body_height,
            ) = previous
        self.assertAlmostEqual(episode["min_z"], dipped)
        self.assertEqual(episode["min_z_step"], 1)
        self.assertEqual(episode["performance_metrics"]["min_z"], episode["min_z"])
        self.assertTrue(episode["safety_failure"])
        self.assertEqual(episode["safety_failure"], episode["failed"])
        self.assertEqual(episode["safety_failure_reason"], "fall")
        self.assertFalse(episode["task_success"])
        self.assertEqual(episode["task_failure_reason"], "distance < 1m")
        self.assertEqual(episode["outcome"], "both")

    def test_recorded_min_height_is_the_checked_base_height(self) -> None:
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        torso = s3.find_torso_body_id(model)
        s3.reset_to_stance(model, data)
        previous = (
            s3.ACTIVE_TASK_NAME,
            s3.ACTIVE_TASK,
            s3.MAX_STEPS,
            s3.NOMINAL_FRICTION,
            s3.SENSOR_NOISE_LEVEL,
        )
        s3.ACTIVE_TASK_NAME = "walk"
        s3.ACTIVE_TASK = WalkForwardTask(distance_m=1.0)
        s3.MAX_STEPS = 40
        s3.NOMINAL_FRICTION = True
        s3.SENSOR_NOISE_LEVEL = 0.0
        try:
            episode = s3.simulate_episode(
                model,
                data,
                s3.read_actuated_qpos(model, data),
                [floor_id] + feet,
                torso,
                1.0,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
                record_trace=True,
                controller=controllers.make_controller("walk", 40.0, 3.0),
            )
        finally:
            (
                s3.ACTIVE_TASK_NAME,
                s3.ACTIVE_TASK,
                s3.MAX_STEPS,
                s3.NOMINAL_FRICTION,
                s3.SENSOR_NOISE_LEVEL,
            ) = previous
        checked = [float(episode["z_start"]), *[float(value) for value in episode["z"]]]
        self.assertAlmostEqual(episode["min_z"], min(checked))
        self.assertGreater(min(episode["z"]), s3.CONTACT_Z)
        self.assertFalse(episode["performance_metrics"]["fall"])
        self.assertFalse(episode["safety_failure"])
        self.assertEqual(episode["safety_failure_reason"], "")
        self.assertEqual(
            episode["outcome"],
            outcome_case(episode["task_success"], episode["safety_failure"]),
        )


class ContactSlipTest(unittest.TestCase):
    def test_contact_slip_counts_only_a_foot_that_stays_down(self) -> None:
        airborne, _, airborne_down = s3.advance_contact_slip(
            0.0, np.array([0.0, 0.0]), False, np.array([0.3, 0.0]), False
        )
        planted, _, planted_down = s3.advance_contact_slip(
            0.0, np.array([0.0, 0.0]), True, np.array([0.3, 0.0]), True
        )
        self.assertEqual(airborne, 0.0)
        self.assertFalse(airborne_down)
        self.assertAlmostEqual(planted, 0.3)
        self.assertTrue(planted_down)


if __name__ == "__main__":
    unittest.main()
