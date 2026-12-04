"""Friction sampling and the lateral hit are separate switches."""

from __future__ import annotations

import unittest
from pathlib import Path

import mujoco

import step3_batch_stress as s3
from dashboard.workspace import disturbance_plan, simulation_command


class DisturbancePlanTest(unittest.TestCase):
    def test_four_checkbox_combinations_keep_force_independent_of_friction(self) -> None:
        both = disturbance_plan(True, True)
        friction_only = disturbance_plan(True, False)
        impact_only = disturbance_plan(False, True)
        neither = disturbance_plan(False, False)
        self.assertEqual(both["friction_range"], tuple(s3.FRICTION_RANGE))
        self.assertEqual(both["force_range"], tuple(s3.LATERAL_FORCE_RANGE))
        self.assertFalse(both["nominal_friction"])
        self.assertEqual(friction_only["friction_range"], tuple(s3.FRICTION_RANGE))
        self.assertEqual(friction_only["force_range"], (0.0, 0.0))
        self.assertIsNone(impact_only["friction_range"])
        self.assertEqual(impact_only["force_range"], tuple(s3.LATERAL_FORCE_RANGE))
        self.assertTrue(impact_only["nominal_friction"])
        self.assertEqual(impact_only["scenario"], "default")
        self.assertIsNone(neither["friction_range"])
        self.assertEqual(neither["force_range"], (0.0, 0.0))
        self.assertNotEqual(impact_only["force_range"], s3.NOMINAL_FORCE_RANGE)

    def test_nominal_friction_keeps_the_compiled_coefficient(self) -> None:
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        geoms = [floor_id] + feet
        before = s3.compiled_sliding_friction(model, geoms)
        kept = s3.apply_episode_friction(model, geoms, 0.05, nominal=True)
        self.assertEqual(kept, before)
        self.assertEqual(s3.compiled_sliding_friction(model, geoms), before)
        written = s3.apply_episode_friction(model, geoms, 0.05, nominal=False)
        self.assertEqual(written, 0.05)
        self.assertEqual(float(model.geom_friction[feet[0], 0]), 0.05)

    def test_an_episode_records_nominal_friction_and_the_requested_force(self) -> None:
        model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        torso = s3.find_torso_body_id(model)
        geoms = [floor_id] + feet
        s3.reset_to_stance(model, data)
        compiled = s3.compiled_sliding_friction(model, geoms)
        previous_flag = s3.NOMINAL_FRICTION
        previous_steps = s3.MAX_STEPS
        try:
            s3.MAX_STEPS = 1
            s3.NOMINAL_FRICTION = True
            nominal = s3.simulate_episode(
                model, data, s3.read_actuated_qpos(model, data), geoms, torso,
                0.05, 350.0, 40.0, 3.0, episode=1, jitter=False,
            )
            s3.NOMINAL_FRICTION = False
            sampled = s3.simulate_episode(
                model, data, s3.read_actuated_qpos(model, data), geoms, torso,
                0.05, -350.0, 40.0, 3.0, episode=2, jitter=False,
            )
        finally:
            s3.NOMINAL_FRICTION = previous_flag
            s3.MAX_STEPS = previous_steps
        self.assertEqual(nominal["friction"], compiled)
        self.assertEqual(nominal["lateral_force"], 350.0)
        self.assertEqual(sampled["friction"], 0.05)
        self.assertEqual(sampled["lateral_force"], -350.0)

    def test_the_launch_command_carries_the_friction_flag_without_shrinking_the_hit(self) -> None:
        command = simulation_command(
            Path("configs/go2.json"),
            10,
            disturbance_plan(False, True)["scenario"],
            "pd",
            Path("reports/x.json"),
            nominal_friction=True,
        )
        self.assertIn("--scenario", command)
        self.assertEqual(command[command.index("--scenario") + 1], "default")
        self.assertIn("--nominal-friction", command)
        quiet = simulation_command(
            Path("configs/go2.json"),
            10,
            disturbance_plan(True, True)["scenario"],
            "pd",
            Path("reports/x.json"),
            nominal_friction=False,
        )
        self.assertNotIn("--nominal-friction", quiet)


if __name__ == "__main__":
    unittest.main()
