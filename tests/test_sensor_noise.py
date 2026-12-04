"""Sensor noise changes the observation and leaves the simulated joint position alone."""

from __future__ import annotations

import unittest

import mujoco
import numpy as np

import step3_batch_stress as s3


class SensorNoiseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = mujoco.MjModel.from_xml_path(s3.MODEL_PATH)
        cls.data = mujoco.MjData(cls.model)
        s3.reset_to_stance(cls.model, cls.data)

    def test_enabled_noise_changes_the_observation_and_disabled_noise_does_not(self) -> None:
        qpos = np.array(self.data.qpos, copy=True)
        clean = s3.joint_observation(self.model, self.data, np.random.default_rng(1), 0.0, 0.0, 0.0)
        noisy = s3.joint_observation(
            self.model,
            self.data,
            np.random.default_rng(1),
            s3.SENSOR_NOISE_WHEN_ENABLED,
            0.0,
            0.0,
        )
        np.testing.assert_allclose(clean["q"], s3.read_actuated_qpos(self.model, self.data))
        self.assertFalse(np.allclose(clean["q"], noisy["q"]))
        np.testing.assert_allclose(self.data.qpos, qpos)
        self.assertEqual(s3.resolved_sensor_noise(None, 0.0), (0.0, 0.0))
        self.assertEqual(
            s3.resolved_sensor_noise(None, s3.SENSOR_NOISE_WHEN_ENABLED),
            (s3.SENSOR_NOISE_WHEN_ENABLED, 0.0),
        )
        self.assertEqual(
            s3.resolved_sensor_noise({"kind": "noise", "q": 0.12, "v": 1.2}, 0.0),
            (0.12, 1.2),
        )

    def test_an_episode_records_the_noise_level_it_applied(self) -> None:
        previous_level = s3.SENSOR_NOISE_LEVEL
        previous_steps = s3.MAX_STEPS
        try:
            s3.SENSOR_NOISE_LEVEL = 0.0
            s3.MAX_STEPS = 2
            floor_id = s3.find_floor_geom_id(self.model)
            feet = s3.find_foot_geom_ids(self.model)
            torso = s3.find_torso_body_id(self.model)
            data = mujoco.MjData(self.model)
            s3.reset_to_stance(self.model, data)
            quiet = s3.simulate_episode(
                self.model,
                data,
                s3.read_actuated_qpos(self.model, data),
                [floor_id] + feet,
                torso,
                0.8,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
            )
            s3.SENSOR_NOISE_LEVEL = s3.SENSOR_NOISE_WHEN_ENABLED
            loud = s3.simulate_episode(
                self.model,
                data,
                s3.read_actuated_qpos(self.model, data),
                [floor_id] + feet,
                torso,
                0.8,
                0.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
            )
        finally:
            s3.SENSOR_NOISE_LEVEL = previous_level
            s3.MAX_STEPS = previous_steps
        self.assertEqual(quiet["sensor_noise_level"], 0.0)
        self.assertEqual(loud["sensor_noise_level"], s3.SENSOR_NOISE_WHEN_ENABLED)


if __name__ == "__main__":
    unittest.main()
