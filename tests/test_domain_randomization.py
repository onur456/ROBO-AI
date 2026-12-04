"""Domain randomization records, sampling, and report compatibility."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

import step3_batch_stress as s3
from domain_randomization import (
    analyze_report,
    compare_experiments,
    episode_domain,
    model_capabilities,
    sample_friction_force_stream,
)
from replay import build_manifest, compare_reports
from robot_profile import RobotProfile

ROOT = Path(__file__).resolve().parents[1]
GO2 = ROOT / "configs" / "go2.json"
PANDA = ROOT / "configs" / "arm_reach.json"
HISTORICAL = ROOT / "reports" / "check_go2_walk_safety.json"
PANDA_REPORT = ROOT / "reports" / "check_panda_reach_safety.json"


def _episode(episode: int, outcome: str, friction: float, force: float) -> dict:
    domain = episode_domain(
        experiment_seed=42,
        episode=episode,
        episode_seed=42000000 + episode,
        friction_enabled=True,
        friction_requested=friction,
        friction_applied=friction,
        friction_bounds=(0.05, 1.0),
        force_requested=force,
        force_applied=force,
        force_bounds=(-350.0, 350.0),
        timing_enabled=abs(force) > 0.0,
        impulse_start=450,
        impulse_end=500,
        mass_enabled=True,
        mass_sampled=1.0,
        mass_applied=1.0,
        joint_enabled=False,
        joint_sampled=[0.0],
        joint_applied=[0.0],
        position_noise_std=0.0,
        velocity_noise_std=0.0,
    )
    return {
        "episode": episode,
        "seed": 42000000 + episode,
        "outcome": outcome,
        "friction": friction,
        "lateral_force": force,
        "min_z": 0.25,
        "domain": domain,
    }


class SamplingTest(unittest.TestCase):
    def test_the_same_seed_repeats_the_friction_and_force_stream(self) -> None:
        first = sample_friction_force_stream(6, 42, (0.05, 1.0), (-350.0, 350.0))
        second = sample_friction_force_stream(6, 42, (0.05, 1.0), (-350.0, 350.0))
        self.assertEqual(first, second)
        self.assertEqual(s3.generate_episode_specs(6, 42), first)

    def test_a_different_seed_changes_the_stream(self) -> None:
        first = sample_friction_force_stream(4, 42)
        second = sample_friction_force_stream(4, 43)
        self.assertNotEqual(first, second)

    def test_reversed_bounds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sample_friction_force_stream(2, 1, (1.0, 0.05), (-10.0, 10.0))

    def test_a_disabled_parameter_keeps_the_applied_value(self) -> None:
        record = episode_domain(
            experiment_seed=7,
            episode=1,
            episode_seed=8,
            friction_enabled=False,
            friction_requested=0.2,
            friction_applied=0.8,
            friction_bounds=(0.05, 1.0),
            force_requested=0.0,
            force_applied=0.0,
            force_bounds=(0.0, 0.0),
            timing_enabled=False,
            impulse_start=450,
            impulse_end=500,
            mass_enabled=False,
            mass_sampled=1.0,
            mass_applied=1.0,
            joint_enabled=False,
            joint_sampled=[0.0],
            joint_applied=[0.0],
            position_noise_std=0.0,
            velocity_noise_std=0.0,
        )
        friction = record["parameters"][0]
        self.assertFalse(friction["enabled"])
        self.assertEqual(friction["applied"], 0.8)
        mass = next(row for row in record["parameters"] if row["name"] == "torso_mass_scale")
        self.assertFalse(mass["enabled"])
        self.assertEqual(mass["applied"], 1.0)
        again = json.loads(json.dumps(record))
        self.assertEqual(again["episode_seed"], record["episode_seed"])

    def test_negative_friction_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            episode_domain(
                experiment_seed=1,
                episode=1,
                episode_seed=2,
                friction_enabled=True,
                friction_requested=-0.1,
                friction_applied=-0.1,
                friction_bounds=(-1.0, 1.0),
                force_requested=0.0,
                force_applied=0.0,
                force_bounds=(0.0, 0.0),
                timing_enabled=False,
                impulse_start=450,
                impulse_end=500,
                mass_enabled=False,
                mass_sampled=1.0,
                mass_applied=1.0,
                joint_enabled=False,
                joint_sampled=[0.0],
                joint_applied=[0.0],
                position_noise_std=0.0,
                velocity_noise_std=0.0,
            )


class MujocoApplicationTest(unittest.TestCase):
    def test_friction_mass_impulse_and_noise_reach_mujoco(self) -> None:
        model = mujoco.MjModel.from_xml_path(str(s3.MODEL_PATH))
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        geoms = [floor_id] + feet
        written = s3.apply_episode_friction(model, geoms, 0.2, nominal=False)
        self.assertEqual(written, 0.2)
        self.assertEqual(float(model.geom_friction[feet[0], 0]), 0.2)
        torso = s3.find_torso_body_id(model)
        origin = float(model.body_mass[torso])
        model.body_mass[torso] = origin * 1.02
        self.assertAlmostEqual(float(model.body_mass[torso]) / origin, 1.02)
        s3.apply_torso_impulse(data, torso, 450, 125.0, impulse_start=450, impulse_end=500)
        self.assertEqual(float(data.xfrc_applied[torso, 1]), 125.0)
        s3.reset_to_stance(model, data)
        clean = s3.joint_observation(model, data, None, 0.0, 0.0, 0.0)
        noisy = s3.joint_observation(
            model, data, np.random.default_rng(5), 0.03, 0.0, 0.0
        )
        self.assertFalse(np.allclose(clean["q"], noisy["q"]))
        self.assertTrue(np.allclose(clean["v"], noisy["v"]))

    def test_a_short_go2_episode_records_sampled_and_applied_values(self) -> None:
        model = mujoco.MjModel.from_xml_path(str(s3.MODEL_PATH))
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        geoms = [floor_id] + feet
        torso = s3.find_torso_body_id(model)
        target = s3.read_actuated_qpos(model, data)
        previous = s3.MAX_STEPS
        try:
            s3.MAX_STEPS = 1
            s3.NOMINAL_FRICTION = False
            s3.SEED = 42
            first = s3.simulate_episode(
                model, data, target, geoms, torso, 0.2, 10.0, 40.0, 3.0,
                episode=1, jitter=True,
            )
            second = s3.simulate_episode(
                model, data, target, geoms, torso, 0.2, 10.0, 40.0, 3.0,
                episode=1, jitter=True,
            )
            other = s3.simulate_episode(
                model, data, target, geoms, torso, 0.2, 10.0, 40.0, 3.0,
                episode=2, jitter=True,
            )
        finally:
            s3.MAX_STEPS = previous
        self.assertEqual(first["domain"], second["domain"])
        self.assertEqual(first["z_end"], second["z_end"])
        self.assertNotEqual(first["domain"]["episode_seed"], other["domain"]["episode_seed"])
        friction = next(row for row in first["domain"]["parameters"] if row["name"] == "ground_friction")
        self.assertTrue(friction["enabled"])
        self.assertEqual(friction["sampled"], 0.2)
        self.assertEqual(friction["applied"], 0.2)
        self.assertEqual(float(model.geom_friction[feet[0], 0]), 0.2)
        mass = next(row for row in first["domain"]["parameters"] if row["name"] == "torso_mass_scale")
        other_mass = next(row for row in other["domain"]["parameters"] if row["name"] == "torso_mass_scale")
        self.assertTrue(mass["enabled"])
        self.assertNotEqual(mass["sampled"], other_mass["sampled"])
        blob = json.dumps(first["domain"])
        self.assertIn("applied", blob)
        restored = json.loads(blob)
        self.assertEqual(restored["parameters"][0]["applied"], 0.2)

    def test_panda_does_not_gain_a_base_impulse_or_new_thresholds(self) -> None:
        go2 = json.loads(GO2.read_text(encoding="utf-8"))
        panda = json.loads(PANDA.read_text(encoding="utf-8"))
        self.assertEqual(go2["contact_z"], 0.12)
        self.assertEqual(go2["tilt_fail_deg"], 45)
        self.assertEqual(panda["ee_tracking_limit_m"], 0.05)
        self.assertEqual(panda["target_xyz"], [0.8, 0.5, 0.5])
        self.assertEqual(panda["impulse_mode"], "none")
        profile = RobotProfile(PANDA)
        s3.apply_robot_profile(profile)
        s3.activate_task("reach")
        previous = s3.MAX_STEPS
        try:
            s3.MAX_STEPS = 1
            model = s3.load_robot_model(profile.model_path, announce=False)
            data = mujoco.MjData(model)
            floor_id = s3.find_floor_geom_id(model)
            result = s3.simulate_episode(
                model,
                data,
                s3.read_actuated_qpos(model, data),
                [floor_id],
                s3.find_torso_body_id(model),
                0.4,
                120.0,
                40.0,
                3.0,
                episode=1,
                jitter=False,
            )
        finally:
            s3.MAX_STEPS = previous
            s3.apply_robot_profile(RobotProfile(s3.DEFAULT_CONFIG))
            s3.activate_task("hold")
        force = next(row for row in result["domain"]["parameters"] if row["name"] == "lateral_impact")
        self.assertEqual(force["sampled"], 120.0)
        self.assertEqual(force["applied"], 0.0)
        self.assertFalse(force["enabled"])
        self.assertEqual(force["status"], "unsupported")
        self.assertIn("not written", force["note"])
        self.assertIn("lateral_impact", result["domain"]["audit"]["unsupported"])
        self.assertNotIn("lateral_impact", result["domain"]["audit"]["disabled"])


class ReportCompatibilityTest(unittest.TestCase):
    def test_historical_reports_stay_readable_without_new_meanings(self) -> None:
        payload = json.loads(HISTORICAL.read_text(encoding="utf-8"))
        before = json.dumps(payload["episodes"][0])
        analysis = analyze_report(payload)
        self.assertFalse(analysis["available"])
        self.assertFalse(analysis["proven_root_cause"])
        self.assertEqual(json.dumps(payload["episodes"][0]), before)
        panda = json.loads(PANDA_REPORT.read_text(encoding="utf-8"))
        self.assertIn("episodes", panda)
        manifest = build_manifest({"config": {}}, payload)
        self.assertIn("domain_randomization", manifest)
        compared = compare_reports(str(HISTORICAL), str(HISTORICAL))
        self.assertEqual(compared["verdict"], "exact")
        self.assertEqual(compared["simulation_state"], "unavailable")
        self.assertIn("not verified", compared["detail"])
        self.assertEqual(compared["parameter_samples"], "not_recorded")

    def test_failure_ranges_name_association_and_a_small_sample_stays_inconclusive(self) -> None:
        low = [_episode(index, "success", 0.1, 0.0) for index in range(1, 7)]
        high = [_episode(index, "safety_only", 0.9, 200.0) for index in range(7, 13)]
        report = {
            "episodes": low + high,
            "domain_randomization": {"parameters": [{"name": "ground_friction", "enabled": True}]},
        }
        analysis = analyze_report(report)
        self.assertFalse(analysis["proven_root_cause"])
        self.assertIn("not a proven root cause", analysis["note"].lower())
        friction_rows = [row for row in analysis["ranges"] if row["parameter"] == "ground_friction"]
        self.assertGreaterEqual(len(friction_rows), 2)
        safest = min(friction_rows, key=lambda row: row["minimum"])
        riskiest = max(friction_rows, key=lambda row: row["maximum"])
        self.assertEqual(safest["safety_failure_rate"], 0.0)
        self.assertEqual(riskiest["safety_failure_rate"], 1.0)
        small = analyze_report({"episodes": low[:2]})
        self.assertTrue(any("inconclusive" in warning.lower() for warning in small["warnings"]))

    def test_experiment_comparison_keeps_sample_size_and_configuration(self) -> None:
        left = {"episodes": [_episode(1, "success", 0.2, 0.0)], "domain_randomization": {
            "parameters": [{"name": "ground_friction", "enabled": True}]
        }}
        right = {
            "episodes": [_episode(index, "safety_only", 0.8, 10.0) for index in range(1, 6)],
            "domain_randomization": {
                "parameters": [{"name": "ground_friction", "enabled": False}]
            },
        }
        compared = compare_experiments(left, right)
        self.assertFalse(compared["proven_root_cause"])
        self.assertEqual(compared["episodes"]["a"], 1)
        self.assertEqual(compared["episodes"]["b"], 5)
        self.assertTrue(any("Sample size differs" in warning for warning in compared["warnings"]))
        self.assertTrue(any("configuration differs" in warning for warning in compared["warnings"]))
        self.assertIsNotNone(compared["success_rate_ci95"]["b"])


def _physical_episode(domain: dict, **overrides) -> dict:
    row = {
        "outcome": "success",
        "failed": False,
        "task_success": True,
        "safety_failure": False,
        "seed": 42000127,
        "controller_version": "pd",
        "simulator": "mujoco",
        "min_z": 0.27,
        "final_z": 0.27,
        "z_end": 0.27,
        "saturation_frac": 0.0,
        "max_abs_roll": 0.0,
        "max_abs_pitch": 0.0,
        "contact_slip_m": 0.0,
        "y_end": 0.0,
        "domain": domain,
    }
    row.update(overrides)
    return row


class Sprint61ReliabilityTest(unittest.TestCase):
    def test_nominal_baseline_disables_mass_and_joint_samples(self) -> None:
        record = episode_domain(
            experiment_seed=42,
            episode=1,
            episode_seed=42000127,
            friction_enabled=False,
            friction_requested=0.2,
            friction_applied=0.8,
            friction_bounds=(0.05, 1.0),
            force_requested=0.0,
            force_applied=0.0,
            force_bounds=(0.0, 0.0),
            timing_enabled=False,
            impulse_start=450,
            impulse_end=500,
            mass_enabled=False,
            mass_sampled=1.02,
            mass_applied=1.0,
            joint_enabled=False,
            joint_sampled=[0.02],
            joint_applied=[0.0],
            position_noise_std=0.0,
            velocity_noise_std=0.0,
            impact_supported=True,
        )
        rows = {row["name"]: row for row in record["parameters"]}
        self.assertEqual(rows["torso_mass_scale"]["status"], "disabled")
        self.assertIsNone(rows["torso_mass_scale"]["sampled"])
        self.assertEqual(rows["torso_mass_scale"]["applied"], 1.0)
        self.assertFalse(rows["torso_mass_scale"]["enabled"])
        self.assertEqual(rows["joint_position_perturbation"]["status"], "disabled")
        self.assertIsNone(rows["joint_position_perturbation"]["sampled"])
        self.assertEqual(rows["joint_position_perturbation"]["applied"], [0.0])
        self.assertIn("torso_mass_scale", record["audit"]["disabled"])
        self.assertIn("joint_position_perturbation", record["audit"]["disabled"])

    def test_stress_jitter_still_records_mass_as_applied(self) -> None:
        model = mujoco.MjModel.from_xml_path(str(s3.MODEL_PATH))
        data = mujoco.MjData(model)
        floor_id = s3.find_floor_geom_id(model)
        feet = s3.find_foot_geom_ids(model)
        geoms = [floor_id] + feet
        torso = s3.find_torso_body_id(model)
        target = s3.read_actuated_qpos(model, data)
        previous = s3.MAX_STEPS
        try:
            s3.MAX_STEPS = 1
            s3.NOMINAL_FRICTION = False
            first = s3.simulate_episode(
                model, data, target, geoms, torso, 0.4, 25.0, 40.0, 3.0,
                episode=1, jitter=True,
            )
            second = s3.simulate_episode(
                model, data, target, geoms, torso, 0.4, 25.0, 40.0, 3.0,
                episode=2, jitter=True,
            )
        finally:
            s3.MAX_STEPS = previous
        first_mass = next(row for row in first["domain"]["parameters"] if row["name"] == "torso_mass_scale")
        second_mass = next(row for row in second["domain"]["parameters"] if row["name"] == "torso_mass_scale")
        self.assertEqual(first_mass["status"], "applied")
        self.assertNotEqual(first_mass["sampled"], second_mass["sampled"])
        self.assertEqual(first_mass["sampled"], first_mass["applied"])
        force = next(row for row in first["domain"]["parameters"] if row["name"] == "lateral_impact")
        self.assertEqual(force["status"], "applied")
        self.assertEqual(force["sampled"], 25.0)
        self.assertEqual(force["applied"], 25.0)

    def test_capabilities_mark_panda_impact_unsupported_and_go2_supported(self) -> None:
        panda = model_capabilities("none")
        go2 = model_capabilities("base")
        self.assertFalse(panda["external_impact"]["supported"])
        self.assertTrue(go2["external_impact"]["supported"])
        self.assertTrue(panda["ground_friction"]["supported"])
        self.assertTrue(panda["torso_mass_scale"]["supported"])
        self.assertTrue(panda["joint_position_perturbation"]["supported"])
        self.assertTrue(panda["joint_position_noise"]["supported"])

    def test_replay_separates_physical_metrics_from_samples_and_metadata(self) -> None:
        domain = episode_domain(
            experiment_seed=42,
            episode=1,
            episode_seed=42000127,
            friction_enabled=True,
            friction_requested=0.2,
            friction_applied=0.2,
            friction_bounds=(0.05, 1.0),
            force_requested=10.0,
            force_applied=10.0,
            force_bounds=(-350.0, 350.0),
            timing_enabled=True,
            impulse_start=450,
            impulse_end=500,
            mass_enabled=True,
            mass_sampled=1.01,
            mass_applied=1.01,
            joint_enabled=True,
            joint_sampled=[0.01],
            joint_applied=[0.01],
            position_noise_std=0.0,
            velocity_noise_std=0.0,
        )
        other = json.loads(json.dumps(domain))
        for row in other["parameters"]:
            if row["name"] == "ground_friction":
                row["sampled"] = 0.9
                row["applied"] = 0.9
        same = {
            "seed": 42,
            "scenario": "default",
            "controller": "pd",
            "sensor_noise_level": 0.0,
            "episodes": [_physical_episode(domain)],
        }
        metadata = json.loads(json.dumps(same))
        metadata["controller"] = "stance_shift"
        sampled = json.loads(json.dumps(same))
        sampled["episodes"][0]["domain"] = other
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            left = root / "left.json"
            meta = root / "meta.json"
            changed = root / "changed.json"
            left.write_text(json.dumps(same), encoding="utf-8")
            meta.write_text(json.dumps(metadata), encoding="utf-8")
            changed.write_text(json.dumps(sampled), encoding="utf-8")
            identical = compare_reports(str(left), str(left))
            config_only = compare_reports(str(left), str(meta))
            samples = compare_reports(str(left), str(changed))
        self.assertEqual(identical["verdict"], "exact")
        self.assertEqual(identical["outcome"], "match")
        self.assertEqual(identical["physical_metrics"], "match")
        self.assertEqual(identical["parameter_samples"], "match")
        self.assertEqual(identical["configuration"], "match")
        self.assertEqual(identical["simulation_state"], "unavailable")
        self.assertNotIn("bitwise", identical["detail"].lower())
        self.assertEqual(config_only["physical_metrics"], "match")
        self.assertEqual(config_only["configuration"], "different")
        self.assertEqual(config_only["outcome"], "match")
        self.assertIn("Configuration different", config_only["detail"])
        self.assertEqual(samples["physical_metrics"], "match")
        self.assertEqual(samples["parameter_samples"], "different")
        self.assertEqual(samples["verdict"], "different")


if __name__ == "__main__":
    unittest.main()
