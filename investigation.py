"""Failure records and one-parameter comparisons.

A paired result describes the trials that were run. It does not name a root cause.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from replay import CONTINUATION_NOTE, build_manifest
from step3_batch_stress import wilson_ci

ROOT = Path(__file__).resolve().parent
ISOLATION_PARAMETERS = ("kp", "kd", "sensor_noise_level")
MIN_PAIRS = 5
INCONCLUSIVE = "Evidence inconclusive"
REPRODUCED = "Failure reproduced"
NOT_REPRODUCED = "Failure not reproduced"
ASSOCIATED = "Associated with failure"
FAILURE_OUTCOMES = ("task_only", "safety_only", "both")
METRIC_FIELDS = (
    "min_z",
    "final_z",
    "saturation_frac",
    "max_abs_roll",
    "max_abs_pitch",
    "contact_slip_m",
    "ee_target_distance",
)


def load_report(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        raise ValueError(f"Report has no episode list: {path}")
    return payload


def episode_kind(episode: dict) -> str:
    outcome = episode.get("outcome")
    if outcome in ("success", *FAILURE_OUTCOMES):
        return str(outcome)
    if episode.get("failed") is True:
        return "unclassified_safety_flag"
    return "unclassified"


def is_failure(episode: dict) -> bool:
    kind = episode_kind(episode)
    return kind in FAILURE_OUTCOMES or kind == "unclassified_safety_flag"


def failed_episodes(report: dict) -> list[dict]:
    episodes = report.get("episodes") or []
    return [episode for episode in episodes if isinstance(episode, dict) and is_failure(episode)]


def _number(episode: dict, name: str):
    if name == "ee_target_distance":
        metrics = episode.get("performance_metrics")
        if isinstance(metrics, dict) and metrics.get(name) is not None:
            return float(metrics[name])
        return None
    value = episode.get(name)
    if value is None and isinstance(episode.get("performance_metrics"), dict):
        value = episode["performance_metrics"].get(name)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def manifest_for_report(report: dict) -> dict:
    friction = report.get("friction_configuration") if isinstance(report.get("friction_configuration"), dict) else {}
    job = {
        "config": {
            "model": report.get("robot_model") or (report.get("config") or {}).get("model_path"),
            "controller": report.get("controller"),
            "controller_version": report.get("controller_version"),
            "kp": report.get("kp"),
            "kd": report.get("kd"),
            "seed": report.get("seed"),
            "scenario": report.get("scenario"),
            "nominal_friction": friction.get("nominal"),
            "sensor_noise_level": report.get("sensor_noise_level"),
            "mission": report.get("mission"),
            "episodes": report.get("n_episodes"),
        }
    }
    return build_manifest(job, report)


def failure_view(report: dict, episode: dict, replay_result: dict | None = None) -> dict:
    """One stored episode. Task and safety stay in their own fields."""
    manifest = manifest_for_report(report)
    version = episode.get("controller_version") or report.get("controller_version")
    if not isinstance(version, str) or not version.strip():
        version = "unknown"
    kind = episode_kind(episode)
    fail_step = episode.get("fail_step")
    fail_time = episode.get("fail_time")
    return {
        "classification": kind,
        "outcome": episode.get("outcome"),
        "task_success": episode.get("task_success"),
        "safety_failure": episode.get("safety_failure"),
        "safety_flag": episode.get("failed"),
        "task_failure_reason": episode.get("task_failure_reason"),
        "safety_failure_reason": episode.get("safety_failure_reason") or episode.get("fail_reason"),
        "failure_step": fail_step,
        "failure_time_s": fail_time,
        "failure_timing_note": (
            None
            if fail_step is not None
            else "No safety failure step is stored. The task result is the score at the end of the episode."
        ),
        "robot_model": manifest.get("model_path"),
        "controller": manifest.get("controller"),
        "controller_version": version,
        "seed": episode.get("seed"),
        "initial_conditions": {
            "recorded_z_start": episode.get("z_start"),
            "qpos": None,
            "qvel": None,
            "note": CONTINUATION_NOTE,
        },
        "sampled_parameters": {
            "friction": episode.get("friction"),
            "lateral_force": episode.get("lateral_force"),
            "sensor_noise_level": episode.get("sensor_noise_level"),
            "mass_scale": episode.get("mass_scale"),
            "joint_jitter_rms": episode.get("joint_jitter_rms"),
            "impulse_start": episode.get("impulse_start"),
            "impulse_end": episode.get("impulse_end"),
        },
        "applied_parameters": {
            "kp": episode.get("kp", report.get("kp")),
            "kd": episode.get("kd", report.get("kd")),
            "friction": episode.get("contact_friction", episode.get("friction")),
            "lateral_force": episode.get("applied_lateral_force", episode.get("lateral_force")),
            "sensor_noise_level": episode.get("sensor_noise_level"),
        },
        "physical_metrics": {name: _number(episode, name) for name in METRIC_FIELDS},
        "manifest": manifest,
        "replay": {
            "available": bool(manifest.get("model_sha256")) and bool(manifest.get("controller")),
            "mode": "reset",
            "exact_continuation": False,
            "result": replay_result if replay_result is not None else "not_run",
            "note": CONTINUATION_NOTE,
        },
    }


def base_profile(report: dict) -> dict:
    """Profile that reruns the stored episode, with the three isolatable values explicit."""
    config_path = report.get("config_path")
    if config_path and Path(config_path).is_file():
        profile = json.loads(Path(config_path).read_text(encoding="utf-8"))
    else:
        profile = dict(report.get("config") or {})
    if not isinstance(profile, dict):
        profile = {}
    kp = report.get("kp")
    kd = report.get("kd")
    noise = report.get("sensor_noise_level")
    profile["kp"] = float(40.0 if kp is None else kp)
    profile["kd"] = float(3.0 if kd is None else kd)
    profile["sensor_noise_level"] = float(0.0 if noise is None else noise)
    return profile


def apply_parameter(profile: dict, parameter: str, value: float) -> dict:
    if parameter not in ISOLATION_PARAMETERS:
        raise ValueError(f"Unsupported parameter: {parameter}")
    updated = json.loads(json.dumps(profile))
    updated[parameter] = float(value)
    return updated


def changed_keys(before: dict, after: dict) -> list[str]:
    keys = set(before) | set(after)
    return sorted(key for key in keys if before.get(key) != after.get(key))


def isolation_profiles(report: dict, parameter: str, value: float) -> tuple[dict, dict, dict]:
    original = base_profile(report)
    modified = apply_parameter(original, parameter, value)
    changes = changed_keys(original, modified)
    if changes != [parameter]:
        raise RuntimeError(f"Isolation changed {changes}, not only {parameter}.")
    return original, modified, {
        "parameter": parameter,
        "original": original.get(parameter),
        "modified": modified.get(parameter),
    }


def isolation_command(
    profile_path: Path,
    profile: dict,
    report: dict,
    episodes: int,
    report_path: Path,
    job_id: str | None = None,
) -> list[str]:
    from controller_policy import controller_is_trusted

    mission = str(report.get("mission") or report.get("task") or "hold")
    if mission not in {"walk", "reach", "hold"}:
        mission = "hold"
    controller = str(report.get("controller") or "pd")
    allowed, reason = controller_is_trusted(controller)
    if not allowed:
        raise ValueError(reason)
    friction = report.get("friction_configuration") if isinstance(report.get("friction_configuration"), dict) else {}
    command = [
        sys.executable,
        str(ROOT / "step3_batch_stress.py"),
        "--mode",
        "quick",
        "--config",
        str(profile_path),
        "--episodes",
        str(int(episodes)),
        "--scenario",
        str(report.get("scenario") or "slip_only"),
        "--controller",
        controller,
        "--task",
        mission,
        "--sensor-noise",
        str(float(profile.get("sensor_noise_level") or 0.0)),
        "--report",
        str(report_path),
        "--seed",
        str(int(report.get("seed") or 42)),
    ]
    if friction.get("nominal"):
        command.append("--nominal-friction")
    if job_id:
        command.extend(["--job-id", str(job_id)])
    return command


def pair_episodes(original: list[dict], modified: list[dict], seeds: set[int] | None = None) -> list[tuple[dict, dict]]:
    by_seed = {}
    for episode in modified:
        seed = episode.get("seed")
        if seed is None:
            continue
        by_seed[int(seed)] = episode
    pairs = []
    for episode in original:
        seed = episode.get("seed")
        if seed is None or int(seed) not in by_seed:
            continue
        if seeds is not None and int(seed) not in seeds:
            continue
        pairs.append((episode, by_seed[int(seed)]))
    return pairs


def _count(episodes: list[dict], kind: str) -> int:
    if kind == "success":
        return sum(episode.get("outcome") == "success" for episode in episodes)
    if kind == "task":
        return sum(episode.get("outcome") in ("task_only", "both") for episode in episodes)
    if kind == "safety":
        return sum(
            episode.get("outcome") in ("safety_only", "both")
            or (episode.get("outcome") is None and episode.get("failed") is True)
            for episode in episodes
        )
    raise ValueError(kind)


def _rate_row(original: list[dict], modified: list[dict], kind: str) -> dict:
    n = len(original)
    left = _count(original, kind)
    right = _count(modified, kind)
    left_ci = wilson_ci(left, n)
    right_ci = wilson_ci(right, n)

    def clean(value: float):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value

    return {
        "n": n,
        "original_count": left,
        "modified_count": right,
        "original_rate": None if n == 0 else left / n,
        "modified_rate": None if n == 0 else right / n,
        "difference": None if n == 0 else (right - left) / n,
        "original_ci95": [clean(left_ci[0]), clean(left_ci[1])],
        "modified_ci95": [clean(right_ci[0]), clean(right_ci[1])],
    }


def _observation(pairs: list[tuple[dict, dict]]) -> str:
    relevant = [(left, right) for left, right in pairs if episode_kind(left) != "success"]
    if not relevant:
        return INCONCLUSIVE
    notes = []
    for left, right in relevant:
        before = episode_kind(left)
        after = episode_kind(right)
        if before == after:
            notes.append("same")
        elif before == "unclassified_safety_flag" and after in {"safety_only", "both", "unclassified_safety_flag"}:
            notes.append("same")
        elif after == "success":
            notes.append("cleared")
        else:
            notes.append("other")
    if all(note == "same" for note in notes):
        return REPRODUCED
    if all(note == "cleared" for note in notes):
        return NOT_REPRODUCED
    return INCONCLUSIVE


def _intervals_overlap(left: list[float], right: list[float]) -> bool:
    return not (right[1] < left[0] or left[1] < right[0])


def _conclusion(n: int, observation: str, rates: dict, original: list[dict]) -> tuple[str, str]:
    if n < MIN_PAIRS:
        return (
            INCONCLUSIVE,
            f"Sample size is {n} paired trials. A rate conclusion needs at least {MIN_PAIRS}.",
        )
    kinds = []
    if any(episode.get("outcome") in ("task_only", "both") for episode in original):
        kinds.append("task")
    if any(
        episode.get("outcome") in ("safety_only", "both")
        or (episode.get("outcome") is None and episode.get("failed") is True)
        for episode in original
    ):
        kinds.append("safety")
    if not kinds:
        return INCONCLUSIVE, "The original episodes have no recorded task or safety failure."
    separated = True
    overlap = False
    for kind in kinds:
        left = rates[kind]["original_ci95"]
        right = rates[kind]["modified_ci95"]
        if not (right[1] < left[0]):
            separated = False
        if _intervals_overlap(left, right):
            overlap = True
    if separated:
        return (
            ASSOCIATED,
            "The modified configuration has a lower failure rate on the recorded failure type. This is not a proven root cause.",
        )
    if observation == REPRODUCED:
        return (
            REPRODUCED,
            "The failure still appears under the modified value. Overlapping intervals do not identify the parameter as the cause.",
        )
    if observation == NOT_REPRODUCED and overlap:
        return (
            INCONCLUSIVE,
            "The paired trials did not reproduce the failure, and the confidence intervals still overlap.",
        )
    if observation == NOT_REPRODUCED:
        return NOT_REPRODUCED, "The paired trials did not reproduce the failure. This is not a proven root cause."
    return INCONCLUSIVE, "The paired outcomes do not support one conclusion."


def _metric_rows(pairs: list[tuple[dict, dict]]) -> dict:
    rows = {}
    for name in METRIC_FIELDS:
        deltas = []
        for left, right in pairs:
            old = _number(left, name)
            new = _number(right, name)
            if old is None or new is None:
                continue
            deltas.append(new - old)
        rows[name] = {
            "n": len(deltas),
            "mean_difference": None if not deltas else sum(deltas) / len(deltas),
        }
    return rows


def compare_conditions(
    original: list[dict],
    modified: list[dict],
    seeds: set[int] | None = None,
) -> dict:
    pairs = pair_episodes(original, modified, seeds)
    left = [item[0] for item in pairs]
    right = [item[1] for item in pairs]
    n = len(pairs)
    rates = {kind: _rate_row(left, right, kind) for kind in ("success", "task", "safety")}
    observation = _observation(pairs)
    conclusion, limitation = _conclusion(n, observation, rates, left)
    return {
        "n_pairs": n,
        "observation": observation,
        "conclusion": conclusion,
        "limitation": limitation,
        "rates": rates,
        "metric_differences": _metric_rows(pairs),
        "proven_root_cause": False,
    }


def save_investigation(record: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def load_investigation(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "comparison" not in payload:
        raise ValueError(f"Investigation record is incomplete: {path}")
    return payload
