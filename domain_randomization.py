"""Parameters the stress runner already writes into MuJoCo, sampled per episode.

Ranges are the ones compiled into this runner for the current Go2 stress
scenarios. They are not limits for every robot. A disabled parameter is left
at the model value. Correlation in a report is not a root cause.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

MIN_SAMPLE = 5
INCONCLUSIVE = "Evidence inconclusive"
ASSOCIATED = "Associated with failure"
NOT_A_CAUSE = "This is not a proven root cause."

# Widest ranges the quick stress path already uses. A run can narrow them.
GROUND_FRICTION_RANGE = (0.05, 1.0)
LATERAL_FORCE_RANGE = (-350.0, 350.0)
MASS_SCALE_RANGE = (0.97, 1.03)
JOINT_PERTURBATION_RAD = 0.02
IMPULSE_SHIFT_STEPS = 10
IMPULSE_START = 450
IMPULSE_END = 500


def file_sha256(path: str | Path | None) -> str | None:
    if not path:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"A randomization sample is not finite: {value!r}")
    return number


def _bounds(bounds: tuple[float, float], name: str) -> tuple[float, float]:
    lo = _finite(bounds[0])
    hi = _finite(bounds[1])
    if hi < lo:
        raise ValueError(f"{name} bounds are reversed: {lo} to {hi}")
    return lo, hi


def _uniform(rng: np.random.Generator, bounds: tuple[float, float], name: str) -> float:
    lo, hi = _bounds(bounds, name)
    if abs(hi - lo) <= 1e-15:
        drawn = lo
    else:
        drawn = float(rng.uniform(lo, hi))
    if drawn < lo - 1e-9 or drawn > hi + 1e-9:
        raise ValueError(f"{name} sample {drawn} is outside {lo} to {hi}")
    return drawn


def sample_friction_force_stream(
    n_episodes: int,
    seed: int,
    friction_range: tuple[float, float] | None = None,
    force_range: tuple[float, float] | None = None,
) -> list[tuple[int, float, float]]:
    """One deterministic stream for a whole experiment.

    Episode 1 consumes the first two draws. Replaying the same seed, count,
    and ranges reproduces the same pairs. A single episode number is not a
    separate stream: its pair depends on the earlier draws.
    """
    count = int(n_episodes)
    if count < 1:
        raise ValueError("Episode count must be at least 1.")
    mu_range = GROUND_FRICTION_RANGE if friction_range is None else friction_range
    fy_range = LATERAL_FORCE_RANGE if force_range is None else force_range
    rng = np.random.default_rng(int(seed))
    rows: list[tuple[int, float, float]] = []
    for episode in range(1, count + 1):
        rows.append(
            (
                episode,
                _uniform(rng, mu_range, "ground_friction"),
                _uniform(rng, fy_range, "lateral_impact"),
            )
        )
    return rows


def _json_number(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_json_number(item) for item in value]
    if isinstance(value, (bool, str)):
        return value
    number = _finite(value)
    return number


def _parameter(
    name: str,
    category: str,
    units: str,
    distribution: str,
    bounds: tuple[float, float],
    application: str,
    *,
    enabled: bool,
    sampled,
    applied,
    note: str | None = None,
    status: str | None = None,
) -> dict:
    lo, hi = _bounds(bounds, name)
    chosen = status or ("applied" if enabled else "disabled")
    if chosen not in {"applied", "disabled", "unsupported"}:
        raise ValueError(f"Unknown parameter status: {chosen}")
    row = {
        "name": name,
        "category": category,
        "units": units,
        "distribution": distribution,
        "minimum": lo,
        "maximum": hi,
        "enabled": chosen == "applied",
        "status": chosen,
        "sampled": None if sampled is None else _json_number(sampled),
        "applied": _json_number(applied),
        "application": application,
    }
    if note:
        row["note"] = note
    if chosen == "applied" and row["sampled"] is None:
        raise ValueError(f"{name} is applied but has no sample")
    return row


def episode_domain(
    *,
    experiment_seed: int,
    episode: int,
    episode_seed: int,
    friction_enabled: bool,
    friction_requested: float,
    friction_applied: float,
    friction_bounds: tuple[float, float],
    force_requested: float,
    force_applied: float,
    force_bounds: tuple[float, float],
    timing_enabled: bool,
    impulse_start: int,
    impulse_end: int,
    mass_enabled: bool,
    mass_sampled: float,
    mass_applied: float,
    joint_enabled: bool,
    joint_sampled: list[float],
    joint_applied: list[float],
    position_noise_std: float,
    velocity_noise_std: float,
    impact_supported: bool = True,
    friction_supported: bool = True,
) -> dict:
    """Sampled request and the value written into MuJoCo for one episode."""
    friction_note = None
    if not friction_supported:
        friction_status = "unsupported"
        friction_note = "This model has no geom whose sliding friction this runner writes."
    elif friction_enabled:
        friction_status = "applied"
    else:
        friction_status = "disabled"
        friction_note = "Nominal friction. The compiled sliding coefficient is kept."
    if not impact_supported:
        force_status = "unsupported"
        force_note = (
            "Unsupported on this model. impulse_mode is none, so the sampled "
            "force was not written to xfrc_applied."
        )
    elif abs(float(force_applied)) <= 1e-12:
        force_status = "disabled"
        force_note = "No external force is written for this episode."
    else:
        force_status = "applied"
        force_note = None
    position_noise = _finite(position_noise_std)
    velocity_noise = _finite(velocity_noise_std)
    if position_noise < 0.0 or velocity_noise < 0.0:
        raise ValueError("Sensor noise standard deviation cannot be negative.")
    if friction_enabled and _finite(friction_applied) < 0.0:
        raise ValueError("Applied sliding friction cannot be negative.")
    if mass_enabled and _finite(mass_applied) <= 0.0:
        raise ValueError("Applied torso mass scale must be positive.")
    parameters = [
        _parameter(
            "ground_friction",
            "physical",
            "MuJoCo sliding friction",
            "uniform",
            friction_bounds,
            "model.geom_friction[floor and foot geoms, 0]",
            enabled=friction_status == "applied",
            sampled=friction_requested,
            applied=friction_applied,
            note=friction_note,
            status=friction_status,
        ),
        _parameter(
            "lateral_impact",
            "environment",
            "N",
            "uniform",
            force_bounds,
            "data.xfrc_applied[impulse body] during the impact window",
            enabled=force_status == "applied",
            sampled=force_requested,
            applied=force_applied,
            note=force_note,
            status=force_status,
        ),
        _parameter(
            "impact_timing",
            "environment",
            "step",
            "uniform_integer_shift",
            (
                float(IMPULSE_START - IMPULSE_SHIFT_STEPS),
                float(IMPULSE_END + IMPULSE_SHIFT_STEPS),
            ),
            "inclusive step window passed to apply_torso_impulse",
            enabled=force_status == "applied" and bool(timing_enabled),
            sampled=impulse_start if force_status == "applied" and timing_enabled else None,
            applied=impulse_start if force_status == "applied" else None,
            note=(
                force_note
                if force_status != "applied"
                else f"Window end step {int(impulse_end)}."
            ),
            status=(
                "applied"
                if force_status == "applied" and timing_enabled
                else ("unsupported" if force_status == "unsupported" else "disabled")
            ),
        ),
        _parameter(
            "torso_mass_scale",
            "physical",
            "scale",
            "uniform",
            MASS_SCALE_RANGE,
            "model.body_mass[torso] then mj_setConst",
            enabled=mass_enabled,
            sampled=mass_sampled if mass_enabled else None,
            applied=mass_applied,
            note=None if mass_enabled else "Initial mass perturbation is off. The original body mass is kept.",
            status="applied" if mass_enabled else "disabled",
        ),
        _parameter(
            "joint_position_perturbation",
            "initial_condition",
            "rad",
            "uniform",
            (-JOINT_PERTURBATION_RAD, JOINT_PERTURBATION_RAD),
            "data.qpos of actuated joints after reset_to_stance, then clip_hinge_qpos",
            enabled=joint_enabled,
            sampled=joint_sampled if joint_enabled else None,
            applied=joint_applied if joint_enabled else [0.0] * len(list(joint_applied or [])),
            note=None if joint_enabled else "Initial joint perturbation is off. The reset pose is kept.",
            status="applied" if joint_enabled else "disabled",
        ),
        _parameter(
            "joint_position_noise",
            "sensor",
            "rad",
            "gaussian_per_step",
            (0.0, max(0.03, position_noise)),
            "added to the joint-position observation passed to the controller",
            enabled=position_noise > 0.0,
            sampled=position_noise,
            applied=position_noise,
            note="The standard deviation is fixed for the run. Each step draws N(0, std) from the episode seed.",
        ),
        _parameter(
            "joint_velocity_noise",
            "sensor",
            "rad/s",
            "gaussian_per_step",
            (0.0, max(0.0, velocity_noise)),
            "added to the joint-velocity observation passed to the controller",
            enabled=velocity_noise > 0.0,
            sampled=velocity_noise,
            applied=velocity_noise,
            note="The quick stress path leaves velocity noise at 0 unless a noise factor sets it.",
            status="applied" if velocity_noise > 0.0 else "disabled",
        ),
    ]
    for row in parameters:
        if row["name"] == "joint_position_noise" and row["status"] != "applied":
            row["status"] = "disabled"
            row["enabled"] = False
    audit = {
        "requested": {
            "ground_friction": _json_number(friction_requested),
            "lateral_impact": _json_number(force_requested),
            "torso_mass_scale": None if not mass_enabled else _json_number(mass_sampled),
            "joint_position_perturbation": None if not joint_enabled else _json_number(joint_sampled),
            "joint_position_noise": _json_number(position_noise),
            "joint_velocity_noise": _json_number(velocity_noise),
        },
        "sampled": {row["name"]: row["sampled"] for row in parameters},
        "applied": {row["name"]: row["applied"] for row in parameters},
        "unsupported": [row["name"] for row in parameters if row["status"] == "unsupported"],
        "disabled": [row["name"] for row in parameters if row["status"] == "disabled"],
    }
    return {
        "experiment_seed": int(experiment_seed),
        "episode": int(episode),
        "episode_seed": int(episode_seed),
        "parameters": parameters,
        "audit": audit,
        "initial_conditions": {
            "torso_mass_scale": {
                "sampled": None if not mass_enabled else _json_number(mass_sampled),
                "applied": _json_number(mass_applied),
            },
            "joint_position_perturbation_rad": {
                "sampled": None if not joint_enabled else _json_number(joint_sampled),
                "applied": _json_number(joint_applied) if joint_enabled else [0.0] * len(list(joint_applied)),
            },
        },
    }


def model_capabilities(impulse_mode: str) -> dict:
    """Effects this runner can write for the active robot profile."""
    impact = str(impulse_mode or "base") != "none"
    return {
        "ground_friction": {
            "supported": True,
            "reason": "Sliding friction is written on the contact geoms this runner selects.",
        },
        "external_impact": {
            "supported": impact,
            "reason": (
                "Lateral force is written to xfrc_applied during the impact window."
                if impact
                else "impulse_mode is none. A requested impact is not written to MuJoCo."
            ),
        },
        "torso_mass_scale": {
            "supported": True,
            "reason": "Torso body_mass is scaled when initial perturbation is on.",
        },
        "joint_position_perturbation": {
            "supported": True,
            "reason": "Actuated joint positions are perturbed when initial perturbation is on.",
        },
        "joint_position_noise": {
            "supported": True,
            "reason": "Noise is added to the joint-position observation passed to the controller.",
        },
        "joint_velocity_noise": {
            "supported": True,
            "reason": "The observation path can add velocity noise. Simulation Testing leaves it at 0.",
        },
    }


def run_configuration(
    *,
    nominal_friction: bool,
    sensor_noise_level: float,
    friction_range: tuple[float, float],
    force_range: tuple[float, float],
    jitter: bool,
    impact_supported: bool = True,
) -> dict:
    """Which of the verified parameters this run is allowed to change."""
    friction_bounds = _bounds(friction_range, "ground_friction")
    force_bounds = _bounds(force_range, "lateral_impact")
    force_requested = abs(force_bounds[1] - force_bounds[0]) > 1e-15 or abs(force_bounds[0]) > 1e-12
    if not impact_supported:
        force_enabled = False
        impact_status = "unsupported"
    elif force_requested:
        force_enabled = True
        impact_status = "applied"
    else:
        force_enabled = False
        impact_status = "disabled"
    noise = max(0.0, _finite(sensor_noise_level))
    return {
        "engine": "existing MuJoCo stress runner",
        "proven_root_cause": False,
        "parameters": [
            {
                "name": "ground_friction",
                "category": "physical",
                "distribution": "uniform",
                "minimum": friction_bounds[0],
                "maximum": friction_bounds[1],
                "default": "compiled model sliding friction",
                "enabled": not bool(nominal_friction),
                "status": "disabled" if nominal_friction else "applied",
                "units": "MuJoCo sliding friction",
                "application": "model.geom_friction[floor and foot geoms, 0]",
            },
            {
                "name": "lateral_impact",
                "category": "environment",
                "distribution": "uniform",
                "minimum": force_bounds[0],
                "maximum": force_bounds[1],
                "default": 0.0,
                "enabled": force_enabled,
                "status": impact_status,
                "note": None if impact_supported else "A requested impact is not written when impulse_mode is none.",
                "units": "N",
                "application": "data.xfrc_applied during the impact window",
            },
            {
                "name": "impact_timing",
                "category": "environment",
                "distribution": "uniform_integer_shift",
                "minimum": IMPULSE_START - IMPULSE_SHIFT_STEPS,
                "maximum": IMPULSE_END + IMPULSE_SHIFT_STEPS,
                "default": IMPULSE_START,
                "enabled": bool(jitter) and force_enabled,
                "status": "applied" if bool(jitter) and force_enabled else impact_status if not impact_supported else "disabled",
                "units": "step",
                "application": "inclusive step window passed to apply_torso_impulse",
            },
            {
                "name": "torso_mass_scale",
                "category": "physical",
                "distribution": "uniform",
                "minimum": MASS_SCALE_RANGE[0],
                "maximum": MASS_SCALE_RANGE[1],
                "default": 1.0,
                "enabled": bool(jitter),
                "status": "applied" if jitter else "disabled",
                "units": "scale",
                "application": "model.body_mass[torso] then mj_setConst",
            },
            {
                "name": "joint_position_perturbation",
                "category": "initial_condition",
                "distribution": "uniform",
                "minimum": -JOINT_PERTURBATION_RAD,
                "maximum": JOINT_PERTURBATION_RAD,
                "default": 0.0,
                "enabled": bool(jitter),
                "status": "applied" if jitter else "disabled",
                "units": "rad",
                "application": "data.qpos of actuated joints after reset",
            },
            {
                "name": "joint_position_noise",
                "category": "sensor",
                "distribution": "gaussian_per_step",
                "minimum": 0.0,
                "maximum": noise,
                "default": 0.0,
                "enabled": noise > 0.0,
                "status": "applied" if noise > 0.0 else "disabled",
                "units": "rad",
                "application": "joint-position observation passed to the controller",
            },
            {
                "name": "joint_velocity_noise",
                "category": "sensor",
                "distribution": "fixed",
                "minimum": 0.0,
                "maximum": 0.0,
                "default": 0.0,
                "enabled": False,
                "status": "disabled",
                "units": "rad/s",
                "application": "joint-velocity observation passed to the controller",
            },
        ],
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / den
    return (max(0.0, center - half), min(1.0, center + half))


def _episodes(report: dict) -> list[dict]:
    rows = report.get("episodes") if isinstance(report, dict) else None
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _summary(parameter: dict):
    sampled = parameter.get("sampled")
    if isinstance(sampled, list):
        if not sampled:
            return None
        values = [float(item) for item in sampled]
        return float(np.sqrt(np.mean(np.square(values))))
    if sampled is None:
        return None
    return float(sampled)


def _outcome(episode: dict) -> str | None:
    outcome = episode.get("outcome")
    if outcome in ("success", "task_only", "safety_only", "both"):
        return str(outcome)
    return None


def _parameter_rows(episode: dict) -> list[dict]:
    domain = episode.get("domain")
    if not isinstance(domain, dict):
        return []
    rows = domain.get("parameters")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _rate_block(episodes: list[dict]) -> dict:
    classified = [episode for episode in episodes if _outcome(episode) is not None]
    n = len(classified)
    success = sum(1 for episode in classified if _outcome(episode) == "success")
    task = sum(1 for episode in classified if _outcome(episode) in ("task_only", "both"))
    safety = sum(1 for episode in classified if _outcome(episode) in ("safety_only", "both"))
    warning = None
    if n < MIN_SAMPLE:
        warning = f"{INCONCLUSIVE}. A rate conclusion needs at least {MIN_SAMPLE} episodes."
    return {
        "n": n,
        "n_success": success,
        "n_task_failure": task,
        "n_safety_failure": safety,
        "success_rate": None if n == 0 else success / n,
        "task_failure_rate": None if n == 0 else task / n,
        "safety_failure_rate": None if n == 0 else safety / n,
        "success_rate_ci95": list(wilson_ci(success, n)) if n else None,
        "task_failure_rate_ci95": list(wilson_ci(task, n)) if n else None,
        "safety_failure_rate_ci95": list(wilson_ci(safety, n)) if n else None,
        "warning": warning,
        "proven_root_cause": False,
    }


def _ranges(values: list[float]) -> list[tuple[float, float]]:
    if not values:
        return []
    arr = np.asarray(values, dtype=float)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo <= 1e-12:
        return [(lo, hi)]
    edges = [lo]
    for edge in np.quantile(arr, [0.25, 0.5, 0.75, 1.0]):
        number = float(edge)
        if number > edges[-1] + 1e-12:
            edges.append(number)
    return list(zip(edges[:-1], edges[1:]))


def _in_range(value: float, bounds: tuple[float, float], last: bool) -> bool:
    lo, hi = bounds
    if abs(hi - lo) <= 1e-12:
        return abs(value - lo) <= 1e-9
    if last:
        return lo - 1e-12 <= value <= hi + 1e-12
    return lo - 1e-12 <= value < hi


def analyze_report(report: dict) -> dict:
    """Rates by sampled range. Old reports without a domain record are left as they are."""
    episodes = _episodes(report)
    recorded = [episode for episode in episodes if _parameter_rows(episode)]
    if not recorded:
        return {
            "available": False,
            "proven_root_cause": False,
            "note": (
                "This report has no domain-randomization record. "
                "Existing friction and force fields were left unchanged."
            ),
            "ranges": [],
            "combinations": [],
            "warnings": [],
        }
    names: list[str] = []
    for parameter in _parameter_rows(recorded[0]):
        if parameter.get("enabled") and parameter.get("name"):
            names.append(str(parameter["name"]))
    series: dict[str, list[tuple[dict, float]]] = {name: [] for name in names}
    for episode in recorded:
        for parameter in _parameter_rows(episode):
            name = str(parameter.get("name") or "")
            if name not in series or not parameter.get("enabled"):
                continue
            summary = _summary(parameter)
            if summary is None:
                continue
            series[name].append((episode, summary))
    ranges = []
    warnings = []
    overall = _rate_block(recorded)
    if overall["warning"]:
        warnings.append(overall["warning"])
    for name, points in series.items():
        values = [value for _episode, value in points]
        bins = _ranges(values)
        for index, bounds in enumerate(bins):
            last = index == len(bins) - 1
            chosen = [
                episode
                for episode, value in points
                if _in_range(value, bounds, last)
            ]
            block = _rate_block(chosen)
            if block["warning"]:
                warnings.append(f"{name} {bounds[0]:.4g} to {bounds[1]:.4g}: {block['warning']}")
            ranges.append({
                "parameter": name,
                "minimum": bounds[0],
                "maximum": bounds[1],
                **block,
            })
    combinations = _combinations(series, overall)
    for row in combinations:
        if row.get("warning"):
            warnings.append(row["warning"])
    example = []
    for parameter in _parameter_rows(recorded[0]):
        example.append({
            "name": parameter.get("name"),
            "enabled": bool(parameter.get("enabled")),
            "sampled": parameter.get("sampled"),
            "applied": parameter.get("applied"),
            "units": parameter.get("units"),
            "status": parameter.get("status") or ("applied" if parameter.get("enabled") else "disabled"),
            "note": parameter.get("note"),
        })
    return {
        "available": True,
        "proven_root_cause": False,
        "note": (
            "Rates describe this sample. A parameter range can be associated with "
            f"failures. {NOT_A_CAUSE} Both task and safety failures are counted in both rates."
        ),
        "n_episodes": len(recorded),
        "overall": overall,
        "ranges": ranges,
        "combinations": combinations,
        "warnings": warnings,
        "example_episode": {
            "episode": recorded[0].get("episode"),
            "seed": recorded[0].get("seed"),
            "parameters": example,
        },
    }


def _combinations(series: dict[str, list[tuple[dict, float]]], overall: dict) -> list[dict]:
    names = [name for name, points in series.items() if len(points) >= 2]
    rows = []
    overall_safety = overall.get("safety_failure_rate")
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            left_values = np.asarray([value for _episode, value in series[left_name]], dtype=float)
            right_values = np.asarray([value for _episode, value in series[right_name]], dtype=float)
            if float(left_values.max() - left_values.min()) <= 1e-12:
                continue
            if float(right_values.max() - right_values.min()) <= 1e-12:
                continue
            left_cut = float(np.quantile(left_values, 0.75))
            right_cut = float(np.quantile(right_values, 0.75))
            by_id = {id(episode): value for episode, value in series[right_name]}
            chosen = []
            for episode, value in series[left_name]:
                other = by_id.get(id(episode))
                if other is None:
                    continue
                if value >= left_cut and other >= right_cut:
                    chosen.append(episode)
            block = _rate_block(chosen)
            safety = block.get("safety_failure_rate")
            associated = (
                block["n"] >= MIN_SAMPLE
                and overall_safety is not None
                and safety is not None
                and safety >= float(overall_safety) + 0.15
            )
            warning = block["warning"]
            if not associated and warning is None:
                continue
            rows.append({
                "parameters": [left_name, right_name],
                "region": "both at or above the 75th percentile",
                "associated": associated,
                "wording": ASSOCIATED if associated else INCONCLUSIVE,
                "proven_root_cause": False,
                "warning": warning,
                **{key: block[key] for key in (
                    "n",
                    "safety_failure_rate",
                    "task_failure_rate",
                    "success_rate",
                    "safety_failure_rate_ci95",
                )},
            })
            if len(rows) >= 8:
                return rows
    return rows


def _distribution(report: dict, name: str) -> dict | None:
    values = []
    enabled = False
    for episode in _episodes(report):
        for parameter in _parameter_rows(episode):
            if parameter.get("name") != name:
                continue
            enabled = enabled or bool(parameter.get("enabled"))
            summary = _summary(parameter)
            if summary is not None and parameter.get("enabled"):
                values.append(summary)
    if not values and not enabled:
        return {"name": name, "enabled": False, "n": 0}
    if not values:
        return {"name": name, "enabled": enabled, "n": 0}
    arr = np.asarray(values, dtype=float)
    return {
        "name": name,
        "enabled": enabled,
        "n": int(arr.size),
        "minimum": float(arr.min()),
        "maximum": float(arr.max()),
        "mean": float(arr.mean()),
    }


def _metric_mean(report: dict, field: str) -> float | None:
    values = []
    for episode in _episodes(report):
        raw = episode.get(field)
        if raw is None and isinstance(episode.get("performance_metrics"), dict):
            raw = episode["performance_metrics"].get(field)
        if raw is None:
            continue
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            continue
    if not values:
        return None
    return float(np.mean(values))


def compare_experiments(left: dict, right: dict) -> dict:
    """Two finished reports. Different randomization and sample size stay visible."""
    left_rates = _rate_block(_episodes(left))
    right_rates = _rate_block(_episodes(right))
    left_cfg = left.get("domain_randomization") if isinstance(left.get("domain_randomization"), dict) else {}
    right_cfg = right.get("domain_randomization") if isinstance(right.get("domain_randomization"), dict) else {}
    left_enabled = {
        row.get("name"): bool(row.get("enabled"))
        for row in left_cfg.get("parameters") or []
        if isinstance(row, dict)
    }
    right_enabled = {
        row.get("name"): bool(row.get("enabled"))
        for row in right_cfg.get("parameters") or []
        if isinstance(row, dict)
    }
    names = sorted(set(left_enabled) | set(right_enabled) | {
        "ground_friction",
        "lateral_impact",
        "torso_mass_scale",
        "joint_position_perturbation",
        "joint_position_noise",
    })
    warnings = []
    if left_rates["n"] < MIN_SAMPLE or right_rates["n"] < MIN_SAMPLE:
        warnings.append(
            f"{INCONCLUSIVE}. A rate comparison needs at least {MIN_SAMPLE} episodes in each run."
        )
    if left_rates["n"] != right_rates["n"]:
        warnings.append(
            f"Sample size differs: {left_rates['n']} episodes and {right_rates['n']} episodes."
        )
    if left_enabled != right_enabled:
        warnings.append("Randomization configuration differs. Rate differences mix conditions with outcomes.")
    if not left_cfg or not right_cfg:
        warnings.append("One report has no stored randomization configuration.")
    return {
        "proven_root_cause": False,
        "note": f"Comparison describes the two samples. {NOT_A_CAUSE}",
        "episodes": {"a": left_rates["n"], "b": right_rates["n"]},
        "success_rate": {"a": left_rates["success_rate"], "b": right_rates["success_rate"]},
        "task_failure_rate": {"a": left_rates["task_failure_rate"], "b": right_rates["task_failure_rate"]},
        "safety_failure_rate": {"a": left_rates["safety_failure_rate"], "b": right_rates["safety_failure_rate"]},
        "success_rate_ci95": {"a": left_rates["success_rate_ci95"], "b": right_rates["success_rate_ci95"]},
        "task_failure_rate_ci95": {
            "a": left_rates["task_failure_rate_ci95"],
            "b": right_rates["task_failure_rate_ci95"],
        },
        "safety_failure_rate_ci95": {
            "a": left_rates["safety_failure_rate_ci95"],
            "b": right_rates["safety_failure_rate_ci95"],
        },
        "randomization": {"a": left_enabled, "b": right_enabled},
        "distributions": {
            name: {"a": _distribution(left, name), "b": _distribution(right, name)}
            for name in names
        },
        "physical_metrics": {
            field: {"a": _metric_mean(left, field), "b": _metric_mean(right, field)}
            for field in ("min_z", "contact_slip_m", "saturation_frac", "max_abs_roll")
        },
        "warnings": warnings,
    }
