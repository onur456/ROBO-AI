"""Campaign text and regression status for reports the batch runner already writes.

Statistics stay in ``paired_compare`` and ``domain_randomization``. This module
does not run MuJoCo and does not import Streamlit.
"""

from __future__ import annotations

from domain_randomization import MIN_SAMPLE, compare_experiments
from paired_compare import BETTER, NOISE, WORSE, compare_runs

METRIC_FIELDS = (
    "min_z",
    "contact_slip_m",
    "saturation_frac",
    "control_saturation_frac",
    "force_saturation_frac",
    "max_tau_over_limit",
    "ee_tracking_error",
    "max_abs_roll",
    "duration_s",
)

STATUS_REGRESSION = "REGRESSION"
STATUS_IMPROVED = "IMPROVED"
STATUS_INCONCLUSIVE = "INCONCLUSIVE"
STATUS_NO_CHANGE = "NO SIGNIFICANT CHANGE"

CRITERION = (
    "Criterion: exact McNemar on shared seeds, then Holm, alpha=0.05 "
    f"from paired_compare. Fewer than {MIN_SAMPLE} paired episodes is {STATUS_INCONCLUSIVE} "
    "(domain_randomization.MIN_SAMPLE). One discordant episode is not a regression."
)


def campaign_lines(report: dict) -> list[str]:
    """Extra lines for a finished report. Missing metrics are omitted."""
    if not isinstance(report, dict):
        return []
    rows = [row for row in report.get("episodes") or [] if isinstance(row, dict)]
    if not rows and "n_episodes" not in report:
        return []
    lines: list[str] = []
    if rows:
        completed = sum(1 for row in rows if not row.get("error"))
        lines.append(f"Completed: {completed}")
    errors = report.get("n_episode_errors")
    if not errors:
        errors = sum(1 for row in rows if row.get("error"))
    if errors:
        lines.append(f"Episode errors: {errors}")
    ranges, unavailable = _metric_ranges(rows)
    if ranges or unavailable:
        lines.append("Metric range:")
        for name, low, high in ranges:
            lines.append(f"  {name}: min {low:.6g} max {high:.6g}")
        for name in unavailable:
            lines.append(f"  {name}: N/A")
    return lines


def regression_text(baseline: dict, candidate: dict, *, baseline_id: str, candidate_id: str) -> str:
    """Text for two finished reports. The status uses the existing paired test."""
    paired = compare_runs(baseline, candidate)
    rows = _rows(baseline)
    other = _rows(candidate)
    warnings = _compatibility_warnings(baseline, candidate)
    warnings.extend(str(note) for note in paired.get("warnings") or [])
    experiment = compare_experiments(baseline, candidate)
    for note in experiment.get("warnings") or []:
        text = str(note)
        if text not in warnings:
            warnings.append(text)
    status = regression_status(paired)
    task_a = _success_rate(baseline, rows)
    task_b = _success_rate(candidate, other)
    safety_a = _flag_rate(baseline, rows, "n_safety_failure", "safety_failure_rate", "safety_failure")
    safety_b = _flag_rate(candidate, other, "n_safety_failure", "safety_failure_rate", "safety_failure")
    fail_a = _flag_rate(baseline, rows, "n_failures", "failure_rate", "failed")
    fail_b = _flag_rate(candidate, other, "n_failures", "failure_rate", "failed")
    base_reasons = _reasons(baseline, rows)
    cand_reasons = _reasons(candidate, other)
    lines = [
        "Regression Report",
        "",
        f"Baseline: {baseline_id}",
        f"Candidate: {candidate_id}",
        "",
        CRITERION,
        "",
    ]
    if warnings:
        lines.append("Warnings:")
        for note in warnings:
            lines.append(f"  {note}")
        lines.append("")
    lines.extend(_rate_block("Task success rate", task_a, task_b))
    lines.append("")
    lines.extend(_rate_block("Safety failure rate", safety_a, safety_b))
    lines.append("")
    lines.extend(_rate_block("Overall failure rate", fail_a, fail_b))
    lines.append("")
    shared = max((int(row.get("n_shared") or 0) for row in paired.get("rows") or []), default=0)
    lines.append(f"Shared seeds: {shared}")
    for row in paired.get("rows") or []:
        lines.append(
            f"  {row.get('label')}: shared {int(row.get('n_shared') or 0)}  "
            f"0->1 {row.get('n_0_to_1')}  1->0 {row.get('n_1_to_0')}  "
            f"p_mcnemar={_fmt_p(row.get('p_mcnemar'))}  p_holm={_fmt_p(row.get('p_holm'))}  "
            f"{row.get('direction')}"
        )
    lines.append("")
    lines.append("New failure modes:")
    lines.extend(_mode_lines(sorted(cand_reasons - base_reasons)))
    lines.append("Disappeared failure modes:")
    lines.extend(_mode_lines(sorted(base_reasons - cand_reasons)))
    metric_lines = _metric_lines(experiment.get("physical_metrics") or {})
    if metric_lines:
        lines.append("Physical metrics:")
        lines.extend(metric_lines)
    lines.append("")
    lines.append("Regression status:")
    lines.append(f"  {status}")
    return "\n".join(lines)


def regression_status(paired: dict) -> str:
    """Map an existing paired_compare result onto the four campaign statuses."""
    rows = list(paired.get("rows") or [])
    if not rows:
        return STATUS_INCONCLUSIVE
    n_shared = max(int(row.get("n_shared") or 0) for row in rows)
    if n_shared < MIN_SAMPLE:
        return STATUS_INCONCLUSIVE
    directions = [str(row.get("direction") or "") for row in rows]
    if WORSE in directions:
        return STATUS_REGRESSION
    if BETTER in directions:
        return STATUS_IMPROVED
    if NOISE in directions:
        return STATUS_NO_CHANGE
    return STATUS_INCONCLUSIVE


def _rows(report: dict) -> list[dict]:
    from paired_compare import collect_units

    found: list[dict] = []
    for unit in collect_units(report):
        for row in unit.get("outcomes") or []:
            if isinstance(row, dict):
                found.append(row)
    return found


def _compatibility_warnings(baseline: dict, candidate: dict) -> list[str]:
    notes = []
    left_hash = _model_hash(baseline)
    right_hash = _model_hash(candidate)
    if left_hash and right_hash and left_hash != right_hash:
        notes.append(f"Different robot models: baseline {left_hash}, candidate {right_hash}.")
    pairs = (
        ("mission", ("mission",), ()),
        ("controller", ("controller",), ("controller",)),
    )
    labels = {
        "mission": "Different missions",
        "controller": "Different controllers",
    }
    for name, report_keys, config_keys in pairs:
        left = _identity(baseline, report_keys, config_keys)
        right = _identity(candidate, report_keys, config_keys)
        if left and right and left != right:
            notes.append(f"{labels[name]}: baseline {left}, candidate {right}.")
    return notes


def _model_hash(report: dict) -> str:
    value = report.get("model_sha256")
    if isinstance(value, str) and value.strip():
        return value.strip()
    manifest = report.get("manifest")
    if isinstance(manifest, dict):
        value = manifest.get("model_sha256")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _identity(report: dict, report_keys: tuple[str, ...], config_keys: tuple[str, ...]) -> str:
    for key in report_keys:
        value = report.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    config = report.get("config") if isinstance(report.get("config"), dict) else {}
    for key in config_keys:
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _success_rate(report: dict, rows: list[dict]) -> tuple[int, int, float] | None:
    stored = _stored(report, "n_task_success", "task_success_rate")
    if stored is not None:
        return stored
    return _counted(rows, "task_success")


def _flag_rate(report: dict, rows: list[dict], count_key: str, rate_key: str, row_key: str) -> tuple[int, int, float] | None:
    stored = _stored(report, count_key, rate_key)
    if stored is not None:
        return stored
    return _counted(rows, row_key)


def _stored(report: dict, count_key: str, rate_key: str) -> tuple[int, int, float] | None:
    if count_key not in report or report.get(count_key) is None:
        return None
    total = report.get("n_episodes")
    if total is None:
        return None
    try:
        count = int(report[count_key])
        n = int(total)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    if rate_key in report and report.get(rate_key) is not None:
        try:
            rate = float(report[rate_key])
        except (TypeError, ValueError):
            rate = count / n
    else:
        rate = count / n
    return count, n, rate


def _counted(rows: list[dict], key: str) -> tuple[int, int, float] | None:
    present = [row for row in rows if key in row and row.get(key) is not None]
    if not present:
        return None
    count = sum(1 for row in present if row.get(key))
    return count, len(present), count / len(present)


def _reasons(report: dict, rows: list[dict]) -> set[str]:
    stored = report.get("fail_reasons")
    if isinstance(stored, dict):
        return {str(name) for name, count in stored.items() if count}
    found = set()
    for row in rows:
        reason = row.get("fail_reason")
        failed = row.get("failed")
        if reason and failed is not False:
            found.add(str(reason))
    return found


def _rate_block(title: str, baseline: tuple[int, int, float] | None, candidate: tuple[int, int, float] | None) -> list[str]:
    return [
        f"{title}:",
        f"  Baseline: {_fmt_rate(baseline)}",
        f"  Candidate: {_fmt_rate(candidate)}",
        f"  Change: {_fmt_change(baseline, candidate)}",
    ]


def _fmt_rate(block: tuple[int, int, float] | None) -> str:
    if block is None:
        return "not recorded"
    count, total, rate = block
    return f"{rate:.4f} ({count}/{total})"


def _fmt_change(baseline: tuple[int, int, float] | None, candidate: tuple[int, int, float] | None) -> str:
    if baseline is None or candidate is None:
        return "not recorded"
    return f"{candidate[2] - baseline[2]:+.4f}"


def _mode_lines(names: list[str]) -> list[str]:
    if not names:
        return ["  none"]
    return [f"  {name}" for name in names]


def _metric_lines(metrics: dict) -> list[str]:
    lines = []
    for name, sides in metrics.items():
        if not isinstance(sides, dict):
            continue
        left = sides.get("a")
        right = sides.get("b")
        if left is None and right is None:
            continue
        left_text = "not recorded" if left is None else f"{float(left):.6g}"
        right_text = "not recorded" if right is None else f"{float(right):.6g}"
        change = "not recorded"
        if left is not None and right is not None:
            change = f"{float(right) - float(left):+.6g}"
        lines.append(f"  {name}: baseline {left_text}  candidate {right_text}  change {change}")
    return lines


def _metric_ranges(rows: list[dict]) -> tuple[list[tuple[str, float, float]], list[str]]:
    ranges = []
    unavailable = []
    for name in METRIC_FIELDS:
        present = [row for row in rows if _has_metric(row, name)]
        values = [value for value in (_metric_value(row, name) for row in present) if value is not None]
        if values:
            ranges.append((name, min(values), max(values)))
        elif present:
            unavailable.append(name)
    return ranges, unavailable


def _has_metric(row: dict, name: str) -> bool:
    if name in row:
        return True
    nested = row.get("performance_metrics")
    return isinstance(nested, dict) and name in nested


def _fmt_p(value) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{number:.6g}"


def _metric_value(row: dict, name: str) -> float | None:
    raw = row.get(name)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        nested = row.get("performance_metrics")
        raw = nested.get(name) if isinstance(nested, dict) else None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value
