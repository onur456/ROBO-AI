"""Episode table, failure rate, and Wilson confidence interval."""

from __future__ import annotations

import argparse
import ast
import json
import math
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client_report import client_summary, client_text
from paired_compare import BETTER, NO_PAIR, NOISE, WORSE, compare_runs
from step3_batch_stress import SENSOR_NOISE_WHEN_ENABLED, wilson_ci
from tasks import outcome_case

DEFAULT_PATH = "reports/batch_failures.json"
FILTER_ALL = "All"
FILTER_FAILED = "Failed only"
FILTER_SURVIVED = "Survived only"
OUTCOME_ORDER = ("success", "task_only", "safety_only", "both")
OUTCOME_LABEL = {
    "success": "Task Success",
    "task_only": "Task Failure",
    "safety_only": "Safety Failure",
    "both": "Both Task and Safety Failure",
}
LABEL_TO_OUTCOME = {label: key for key, label in OUTCOME_LABEL.items()}
DIRECTION_EN = {
    WORSE: "Significant increase in failures",
    BETTER: "Significant decrease in failures",
    NOISE: "Within noise",
    NO_PAIR: "No shared seeds",
}
BATCH_COLUMNS_EN = {
    "param_id": "Parameter",
    "level_label": "Level",
    "episode": "Episode",
    "seed": "Seed",
    "failed": "Safety flag",
    "outcome": "Outcome",
    "controller_version": "Controller version",
    "fail_fall": "Fall",
    "fail_stance_loss": "Stance loss",
    "fail_reason": "Failure reason",
    "scenario": "Scenario",
    "pd": "PD mode",
    "controller": "Controller",
    "kp": "kp",
    "kd": "kd",
    "friction": "Friction",
    "lateral_force": "Lateral force",
    "applied_lateral_force": "Applied lateral force",
    "mass_scale": "Torso mass scale",
    "sensor_noise_level": "Sensor noise",
    "joint_jitter_rms": "Joint perturbation rms",
}
TABLE_FRONT = [
    "param_id",
    "level_label",
    "episode",
    "seed",
    "failed",
    "outcome",
    "controller_version",
    "fail_fall",
    "fail_stance_loss",
    "fail_reason",
    "friction",
    "lateral_force",
    "applied_lateral_force",
    "mass_scale",
    "sensor_noise_level",
    "joint_jitter_rms",
    "scenario",
    "pd",
    "controller",
    "kp",
    "kd",
]

OUTCOME_COLUMNS = [
    "episode",
    "seed",
    "failed",
    "fail_fall",
    "fail_stance_loss",
    "fail_reason",
]


def cli_report_path() -> str:
    """Path from `streamlit run dashboard/app.py -- --report ...`."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--report", default=DEFAULT_PATH)
    args, _unknown = parser.parse_known_args()
    return str(args.report)


def opening_report(record: dict | None, fallback: str) -> tuple[str | None, str | None]:
    """Path to open, or an error that must not be replaced with another report."""
    if record is None:
        return fallback, None
    if record.get("load_error"):
        return None, str(record["load_error"])
    path = record.get("report_path")
    if not path:
        return None, "The last completed job has no report path."
    return str(path), None


def experiment_caption(record: dict) -> str:
    when = record.get("finished_at") or "unknown time"
    job_id = record.get("id") or "unknown id"
    path = record.get("report_path") or ""
    return f"Experiment {job_id} · {when} · {path}"


def resolve_path(filepath: str) -> Path:
    path = Path(filepath)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _order_columns(frame: pd.DataFrame) -> pd.DataFrame:
    front = [column for column in TABLE_FRONT if column in frame.columns]
    rest = [column for column in frame.columns if column not in front]
    return frame[front + rest]


def _fill_missing(frame: pd.DataFrame, column: str, value) -> pd.DataFrame:
    if column not in frame.columns:
        frame[column] = value
        return frame
    missing = frame[column].isna()
    if frame[column].dtype == object:
        missing = missing | frame[column].astype(str).str.strip().isin(["", "None", "nan"])
    if bool(missing.any()):
        frame.loc[missing, column] = value
    return frame


def _ensure_dashboard_columns(
    frame: pd.DataFrame,
    payload: dict,
    *,
    missing_param_id: str = "quick_run",
    missing_level_label: str | None = None,
) -> pd.DataFrame:
    """Charts and filters need param_id and level_label on every row.

    Quick runs have neither, so they use quick_run and the scenario name.
    A full-run main batch uses main_batch / baseline. OFAT rows already
    carry the parameter id and level label.
    """
    scenario = payload.get("scenario") or ""
    if "scenario" not in frame.columns:
        frame["scenario"] = scenario
    else:
        frame = _fill_missing(frame, "scenario", scenario)
    if "param_id" not in frame.columns:
        frame["param_id"] = missing_param_id
    else:
        frame = _fill_missing(frame, "param_id", missing_param_id)
    if missing_level_label is None:
        fallback = frame["scenario"] if "scenario" in frame.columns else ""
    else:
        fallback = missing_level_label
    if "level_label" not in frame.columns:
        frame["level_label"] = fallback
    elif isinstance(fallback, pd.Series):
        missing = frame["level_label"].isna()
        if frame["level_label"].dtype == object:
            missing = missing | frame["level_label"].astype(str).str.strip().isin(["", "None", "nan"])
        frame.loc[missing, "level_label"] = fallback.loc[missing]
        frame["level_label"] = frame["level_label"].fillna("")
    else:
        frame = _fill_missing(frame, "level_label", fallback)
    for column, value in (
        ("pd", payload.get("pd") or payload.get("mode")),
        ("controller", payload.get("controller") or "pd"),
        ("controller_version", payload.get("controller_version") or "unknown"),
        ("simulator", payload.get("simulator")),
        ("robot_model", payload.get("robot_model")),
        ("kp", payload.get("kp")),
        ("kd", payload.get("kd")),
        ("mission", payload.get("mission")),
        ("config_path", payload.get("config_path")),
        ("job_id", payload.get("job_id")),
        ("run_seed", payload.get("seed")),
        ("sensor_noise_level", payload.get("sensor_noise_level")),
        ("nominal_friction", (payload.get("friction_configuration") or {}).get("nominal")),
        ("tolerance_m", payload.get("tolerance_m")),
        ("walk_distance_m", payload.get("walk_distance_m")),
    ):
        if column not in frame.columns:
            frame[column] = value
    if "failed" not in frame.columns:
        frame["failed"] = False
    return _order_columns(frame)


def _from_parameter_sweeps(payload: dict) -> pd.DataFrame:
    sweeps = payload.get("parameter_sweeps") or {}
    scenario = sweeps.get("scenario") or payload.get("scenario")
    pd_name = payload.get("pd") or payload.get("mode")
    controller = payload.get("controller") or "pd"
    kp = payload.get("kp")
    kd = payload.get("kd")
    rows: list[dict] = []
    for param in sweeps.get("parameters") or []:
        param_id = param.get("id")
        for level in param.get("levels") or []:
            level_label = level.get("label")
            for outcome in level.get("outcomes") or []:
                row = dict(outcome)
                row["param_id"] = param_id
                row["level_label"] = level_label
                row["scenario"] = scenario
                row["pd"] = pd_name
                row["controller"] = controller
                row["kp"] = kp
                row["kd"] = kd
                rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["param_id", "level_label", *OUTCOME_COLUMNS])
    return _ensure_dashboard_columns(pd.DataFrame(rows), payload)


def load_data(filepath: str) -> pd.DataFrame:
    """Load episodes into one table.

    A quick report stores a flat list under the root key ``episodes``.
    An OFAT report stores outcomes under ``parameter_sweeps``.
    A full report has both; they are stacked into one frame. The cache key
    includes the file mtime so a new ``--mode full`` write is not skipped.
    """
    path = resolve_path(filepath)
    stamp = path.stat().st_mtime_ns if path.is_file() else 0
    return _load_data_cached(str(path), stamp)


@st.cache_data(show_spinner="Reading JSON…")
def _load_data_cached(filepath: str, _mtime_ns: int) -> pd.DataFrame:
    path = Path(filepath)
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        payload = {}

    has_sweeps = isinstance(payload.get("parameter_sweeps"), dict)
    frames: list[pd.DataFrame] = []
    episodes = payload.get("episodes")
    if isinstance(episodes, list) and episodes:
        main = pd.DataFrame(episodes)
        if has_sweeps:
            main = _ensure_dashboard_columns(
                main,
                payload,
                missing_param_id="main_batch",
                missing_level_label="baseline",
            )
        else:
            main = _ensure_dashboard_columns(main, payload)
        frames.append(main)
    if has_sweeps:
        sweeps = _from_parameter_sweeps(payload)
        if not sweeps.empty:
            frames.append(sweeps)
    if not frames:
        return pd.DataFrame(columns=["param_id", "level_label", *OUTCOME_COLUMNS])
    if len(frames) == 1:
        return attach_outcomes(_order_columns(frames[0]))
    columns: list[str] = []
    for part in frames:
        for column in part.columns:
            if column not in columns:
                columns.append(column)
    aligned: list[pd.DataFrame] = []
    for part in frames:
        missing = [column for column in columns if column not in part.columns]
        if missing:
            part = part.copy()
            for column in missing:
                part[column] = None
        aligned.append(part)
    return attach_outcomes(_order_columns(pd.concat(aligned, ignore_index=True)))


def _known_bool(value) -> bool | None:
    if isinstance(value, (list, dict, tuple)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    return bool(value)


def outcome_of_record(record: dict) -> str | None:
    """Episode label. Legacy rows that only have `failed` stay unclassified."""
    outcome = record.get("outcome")
    if isinstance(outcome, str) and outcome in OUTCOME_LABEL:
        return outcome
    task = _known_bool(record.get("task_success"))
    safety = _known_bool(record.get("safety_failure"))
    if task is None or safety is None:
        return None
    return outcome_case(task, safety)


def attach_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["outcome"] = [outcome_of_record(row.to_dict()) for _, row in frame.iterrows()]
    return frame


def outcome_totals(frame: pd.DataFrame) -> dict[str, int]:
    counts = {key: 0 for key in OUTCOME_ORDER}
    if frame.empty or "outcome" not in frame.columns:
        return counts
    for value in frame["outcome"]:
        if value in counts:
            counts[value] += 1
    return counts


def apply_filters(
    frame: pd.DataFrame,
    param_ids: list[str],
    failed_mode: str,
) -> pd.DataFrame:
    if "param_id" not in frame.columns:
        frame = frame.copy()
        frame["param_id"] = "quick_run"
    filtered = frame[frame["param_id"].astype(str).isin([str(item) for item in param_ids])]
    chosen = LABEL_TO_OUTCOME.get(failed_mode, failed_mode if failed_mode in OUTCOME_LABEL else None)
    if chosen is not None and "outcome" in filtered.columns:
        filtered = filtered[filtered["outcome"] == chosen]
    elif failed_mode == FILTER_FAILED:
        filtered = filtered[filtered["failed"] == True]  # noqa: E712
    elif failed_mode == FILTER_SURVIVED:
        filtered = filtered[filtered["failed"] == False]  # noqa: E712
    return filtered


def failure_rate_label(fails: int, total: int) -> tuple[str, str]:
    if total <= 0:
        return "—", "n/a"
    lo, hi = wilson_ci(fails, total)
    rate = 100.0 * fails / total
    return f"{rate:.1f}%", f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"


def failure_by_param(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "param_id" not in frame.columns or "failed" not in frame.columns:
        return pd.DataFrame(columns=["param_id", "failure_pct"])
    grouped = frame.groupby("param_id", as_index=False).agg(
        n=("failed", "size"),
        fails=("failed", "sum"),
    )
    grouped["failure_pct"] = 100.0 * grouped["fails"] / grouped["n"]
    return grouped.sort_values("failure_pct", ascending=True)


def render_metrics(frame: pd.DataFrame, note: str | None = None) -> None:
    total = int(len(frame))
    counts = outcome_totals(frame)
    classified = sum(counts.values())
    if classified:
        columns = st.columns(4)
        for column, key in zip(columns, OUTCOME_ORDER):
            column.metric(OUTCOME_LABEL[key], f"{counts[key]}")
        st.caption(
            f"{classified} of {total} episodes have an outcome. "
            "Task Success, Task Failure, Safety Failure, and Both are separate."
        )
    else:
        fails = int(frame["failed"].fillna(False).sum()) if total and "failed" in frame.columns else 0
        rate, interval = failure_rate_label(fails, total)
        episodes, fallen, rate_col = st.columns(3)
        episodes.metric("Episodes", f"{total}")
        fallen.metric("Safety flag", f"{fails}")
        rate_col.metric("Safety flag rate", rate, delta=interval, delta_color="off")
        st.caption("This report has no task outcome. The safety flag is the stored failed field.")
    if note:
        st.caption(note)


def render_param_chart(frame: pd.DataFrame) -> None:
    summary = failure_by_param(frame)
    if summary.empty:
        st.info("No rows to plot.")
        return
    figure = px.bar(
        summary,
        x="failure_pct",
        y="param_id",
        orientation="h",
        labels={"failure_pct": "Failure Rate, %", "param_id": "Parameter"},
    )
    figure.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Failure Rate, %",
        yaxis_title="Parameter",
        yaxis={"categoryorder": "total ascending"},
    )
    st.plotly_chart(figure, use_container_width=True)


def _safety_flag(frame: pd.DataFrame) -> pd.Series:
    """Safety failure. Rows without an outcome keep the legacy failed flag."""
    if "outcome" not in frame.columns or not frame["outcome"].notna().any():
        if "failed" not in frame.columns:
            return pd.Series(False, index=frame.index)
        return frame["failed"].fillna(False).astype(bool)
    known = frame["outcome"].notna()
    safety = frame["outcome"].isin(["safety_only", "both"])
    if "failed" in frame.columns:
        safety = safety.where(known, frame["failed"].fillna(False).astype(bool))
    return safety.astype(bool)


def failure_heatmap(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "param_id" not in frame.columns:
        return pd.DataFrame()
    if "failed" not in frame.columns and "outcome" not in frame.columns:
        return pd.DataFrame()
    plot_frame = frame.copy()
    plot_frame["safety_flag"] = _safety_flag(plot_frame)
    if "level_label" not in plot_frame.columns:
        plot_frame["level_label"] = plot_frame["scenario"] if "scenario" in plot_frame.columns else ""
    rates = plot_frame.pivot_table(
        index="param_id",
        columns="level_label",
        values="safety_flag",
        aggfunc="mean",
    )
    return rates * 100.0


def outcome_chart_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "outcome" not in frame.columns or not frame["outcome"].notna().any():
        return pd.DataFrame(columns=["Parameter", "Outcome", "Episodes"])
    rows: list[dict] = []
    grouped = frame.dropna(subset=["outcome"]).groupby(["param_id", "outcome"], as_index=False).size()
    for record in grouped.to_dict("records"):
        key = record["outcome"]
        if key not in OUTCOME_LABEL:
            continue
        rows.append(
            {
                "Parameter": str(record["param_id"]),
                "Outcome": OUTCOME_LABEL[key],
                "Episodes": int(record["size"]),
            }
        )
    return pd.DataFrame(rows, columns=["Parameter", "Outcome", "Episodes"])


def render_outcome_chart(frame: pd.DataFrame) -> None:
    summary = outcome_chart_frame(frame)
    if summary.empty:
        render_param_chart(frame)
        return
    st.subheader("Outcomes by parameter")
    figure = px.bar(
        summary,
        x="Episodes",
        y="Parameter",
        color="Outcome",
        orientation="h",
        category_orders={"Outcome": [OUTCOME_LABEL[key] for key in OUTCOME_ORDER]},
    )
    figure.update_layout(margin=dict(l=0, r=0, t=10, b=0), barmode="stack")
    st.plotly_chart(figure, use_container_width=True)


def render_heatmap(frame: pd.DataFrame) -> None:
    st.subheader("Safety failure by parameter level")
    table = failure_heatmap(frame)
    if table.empty:
        st.info("No rows for the heatmap.")
        return
    figure = px.imshow(
        table,
        color_continuous_scale="RdYlGn_r",
        zmin=0,
        zmax=100,
        aspect="auto",
        labels={"color": "Safety failure, %", "x": "Level", "y": "Parameter"},
    )
    figure.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Level",
        yaxis_title="Parameter",
    )
    st.plotly_chart(figure, use_container_width=True)


def _json_value(value):
    """JSON-safe scalar. Lists and dicts are returned unchanged.

    pd.isna on a list or a NumPy array raises ValueError because the result
    is not a single true/false value.
    """
    if value is None or isinstance(value, (list, dict, tuple)):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return value
    if hasattr(value, "shape") and getattr(value, "shape", ()) not in ((), None):
        if hasattr(value, "tolist"):
            return value.tolist()
        return value
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except (ValueError, TypeError):
            return value
    return value


def episode_record(row: pd.Series) -> dict:
    return {str(key): _json_value(value) for key, value in row.to_dict().items()}


def episode_label(row: pd.Series) -> str:
    reason = "ok" if pd.isna(row.get("fail_reason")) else str(row["fail_reason"])
    state = "fail" if bool(row["failed"]) else "ok"
    return (
        f"{int(row['seed'])} · {row['param_id']} · {row['level_label']} · "
        f"ep {int(row['episode'])} · {state} · {reason}"
    )


def _command_token(value) -> str:
    text = str(value)
    if any(character.isspace() for character in text):
        return '"' + text.replace('"', "") + '"'
    return text


def reproduce_command(row: pd.Series) -> str:
    """Replay this episode with the run seed, task, config, and controller."""
    scenario = row.get("scenario") or "nominal"
    pd_name = row.get("pd") or "baseline"
    controller = row.get("controller") or "pd"
    episode = int(row["episode"])
    run_seed = row.get("run_seed")
    if run_seed is None or (isinstance(run_seed, float) and math.isnan(run_seed)):
        run_seed = 42
    mission = row.get("mission") or "hold"
    config = row.get("config_path") or "configs/go2.json"
    noise = row.get("sensor_noise_level")
    if noise is None or (isinstance(noise, float) and math.isnan(noise)):
        noise = 0.0
    nominal = row.get("nominal_friction")
    nominal_on = bool(nominal) if nominal is not None and not (
        isinstance(nominal, float) and math.isnan(nominal)
    ) else False
    report = f"reports/repro_seed_{int(row['seed'])}_{row['param_id']}.json"
    parts = [
        "python step3_batch_stress.py",
        "--mode quick",
        f"--config {_command_token(config)}",
        f"--task {mission}",
        f"--controller {_command_token(controller)}",
        f"--seed {int(run_seed)}",
        f"--episodes {episode}",
        f"--scenario {scenario}",
        f"--pd {pd_name}",
        f"--sensor-noise {float(noise)}",
    ]
    if nominal_on:
        parts.append("--nominal-friction")
    parts.append(f"--report {report}")
    return " ".join(parts)


def render_episode(frame: pd.DataFrame) -> None:
    st.subheader("Reproduce episode")
    if frame.empty:
        st.info("No episodes match the current filter.")
        return

    labels = [episode_label(row) for _, row in frame.iterrows()]
    if st.session_state.get("episode_choice") not in labels:
        st.session_state["episode_choice"] = labels[0]
    choice = st.selectbox(
        "Episode, search by seed",
        options=labels,
        key="episode_choice",
        help="Type a seed, parameter, or level to filter the list.",
    )
    row = frame.iloc[labels.index(choice)]
    record = episode_record(row)
    st.json(record)
    command = reproduce_command(row)
    st.code(command, language="bash")
    st.caption(
        "The episode seed is run seed times 1000003 plus the episode number. "
        "--episodes runs episodes 1..N and includes the selected number. "
        "--report writes a separate file and does not touch batch_failures.json."
    )
    file_name = f"episode_{int(row['seed'])}_{row['param_id']}.json"
    st.download_button(
        "Download episode JSON",
        data=json.dumps(record, ensure_ascii=False, indent=2),
        file_name=file_name,
        mime="application/json",
    )


def job_state(job: dict) -> str:
    """Current names, with the previous done/error spellings accepted."""
    state = str(job.get("state") or "")
    return {"done": "completed", "error": "failed"}.get(state, state)


def _fmt_rate(value) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def render_domain_panel(path: Path) -> None:
    """Sampled conditions stored on a report. Historical reports stay unchanged."""
    try:
        payload = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return
    analysis = payload.get("domain_analysis")
    if not isinstance(analysis, dict):
        return
    st.markdown("**Sampled conditions**")
    impact = (payload.get("model_capabilities") or {}).get("external_impact") or {}
    if impact and impact.get("supported") is False:
        st.warning(str(impact.get("reason") or "External impact is not applied on this model."))
    st.caption(str(analysis.get("note") or ""))
    for warning in (analysis.get("warnings") or [])[:4]:
        st.warning(str(warning))
    example = analysis.get("example_episode") or {}
    rows = []
    for parameter in example.get("parameters") or []:
        if not isinstance(parameter, dict):
            continue
        sampled = parameter.get("sampled")
        applied = parameter.get("applied")
        if isinstance(sampled, list):
            sampled = "vector"
        elif sampled is not None:
            sampled = str(sampled)
        if isinstance(applied, list):
            applied = "vector"
        elif applied is not None:
            applied = str(applied)
        rows.append({
            "Parameter": parameter.get("name"),
            "Status": parameter.get("status") or ("applied" if parameter.get("enabled") else "disabled"),
            "Sampled": sampled,
            "Applied": applied,
            "Units": parameter.get("units"),
            "Why": parameter.get("note") or "",
        })
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    range_rows = []
    for row in analysis.get("ranges") or []:
        if not isinstance(row, dict):
            continue
        range_rows.append({
            "Parameter": row.get("parameter"),
            "Minimum": row.get("minimum"),
            "Maximum": row.get("maximum"),
            "Episodes": row.get("n"),
            "Success": _fmt_rate(row.get("success_rate")),
            "Task failure": _fmt_rate(row.get("task_failure_rate")),
            "Safety failure": _fmt_rate(row.get("safety_failure_rate")),
        })
    if range_rows:
        st.dataframe(range_rows, width="stretch", hide_index=True)
    for combo in (analysis.get("combinations") or [])[:4]:
        if not isinstance(combo, dict):
            continue
        names = " and ".join(str(name) for name in combo.get("parameters") or [])
        st.caption(
            f"{combo.get('wording')}: {names}. "
            f"Safety failure {_fmt_rate(combo.get('safety_failure_rate'))} "
            f"over {combo.get('n')} episodes. Not a proven root cause."
        )


def render_queue_compare() -> None:
    """McNemar and Holm on two finished queue reports. The math stays in paired_compare."""
    import job_queue

    done = [
        job
        for job in job_queue.list_jobs()
        if job_state(job) == "completed" and Path(str(job.get("report_path") or "")).is_file()
    ]
    st.markdown("**Compare two finished runs**")
    if len(done) < 2:
        st.caption("Two finished queue runs are needed before they can be compared.")
        return
    options = {
        f"{job['id']} · {job.get('label') or 'robot'}": job
        for job in done
    }
    names = list(options)
    left, right = st.columns(2, vertical_alignment="bottom")
    with left:
        choice_a = st.selectbox("Run A (before)", names, index=0, key="queue_compare_a")
    with right:
        choice_b = st.selectbox("Run B (after)", names, index=min(1, len(names) - 1), key="queue_compare_b")
    if not st.button("Compare these runs", key="queue_compare_btn"):
        return
    if choice_a == choice_b:
        st.error("Pick two different runs.")
        return
    try:
        result = compare_runs(
            _load_json(Path(options[choice_a]["report_path"])),
            _load_json(Path(options[choice_b]["report_path"])),
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Could not compare the runs: {exc}")
        return
    shown: list[str] = []
    for note in result.get("warnings") or []:
        if note in shown:
            continue
        shown.append(note)
        st.warning(display_warning(note))
    table = comparison_table(result)
    from domain_randomization import compare_experiments

    domain_compare = compare_experiments(
        _load_json(Path(options[choice_a]["report_path"])),
        _load_json(Path(options[choice_b]["report_path"])),
    )
    st.caption(domain_compare["note"])
    for warning in domain_compare.get("warnings") or []:
        st.warning(warning)
    rates = (
        f"Episodes {domain_compare['episodes']['a']} and {domain_compare['episodes']['b']}. "
        f"Success { _fmt_rate(domain_compare['success_rate']['a']) } and { _fmt_rate(domain_compare['success_rate']['b']) }. "
        f"Task failure { _fmt_rate(domain_compare['task_failure_rate']['a']) } and { _fmt_rate(domain_compare['task_failure_rate']['b']) }. "
        f"Safety failure { _fmt_rate(domain_compare['safety_failure_rate']['a']) } and { _fmt_rate(domain_compare['safety_failure_rate']['b']) }."
    )
    st.caption(rates)
    if table.empty:
        st.info("No comparable levels.")
        return
    st.dataframe(table.style.map(_verdict_color, subset=["Verdict"]), width="stretch")


def render_client_report(summary_frame: pd.DataFrame, episode_frame: pd.DataFrame) -> None:
    """What failed, under which disturbance, and how to replay that seed."""
    st.subheader("Client report")
    records = summary_frame.to_dict("records") if not summary_frame.empty else []
    summary = client_summary(records)
    with st.container(border=True):
        st.write(client_text(summary))
        counts = outcome_totals(summary_frame)
        if sum(counts.values()):
            st.caption(
                f"{OUTCOME_LABEL['success']} {counts['success']}. "
                f"{OUTCOME_LABEL['task_only']} {counts['task_only']}. "
                f"{OUTCOME_LABEL['safety_only']} {counts['safety_only']}. "
                f"{OUTCOME_LABEL['both']} {counts['both']}."
            )
        example = summary.get("example") or {}
        if example.get("episode") is not None and example.get("seed") is not None:
            st.code(reproduce_command(pd.Series(example)), language="bash")
            label = None
            if (
                not episode_frame.empty
                and "seed" in episode_frame.columns
                and "episode" in episode_frame.columns
            ):
                matched = episode_frame[
                    (episode_frame["seed"] == example["seed"])
                    & (episode_frame["episode"] == example["episode"])
                ]
                if not matched.empty:
                    label = episode_label(matched.iloc[0])
            if label is None:
                st.caption("Clear the outcome filter to open this seed in the episode list.")
            elif st.button("Replay this seed", key="replay_seed"):
                st.session_state["episode_choice"] = label
        render_queue_compare()


def render_batch_tab() -> None:
    import job_queue

    record = job_queue.latest_completed_job()
    queued_report = st.session_state.pop("queue_report_path", None)
    if st.session_state.pop("batch_refresh", False) and record and not record.get("load_error"):
        st.session_state["batch_json_path"] = record["report_path"]
        st.session_state.pop("batch_params", None)
    if queued_report:
        st.session_state["batch_json_path"] = queued_report
        st.session_state.pop("batch_params", None)
    elif "batch_json_path" not in st.session_state:
        choice, error = opening_report(record, cli_report_path())
        if error:
            st.error(error)
            if record:
                st.caption(experiment_caption(record))
            return
        st.session_state["batch_json_path"] = choice
    filepath = st.sidebar.text_input(
        "JSON path",
        value=cli_report_path(),
        key="batch_json_path",
    )
    if record and str(record.get("report_path") or "") == str(filepath):
        st.sidebar.caption(experiment_caption(record))
    path = resolve_path(filepath)
    if not path.is_file():
        st.error(f"File not found: {path}")
        return

    try:
        frame = load_data(filepath)
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not load {path}: {exc}")
        return
    if record and str(record.get("report_path") or "") == str(filepath):
        st.caption(experiment_caption(record))
    if "param_id" not in frame.columns:
        frame = frame.copy()
        frame["param_id"] = "quick_run"
    param_options = sorted(frame["param_id"].dropna().astype(str).unique())
    selected_params = st.sidebar.multiselect(
        "Parameters (param_id)",
        options=param_options,
        default=param_options,
        key="batch_params",
    )
    failed_mode = st.sidebar.selectbox(
        "Outcome",
        options=(FILTER_ALL, *[OUTCOME_LABEL[key] for key in OUTCOME_ORDER]),
        filter_mode=None,
    )

    by_param = apply_filters(frame, selected_params, FILTER_ALL)
    filtered = apply_filters(by_param, selected_params, failed_mode)
    has_main = (
        "param_id" in frame.columns
        and bool((frame["param_id"].astype(str) == "main_batch").any())
    )
    if has_main:
        render_metrics(
            frame[frame["param_id"].astype(str) == "main_batch"],
            note="Main batch",
        )
    else:
        render_metrics(filtered)
    render_domain_panel(path)
    render_client_report(by_param, filtered)
    render_outcome_chart(by_param)
    render_heatmap(by_param)
    render_episode(filtered)
    st.caption(f"{len(filtered)} of {len(frame)} episodes")
    shown = _order_columns(filtered)
    visible = shown.drop(columns=[column for column in ("domain",) if column in shown.columns])
    st.dataframe(visible.rename(columns=BATCH_COLUMNS_EN), use_container_width=True)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _format_pvalue(value):
    """Short p-value: '< 0.001' under the cutoff, otherwise four decimals."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if math.isnan(number):
        return None
    if number < 0.001:
        return "< 0.001"
    return f"{number:.4f}"


def _verdict_color(value) -> str:
    text = "" if value is None else str(value)
    if text == DIRECTION_EN[BETTER]:
        return "color: #3DDC97"
    if text == DIRECTION_EN[WORSE]:
        return "color: #FF5C5C"
    if text == DIRECTION_EN[NOISE]:
        return "color: #9AA0A6"
    return ""


def comparison_table(result: dict) -> pd.DataFrame:
    rows = []
    for row in result.get("rows") or []:
        delta = row.get("delta_pp")
        delta_txt = None if delta is None or delta != delta else round(float(delta), 1)
        rows.append(
            {
                "scenario": row.get("scenario"),
                "parameter": row.get("param"),
                "level": row.get("label") or row.get("level"),
                "shared_seeds": row.get("n_shared"),
                "worse_0_to_1": row.get("n_0_to_1"),
                "better_1_to_0": row.get("n_1_to_0"),
                "delta_pp": delta_txt,
                "p_mcnemar": _format_pvalue(row.get("p_mcnemar")),
                "p_holm": _format_pvalue(row.get("p_holm")),
                "verdict": DIRECTION_EN.get(row.get("direction"), row.get("direction")),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "Scenario",
                "Parameter",
                "Level",
                "Shared seeds",
                "0->1 worse",
                "1->0 better",
                "Delta, pp",
                "p_mcnemar",
                "p_holm",
                "Verdict",
            ]
        )
    frame = pd.DataFrame(rows)
    for column in ("p_mcnemar", "p_holm"):
        cleaned = [
            None if item is None or (isinstance(item, float) and math.isnan(item)) else item
            for item in frame[column]
        ]
        frame[column] = pd.Series(cleaned, dtype=object, index=frame.index)
    return frame.rename(
        columns={
            "scenario": "Scenario",
            "parameter": "Parameter",
            "level": "Level",
            "shared_seeds": "Shared seeds",
            "worse_0_to_1": "0->1 worse",
            "better_1_to_0": "1->0 better",
            "delta_pp": "Delta, pp",
            "p_mcnemar": "p_mcnemar",
            "p_holm": "p_holm",
            "verdict": "Verdict",
        }
    )


def display_warning(note: str) -> str:
    """Paired-compare warnings are already English."""
    return note


def auto_generate_config(xml_path: str | Path) -> dict:
    """Read joint names from an uploaded MuJoCo XML or URDF file."""
    root = ET.parse(Path(xml_path)).getroot()
    joint_names = [
        name
        for element in root.iter()
        if element.tag == "joint" or element.tag.endswith("}joint")
        if (name := element.get("name"))
    ]
    return {"joint_names": joint_names, "num_motors": len(joint_names)}


def _write_upload(uploaded) -> Path:
    folder = Path(tempfile.gettempdir()) / "robo_ai_uploads"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(uploaded.name).name
    path.write_bytes(uploaded.getvalue())
    return path


def enqueue_builtin_go2(*, episodes: int = 1, start_runner: bool = True) -> dict:
    """One real Go2 hold episode from configs/go2.json. The profile is not rebuilt."""
    import job_queue

    profile_path = ROOT / "configs" / "go2.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    model = Path(str(profile.get("model_path") or ""))
    if not model.is_file():
        raise ValueError(f"Built-in Go2 model was not found: {model}")
    job_id = job_queue.new_job_id()
    folder = job_queue.job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / "report.json"
    plan = disturbance_plan(False, False)
    try:
        job = job_queue.blank_job(
            job_id=job_id,
            episodes=int(episodes),
            argv=simulation_command(
                profile_path,
                int(episodes),
                plan["scenario"],
                "pd",
                report,
                "hold",
                0.0,
                bool(plan["nominal_friction"]),
                job_id,
            ),
            report_path=report,
            progress_path=folder / "progress.json",
            log_path=folder / "log.txt",
            label="go2.json",
            config={
                "controller": "pd",
                "controller_version": "pd-1",
                "mission": "hold",
                "task": "stance",
                "episodes": int(episodes),
                "scenario": plan["scenario"],
                "nominal_friction": True,
                "sensor_noise_level": 0.0,
                "kp": float(profile.get("kp") or 40.0),
                "kd": float(profile.get("kd") or 3.0),
                "seed": 42,
                "model": str(model),
                "config_path": str(profile_path),
            },
        )
        return job_queue.enqueue_record(job, start_runner=start_runner)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _rejected_controller(path: Path) -> str | None:
    """Validate the interface, then refuse any file the queue is not allowed to run."""
    from controller_policy import BLOCKED_REASON, controller_is_trusted

    try:
        spec = controller_spec_for(path)
    except (OSError, ValueError) as exc:
        return str(exc)
    version = controller_version_from_source(path)
    st.caption(f"Interface accepted: {spec}. Version {version}.")
    allowed, _reason = controller_is_trusted(spec)
    if allowed:
        return None
    return BLOCKED_REASON


def render_compare_tab() -> None:
    st.subheader("A/B comparison")
    path_a = st.text_input("File A (before)", value="", key="compare_a")
    path_b = st.text_input("File B (after)", value="", key="compare_b")
    if not path_a.strip() or not path_b.strip():
        st.info("Enter both JSON paths: file A (before) and file B (after).")
        return

    file_a = resolve_path(path_a.strip())
    file_b = resolve_path(path_b.strip())
    missing = [str(path) for path in (file_a, file_b) if not path.is_file()]
    if missing:
        st.error("File not found: " + "; ".join(missing))
        return
    try:
        result = compare_runs(_load_json(file_a), _load_json(file_b))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Could not compare the files: {exc}")
        return

    shown: list[str] = []
    for note in result.get("warnings") or []:
        if note in shown:
            continue
        shown.append(note)
        st.warning(display_warning(note))

    table = comparison_table(result)
    if table.empty:
        st.info("No comparable levels.")
        return
    styled = table.style.map(_verdict_color, subset=["Verdict"])
    st.dataframe(styled, use_container_width=True)


def disturbance_plan(test_friction: bool, test_impact: bool) -> dict:
    """Friction and impact are independent. Impact uses the full ±350 N range."""
    from step3_batch_stress import FRICTION_RANGE, LATERAL_FORCE_RANGE

    friction = bool(test_friction)
    impact = bool(test_impact)
    return {
        "scenario": "default" if impact else "slip_only",
        "nominal_friction": not friction,
        "friction_range": None if not friction else tuple(FRICTION_RANGE),
        "force_range": tuple(LATERAL_FORCE_RANGE) if impact else (0.0, 0.0),
    }


def stress_scenario(test_friction: bool, test_impact: bool) -> str:
    """Scenario name. The nominal-friction flag is separate, so force does not shrink."""
    return str(disturbance_plan(test_friction, test_impact)["scenario"])


SIM_MODES = ("quick", "stress", "custom")
BUILT_IN_CONTROLLERS = ("pd", "stance_shift", "walk", "reach")
MODE_LABEL = {"quick": "Quick Test", "stress": "Stress Test", "custom": "Custom Test"}
TASK_LABEL = {"hold": "Hold", "walk": "Walk", "reach": "Reach"}


def validate_episode_count(mode: str, episodes: int) -> int:
    """Reject counts the selected mode cannot submit."""
    count = int(episodes)
    if mode == "quick":
        if 1 <= count <= 20:
            return count
        raise ValueError("Quick Test episodes must be from 1 to 20.")
    if mode == "stress":
        if 100 <= count <= 5000 and count % 100 == 0:
            return count
        raise ValueError("Stress Test episodes must be from 100 to 5000 in steps of 100.")
    if mode == "custom":
        if 1 <= count <= 5000:
            return count
        raise ValueError("Custom Test episodes must be from 1 to 5000.")
    raise ValueError(f"Unknown simulation mode: {mode}")


def simulation_settings(
    mode: str,
    controller_name: str = "pd",
    test_friction: bool = True,
    test_noise: bool = True,
    test_impact: bool = True,
) -> dict:
    """Settings the batch runner already accepts. Quick Test keeps disturbances off."""
    if mode not in SIM_MODES:
        raise ValueError(f"Unknown simulation mode: {mode}")
    if mode == "stress":
        controller = "pd"
    else:
        controller = str(controller_name or "pd")
        if controller not in BUILT_IN_CONTROLLERS:
            raise ValueError(f"Unknown built-in controller: {controller}")
    if mode == "quick":
        return {
            "controller_name": controller,
            "test_friction": False,
            "test_impact": False,
            "sensor_noise_level": 0.0,
            "nominal_baseline": True,
        }
    return {
        "controller_name": controller,
        "test_friction": bool(test_friction),
        "test_impact": bool(test_impact),
        "sensor_noise_level": float(SENSOR_NOISE_WHEN_ENABLED) if test_noise else 0.0,
        "nominal_baseline": False,
    }


def save_uploaded_file(uploaded, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(uploaded.getvalue())
    return dest


def _compiled_model(model_path: Path):
    import mujoco

    try:
        return mujoco.MjModel.from_xml_path(str(model_path))
    except Exception as exc:
        raise ValueError(f"Could not read {model_path.name}: {exc}") from exc


def mjcf_actuator_names(model_path: Path) -> list[str]:
    """Actuator names compiled by MuJoCo, including files pulled in with include."""
    import mujoco

    model = _compiled_model(model_path)
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index) or ""
        for index in range(int(model.nu))
    ]
    return [name for name in names if name]


def write_uploaded_profile(
    model_path: Path,
    dest: Path,
    task: str | None = None,
    *,
    target_height: float | None = None,
    ee_tracking_limit_m: float | None = None,
    saturation_frac_limit: float | None = None,
    kp: float | None = None,
    kd: float | None = None,
    target_xyz: list[float] | None = None,
    walk_distance_m: float | None = None,
    sensor_noise_level: float | None = None,
) -> Path:
    """Profile JSON the batch runner already understands."""
    from robot_package import build_package

    payload = build_package(
        model_path,
        task,
        target_height=target_height,
        ee_tracking_limit_m=ee_tracking_limit_m,
        saturation_frac_limit=saturation_frac_limit,
        kp=kp,
        kd=kd,
    )
    if target_xyz is not None:
        payload["target_xyz"] = [float(value) for value in target_xyz]
    if walk_distance_m is not None:
        payload["walk_distance_m"] = float(walk_distance_m)
    if sensor_noise_level is not None:
        payload["sensor_noise_level"] = float(sensor_noise_level)
    if ee_tracking_limit_m is not None:
        payload["tolerance_m"] = float(ee_tracking_limit_m)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def controller_version_from_source(controller_path: Path) -> str:
    """A version string written in the file. Anything else is unknown."""
    try:
        tree = ast.parse(controller_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return "unknown"
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        methods = {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
        if "act" not in methods:
            continue
        for item in node.body:
            target = None
            value = None
            if isinstance(item, ast.Assign) and len(item.targets) == 1:
                target = item.targets[0]
                value = item.value
            elif isinstance(item, ast.AnnAssign):
                target = item.target
                value = item.value
            if not isinstance(target, ast.Name) or target.id != "version":
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.strip():
                return value.value.strip()
    return "unknown"


def controller_spec_for(controller_path: Path) -> str:
    """``file.py:Name`` for a class with act() or a compute() function."""
    try:
        tree = ast.parse(controller_path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        raise ValueError(f"Controller file is not valid Python: {exc}") from exc
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
            if "act" in methods:
                return f"{controller_path.resolve()}:{node.name}"
        if isinstance(node, ast.FunctionDef) and node.name == "compute":
            return f"{controller_path.resolve()}:compute"
    raise ValueError(
        "Controller file needs a class with act() or a function named compute()."
    )


def simulation_command(
    config_path: Path,
    episodes: int,
    scenario: str,
    controller: str,
    report_path: Path,
    mission: str = "hold",
    sensor_noise_level: float = 0.0,
    nominal_friction: bool = False,
    job_id: str | None = None,
    nominal_baseline: bool = False,
) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "step3_batch_stress.py"),
        "--mode",
        "quick",
        "--config",
        str(config_path),
        "--episodes",
        str(int(episodes)),
        "--scenario",
        scenario,
        "--controller",
        controller,
        "--task",
        mission,
        "--sensor-noise",
        str(float(sensor_noise_level)),
        "--report",
        str(report_path),
        "--seed",
        "42",
    ]
    if nominal_friction or nominal_baseline:
        command.append("--nominal-friction")
    if nominal_baseline:
        command.append("--nominal-baseline")
    if job_id:
        command.extend(["--job-id", str(job_id)])
    return command


def process_error_text(result: subprocess.CompletedProcess[str]) -> str:
    chunks = [part.strip() for part in (result.stderr, result.stdout) if part and part.strip()]
    text = "\n".join(chunks) if chunks else f"step3 exited with code {result.returncode}"
    lines = text.splitlines()
    if len(lines) > 40:
        text = "\n".join(lines[-40:])
    return text


def run_stress_backend(
    model_path: Path,
    episodes: int,
    *,
    controller_path: Path | None = None,
    test_friction: bool = True,
    test_impact: bool = True,
    report_path: Path | None = None,
    task: str | None = None,
    target_height: float | None = None,
    ee_tracking_limit_m: float | None = None,
    saturation_frac_limit: float | None = None,
    kp: float | None = None,
    kd: float | None = None,
    sensor_noise_level: float = 0.0,
) -> subprocess.CompletedProcess[str]:
    from robot_package import validate_profile
    from robot_profile import RobotProfile

    profile_path = write_uploaded_profile(
        model_path,
        ROOT / "temp" / "uploaded_profile.json",
        task,
        target_height=target_height,
        ee_tracking_limit_m=ee_tracking_limit_m,
        saturation_frac_limit=saturation_frac_limit,
        kp=kp,
        kd=kd,
        sensor_noise_level=sensor_noise_level,
    )
    validate_profile(RobotProfile(profile_path))
    controller = "pd" if controller_path is None else controller_spec_for(controller_path)
    report = ROOT / "reports" / "batch_failures.json" if report_path is None else report_path
    report.parent.mkdir(parents=True, exist_ok=True)
    plan = disturbance_plan(test_friction, test_impact)
    command = simulation_command(
        profile_path,
        episodes,
        plan["scenario"],
        controller,
        report,
        sensor_noise_level=sensor_noise_level,
        nominal_friction=bool(plan["nominal_friction"]),
    )
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True)


def uploaded_relative_path(name: str) -> Path:
    """Path inside an uploaded folder. Rejects absolute paths and parent segments."""
    raw = Path(str(name).replace("\\", "/"))
    if raw.is_absolute() or any(part in {"", ".", ".."} for part in raw.parts):
        raise ValueError(f"Unsafe upload path: {name}")
    return Path(*raw.parts)


def model_file_names(names: list[str]) -> list[str]:
    return [
        name
        for name in names
        if Path(name).suffix.lower() in {".xml", ".urdf"}
    ]


def preferred_model_name(names: list[str]) -> str:
    """scene.xml is the runnable G1 file. A lone URDF is used as it is."""
    xmls = model_file_names(names)
    if not xmls:
        raise ValueError("The robot folder has no .xml or .urdf file.")

    def rank(name: str) -> tuple[int, str]:
        base = Path(name).name.lower()
        if base == "scene.xml":
            return (0, name)
        if base.endswith(".urdf"):
            return (1, name)
        if "scene" in base and "mjx" not in base and "mjlab" not in base:
            return (2, name)
        return (3, name)

    return sorted(xmls, key=rank)[0]


def materialize_upload(files, dest: Path, entry_name: str | None = None) -> Path:
    """Write the uploaded folder, keeping assets/ next to the xml files."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for uploaded in files:
        relative = uploaded_relative_path(uploaded.name)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(uploaded.getvalue())
    chosen = entry_name or preferred_model_name([uploaded.name for uploaded in files])
    return dest / uploaded_relative_path(chosen)


def builtin_controller_version(name: str, kp: float | None, kd: float | None) -> str:
    from controllers import controller_version_of, make_controller

    policy = make_controller(name, 40.0 if kp is None else float(kp), 3.0 if kd is None else float(kd))
    version = controller_version_of(policy)
    return version if version != "unknown" else "unknown"


def model_choices(folder: Path) -> list[str]:
    """XML and URDF files inside a robot folder, relative to that folder."""
    if not folder.is_dir():
        raise ValueError(f"Robot folder was not found: {folder}")
    names = [
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".xml", ".urdf"}
    ]
    if not names:
        raise ValueError("This folder has no .xml or .urdf file.")
    return sorted(names)


def _enqueue_profile_run(
    report_path: Path,
    profile: dict,
    episodes: int,
    label: str,
    extra_config: dict,
    replay_report: str | None = None,
) -> dict:
    import job_queue
    from investigation import isolation_command, load_report

    report = load_report(report_path)
    job_id = job_queue.new_job_id()
    folder = job_queue.job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)
    profile_path = folder / "profile.json"
    report_out = folder / "report.json"
    try:
        profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        argv = isolation_command(profile_path, profile, report, episodes, report_out, job_id)
        friction = report.get("friction_configuration") if isinstance(report.get("friction_configuration"), dict) else {}
        config = {
            "model": report.get("robot_model") or (report.get("config") or {}).get("model_path"),
            "controller": report.get("controller") or "pd",
            "episodes": int(episodes),
            "kp": profile.get("kp"),
            "kd": profile.get("kd"),
            "sensor_noise_level": profile.get("sensor_noise_level"),
            "scenario": report.get("scenario"),
            "nominal_friction": bool(friction.get("nominal")),
            "mission": report.get("mission") or report.get("task"),
            "seed": report.get("seed"),
        }
        config.update(extra_config)
        if replay_report:
            config["replay_report"] = replay_report
            config["replay_of"] = "report"
        job = job_queue.blank_job(
            job_id=job_id,
            episodes=int(episodes),
            argv=argv,
            report_path=report_out,
            progress_path=folder / "progress.json",
            log_path=folder / "log.txt",
            label=label,
            config=config,
        )
        return job_queue.enqueue_record(job)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def enqueue_failure_replay(report_path: Path, episodes: int = 1) -> dict:
    """Rerun the stored settings from reset and compare the new report with the file."""
    from investigation import base_profile, load_report

    report = load_report(report_path)
    return _enqueue_profile_run(
        report_path,
        base_profile(report),
        episodes,
        label=f"replay {report_path.name}",
        extra_config={"source_report": str(report_path)},
        replay_report=str(report_path),
    )


def enqueue_isolation(report_path: Path, parameter: str, value: float, episodes: int = 1) -> dict:
    """Queue a run that changes one stored parameter and keeps the rest."""
    from investigation import isolation_profiles, load_report

    report = load_report(report_path)
    _original, modified, change = isolation_profiles(report, parameter, value)
    if float(change["original"]) == float(change["modified"]):
        raise ValueError("The modified value matches the stored value.")
    return _enqueue_profile_run(
        report_path,
        modified,
        episodes,
        label=f"isolate {parameter}",
        extra_config={
            "investigation": {
                "source_report": str(report_path),
                "parameter": parameter,
                "original_value": change["original"],
                "modified_value": change["modified"],
                "trials": int(episodes),
            }
        },
    )


def enqueue_replay(source: dict) -> dict:
    """Queue the stored command again. The comparison runs after the new report exists."""
    import job_queue
    from replay import replay_block

    reason = replay_block(source)
    if reason:
        raise ValueError(reason)
    job_id = job_queue.new_job_id()
    folder = job_queue.job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / "report.json"
    argv = [str(part) for part in source["argv"]]

    def put(flag: str, value: str) -> None:
        if flag in argv:
            argv[argv.index(flag) + 1] = value
        else:
            argv.extend([flag, value])

    put("--report", str(report))
    put("--job-id", job_id)
    config = dict(source.get("config") or {})
    config["replay_of"] = source.get("id")
    config["replay_report"] = source.get("report_path")
    try:
        job = job_queue.blank_job(
            job_id=job_id,
            episodes=int(config.get("episodes") or source.get("episodes") or 1),
            argv=argv,
            report_path=report,
            progress_path=folder / "progress.json",
            log_path=folder / "log.txt",
            label=f"replay {source.get('label') or source.get('id')}",
            config=config,
        )
        return job_queue.enqueue_record(job)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def enqueue_stress_job(
    model_path: Path,
    episodes: int,
    *,
    controller_path: Path | None = None,
    controller_name: str = "pd",
    test_friction: bool = True,
    test_impact: bool = True,
    task: str | None = None,
    target_height: float | None = None,
    ee_tracking_limit_m: float | None = None,
    saturation_frac_limit: float | None = None,
    kp: float | None = None,
    kd: float | None = None,
    mission: str = "hold",
    target_xyz: list[float] | None = None,
    walk_distance_m: float | None = None,
    sensor_noise_level: float = 0.0,
    nominal_baseline: bool = False,
    start_runner: bool = True,
) -> dict:
    """Validate the package, then leave a queued job. The page does not wait for MuJoCo."""
    from robot_package import validate_profile
    from robot_profile import RobotProfile

    import job_queue
    from controller_policy import controller_is_trusted

    if controller_path is not None:
        chosen = controller_spec_for(Path(controller_path))
        allowed, reason = controller_is_trusted(chosen)
        if not allowed:
            raise ValueError(reason)
        controller_version = controller_version_from_source(Path(controller_path))
    else:
        chosen = str(controller_name or "pd")
        allowed, reason = controller_is_trusted(chosen)
        if not allowed:
            raise ValueError(reason)
        controller_version = builtin_controller_version(chosen, kp, kd)

    job_id = job_queue.new_job_id()
    folder = job_queue.job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        source = Path(model_path).resolve()
        robot_root = source.parent
        robot_dest = folder / "robot"
        shutil.copytree(robot_root, robot_dest)
        model_copy = robot_dest / source.name
        controller_copy = None
        if controller_path is not None:
            controller_copy = folder / Path(controller_path).name
            shutil.copy2(controller_path, controller_copy)
        profile_path = write_uploaded_profile(
            model_copy,
            folder / "profile.json",
            task,
            target_height=target_height,
            ee_tracking_limit_m=ee_tracking_limit_m,
            saturation_frac_limit=saturation_frac_limit,
            kp=kp,
            kd=kd,
            target_xyz=target_xyz,
            walk_distance_m=walk_distance_m,
            sensor_noise_level=sensor_noise_level,
        )
        validate_profile(RobotProfile(profile_path))
        report = folder / "report.json"
        plan = disturbance_plan(test_friction, test_impact)
        job = job_queue.blank_job(
            job_id=job_id,
            episodes=episodes,
            argv=simulation_command(
                profile_path,
                episodes,
                plan["scenario"],
                chosen,
                report,
                mission,
                sensor_noise_level,
                bool(plan["nominal_friction"]) or bool(nominal_baseline),
                job_id,
                bool(nominal_baseline),
            ),
            report_path=report,
            progress_path=folder / "progress.json",
            log_path=folder / "log.txt",
            label=Path(model_path).name,
            config={
                "controller": chosen,
                "controller_file": None if controller_copy is None else str(controller_copy),
                "controller_version": controller_version,
                "mission": mission,
                "task": task,
                "episodes": int(episodes),
                "scenario": plan["scenario"],
                "nominal_friction": bool(plan["nominal_friction"]),
                "sensor_noise_level": 0.0 if nominal_baseline else float(sensor_noise_level),
                "nominal_baseline": bool(nominal_baseline),
                "kp": None if kp is None else float(kp),
                "kd": None if kd is None else float(kd),
                "seed": 42,
                "model": str(model_copy),
                "target_xyz": target_xyz,
                "walk_distance_m": walk_distance_m,
            },
        )
        return job_queue.enqueue_record(job, start_runner=start_runner)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def estimated_price(episodes: int) -> float:
    """100 episodes cost $5 and 1000 cost $20, linearly in between."""
    return 5.0 + (int(episodes) - 100) * (15.0 / 900.0)


def format_estimated_price(episodes: int) -> str:
    price = estimated_price(episodes)
    if abs(price - round(price)) < 1e-9:
        return f"${price:.0f}"
    return f"${price:.2f}"


@st.fragment(run_every="2s")
def render_job_queue() -> None:
    """Status only. Scheduling happens in the queue runner, not in this page."""
    import job_queue

    jobs = job_queue.list_jobs()
    if any(job.get("state") in {"queued", "running"} for job in jobs):
        try:
            job_queue.ensure_runner()
        except OSError as exc:
            st.error(f"Queue runner did not start: {exc}")
            return
    cap = job_queue.worker_cap()
    used = sum(int(job.get("workers_assigned") or 0) for job in jobs if job.get("state") == "running")
    st.caption(f"Queue · MuJoCo workers {used} / {cap}")
    seen = st.session_state.setdefault("queue_seen", {})
    opened_report = False
    for job in jobs:
        state = job_state(job)
        previous = seen.get(job["id"])
        if state == "completed" and previous in {"queued", "running"}:
            st.session_state["queue_report_path"] = job["report_path"]
            opened_report = True
        seen[job["id"]] = state
    if not jobs:
        st.caption("No jobs yet.")
        return
    for job in reversed(jobs[-8:]):
        state = job_state(job)
        done = int(job.get("progress_done") or 0)
        total = int(job.get("progress_total") or job.get("episodes") or 0)
        label = f"{job['id']} · {job.get('label') or 'robot'} · {state} · {done}/{total}"
        st.write(label)
        if state == "running" and total > 0:
            st.progress(min(1.0, done / total))
        if state == "failed" and job.get("error"):
            st.error(str(job["error"]))
        result = job.get("result") or {}
        if state == "completed" and result and not result.get("load_error"):
            st.caption(
                f"Task Success {result.get('n_success')}. "
                f"Task Failure {result.get('n_task_only')}. "
                f"Safety Failure {result.get('n_safety_only')}. "
                f"Both {result.get('n_both')}. "
                f"Controller {result.get('controller')} {result.get('controller_version')}."
            )
        replay = job.get("replay") or {}
        if replay.get("verdict"):
            st.caption(
                f"Replay of {replay.get('source_job_id')}: {replay.get('verdict')}. {replay.get('detail')}"
            )
        if state == "completed" and st.button("Replay", key=f"replay_{job['id']}"):
            try:
                queued = enqueue_replay(job)
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.success(f"Queued {queued['id']}. State: {job_state(queued)}.")
        manifest = job.get("manifest")
        if manifest:
            with st.expander(f"Manifest {job['id']}"):
                st.json(manifest)
    if opened_report:
        st.rerun()


def _task_fields(mode: str) -> dict:
    """Task fields the batch profile already accepts. Quick Test does not add a target."""
    task = st.segmented_control(
        "Task",
        ["hold", "walk", "reach"],
        default="hold",
        required=True,
        format_func=lambda item: TASK_LABEL[item],
        key="sim_task",
    )
    target_height = None
    ee_limit = None
    sat_limit = None
    target_xyz = None
    walk_distance_m = None
    if mode != "quick":
        if task == "reach":
            limit_col, sat_col = st.columns(2)
            with limit_col:
                ee_limit = float(
                    st.number_input(
                        "End-effector error limit, m",
                        min_value=0.001,
                        value=0.05,
                        step=0.005,
                        format="%.3f",
                        key="sim_ee_limit",
                    )
                )
            with sat_col:
                sat_limit = float(
                    st.number_input(
                        "Saturation fraction limit",
                        min_value=0.05,
                        max_value=1.0,
                        value=0.9,
                        step=0.05,
                        key="sim_sat_limit",
                    )
                )
            x_col, y_col, z_col = st.columns(3)
            with x_col:
                target_x = float(st.number_input("Target x, m", value=0.8, step=0.05, key="sim_tx"))
            with y_col:
                target_y = float(st.number_input("Target y, m", value=0.5, step=0.05, key="sim_ty"))
            with z_col:
                target_z = float(st.number_input("Target z, m", value=0.5, step=0.05, key="sim_tz"))
            target_xyz = [target_x, target_y, target_z]
        else:
            if task == "walk":
                walk_distance_m = float(
                    st.number_input(
                        "Walk distance, m", min_value=0.1, value=1.0, step=0.1, key="sim_walk_m"
                    )
                )
            target_height = float(
                st.number_input(
                    "Target height, m",
                    min_value=0.01,
                    value=0.25,
                    step=0.01,
                    format="%.3f",
                    key="sim_height",
                )
            )
    return {
        "mission": str(task),
        "task": "track_ee" if task == "reach" else "stance",
        "target_height": target_height,
        "ee_tracking_limit_m": ee_limit,
        "saturation_frac_limit": sat_limit,
        "target_xyz": target_xyz,
        "walk_distance_m": walk_distance_m,
    }


def _robot_selection() -> dict | None:
    """Typed folder or directory upload. A typed folder is used when it contains a model."""
    folder_text = st.text_input(
        "Robot folder path",
        key="sim_folder_path",
        help="Path of the folder that contains the model and its meshes.",
    )
    local_entry = None
    if folder_text.strip():
        try:
            local_models = model_choices(Path(folder_text.strip()))
        except ValueError as exc:
            st.error(str(exc))
        else:
            preferred = preferred_model_name(local_models)
            local_entry = st.selectbox(
                "Model file",
                options=local_models,
                index=local_models.index(preferred),
                key="sim_local_model",
            )
            model_path = Path(folder_text.strip()) / local_entry
            try:
                from robot_package import PackageError, build_package

                preview_task = "track_ee" if st.session_state.get("sim_task") == "reach" else "stance"
                generated = build_package(model_path, preview_task)
            except (OSError, PackageError, ValueError) as exc:
                st.error(f"Could not read the model: {exc}")
                local_entry = None
            else:
                st.caption(
                    f"Model compiled. {generated['num_motors']} actuators. "
                    f"Target height {float(generated['target_height']):.3f} m."
                )
    model_files = list(
        st.file_uploader(
            "Robot folder",
            type=["xml", "urdf", "stl", "obj", "dae", "mtl", "png", "jpg", "jpeg"],
            accept_multiple_files="directory",
            key="sim_model_dir",
            help="Select the folder that contains the model and its meshes.",
        )
        or []
    )
    entry_name = None
    xml_names = model_file_names([uploaded.name for uploaded in model_files])
    if xml_names and local_entry is None:
        entry_name = st.selectbox(
            "Uploaded model file",
            options=sorted(xml_names),
            index=sorted(xml_names).index(preferred_model_name(xml_names)),
            key="sim_model_file",
        )
    elif model_files and local_entry is None:
        st.error("This folder has no .xml or .urdf file.")
    if local_entry is not None:
        return {"kind": "path", "path": Path(folder_text.strip()) / local_entry}
    if entry_name is not None:
        return {"kind": "upload", "files": model_files, "entry": entry_name}
    return None


def render_simulation_testing() -> None:
    st.subheader("Simulation Testing")
    st.caption(
        "Quick Test checks a model. Stress Test repeats it under friction, sensor noise, and impact. "
        "Custom Test combines the supported settings from both."
    )
    robot = _robot_selection()
    mode = st.segmented_control(
        "Mode",
        list(SIM_MODES),
        default="quick",
        required=True,
        format_func=lambda item: MODE_LABEL[item],
        key="sim_mode",
    )
    if mode == "stress":
        controller_name = "pd"
        st.caption("Stress Test uses the built-in PD controller.")
    else:
        controller_name = st.segmented_control(
            "Built-in controller",
            list(BUILT_IN_CONTROLLERS),
            default="pd",
            required=True,
            key="sim_controller",
        )
    fields = _task_fields(str(mode))
    gain_col, damp_col = st.columns(2, vertical_alignment="bottom")
    with gain_col:
        kp = float(st.number_input("PD kp", min_value=0.1, value=40.0, step=1.0, key="sim_kp"))
    with damp_col:
        kd = float(st.number_input("PD kd", min_value=0.1, value=3.0, step=0.5, key="sim_kd"))
    test_friction = True
    test_noise = True
    test_impact = True
    if mode == "quick":
        episodes = int(st.slider("Episodes", min_value=1, max_value=20, value=1, step=1, key="sim_quick_episodes"))
        st.caption(
            "Quick Test keeps the original mass and joint pose, nominal friction, "
            "no sensor noise, and no external impact."
        )
    elif mode == "stress":
        count_col, price_col = st.columns([3, 1], vertical_alignment="bottom")
        with count_col:
            episodes = int(
                st.select_slider(
                    "Episodes",
                    options=list(range(100, 5001, 100)),
                    value=1000,
                    key="sim_stress_episodes",
                )
            )
        with price_col:
            st.markdown(f"**Estimated price: {format_estimated_price(episodes)}**")
    else:
        episodes = int(
            st.number_input(
                "Episodes", min_value=1, max_value=5000, value=1, step=1, key="sim_custom_episodes"
            )
        )
    if mode != "quick":
        friction_col, noise_col, impact_col = st.columns(3)
        with friction_col:
            test_friction = st.checkbox("Test friction", value=True, key="sim_friction")
        with noise_col:
            test_noise = st.checkbox("Test sensor noise", value=True, key="sim_noise")
        with impact_col:
            test_impact = st.checkbox("Test external impact", value=True, key="sim_impact")
    st.caption("Custom Python controllers are not supported.")
    if st.button(f"Run {MODE_LABEL[str(mode)]}", key=f"sim_run_{mode}", width="content"):
        if robot is None:
            st.error("Select a robot folder with an XML or URDF file before running.")
        else:
            try:
                if robot["kind"] == "path":
                    model_path = robot["path"]
                else:
                    model_path = materialize_upload(
                        robot["files"], ROOT / "temp" / "uploaded_robot", robot["entry"]
                    )
                settings = simulation_settings(
                    str(mode),
                    str(controller_name),
                    bool(test_friction),
                    bool(test_noise),
                    bool(test_impact),
                )
                count = validate_episode_count(str(mode), episodes)
                job = enqueue_stress_job(
                    model_path,
                    count,
                    controller_path=None,
                    mission=fields["mission"],
                    task=fields["task"],
                    kp=kp,
                    kd=kd,
                    target_height=fields["target_height"],
                    ee_tracking_limit_m=fields["ee_tracking_limit_m"],
                    saturation_frac_limit=fields["saturation_frac_limit"],
                    target_xyz=fields["target_xyz"],
                    walk_distance_m=fields["walk_distance_m"],
                    **settings,
                )
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.success(f"Queued {job['id']}. State: {job_state(job)}.")
    st.caption("Built-in Go2 uses configs/go2.json. One hold episode, nominal friction, no impact.")
    if st.button("Run Built-in Go2", key="sim_builtin_go2"):
        try:
            job = enqueue_builtin_go2(episodes=1)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.success(f"Queued {job['id']}. State: {job_state(job)}.")
    render_job_queue()


@st.cache_data(show_spinner=False)
def cached_failure_view(report_path: str, episode_number: int, stamp: float) -> dict:
    from investigation import failed_episodes, failure_view, load_report

    del stamp
    report = load_report(Path(report_path))
    match = None
    for episode in failed_episodes(report):
        if int(episode.get("episode") or 0) == int(episode_number):
            match = episode
            break
    if match is None:
        raise ValueError("That episode is not a stored failure.")
    return failure_view(report, match)


def _matching_jobs(report_path: str) -> tuple[dict | None, dict | None]:
    import job_queue

    source = str(Path(report_path))
    replay_job = None
    isolation_job = None
    for job in job_queue.list_jobs():
        config = job.get("config") or {}
        if str(config.get("replay_report") or "") == source:
            replay_job = job
        investigation = config.get("investigation") or {}
        if str(investigation.get("source_report") or "") == source:
            isolation_job = job
    return replay_job, isolation_job


def render_investigation_tab() -> None:
    from investigation import (
        INCONCLUSIVE,
        compare_conditions,
        load_report,
        save_investigation,
    )

    st.subheader("Failure Investigation")
    st.caption(
        "Opens one stored failure, reruns it from reset, and changes a single parameter. "
        "Task failure and safety failure stay separate. A small sample is evidence inconclusive, not a root cause."
    )
    report_path = st.text_input(
        "Report path",
        value="reports/check_panda_reach_safety.json",
        key="investigation_report",
    )
    path = Path(report_path)
    if not path.is_file():
        st.error(f"Report file was not found: {path}")
        return
    try:
        report = load_report(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        st.error(str(exc))
        return
    failures = [
        episode
        for episode in report.get("episodes") or []
        if isinstance(episode, dict)
        and (
            episode.get("outcome") in {"task_only", "safety_only", "both"}
            or (episode.get("outcome") is None and episode.get("failed") is True)
        )
    ]
    if not failures:
        st.info("This report has no failed episode.")
        return
    labels = []
    for episode in failures:
        kind = episode.get("outcome") or "safety flag, outcome not recorded"
        labels.append(f"Episode {int(episode.get('episode') or 0)} · {kind}")
    choice = st.selectbox("Failed episode", labels, key="investigation_episode")
    episode = failures[labels.index(choice)]
    episode_number = int(episode.get("episode") or 0)
    try:
        view = cached_failure_view(str(path.resolve()), episode_number, path.stat().st_mtime)
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return
    replay_job, isolation_job = _matching_jobs(str(path.resolve()))
    shown = dict(view)
    shown["replay"] = dict(view.get("replay") or {})
    if replay_job and replay_job.get("replay"):
        shown["replay"]["result"] = replay_job.get("replay")
    cards = st.columns(4)
    cards[0].metric("Classification", str(shown.get("classification")))
    cards[1].metric("Task success", str(shown.get("task_success")))
    cards[2].metric("Safety failure", str(shown.get("safety_failure")))
    cards[3].metric("Safety flag", str(shown.get("safety_flag")))
    st.caption(
        f"Failure step {shown.get('failure_step')}, time {shown.get('failure_time_s')}. "
        f"Model {shown.get('robot_model')}. Controller {shown.get('controller')} {shown.get('controller_version')}. "
        f"Seed {shown.get('seed')}."
    )
    if shown.get("failure_timing_note"):
        st.caption(str(shown["failure_timing_note"]))
    st.caption(str((shown.get("replay") or {}).get("note")))
    with st.expander("Original conditions"):
        st.json(
            {
                "initial_conditions": shown.get("initial_conditions"),
                "sampled_parameters": shown.get("sampled_parameters"),
                "applied_parameters": shown.get("applied_parameters"),
                "physical_metrics": shown.get("physical_metrics"),
                "manifest": {
                    "model_sha256": (shown.get("manifest") or {}).get("model_sha256"),
                    "timestep": (shown.get("manifest") or {}).get("timestep"),
                    "solver": (shown.get("manifest") or {}).get("solver"),
                    "reproduction": (shown.get("manifest") or {}).get("reproduction"),
                    "exact_continuation": (shown.get("manifest") or {}).get("exact_continuation"),
                    "asset_count": len((shown.get("manifest") or {}).get("asset_hashes") or {}),
                },
                "replay": shown.get("replay"),
            }
        )
    parameter = st.segmented_control(
        "Suspected parameter",
        options=["kp", "kd", "sensor_noise_level"],
        default="kp",
        key="investigation_parameter",
    )
    if parameter is None:
        parameter = "kp"
    stored_value = (shown.get("applied_parameters") or {}).get(parameter)
    if stored_value is None and parameter in {"kp", "kd"}:
        stored_value = (shown.get("manifest") or {}).get("controller_configuration", {}).get(parameter)
    modified_value = st.number_input(
        "Modified value",
        value=float(0.0 if stored_value is None else stored_value),
        key=f"investigation_value_{parameter}_{episode_number}",
        format="%.4f",
    )
    trials = int(
        st.number_input(
            "Paired trials",
            min_value=1,
            max_value=5,
            value=1,
            key="investigation_trials",
            help="Reruns episodes 1..N. A conclusion from fewer than 5 pairs is evidence inconclusive.",
        )
    )
    run_episodes = max(episode_number, trials)
    if run_episodes > 5:
        st.warning(
            "This episode is past the first 5. The comparison stays on episodes 1..5 and does not start a long batch."
        )
        run_episodes = 5
    action_replay, action_compare = st.columns(2)
    if action_replay.button("Replay from reset", key="investigation_replay"):
        try:
            job = enqueue_failure_replay(path.resolve(), run_episodes)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.success(f"Queued {job['id']}. The replay starts from reset, not from the failure step.")
    if action_compare.button("Run controlled comparison", key="investigation_compare"):
        try:
            if float(modified_value) == float(stored_value):
                raise ValueError("The modified value matches the stored value.")
            job = enqueue_isolation(path.resolve(), str(parameter), float(modified_value), run_episodes)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.success(
                f"Queued {job['id']}. Only {parameter} changes, from {stored_value} to {modified_value}."
            )
    comparison = None
    if isolation_job and job_state(isolation_job) == "completed" and Path(str(isolation_job.get("report_path"))).is_file():
        try:
            modified_report = load_report(Path(str(isolation_job["report_path"])))
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            wanted = {
                int(item["seed"])
                for item in report.get("episodes") or []
                if isinstance(item, dict) and item.get("seed") is not None and int(item.get("episode") or 0) <= run_episodes
            }
            comparison = compare_conditions(report.get("episodes") or [], modified_report.get("episodes") or [], wanted)
            change = (isolation_job.get("config") or {}).get("investigation") or {}
            st.metric("Paired trials", str(comparison["n_pairs"]))
            st.metric("Paired observation", str(comparison["observation"]))
            st.metric("Statistical conclusion", str(comparison["conclusion"]))
            st.caption(str(comparison["limitation"]))
            st.caption(
                f"{change.get('parameter')} original {change.get('original_value')} "
                f"modified {change.get('modified_value')}. This is not a proven root cause."
            )
            rate_rows = []
            for name, row in comparison["rates"].items():
                rate_rows.append(
                    {
                        "Rate": name,
                        "Original": row["original_rate"],
                        "Modified": row["modified_rate"],
                        "Difference": row["difference"],
                        "n": row["n"],
                        "Original CI low": row["original_ci95"][0],
                        "Original CI high": row["original_ci95"][1],
                        "Modified CI low": row["modified_ci95"][0],
                        "Modified CI high": row["modified_ci95"][1],
                    }
                )
            st.dataframe(rate_rows, width="stretch", alt="Original and modified rates with sample size and confidence intervals")
            if comparison["conclusion"] == INCONCLUSIVE:
                st.caption("The sample does not support a stronger claim.")
    elif isolation_job:
        st.caption(f"Comparison {isolation_job.get('id')} is {job_state(isolation_job)}.")
    if replay_job:
        verdict = (replay_job.get("replay") or {}).get("verdict")
        detail = (replay_job.get("replay") or {}).get("detail")
        st.caption(
            f"Reset replay {replay_job.get('id')} is {job_state(replay_job)}. "
            f"Measured verdict: {verdict or 'not ready'}. {detail or ''}"
        )
    record = {
        "source_report": str(path.resolve()),
        "episode_number": episode_number,
        "failure": shown,
        "comparison": comparison,
        "replay_job": None if replay_job is None else replay_job.get("id"),
        "isolation_job": None if isolation_job is None else isolation_job.get("id"),
        "proven_root_cause": False,
    }
    if comparison is not None and isolation_job is not None:
        destination = ROOT / "investigations" / f"{isolation_job['id']}.json"
        if not destination.is_file():
            save_investigation(record, destination)
    st.download_button(
        "Export investigation report",
        data=json.dumps(record, indent=2),
        file_name=f"investigation_episode_{episode_number}.json",
        mime="application/json",
        key="investigation_export",
    )


def render_workspace() -> None:
    with st.sidebar:
        if st.button("Leave workspace", key="logout"):
            st.session_state["logged_in"] = False
            st.session_state["show_auth"] = False
            st.rerun()
        st.caption(
            "No signed-in user. Queue files on this computer are readable by anyone who can open this app or the queue folder."
        )
    st.title("Robo AI — Stress Test Dashboard")
    render_simulation_testing()
    st.divider()
    tab_batch, tab_compare, tab_failure = st.tabs(
        ["Batch Analysis", "A/B Comparison", "Failure Investigation"],
        key="main_tabs",
        on_change="rerun",
    )
    if tab_batch.open:
        with tab_batch:
            render_batch_tab()
    if tab_compare.open:
        with tab_compare:
            render_compare_tab()
    if tab_failure.open:
        with tab_failure:
            render_investigation_tab()


def main() -> None:
    st.set_page_config(page_title="Robo AI — Stress Test Dashboard", layout="wide")
    render_workspace()


if __name__ == "__main__":
    main()
