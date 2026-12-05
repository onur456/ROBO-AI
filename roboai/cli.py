"""Terminal commands for init, validate, test, and report.

Job construction goes through ``application.job_builder.build_simulation_job``.
This module does not import Streamlit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roboai",
        description="Run a Robo AI MuJoCo job from the terminal.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Write a project config in the current directory.")
    init.add_argument("--dir", help="Directory for the new config. Default: current directory.")
    init.add_argument("--force", action="store_true", help="Replace an existing config.")
    init.add_argument(
        "--non-interactive",
        action="store_true",
        help="Refuse to overwrite without prompting. This is also the default when stdin is not a terminal.",
    )
    init.add_argument("--yaml", action="store_true", help="Write roboai.yaml instead of roboai.json.")
    init.set_defaults(func=cmd_init)

    validate = sub.add_parser("validate", help="Check a project config without starting a simulation.")
    validate.add_argument("--config", help="Project file. Default: roboai.json or roboai.yaml in the current directory.")
    validate.set_defaults(func=cmd_validate)

    test = sub.add_parser("test", help="Enqueue a MuJoCo job from a project config.")
    test.add_argument("--config", help="Project file. Default: roboai.json or roboai.yaml in the current directory.")
    test.add_argument("--queue-dir", help="Job directory. Default: the repository queue.")
    wait = test.add_mutually_exclusive_group()
    wait.add_argument("--wait", dest="wait", action="store_true", help="Wait until the job finishes. This is the default.")
    wait.add_argument("--no-wait", dest="wait", action="store_false", help="Enqueue the job and return.")
    test.set_defaults(func=cmd_test, wait=True)

    report = sub.add_parser("report", help="Show a finished job or an existing report file.")
    report.add_argument("run_id", help="Job id, or a path to a report JSON file.")
    report.add_argument("--queue-dir", help="Job directory. Default: the repository queue.")
    report.set_defaults(func=cmd_report)

    compare = sub.add_parser("compare", help="Compare two finished runs on shared seeds.")
    compare.add_argument("baseline_run_id", help="Baseline job id, or a path to its report JSON.")
    compare.add_argument("candidate_run_id", help="Candidate job id, or a path to its report JSON.")
    compare.add_argument("--queue-dir", help="Job directory. Default: the repository queue.")
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130


def _accept_overwrite(dest: Path, *, force: bool, non_interactive: bool) -> bool:
    """True when init may write dest. A declined answer leaves the file alone."""
    if force or not dest.exists():
        return True
    if non_interactive or not sys.stdin.isatty():
        print(f"Refusing to overwrite {dest}. Pass --force to replace it.", file=sys.stderr)
        return False
    try:
        answer = input(f"{dest} exists. Overwrite? [y/N] ")
    except EOFError:
        print("Left the existing configuration in place.")
        return False
    if answer.strip().lower() not in {"y", "yes"}:
        print("Left the existing configuration in place.")
        return False
    return True


def cmd_init(args: argparse.Namespace) -> int:
    from application.project_config import default_project, dump_project

    folder = Path(args.dir) if args.dir else Path.cwd()
    dest = folder / ("roboai.yaml" if args.yaml else "roboai.json")
    if not _accept_overwrite(
        dest,
        force=bool(args.force),
        non_interactive=bool(args.non_interactive),
    ):
        return 2
    document, notes = default_project()
    folder.mkdir(parents=True, exist_ok=True)
    text = _dump_yaml(document) if args.yaml else dump_project(document)
    dest.write_text(text, encoding="utf-8")
    print(f"Wrote {dest}")
    for note in notes:
        print(note)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        path = _config_path(args.config)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if path is None:
        print("No project config found. Run roboai init, or pass --config.", file=sys.stderr)
        return 2
    check, code = _checked(path)
    if code != 0:
        return code
    print(f"Valid: {path}")
    spec = check.spec
    if spec is not None:
        print(f"Workflow: {spec.workflow}")
        print(f"Controller: {spec.controller}")
        print(f"Episodes: {spec.episodes}")
        print(f"Model or profile: {spec.model_path or spec.profile_path}")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    try:
        path = _config_path(args.config)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if path is None:
        print("No project config found. Run roboai init, or pass --config.", file=sys.stderr)
        return 2
    check, code = _checked(path)
    if code != 0 or check.spec is None:
        return code or 1
    _bind_queue(args.queue_dir)
    from application.job_builder import build_simulation_job

    try:
        job = build_simulation_job(check.spec, start_runner=False)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Job {job['id']}")
    print(f"State: {job.get('state')}")
    if not args.wait:
        if args.queue_dir:
            print("Queued. Pass --wait to run it in this process.")
        else:
            import job_queue

            job_queue.ensure_runner()
            print("Queued. The existing job runner will start it.")
        return 0
    finished = _wait(str(job["id"]))
    state = str(finished.get("state") or "")
    if finished.get("error"):
        print(str(finished["error"]), file=sys.stderr)
    report_path = finished.get("report_path")
    if state != "completed" or not report_path or not Path(str(report_path)).is_file():
        print(f"Job {job['id']} {state or 'did not finish'}.", file=sys.stderr)
        return 1
    report = json.loads(Path(str(report_path)).read_text(encoding="utf-8"))
    print(format_report(report, report_path=str(report_path)))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    _bind_queue(args.queue_dir)
    target = str(args.run_id)
    path = Path(target)
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Could not read {path}: {exc}", file=sys.stderr)
            return 1
        if not isinstance(payload, dict):
            print("The file is not a JSON object.", file=sys.stderr)
            return 1
        if "argv" in payload and "state" in payload:
            return _report_job(payload)
        print(format_report(payload, report_path=str(path)))
        return 0
    import job_queue

    job_path = job_queue.QUEUE_DIR / f"{target}.json"
    if not job_path.is_file():
        print(f"No job or report found for {target}.", file=sys.stderr)
        return 2
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read {job_path}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(job, dict):
        print("The job file is not a JSON object.", file=sys.stderr)
        return 1
    return _report_job(job)


def format_report(report: dict, *, report_path: str | None = None) -> str:
    """Text for one existing report. Missing fields stay missing."""
    from application.campaign_summary import campaign_lines

    lines: list[str] = []
    n_episodes = _optional_int(report.get("n_episodes"))
    if n_episodes is None and isinstance(report.get("episodes"), list):
        n_episodes = len(report["episodes"])
    if n_episodes is not None and n_episodes >= 100:
        lines.append("Robo AI Stress Test")
        lines.append("")
    if report_path:
        lines.append(f"Report: {report_path}")
    lines.append(f"Episodes: {_field(report, 'n_episodes', 'episode_count')}")
    lines.append(f"Task success: {_field(report, 'n_task_success')}")
    lines.append(f"Safety failures: {_field(report, 'n_safety_failure')}")
    for key, label in (
        ("n_success", "Outcome success"),
        ("n_task_only", "Outcome task failure only"),
        ("n_safety_only", "Outcome safety failure only"),
        ("n_both", "Outcome both"),
        ("failure_rate", "Failure rate"),
        ("task_success_rate", "Task success rate"),
        ("safety_failure_rate", "Safety failure rate"),
    ):
        if key in report:
            lines.append(f"{label}: {report[key]}")
    lines.append("Failure classifications: " + _classifications(report))
    controller = report.get("controller")
    if isinstance(controller, str) and controller:
        lines.append(f"Controller: {controller}")
    mission = report.get("mission")
    if isinstance(mission, str) and mission:
        lines.append(f"Mission: {mission}")
    lines.extend(campaign_lines(report))
    return "\n".join(lines)


def cmd_compare(args: argparse.Namespace) -> int:
    _bind_queue(args.queue_dir)
    from application.campaign_summary import regression_text

    baseline, baseline_code = _load_finished_report(str(args.baseline_run_id))
    if baseline_code != 0 or baseline is None:
        return baseline_code or 1
    candidate, candidate_code = _load_finished_report(str(args.candidate_run_id))
    if candidate_code != 0 or candidate is None:
        return candidate_code or 1
    print(
        regression_text(
            baseline,
            candidate,
            baseline_id=str(args.baseline_run_id),
            candidate_id=str(args.candidate_run_id),
        )
    )
    return 0


def _load_finished_report(target: str) -> tuple[dict | None, int]:
    path = Path(target)
    if path.is_file():
        return _read_report_file(path)
    import job_queue

    job_path = job_queue.QUEUE_DIR / f"{target}.json"
    if not job_path.is_file():
        print(f"No job or report found for {target}.", file=sys.stderr)
        return None, 2
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read {job_path}: {exc}", file=sys.stderr)
        return None, 1
    if not isinstance(job, dict):
        print("The job file is not a JSON object.", file=sys.stderr)
        return None, 1
    state = str(job.get("state") or "unknown")
    if state in {"queued", "running"}:
        print(f"Job {target} is {state}. The report is not ready.", file=sys.stderr)
        return None, 2
    report_path = job.get("report_path")
    file = Path(str(report_path or ""))
    if not report_path or not file.is_file():
        print(f"Report file is missing for {target}.", file=sys.stderr)
        if job.get("error"):
            print(str(job["error"]), file=sys.stderr)
        return None, 1 if state == "failed" else 2
    return _read_report_file(file)


def _read_report_file(path: Path) -> tuple[dict | None, int]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read {path}: {exc}", file=sys.stderr)
        return None, 1
    if not isinstance(payload, dict):
        print("The file is not a JSON object.", file=sys.stderr)
        return None, 1
    if "argv" in payload and "state" in payload:
        report_path = payload.get("report_path")
        file = Path(str(report_path or ""))
        if file.is_file() and file.resolve() != path.resolve():
            return _read_report_file(file)
        print("Report file is missing.", file=sys.stderr)
        return None, 2
    return payload, 0


def _optional_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _report_job(job: dict) -> int:
    state = str(job.get("state") or "unknown")
    job_id = job.get("id") or "(no id)"
    print(f"Job {job_id}")
    print(f"State: {state}")
    if state in {"queued", "running"}:
        print("The report is not ready.")
        return 2
    report_path = job.get("report_path")
    file = Path(str(report_path or ""))
    if not report_path or not file.is_file():
        print("Report file is missing.", file=sys.stderr)
        if job.get("error"):
            print(str(job["error"]), file=sys.stderr)
        return 1 if state == "failed" else 2
    try:
        report = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read the report: {exc}", file=sys.stderr)
        return 1
    if not isinstance(report, dict):
        print("The report is not a JSON object.", file=sys.stderr)
        return 1
    print(format_report(report, report_path=str(file)))
    if state == "failed":
        if job.get("error"):
            print(str(job["error"]), file=sys.stderr)
        return 1
    if state not in {"completed", "done"}:
        print(f"Job is {state}.", file=sys.stderr)
        return 2
    return 0


def _checked(path: Path):
    from application.project_config import load_project, validate_project

    try:
        document = load_project(path)
        check = validate_project(document, config_path=path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return None, 1
    for warning in check.warnings:
        print(f"Warning: {warning}")
    if check.errors:
        for error in check.errors:
            print(error, file=sys.stderr)
        return check, 1
    return check, 0


def _wait(job_id: str) -> dict:
    import job_queue

    deadline = time.monotonic() + job_queue.job_timeout_s() + 5.0
    seen = None
    current: dict = {"id": job_id, "state": "queued"}
    while True:
        job_queue.pump_once()
        file = job_queue.QUEUE_DIR / f"{job_id}.json"
        try:
            loaded = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Could not read job {job_id}: {exc}", file=sys.stderr)
            return current
        if isinstance(loaded, dict):
            current = loaded
        state = str(current.get("state") or "")
        marker = (state, current.get("progress_done"), current.get("progress_total"))
        if marker != seen:
            line = f"State: {state}"
            if state == "running":
                line += f" {int(current.get('progress_done') or 0)}/{int(current.get('progress_total') or 0)}"
            print(line)
            seen = marker
        if state in {"completed", "failed"}:
            return current
        if time.monotonic() > deadline:
            print("Timed out waiting for the job.", file=sys.stderr)
            return current
        time.sleep(0.25)


def _config_path(explicit: str | None) -> Path | None:
    from application.project_config import find_project

    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        return path
    return find_project(Path.cwd())


def _bind_queue(path: str | None) -> None:
    if not path:
        return
    import job_queue

    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    job_queue.QUEUE_DIR = folder
    parent = folder.parent
    job_queue.LOCK_PATH = parent / "jobs.lock"
    job_queue.LAST_COMPLETED_PATH = parent / "last_completed.json"
    job_queue.PID_PATH = parent / "runner.pid"


def _field(report: dict, *keys: str) -> str:
    for key in keys:
        if key in report:
            return str(report[key])
    episodes = report.get("episodes")
    if "n_episodes" in keys and isinstance(episodes, list):
        return str(len(episodes))
    return "not recorded"


def _classifications(report: dict) -> str:
    reasons = report.get("fail_reasons")
    if isinstance(reasons, dict):
        if not reasons:
            return "none"
        return ", ".join(f"{name} {count}" for name, count in reasons.items())
    episodes = report.get("episodes")
    if not isinstance(episodes, list):
        return "not recorded"
    from client_report import client_summary

    summary = client_summary([row for row in episodes if isinstance(row, dict)])
    counted = summary.get("reasons") or {}
    if not counted:
        return "none"
    return ", ".join(f"{name} {count}" for name, count in counted.items())


def _dump_yaml(document: dict) -> str:
    lines = [f"{key}: {_yaml_value(value)}" for key, value in document.items()]
    return "\n".join(lines) + "\n"


def _yaml_value(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_yaml_value(item) for item in value) + "]"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
