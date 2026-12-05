"""One-machine job queue. The cap counts MuJoCo workers, not job cards."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUEUE_DIR = ROOT / "queue" / "jobs"
LOCK_PATH = ROOT / "queue" / "jobs.lock"
PID_PATH = ROOT / "queue" / "runner.pid"
LAST_COMPLETED_PATH = ROOT / "queue" / "last_completed.json"
CHUNK_SIZE = 10

_PROCS: dict[str, subprocess.Popen[str]] = {}
_LOGS: dict[str, object] = {}
_RUNNER: subprocess.Popen[str] | None = None


def worker_cap() -> int:
    raw = os.environ.get("ROBO_MAX_MUJOCO_WORKERS")
    if raw:
        return max(1, int(raw))
    return max(1, os.cpu_count() or 1)


def workers_wanted(episodes: int, chunk_size: int = CHUNK_SIZE, cpu: int | None = None) -> int:
    """How many pool processes one batch would open if it had the machine to itself."""
    limit = worker_cap() if cpu is None else max(1, int(cpu))
    chunks = max(1, (int(episodes) + int(chunk_size) - 1) // int(chunk_size))
    return max(1, min(chunks, limit))


def assign_workers(wanted: int, in_use: int, cap: int) -> int:
    """Workers this job may take without pushing the machine over the cap."""
    free = int(cap) - int(in_use)
    if free <= 0 or int(wanted) <= 0:
        return 0
    return min(int(wanted), free)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def pid_alive(pid: int | None) -> bool:
    if not pid or int(pid) <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        kernel.CloseHandle(handle)
        return True
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


@contextmanager
def queue_lock():
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = open(LOCK_PATH, "a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


def _job_path(job_id: str) -> Path:
    return QUEUE_DIR / f"{job_id}.json"


def save_job(job: dict) -> None:
    path = _job_path(str(job["id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(job, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def list_jobs() -> list[dict]:
    if not QUEUE_DIR.is_dir():
        return []
    jobs: list[dict] = []
    for path in QUEUE_DIR.glob("*.json"):
        try:
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    jobs.sort(key=lambda job: str(job.get("created_at") or ""))
    return jobs


def remember_completed_job(job: dict) -> None:
    """Disk record of the last finished job. A page refresh reads this, not session state."""
    payload = {
        "id": str(job.get("id") or ""),
        "report_path": str(job.get("report_path") or ""),
        "finished_at": job.get("finished_at"),
        "label": job.get("label"),
    }
    LAST_COMPLETED_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = LAST_COMPLETED_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, LAST_COMPLETED_PATH)


def _report_file_ready(path: str | None) -> bool:
    if not path:
        return False
    file = Path(path)
    return file.is_file() and file.stat().st_size > 0


def latest_completed_job() -> dict | None:
    """Newest completed job.

    A missing report stays an error. An older file is not returned in its place.
    """
    if LAST_COMPLETED_PATH.is_file():
        try:
            record = json.loads(LAST_COMPLETED_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "id": None,
                "report_path": str(LAST_COMPLETED_PATH),
                "finished_at": None,
                "label": None,
                "load_error": f"Could not read the last-job record: {exc}",
            }
        if not isinstance(record, dict):
            return {
                "id": None,
                "report_path": str(LAST_COMPLETED_PATH),
                "finished_at": None,
                "label": None,
                "load_error": "The last-job record is not a JSON object.",
            }
        record.setdefault("id", None)
        record.setdefault("finished_at", None)
        record.setdefault("label", None)
        if _report_file_ready(record.get("report_path")):
            record["load_error"] = None
            return record
        record["load_error"] = f"Report file is missing: {record.get('report_path')}"
        return record
    done = [job for job in list_jobs() if job.get("state") in {"completed", "done"}]
    if not done:
        return None
    newest = max(done, key=lambda job: str(job.get("finished_at") or job.get("created_at") or ""))
    record = {
        "id": newest.get("id"),
        "report_path": newest.get("report_path"),
        "finished_at": newest.get("finished_at"),
        "label": newest.get("label"),
    }
    if _report_file_ready(record.get("report_path")):
        record["load_error"] = None
        return record
    record["load_error"] = f"Report file is missing: {record.get('report_path')}"
    return record


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


def job_dir(job_id: str) -> Path:
    return QUEUE_DIR / job_id


def enqueue_record(job: dict, *, start_runner: bool = True) -> dict:
    with queue_lock():
        save_job(job)
    if start_runner:
        ensure_runner()
    return job


def runner_alive() -> bool:
    if not PID_PATH.is_file():
        return False
    try:
        pid = int(PID_PATH.read_text(encoding="utf-8").strip() or "0")
    except ValueError:
        return False
    return pid_alive(pid)


def apply_runner_env() -> None:
    """Point this process at the queue paths published by the parent runner."""
    global QUEUE_DIR, LOCK_PATH, PID_PATH, LAST_COMPLETED_PATH
    if os.environ.get("ROBO_QUEUE_DIR"):
        QUEUE_DIR = Path(os.environ["ROBO_QUEUE_DIR"])
    if os.environ.get("ROBO_LOCK_PATH"):
        LOCK_PATH = Path(os.environ["ROBO_LOCK_PATH"])
    if os.environ.get("ROBO_PID_PATH"):
        PID_PATH = Path(os.environ["ROBO_PID_PATH"])
    if os.environ.get("ROBO_LAST_COMPLETED"):
        LAST_COMPLETED_PATH = Path(os.environ["ROBO_LAST_COMPLETED"])


def runner_log_path() -> Path:
    return PID_PATH.parent / "runner.log"


def _retire_runner_handle() -> None:
    """Record the exit of a runner this process started, once that process is gone."""
    global _RUNNER
    if _RUNNER is None:
        return
    _RUNNER.poll()
    if _RUNNER.returncode is not None or not runner_alive():
        _RUNNER = None


def ensure_runner() -> None:
    if runner_alive():
        return
    _retire_runner_handle()
    PID_PATH.parent.mkdir(parents=True, exist_ok=True)
    if PID_PATH.is_file():
        PID_PATH.unlink(missing_ok=True)
    log_path = runner_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ROBO_QUEUE_DIR"] = str(QUEUE_DIR)
    env["ROBO_LOCK_PATH"] = str(LOCK_PATH)
    env["ROBO_PID_PATH"] = str(PID_PATH)
    env["ROBO_LAST_COMPLETED"] = str(LAST_COMPLETED_PATH)
    flags = 0
    if os.name == "nt":
        flags = 0x08000000 | 0x00000200
    log_handle = open(log_path, "a", encoding="utf-8")
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "job_queue"],
            cwd=ROOT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=flags,
        )
        PID_PATH.write_text(str(process.pid), encoding="utf-8")
        global _RUNNER
        _RUNNER = process
    finally:
        log_handle.close()


def _read_progress(path: str | None) -> tuple[int, int] | None:
    if not path:
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return int(payload.get("done") or 0), int(payload.get("total") or 0)


def _log_tail(path: str | None, limit: int = 40) -> str:
    if not path or not Path(path).is_file():
        return ""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-limit:])


def _refresh_progress(job: dict) -> None:
    reading = _read_progress(job.get("progress_path"))
    if reading is None:
        return
    done, total = reading
    job["progress_done"] = done
    if total > 0:
        job["progress_total"] = total


def _result_summary(report: Path) -> dict:
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"load_error": f"Could not read the report: {exc}"}
    if not isinstance(payload, dict):
        return {"load_error": "The report is not a JSON object."}
    version = payload.get("controller_version")
    if not isinstance(version, str) or not version.strip():
        version = "unknown"
    return {
        "n_episodes": payload.get("n_episodes"),
        "n_success": payload.get("n_success"),
        "n_task_only": payload.get("n_task_only"),
        "n_safety_only": payload.get("n_safety_only"),
        "n_both": payload.get("n_both"),
        "seed": payload.get("seed"),
        "controller": payload.get("controller"),
        "controller_version": version,
        "simulator": payload.get("simulator"),
        "robot_model": payload.get("robot_model"),
    }


def job_timeout_s() -> float:
    raw = os.environ.get("ROBO_JOB_TIMEOUT_S")
    if not raw:
        return 1800.0
    return max(1.0, float(raw))


def _age_seconds(job: dict) -> float | None:
    raw = job.get("started_at")
    if not raw:
        return None
    try:
        started = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - started).total_seconds()


def _close_log(job_id: str) -> None:
    handle = _LOGS.pop(str(job_id), None)
    if handle is None:
        return
    try:
        handle.flush()
    except OSError:
        pass
    try:
        handle.close()
    except OSError:
        pass


def _log_replaceable(path: Path) -> bool:
    """True when this process can rename the log. A held Windows handle cannot."""
    probe = path.with_name(f".{path.name}.{os.getpid()}.release")
    try:
        os.replace(path, probe)
    except OSError:
        return False
    try:
        os.replace(probe, path)
    except OSError:
        try:
            if probe.is_file():
                os.replace(probe, path)
        except OSError:
            return False
        return False
    return True


def _wait_for_log_release(path: str | None) -> None:
    """After a Windows kill, wait until worker handles no longer pin the log."""
    if os.name != "nt" or not path:
        return
    target = Path(path)
    deadline = time.monotonic() + 2.0
    while target.is_file():
        if _log_replaceable(target):
            return
        if time.monotonic() >= deadline:
            return
        time.sleep(0.05)


def _kill_job(job: dict) -> None:
    """Stop this job. On Windows also stop the workers that inherited its log."""
    process = _PROCS.get(str(job["id"]))
    pid = int(process.pid) if process is not None else None
    if pid is None and job.get("pid"):
        pid = int(job["pid"])
    own_process = pid is not None and pid != os.getpid()
    if own_process and os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            if process is not None and process.poll() is None:
                process.kill()
    elif process is not None and process.poll() is None:
        process.kill()
    elif own_process:
        try:
            os.kill(int(pid), 9)
        except OSError:
            pass
    if process is not None:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _finish(job: dict, code: int | None) -> None:
    report = Path(str(job.get("report_path") or ""))
    report_ready = report.is_file() and report.stat().st_size > 0
    succeeded = report_ready and (code in (None, 0))
    job["workers_assigned"] = 0
    job["finished_at"] = _now()
    if succeeded:
        job["state"] = "completed"
        job["progress_done"] = int(job.get("progress_total") or job.get("episodes") or 0)
        job["error"] = None
        job["result"] = _result_summary(report)
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if isinstance(payload, dict):
            from replay import build_manifest, compare_reports

            job["manifest"] = build_manifest(job, payload)
            source = (job.get("config") or {}).get("replay_report")
            if source:
                job["replay"] = compare_reports(str(source), str(report))
                job["replay"]["source_job_id"] = (job.get("config") or {}).get("replay_of")
        remember_completed_job(job)
        return
    job["state"] = "failed"
    job["result"] = None
    tail = _log_tail(job.get("log_path"))
    job["error"] = tail or f"The simulation exited with code {code} and did not write a report."


def _launch(job: dict, grant: int) -> None:
    from controller_policy import queue_controller_allowed

    allowed, reason = queue_controller_allowed(list(job.get("argv") or []))
    if not allowed:
        raise ValueError(reason)
    argv = list(job["argv"]) + [
        "--max-workers",
        str(int(grant)),
        "--progress",
        str(job["progress_path"]),
    ]
    log_path = Path(str(job["log_path"]))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, "w", encoding="utf-8")
    process = subprocess.Popen(
        argv,
        cwd=ROOT,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    from process_limits import apply_memory_limit, memory_limit_bytes

    cap_bytes = memory_limit_bytes()
    if cap_bytes is not None:
        limit_error = apply_memory_limit(int(process.pid), cap_bytes)
        if limit_error:
            job["limit_error"] = limit_error
    _PROCS[str(job["id"])] = process
    _LOGS[str(job["id"])] = log_handle
    job["state"] = "running"
    job["pid"] = int(process.pid)
    job["workers_assigned"] = int(grant)
    job["started_at"] = _now()


def pump_once() -> None:
    """Start queued jobs that fit under the worker cap and close finished ones."""
    with queue_lock():
        jobs = list_jobs()
        for job in jobs:
            if job.get("state") != "running":
                continue
            _refresh_progress(job)
            process = _PROCS.get(str(job["id"]))
            if process is not None:
                code = process.poll()
                alive = code is None
            else:
                code = None
                alive = pid_alive(job.get("pid"))
            if alive:
                age = _age_seconds(job)
                if age is not None and age > job_timeout_s():
                    _kill_job(job)
                    _PROCS.pop(str(job["id"]), None)
                    _close_log(str(job["id"]))
                    _wait_for_log_release(job.get("log_path"))
                    _finish(job, 1)
                    job["error"] = (
                        f"Stopped after {job_timeout_s():.0f}s. "
                        "Set ROBO_JOB_TIMEOUT_S to change the limit."
                    )
                    save_job(job)
                    continue
                save_job(job)
                continue
            _finish(job, code)
            _PROCS.pop(str(job["id"]), None)
            _close_log(str(job["id"]))
            save_job(job)
        in_use = sum(int(job.get("workers_assigned") or 0) for job in jobs if job.get("state") == "running")
        cap = worker_cap()
        queued = [job for job in jobs if job.get("state") == "queued"]
        for job in queued:
            grant = assign_workers(int(job.get("workers_wanted") or 0), in_use, cap)
            if grant <= 0:
                continue
            try:
                _launch(job, grant)
            except OSError as exc:
                job["state"] = "failed"
                job["workers_assigned"] = 0
                job["error"] = f"The simulation did not start: {exc}"
                job["finished_at"] = _now()
            else:
                in_use += grant
            save_job(job)


def serve() -> None:
    apply_runner_env()
    PID_PATH.parent.mkdir(parents=True, exist_ok=True)
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
    while True:
        pump_once()
        time.sleep(0.4)


def blank_job(
    *,
    job_id: str,
    episodes: int,
    argv: list[str],
    report_path: Path,
    progress_path: Path,
    log_path: Path,
    label: str,
    config: dict | None = None,
) -> dict:
    return {
        "id": job_id,
        "state": "queued",
        "created_at": _now(),
        "label": label,
        "episodes": int(episodes),
        "workers_wanted": workers_wanted(episodes),
        "workers_assigned": 0,
        "progress_done": 0,
        "progress_total": int(episodes),
        "report_path": str(report_path),
        "progress_path": str(progress_path),
        "log_path": str(log_path),
        "argv": argv,
        "config": dict(config or {}),
        "result": None,
        "error": None,
        "pid": None,
    }


if __name__ == "__main__":
    serve()
