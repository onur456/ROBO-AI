"""Optional Windows job-object memory cap for a simulation child.

The cap is off unless ROBO_JOB_MEMORY_BYTES is set. It is not a sandbox:
the child keeps this Windows account, the filesystem, and the network.
"""

from __future__ import annotations

import os
import sys


def memory_limit_bytes() -> int | None:
    raw = os.environ.get("ROBO_JOB_MEMORY_BYTES")
    if not raw:
        return None
    value = int(raw)
    if value <= 0:
        return None
    return value


def apply_memory_limit(pid: int, nbytes: int) -> str | None:
    """Put pid in a job object with a process memory cap.

    Returns an error string when the cap could not be applied.
    """
    if os.name != "nt":
        return "Memory limits are only applied on Windows."
    if int(pid) <= 0 or int(nbytes) <= 0:
        return "Memory limit needs a process id and a positive byte count."
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return f"CreateJobObjectW failed ({ctypes.get_last_error()})."
    # PROCESS_TERMINATE | PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION
    access = 0x0001 | 0x0100 | 0x1000
    process = kernel.OpenProcess(access, False, int(pid))
    if not process:
        kernel.CloseHandle(job)
        return f"OpenProcess failed ({ctypes.get_last_error()})."
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x00000100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = int(nbytes)
    assigned = kernel.AssignProcessToJobObject(job, process)
    configured = False
    if assigned:
        configured = bool(
            kernel.SetInformationJobObject(
                job,
                9,  # JobObjectExtendedLimitInformation
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
        )
    error = None
    if not assigned or not configured:
        error = f"The memory cap was not applied ({ctypes.get_last_error()})."
    kernel.CloseHandle(process)
    # The job handle must stay open or Windows drops the cap.
    if error:
        kernel.CloseHandle(job)
        return error
    sys.modules[__name__].__dict__.setdefault("_JOB_HANDLES", []).append(job)
    return None
