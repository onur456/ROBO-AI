"""Which controller specs the queue is allowed to run.

An uploaded Python file is imported by the simulation process. That process
can read the host filesystem and environment, open sockets, start programs,
and see other job folders. This machine has no separate user, chroot, or
container for that code, so untrusted files are refused.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILT_IN = ("pd", "stance_shift", "walk", "reach")
BLOCKED_REASON = (
    "This controller was not executed. An uploaded Python file is imported by "
    "the simulation process. That process can read files and environment "
    "variables on this machine, open the network, start programs, and reach "
    "other job folders. There is no filesystem jail or separate account. "
    "Only the built-in controllers pd, stance_shift, walk, and reach may run."
)


def _shipped_file(path: Path) -> bool:
    try:
        relative = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False
    if relative.as_posix() == "controllers.py":
        return True
    return bool(relative.parts) and relative.parts[0] == "controllers" and path.suffix.lower() == ".py"


def controller_is_trusted(spec: str) -> tuple[bool, str]:
    """True only for a built-in name or a controller file shipped in this repo."""
    text = str(spec or "").strip()
    if text in BUILT_IN:
        return True, "built-in controller"
    location = text.split(":", 1)[0]
    path = Path(location)
    if path.suffix.lower() == ".py" and _shipped_file(path):
        return True, "shipped controller file"
    if ":" in text and path.suffix.lower() != ".py":
        return False, BLOCKED_REASON
    return False, BLOCKED_REASON


def controller_from_argv(argv: list[str]) -> str | None:
    if "--controller" not in argv:
        return None
    index = argv.index("--controller")
    if index + 1 >= len(argv):
        return None
    return argv[index + 1]


def queue_controller_allowed(argv: list[str]) -> tuple[bool, str]:
    """Fake queue scripts have no --controller flag and are left alone."""
    spec = controller_from_argv(argv)
    if spec is None:
        return True, ""
    return controller_is_trusted(spec)
