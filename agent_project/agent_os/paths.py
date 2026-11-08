"""Personal Agent OS - filesystem layout.

The OS keeps its state on disk (no external DB) so it survives app
updates, is inspectable, and can be versioned or backed up.

Layout under ``$LV_AGENT_OS_HOME`` (default ``~/.lv_agent/os``)::

    daily-logs/YYYY-MM-DD.md      append-only daily activity log
    decisions/YYYY-MM-DD-*.md     decision records (ADR style)
    reflections/YYYY-MM-DD.md     end-of-session reflections
    projects/<slug>.md            per-project context
    inbox/items.jsonl             triaged inbox items
    tasks.jsonl                   append-only task events
    automations.json              scheduled automation registry
    state.json                    key/value runtime state
    logs/                         daemon + launchd logs
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_OS_HOME = "LV_AGENT_OS_HOME"

_SUBDIRS = (
    "daily-logs",
    "decisions",
    "reflections",
    "projects",
    "inbox",
    "logs",
)


def os_home() -> Path:
    """Return the OS home directory (created on demand)."""
    override = os.environ.get(ENV_OS_HOME)
    if override:
        home = Path(override).expanduser()
    else:
        home = Path.home() / ".lv_agent" / "os"
    return home


def ensure_os_home() -> Path:
    """Create the OS directory tree and return its root."""
    home = os_home()
    home.mkdir(parents=True, exist_ok=True)
    for name in _SUBDIRS:
        (home / name).mkdir(parents=True, exist_ok=True)
    return home


def daily_log_path(day: str) -> Path:
    return ensure_os_home() / "daily-logs" / f"{day}.md"


def decisions_dir() -> Path:
    return ensure_os_home() / "decisions"


def reflections_path(day: str) -> Path:
    return ensure_os_home() / "reflections" / f"{day}.md"


def projects_dir() -> Path:
    return ensure_os_home() / "projects"


def inbox_file() -> Path:
    return ensure_os_home() / "inbox" / "items.jsonl"


def tasks_file() -> Path:
    return ensure_os_home() / "tasks.jsonl"


def automations_file() -> Path:
    return ensure_os_home() / "automations.json"


def state_file() -> Path:
    return ensure_os_home() / "state.json"


def routes_file() -> Path:
    return ensure_os_home() / "routes.jsonl"


def logs_dir() -> Path:
    return ensure_os_home() / "logs"
