"""Personal Agent OS.

A file-backed operating layer on top of the LV Agent runtime:

* :mod:`agent_project.agent_os.kernel` routes tasks to specialist agents
* :mod:`agent_project.agent_os.state` keeps the durable OS state
* :mod:`agent_project.agent_os.automations` schedules recurring work
* :mod:`agent_project.agent_os.daemon` runs the schedule (launchd on macOS)
* :mod:`agent_project.agent_os.commands` exposes the user facing commands
"""

from __future__ import annotations

from .agents import Specialist, load_specialists, match_specialists
from .automations import Automation, AutomationManager, cron_matches, next_run, validate_cron
from .commands import OS_COMMANDS, dispatch
from .kernel import OSKernel, Route
from .paths import ensure_os_home, os_home

__all__ = [
    "Automation",
    "AutomationManager",
    "OSKernel",
    "OS_COMMANDS",
    "Route",
    "Specialist",
    "cron_matches",
    "dispatch",
    "ensure_os_home",
    "load_specialists",
    "match_specialists",
    "next_run",
    "os_home",
    "validate_cron",
]
