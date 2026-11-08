"""Personal Agent OS - macOS LaunchAgent integration.

The OS daemon keeps running even when the GUI is closed, so automations
are driven by launchd (the macOS equivalent of systemd timers / cron).

Install::

    python -m agent_project.agent_os.launchd install

Remove::

    python -m agent_project.agent_os.launchd uninstall
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

from . import paths

LABEL = "com.lvagent.osd"


def agents_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


def plist_path() -> Path:
    return agents_dir() / f"{LABEL}.plist"


def project_root() -> Path:
    """Repo / bundle root that contains the ``agent_project`` package."""
    return Path(__file__).resolve().parent.parent.parent


def render_plist(python: Optional[str] = None, interval_s: int = 60,
                 home: Optional[str] = None) -> Dict:
    """Build the LaunchAgent payload."""
    python = python or sys.executable
    root = project_root()
    os_home = home or str(paths.os_home())
    logs = paths.logs_dir()
    logs.mkdir(parents=True, exist_ok=True)
    args = [python, "-u", "-m", "agent_project.agent_os.daemon", "--interval", str(interval_s)]
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
        "PYTHONPATH": str(root),
        "LV_AGENT_OS_HOME": os_home,
        "HOME": str(Path.home()),
        "LANG": os.environ.get("LANG", "en_US.UTF-8"),
        "PYTHONUNBUFFERED": "1",
    }
    return {
        "Label": LABEL,
        "ProgramArguments": args,
        "WorkingDirectory": str(root),
        "EnvironmentVariables": env,
        "RunAtLoad": True,
        "KeepAlive": False,
        "StartInterval": int(interval_s),
        "StandardOutPath": str(logs / "daemon.out.log"),
        "StandardErrorPath": str(logs / "daemon.err.log"),
    }


def write_plist(python: Optional[str] = None, interval_s: int = 60) -> Path:
    payload = render_plist(python=python, interval_s=interval_s)
    target = plist_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        plistlib.dump(payload, fh)
    return target


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["launchctl", *args],
        capture_output=True, text=True, timeout=30, check=False,
    )


def install(python: Optional[str] = None, interval_s: int = 60,
            load: bool = True) -> Dict[str, object]:
    """Write and (optionally) load the LaunchAgent."""
    target = write_plist(python=python, interval_s=interval_s)
    result: Dict[str, object] = {"plist": str(target), "loaded": False, "message": ""}
    if load:
        _launchctl("unload", str(target))
        proc = _launchctl("load", "-w", str(target))
        result["loaded"] = proc.returncode == 0
        result["message"] = (proc.stdout or proc.stderr or "").strip()
    return result


def uninstall(remove_plist: bool = True) -> Dict[str, object]:
    target = plist_path()
    result: Dict[str, object] = {"plist": str(target), "removed": False, "message": ""}
    if target.exists():
        proc = _launchctl("unload", "-w", str(target))
        result["message"] = (proc.stdout or proc.stderr or "").strip()
        if remove_plist:
            try:
                target.unlink()
                result["removed"] = True
            except Exception as exc:
                result["message"] = str(exc)
    return result


def status() -> Dict[str, object]:
    target = plist_path()
    loaded = False
    message = ""
    proc = _launchctl("list", LABEL)
    if proc.returncode == 0:
        loaded = True
    else:
        message = (proc.stderr or proc.stdout or "").strip()
    return {
        "label": LABEL,
        "plist": str(target),
        "plist_exists": target.exists(),
        "loaded": loaded,
        "message": message,
    }


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    action = (argv[0] if argv else "status").lower()
    if action == "install":
        info = install()
        print(f"[os] plist written: {info['plist']}")
        print(f"[os] loaded: {info['loaded']} {info['message']}")
        return 0
    if action == "uninstall":
        info = uninstall()
        print(f"[os] plist removed: {info['removed']} ({info['plist']})")
        return 0
    info = status()
    print(f"[os] {info['label']} loaded={info['loaded']} plist={info['plist']}")
    if info.get("message"):
        print(f"[os] {info['message']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
