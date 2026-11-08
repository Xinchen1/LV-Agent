"""Personal Agent OS - daemon.

Long-running scheduler that fires automations on time. Designed to be
started by launchd (see :mod:`agent_project.agent_os.launchd`) but also
usable standalone::

    python -m agent_project.agent_os.daemon            # run forever
    python -m agent_project.agent_os.daemon --once     # fire due automations and exit
    python -m agent_project.agent_os.daemon --dry-run  # show what would fire
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from . import paths, state
from .automations import AutomationManager

_STOP = {"flag": False}


def _handle_signal(_signum, _frame):  # pragma: no cover - signal path
    _STOP["flag"] = True


def _build_agent():
    """Create a PersonalAgent for automation execution (lazy, failure tolerant)."""
    from ..config import load_config
    from ..personal_agent import PersonalAgent

    config = load_config()
    try:
        return PersonalAgent(config)
    except Exception:
        from ..agent import OpenMythosAgent
        return OpenMythosAgent(config)


def run_automation(automation, agent=None, dry_run: bool = False) -> Dict[str, Any]:
    """Execute one automation and record the outcome."""
    started = datetime.now()
    if dry_run:
        return {"id": automation.id, "name": automation.name, "dry_run": True,
                "prompt": automation.prompt}
    own_agent = agent is None
    agent = agent or _build_agent()
    try:
        result = agent.run(automation.prompt, fast=True)
        answer = ""
        if isinstance(result, dict):
            answer = str(result.get("final_answer") or result.get("content") or "")
        ok = bool(answer.strip()) or bool(isinstance(result, dict) and result.get("final_answer"))
    except Exception as exc:
        answer = f"[error] {exc}"
        ok = False
    finally:
        if own_agent:
            del agent
    manager = AutomationManager()
    manager.mark_run(automation.id, ok, answer)
    summary = answer.strip().splitlines()[0][:200] if answer.strip() else "(no output)"
    state.append_daily_log(
        f"自动化 `{automation.name}` 执行完成（{'成功' if ok else '失败'}）：{summary}",
        section="Automation",
    )
    state.state_set(f"automation:{automation.id}:last", {
        "at": started.isoformat(timespec="seconds"),
        "ok": ok,
        "summary": summary,
    })
    return {"id": automation.id, "name": automation.name, "ok": ok, "output": answer}


def tick(manager: Optional[AutomationManager] = None, agent=None,
         dry_run: bool = False) -> List[Dict[str, Any]]:
    """Run every automation that is due right now."""
    manager = manager or AutomationManager()
    due = manager.due(datetime.now())
    results: List[Dict[str, Any]] = []
    for automation in due:
        results.append(run_automation(automation, agent=agent, dry_run=dry_run))
    state.state_set("last_tick_at", datetime.now().isoformat(timespec="seconds"))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_project.agent_os.daemon")
    parser.add_argument("--interval", type=int, default=60,
                        help="seconds between ticks (default 60)")
    parser.add_argument("--once", action="store_true", help="run due automations and exit")
    parser.add_argument("--dry-run", action="store_true", help="do not execute prompts")
    parser.add_argument("--seed", action="store_true", help="install default automations")
    args = parser.parse_args(argv)

    paths.ensure_os_home()
    manager = AutomationManager()
    if args.seed:
        added = manager.seed_defaults()
        print(f"[os] seeded {len(added)} default automations")

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if args.once:
        results = tick(manager, dry_run=args.dry_run)
        for item in results:
            print(f"[os] {item.get('name')}: {item.get('summary') or item.get('output', '')[:120]}")
        if not results:
            print("[os] no automations due")
        return 0

    print(f"[os] daemon started (interval={args.interval}s, home={paths.os_home()})")
    agent = None
    while not _STOP["flag"]:
        try:
            results = tick(manager, agent=agent, dry_run=args.dry_run)
            for item in results:
                print(f"[os] ran {item.get('name')}")
        except Exception as exc:  # noqa: BLE001 - daemon must survive
            print(f"[os] tick error: {exc}", file=sys.stderr)
        for _ in range(max(1, args.interval)):
            if _STOP["flag"]:
                break
            time.sleep(1)
    print("[os] daemon stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
