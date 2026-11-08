"""Personal Agent OS - command line entry point.

    python -m agent_project.agent_os.cli status
    python -m agent_project.agent_os.cli automations --json
    python -m agent_project.agent_os.cli run plan
    python -m agent_project.agent_os.cli tick --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from . import automations as auto_mod
from . import commands, kernel as kernel_mod, launchd as launchd_mod, paths, state


def _cmd_status(args) -> int:
    kernel = kernel_mod.OSKernel()
    info = kernel.status()
    info["automations"] = auto_mod.AutomationManager().schedule_view()
    info["daemon"] = launchd_mod.status()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2, default=str))
    else:
        print(commands.cmd_status())
    return 0


def _cmd_agents(args) -> int:
    if args.json:
        print(json.dumps([s.to_dict() for s in kernel_mod.OSKernel().specialists],
                         ensure_ascii=False, indent=2))
    else:
        print(commands.cmd_agents())
    return 0


def _cmd_route(args) -> int:
    task = " ".join(args.task)
    route = kernel_mod.OSKernel().route(task, record=False)
    if args.json:
        print(json.dumps(route.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(commands.cmd_route(rest=task))
    return 0


def _cmd_automations(args) -> int:
    manager = auto_mod.AutomationManager()
    action = args.action
    if action == "seed":
        added = manager.seed_defaults(force=True)
        print(json.dumps({"seeded": [a.to_dict() for a in added]}, ensure_ascii=False, indent=2))
        return 0
    if action == "add":
        auto = manager.add(args.name, args.cron, " ".join(args.prompt or []))
        print(json.dumps(auto.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if action == "toggle":
        auto = manager.toggle(args.id, None if args.enabled is None else args.enabled)
        print(json.dumps(auto.to_dict() if auto else {"error": "not found"},
                         ensure_ascii=False, indent=2))
        return 0 if auto else 1
    if action == "remove":
        ok = manager.remove(args.id)
        print(json.dumps({"removed": ok}, ensure_ascii=False, indent=2))
        return 0 if ok else 1
    if action == "run":
        auto = manager.get(args.id)
        if auto is None:
            print(json.dumps({"error": "not found"}, ensure_ascii=False, indent=2))
            return 1
        from .daemon import run_automation
        result = run_automation(auto)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    rows = manager.schedule_view()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, default=str))
    else:
        print(commands.cmd_automations(rest=""))
    return 0


def _cmd_run(args) -> int:
    name = args.name
    rest = " ".join(args.rest or [])
    output = commands.dispatch(name, rest)
    if output is None:
        print(f"unknown os command: {name}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"command": name, "output": output}, ensure_ascii=False, indent=2))
    else:
        print(output)
    return 0


def _cmd_tick(args) -> int:
    from .daemon import tick
    results = tick(dry_run=args.dry_run)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
    else:
        if not results:
            print("no automations due")
        for item in results:
            print(f"- {item.get('name')}: {item.get('summary') or item.get('output', '')[:120]}")
    return 0


def _cmd_daemon(args) -> int:
    action = (args.action or "status").lower()
    if action == "install":
        print(json.dumps(launchd_mod.install(), ensure_ascii=False, indent=2, default=str))
        return 0
    if action == "uninstall":
        print(json.dumps(launchd_mod.uninstall(), ensure_ascii=False, indent=2, default=str))
        return 0
    print(json.dumps(launchd_mod.status(), ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_log(args) -> int:
    print(state.read_daily_log(limit=args.lines))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent_project.agent_os.cli")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="machine readable output")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", parents=[common], help="OS dashboard").set_defaults(func=_cmd_status)
    sub.add_parser("agents", parents=[common], help="list specialists").set_defaults(func=_cmd_agents)

    p_route = sub.add_parser("route", parents=[common], help="preview routing for a task")
    p_route.add_argument("task", nargs="+")
    p_route.set_defaults(func=_cmd_route)

    p_auto = sub.add_parser("automations", parents=[common], help="automation registry")
    p_auto.add_argument("action", nargs="?", default="list",
                        choices=["list", "seed", "add", "toggle", "remove", "run"])
    p_auto.add_argument("--name", default="")
    p_auto.add_argument("--cron", default="")
    p_auto.add_argument("--id", default="")
    p_auto.add_argument("--enabled", dest="enabled", action="store_true", default=None)
    p_auto.add_argument("--disabled", dest="enabled", action="store_false")
    p_auto.add_argument("--prompt", nargs="*", default=[])
    p_auto.set_defaults(func=_cmd_automations)

    p_run = sub.add_parser("run", parents=[common], help="run an OS command")
    p_run.add_argument("name")
    p_run.add_argument("rest", nargs="*")
    p_run.set_defaults(func=_cmd_run)

    p_tick = sub.add_parser("tick", parents=[common], help="fire due automations")
    p_tick.add_argument("--dry-run", action="store_true")
    p_tick.set_defaults(func=_cmd_tick)

    p_daemon = sub.add_parser("daemon", parents=[common], help="launchd daemon control")
    p_daemon.add_argument("action", nargs="?", default="status",
                          choices=["status", "install", "uninstall"])
    p_daemon.set_defaults(func=_cmd_daemon)

    p_log = sub.add_parser("log", parents=[common], help="today's daily log")
    p_log.add_argument("--lines", type=int, default=40)
    p_log.set_defaults(func=_cmd_log)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths.ensure_os_home()
    if not getattr(args, "func", None):
        args = parser.parse_args((argv or []) + ["status"])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
