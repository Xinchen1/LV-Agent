"""Personal Agent OS - user facing commands.

Every command is zero-LLM (rule driven) and file backed, so it stays fast
and predictable. Commands are reachable from every surface that talks to
the agent (terminal CLI, desktop pipe, IM bridges) through the personal
shortcut dispatcher.
"""

from __future__ import annotations

import shlex
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from . import agents as agent_defs
from . import automations as auto_mod
from . import kernel as kernel_mod
from . import paths, state

OS_COMMANDS = {
    "os": "status",
    "agents": "agents",
    "route": "route",
    "plan": "plan",
    "review": "review",
    "decide": "decide",
    "inbox": "inbox",
    "automations": "automations",
    "auto": "automations",
    "logs": "logs",
    "reflect": "reflect",
    "daemon": "daemon",
}


def _launchd():
    from . import launchd as launchd_mod

    return launchd_mod


def _kernel(agent=None) -> kernel_mod.OSKernel:
    kernel = getattr(agent, "os_kernel", None)
    if isinstance(kernel, kernel_mod.OSKernel):
        return kernel
    return kernel_mod.OSKernel()


def _tool(agent, name: str):
    getter = getattr(agent, "_tool", None)
    if callable(getter):
        try:
            return getter(name)
        except Exception:
            return None
    return None


def _call_tool(agent, name: str, **kwargs) -> str:
    tool = _tool(agent, name)
    if tool is None:
        return ""
    try:
        result = tool.execute(**kwargs)
    except TypeError:
        try:
            result = tool.execute(action=name, **kwargs)
        except Exception:
            return ""
    except Exception:
        return ""
    text = ""
    if isinstance(result, str):
        text = result
    elif isinstance(result, dict):
        text = str(result.get("output") or result.get("content") or result.get("result") or "")
    elif result is not None:
        text = str(result)
    return text.strip()


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def cmd_status(agent=None, rest: str = "") -> str:
    """OS dashboard: specialists, state, automations, daemon."""
    kernel = _kernel(agent)
    info = kernel.status()
    lines = ["╭─ LV OS · Personal Agent OS ─────────────────────────────╮"]
    lines.append(f"│ 时间 {info['now'][:16]}   状态目录 {info['home']}")
    specs = info.get("specialists") or []
    names = ", ".join(f"@{s['name']}" for s in specs) or "无"
    lines.append(f"│ 专员 {names}")
    tasks = info.get("open_tasks") or []
    inbox = info.get("open_inbox") or []
    lines.append(f"│ 待办 {len(tasks)} 项 · 收件箱 {len(inbox)} 项")
    manager = auto_mod.AutomationManager()
    autos = manager.list()
    enabled = sum(1 for a in autos if a.enabled)
    lines.append(f"│ 自动化 {enabled}/{len(autos)} 启用")
    dstate = _launchd().status()
    lines.append(f"│ 常驻守护 {'已加载' if dstate.get('loaded') else '未加载'}")
    if tasks:
        for t in tasks[:5]:
            lines.append(f"│   · {t.get('task', '')[:44]}")
    if inbox:
        for i in inbox[:3]:
            lines.append(f"│   ⌁ {i.get('item', '')[:44]}")
    lines.append("╰─ /plan /review /agents /auto /inbox /logs /daemon ─────╯")
    return "\n".join(lines)


def cmd_agents(agent=None, rest: str = "") -> str:
    kernel = _kernel(agent)
    specs = kernel.specialists
    if not specs:
        return "尚未登记任何专员（agent_project/agent_os/agents/*.md）。"
    lines = ["专员（路由表）:"]
    for spec in specs:
        triggers = "、".join(spec.triggers[:6]) or "-"
        lines.append(f"  {spec.display:<16} {spec.role or spec.focus}")
        lines.append(f"  {'':<16} 触发词: {triggers}")
    lines.append("")
    lines.append("用法: /route <你的任务> 查看会派给谁")
    return "\n".join(lines)


def cmd_route(agent=None, rest: str = "") -> str:
    task = (rest or "").strip()
    if not task:
        return "用法: /route <任务描述>"
    kernel = _kernel(agent)
    route = kernel.route(task, record=False)
    spec = route.specialist
    lines = [
        f"任务: {task}",
        f"派给: {spec.display}  置信度 {route.confidence:.2f}",
        f"依据: {route.reason}",
    ]
    if spec.focus:
        lines.append(f"关注: {spec.focus}")
    if spec.tools:
        lines.append(f"首选工具: {', '.join(spec.tools)}")
    return "\n".join(lines)


def cmd_plan(agent=None, rest: str = "") -> str:
    """Today's plan: calendar + tasks + reminders + OS state."""
    lines = [f"今日计划 · {date.today().isoformat()}"]
    calendar = _call_tool(agent, "calendar", action="list", limit=10)
    tasks = _call_tool(agent, "tasks", action="list", limit=10)
    reminders = _call_tool(agent, "reminders", action="list", limit=10)
    if calendar:
        lines += ["", "日程:", calendar]
    if tasks:
        lines += ["", "任务:", tasks]
    if reminders:
        lines += ["", "提醒:", reminders]
    os_tasks = state.list_tasks(status="open", limit=10)
    if os_tasks:
        lines += ["", "OS 待办:"]
        lines += [f"  · {t.get('task', '')}" for t in os_tasks]
    if len(lines) == 1:
        lines.append("(暂无日程与任务)")
    return "\n".join(lines)


def cmd_review(agent=None, rest: str = "") -> str:
    """Daily review: write a reflection into the OS state."""
    digest = state.digest(limit=10)
    done = state.list_tasks(status="done", limit=5)
    lines = [f"今日复盘 · {date.today().isoformat()}"]
    if digest:
        lines.append(f"状态: {digest}")
    if done:
        lines.append("已完成: " + ", ".join(t.get("task", "")[:24] for t in done))
    note = (rest or "").strip()
    if note:
        lines.append(f"备注: {note}")
    state.append_reflection(" | ".join(lines[1:]) or "复盘记录")
    state.append_daily_log("完成今日复盘", section="Review")
    state.state_set("last_review_at", datetime.now().isoformat(timespec="seconds"))
    lines.append("")
    lines.append("已写入 reflections 与今日日志。")
    return "\n".join(lines)


def cmd_decide(agent=None, rest: str = "") -> str:
    """Record a decision: /decide <topic> :: <chosen> :: pros,cons"""
    raw = (rest or "").strip()
    if not raw:
        return "用法: /decide <主题> :: <结论> :: 优点1,优点2 :: 缺点1,缺点2"
    parts = [p.strip() for p in raw.split("::")]
    topic = parts[0]
    chosen = parts[1] if len(parts) > 1 else ""
    pros = [p for p in (parts[2].split(",") if len(parts) > 2 else []) if p]
    cons = [p for p in (parts[3].split(",") if len(parts) > 3 else []) if p]
    path = state.log_decision(topic, chosen=chosen, pros=pros, cons=cons)
    return f"已记录决策: {topic}\n→ {path}"


def cmd_inbox(agent=None, rest: str = "") -> str:
    """Inbox: /inbox [add <item> | list | done <id>]"""
    raw = (rest or "").strip()
    if raw.lower().startswith("add "):
        item = raw[4:].strip()
        if not item:
            return "用法: /inbox add <内容>"
        record = state.inbox_push(item, source="command")
        return f"已加入收件箱 [{record['id']}]: {item}"
    if raw.lower().startswith("done "):
        item_id = raw[5:].strip()
        ok = state.inbox_resolve(item_id)
        return f"已标记完成: {item_id}" if ok else f"未找到条目: {item_id}"
    items = state.inbox_list(status="open", limit=20)
    if not items:
        return "收件箱是空的。"
    lines = ["收件箱:"]
    lines += [f"  [{i['id']}] {i.get('item', '')}" for i in items]
    return "\n".join(lines)


def cmd_automations(agent=None, rest: str = "") -> str:
    """Automations: list / add / toggle / remove / run / seed."""
    raw = (rest or "").strip()
    parts = shlex.split(raw) if raw else []
    manager = auto_mod.AutomationManager()
    action = (parts[0].lower() if parts else "list")

    if action == "add":
        if len(parts) < 4:
            return "用法: /automations add <名称> <cron> <提示词>"
        name, cron, prompt = parts[1], parts[2], " ".join(parts[3:])
        try:
            auto = manager.add(name, cron, prompt)
        except ValueError as exc:
            return f"cron 无效: {exc}"
        return f"已添加自动化 [{auto.id}] {auto.name} ({auto.cron})"
    if action in ("toggle", "enable", "disable"):
        if len(parts) < 2:
            return "用法: /automations toggle <id>"
        enabled = None
        if action == "enable":
            enabled = True
        elif action == "disable":
            enabled = False
        auto = manager.toggle(parts[1], enabled)
        if auto is None:
            return f"未找到自动化: {parts[1]}"
        return f"自动化 {auto.name} 已{'启用' if auto.enabled else '停用'}"
    if action == "remove":
        if len(parts) < 2:
            return "用法: /automations remove <id>"
        ok = manager.remove(parts[1])
        return f"已删除自动化: {parts[1]}" if ok else f"未找到自动化: {parts[1]}"
    if action == "run":
        if len(parts) < 2:
            return "用法: /automations run <id>"
        auto = manager.get(parts[1])
        if auto is None:
            return f"未找到自动化: {parts[1]}"
        from .daemon import run_automation
        result = run_automation(auto, agent=agent)
        summary = str(result.get("output", "")).strip().splitlines()
        head = summary[0][:160] if summary else "(无输出)"
        return f"已执行 {auto.name}: {head}"
    if action == "seed":
        added = manager.seed_defaults(force=True)
        return f"已写入 {len(added)} 条默认自动化。"

    rows = manager.schedule_view()
    if not rows:
        return "还没有自动化。用 /automations seed 安装默认套件。"
    lines = ["自动化:"]
    for row in rows:
        flag = "✓" if row.get("enabled") else "×"
        nxt = row.get("next_run") or "-"
        lines.append(f"  {flag} [{row['id']}] {row['name']}  cron={row['cron']}  下次={nxt[:16]}")
    lines.append("")
    lines.append("用法: /automations add|toggle|remove|run|seed")
    return "\n".join(lines)


def cmd_logs(agent=None, rest: str = "") -> str:
    """Show the tail of today's daily log."""
    try:
        count = int((rest or "20").strip() or 20)
    except Exception:
        count = 20
    text = state.read_daily_log(limit=max(1, min(count, 200)))
    return text or "今天还没有日志记录。"


def cmd_reflect(agent=None, rest: str = "") -> str:
    note = (rest or "").strip()
    if not note:
        note = "会话结束，记录一次复盘。"
    state.append_reflection(note)
    state.append_daily_log(note, section="Reflection")
    return "已写入今日反思。"


def cmd_daemon(agent=None, rest: str = "") -> str:
    """Manage the launchd daemon: install / uninstall / status."""
    action = (rest or "status").strip().lower().split()[0] if (rest or "").strip() else "status"
    if action == "install":
        info = _launchd().install()
        return (f"已安装 LaunchAgent: {info['plist']}\n"
                f"加载状态: {'成功' if info.get('loaded') else '失败'} {info.get('message', '')}")
    if action == "uninstall":
        info = _launchd().uninstall()
        return f"已卸载 LaunchAgent: {info['plist']} (removed={info.get('removed')})"
    info = _launchd().status()
    return (f"{info['label']}\nplist: {info['plist']} (存在={info['plist_exists']})\n"
            f"已加载: {info['loaded']} {info.get('message', '')}")


_HANDLERS = {
    "status": cmd_status,
    "agents": cmd_agents,
    "route": cmd_route,
    "plan": cmd_plan,
    "review": cmd_review,
    "decide": cmd_decide,
    "inbox": cmd_inbox,
    "automations": cmd_automations,
    "logs": cmd_logs,
    "reflect": cmd_reflect,
    "daemon": cmd_daemon,
}


def dispatch(command: str, rest: str = "", agent=None) -> Optional[str]:
    """Run an OS command. Returns ``None`` when the command is unknown."""
    key = (command or "").lower().lstrip("/")
    canon = key if key in _HANDLERS else OS_COMMANDS.get(key)
    if canon is None:
        return None
    handler = _HANDLERS.get(canon)
    if handler is None:
        return None
    paths.ensure_os_home()
    try:
        return handler(agent=agent, rest=rest or "")
    except Exception as exc:  # noqa: BLE001 - never crash the agent loop
        return f"命令 `{command}` 执行出错: {exc}"
