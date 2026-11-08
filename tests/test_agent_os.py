"""Personal Agent OS 回归: 路由内核 / 文件状态 / 自动化 / launchd / 命令接线."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_project.agent_os import commands as os_commands
from agent_project.agent_os import paths as os_paths
from agent_project.agent_os import state as os_state
from agent_project.agent_os.agents import load_specialists, match_specialists
from agent_project.agent_os.automations import (
    AutomationManager,
    cron_matches,
    next_run,
    validate_cron,
)
from agent_project.agent_os.kernel import OSKernel
from agent_project.agent_os.launchd import LABEL, render_plist


@pytest.fixture(autouse=True)
def isolated_os_home(tmp_path, monkeypatch):
    home = tmp_path / "os"
    monkeypatch.setenv(os_paths.ENV_OS_HOME, str(home))
    monkeypatch.setenv("LV_AGENT_ASSISTANT_DATA_DIR", str(tmp_path / "assistant"))
    os_paths.ensure_os_home()
    yield home


# ---------------------------------------------------------------------------
# 专员登记表
# ---------------------------------------------------------------------------

def test_specialists_load_from_markdown():
    specs = load_specialists()
    assert specs, "至少要有一个专员定义"
    names = {s.name for s in specs}
    assert {"researcher", "planner", "engineer", "steward"} <= names


def test_specialists_sorted_by_priority():
    specs = load_specialists()
    priorities = [s.priority for s in specs]
    assert priorities == sorted(priorities, reverse=True)


def test_match_specialists_by_trigger():
    specs = load_specialists()
    scored = match_specialists("帮我做一份行业对比报告", specs)
    assert scored
    assert scored[0]["specialist"].name == "researcher"


def test_match_specialists_empty_when_no_trigger():
    specs = load_specialists()
    assert match_specialists("zzzz qqqq", specs) == []


# ---------------------------------------------------------------------------
# 内核路由
# ---------------------------------------------------------------------------

def test_kernel_routes_to_specialist():
    kernel = OSKernel()
    route = kernel.route("写一个爬虫脚本")
    assert route.name in {"engineer", "operator"}
    assert 0 < route.confidence <= 0.95


def test_kernel_falls_back_to_generalist():
    kernel = OSKernel()
    route = kernel.route("zzzz qqqq")
    assert route.name == "general"
    assert route.confidence < 0.5


def test_kernel_overlay_contains_specialist_and_state():
    kernel = OSKernel()
    os_state.record_task_event("买咖啡豆", status="open")
    overlay = kernel.overlay("查一下最新的 AI 新闻")
    assert "[OS Kernel]" in overlay
    assert "Active specialist" in overlay
    assert "买咖啡豆" in overlay


def test_kernel_route_is_journalled():
    kernel = OSKernel()
    kernel.route("研究一下向量数据库")
    assert os_paths.routes_file().exists()


# ---------------------------------------------------------------------------
# 文件状态层
# ---------------------------------------------------------------------------

def test_daily_log_append_and_read():
    os_state.append_daily_log("测试条目", section="Test")
    text = os_state.read_daily_log()
    assert "测试条目" in text
    assert "Test" in text


def test_decision_logged_to_markdown():
    path = os_state.log_decision("选择向量库", chosen="sqlite-vec", pros=["轻量"], cons=["生态弱"])
    text = path.read_text(encoding="utf-8")
    assert "选择向量库" in text
    assert "sqlite-vec" in text
    assert "生态弱" in text
    assert os_state.list_decisions()


def test_inbox_push_and_resolve():
    record = os_state.inbox_push("买咖啡豆", source="test")
    assert os_state.inbox_list(status="open")
    assert os_state.inbox_resolve(record["id"]) is True
    assert not os_state.inbox_list(status="open")
    assert os_state.inbox_resolve("nope") is False


def test_task_events_are_append_only_latest_wins():
    task_id = os_state.record_task_event("写周报", status="open")["id"]
    os_state.record_task_event("写周报", status="done", task_id=task_id)
    open_tasks = os_state.list_tasks(status="open")
    done_tasks = os_state.list_tasks(status="done")
    assert not any(t["task"] == "写周报" for t in open_tasks)
    assert any(t["task"] == "写周报" for t in done_tasks)


def test_state_set_get_roundtrip():
    os_state.state_set("focus", 25)
    assert os_state.state_get("focus") == 25
    assert os_state.state_get("missing", "fallback") == "fallback"


# ---------------------------------------------------------------------------
# 自动化 (cron)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("expr", ["30 7 * * *", "0 9 * * 1", "*/15 * * * *", "0 0 1 1 *"])
def test_validate_cron_accepts(expr):
    assert validate_cron(expr)["valid"] is True


@pytest.mark.parametrize("expr", ["", "30 7 * *", "99 7 * * *", "a b c d e"])
def test_validate_cron_rejects(expr):
    assert validate_cron(expr)["valid"] is False


def test_cron_matches_daily():
    when = datetime(2026, 11, 7, 7, 30)
    assert cron_matches("30 7 * * *", when) is True
    assert cron_matches("31 7 * * *", when) is False


def test_cron_matches_weekday():
    # 2026-11-09 是周一
    monday = datetime(2026, 11, 9, 9, 0)
    assert cron_matches("0 9 * * 1", monday) is True
    assert cron_matches("0 9 * * 2", monday) is False


def test_next_run_is_in_future():
    when = datetime(2026, 11, 7, 7, 30)
    nxt = next_run("30 7 * * *", when)
    assert nxt is not None
    assert nxt > when


def test_automation_manager_add_toggle_remove():
    manager = AutomationManager()
    auto = manager.add("测试自动化", "0 8 * * *", "做点什么")
    assert manager.get(auto.id) is not None
    toggled = manager.toggle(auto.id, False)
    assert toggled.enabled is False
    assert manager.remove(auto.id) is True
    assert manager.get(auto.id) is None


def test_automation_manager_rejects_bad_cron():
    manager = AutomationManager()
    with pytest.raises(ValueError):
        manager.add("坏 cron", "not-a-cron", "x")


def test_seed_defaults_is_idempotent():
    manager = AutomationManager()
    first = manager.seed_defaults()
    second = manager.seed_defaults()
    assert len(first) == 4
    assert second == []
    assert len(manager.list()) == 4


def test_due_skips_already_run_this_minute():
    manager = AutomationManager()
    auto = manager.add("每分钟", "* * * * *", "tick")
    when = datetime.now()
    assert any(a.id == auto.id for a in manager.due(when))
    manager.mark_run(auto.id, True, "ok")
    assert not any(a.id == auto.id for a in manager.due(when))


# ---------------------------------------------------------------------------
# launchd 集成
# ---------------------------------------------------------------------------

def test_render_plist_is_valid():
    payload = render_plist(python="/usr/bin/python3", interval_s=60)
    assert payload["Label"] == LABEL
    assert payload["StartInterval"] == 60
    assert "agent_project.agent_os.daemon" in payload["ProgramArguments"]
    assert payload["EnvironmentVariables"]["LV_AGENT_OS_HOME"]


# ---------------------------------------------------------------------------
# 命令层
# ---------------------------------------------------------------------------

def test_dispatch_unknown_returns_none():
    assert os_commands.dispatch("definitely-not-a-command") is None


def test_dispatch_status_renders():
    out = os_commands.dispatch("os")
    assert out and "LV OS" in out


def test_dispatch_agents_lists_specialists():
    out = os_commands.dispatch("agents")
    assert "@researcher" in out


def test_dispatch_route_requires_task():
    assert "用法" in os_commands.dispatch("route", "")


def test_dispatch_inbox_add_and_list():
    os_commands.dispatch("inbox", "add 买牛奶")
    out = os_commands.dispatch("inbox", "")
    assert "买牛奶" in out


def test_dispatch_decide_writes_record():
    out = os_commands.dispatch("decide", "选题方向 :: 做 OS :: 快,稳 :: 累")
    assert "已记录决策" in out
    assert os_state.list_decisions()


def test_dispatch_review_writes_reflection():
    out = os_commands.dispatch("review", "今天完成了 OS 内核")
    assert "复盘" in out
    assert os_state.read_daily_log()


# ---------------------------------------------------------------------------
# Agent 接线
# ---------------------------------------------------------------------------

def test_personal_agent_exposes_os_commands(monkeypatch):
    from agent_project.agent import OpenMythosAgent
    from agent_project.personal_agent import PersonalAgent, _parse_shortcut

    monkeypatch.setattr(OpenMythosAgent, "_load_model_backend", lambda self: None)
    assert _parse_shortcut("/os")[0] == "os"
    assert _parse_shortcut("/agents")[0] == "agents"
    assert _parse_shortcut("/auto")[0] == "automations"
    assert _parse_shortcut("/daemon")[0] == "daemon"

    from agent_project.config import AgentConfig
    agent = PersonalAgent(AgentConfig())
    overlay = agent._os_prompt_overlay("帮我对比一下竞品")
    assert "[OS Kernel]" in overlay


def test_base_agent_has_no_os_overlay(monkeypatch):
    from agent_project.agent import OpenMythosAgent
    from agent_project.config import AgentConfig

    monkeypatch.setattr(OpenMythosAgent, "_load_model_backend", lambda self: None)
    agent = OpenMythosAgent(AgentConfig())
    assert agent._os_prompt_overlay("任意任务") == ""


def test_cli_status_json(monkeypatch, capsys):
    from agent_project.agent_os import cli

    monkeypatch.setattr(sys, "argv", ["cli", "status", "--json"])
    assert cli.main(["status", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "specialists" in payload
    assert "automations" in payload
