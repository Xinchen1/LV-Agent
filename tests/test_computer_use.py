"""computer_use 工具回归测试（注入假 playwright 模块, 不真开浏览器）。"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_project.tools.computer_use_tool import ComputerUseTool, _SESSIONS


def _install_fake_playwright():
    """往 sys.modules 注入假 playwright.sync_api, 返回 (pw, browser, page) mock 链。"""
    page = MagicMock()
    page.evaluate.return_value = {
        "title": "Example",
        "url": "https://example.com",
        "elements": ['[e1] link "Home"', '[e2] input[text] "Search"'],
        "total": 2,
    }
    browser = MagicMock()
    browser.new_page.return_value = page
    pw = MagicMock()
    pw.chromium.launch.return_value = browser
    sync = MagicMock()
    sync.return_value = pw  # sync_playwright() -> pw, 再 .start()
    pw.start.return_value = pw
    mod_pw = types.ModuleType("playwright")
    mod_sync = types.ModuleType("playwright.sync_api")
    mod_sync.sync_playwright = sync
    mod_pw.sync_api = mod_sync
    sys.modules["playwright"] = mod_pw
    sys.modules["playwright.sync_api"] = mod_sync
    return pw, browser, page


def _fake_page():
    return _install_fake_playwright()[2]


def _fake_pw():
    pw, browser, page = _install_fake_playwright()
    return pw, browser


def test_registered():
    from agent_project.tools import TOOLS_REGISTRY
    assert "computer_use" in TOOLS_REGISTRY._tools


def test_open_and_snapshot_and_close():
    _install_fake_playwright()
    tool = ComputerUseTool()
    r = tool.execute(action="open", url="https://example.com")
    assert r.success, r.error
    sid = r.metadata["session_id"]
    assert sid in _SESSIONS
    assert "[e1]" in r.output
    snap = tool.execute(action="snapshot", session_id=sid)
    assert snap.success and "[e1]" in snap.output
    click = tool.execute(action="click", session_id=sid, ref="e1")
    assert click.success
    fill = tool.execute(action="fill", session_id=sid, ref="e2", text="hello")
    assert fill.success
    close = tool.execute(action="close", session_id=sid)
    assert close.success and sid not in _SESSIONS


def test_unknown_session_errors():
    _install_fake_playwright()
    tool = ComputerUseTool()
    r = tool.execute(action="snapshot", session_id="nope")
    assert not r.success and "unknown session" in r.error


def test_run_task_done_via_llm():
    from agent_project.tools import computer_use_tool as cu
    _install_fake_playwright()
    tool = ComputerUseTool()
    decision = {"action": "done", "answer": "完成了"}
    orig = cu._llm_json
    cu._llm_json = lambda prompt, timeout=90: decision
    try:
        r = tool.execute(action="run_task", task="随便看看", url="https://example.com", max_steps=3)
    finally:
        cu._llm_json = orig
    assert r.success
    assert "完成了" in r.output


def test_open_site_task_gets_computer_use():
    from agent_project.tools import select_tools_for_task, TOOLS_REGISTRY
    all_t = {t: t for t in TOOLS_REGISTRY._tools}
    sel = select_tools_for_task("打开百度，搜索实在智能", dict(all_t))
    assert "computer_use" in sel
    # 不误伤本地文件
    sel2 = select_tools_for_task("打开桌面的readme文件", dict(all_t))
    assert "computer_use" not in sel2
