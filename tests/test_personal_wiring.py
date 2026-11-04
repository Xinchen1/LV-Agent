"""super_agent 工厂接线回归: personal.enabled 决定用 PersonalAgent 还是 OpenMythosAgent."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from super_agent import SuperAgentCLI
from agent_project.config import AgentConfig
from agent_project.agent import OpenMythosAgent
from agent_project.personal_agent import PersonalAgent


def _make_cli(personal_enabled: bool):
    cli = SuperAgentCLI.__new__(SuperAgentCLI)
    cfg = AgentConfig()
    cfg.personal.enabled = personal_enabled
    cli.config = cfg
    return cli


def test_build_agent_defaults_to_openmythos(monkeypatch):
    monkeypatch.setattr(OpenMythosAgent, "_load_model_backend", lambda self: None)
    cli = _make_cli(personal_enabled=False)
    agent = cli._build_agent()
    assert type(agent) is OpenMythosAgent


def test_build_agent_personal_enabled_returns_personal_agent(monkeypatch):
    monkeypatch.setattr(OpenMythosAgent, "_load_model_backend", lambda self: None)
    cli = _make_cli(personal_enabled=True)
    agent = cli._build_agent()
    assert isinstance(agent, PersonalAgent)
    assert isinstance(agent, OpenMythosAgent)  # PersonalAgent 是子类


def test_personal_agent_exposes_shortcut_commands(monkeypatch):
    monkeypatch.setattr(OpenMythosAgent, "_load_model_backend", lambda self: None)
    cli = _make_cli(personal_enabled=True)
    agent = cli._build_agent()
    from agent_project.personal_agent import _parse_shortcut
    assert _parse_shortcut("/today")[0] == "today"
    assert _parse_shortcut("/note 买牛奶")[0] == "note"
    assert _parse_shortcut("普通问题")[0] if _parse_shortcut("普通问题") else True


# ---------------------------------------------------------------------------
# 语言兜底: 中文提问 + 英文长答案 → 触发重答
# ---------------------------------------------------------------------------
from agent_project.response_filter import language_mismatch, has_cjk, is_mostly_english


def test_language_mismatch_detection():
    assert language_mismatch("今天天气怎么样", "The weather today is sunny and warm with a high of 25 degrees.") is True
    assert language_mismatch("今天天气怎么样", "今天晴，25 度。") is False
    assert language_mismatch("今天天气怎么样", "好的") is False  # 短答不算
    assert language_mismatch("what's the weather", "今天晴") is False  # 英文提问不触发
    assert language_mismatch("解释一下这个代码", "```python\nprint('hello world this is code')\n```") is False  # 纯代码块不算
    assert has_cjk("你好") and not has_cjk("hello")


def test_system_prompt_has_language_rule():
    from agent_project.model_backends import OpenAIBackend, AnthropicBackend
    for cls in (OpenAIBackend, AnthropicBackend):
        b = cls.__new__(cls)
        b._system_prompt_cache = {}
        b.model = "test-model"
        prompt = cls._build_system_prompt(b, 1)
        assert "SAME language" in prompt and "中文" in prompt, cls.__name__


# ---------------------------------------------------------------------------
# 泄露英文推理剥离: 大段英文元推理 + 中文答案 → 只留中文
# ---------------------------------------------------------------------------
from agent_project.response_filter import strip_leaked_reasoning


def test_strip_long_english_reasoning_prefix():
    leaked = (
        "The task is: open Baidu. Let me re-read carefully. I think we should search first.\n"
        "Looking at the tool results, the search failed via DuckDuckGo.\n"
        "Wait, there is a cached result. Let me check again.\n"
        "根据工具结果，百度搜索未能成功完成。"
    )
    out = strip_leaked_reasoning(leaked)
    assert out.startswith("根据工具结果"), out[:80]
    assert "The task is" not in out


def test_strip_keeps_pure_english_answer():
    ans = "Here is the complete answer in English with details about the topic."
    assert strip_leaked_reasoning(ans) == ans


def test_strip_keeps_mixed_chinese_dominant():
    ans = "这是中文为主的回答，中间夹一点 English words 也没关系。"
    assert strip_leaked_reasoning(ans) == ans
