"""Computer Use Tool — 基于开源最佳实践 browser-use (119k stars) 的核心范式实现.

browser-use 的关键思想: 把页面可交互元素提炼成带 ref 的精简文本(snapshot),
让 LLM 每步只决定一个动作(click/fill/press), 而不是看截图猜坐标。

本工具用项目已有的 playwright 依赖实现同一范式, 零额外重依赖:
  - open / snapshot / click / fill / press / scroll / screenshot / close  (手动步进)
  - run_task  (LLM 自动驾驶: snapshot -> 决策 -> 行动 循环, 内置于工具内)

会话持久: open 返回 session_id, 后续动作带 session_id, close 释放。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import BaseTool, ToolResult, TOOLS_REGISTRY
from .lazy_http import requests

import logging

logger = logging.getLogger(__name__)

# 提取可交互元素的 JS: 给每个元素分配 data-cu-ref, 返回精简列表
_SNAPSHOT_JS = r"""
() => {
  const els = document.querySelectorAll(
    'a[href], button, input, select, textarea, [role="button"], [role="link"], [onclick], [tabindex]'
  );
  const out = [];
  let n = 0;
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) continue;
    if (getComputedStyle(el).visibility === 'hidden') continue;
    n++;
    const ref = 'e' + n;
    el.setAttribute('data-cu-ref', ref);
    const tag = el.tagName.toLowerCase();
    let kind = tag;
    if (tag === 'input') kind = 'input[' + (el.getAttribute('type') || 'text') + ']';
    if (tag === 'a') kind = 'link';
    if (tag === 'button' || el.getAttribute('role') === 'button') kind = 'button';
    const label = (el.innerText || el.value || el.getAttribute('aria-label') ||
                   el.getAttribute('placeholder') || el.getAttribute('name') || '').trim().slice(0, 80);
    out.push(`[${ref}] ${kind} "${label}"`);
    if (n >= 60) break;  // 上限, 防止页面元素爆炸
  }
  return {title: document.title, url: location.href, elements: out, total: n};
}
"""

_CLICK_JS = 'ref => { const el = document.querySelector(\'[data-cu-ref="\' + ref + \'"]\'); if (!el) return "no such ref"; el.scrollIntoView({block:"center"}); el.click(); return "clicked " + el.tagName; }'
_FILL_JS = '(ref, text) => { const el = document.querySelector(\'[data-cu-ref="\' + ref + \'"]\'); if (!el) return "no such ref"; el.focus(); el.value = text; el.dispatchEvent(new Event("input", {bubbles:true})); el.dispatchEvent(new Event("change", {bubbles:true})); return "filled"; }'

# 模块级会话表: session_id -> {"pw": ..., "browser": ..., "page": ...}
_SESSIONS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()

_SHOT_DIR = Path.home() / ".lv_agent" / "screenshots"


def _llm_json(prompt: str, timeout: int = 90) -> Optional[Dict[str, Any]]:
    """用环境变量里的 OpenAI-compatible 后端调一次 LLM, 要求返回 JSON。

    优先级: BROWSER_USE_API_KEY/base_url 环境变量 > NIM_API_KEY > OPENAI_API_KEY。
    """
    api_key = (os.environ.get("BROWSER_USE_API_KEY") or os.environ.get("NIM_API_KEY")
               or os.environ.get("OPENAI_API_KEY") or "")
    base_url = (os.environ.get("BROWSER_USE_BASE_URL")
                or os.environ.get("NIM_BASE_URL")
                or "https://integrate.api.nvidia.com/v1")
    model = os.environ.get("BROWSER_USE_MODEL") or os.environ.get("NIM_MODEL") or "stepfun-ai/step-5-preview"
    if not api_key:
        return None
    try:
        r = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 512,
            },
            timeout=timeout,
        )
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
    except Exception:
        return None
    return None


class ComputerUseTool(BaseTool):
    name = "computer_use"
    description = (
        "Computer use: control a real browser (Playwright) like browser-use does. "
        "Use open to start a session, snapshot to list clickable/fillable elements with refs [e1][e2]..., "
        "then click/fill/press by ref. Or run_task to let the built-in LLM agent drive the browser "
        "autonomously until the task is done. Actions: open, snapshot, click, fill, press, scroll, "
        "screenshot, close, run_task."
    )

    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["open", "snapshot", "click", "fill", "press", "scroll", "screenshot", "close", "run_task"]},
            "session_id": {"type": "string", "description": "session id from open (not needed for open/run_task)"},
            "url": {"type": "string", "description": "URL to open (open/run_task)"},
            "ref": {"type": "string", "description": "element ref like e3 (click/fill)"},
            "text": {"type": "string", "description": "text to fill (fill)"},
            "key": {"type": "string", "description": "key to press, e.g. Enter (press)"},
            "direction": {"type": "string", "enum": ["up", "down"], "description": "scroll direction"},
            "task": {"type": "string", "description": "natural language task for run_task, e.g. 'search Python tutorial on bing and summarize the first result'"},
            "max_steps": {"type": "integer", "default": 12, "description": "max steps for run_task"},
            "headless": {"type": "boolean", "default": True},
        },
        "required": ["action"],
    }

    def _get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        return _SESSIONS.get(session_id)

    def _snapshot(self, page) -> str:
        try:
            data = page.evaluate(_SNAPSHOT_JS)
        except Exception as e:
            return f"(snapshot failed: {e})"
        lines = [f"Page: {data.get('title')} — {data.get('url')}"]
        lines += data.get("elements", [])
        if not data.get("elements"):
            lines.append("(no interactive elements; page text below)")
            try:
                body = page.evaluate("() => document.body.innerText.slice(0, 1500)")
                lines.append(body)
            except Exception as e:
                logger.debug("computer_use: body text extract failed: %s", e)  # 页面无 body 时跳过
        return "\n".join(lines)

    def execute(self, action: str, session_id: Optional[str] = None, url: Optional[str] = None,
                ref: Optional[str] = None, text: Optional[str] = None, key: Optional[str] = None,
                direction: str = "down", task: Optional[str] = None, max_steps: int = 12,
                headless: bool = True, **kw) -> ToolResult:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return ToolResult(success=False, output="",
                              error="playwright not installed. Run: pip install playwright && playwright install chromium")

        with _LOCK:
            try:
                if action == "open":
                    if not url:
                        return ToolResult(success=False, output="", error="url required for open")
                    pw = sync_playwright().start()
                    browser = pw.chromium.launch(headless=headless)
                    page = browser.new_page()
                    page.set_default_timeout(30000)
                    page.goto(url, wait_until="domcontentloaded", timeout=45000)
                    sid = uuid.uuid4().hex[:8]
                    _SESSIONS[sid] = {"pw": pw, "browser": browser, "page": page}
                    snap = self._snapshot(page)
                    return ToolResult(success=True,
                                      output=f"Session {sid} opened.\n{snap}",
                                      metadata={"session_id": sid})

                if action == "run_task":
                    return self._run_task(sync_playwright, task or "", url or "", max_steps, headless)

                sess = self._get_session(session_id or "")
                if not sess:
                    return ToolResult(success=False, output="", error=f"unknown session_id: {session_id}")
                page = sess["page"]

                if action == "snapshot":
                    return ToolResult(success=True, output=self._snapshot(page))
                if action == "click":
                    if not ref:
                        return ToolResult(success=False, output="", error="ref required")
                    r = page.evaluate(_CLICK_JS.replace("${ref}", ref))
                    page.wait_for_timeout(800)
                    return ToolResult(success=True, output=f"{r}\n{self._snapshot(page)}")
                if action == "fill":
                    if not ref or text is None:
                        return ToolResult(success=False, output="", error="ref and text required")
                    r = page.evaluate(f"({_FILL_JS})('{ref}', {json.dumps(text)})")
                    return ToolResult(success=True, output=f"{r}\n{self._snapshot(page)}")
                if action == "press":
                    page.keyboard.press(key or "Enter")
                    page.wait_for_timeout(800)
                    return ToolResult(success=True, output=f"pressed {key}\n{self._snapshot(page)}")
                if action == "scroll":
                    delta = -800 if direction == "up" else 800
                    page.evaluate(f"window.scrollBy(0, {delta})")
                    page.wait_for_timeout(400)
                    return ToolResult(success=True, output=self._snapshot(page))
                if action == "screenshot":
                    _SHOT_DIR.mkdir(parents=True, exist_ok=True)
                    path = _SHOT_DIR / f"cu_{uuid.uuid4().hex[:8]}.png"
                    page.screenshot(path=str(path), full_page=True)
                    return ToolResult(success=True, output=f"screenshot saved: {path}",
                                      metadata={"path": str(path)})
                if action == "close":
                    self._close_session(session_id)
                    return ToolResult(success=True, output=f"session {session_id} closed")
                return ToolResult(success=False, output="", error=f"unknown action: {action}")
            except Exception as e:
                return ToolResult(success=False, output="", error=f"computer_use error: {type(e).__name__}: {e}")

    def _close_session(self, sid: str) -> None:
        sess = _SESSIONS.pop(sid, None)
        if not sess:
            return
        try:
            sess["browser"].close()
        except Exception as e:
            logger.debug("computer_use: browser close failed (忽略): %s", e)
        try:
            sess["pw"].stop()
        except Exception as e:
            logger.debug("computer_use: playwright stop failed (忽略): %s", e)

    def _run_task(self, sync_playwright, task: str, url: str, max_steps: int, headless: bool) -> ToolResult:
        """browser-use 范式的自动驾驶: snapshot -> LLM 决策 -> 行动, 循环到 done 或超步."""
        if not task:
            return ToolResult(success=False, output="", error="task required for run_task")
        pw = sync_playwright().start()
        browser = pw.chromium.launch(headless=headless)
        page = browser.new_page()
        page.set_default_timeout(30000)
        history: List[str] = []
        final_answer = ""
        try:
            if url:
                page.goto(url, wait_until="domcontentloaded", timeout=45000)
            for step in range(1, max_steps + 1):
                snap = self._snapshot(page)
                prompt = (
                    "You control a web browser via element refs. Reply ONLY a JSON object.\n"
                    f"Task: {task}\n"
                    f"Current page elements:\n{snap}\n"
                    f"History: {' | '.join(history[-6:]) or '(none)'}\n"
                    "Choose ONE action as JSON, one of:\n"
                    '  {"action":"click","ref":"e3"}\n'
                    '  {"action":"fill","ref":"e5","text":"hello"}\n'
                    '  {"action":"press","key":"Enter"}\n'
                    '  {"action":"scroll","direction":"down"}\n'
                    '  {"action":"goto","url":"https://..."}\n'
                    '  {"action":"done","answer":"...final answer to the task..."}\n'
                    "Rules: use refs from the current snapshot; if task is complete, use done with a concise answer in the user's language."
                )
                decision = _llm_json(prompt)
                if not decision:
                    history.append(f"step {step}: LLM no decision, retry")
                    continue
                act = decision.get("action")
                history.append(f"step {step}: {json.dumps(decision, ensure_ascii=False)[:120]}")
                if act == "done":
                    final_answer = str(decision.get("answer", ""))
                    break
                elif act == "click" and decision.get("ref"):
                    page.evaluate(_CLICK_JS.replace("${ref}", decision["ref"]))
                    page.wait_for_timeout(1000)
                elif act == "fill" and decision.get("ref"):
                    page.evaluate(f"({_FILL_JS})({json.dumps(decision['ref'])}, {json.dumps(str(decision.get('text','')))})")
                    page.wait_for_timeout(300)
                elif act == "press":
                    page.keyboard.press(decision.get("key", "Enter"))
                    page.wait_for_timeout(1000)
                elif act == "scroll":
                    page.evaluate(f"window.scrollBy(0, {'-800' if decision.get('direction')=='up' else '800'})")
                    page.wait_for_timeout(400)
                elif act == "goto" and decision.get("url"):
                    page.goto(decision["url"], wait_until="domcontentloaded", timeout=45000)
                    page.wait_for_timeout(800)
                else:
                    history.append(f"step {step}: unknown action, skip")
            return ToolResult(
                success=bool(final_answer),
                output=(f"Task: {task}\nSteps: {len(history)}\n" + (f"Answer: {final_answer}" if final_answer else "(max steps reached without done)\n" + "\n".join(history))),
                metadata={"steps": history, "answer": final_answer},
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=f"run_task error: {type(e).__name__}: {e}")
        finally:
            try:
                browser.close()
            except Exception as e:
                logger.debug("computer_use: run_task browser close failed (忽略): %s", e)
            try:
                pw.stop()
            except Exception as e:
                logger.debug("computer_use: run_task pw stop failed (忽略): %s", e)


TOOLS_REGISTRY.register(ComputerUseTool())
