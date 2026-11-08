"""Personal Agent OS - specialist agent registry.

Specialists are declarative markdown files (one per specialist) living in
``agent_project/agent_os/agents/``. Each file starts with a YAML front
matter block::

    ---
    name: researcher
    label: 研究员
    role: 深度调研、事实核查与对比分析
    priority: 60
    triggers: [研究, 调研, 查一下, 报告, 对比]
    tools: [web_search, web_fetcher]
    ---

    # @researcher
    ...

Routing rules live in the markdown (not in code) so the OS stays
inspectable and editable without debugging.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_DEFAULT_DIR = Path(__file__).resolve().parent / "agents"


@dataclass
class Specialist:
    """One specialist agent definition."""

    name: str
    label: str = ""
    role: str = ""
    priority: int = 50
    triggers: List[str] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)
    focus: str = ""
    memory_scope: str = ""
    body: str = ""
    source: str = ""

    @property
    def display(self) -> str:
        return f"@{self.name}" + (f" ({self.label})" if self.label else "")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "role": self.role,
            "priority": self.priority,
            "triggers": list(self.triggers),
            "tools": list(self.tools),
            "focus": self.focus,
            "memory_scope": self.memory_scope,
            "source": self.source,
        }


def _parse_frontmatter(text: str) -> Dict[str, Any]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}
    raw = match.group(1)
    data: Dict[str, Any] = {}
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(raw)
        if isinstance(loaded, dict):
            data.update(loaded)
    except Exception:
        for line in raw.splitlines():
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            data[key.strip()] = val.strip()
    return data


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.replace("，", ",").split(",")
    if not isinstance(value, (list, tuple)):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def parse_specialist(path: Path) -> Optional[Specialist]:
    """Parse one specialist markdown file."""
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return None
    meta = _parse_frontmatter(text)
    name = str(meta.get("name") or path.stem).strip()
    if not name:
        return None
    body = _FRONTMATTER_RE.sub("", text).strip()
    try:
        priority = int(meta.get("priority", 50))
    except Exception:
        priority = 50
    return Specialist(
        name=name,
        label=str(meta.get("label") or "").strip(),
        role=str(meta.get("role") or "").strip(),
        priority=priority,
        triggers=_as_list(meta.get("triggers")),
        tools=_as_list(meta.get("tools")),
        focus=str(meta.get("focus") or "").strip(),
        memory_scope=str(meta.get("memory_scope") or "").strip(),
        body=body,
        source=str(path),
    )


def load_specialists(directory: Optional[Path] = None) -> List[Specialist]:
    """Load all specialist definitions, sorted by priority (desc)."""
    directory = Path(directory) if directory else _DEFAULT_DIR
    if not directory.exists():
        return []
    specialists: List[Specialist] = []
    for path in sorted(directory.glob("*.md")):
        spec = parse_specialist(path)
        if spec:
            specialists.append(spec)
    specialists.sort(key=lambda s: (-s.priority, s.name))
    return specialists


def match_specialists(task: str, specialists: Iterable[Specialist]) -> List[Dict[str, Any]]:
    """Score specialists against a task.

    Returns a list of ``{specialist, score, matched}`` sorted by score desc.
    A trigger hit is worth 1.0 point; a name mention is worth 2.0.
    """
    text = (task or "").lower()
    scored: List[Dict[str, Any]] = []
    for spec in specialists:
        matched: List[str] = []
        score = 0.0
        for trigger in spec.triggers:
            t = trigger.lower().strip()
            if t and t in text:
                matched.append(trigger)
                score += 1.0
        if spec.name.lower() in text or f"@{spec.name.lower()}" in text:
            matched.append(f"@{spec.name}")
            score += 2.0
        if score > 0:
            scored.append({
                "specialist": spec,
                "score": score,
                "matched": matched,
            })
    scored.sort(key=lambda item: (-item["score"], -item["specialist"].priority))
    return scored


def generalist() -> Specialist:
    """Fallback specialist used when nothing matches."""
    return Specialist(
        name="general",
        label="通用管家",
        role="日常事务、问答与兜底执行",
        priority=0,
        triggers=[],
        tools=[],
        focus="回答问题、执行日常任务、给出下一步建议",
        memory_scope="daily-logs, decisions, tasks, inbox",
    )
