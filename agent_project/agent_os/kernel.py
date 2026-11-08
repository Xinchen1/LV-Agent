"""Personal Agent OS - kernel.

The kernel is the routing brain of the personal OS:

1. classify a task against the declarative specialist registry
2. expose the active specialist as a prompt overlay (identity + focus +
   preferred tools + memory scope)
3. keep a routing journal so the OS can be audited and improved
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from . import agents as agent_defs
from . import state

_LOG = logging.getLogger(__name__)


@dataclass
class Route:
    """Result of routing one task to a specialist."""

    specialist: agent_defs.Specialist
    confidence: float
    matched: List[str] = field(default_factory=list)
    reason: str = ""

    @property
    def name(self) -> str:
        return self.specialist.name

    def to_dict(self) -> Dict[str, Any]:
        return {
            "specialist": self.specialist.name,
            "label": self.specialist.label,
            "confidence": round(self.confidence, 3),
            "matched": list(self.matched),
            "reason": self.reason,
        }


class OSKernel:
    """Route tasks to specialists and render the OS overlay."""

    def __init__(self, directory=None, specialists=None):
        self._lock = threading.RLock()
        self._directory = directory
        self._specialists: List[agent_defs.Specialist] = (
            list(specialists) if specialists is not None
            else agent_defs.load_specialists(directory)
        )
        self._journal = True

    # ---------- registry ----------

    @property
    def specialists(self) -> List[agent_defs.Specialist]:
        with self._lock:
            return list(self._specialists)

    def reload(self) -> int:
        with self._lock:
            self._specialists = agent_defs.load_specialists(self._directory)
            return len(self._specialists)

    def get(self, name: str) -> Optional[agent_defs.Specialist]:
        for spec in self.specialists:
            if spec.name.lower() == (name or "").lower().lstrip("@"):
                return spec
        return None

    # ---------- routing ----------

    def route(self, task: str, record: bool = True) -> Route:
        """Pick the specialist for *task*."""
        scored = agent_defs.match_specialists(task, self.specialists)
        if not scored:
            route = Route(
                specialist=agent_defs.generalist(),
                confidence=0.3,
                matched=[],
                reason="no trigger matched, using generalist",
            )
        else:
            best = scored[0]
            spec = best["specialist"]
            confidence = min(0.95, 0.5 + 0.15 * best["score"])
            if len(scored) > 1 and scored[1]["score"] == best["score"]:
                confidence = min(confidence, 0.7)
            route = Route(
                specialist=spec,
                confidence=confidence,
                matched=best["matched"],
                reason=f"matched triggers: {', '.join(best['matched'])}",
            )
        if record and self._journal:
            try:
                state.record_route(task, route.name, route.confidence, route.matched)
            except Exception as exc:
                _LOG.debug("route journal write failed: %s", exc)
        return route

    # ---------- prompt overlay ----------

    def overlay(self, task: str, include_digest: bool = True) -> str:
        """Render the OS context block injected into the agent prompt."""
        route = self.route(task)
        spec = route.specialist
        lines = [
            "[OS Kernel] Active specialist: "
            f"{spec.display} - {spec.role or spec.focus or 'general assistant'}",
        ]
        if spec.focus:
            lines.append(f"Focus: {spec.focus}")
        if spec.tools:
            lines.append(f"Preferred tools: {', '.join(spec.tools)}")
        if spec.memory_scope:
            lines.append(f"Memory scope: {spec.memory_scope}")
        if include_digest:
            try:
                digest = state.digest()
            except Exception:
                digest = ""
            if digest:
                lines.append(f"OS state: {digest}")
        lines.append(
            "Stay in character, prefer concrete actions over advice, and "
            "log durable outcomes to the OS state when the user asks to remember something."
        )
        return "\n".join(lines)

    # ---------- status ----------

    def status(self) -> Dict[str, Any]:
        tasks = state.list_tasks(status="open", limit=100)
        inbox = state.inbox_list(status="open", limit=100)
        return {
            "specialists": [s.to_dict() for s in self.specialists],
            "open_tasks": tasks,
            "open_inbox": inbox,
            "decisions": state.list_decisions(limit=5),
            "state": {
                "last_briefing_at": state.state_get("last_briefing_at"),
                "last_tick_at": state.state_get("last_tick_at"),
            },
            "home": str(state.paths.os_home()),
            "now": datetime.now().isoformat(timespec="seconds"),
        }
