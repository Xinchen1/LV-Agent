"""Personal Agent OS - scheduled automations.

Automations are declarative: ``name`` + 5-field cron + a natural language
``prompt`` that is handed to the agent when the schedule fires.

Storage: ``$LV_AGENT_OS_HOME/automations.json`` (JSON list).

The registry is intentionally cron-compatible with the desktop app's
scheduled jobs so both surfaces can share the same expression syntax.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import paths, state

_LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()

_MONTHS = {name: i + 1 for i, name in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_DOWS = {name: i for i, name in enumerate(
    ["sun", "mon", "tue", "wed", "thu", "fri", "sat"])}

DEFAULT_AUTOMATIONS: List[Dict[str, str]] = [
    {
        "id": "morning-briefing",
        "name": "晨间简报",
        "cron": "30 7 * * *",
        "prompt": "生成今日简报：今天的日程、待办任务、待处理提醒、最近决策，并给出三条最重要的行动建议。",
        "enabled": True,
    },
    {
        "id": "midday-check",
        "name": "午间检视",
        "cron": "30 12 * * *",
        "prompt": "复盘上午进展：哪些任务已完成、哪些卡住、下午的三件要事是什么。",
        "enabled": True,
    },
    {
        "id": "evening-review",
        "name": "晚间复盘",
        "cron": "30 21 * * *",
        "prompt": "今日复盘：总结今天完成的事、记录一条经验、列出明天的三件要事。",
        "enabled": True,
    },
    {
        "id": "weekly-review",
        "name": "每周回顾",
        "cron": "0 9 * * 1",
        "prompt": "本周回顾：总结本周决策、习惯打卡、任务完成率，并给出下周一个重点目标。",
        "enabled": True,
    },
]


def _parse_field(field_str: str, low: int, high: int, names: Optional[Dict[str, int]] = None) -> List[int]:
    values: List[int] = []
    for part in (field_str or "").split(","):
        part = part.strip().lower()
        if not part:
            continue
        step = 1
        if "/" in part:
            part, _, step_str = part.partition("/")
            try:
                step = max(1, int(step_str))
            except Exception:
                step = 1
        if part in ("*", "?"):
            start, end = low, high
        elif "-" in part:
            start_s, _, end_s = part.partition("-")
            start = _to_int(start_s, names, low)
            end = _to_int(end_s, names, high)
        else:
            start = end = _to_int(part, names, low)
        if start is None or end is None:
            continue
        if start > end:
            start, end = end, start
        values.extend(range(start, end + 1, step))
    return sorted(set(v for v in values if low <= v <= high))


def _to_int(token: str, names: Optional[Dict[str, int]], low: int) -> Optional[int]:
    token = (token or "").strip().lower()
    if not token:
        return None
    if names and token[:3] in names:
        return names[token[:3]]
    try:
        return int(token)
    except Exception:
        return None


@dataclass
class Automation:
    """One scheduled automation."""

    id: str
    name: str
    cron: str
    prompt: str = ""
    enabled: bool = True
    last_run: Optional[str] = None
    last_status: Optional[str] = None
    last_output: str = ""
    runs: int = 0
    created_at: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Automation":
        return cls(
            id=str(raw.get("id") or uuid.uuid4().hex[:12]),
            name=str(raw.get("name") or "Untitled automation"),
            cron=str(raw.get("cron") or "").strip(),
            prompt=str(raw.get("prompt") or ""),
            enabled=bool(raw.get("enabled", True)),
            last_run=raw.get("last_run"),
            last_status=raw.get("last_status"),
            last_output=str(raw.get("last_output") or "")[:2000],
            runs=int(raw.get("runs") or 0),
            created_at=str(raw.get("created_at") or datetime.now().isoformat(timespec="seconds")),
            meta=raw.get("meta") if isinstance(raw.get("meta"), dict) else {},
        )


def validate_cron(expr: str) -> Dict[str, Any]:
    """Validate a 5-field cron expression."""
    fields = (expr or "").split()
    if len(fields) != 5:
        return {"valid": False, "error": "cron expression must have 5 fields (min hour dom month dow)"}
    mins = _parse_field(fields[0], 0, 59)
    hours = _parse_field(fields[1], 0, 23)
    doms = _parse_field(fields[2], 1, 31)
    months = _parse_field(fields[3], 1, 12, _MONTHS)
    dows = _parse_field(fields[4], 0, 7, _DOWS)
    if not mins or not hours or not doms or not months or not dows:
        return {"valid": False, "error": "cron expression has an invalid field"}
    return {"valid": True, "error": None}


def cron_matches(expr: str, when: datetime) -> bool:
    """True when *when* satisfies the cron expression (minute precision)."""
    fields = (expr or "").split()
    if len(fields) != 5:
        return False
    mins = _parse_field(fields[0], 0, 59)
    hours = _parse_field(fields[1], 0, 23)
    doms = _parse_field(fields[2], 1, 31)
    months = _parse_field(fields[3], 1, 12, _MONTHS)
    dows = _parse_field(fields[4], 0, 7, _DOWS)
    if when.minute not in mins or when.hour not in hours or when.month not in months:
        return False
    dom_restricted = fields[2].strip() not in ("*", "?")
    dow_restricted = fields[4].strip() not in ("*", "?")
    dow = (when.weekday() + 1) % 7  # Monday=0 -> 1 ... Sunday=6 -> 0
    if dom_restricted and dow_restricted:
        return when.day in doms or (dow in dows or (dow == 0 and 7 in dows))
    if dom_restricted:
        return when.day in doms
    if dow_restricted:
        return dow in dows or (dow == 0 and 7 in dows)
    return True


def next_run(expr: str, after: Optional[datetime] = None,
             horizon_days: int = 8) -> Optional[datetime]:
    """Next datetime (minute precision) at which *expr* fires."""
    after = after or datetime.now()
    cursor = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    limit = after + timedelta(days=horizon_days)
    while cursor <= limit:
        if cron_matches(expr, cursor):
            return cursor
        cursor += timedelta(minutes=1)
    return None


class AutomationManager:
    """Load / mutate / schedule the automation registry."""

    def __init__(self, path: Optional[Path] = None):
        self._path = Path(path) if path else paths.automations_file()

    # ---------- storage ----------

    def _load(self) -> List[Dict[str, Any]]:
        if not self._path.exists():
            return []
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return []
        return data if isinstance(data, list) else []

    def _save(self, rows: List[Dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self._path)

    # ---------- API ----------

    def list(self) -> List[Automation]:
        with _LOCK:
            return [Automation.from_dict(r) for r in self._load()]

    def get(self, automation_id: str) -> Optional[Automation]:
        for auto in self.list():
            if auto.id == automation_id:
                return auto
        return None

    def add(self, name: str, cron: str, prompt: str, enabled: bool = True,
            automation_id: Optional[str] = None) -> Automation:
        check = validate_cron(cron)
        if not check["valid"]:
            raise ValueError(check["error"])
        auto = Automation(
            id=automation_id or uuid.uuid4().hex[:12],
            name=name.strip() or "Untitled automation",
            cron=cron.strip(),
            prompt=prompt.strip(),
            enabled=enabled,
        )
        with _LOCK:
            rows = self._load()
            rows = [r for r in rows if r.get("id") != auto.id]
            rows.append(auto.to_dict())
            self._save(rows)
        return auto

    def toggle(self, automation_id: str, enabled: Optional[bool] = None) -> Optional[Automation]:
        with _LOCK:
            rows = self._load()
            found = None
            for row in rows:
                if row.get("id") == automation_id:
                    row["enabled"] = (not bool(row.get("enabled", True))) if enabled is None else bool(enabled)
                    found = Automation.from_dict(row)
            if found is not None:
                self._save(rows)
            return found

    def remove(self, automation_id: str) -> bool:
        with _LOCK:
            rows = self._load()
            kept = [r for r in rows if r.get("id") != automation_id]
            if len(kept) == len(rows):
                return False
            self._save(kept)
            return True

    def seed_defaults(self, force: bool = False) -> List[Automation]:
        """Install the default automation set (idempotent)."""
        with _LOCK:
            rows = self._load()
            existing = {r.get("id") for r in rows}
            added: List[Automation] = []
            for spec in DEFAULT_AUTOMATIONS:
                if spec["id"] in existing and not force:
                    continue
                auto = Automation.from_dict(spec)
                rows = [r for r in rows if r.get("id") != auto.id]
                rows.append(auto.to_dict())
                added.append(auto)
            if added:
                self._save(rows)
            return added

    def due(self, when: Optional[datetime] = None) -> List[Automation]:
        """Automations that should fire at *when* (and did not fire this minute)."""
        when = when or datetime.now()
        due: List[Automation] = []
        for auto in self.list():
            if not auto.enabled or not auto.cron:
                continue
            if not cron_matches(auto.cron, when):
                continue
            if auto.last_run:
                try:
                    last = datetime.fromisoformat(auto.last_run)
                    if last.year == when.year and last.month == when.month \
                            and last.day == when.day and last.hour == when.hour \
                            and last.minute == when.minute:
                        continue
                except Exception as exc:
                    _LOG.debug("automation %s has an unreadable last_run: %s",
                               auto.id, exc)
            due.append(auto)
        return due

    def mark_run(self, automation_id: str, ok: bool, output: str = "") -> None:
        with _LOCK:
            rows = self._load()
            for row in rows:
                if row.get("id") == automation_id:
                    row["last_run"] = datetime.now().isoformat(timespec="seconds")
                    row["last_status"] = "ok" if ok else "error"
                    row["last_output"] = (output or "")[:2000]
                    row["runs"] = int(row.get("runs") or 0) + 1
            self._save(rows)

    def schedule_view(self) -> List[Dict[str, Any]]:
        now = datetime.now()
        out = []
        for auto in self.list():
            nxt = next_run(auto.cron, now) if auto.enabled and auto.cron else None
            item = auto.to_dict()
            item["next_run"] = nxt.isoformat(timespec="seconds") if nxt else None
            out.append(item)
        return out

    def log(self, text: str) -> None:
        try:
            state.append_daily_log(text, section="Automation")
        except Exception as exc:
            _LOG.debug("automation log append failed: %s", exc)
