"""Personal Agent OS - file based state layer.

Everything is append-only where possible so history is never lost:

* daily logs    -> ``daily-logs/YYYY-MM-DD.md``
* decisions     -> ``decisions/YYYY-MM-DD-<slug>.md``
* reflections   -> ``reflections/YYYY-MM-DD.md``
* inbox         -> ``inbox/items.jsonl``
* tasks         -> ``tasks.jsonl`` (event stream, latest state wins)
* misc state    -> ``state.json``
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from . import paths

_LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()

_SLUG_RE = re.compile(r"[^\w\u4e00-\u9fff-]+")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _today() -> str:
    return date.today().isoformat()


def slugify(text: str, max_len: int = 48) -> str:
    slug = _SLUG_RE.sub("-", (text or "").strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if not slug:
        slug = "untitled"
    return slug[:max_len]


def _append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(text)


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    _append(path, json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with _LOCK:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                _LOG.debug("skip malformed jsonl line in %s: %s", path, exc)
                continue
    return rows


# --------------------------------------------------------------------------- #
# Daily logs
# --------------------------------------------------------------------------- #

def append_daily_log(text: str, section: str = "Session", day: Optional[str] = None) -> Path:
    """Append a bullet to today's daily log (creates the file if needed)."""
    day = day or _today()
    path = paths.daily_log_path(day)
    if not path.exists():
        _append(path, f"# {day} Daily Log\n\n")
    stamp = datetime.now().strftime("%H:%M")
    _append(path, f"- [{stamp}] **{section}**: {text.rstrip()}\n")
    return path


def read_daily_log(day: Optional[str] = None, limit: int = 40) -> str:
    day = day or _today()
    path = paths.daily_log_path(day)
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[-limit:])


# --------------------------------------------------------------------------- #
# Reflections
# --------------------------------------------------------------------------- #

def append_reflection(text: str, day: Optional[str] = None) -> Path:
    day = day or _today()
    path = paths.reflections_path(day)
    if not path.exists():
        _append(path, f"# {day} Reflections\n\n")
    stamp = datetime.now().strftime("%H:%M")
    _append(path, f"- [{stamp}] {text.rstrip()}\n")
    return path


# --------------------------------------------------------------------------- #
# Decisions
# --------------------------------------------------------------------------- #

def log_decision(topic: str, chosen: str = "", pros: Iterable[str] = (),
                 cons: Iterable[str] = (), notes: str = "") -> Path:
    """Record an architectural / life decision as an ADR-style markdown file."""
    day = _today()
    slug = slugify(topic)
    path = paths.decisions_dir() / f"{day}-{slug}.md"
    lines = [
        f"# Decision: {topic.strip()}",
        "",
        f"- Date: {day} {datetime.now().strftime('%H:%M')}",
        f"- Status: accepted",
    ]
    if chosen:
        lines.append(f"- Chosen: {chosen.strip()}")
    lines += ["", "## Context", notes.strip() or "_not recorded_", "", "## Pros"]
    pros = list(pros)
    cons = list(cons)
    lines += [f"- {p}" for p in pros] or ["- _none recorded_"]
    lines += ["", "## Cons"]
    lines += [f"- {c}" for c in cons] or ["- _none recorded_"]
    lines.append("")
    _append(path, "\n".join(lines) + "\n")
    append_daily_log(f"决策记录：{topic.strip()}", section="Decision")
    return path


def list_decisions(limit: int = 10) -> List[Dict[str, Any]]:
    files = sorted(paths.decisions_dir().glob("*.md"), reverse=True)
    out: List[Dict[str, Any]] = []
    for f in files[:limit]:
        title = f.stem
        try:
            first = f.read_text(encoding="utf-8").splitlines()[0]
            title = first.replace("# Decision:", "").strip() or f.stem
        except Exception as exc:
            _LOG.debug("decision title unreadable (%s): %s", f, exc)
        out.append({"title": title, "path": str(f), "mtime": f.stat().st_mtime})
    return out


# --------------------------------------------------------------------------- #
# Inbox
# --------------------------------------------------------------------------- #

def inbox_push(item: str, source: str = "manual", tags: Iterable[str] = ()) -> Dict[str, Any]:
    payload = {
        "id": uuid.uuid4().hex[:12],
        "item": item.strip(),
        "source": source,
        "tags": list(tags),
        "created_at": _now(),
        "status": "open",
    }
    _append_jsonl(paths.inbox_file(), payload)
    return payload


def inbox_list(status: Optional[str] = "open", limit: int = 20) -> List[Dict[str, Any]]:
    """Inbox items with their latest status applied (events are merged)."""
    rows = _read_jsonl(paths.inbox_file())
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for row in rows:
        item_id = row.get("id")
        if not item_id:
            continue
        current = merged.get(item_id)
        if current is None:
            current = dict(row)
            merged[item_id] = current
            order.append(item_id)
        if row.get("event") == "status":
            current["status"] = row.get("status", current.get("status"))
            current["updated_at"] = row.get("updated_at")
        else:
            current.update({k: v for k, v in row.items() if k != "event"})
    items = [merged[i] for i in order]
    if status:
        items = [i for i in items if i.get("status") == status]
    return items[-limit:]


def inbox_resolve(item_id: str, status: str = "done") -> bool:
    """Mark an inbox item as resolved (append-only status event)."""
    known = {row.get("id") for row in _read_jsonl(paths.inbox_file())}
    if item_id not in known:
        return False
    _append_jsonl(paths.inbox_file(), {
        "id": item_id, "status": status, "updated_at": _now(), "event": "status",
    })
    return True


# --------------------------------------------------------------------------- #
# Tasks (append-only event stream)
# --------------------------------------------------------------------------- #

def record_task_event(task: str, status: str = "open", task_id: Optional[str] = None,
                      meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = {
        "id": task_id or uuid.uuid4().hex[:12],
        "task": task.strip(),
        "status": status,
        "meta": meta or {},
        "updated_at": _now(),
    }
    _append_jsonl(paths.tasks_file(), payload)
    return payload


def list_tasks(status: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    rows = _read_jsonl(paths.tasks_file())
    latest: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for row in rows:
        tid = row.get("id")
        if not tid:
            continue
        if tid not in latest:
            order.append(tid)
        latest[tid] = row
    tasks = [latest[t] for t in order]
    if status:
        tasks = [t for t in tasks if t.get("status") == status]
    tasks.sort(key=lambda t: t.get("updated_at", ""), reverse=True)
    return tasks[:limit]


def update_task(task_id: str, status: str) -> Optional[Dict[str, Any]]:
    current = {t["id"]: t for t in list_tasks(limit=1000)}
    if task_id not in current:
        return None
    payload = dict(current[task_id])
    payload.update({"status": status, "updated_at": _now()})
    _append_jsonl(paths.tasks_file(), payload)
    return payload


# --------------------------------------------------------------------------- #
# Misc state
# --------------------------------------------------------------------------- #

def state_get(key: str, default: Any = None) -> Any:
    path = paths.state_file()
    if not path.exists():
        return default
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default
    return data.get(key, default)


def state_set(key: str, value: Any) -> None:
    path = paths.state_file()
    with _LOCK:
        data: Dict[str, Any] = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data[key] = value
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Digest (used by the prompt overlay and /os dashboard)
# --------------------------------------------------------------------------- #

def digest(limit: int = 8) -> str:
    """One-paragraph snapshot of the OS state for prompt injection."""
    bits: List[str] = []
    open_tasks = list_tasks(status="open", limit=limit)
    if open_tasks:
        titles = ", ".join(t.get("task", "")[:40] for t in open_tasks[:5])
        bits.append(f"open tasks: {titles}")
    inbox = inbox_list(status="open", limit=5)
    if inbox:
        bits.append("inbox: " + ", ".join(i.get("item", "")[:30] for i in inbox[:3]))
    decisions = list_decisions(limit=3)
    if decisions:
        bits.append("recent decisions: " + ", ".join(d["title"][:30] for d in decisions))
    last = state_get("last_briefing_at")
    if last:
        bits.append(f"last briefing: {last}")
    if not bits:
        return ""
    return " | ".join(bits)


def record_route(task: str, specialist: str, confidence: float, matched: Iterable[str]) -> None:
    _append_jsonl(paths.routes_file(), {
        "ts": _now(),
        "task": (task or "")[:200],
        "specialist": specialist,
        "confidence": round(float(confidence), 3),
        "matched": list(matched),
    })
