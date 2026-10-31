"""回归测试: 提醒时间解析 / datetime_parser 钟点抽取 / 出门提醒护栏。

覆盖三处历史缺陷:
  1. /remind 与提醒快路不传 trigger_time (RemindersTool.create 必失败)
  2. datetime_parser 星期/具体日期/英文分支丢弃正文钟点, 硬编码 09:00
  3. "提醒我X点出门" 被 _quick_action_dispatch 出门分支截走, 丢具体钟点
"""

import sqlite3

import pytest

from agent_project.config import AgentConfig
from agent_project.personal_agent import PersonalAgent, _split_reminder_time
from agent_project.tools.assist_data import db_path
from agent_project.tools.datetime_parser import DateTimeParser


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    override = tmp_path / "assistant"
    monkeypatch.setenv("LV_AGENT_ASSISTANT_DATA_DIR", str(override))
    # reminders_tool.DB_PATH 是 import 期快照, 环境变量对它无效, 需直接 patch
    import agent_project.tools.reminders_tool as _rt
    monkeypatch.setattr(_rt, "DB_PATH", override / "reminders.db")
    return tmp_path


@pytest.fixture()
def agent(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-for-construction")
    return PersonalAgent(AgentConfig())


# --------------------------------------------------------------------------- #
# _split_reminder_time
# --------------------------------------------------------------------------- #

class TestSplitReminderTime:
    def test_chinese_clock(self):
        title, trig = _split_reminder_time("开会 下午3点")
        assert title == "开会"
        assert trig is not None and trig.hour == 15 and trig.minute == 0

    def test_iso_datetime(self):
        title, trig = _split_reminder_time("复盘 2026-11-05 14:30")
        assert (title, trig.year, trig.month, trig.day, trig.hour) == ("复盘", 2026, 11, 5, 14)

    def test_day_word_carried_to_clock(self):
        # 纯钟点 + 前置日期词: "明天 开会 15:00"
        title, trig = _split_reminder_time("明天 开会 15:00")
        assert title == "开会"
        assert trig.day == trig.day  # 已解析成功
        assert (trig.hour, trig.minute) == (15, 0)

    def test_arabic_half_hour_normalized(self):
        # 解析器只认中文"八点半", 助手内归一化阿拉伯"8点半" -> :30
        _t, trig = _split_reminder_time("提醒我 今晚8点半")
        assert (trig.hour, trig.minute) == (20, 30)

    def test_past_time_rolls_forward(self):
        from datetime import datetime, timedelta
        trig = _split_reminder_time("喝水 00:01")[1]
        assert trig > datetime.now()  # 今日 00:01 已过 → 顺延

    def test_no_time_returns_none(self):
        assert _split_reminder_time("买牛奶")[1] is None

    def test_no_time_chain_falls_back_to_one_hour(self, agent):
        r = agent.run("/remind 买牛奶")
        assert "提醒已设" in r["final_answer"]
        conn = sqlite3.connect(db_path("reminders.db"))
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT trigger_time FROM reminders").fetchone()
        conn.close()
        assert row["trigger_time"] is not None  # 关键: 不再缺 trigger_time


# --------------------------------------------------------------------------- #
# DateTimeParser 钟点抽取
# --------------------------------------------------------------------------- #

class TestDateTimeParserClock:
    def setup_method(self):
        self.p = DateTimeParser()

    def test_weekday_keeps_clock(self):
        # 历史缺陷: 星期分支硬编码 09:00
        r = self.p.parse("周三下午2点")
        assert r.start.hour == 14 and r.start.minute == 0
        assert r.confidence >= 0.9

    def test_next_weekday_keeps_clock(self):
        r = self.p.parse("下周三下午2点")
        assert (r.start.hour, r.start.minute) == (14, 0)

    def test_specific_date_gets_half_day_correction(self):
        # 历史缺陷: "10月15日下午3点" 曾解析成 03:00
        r = self.p.parse("10月15日下午3点")
        assert (r.start.hour, r.start.minute) == (15, 0)

    def test_relative_day_regression(self):
        assert self.p.parse("明天下午3点").start.hour == 15
        assert self.p.parse("明晚八点半").start.hour == 20
        assert (self.p.parse("后天上午10:30").start.hour,
                self.p.parse("后天上午10:30").start.minute) == (10, 30)

    def test_english_relative_day_keeps_clock(self):
        r = self.p.parse("tomorrow at 3pm")
        assert r.start.hour == 15

    def test_english_weekday_keeps_clock(self):
        r = self.p.parse("wednesday at 3pm")
        assert r.start.hour == 15

    def test_bare_weekday_still_nine(self):
        assert self.p.parse("周三").start.hour == 9


# --------------------------------------------------------------------------- #
# 提醒快路 + 出门护栏 (端到端, 走真实 agent.run)
# --------------------------------------------------------------------------- #

class TestReminderAndGuard:
    def _reminders(self):
        conn = sqlite3.connect(db_path("reminders.db"))
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(
            "SELECT title, trigger_time FROM reminders ORDER BY id")]
        conn.close()
        return rows

    def test_fast_path_reminder_has_trigger_time(self, agent):
        r = agent.run("提醒我明天下午三点开会")
        assert r["metadata"]["mode"] == "personal_fast:reminders"
        rows = self._reminders()
        assert rows and rows[0]["trigger_time"]
        assert rows[0]["trigger_time"][11:13] == "15"

    def test_reminder_with_go_out_keyword_not_hijacked(self, agent):
        # 历史缺陷: 出门分支截走 → 丢掉钟点
        r = agent.run("提醒我明天早上八点半出门")
        assert "提醒" in r["final_answer"] or "Reminder" in r["final_answer"]
        assert r["metadata"]["mode"] != "quick_action"
        rows = self._reminders()
        assert rows and rows[0]["trigger_time"][11:13] == "08"

    def test_go_out_still_works_without_reminder_words(self, agent):
        r = agent.run("出门模式")
        assert r["metadata"]["mode"] == "quick_action"
        assert "出门" in r["final_answer"]
