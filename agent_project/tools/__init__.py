"""
Tool base classes, registry, and OpenAI-compatible tool schema export.
Also registers all built-in tools on import.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import json
import re
from pydantic import BaseModel, Field


# =========== Core types ===========

class ToolCall(BaseModel):
    """Normalized tool call payload."""

    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Result of executing a tool."""

    success: bool
    output: str
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# =========== Base tool ===========

class BaseTool(ABC):
    """All tools must inherit from this."""

    name: str = "base_tool"
    description: str = "Base tool description"
    parameters: Dict[str, Any] = {}

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        pass

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


# =========== Registry ===========

class ToolRegistry:
    """Global tool registry."""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
        self._descriptions: List[Dict[str, Any]] = []

    def register(self, tool: BaseTool):
        # Fail-fast: 注册时即校验形状, 避免 Fake/半成品工具污染全局注册表、
        # 在几十个测试之后才以 AttributeError 爆发(真实教训: FakeGlob 污染事件)。
        if not isinstance(tool, BaseTool) or not getattr(tool, "name", None):
            raise TypeError(
                f"register() 需要 BaseTool 子类且带 name, 实际 {type(tool).__name__}"
            )
        self._tools[tool.name] = tool
        self._descriptions.append(tool.to_dict())
        return self

    def unregister(self, name: str) -> bool:
        """Remove a tool from the registry. Returns True if it existed."""
        if name not in self._tools:
            return False
        del self._tools[name]
        self._descriptions = [d for d in self._descriptions if d.get("name") != name]
        return True

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def get_prompt_description(self) -> str:
        lines: List[str] = ["Available tools:"]
        for desc in self._descriptions:
            lines.append(f"\n- {desc['name']}: {desc['description']}")
            props = desc["parameters"].get("properties", {})
            if props:
                lines.append("  Parameters:")
                required = set(desc["parameters"].get("required", []))
                for param, spec in props.items():
                    req = "(required)" if param in required else "(optional)"
                    lines.append(f"    {param}: {spec.get('description', '?')} {req}")
        return "\n".join(lines)

    def get_tools_dict(self) -> Dict[str, str]:
        return {t.name: t.description for t in self._tools.values()}

    def get_openai_tools(self, names: Optional[set] = None) -> List[Dict[str, Any]]:
        """Convert registered tools to OpenAI / Anthropic function-calling format.

        names 非空时只返回子集(Hermes式渐进披露: 每轮只传任务相关工具schema)。
        """
        tools = []
        for desc in self._descriptions:
            if names is not None and desc["name"] not in names:
                continue
            tools.append({
                "type": "function",
                "function": {
                    "name": desc["name"],
                    "description": desc["description"],
                    "parameters": {
                        "type": "object",
                        "properties": desc["parameters"].get("properties", {}),
                        "required": desc["parameters"].get("required", []),
                    },
                },
            })
        return tools

    # ---- Anthropic tool_use format helpers ----

    def get_anthropic_tools(self) -> List[Dict[str, Any]]:
        """Return tools in Anthropic Messages API format (no `type: function` wrapper)."""
        result = []
        for desc in self._descriptions:
            result.append({
                "name": desc["name"],
                "description": desc["description"],
                "input_schema": {
                    "type": "object",
                    "properties": desc["parameters"].get("properties", {}),
                    "required": desc["parameters"].get("required", []),
                },
            })
        return result

    def get_tool_schema(self, name: str) -> Optional[Dict[str, Any]]:
        """Return the raw tool description dict for a registered tool."""
        for desc in self._descriptions:
            if desc.get("name") == name:
                return desc
        return None

    def refresh(self) -> int:
        """Re-run dynamic tool discovery and register any new tools."""
        from .discovery import auto_register_tools
        return auto_register_tools(self)

    def enabled_tools(self, config: Any) -> List[str]:
        """Return the subset of registered tool names allowed by ToolConfig."""
        if config is None:
            return self.list_tools()
        enabled_set = set(config.tools.enabled_tools)
        if enabled_set:
            return [name for name in self.list_tools() if name in enabled_set]
        return self.list_tools()


# Global singleton
TOOLS_REGISTRY = ToolRegistry()

# ---- P3: 任务感知工具子集(Hermes式渐进披露轻量版) ----
# 常驻核心工具 + 按任务关键词动态加挂, 避免每轮全量 19 个 schema 燒 token。
CORE_TOOLS = {
    "bash_exec", "file_ops", "glob", "search_files",
    "web_search", "python_exec", "calculator", "project_context",
}

TASK_TOOL_HINTS = [
    (("天气", "weather", "气温", "降雨"), {"weather"}),
    (("git", "仓库", "提交", "commit", "分支"), {"git"}),
    (("github", "issue", "pr", "repo"), {"github_search"}),
    (("pdf", "论文", "paper"), {"pdf_tool"}),
    (("数据库", "sql", "database", "表结构"), {"database"}),
    (("网页", "打开链接", "网址", "url", "http", "打开网站", "打开网页", "进入网站"), {"read_web", "computer_use"}),
    (("浏览器", "browser", "登录", "登陆", "填表单", "点击", "网页操作", "browser-use", "computer use", "computer_use", "自动化浏览", "抓取页面", "scrape site"), {"computer_use"}),
    (("api", "接口", "http请求", "webhook"), {"api_call"}),
    (("进程", "process", "后台任务"), {"process_manager"}),
    (("mcp",), {"mcp_setup"}),
    (("图灵", "turing"), {"turing_machine"}),

    # Personal Assistant tools
    (("日程", "日历", "会议", "安排", "schedule", "calendar", "会议"), {"calendar"}),
    (("任务", "待办", "todo", "任务列表", "项目", "tasks"), {"tasks"}),
    (("笔记", "备忘", "记录", "知识", "notes"), {"notes"}),
    (("提醒", "闹钟", "定时", "remind", "alarm", "提醒我"), {"reminders"}),
    (("联系人", "通讯录", "电话", "邮箱", "contacts"), {"contacts"}),
    (("记账", "账本", "花费", "收入", "预算", "finance", "expense", "钱"), {"finance"}),
    (("旅行", "出差", "行程", "打包", "订票", "travel", "trip"), {"travel"}),
    (("健康", "运动", "锻炼", "饮食", "睡眠", "体重", "health", "fitness"), {"health"}),

    # Personal profile / quick-action tools
    (("偏好", "设置", "个人资料", "profile", "时区", "语言", "货币", "起床", "睡觉",
      "focus_minutes", "briefing", "favorite"), {"personal_profile"}),
    (("出门", "睡前", "专注", "约会", "一键", "今日", "quick", "quick_action"), {"quick_action"}),

    # Journal / habits / goals
    (("日记", "心情", "情绪", "感恩", "journal", "diary", "mood"), {"journal"}),
    (("习惯", "打卡", "连续", "habit", "streak"), {"habits"}),
    (("目标", "里程碑", "进度", "goal", "milestone"), {"goals"}),
    (("闪卡", "背单词", "复习", "记忆卡", "flashcard", "spaced"), {"flashcards"}),

    # Collections and planning
    (("书签", "稍后读", "收藏", "书签", "bookmark", "read later"), {"bookmarks"}),
    (("购物", "买菜", "清单", "超市", "shopping", "grocery"), {"shopping"}),
    (("订阅", "续费", "会员", "月费", "subscription", "billing"), {"subscriptions"}),
    (("菜谱", "做饭", "食谱", "餐计划", "recipe", "meal plan"), {"meals"}),

    # Local utilities
    (("转码", "编码", "哈希", "base64", "sha256", "md5", "slug", "正则", "regex",
      "json格式化", "文本处理"), {"text_transform"}),
    (("压缩", "解压", "打包", "zip", "tar", "gz", "archive"), {"archive"}),
    (("通知", "剪贴板", "截图", "音量", "打开应用", "desktop", "clipboard", "screenshot",
      "notify", "volume"), {"desktop"}),
    (("时间", "时区", "时差", "倒计时", "工作日", "clock", "timezone", "countdown"), {"clock"}),
    (("磁盘", "内存", "cpu", "电量", "电池", "进程", "系统信息", "disk", "memory",
      "battery", "system info"), {"system_info"}),
    (("单位换算", "换算", "厘米", "英寸", "公斤", "磅", "摄氏", "华氏", "convert unit",
      "unit", "celsius", "fahrenheit"), {"unit_convert"}),
    (("密码", "口令", "强密码", "随机", "uuid", "token", "password", "passphrase"), {"password_gen"}),
]


def select_tools_for_task(task: str, all_tools: Dict[str, str]) -> Dict[str, str]:
    """按任务选工具子集: 常驻核心 + 关键词命中加挂; 无命中回退全量(安全)。"""
    if not task:
        return all_tools
    # 禁止浏览器工具，防止 Playwright 未安装导致失败，强制使用 web_search
    all_tools = {k: v for k, v in all_tools.items() if k != "browser" and k != "playwright_browser"}
    tl = task.lower()
    want = set(CORE_TOOLS) & set(all_tools)
    for keywords, names in TASK_TOOL_HINTS:
        if any(k in tl for k in keywords):
            # 关键词命中时去掉 browser，确保只保留 web_search 等检索工具
            filtered = {n for n in names if n not in ("browser", "playwright_browser")}
            want |= (filtered & set(all_tools))
    # 特殊规则: "打开XX"且 XX 像网站(域名/知名站名/含http) → 必须挂 computer_use, 让模型用真实浏览器打开
    _SITE_HINT_RE = re.compile(
        r"(https?://|www\.|\.com|\.cn|\.io|\.org|\.net|百度|淘宝|京东|知乎|微博|微信|B站|哔哩|github|谷歌|google|bing|网页|网站)",
        re.IGNORECASE,
    )
    if "computer_use" in all_tools and re.search(r"打开|进入|登上|上一下", tl) and _SITE_HINT_RE.search(tl):
        want.add("computer_use")
    # 去重: 若 file_ops 已入选，隐藏易幻觉的 mcp_filesystem_*（解析层已映射到 file_ops）
    if "file_ops" in want:
        want = {n for n in want if not n.startswith("mcp_filesystem")}
        # 同时从候选池移除，避免后续全量回退时再次暴露
        all_tools = {k: v for k, v in all_tools.items() if not k.startswith("mcp_filesystem") or k in want}
    if len(want) >= len(all_tools):
        return all_tools
    return {n: all_tools[n] for n in all_tools if n in want}


def render_compact_tool_list(names: Optional[List[str]] = None) -> str:
    """注册表单行工具表(system prompt 文本协议用, 单一事实源).

    每行 `- name(req1, req2): 首句描述` —— 签名来自 schema required,
    描述取首句(超长截断). 文本协议下这是模型唯一的工具发现源,
    必须与注册表一致(手写 7/20 版已删, 防腐烂).
    参数细节看调用示例与 native schema.
    """
    import re as _re
    schemas = {t["function"]["name"]: t["function"]
               for t in TOOLS_REGISTRY.get_openai_tools()}
    if names is None:
        names = sorted(schemas)
    lines = []
    for n in names:
        s = schemas.get(n)
        if s is None:
            continue
        req = (s.get("parameters") or {}).get("required") or []
        desc = (s.get("description") or "").strip().split("\n")[0]
        desc = _re.sub(r"\s+", " ", desc)
        first = _re.split(r"(?<=[.!?。！？])\s", desc)[0][:120]
        sig = ", ".join(req) if req else "…"
        lines.append(f"- {n}({sig}): {first}")
    return "Available tools (use the exact name):\n" + "\n".join(lines)

# Optional harness kernel reference set by the agent at init time.
_harness_kernel_ref: Dict[str, Any] = {"kernel": None}


def set_harness_kernel(kernel: Any) -> None:
    """Inject the active harness kernel so tools can perform policy checks."""
    _harness_kernel_ref["kernel"] = kernel


def get_harness_kernel() -> Optional[Any]:
    """Return the injected harness kernel, if any."""
    return _harness_kernel_ref.get("kernel")


def register_builtin_tools() -> None:
    """确保所有内置工具都已注册（幂等，可重复调用）。"""
    from .web_search import WebSearchTool
    from .calculator import CalculatorTool
    from .python_exec import PythonExecTool
    from .file_ops import FileOpsTool
    from .api_call import ApiCallTool
    from .playwright_browser import PlaywrightBrowserTool
    from .computer_use_tool import ComputerUseTool  # noqa: F401
    from .git_ops import GitTool
    from .database import DatabaseTool
    from .github_search import GitHubSearchTool
    from .bash_exec import BashExecTool
    from .grep_tool import GrepTool, GlobTool  # noqa: F401
    from .project_context import ProjectContextTool  # noqa: F401
    from .weather import WeatherTool  # noqa: F401
    from .web_fetcher import ReadWebTool  # noqa: F401
    from .pdf_tool import PdfTool  # noqa: F401
    from .calendar_tool import CalendarTool  # noqa: F401
    from .task_tool import TaskTool  # noqa: F401
    from .notes_tool import NotesTool  # noqa: F401
    from .reminders_tool import RemindersTool  # noqa: F401
    from .contacts_tool import ContactsTool  # noqa: F401
    from .finance_tool import FinanceTool  # noqa: F401
    from .travel_tool import TravelTool  # noqa: F401
    from .health_tool import HealthTool  # noqa: F401
    from .daily_briefing_tool import DailyBriefingTool  # noqa: F401
    from .automation_hooks import enable_automation_for_all_tools  # noqa: F401

    _defaults = [
        WebSearchTool(),
        CalculatorTool(),
        PythonExecTool(),
        FileOpsTool(),
        ApiCallTool(),
        PlaywrightBrowserTool(),
        ComputerUseTool(),
        GitTool(),
        DatabaseTool(),
        BashExecTool(),
        GrepTool(),
        GlobTool(),
        ProjectContextTool(),
        WeatherTool(),
        GitHubSearchTool(),
        ReadWebTool(),
        PdfTool(),
        CalendarTool(),
        TaskTool(),
        NotesTool(),
        RemindersTool(),
        ContactsTool(),
        FinanceTool(),
        TravelTool(),
        HealthTool(),
        DailyBriefingTool(),
    ]
    for t in _defaults:
        if t.name not in TOOLS_REGISTRY._tools:
            TOOLS_REGISTRY.register(t)

register_builtin_tools()

# =========== Import and auto-register all built-in tools ============

from .web_search import WebSearchTool  # noqa: E402
from .calculator import CalculatorTool  # noqa: E402
from .python_exec import PythonExecTool  # noqa: E402
from .file_ops import FileOpsTool  # noqa: E402
from .api_call import ApiCallTool  # noqa: E402
from .playwright_browser import PlaywrightBrowserTool  # noqa: E402
from .computer_use_tool import ComputerUseTool  # noqa: E402,F401
from .git_ops import GitTool  # noqa: E402
from .database import DatabaseTool  # noqa: E402
from .github_search import GitHubSearchTool  # noqa: E402
from .bash_exec import BashExecTool  # noqa: E402
from .grep_tool import GrepTool, GlobTool  # noqa: E402,F401
from .weather import WeatherTool  # noqa: E402,F401
from .web_fetcher import ReadWebTool  # noqa: E402,F401
from .mcp_setup import McpConfiguratorTool  # noqa: E402,F401
from .discovery import auto_register_tools  # noqa: E402
from .calendar_tool import CalendarTool  # noqa: E402
from .task_tool import TaskTool  # noqa: E402
from .notes_tool import NotesTool  # noqa: E402
from .reminders_tool import RemindersTool  # noqa: E402
from .contacts_tool import ContactsTool  # noqa: E402
from .finance_tool import FinanceTool  # noqa: E402
from .travel_tool import TravelTool  # noqa: E402
from .health_tool import HealthTool  # noqa: E402
from .daily_briefing_tool import DailyBriefingTool  # noqa: E402
from .automation_hooks import get_automation_engine, trigger_automation, enable_automation_for_all_tools  # noqa: E402

# Discover and register any BaseTool subclasses not in the explicit list above.
try:
    auto_register_tools(TOOLS_REGISTRY)
except Exception as _discovery_err:
    import logging
    logging.getLogger(__name__).warning("Dynamic tool discovery failed: %s", _discovery_err)

__all__ = [
    "ToolCall",
    "ToolResult",
    "BaseTool",
    "ToolRegistry",
    "TOOLS_REGISTRY",
    "WebSearchTool",
    "CalculatorTool",
    "PythonExecTool",
    "FileOpsTool",
    "ApiCallTool",
    "PlaywrightBrowserTool",
    "GitTool",
    "DatabaseTool",
    "GitHubSearchTool",
    "TelegramBotTool",
    "create_telegram_bot",
    "BashExecTool",
    "ProcessManagerTool",
    "GrepTool",
    "GlobTool",
    "WeatherTool",
    "CalendarTool",
    "TaskTool",
    "NotesTool",
    "RemindersTool",
    "ContactsTool",
    "FinanceTool",
    "TravelTool",
    "HealthTool",
    "DailyBriefingTool",
]


def __getattr__(name: str):
    # PEP 562: telegram 依赖重 (telegram + requests + httpx ~160ms), 改为按需懒加载。
    if name in ("TelegramBotTool", "create_telegram_bot"):
        from . import telegram_bot as _tb
        return getattr(_tb, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
