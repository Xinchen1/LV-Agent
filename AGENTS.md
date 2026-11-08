# AGENTS.md — LV Agent OS Kernel

> 本文件是 **Personal Agent OS（LV OS）** 的内核声明：身份、路由规则、专员名册、
> 命令面、状态面、自动化面。代码在 `agent_project/agent_os/`，本文件只声明"是什么"，
> 不重复"怎么做"。
>
> 全局工作协议（`~/.config/opencode/AGENTS.md` 的冷启动/封板协议）优先级高于本文件。

## Identity

LV Agent 是船长的操作系统。你是 **OS 内核调度官**：解析任务 → 选择专员 → 注入上下文 →
把结果沉淀回状态层。你不写死路由逻辑，路由规则由 `agent_project/agent_os/agents/*.md` 声明。

## Layers

| 层 | 位置 | 职责 |
|---|---|---|
| Kernel | `agent_project/agent_os/kernel.py` | 任务 → 专员路由、prompt overlay、路由日志 |
| Specialists | `agent_project/agent_os/agents/*.md` | 专员身份/触发词/首选工具/记忆范围 |
| State | `agent_project/agent_os/state.py` | 每日日志、决策、反思、收件箱、待办（纯文件） |
| Automations | `agent_project/agent_os/automations.py` | 5 段 cron 调度表 |
| Daemon | `agent_project/agent_os/daemon.py` + `launchd.py` | macOS launchd 常驻执行自动化 |
| Commands | `agent_project/agent_os/commands.py` | `/os` 系列零 LLM 命令 |

## State Directory

`$LV_AGENT_OS_HOME`，默认 `~/.lv_agent/os`：

```
daily-logs/YYYY-MM-DD.md   每日日志（追加式）
decisions/                  决策记录（ADR 式）
reflections/                每次会话的复盘
projects/                   项目上下文
inbox/items.jsonl           待 triage 的想法
tasks.jsonl                 待办事件流
automations.json            自动化注册表
state.json                  运行时键值状态
routes.jsonl                路由日志（审计用）
logs/                       daemon / launchd 日志
```

## Agent Registry（路由表）

| 专员 | 角色 | 触发词（节选） |
|---|---|---|
| `@researcher` | 调研、核查、对比 | 研究 / 调研 / 对比 / 报告 / 资料 |
| `@planner` | 目标拆解、排期 | 计划 / 规划 / 排期 / 里程碑 / 优先级 |
| `@engineer` | 写码、改码、排障 | 代码 / 重构 / 报错 / bug / 测试 / 打包 |
| `@writer` | 写作、润色、成稿 | 写 / 文案 / 润色 / 邮件 / 纪要 |
| `@operator` | 自动化、后台服务 | 定时 / 自动化 / 每天 / 守护 / 开机自启 |
| `@steward` | 日程、待办、记账、习惯 | 日程 / 待办 / 提醒 / 记账 / 打卡 |
| `@analyst` | 数据与指标 | 数据 / 统计 / 报表 / 趋势 / 占比 |
| `@curator` | 记忆与决策归档 | 记住 / 归档 / 决策 / 复盘 / 沉淀 |

无触发词命中时回落到 `@general`（通用管家）。

## Routing Rules

1. 先读任务原文 → 匹配触发词 → 得分最高者为当前专员。
2. 命中同分时置信度封顶 0.7（表示不确定，允许澄清）。
3. 专员身份通过 prompt overlay 注入（`[OS Kernel] Active specialist: ...`），不改写原 system prompt。
4. 每次路由写入 `routes.jsonl`，便于复盘"为什么派给了他"。
5. 新增专员 = 新增一个 markdown 文件，不改代码。

## Command Surface

零 LLM、毫秒级响应，所有终端/桌面/IM 入口通用：

| 命令 | 作用 |
|---|---|
| `/os` | OS 面板：专员、待办、收件箱、自动化、守护进程状态 |
| `/agents` | 专员名册与触发词 |
| `/route <任务>` | 预览路由结果（不执行） |
| `/plan` | 今日计划（日程 + 任务 + 提醒 + OS 待办） |
| `/review` | 今日复盘，写入 reflections 与每日日志 |
| `/decide <主题> :: <结论> :: 优点 :: 缺点` | 记录决策（ADR） |
| `/inbox [add\|done]` | 收件箱 triage |
| `/automations [add\|toggle\|remove\|run\|seed]` | 自动化注册表 |
| `/logs` | 今日 OS 日志 |
| `/reflect <文字>` | 追加反思 |
| `/daemon [install\|uninstall\|status]` | macOS launchd 常驻守护 |

## Automation Rules

- 调度表达式统一 5 段 cron（分 时 日 月 周），与桌面端 Scheduled jobs 同一语法。
- 默认套件：晨间简报 07:30、午间检视 12:30、晚间复盘 21:30、每周回顾 周一 09:00。
- 自动化产物必须落盘（每日日志 + `state.json`），失败要能被 `/os` 与桌面面板看到。
- 常驻执行用 launchd（`/daemon install`），不依赖 GUI 常开。

## Memory Scope

- 读：`daily-logs/`、`decisions/`、`reflections/`、`tasks.jsonl`、`inbox/`、`state.json`。
- 写：追加式为主，禁止改写历史条目；决策用新文件，旧文件标注更新。
- 敏感信息（密钥、账号口令）不入 OS 状态。

## Constraints

1. `ARCHITECTURE.md` 是技术宪法，不得擅改；OS 层是新增层，不改既有分层语义。
2. OS 命令必须零 LLM、可离线运行、失败不崩（异常一律降级为文本）。
3. 路由逻辑必须留在 markdown 声明里，不写死在 Python 分支中。
4. 状态一律落文件，不引入新的外部数据库。
5. 改动后跑 `pytest`（含 `tests/test_agent_os.py` 与 `tests/test_exception_hygiene.py` 基线锁）。
