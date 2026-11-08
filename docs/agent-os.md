# Personal Agent OS（LV OS）

LV Agent 在推理内核之上新增的一层**操作系统语义**：任务会被路由到专职"专员"，
过程与结论落到文件状态，常驻任务由调度器按时触发，终端 / 桌面 / IM 三个入口共享同一份状态。

代码入口：`agent_project/agent_os/`　内核声明：`AGENTS.md`

## 快速上手

```bash
# OS 面板（终端里直接输入也一样）
python3 -m agent_project.agent_os.cli status

# 预览路由
python3 -m agent_project.agent_os.cli route "对比一下这几家 AI 产品的定价"

# 自动化
python3 -m agent_project.agent_os.cli automations seed
python3 -m agent_project.agent_os.cli automations

# 常驻守护（macOS launchd，界面关掉也会跑）
python3 -m agent_project.agent_os.launchd install
python3 -m agent_project.agent_os.launchd status
```

终端内快捷命令（零 LLM，毫秒级）：

| 命令 | 作用 |
|---|---|
| `/os` | OS 面板：专员、待办、收件箱、自动化、守护进程 |
| `/agents` | 专员名册与触发词 |
| `/route <任务>` | 预览路由结果 |
| `/plan` | 今日计划（日程 + 任务 + 提醒 + OS 待办） |
| `/review` | 今日复盘（写入 reflections 与每日日志） |
| `/decide <主题> :: <结论> :: 优点 :: 缺点` | 记录决策 |
| `/inbox [add\|done]` | 收件箱 triage |
| `/automations [...]` | 自动化注册表（add/toggle/remove/run/seed） |
| `/logs` | 今日 OS 日志 |
| `/reflect <文字>` | 追加反思 |
| `/daemon [install\|uninstall\|status]` | macOS launchd 常驻守护 |

## 架构

```
用户输入 ──► OSKernel.route(task)      agent_project/agent_os/kernel.py
                │  按 agents/*.md 的触发词打分
                ▼
             Specialist                 agent_project/agent_os/agents/*.md
                │  身份/关注点/首选工具/记忆范围
                ▼
        prompt overlay 注入             "[OS Kernel] Active specialist: @researcher ..."
                │
                ▼
        OpenMythosAgent 执行             agent.py / personal_agent.py
                │
                ▼
        state 落盘                       daily-logs / decisions / reflections / tasks / inbox
```

* **专员是声明式的**：新增专员只需在 `agent_project/agent_os/agents/` 放一个 markdown，
  不改 Python；路由逻辑不写死在分支里。
* **状态是纯文件**：`$LV_AGENT_OS_HOME`（默认 `~/.lv_agent/os`），追加式写入，可直接查看/备份。
* **自动化是 5 段 cron**：`automations.json` 存表，launchd 常驻执行，产物落盘。

## 状态目录

```
~/.lv_agent/os/
├── daily-logs/YYYY-MM-DD.md   每日日志
├── decisions/                  决策记录
├── reflections/                会话复盘
├── inbox/items.jsonl           收件箱
├── tasks.jsonl                 待办事件流
├── automations.json            自动化注册表
├── state.json                  运行时键值状态
└── routes.jsonl                路由审计日志
```

## 桌面端

Electron 客户端新增 **LV OS** 面板（侧边栏）：OS 状态、专员名册、自动化开关与手动执行、
一键命令（状态/计划/复盘/收件箱/日志）与守护进程安装。桌面端通过
`python -m agent_project.agent_os.cli` 与终端共享同一份状态。

## 测试

```bash
python3 -m pytest tests/test_agent_os.py -q
python3 -m pytest -q          # 全量
```
