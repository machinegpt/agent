![Screenshot](images/agent.jpg)

[English](README.md) | [Русский](README_RU.md) | [中文](README_ZH.md)

<p align="center">
  <img src="https://img.shields.io/badge/JINX-Enterprise_Agent_Runtime-0F172A?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyTDIgN2wxMCA1IDEwLTV6TTIgMTdsOCA0IDgtNE0yIDEybDggNCA4LTQiLz48L3N2Zz4=" alt="JINX Badge" />
  <img src="https://img.shields.io/badge/version-1.4.1--enterprise-2563EB?style=for-the-badge" alt="Version Badge" />
  <img src="https://img.shields.io/badge/architecture-File_Based_IPC_State_Machine-0D9488?style=for-the-badge" alt="Architecture Badge" />
  <img src="https://img.shields.io/badge/integration-ReEntrant_Single_Step_Process-059669?style=for-the-badge" alt="Integration Badge" />
  <img src="https://img.shields.io/badge/license-JINX_EULA-DC2626?style=for-the-badge" alt="License Badge" />
</p>

<h1 align="center">JINX — 企业级主权智能体运行时规范</h1>

<p align="center">
  <strong>JINX 技术规范：这是一个隔离的、有状态的、由协议驱动的认知循环，被设计为在软件工程宿主环境内部以子进程方式运行。</strong>
</p>

---

## 两条命令完成安装

```bash
python -m pip install git+https://github.com/machinegpt/agent  # 1. 安装到当前 Python 环境
jinx install                                                   # 2. 在项目文件夹中运行
```

需要 Python 3.11+、git 和一个编辑器：[Claude Code](https://claude.com/product/claude-code)、Codex CLI、OpenCode、Gemini CLI、Grok Build 或 Kimi Code CLI。两条命令必须在同一个已激活的 Python 环境中执行。JINX 会把运行 `jinx install` 的确切解释器写入生成的 `/jinx` 技能，因此编辑器会使用安装依赖的同一环境。请保留该环境；移动或重建后请重新运行 `jinx install`。然后用编辑器打开文件夹，像往常一样写下请求。你无需自己输入 `/jinx`：`jinx install` 写入编辑器指令文件的规则会让编辑器对每条消息都调用它自己的命令 `/jinx`（§8），它也确实这样做。

**推荐的隔离安装。** 项目虚拟环境可避免系统 Python 的受管环境限制，并隔离 JINX 依赖。macOS/Linux：

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install git+https://github.com/machinegpt/agent
jinx install
```

Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install git+https://github.com/machinegpt/agent
jinx install
```

请从已激活的环境启动编辑器。如果 Windows 上 AGENTS.md 编辑器组（Codex CLI、OpenCode、Gemini CLI、Grok Build 或 Kimi Code CLI）使用 Git Bash，请运行 `jinx install --agents-shell bash`；Claude Code 的 shell 则单独通过 `--claude-shell` 选择。

`jinx install` 会设置以下内容，然后运行 `jinx doctor`：

| 位置 | 内容 |
| :--- | :--- |
| `.agent/` | 运行时（`jinx.py` 和 `src/jinx/`）以及 JINX 许可协议文本（`LICENSE.md` 及其译本）；JINX 的运行状态、轮次文件与教训会在工作过程中出现在这里 |
| `CLAUDE.md`、`AGENTS.md`、`GEMINI.md` | JINX 规则，每个编辑器一个指令文件（Claude Code 读取 `CLAUDE.md`，Codex CLI、OpenCode、Grok Build 与 Kimi Code CLI 读取 `AGENTS.md`，Gemini CLI 读取 `GEMINI.md`），位于 `<!-- JINX:BEGIN … -->` 与 `<!-- JINX:END -->` 之间；它们周围的文字仍归你所有 |
| `.claude/skills/`、`.agents/skills/` | 命令 `/jinx`（`jinx/` 技能）以及 JINX 附带的其他技能 — `find-skills/`、`skill-creator/` 和受信任的引导技能 `skill-preparer/` — 两个文件夹中都有。Claude Code 读取第一个文件夹；Gemini CLI、Codex CLI、OpenCode、Grok Build 与 Kimi Code CLI 读取第二个 |
| `.gitignore` | 让运行状态不进入 git 的几行，位于 `# >>> JINX >>>` 与 `# <<< JINX <<<` 之间 |

**`/jinx` 是什么。** 它是编辑器自己的命令，由编辑器调用，而不是由你调用。它按原样接收你的消息，并返回 JINX 打印的内容。在 Claude Code 中，技能自己运行运行时：模型不写任何 shell 命令，你的消息也无需转义（引号、`$`、反引号和任何语言都会原样送达）。Codex CLI、OpenCode、Gemini CLI、Grok Build 和 Kimi Code CLI 无法为技能运行命令，因此它们的技能副本会告诉模型该运行哪条命令（以及如何为 bash 或 PowerShell 给你的消息加引号）。

`jinx doctor` 可随时运行：它会检查 Python、`pyyaml`、`pydantic` 和 `filelock`，确认运行时可加载且 `/jinx` 可正常调用，检查每个编辑器的规则与 `/jinx` 命令是否为当前版本，并将两个编辑器目录中的内置支持技能快照与 `prompts.yaml` 中的规范提示词进行比对。缺失或过期的快照会显示准确的修复路径；`jinx install` 会更新由 JINX 管理的副本，并将人工修改过的文件保留在 runtime 旁边，命名为 `.new`。此外还会检查 git 和 `PATH` 中的编辑器，并指出需要修复的内容。`jinx install` 结尾会给出同样的报告（`JINX is ready`）。
同一项目中的并发 `jinx install` 和 `jinx doctor` 会通过 `.agent/.install.lock` 串行执行，避免 runtime、manifest 和技能文件更新互相覆盖。默认等待 180 秒，可通过 `JINX_INSTALL_LOCK_TIMEOUT_S` 调整；超时后命令会安全退出并提示重试。

**更新。** `python -m pip install --upgrade git+https://github.com/machinegpt/agent`，然后再次运行 `jinx install`。安装之后被改动过的文件（被你改动，或被 JINX 改进自身源码时改动）不会被覆盖：新版本会以 `<文件名>.new` 的形式写在它旁边，`jinx install --force` 才会替换它。你编辑过的规则块或技能同样会被保留（新版本留在 `.agent/` 中，例如 `.agent/CLAUDE.md.new`）。JINX 运行进行期间，`jinx install` 会拒绝更新运行时（`--force` 可覆盖该拒绝）。

**Windows。** 默认情况下，`jinx install` 会为两个编辑器技能组生成 PowerShell 命令。若 Claude Code 使用 Git Bash，请使用 `jinx install --claude-shell bash`；若 AGENTS.md 编辑器组使用 Git Bash，请使用 `jinx install --agents-shell bash`。

**如果行不通**
- *找不到命令、出现 `externally-managed-environment`（Debian、Ubuntu、Homebrew），或没有 `python`（macOS）：* 使用上面的虚拟环境安装步骤。如果你的 Python 发行版没有包含 `venv` 或 `pip`，请先安装系统包 `python3-venv` 和 `python3-pip`。确保从同一个激活环境启动编辑器。
- *`jinx` 已安装但不在 `PATH` 中（Windows 上常见）：* `python -m jinx.install install`（或 `py -m jinx.install install`）。
- *从源码克隆安装：* `git clone https://github.com/machinegpt/agent`，然后使用同一个 Python 执行 `python -m pip install -e ./agent` 和 `jinx install /你的/项目路径`。仅设置 `PYTHONPATH` 不会安装 JINX 所需的 PyYAML、Pydantic 和 filelock。

**或者让编辑器来做。** 告诉它：*“在这个项目里安装 JINX：运行 `python -m pip install git+https://github.com/machinegpt/agent`，然后运行 `jinx install`，并修复 `jinx doctor` 报告的所有问题。”* 它会按你的操作系统调整这些命令。

---

## 1. 核心架构与进程间通信（IPC）

JINX 是一个智能体运行时，被设计为在宿主环境（如 IDE、命令行编辑器或企业级编排器）内部运行。JINX 运行时本身不具备独立的网络访问能力，也不包含与外部服务的直接集成；所有模型调用、文件操作与命令执行请求均通过文件交由宿主编辑器代为完成。

运行时仅使用**单一的基于文件的 YAML IPC 传输**。每次调用 `/jinx` 只推进一次状态机，并在 `.agent/` 中交换块样式 YAML 请求、响应和运行状态文件。

**一个代理群，独立会话。** 每个嵌套启动都会继承父会话的协作房间，即使启动它的是加入现有房间的辅助代理。每个代理仍保留自己的 transcript、运行状态、收件箱和 IPC 文件；房间看板、`to: room` 邮件及文件租约则由整个团队共享。每轮模型调用开始时，每个成员都会收到共同任务、房间成员、工作分配和 split 队列进度的精简实时快照。宿主并行驱动就绪的工作代理，协调者负责整合变更并验证整体结果。

### 1.1 基于文件的 IPC（默认）

每次 `/jinx` 调用都会完成状态机的 **恰好一次状态转移**，随后进程退出。宿主只需不带任务参数再次调用它，整个循环即可继续推进。全部连续性信息都保存在磁盘上，因此运行时能够承受宿主重启、编辑器崩溃以及任意进程返回码。

该通道由三个文件构成，路径均相对于 `.agent/` 目录解析：

| 文件 | 写入方 | 用途 |
| :--- | :--- | :--- |
| `.agent/jinx_request.yaml` | JINX | 请求宿主执行的动作 |
| `.agent/jinx_response.yaml` | 宿主 | 该动作的执行结果 |
| `.agent/jinx_run_state.yaml` | JINX | 轮次计数、工具调用深度、消息历史以及 `waiting_for` 指针 |

> **多个编辑器同时工作。** 默认情况下，每次运行都在自己的*会话*中，拥有这些文件（以及 `JINX.yaml`）各自的一份，位于 `.agent/ipc/sessions/<sid>/` 下，因此同一项目中的两个编辑器不再互相覆盖对方的请求和响应。每次调用都会打印一行 `[JINX_SESSION] id=… request=… response=… resume="…" [others=N]`，给出确切的路径、下一步要运行的确切命令，以及有多少个其他会话在运行。设置 `JINX_SESSIONS=0` 即可恢复本节所述的 `.agent/` 中那一套共享文件（此时同样会打印该行，其中 `id=-`）。没有打印该行的调用没有启动运行：原因在 stderr 中，或者（JINX 拒绝该次启动时）在 stdout 的 `[JINX_REFUSED]`、`[JINX_BUSY]` 或 `[JINX_CLOSED]` 行里（退出码依次为 `3`、`3` 和 `1`；见 §1.3「嵌套运行」）。参见 §1.3。

`stdout` 仅输出便于阅读的进度标记（`[JINX_WAITING]`、`[JINX_COMPLETE]`、`[JINX_DEADLOCK]`）；所有结构化诊断信息均通过 `jinx.cli` / `jinx.runner` 日志器输出到 `stderr`。

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {"darkMode": true, "background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart LR
    classDef sub fill:#161b22,stroke:#30363d,stroke-dasharray: 3 3,color:#c9d1d9;
    classDef state fill:#21262d,stroke:#30363d,stroke-width:2px,color:#e6edf3;
    classDef yaml fill:#161b22,stroke:#30363d,stroke-width:2px,color:#c9d1d9;

    subgraph JINX["JINX Agent Runtime（子进程，每次调用一次状态转移）"]
        direction TB
        SM["状态机与协议<br/>(runner.py — run_file_ipc)"]:::state
        DB[("认知状态<br/>(.agent/JINX.yaml)")]:::yaml
        SM <-->|"读取 / 写入状态"| DB
    end
    style JINX fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph IPC["File-IPC 通道（.agent/）"]
        direction TB
        REQ["jinx_request.yaml"]:::yaml
        RSP["jinx_response.yaml"]:::yaml
        RUN["jinx_run_state.yaml"]:::yaml
    end
    style IPC fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph HOST["宿主 IDE / CLI 编辑器（父进程）"]
        direction TB
        EXE["工具执行引擎<br/>(bash_exec / 文件操作)"]:::sub
        LLM["外部 LLM 网关<br/>(API 密钥与推理)"]:::sub
    end
    style HOST fill:#0d1117,stroke:#30363d,color:#e6edf3

    SM ==>|"写入请求 + run state"| REQ
    RUN -.->|"恢复指针"| SM
    RSP ==>|"写入结果"| SM
    REQ ==> HOST
    HOST ==>|"执行后写入响应"| RSP
```

#### 请求契约 —— `type: llm_generate`

```yaml
type: llm_generate
system: "You are JINX, a single-agent cognitive loop..."   # prompts.SYSTEM_PROMPT
messages:                                                   # 已裁剪的历史记录，详见下文
  - role: user
    content: "ROUND 1 (at least 10 rounds required before exit is considered)\nCURRENT STATE:\n..."
tools:                                                      # tools.tool_schema()；触发深度上限恢复时为 []
  - name: bash_exec
    description: Execute a bash or shell script in the environment.
    input_schema:
      type: object
      properties:
        script:
          type: string
          description: The script to execute
      required:
        - script
  - name: file_read
    description: Read the contents of a file.
    input_schema:
      type: object
      properties:
        path:
          type: string
          description: Path to the file
        start_line:
          type: integer
          description: Optional 1-indexed starting line to read (inclusive)
        end_line:
          type: integer
          description: Optional 1-indexed ending line to read (inclusive)
      required:
        - path
  - name: file_write
    description: Write or overwrite a file with new content.
    input_schema:
      type: object
      properties:
        path:
          type: string
          description: Path to the file
        content:
          type: string
          description: The full content to write
      required:
        - path
        - content
processed_tool_use_ids:  # 已执行的调用 ID，供编辑器侧去重
  - call_00
  - call_01
tool_result_cache: {}                        # llm_generate 不会执行或重放工具结果
retry: false                                  # 因等待超时而重新下发时为 true
```

**宿主应返回的响应：**

```yaml
content:
  - type: text
    text: "Analyzing codebase structure."
  - type: tool_use
    id: call_123
    name: bash_exec
    input:
      script: pytest tests/test_state.py
```

`content` 字段也允许直接以普通字符串给出，JINX 会将其归一化为单个 `text` 块。任何缺少 `id`／`name`，或 `input` 不是对象的 `tool_use` 块都会被拒绝，并以 `tool_result` 错误的形式回传给模型，而不会导致本轮异常中止。

#### 请求契约 —— `type: tool_calls`

```yaml
type: tool_calls
calls:
  - id: call_123
    name: bash_exec
    params:
      script: pytest tests/test_state.py
processed_tool_use_ids:  # ledger 中保留较早已执行的调用
  - call_00
  - call_01
tool_result_cache: {}
tool_execution_cache: {}
retry: false
```

`processed_tool_use_ids` 会继续携带较早已执行的调用 ID。不过，`tool_calls` 中的两个缓存只保留当前 `calls[]` 所含 ID 的条目：新的 `call_123` 尚未缓存，因此首次发送时两个缓存都为空。结果被可靠持久化后，若同一过期请求再次下发，`call_123` 可能同时出现在两个缓存中；此时宿主必须重放结果，而不能再次执行副作用。`llm_generate` 请求只携带空的 `tool_result_cache`，且不包含 `tool_execution_cache`。

**宿主应返回的响应：**

```yaml
results:
  - tool_use_id: call_123
    content: "59 passed in 0.14s"
```

工具结果还可以携带执行元数据：`executed: false`、`blocked: true`、`synthetic: true`，或 `status: blocked|refused|denied` 表示宿主没有实际分派该命令。这些字段必须与 `content` 分开：拒绝文本仍会传给模型，但不会被计为已执行的命令或验证。不要根据输出文本前缀判断拒绝，因为真实命令也可能打印相同文本。为保持向后兼容，缺少这些字段时仍默认视为已执行；因此宿主在未运行工具而自行生成拒绝结果时，应明确设置 `executed: false`。实际运行后返回错误的命令仍算已执行。

#### 运行状态契约 —— `jinx_run_state.yaml`

```yaml
rnd: 7
tool_depth: 2
waiting_for: llm_generate      # llm_generate | tool_calls
min_rounds: 10
rounds:  # 可选的自适应轮数账本，见阶段 IV
  declared: 2
  dead: 1
  last_fail: 3
updated_at: 1758901234.5       # epoch 秒，每次状态变更都会更新
processed_tool_use_ids:  # 可选字段，详见下文
  - call_00
  - call_01
history:                       # 最近消息的有界窗口
  - role: user
    content: "ROUND 7 ..."
  - role: assistant
    content:
      - type: text
        text: "..."
```

恢复运行时，运行器恰好要求五个键 —— `rnd`、`tool_depth`、`history`、`waiting_for` 与 `min_rounds` ——
缺少其中任何一个都会被判定为无效的运行状态。`updated_at` 在每次写入时都会打上时间戳，并用于判定
等待是否超时。`rounds` 是可选的自适应轮数账本（几个整数加上最多 48 条的调用记忆，因此无论任务运行
多久，运行状态都保持固定大小）。它在读取时会被校验：旧的、被截断的或手工编辑过的运行状态只会得到
一个空账本，而不会崩溃。

`processed_tool_use_ids` 是**可选且临时**的字段。运行器在处理工具结果后，会把每个已执行的
`tool_use_id` 追加到该字段，并在构建下一个请求时将其读回；但新的 `llm_generate` 请求会在不包含该
字段的情况下重写运行状态。因此宿主应把请求中的 `processed_tool_use_ids` 视为权威来源，而运行状态中
的副本仅用于在等待超时时重新下发请求的场景下恢复上下文。

`history` 是一个**有界窗口**，而不是完整记录。循环能够跨越进程边界，是因为每一轮都会重新加载该窗口；窗口会跳过开头的 `tool_result` 块，并裁掉结尾悬空的 `tool_use` 块，因此模型不会收到孤立的工具结果（`compact_history_for_request`）。这里有两个独立的窗口大小：run state 保留最新的 `JINX_HISTORY_PERSIST_WINDOW` 条消息（默认 **16**），每个 `llm_generate` 请求发送最新的 `JINX_HISTORY_WINDOW` 条（默认 **10**）。如果最新的 `ROUND` / `CURRENT STATE` 锚点位于该尾部窗口之前，运行时会额外保留这一条锚点；最近消息尾部仍受原上限约束，因此窗口最多只增加一条锚点。这可防止工具密集型轮次只剩工具结果、却丢失解释这些结果的当前任务。其他被丢弃的消息不会重新读回：退出与死锁检测使用 `JINX.yaml` 中的评分历史，工具分发只需要最近的调用，因此 run state 保持有界，不会随着轮数增长。窗口被截断时，提示词会附上一行说明省略的消息数量，避免模型误把窗口当成完整会话。
每个请求还受 `JINX_CONTEXT_BUDGET_CHARS`（默认 **28,000**）的完整序列化消息预算限制，其中包括最新的 swarm/mail runtime 数据。运行时保留最新轮次锚点，优先删除最旧的完整交互，然后压缩过大的工具输入/结果及叙述文本块。压缩同样覆盖结构化列表和映射，包括数字数组与短字符串数组；系统保留有界的头尾样本，并添加明确的 `__jinx_omitted_*` 标记。此类样本**不代表完整证据集**：若省略的细节会影响结论，Agent 必须检查源文件或重新运行工具。`tool_result` 不会脱离对应的 `tool_use` 单独发送；面向模型的压缩不会改写持久任务状态、源文件或重试缓存。

#### 等待超时后的恢复机制

若 `jinx_run_state.yaml` 存在而 `jinx_response.yaml` 不存在，说明宿主未能应答。此时 JINX 调用 `_is_run_state_stale()`：只有当 `updated_at` 与 `jinx_run_state.yaml` / `jinx_request.yaml` 的修改时间 **同时** 超过 `JINX_BACKGROUND_WAIT_TIMEOUT`（默认 `30` 秒）时，才判定为超时。超时的运行会以 `retry: true` 重新下发同一请求，并附带扩充后的 `processed_tool_use_ids`，使宿主返回已保存的结果而非重复产生副作用；未超时的运行则以退出码 `1` 结束，等待宿主重试。

#### 清理与信号处理

`SIGINT`、`SIGTERM` 与 `SIGHUP` 在导入阶段即被捕获；处理器会删除全部三个 IPC 文件，并通过 `os._exit(1)` 终止进程。正常退出时，无论成功、检测到死锁还是触达硬上限，都会调用 `clean_up_ipc_files()`，因此过期的运行状态永远不会阻塞下一次会话。

### 1.2 仅支持 YAML 的运行时

系统只支持基于文件的传输。宿主读取 `.agent/jinx_request.yaml`，执行请求的操作，并写入 `.agent/jinx_response.yaml`；JINX 将续运行状态保存在 `.agent/jinx_run_state.yaml`。启用会话时，每个会话会在 `.agent/ipc/sessions/<sid>/` 下拥有独立文件副本。新的 IPC 文档和常规运行时写入均采用 block-style YAML；严格加载器会拒绝重复映射键和非空 flow 风格集合。少数明确指定的旧版读取路径会为兼容性接受已有的 flow-style YAML，但该例外不会改变写入格式。安装器还有一项范围严格的迁移规则：当 `.agent/.installed.yaml` 不存在时，可以将旧版 `.agent/.installed.json` 作为迁移输入读取并写出 YAML 清单，但绝不会写入 JSON。系统没有备用流式协议、JSON-RPC 传输或 `--ipc` 传输切换开关。

#### 技能准备与就绪状态

当可复用流程能实质改善结果，或用户明确要求使用某个技能/流程时，任务才使用领域技能；只有在用户未要求技能且不存在可复用流程时，问候、简单问答、单步转换和一次性任务才无需技能。不要仅为了通过门控而搜索、下载或创建技能。实际使用技能时，除受信任的引导技能 `skill-preparer` 外，项目技能必须先完成共享准备流程。编辑器命令 `/jinx` 是启动入口，不属于任务技能，也不纳入此注册表。运行时会扫描 `.agents/skills/` 与 `.claude/skills/` 下的项目技能，将其生命周期保存在 `.agent/skills.yaml`，并让所有会话看到同一份注册表。只安装在用户全局编辑器目录中的技能必须先复制到上述某个项目目录，JINX 才能管理它们。注册表状态包括 `needs_preparation`、`preparing`、`ready`、`blocked` 和 `missing`：新建、用户提供、下载或修改过的技能进入 `needs_preparation`；取得有效 Claim 后进入 `preparing`；只有已验证的 fingerprint 匹配时才为 `ready`；机械校验失败时为 `blocked`；技能目录不存在时为 `missing`。仅仅存在 `SKILL.md` 并不代表该技能已获准使用。读取或编辑技能内容之前，Agent 必须先取得 Claim。JINX 不仅控制 `file_read` 和 `file_write`，还会检查显式 shell 读取与下载命令是否触及技能路径。

使用技能前，Agent 运行 `python .agent/jinx.py --skills status`。准备流程要求通过 `python .agent/jinx.py --skills claim <name> --agent <session-id>` 取得独占租约，使用 `skill-preparer` 对技能进行完整审计并适配 JINX，然后通过 `--skills complete` 提交 YAML 证据报告。报告必须列出检查过的每个文件；运行时会将该清单与实际目录树对比，并独立检查 frontmatter、本地链接、Python/YAML 文件以及目录树限制。随后，注册表会根据相对路径和规范化文件内容记录 SHA-256 指纹。任何后续内容变更都会自动撤销就绪状态；文件权限位和检出时的换行格式不影响指纹。注册表由运行时维护；直接修改 `.agent/skills.yaml`，或在没有有效租约时修改技能文件，都会被拒绝。其他 Agent 可以看到尚未完成的准备由谁持有，因此不得使用或编辑该技能。Runtime 只有在成功完整读取当前 `SKILL.md` 后才记录领域技能已使用；部分读取、空结果或与文件内容不匹配的结果均不计入（仅当移除编辑器行号前缀后能还原文件原文时，才忽略这些前缀）。对于没有可复用流程的任务，只有在第 1 轮完成 task-audit 且所有要求均通过后，才可使用精确评分 `none - no reusable procedure applies; scope=<audited task phrases>; proof=<independent verification>` 结束；该评分必须保持单行且少于 200 个字符，被截断的内容不计入。

`skill-preparer` 是唯一受信任的引导例外；它的存在是为了让其他技能能够在激活前完成准备。

### 1.3 同一项目中的多个会话

多个编辑器可以同时在同一个项目里驱动 JINX（两个 Claude Code 窗口，或为每个任务各启动一个编辑器的编排器）。若没有协调，它们会共用同一个请求文件、同一个响应文件和同一个 `JINX.yaml`，后启动的编辑器会毁掉先启动者的运行。启用会话（file-based YAML IPC 的默认行为）后，每次运行都有自己的目录，各会话通过普通文件相互协调：**没有数据库、没有守护进程、没有网络；只有 `.yaml` 文件和 `.mbox` 邮件文件**，原子写入，依赖标准库、PyYAML、Pydantic 和 `filelock`（轮次文件由项目本来就在使用的 `git` 生成）。这些编辑器运行在同一台计算机上，文件位于同一目录树中，几乎所有需要的同步都靠重命名或硬链接完成（例外情况见下文的 *同步* 一段）。

| `.agent/ipc/` 下的路径 | 用途 |
| :--- | :--- |
| `sessions/<sid>/jinx_request.yaml`、`jinx_response.yaml`、`jinx_run_state.yaml`、`JINX.yaml` | §1.1 与 §3 中的文件，每个会话一套。若 `.agent/JINX.yaml` 存在，新会话从它开始 |
| `sessions/<sid>/card.yaml` | 在线卡片：任务、房间（团队）、轮次、状态、心跳、持有的路径、上一轮尝试的内容（`doing`）、最近几轮改动的文件（`touched`）、调用它的编辑器的指纹（`who`）、可选的 `JINX_EDITOR` 标签，是否有 shell 批次在运行（`shell`、`shell_ended`）、会话在等待什么（`waiting`）、它是在哪个运行之内启动的（`parent`、`root`、`depth`、`via`）、旧版 `limits` 字段（仅为读取旧卡片而保留，不再生效），以及它是如何结束的（`ended`、`closed_by`、`closed_at`） |
| `sessions/<sid>/.step.lock` | 一次调用在推进该会话期间持有的操作系统锁，使两次调用不会在同一时刻推进它（见「嵌套运行」） |
| `sessions/.admit.lock` | 一把操作系统锁：它串行化新会话卡片的创建，确保并发启动先后发布完整卡片（见「嵌套运行」） |
| `sessions/<sid>/mail.yaml` | 已向模型展示过的内容（已显示的邮件、上次显示时的看板）以及进行中的草稿 |
| `sessions/<sid>/round.yaml` | 进行中的轮次：会话取得每个文件时该文件的内容（`--peek` 以此为比较基准），以及其 shell 批次的状态 |
| `sessions/<sid>/inbox/{new,cur,bad}/` | 发给该会话的邮件：多个写入者，一个读取者 |
| `sessions/<sid>/outbox/` | 编辑器写下、由运行器投递的草稿；`sent/` 与 `rejected/` 保存结果 |
| `sessions/<sid>/rounds/NNNN.mbox` | 一个已关闭轮次的改动，格式为 `git format-patch` 样式的一封邮件：用 `git am` 即可应用 |
| `sessions/<sid>/rounds/NNNN.yaml` | 它的记录：校验和、树 ID、文件、标记，以及模型对该轮的说明 |
| `claims/<key>/NNNNNNNN.yaml` | 路径上的写租约（lease）：每次所有者变更对应一个带编号的代文件 |
| `archive/<sid>-<time>/` | 已结束（或长期无响应）的会话，在其最后一次心跳七天后、后续会话启动时被移到这里；其轮次文件仍可读取 |

每个文件都带有 `jinx: 1`，即协议版本，因此不再需要单独的版本文件。整个目录都被 git 忽略，`.agent/export/`（`--export` 的输出，见下文）和各个 `notices/` 目录（self-patch 预检的结论，等待下一次提示词：每个会话目录内各有一个，`JINX_SESSIONS=0` 时则是 `.agent/notices/`）也是如此；它们都不算作某一轮所做的改动。默认的 scoped-learning 模式会将经验分散保存在 `.agent/lessons/sessions/<sid>.yaml`、`.agent/lessons/project.yaml`、`.agent/lessons/core.yaml` 以及 `.agent/lessons/index/` 下的有界分片中；每个文件都独立加锁并通过原子替换写入。旧版 `.agent/lessons.yaml` 仍作为兼容来源供读取，但除非设置 `JINX_SCOPED_LESSONS=0` 切换到旧版单账本路径，否则新经验不会写入该文件。

**启动与恢复。** 每个智能体都以同样的方式启动 JINX：`/jinx "<任务>"`。运行时为每次启动分配独立的会话和唯一的 ID（`s7f3a`），邮件、租约和轮次文件都以它为准，因此智能体无需追踪或记住自己是哪个会话。每次调用都会打印 `[JINX_SESSION] id=<sid> request=<路径> response=<路径> resume="<命令>"`，在有其他会话运行时还会带上 `others=<n>`；编辑器应当原样使用这些路径和这条命令。`JINX_SESSIONS=0` 时同样会打印该行（`id=-`，以及共享的 `.agent/jinx_request.yaml` 和 `.agent/jinx_response.yaml`），因此不必根据缺少该行去猜测模式：没有该行的调用没有启动运行，原因在 stderr 中，或者（JINX 拒绝该次启动时）在 stdout 的 `[JINX_REFUSED]`、`[JINX_BUSY]` 或 `[JINX_CLOSED]` 行里（见「嵌套运行」）；编辑器应报告它，而不是退回到共享文件。`--session <sid>`（或环境变量 `JINX_SESSION`）始终有效：它选择要恢复的会话，与任务同时给出时则为新会话命名（若 `JINX_SESSION` 指向一个已存在的会话——例如在以它启动的运行之内——它只是被继承下来，任务会以自己的 ID 启动一个新会话；`--session <sid>` 加任务指向已存在的会话仍是错误）。等待超时恢复、信号清理和完成（§1.1）分别适用于每个会话。

运行时还能识别调用方编辑器，因此即使有多个未完成的会话，命令也可以是不带参数的 `/jinx`。每次调用都会在会话的卡片上留下一个*指纹*：JINX 之上的进程（编辑器自身的进程、它的终端），以及标明终端窗格或窗口的环境变量（`CLAUDE_PID`、`TMUX_PANE`、`WT_SESSION` 等）。两次调用共有的标记会被保留；仅属于执行某条命令的 shell 的标记则被剔除。因此会话的第一次调用会打印 `resume="/jinx --session <sid>"`；当第二次调用显示出同一个编辑器、且这些标记足以在未完成的会话中唯一确定该会话时，打印出的命令就变成不带参数的形式，不带参数的调用即可找到自己的会话。匹配是严格的：只有调用方带有区分该会话与其他会话的*全部*标记时才会选中该会话，若其他会话的标记包含了这些标记则绝不选中。由同一个编辑器进程运行的两个会话（同一窗口的子智能体共用其进程和环境）无法区分，因此对它们打印出的命令保留 ID，不带参数的调用会以退出码 `1` 结束并列出未完成的会话，而不是去猜测。恰有一个未完成会话时，不带参数的调用会像以前一样恢复它。

**看板。** 运行器会自行、并尽可能简短地告诉每个模型还有谁在运行、在做什么；模型无需主动查看。单独运行的会话什么也收不到。有其他会话时，摘要（`llm_generate` 请求的最后一条消息，不计入历史）包含：

```yaml
mail:
  you: s7f3a
  others:                  # `team:` 列出加入本会话工作的会话
    s9c21: "r4 (reviewer) fixing the README table; holds README.md; on your files: runner.py"
  news:  # 仅在首次摘要之后，且仅在有变化时出现
    - "s9c21 now holds runner.py"
  use: 'mail: file_write .agent/ipc/sessions/s7f3a/outbox/<name>.yaml with to (<id>|room|*), ...'
```

每一行包含该会话的轮次、它的编辑器标签、其模型所说的上一轮尝试内容、它持有的内容，另外单独列出它持有或改动、且本会话最近持有、改动或读取过的文件。完整列表在首次、每当有会话加入或离开时、以及每三轮显示一次，使他人的动向保持更新；其间的变化仅以一行 `news` 出现，且仅当涉及本会话正在处理的文件时才出现，在任何请求中都会出现，让模型及时得知。没有变化时什么也不说，单纯的信息类消息会单独到达，不带列表。已结束的会话以一行文字离开看板（`s9c21 finished; changed README.md, runner.py`：其最近几轮的文件，最新的在前）；它的团队，即它所加入的宿主或加入它的协助者，还会收到一条带有其最近几个轮次文件路径的简短消息，其他会话则不会收到。由于模型只在携带摘要的那个请求中看到它，每条可能引发动作的摘要都以一行用法说明结尾（outbox 路径、邮件字段和 `--peek` 命令）；较长的说明每个会话只给出一次。

**查看另一个会话。** `/jinx --peek` 显示精简会话列表；`/jinx --peek --all` 会逐行列出所有工作中、静默和已完成的会话。`--peek <sid>` 打印该会话在做什么：每个改动了内容的轮次一行（文件、增删行数、模型的摘要），以及它在仍在运行的轮次中已改动的内容。`--diff` 追加改动本身——先是未完成的，然后是最新的几轮——并在 160 行处截断（每个文件 80 行）；`--full` 解除行数限制并列出所有轮次，但输出仍会在 400,000 个字符处截断（不带 `--full` 时为 12,000）。它读取该会话的卡片、轮次文件和 `round.yaml`，不写入任何内容；它不运行 self-patch 预检，也不导入运行器，因此与正在编辑 JINX 自身源码的会话并存也是安全的。已归档的会话同样可以查看。

**协助另一个会话。** `/jinx --join <sid> ["<任务>"]` 在 `<sid>` 的团队中启动一个新会话。它有自己的文件、轮次和租约，因此无法覆盖宿主的工作；它们共享的是邮件房间：`to: room` 会送达宿主和其他协助者，宿主会得知你已加入，第一个请求带有一份几行的简报（宿主任务的原话、它最近三轮及其文件、它持有的内容、它未解决的问题，以及 `--peek` 命令），而不是整段对话记录。不给任务时，协助者的任务是“help session `<sid>`”，并附上宿主的任务。

**嵌套运行。** 一次运行的工具调用可以再次启动 JINX：任务要求运行一个本身由 `/jinx` 驱动的程序，或者模型把一部分工作交给一个嵌套运行。过去文件里没有任何东西说明第二次运行位于第一次之内、两者是否仍然打开、由谁来关闭它们：两者都只是“未完成”的会话，一次运行可以无休止地再次启动自己，而一次结束的运行会让它启动的那些运行无人可报告。现在会话有了由运行时维护并强制执行的作用域：从第一次调用起保持打开，直到被关闭——只关闭一次，并记录是如何、由谁关闭的；在另一个运行之内启动的运行会被记录为它的子运行。这一切都存在于卡片和代码里；只有「代价」一项中所述的两种情形，模型才会读到相关内容。

* **打开与关闭。** 会话在租约期内有消息时为打开（open），心跳过期后为失联（lost），卡片记载它已结束时为已关闭（closed），其目录被归档后为已消失（gone）。卡片记录它如何结束（`ended`：`complete`、`deadlock`、`hard_cap`、`aborted`、`cancelled`、`orphaned` 或 `lost`）、由谁结束（`closed_by`：`self`、`parent:<sid>`、`user` 或 `sweep`）以及何时结束（`closed_at`）。已关闭的会话不能再恢复，无论它还剩下什么文件（进程在标记卡片与删除文件之间被杀死，也不会让它复活）：它的请求、响应和运行状态文件会被删除，`--session <sid>` 会打印 `[JINX_CLOSED] …` 并以退出码 `1` 结束。`--peek` 和看板会说明它是如何结束的（`s4700 orphaned (in s47fd)`）。
* **溯源。** 在另一个运行之内启动的运行，卡片上从第一刻起就带有 `parent`、`root`、`depth`（子运行为 1）和 `via`，它的 `[JINX_SESSION]` 行以 `parent=<sid> depth=<n>` 结尾。JINX 只在证据确凿时才会自己找出父运行：恰好有一个存活的会话在等待工具批次（卡片上 `waiting: tool_calls`；批次从它的请求文件读取，宿主在执行批次前删除了请求时则从运行状态读取），且该批次里的某个 `bash_exec` 既启动了 JINX（`jinx.py`、`jinx-cli`、`jinx.cli`），又包含新任务的字词（只比较字母和数字，忽略大小写，至少 12 个）。出现两个候选、任务太短而无法与其他文本区分，或脚本中看不到该任务时，都不会得到父运行：该运行仍会作为独立会话登记在项目中。字词是在命令的整个脚本里查找的，而不只是启动命令的参数，因此脚本在自己的变量里保存的任务也能找到；代价是，若脚本在另一个任务的启动旁边恰好有同样的字词，它可能被当作那次启动的父运行（仅当它是唯一的候选时）。知道得更清楚的调用方可以直接说明：`--parent <sid>`（该会话不能已关闭），或在命令的环境中设置 `JINX_PARENT=<sid>`；后者只在该会话存活且正在等待它的工具批次时才算数，因此遗留在 shell 中的值不会关联任何东西。
* **无数量上限的代理群。** JINX 不对子会话数量、项目总会话数量或嵌套深度设置数值上限。旧版 `protocol.scope`、卡片中的 `limits` 以及 `JINX_MAX_CHILDREN`、`JINX_MAX_DEPTH`、`JINX_MAX_SESSIONS` 环境变量都不能重新引入此类上限。唯一保留的保护是拒绝与祖先任务完全相同的任务，以避免任务无限递归地启动自身；它不会限制独立任务或同级代理的数量。每个启动都有自己的会话目录和步骤锁，子会话会随父会话结束。并发启动通过 `sessions/.admit.lock` 排队，直到每张新卡片都已写入；等待没有超时，因此大批量启动不会绕过会话协调。被拒绝的启动不会创建任何内容，只打印一行 `[JINX_REFUSED] <问题所在，以及应改做什么>`，不包含 `[JINX_SESSION]` 行，并以退出码 `3` 结束。
* **一次只走一步。** 一次调用在向其会话写入任何内容之前获取操作系统锁 `sessions/<sid>/.step.lock`，并在推进会话期间持有它，因此两次调用（同一会话被恢复了两次，或某批次中的命令恢复了正在为它运行的会话）不会都读取同一个运行状态、各写一个后继状态。第二次调用打印 `[JINX_BUSY] …`，什么都不改，并以退出码 `3` 结束。持有者终止时由系统释放该锁；根本不可能存在的锁不算被任何人持有：调用会警告并继续。
* **结束。** 一个运行在它启动的运行仍然打开时已准备好退出，会被拦下一轮（计数记在它的卡片上；循环的最后一轮不拦，使退出始终可达），下一轮的提示词带有一行：`[scope] Runs you started are still open: s4700 ("Create file child_out.txt con…"). Take each to its end (/jinx --session <id>) before you finish: what is open when this run ends is closed with it.` 之后运行结束，并关闭其内部仍然打开的运行，以及这些运行之内的运行，最深的先关：运行已完成时为 `orphaned`，被中途截断（中断、信号、错误）时为 `cancelled`。它们的请求、响应和运行状态文件被删除，租约被释放。已被推进到结束的子运行不会被动。此刻有某次调用正在推进的子运行不会在一步中间被切断，在其父运行关闭前一刻才被接纳的子运行也已经没有可以汇报的上层运行：它们各自会在下一次调用时发现这一点，在那里与其余的一样以 `orphaned` 或 `cancelled` 结束（连同其内部的运行），并打印 `[JINX_CLOSED] …`（退出码 `1`）。若之后无人驱动它，下面的清扫会把它关闭。
* **被放弃的运行。** 子运行在 `max(1 小时, 四个租约期)` 内无人驱动，而它所在的运行也已不活着（已关闭、失联或消失）时，会在下一个会话启动时由 `sweep` 以 `lost` 关闭；每个候选在关闭前都会在它自己的步骤锁之下被再问一次，因此自名单列出之后被驱动过（或其父运行有过动静）的子运行不会被动。不是在另一个运行之内启动的会话不会被清扫：它照旧在七天后归档。
* **`--close`。** `/jinx --close <sid> [<sid> ...] [--force]` 关闭指定的会话及其内部的运行，不运行任何东西（`cancelled`，由 `user` 关闭），用于已经没有人来结束它们的情形。仍然活着、或内部有活着的运行的会话需要 `--force`，免得误敲的命令把运行从它的编辑器手里夺走；已失联的则不需要。在 `JINX_SESSIONS=0` 且不给 id 时，它关闭那唯一的共享运行。它打印 `[JINX_CLOSED] id=<sid> ended=cancelled [with=<ids>]` 并以 `0` 退出；被拒绝，或有会话正被推进而无法关闭（`busy=<ids>`）时，以 `1` 退出。与 `--peek`、`--export` 一样，它先于 self-patch 预检、也先于导入运行器而被处理。
* **共享文件。** 在 `JINX_SESSIONS=0` 下，由某个工具批次启动的运行会替换正在等待这个批次的运行，因为两者使用同一套文件。当共享文件中的运行正在等待一个不足一个租约期之前发出的工具批次时，新任务会被拒绝（`[JINX_REFUSED]`，退出码 `3`）；`--close --force` 会结束该运行，使任务得以启动（拒绝信息会指出这一点；通过 `/jinx` 输入时写法相同；与任务一起作为参数给出的 `--force` 则一步替换它，一如既往），更早的运行不经询问就被替换，恢复调用则永远不会被拒绝。嵌套运行需要会话，而会话是默认开启的。
* **代价。** 对于内部没有运行的会话，系统提示词、摘要和任何请求中都不会增加任何内容：它的请求与以前逐字节相同，额外的文件操作只是一两把锁（会话的步骤锁，以及启动请求的准入锁）和卡片上的几个字段。作用域现在只用于追踪父子关系和关闭嵌套运行：模型会看到仍未结束的子会话 `[scope]` 提示，以及因重复祖先任务而拒绝启动的消息；不再申请子运行数量或深度配额，因为这些数值上限已不存在。在有多个会话的项目里，看板还会标出父运行和子运行（`r3 parent …`、`r2 child …`），并写明从外部被关闭的会话是如何结束的（用 `s9c21 cancelled`、`orphaned` 或 `lost` 取代 `finished`；其他任何结束方式仍写作 `finished`）；单独运行的会话看不到其中任何一项。

**邮件。** 编辑器通过 `file_write` 把 YAML 草稿写入自己的 outbox 来发送消息（摘要中的 `use` 行指明了目录）：

```yaml
to: sf0d0                # 会话 id（或其列表）、'room' 表示团队、'*' 表示所有其他会话
kind: ask                # tell | ask | reply | patch | conflict | ack | nack
summary: Which file should I leave alone?    # 单行，不超过 160 个字符
needs: reply             # none（默认）| ack | reply
re: sf0d0-3              # 仅当本消息是对那条消息的回复时填写
thread: sf0d0-1          # 可选：发起这段对话的消息
ttl: 3600                # 可选：未读消息的有效秒数（10 到 604800；默认 3600）
body: |                  # 可选；整条消息不超过 64 KiB
  Free text or structured data.
refs:                    # 可选附件（最多 20 个），每个恰好包含 `patch` 或 `file` 之一
  - patch: sessions/sf0d0/rounds/0003.mbox   # .agent/ipc 内的路径
    touches:
  - README.md # 可选，同样可选的还有 `sha256`（64 位十六进制数字）、`size` 和 `round`
```

发件人、id 和时间由运行器填写，因此草稿无法冒用他人身份发送。运行器校验草稿并原子地投递：消息先以隐藏名称写入，再链接到收件方的 `inbox/new/`，读取者因此绝不会看到写了一半的文件；读取者通过重命名来取走它，因此两个读取者不可能都拿到。草稿会移入 `sent/`，或连同原因移入 `rejected/`，原因只向作者显示一次（发给已结束会话的草稿同样会被拒绝，并指向 `--peek <sid>`：没有人会读到它）。未读邮件一到就会显示在**摘要**中（见*看板*）；要求回复的消息最多显示三次，而回复它（`re:`）即视为确认。单独运行且没有邮件的会话，提示词中不会增加任何内容，因此单编辑器使用不会产生额外 token 开销。邮件是来自另一个智能体的信息，绝不是用户的指令；摘要在每条消息中都会这样说明。

**写租约。** 编辑器写入文件之前，运行器会为该会话申请该文件的租约。一个路径同一时刻只有一个持有者；对已被持有的路径写入会被拒绝，并附带指明持有者的消息，编辑器可以给持有者发邮件、先做别的事，或者等待。只要持有者的心跳是新鲜的（`JINX_LEASE_S`），租约就有效；持有者已死时，下一个申请者接手该路径，并且每个代文件都带有 fencing 编号，以便识别前任持有者迟到的写入。如果文件在编辑器上次读取或写入之后发生了变化，写入同样会因过期而被拒绝；释放租约时会记录文件被留下时的状态，它是下一位持有者那一轮的起点。租约在写入被派发之前检查一次，并在编辑器报告写入完成后再检查一次；写入本身由编辑器执行，因此在租约失效时已经在进行的写入无法被阻止，只能事后识别：编辑器会被告知重新读取该文件，且该轮次会被标记为 `lost_claims`。在其他会话运行期间，对 JINX 自身源码（`.agent/src/jinx`）的 `file_write` 会被拒绝，因为 self-patch 闸门是把整个源码树与同一份基线比较的。改动该目录树的 `bash_exec` 不会被拒绝：它在该批次结束后才被发现，并提示编辑器撤销该改动或确保其完整。shell 命令中只有会抹掉其他会话未提交工作的那些才会被拒绝（`git reset --hard`、`git clean -f`、`git stash`、`git checkout -f` / `git checkout .` 以及 `git restore .`），前提是其他会话还活着。

**轮次文件。** 一个改动了文件的轮次关闭时，运行器会并排写下两个文件：`rounds/NNNN.mbox` 和 `rounds/NNNN.yaml`。`.mbox` 是以 `git format-patch` 样式写成的一封邮件，内容就是这次改动（`From <tree> Mon Sep 17 00:00:00 2001`、`From: JINX <sid@jinx.invalid>`、`Date`、`Subject: [PATCH] <模型所说它做了什么>`（该文本为空，或以 `git am` 会去掉的内容开头，如 `[`、`:`、`Re:` 时，改用 `JINX session <sid>, round <n>`）、`Jinx-Session` 与 `Jinx-Round` 两个尾注、diffstat 以及 `git diff --binary`），因此 `git am` 能把它变成一次提交。`.yaml` 是它的记录：

```yaml
jinx: 1
kind: round
session: s7f3a
round: 3
closed: 1793412176.174        # 该轮关闭的时间（自纪元起的秒数）
summary: Fix the README table
patch: 0003.mbox
sha256: 3b7e…                 # .mbox 的校验和，所有行尾均按 LF 计算
size: 710
base: 50c344ee…               # 该轮之前文件的 git 树
tree: 778f8bd7…               # ……以及该轮关闭时的树
touches:
  - README.md
head: 5480bcec…               # 该轮开始时项目所在的提交：应用该轮的检出点
evidence:                     # 仅包含模型自己对该轮所说的内容
  passed: 2/2
  all_pass: true
```

`evidence` 携带结论（`passed`、`failed`、`all_pass`），以及模型给出的 `hypothesis`、`prediction_check` 和 `cause`（如有）。无法被准确归属的轮次会在两个文件中都加上标记（一条 `Jinx-…` 尾注和一个键）：`shell_unattributed`、`includes_unrecorded`、`lost_claims` 或 `shell_unrecorded`。差异取自两棵 git 树之间，这两棵树分别由该轮之前文件的记录状态和该轮关闭时的状态构建。同一个文件的各轮次首尾相接，因此按顺序应用它们即可重现该文件：一个轮次可以被重放、审阅或撤销，而不触及仓库历史。校验和是对行尾规范化后的文件计算的，所以被 Windows 编辑器重新保存过的轮次文件仍能通过校验，而任何其他改动都会被发现。差异始终使用同一种固定格式，即带有 `a/` 和 `b/` 前缀的 `git diff --binary -M -U3`，不受使用者的 git 设置（`diff.noprefix`、`diff.context`、textconv 过滤器、`GIT_DIFF_OPTS`）影响，因为格式决定了 `git apply` 能否读懂它。模型写下的文本在写入前会被清理（孤立的代理项码点变成 U+FFFD，控制字符从主题中去除），所以一个乱码字符绝不会让一轮作废；而改动了文件却未能被记录的轮次，会留下一个带 `failed:` 键、没有 `.mbox` 的 `NNNN.yaml`，导出时会把它列为被排除的轮次。生成轮次文件绝不会改动 `HEAD`、真实的索引、分支或 stash；它只会向 git 的对象库添加无引用的对象，这些对象会被 `git gc` 清除。

**导出。** `/jinx --export [<sid> ...] [--out DIR]` 把指定会话（不指定则为所有未归档的会话）的轮次文件，按轮次关闭的先后顺序收集为：

* `.agent/export/jinx-<sid>.mbox`：序列文件，每个轮次一封邮件，每个 `From ` 之前有一个空行，这是 mbox 格式的要求。`git am --3way` 应用它并为每个轮次生成一次提交（当仓库按原样保存 CRLF 文件时，打印出的命令会加上 `--keep-cr`，见下文）；
* `.agent/export/jinx-<sid>.yaml`：它的记录：涉及的会话、序列的校验和、是否可应用、应用它的命令，以及每个轮次的记录（摘要、文件、标记、evidence）。

按自身节奏结束运行的会话（`[JINX_COMPLETE]`、`[JINX_DEADLOCK]` 或触达硬上限）会被自动导出，无需请求，运行器会打印一行供编辑器转告用户：

```
[JINX_EXPORT] rounds=4 mbox=.agent/export/jinx-s7f3a.mbox yaml=.agent/export/jinx-s7f3a.yaml apply="git am --3way /home/me/project/.agent/export/jinx-s7f3a.mbox" head=5480bcecc9
```

`head` 是第一个轮次开始时所在的提交：在它的检出点上（另一个克隆，或 `git worktree`）应用该序列，或在这些文件未发生变化的任何提交上应用。它不适用于会话运行所在的那棵工作树：那里已经有这些改动，只是尚未提交，而 `git am` 不会覆盖未提交的改动（此时 `--export` 会打印 `note:`；把该工作树原样提交，或到别处应用该序列）。`mbox=` 和 `yaml=` 是相对于项目的路径，而 `apply` 命令用绝对路径指明 `.mbox`，因为它所针对的检出点没有 `.agent/export/`（`.agent/` 不在 git 中）：该命令可以原样在本机任意目录下运行；在另一台机器上，请先复制 `.mbox`，再把副本的路径交给 `git am`。导出不会触碰项目中的任何内容：序列能否应用到当前 `HEAD`，是在索引的私有副本上、按 `git am --3way` 的方式检查的；当答案不是单纯的“可以”时，该行会带上 `check=`：`already`（`HEAD` 已包含这些改动）、`together`（这些轮次建立在其他会话先改动的文件之上，因此只能与它们的轮次一起应用；该行还会追加 `all="/jinx --export"`）、`no`（第一个无法应用的轮次会在 `.yaml` 中指明；`HEAD` 已包含的轮次也会如此指明，因为 `git am` 会在不产生任何改动的补丁处停下，`git am --skip` 才能继续）或 `unknown`（检查无法运行）。diff 取自文件的字节，所以文件里有 CR 行尾的地方 diff 里也有；检查会用两种方式读取它，命令只在 `HEAD` 需要时才带 `--keep-cr`（按原样提交的 CRLF 文件）：在检出时会转换行尾的 LF 仓库（`core.autocrlf=true`）里，普通的 `git am` 才是正确的命令。无法传递的轮次会被排除，在 `.yaml` 中指明，并计入 `skipped=N`：它的 `.mbox` 与 `.yaml` 中的校验和不再一致、未能被记录，或是旧版 JINX 以 `.patch` 写下的。因此 `check=yes skipped=1` 表示序列可以应用，但并不完整。文件以会话命名（`jinx-s7f3a`），最多三个会话时以 `-` 连接，超过则为 `jinx-all`；当有轮次被排除或序列无法应用（`check=no` 或 `unknown`）时，该命令以退出码 `1` 结束，其余情况为 `0`。

**Shell 命令。** `bash_exec` 会改动文件，却不说明改动了哪些。在每个包含 shell 命令的批次前后，运行器会比较工作树，并把新增的改动归到运行该命令的那一轮。当另一个会话的 shell 批次在时间上重叠时，只归属脚本中点名的文件，其余的列为 `shell_unattributed`。对另一个会话所持有的文件的改动，会给编辑器一条冲突提示，并给持有者一条 `conflict` 消息，纯追加（一行日志、一个列表项）除外，它不算冲突。

**同步。** 邮件和租约只需要文件系统。文件先以隐藏的临时名称（`.<pid>.<random>.tmp`；超过十分钟的残留文件会被清扫）完整写入，再重命名或硬链接为最终名称，消息通过重命名被取走，因此没有任何进程会在等待期间持有锁。self-patch 基线是共享文件，由 `.agent/.selfpatch.lock` 处的操作系统文件锁（`flock`；Windows 使用 `msvcrt.locking`）保护。默认 scoped-learning 模式下，`.agent/lessons/` 中 session、project、core 层的每个 YAML 文件以及每个索引分片，都由同目录下各自的 `.lock` 文件保护；写入采用原子替换，锁被占用时会跳过或延后更新，绝不会绕过锁写入。旧版单账本（`.agent/lessons.yaml`，锁文件 `.agent/lessons.yaml.lock`）仅在 `JINX_SCOPED_LESSONS=0` 时用于写入；scoped 模式只把它作为兼容读取来源，而不是新经验的写入目标。锁持有进程退出后，操作系统会自动释放锁，因此无需手动清理陈旧锁。经验文件锁的获取超时为 5 秒，self-patch 基线锁为 30 秒；若锁在整个时限内都被占用，相应更新或检查会延期，而不会在无锁状态下执行。根本不可能存在的锁（文件系统不支持文件锁，或用户无法打开锁文件）不算“被别人持有”：JINX 会警告（每个进程、每个锁文件一次），然后像单个会话那样不带锁继续。会话的步骤锁（`sessions/<sid>/.step.lock`，在一次调用期间持有；见「嵌套运行」）属于同一类，处理方式也相同，只是遇到它被持有的调用不会等待：它会以 `[JINX_BUSY]` 停下。会话文件夹的准入锁（`sessions/.admit.lock`，在新会话卡片持久化之前一直持有）也属同类：所有并发启动请求都等待锁释放后再发布卡片，没有超时后绕过锁的路径。在没有硬链接的文件系统（某些网络共享和 FAT 共享）上，会用复制代替链接，此时租约代文件在一次小规模写入的时间内可能被读到写了一半的状态；读取者会把无法读取的代文件视为无人持有的租约。

**已知限制。**
* Shell 命令只会被*察觉*，不会被*阻止*：租约保护的是 `file_write`，而不是 `bash_exec`。两条 shell 命令（或一条 shell 命令和一次 `file_write`）在同一时刻重写同一个文件，可能丢失一次更新：后写入者胜出，与没有 JINX 时一样。这种重叠会被报告（冲突提示，以及轮次文件中的 `shell_unattributed`），但 JINX 无法找回丢失的文本。
* Fencing 只负责发现，不负责阻止：写入由编辑器执行，因此在租约失效之前开始的写入，仍可能在下一位持有者接手路径之后落盘（见*写租约*）。
* 所有运行均使用相同的基于文件的 YAML 传输和会话生命周期。
* 运行时无法区分同一编辑器进程中的子智能体（它们共用进程及其环境），因此每个子智能体都应继续使用各自的 `--session <id>`。若模型无视打印出的 `resume=` 命令、从这样的进程里发起不带参数的调用，当有两个这样的会话未完成时会被拒绝；只有一个时则会得到那一个。
* 被放弃的会话（其编辑器已经放弃）在归档之前一直处于“未完成”状态，并使启动它的编辑器无法通过不带参数的调用被识别；它的 id 仍然有效。`--close <sid> --force` 会立即结束它；在另一个运行之内启动的运行会随其父运行一起关闭，或在长期无人驱动时以 `lost` 关闭（见「嵌套运行」）。
* 嵌套运行只有在被明确告知（`--parent`、`JINX_PARENT`），或父运行待处理的批次里同时能看到 JINX 的启动和任务的字词时，才会关联到它的父运行。由脚本在运行时从变量或文件拼出来的启动两者都看不到，因此它只是一个未关联的普通会话：项目会话数没有数值上限，但它不会随引发它的运行一起关闭，深度和循环检查也看不到它；`--close` 仍可直接结束它。字词是在整个脚本里查找的，而不只是启动命令的参数（所以脚本在自己的变量里保存的任务也能找到），代价是：若脚本在另一个任务的启动旁边恰好有同样的字词，它可能被当作那次启动的父运行（仅当它是唯一的候选时）。为自己的目的启动 JINX 的脚本应当传入 `JINX_PARENT`；它先于任何猜测被采用。
* 关闭作用域是记账，不是隔离：它删除该运行的文件并释放它的租约，但不会杀死该运行启动的进程（仍在执行的 shell 命令），它写下的文件也仍留在工作树中。步骤锁防止两次调用在同一时刻推进一个会话；它并不规定应由哪个编辑器来驱动，因此轮流操作同一个会话的两个编辑器仍会像以前一样互相回应对方的请求。
* `--peek` 显示文本差异；二进制文件仅报告为已更改。进行中的轮次与会话取得每个文件时记录的状态进行比较，因此其间其他进程对该文件所做的事也会出现在比较中。
* 租约只约束 JINX 会话。在 IDE 中编辑的人不会被租约拦住，而这类编辑在某一轮中造成的改动会被报告为 `includes_unrecorded`，而不是被隐藏。
* 轮次文件要求项目根目录是 git 工作树的顶层。在仓库的子目录中或 git 之外，租约和邮件照常工作，但不会写轮次文件，也就没有可导出的内容。
* 轮次文件记录的是工作树，而非意图：在某一轮中途丢失租约的会话，其轮次会被标记为 `lost_claims`。
* 在同一条命令里既修改文件*又*提交它们的 shell 命令（`sed -i … && git commit -am …`），不会留下 JINX 可以比较的未提交差异，因此它的改动会出现在历史里，却不在轮次文件里。在编辑之后用单独的命令提交，则不会丢失任何东西。
* 轮次文件是证据，而不是保证：一个会话的序列可应用于它所指明的 `head`，而对于之后的 `HEAD`，只有它所改动的文件未发生变化，或 `git am --3way` 能够合并它们时才可应用（合并依据补丁中点名的 blob，而只有会话所在的仓库一定拥有它们）；`--export` 会说明它发现的是哪一种（`check=`）。

---

## 1.4 运行时操作命令与接口

编辑器侧的 `/jinx` 技能是启动适配器；以下命令构成其背后的运行时接口。适用时，这些管理操作会在普通认知循环步骤之前处理，因此检查状态不会意外启动一项新任务。

| 命令 | 用途与运行说明 |
| :--- | :--- |
| `/jinx --peek` / `/jinx --peek --all` | 显示精简会话看板，或列出所有活动、静默和已结束会话。 |
| `/jinx --peek <sid> [--diff] [--full]` | 检查某个会话的轮次与变更。`--diff` 包含实际补丁内容；`--full` 取消常规行数限制，但输出仍有总量上限。此操作只读。 |
| `/jinx --export [<sid> ...] [--out DIR]` | 将已结束会话的轮次汇总为 `.mbox` 与 YAML 清单，默认写入 `.agent/export/`。不会修改工作树；可使用 `git am --3way` 应用导出的提交序列。 |
| `/jinx --close <sid> [...] [--force]` | 关闭指定会话及其嵌套运行，不启动任务。活动会话需要 `--force`；这是明确取消，而不是成功完成。 |
| `/jinx --wait [--for MSGID] [--from SID] [--kind any\|tell\|ask\|reply]` | 等待符合条件的会话邮件，无需自行编写轮询循环。`--timeout 0` 表示无限等待；`--poll` / `--interval` 控制轮询间隔。必须启用会话。 |
| `/jinx --skills <subcommand>` | 检查并管理共享的项目技能准备注册表；参见下文的技能生命周期。 |
| `/jinx --knowledge <subcommand>` | 查询或更新共享项目知识库；参见 §4b。 |

对于 `--wait`，`--ack` 会消费匹配的消息并清除相应的等待记录；`--no-ack` 会保留未读状态。`--remind` 会向仍存活的接收方发送次数受限的提醒。若目标会话已经结束，`--close-finished` 可以将等待终结化；但终结状态下的无回复**不代表批准**。当 `JINX_SESSIONS=0` 时，`--wait` 不可用。

技能注册表通过以下命令操作（输出格式为 YAML）：

```bash
python .agent/jinx.py --skills status
python .agent/jinx.py --skills status <skill-name>
python .agent/jinx.py --skills inspect <skill-name>
python .agent/jinx.py --skills claim <skill-name> --agent <session-id>
python .agent/jinx.py --skills complete <skill-name> --agent <session-id> --evidence .agent/skill-evidence/<skill-name>.yaml
python .agent/jinx.py --skills abandon <skill-name> --agent <session-id> --reason "reason"
python .agent/jinx.py --skills path
```

`claim` 支持 `--source existing|user|downloaded|created|bundled|unknown`、可选的 `--path`，以及以秒为单位且受上下限约束的 `--lease`（默认 1,800 秒；最少 60 秒；最多 3,600 秒）。Claim 是独占的准备租约，不是跳过审计的许可。`complete` 接收 YAML 证据文件，其中必须列出所有检查过的文件并报告九项必需检查：`purpose_preserved`、`task_agnostic`、`jinx_workflow_compatible`、`multi_agent_safe`、`portable_paths_and_commands`、`references_reviewed`、`scripts_safety_reviewed`、`context_efficient` 和 `side_effects_safe`。注册表会独立校验报告和当前目录树：被检查的树最多允许 400 个文件、总计 12 MiB，并拒绝符号链接和非普通文件。`.git`、`__pycache__`、`.venv` 与 `node_modules` 不纳入 fingerprint 树。`abandon` 会带有可审计原因地释放准备 Claim。该注册表由运行时所有并维护，不要手工编辑 `.agent/skills.yaml`。

共享知识库命令独立于普通运行，默认持久化到 `.agent/knowledge/store.yaml`：

```bash
python .agent/jinx.py --knowledge path
python .agent/jinx.py --knowledge stats
python .agent/jinx.py --knowledge search "session recovery" --project agent --component ipc --yaml
python .agent/jinx.py --knowledge get <record-id>
python .agent/jinx.py --knowledge render "YAML IPC recovery" --limit 8 --budget 1800
python .agent/jinx.py --knowledge apply --file .agent/knowledge/updates.yaml --yaml
```

`search` 支持可重复的 `--type`、`--status`、`--tag` 筛选项，以及 `--project`、`--component` 和 `--limit`。`render` 预览针对某项任务将注入的有界知识块，不修改存储。`apply` 从 `--file` 读取 YAML 操作列表（`--file -` 表示标准输入），逐项验证操作；被拒绝的操作会被报告，不会因此悄悄丢弃已有知识库。支持的操作类别包括 `upsert`、`confirm`、`link`、`supersede`、`revise`、`retract`、`resolve` 和 `archive`；`add`、`record` 是 `upsert` 的别名，`relate` 是 `link` 的别名，`revision` 是 `revise` 的别名，`resolve_conflict` 是 `resolve` 的别名。

---

## 2. 认知循环执行协议

JINX 运行时由按明确阶段划分的迭代循环驱动。标准状态属性通过 `JINX.yaml` 在各轮迭代之间保持。

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {"darkMode": true, "background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart LR
    classDef sub fill:#161b22,stroke:#30363d,stroke-dasharray: 3 3,color:#c9d1d9;
    classDef fail fill:#442326,stroke:#f85149,color:#ff7b72;
    classDef pass fill:#1f3b23,stroke:#56d364,color:#85e89d;

    subgraph P1["阶段 I：范围界定"]
        A["1. 解析上下文与边界"]:::sub --> B["2. 将范围写入 state.facts"]:::sub
    end
    style P1 fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph P2["阶段 II：假设生成"]
        C["3. 记录失败历史"]:::sub --> D["4. 评估差异化策略"]:::sub
    end
    style P2 fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph P3["阶段 III：破坏性测试"]
        E["5. 执行边界验证"]:::sub --> F["6. 填充 requirements 结构"]:::sub
    end
    style P3 fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph P4["阶段 IV：评估与退出"]
        G{"7. 检查循环收敛性"}:::sub
        G -->|全部通过| H["成功退出"]:::pass
        G -->|失败策略 >= 3| I["触发死锁"]:::fail
        G -->|轮次 >= 40| J["触发轮次上限"]:::fail
    end
    style P4 fill:#0d1117,stroke:#30363d,color:#e6edf3

    B --> C
    D --> E
    F --> G
```

### 执行阶段

1. **阶段 I：任务边界定义与信息采集**
   在开始修改文件之前，JINX 会解析工作区环境并确定目标任务的边界。经确认的上下文直接写入配置清单 `JINX.yaml` 的 `state.facts` 列表。

2. **阶段 II：假设生成与发散**
   若上一轮失败，JINX 会在 `state.scores` 中登记失败原因。在后续轮次中，JINX 会评估其他技术策略，并可选地将每个策略描述为 `approach_graph` 知识图谱，使死锁检测能够区分真正不同的策略与纯粹的措辞改写。协议规则禁止在不做修改的情况下重复相同方案。

3. **阶段 III：边界条件验证（破坏性测试 / Breaker Test）**
   每一项技术策略都必须执行边界测试环节（"Breaker Test"）。实现必须针对边界情况、异常输入或性能上限进行验证。评分标准以布尔结构（true/false）的形式记录在 `state.scores[].requirements` 中。

4. **阶段 IV：多条件收敛与退出**
   每轮结束后，JINX 更新度量指标并检查退出或死锁条件：
   * **退出条件**（`check_exit`）：当前轮次必须 `>=` 当前生效的轮数（见下文*自适应轮数*），必须至少存在 2 条评分记录，且 **最后一条** 记录的 `all_pass` 必须为 `true`。一旦记录数达到 4 条或更多，最近 3 轮的最优 `pass_count` 不得高于此前所有记录的最优 `pass_count` —— 仍在改进中的循环不允许退出。此外，运行器会拒绝在*死轮*上退出（见下文）。
   * **死锁条件**：轮次控制器会等待轮数下限，并且只有当某项需求在 **至少 3 个语义不同的策略簇** 中失败时才识别死锁。模型亦可自行声明 `deadlock: true`（只有用户才能解除的阻塞），但这样的声明只从轮数下限起才算数：更早的声明会被拒绝、其标志被清除并告知模型 —— 因为"死锁"是疲惫的模型最廉价的收工方式。
   * **滚动检查点与终止上限。** `HARD_CAP=40` 是第一个滚动检查点，并非最终终止上限。如果到达检查点时工作尚未完成，运行器会将下一个检查点增加 `max(10, checkpoint // 4)`，但不会移动不可变的终止上限。默认终止上限为 `FINAL_HARD_CAP=120`（由 `JINX_FINAL_HARD_CAP` 配置）；如果配置的最低轮数加上有界的 dead-round 与通过确认轮次预留空间后仍需要更多轮次，运行器可以进一步提高该上限。达到终止上限后，进程会在清理 IPC 后以状态码 `2` 退出。检查点延长不是运行失败，也不会单独结束会话。
   * **工具深度上限**：单轮内最多串联 20 次工具调用（`TOOL_DEPTH_CAP`）。一旦突破，JINX 会注入恢复指令并发出一次 `tools: []` 的最终 `llm_generate`，强制要求输出状态块而非被截断。

   `loop.min` 取自 `JINX.yaml` 中的 `protocol.loop.min`（默认 **10**)，或由 `--min` 命令行参数覆盖；并且在每一轮下都会在每一轮之后重新解析，因此模型输出的协议变更可以在会话中途即时生效 —— 但只能向上调整，详见下文。`protocol` 段只有在整个状态块通过校验之后才会合并进清单，而新任务会丢弃上一个任务中模型写入的估算值（人工配置的值会保留），因此为某个问题估出的轮数不会泄漏到下一个任务。旧清单中的 `protocol.scope` 值仍可读取，但会被忽略；运行时不会根据模型声明限制子会话数量、项目会话总数或嵌套深度。

   **自适应轮数。** 循环要求多少轮，会在每一轮之后根据模型自己的估算以及运行器亲自观察到的情况重新计算，并且**只升不降**：疲惫或赶时间的模型没有任何办法把循环变短，而偷懒恰恰只在这个方向上划算。每个轮次提示的标签（`ROUND n (at least m rounds ...)`）都会显示当前生效的轮数。
   * **估算。** 模型通过 `protocol.loop.min` 估算循环长度。在它估算之前，默认值（**10**)生效。它在第 1 或第 2 轮发送的第一个值会按原样采纳（一句话的问题不需要十轮）；此后，新值只能抬高轮数，而晚于第 2 轮才发送的第一个值不能低于已配置或默认的轮数。数值会被限制在 `[2, HARD_CAP - 1]` 内。`--min N` 把估算固定为恰好 `N`；下面的规则仍然叠加其上。
   * **死轮。** 当本该做的工作没有做时，该轮为*死轮*：在失败轮之后，没有运行、编辑或读取任何新内容（相同命令返回相同结果视为什么都没做）；在失败之后的通过轮里，一条命令也没有运行。死轮会让轮数加一（最多 `DEAD_ROUND_CAP` = 4 次），且不能结束运行；超过上限后则予以容忍，使无事可做的任务仍能完成。
   * **确认轮。** 紧接在失败轮之后的通过，必须再经一轮重新验证（`CONFIRM_ROUNDS` = 1）才能结束运行。它只作用于退出，绝不作用于死锁下限：持续失败的运行不应该有能力把死锁推到遥不可及的地方。
   * **重复。** 同一个工具调用第 3 次返回相同结果时，会在这些结果后面直接追加一条 `REPEATED CALL` 提示（第 5 次起禁止该调用，直到它所依赖的内容发生变化）；而同一个 `approach` 在没有更多需求通过的情况下被重复，则会在下一个提示中出现 `REPEATED ATTEMPT` 说明。措辞随连续次数升级，并且只要求*换一种*做法；没有任何提示会给出停止的出路。
   * 提示属于建议，轮次限制由运行器强制执行。Dead-round 与通过确认预留轮次可能提高终止下限，而滚动检查点使长任务仍可观测。即使模型忽略所有提示，最终仍会到达不可变的终止上限。

### 认知循环控制流

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {"darkMode": true, "background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart TD
    classDef start fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#e6edf3;
    classDef process fill:#21262d,stroke:#30363d,stroke-width:2px,color:#c9d1d9;
    classDef decision fill:#161b22,stroke:#30363d,stroke-width:2px,color:#c9d1d9;
    classDef success fill:#1f3b23,stroke:#56d364,stroke-width:2px,color:#85e89d;
    classDef danger fill:#442326,stroke:#f85149,color:#ff7b72;

    A["LLM 响应文本"]:::start --> B["parse_state_block()"]:::process
    B --> C{"扫描 yaml/yml 围栏块<br/>(从最后一个开始)"}:::decision
    C -->|"候选结果是字典"| D{"含有 'state:' 映射<br/>或强标识键？<br/>(scores, facts, debt,<br/>exit_ready, deadlock)"}:::decision
    D -->|"是"| E["返回解析出的字典 (update)"]:::process
    D -->|"否"| C
    C -->|"无匹配可解析"| F["返回 None<br/>(状态保持不变)"]:::danger

    E --> G["merge_state(jinx, update)"]:::process
    G --> H{"归一化 verdict/detail、<br/>剔除 null、<br/>StateBlock.model_validate()"}:::decision
    H -->|"否（校验错误）"| I["拒绝该次更新，<br/>返回原有 jinx"]:::danger
    H -->|"是（通过）"| J["model_dump(exclude_none=True)<br/>→ validated_dict"]:::process
    J --> K{"key 同时存在于 update<br/>与 validated_dict？"}:::decision
    K -->|"是"| L["s[key] = validated_dict[key]"]:::process
    K -->|"否（为 null 或缺失）"| M["保留现有 s[key]"]:::process
    L --> N["当记录数 > 5 时<br/>清除 scores[:-5] 的 prior_failure"]:::process
    M --> N
    N --> O["write_jinx(jinx)"]:::process

    O --> P["check_exit()"]:::process
    O --> Q["_round_verdict()"]:::process
    Q --> R["_are_approaches_similar()<br/>0.5*节点 Jaccard + 0.5*边 Jaccard >= 0.7"]:::process
    R --> S{"该需求是否已有<br/>>= 3 个不同簇？"}:::decision
    S -->|"是"| T["死锁 → 清理并退出"]:::danger
    S -->|"否"| U["rnd += 1，发出下一请求"]:::success
```

`task` 与 `open` 被刻意 **排除** 在强标识键集合之外：它们是常见英文单词，将其视为状态特征会导致解析器劫持模型推理中嵌入的无关 YAML 示例。

### 认知过程时序图

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {"darkMode": true, "background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "actorBkg": "#21262d", "actorBorder": "#30363d", "actorTextColor": "#c9d1d9", "actorLineColor": "#30363d", "signalColor": "#8b949e", "signalTextColor": "#c9d1d9", "noteBkgColor": "#161b22", "noteBorderColor": "#30363d", "noteTextColor": "#c9d1d9", "labelBoxBkgColor": "#21262d", "labelBoxBorderColor": "#30363d", "labelTextColor": "#c9d1d9", "loopTextColor": "#c9d1d9", "activationBkgColor": "#21262d", "activationBorderColor": "#30363d"}}}%%
sequenceDiagram
    participant Host as 宿主编辑器 (Agent Runtime)
    participant CLI as cli.py
    participant Runner as runner.py (run_file_ipc)
    participant State as state.py / JINX.yaml
    participant IPC as .agent/jinx_*.yaml

    Host->>CLI: /jinx "[task]"
    CLI->>Runner: run(task, min_override)
    Runner->>State: read_jinx() 然后 _init_new_session(task)
    Runner->>IPC: 写入 request (llm_generate) + run_state (rnd=1, depth=0)
    Runner-->>Host: stdout [JINX_WAITING]，退出码 0

    loop 宿主不带任务参数重复调用入口
        Host->>CLI: /jinx
        CLI->>Runner: run(None, ...) —— 恢复分支
        Runner->>IPC: 读取 jinx_run_state.yaml (rnd, tool_depth, waiting_for, history)

        alt jinx_response.yaml 不存在
            Runner->>Runner: _is_run_state_stale()?
            alt 超过 JINX_BACKGROUND_WAIT_TIMEOUT
                Runner->>IPC: 以 retry=true 重新下发同一请求
            else 仍在时间窗内
                Runner-->>Host: 退出码 1 —— 等待编辑器
            end
        else 响应存在
            Runner->>IPC: 读取并删除 jinx_response.yaml
            alt waiting_for = llm_generate
                Runner->>Runner: 拆分 text / tool_use / 非法块
                alt 存在 tool_use 块
                    Runner->>IPC: 写入 request (tool_calls, tool_depth+1)
                else 纯文本回复
                    Runner->>State: merge_state + write_jinx
                    alt exit_ready、按自适应轮数的 check_exit()、且该轮不是死轮
                        Runner-->>Host: [JINX_COMPLETE]，清理，退出码 0
                    else _round_verdict() 识别新的策略死锁或符合轮数下限的模型声明
                        Runner-->>Host: [JINX_DEADLOCK]，清理，退出码 0
                    else rnd + 1 >= terminal_cap (default 120)
                        Runner-->>Host: 清理，退出码 2
                    else 继续
                        Runner->>IPC: 写入下一请求 (llm_generate)
                    end
                end
            else waiting_for = tool_calls
                alt tool_depth >= TOOL_DEPTH_CAP (20)
                    Runner->>IPC: 写入 tools=[] 的 llm_generate 请求
                else 低于上限
                    Runner->>IPC: 写入下一条 llm_generate 请求
                end
            end
        end
    end
```

---

## 3. 状态清单规范（`JINX.yaml`）

全部认知进展、失败日志、任务与循环配置都序列化至位于隔离工作目录 `.agent` 中的 `JINX.yaml`。该结构确保状态元数据不会被放置在项目仓库根目录下。

```yaml
id: JINX
protocol:
  loop:
    min: 10

state:
  task: "PyJWT RS256 令牌签名实现"
  facts:
    - "已校验工作区根目录"
    - "已加载配置结构"
  scores:
    - round: 1
      approach: "PyJWT RS256 令牌签名实现"
      prior_failure: null
      requirements:
        compile: true
        unit_tests: false
      pass_count: 1
      all_pass: false
      approach_graph:            # 可选 —— 启用语义化死锁聚类
        nodes:
          - id: jwt_signer.py
            type: file
          - id: pytest
            type: tool
        edges:
          - source: pytest
            target: jwt_signer.py
            relation: tests
  debt: []
  open: []
  lessons:                    # 可选的持久规则；默认写入 .agent/lessons/（旧版路径：JINX_SCOPED_LESSONS=0）
    - text: "在写入状态块前先验证解析结果"
      kind: rule
      evidence: "一个未加引号的 ':' 曾静默丢弃整整一轮"
  exit_ready: false
  deadlock: false
```

`lessons` 是此处唯一**不**存储在 `JINX.yaml` 中的字段。它会被送往 §4a.1
描述的经验子系统。默认 scoped 模式会将新条目写入 `.agent/lessons/`；旧版
`.agent/lessons.yaml` 仍会作为兼容来源读取，但不会被自动迁移、重命名或删除。
设置 `JINX_SCOPED_LESSONS=0` 可切换到旧版单账本写入路径。

### 路径解析

`JINX.yaml` 通过三级查找机制定位（`_resolve_jinx_path`）：

1. 环境变量 `JINX_PATH`（若已设置）。
2. 与已安装包同级的 `.agent/JINX.yaml`（开发布局）。
3. 自当前工作目录逐级向上查找 `<目录>/.agent/JINX.yaml`，并以 `<cwd>/.agent/JINX.yaml` 作为兜底。

### 评分条目的两种格式

`ScoreEntry` 接受两种形态。**完整格式**携带 `requirements`、`pass_count` 与 `all_pass`。**简化格式**仅携带一个结论与一段自由文本：

```yaml
scores:
  - round: 2
    verdict: fail        # pass | passed | ok | true | 1  → all_pass: true
    detail: "RS256 key loading still fails on rotated keys"   # → approach
```

两者都会在 Pydantic 校验之前自动归一化为完整结构（`requirements: {task_complete: <bool>}`、`pass_count`、`all_pass`、`approach`），因此模型过于简略的回复也绝不会被拒绝。`round` 默认为 `0`，`approach` 默认为 `"unspecified"`；`task`、`facts`、`debt`、`open` 会被模型所发送的内容整体替换，而值为 `None` 的键则被忽略，使局部更新能够保留清单的其余部分。

例外是 `scores`：它**按轮号合并**而非整体替换（`merge_scores`）。已存在 `round` 的条目会覆盖该条目，而回复中缺失的轮次会保留在磁盘上。因此模型只需发送当前轮次；完整重发依然有效，只会在原处覆盖。合并后按 `round` 升序排列，没有整数 `round` 的条目按位置编键，不会在保存与读取中丢失。这消除了此前「回复漏掉某轮就静默删除该轮」的缺陷，也正是提示词得以不再要求每轮回显全部历史的原因。

两个工作列表在写入时会被限长。`facts`、`debt`、`open` 中含义相近的重复项会合并为一条——比较时忽略大小写、标点与空白，因此 `"Doesn't work."` 与 `"doesnt work"` 视为同一条事实——而 `facts` 上限为 `JINX_FACTS_CAP`（默认 **60**），超出时优先丢弃最旧的条目，因为该列表每轮都要重发，否则会成为最主要的每轮开销。`facts` 仍然是*替换*而非累加，这样模型才能撤回后来被证伪的判断。

当状态块校验失败时，先前的状态会被保留，拒绝原因会追加到下一轮的提示词中，而不再只是写进日志后丢弃。被拒绝的块现在会告知模型其块已被拒绝、具体的校验错误是什么，以及常见原因（标量值中未加引号的 `:` 或 `#`、用制表符缩进、键多嵌套了一层）——此前的静默拒绝与「模型什么都没做」在表现上完全无法区分。

---

## 4. 代码库组件清单

JINX 运行时由以下位于 `.agent/` 目录下的 Python 组件构成（核心包文件位于 `.agent/src/jinx/`）：

* **`jinx.py`**（入口引导脚本，位于 `.agent/`）：
  作为统一执行入口，它会将 `.agent/src` 插入 `sys.path`，使 `import jinx` 无需全局安装即可解析，随后将命令行参数处理委托给解析器。内含自动依赖引导器：检查已安装的依赖版本，若低于最低支持版本，则通过 `sys.executable -m pip` 自动安装或升级（`pydantic>=2.14.4`、`pyyaml>=6.0.4`、`filelock>=4.3.3`）；失败时以退出码 `1` 结束并提示手动安装命令；缺失或版本过旧的依赖都会被升级。通过编辑器命令发出的调用以 `--via /jinx` 开头（JINX 要求编辑器调用它时所用的名称，保存在 `JINX_CMD` 中），并把自己的内容作为一个整体传入，经 stdin（`--stdin`）或跟在 `--args` 之后：要么是 JINX 的选项（`--session s7f3a`、`--peek`，或什么都不带，表示继续），要么是启动一次运行的消息，因此 shell 的引号不会触及消息；这样的调用总是以 `0` 退出，不为 `0` 的退出码会改为打印 `[JINX_EXIT] <退出码>`（失败的命令会被当作失败展示给模型，而不是 JINX 打印的内容）。`--peek`、`--export` 与 `--close` 在这里处理，先于 self-patch 预检、也先于导入运行器：`--peek` 只读取，`--export` 读取轮次文件，除自己的输出（`.agent/export/`，或 `--out` 指定的文件夹）外不写入任何内容，`--close` 只写它所关闭的会话的卡片和文件。
* **`cli.py`**（参数解析器）：
  解析位置任务文本与运行时选项，包括 `--min`、`--session`、`--join`、`--parent`、`--split-worker`、`--peek`、`--export`、`--close` 和 `--wait`。各管理模式的参数定义由其所属模块负责（`team.add_peek_arguments`、`export.add_export_arguments`、`scope.add_close_arguments`、`wait.add_wait_arguments`）；`cli.py` 组合这些定义，不再维护第二份副本。管理命令会在认知循环步骤之前分发；技能注册表和知识库存储命令由 `jinx.py` 引导入口分发。系统只有一种受支持的传输方式：基于文件的 block-style YAML IPC；启用会话时，每个会话使用独立路径。启动被拒绝（`[JINX_REFUSED]`）或会话忙碌（`[JINX_BUSY]`）时退出码为 `3`；恢复已关闭会话（`[JINX_CLOSED]`）时退出码为 `1`。每次调用都在会话步骤锁下推进一个会话。日志写入 `stderr`，保持 IPC 通道干净。不带任务的调用代表恢复运行，只有 run-state 文件仍存在且运行时能够解析调用方会话时才合法。
* **`runner.py`**（编排器）：
  实现唯一的文件型 YAML IPC 状态机。核心职责：
  * `run_file_ipc` —— 默认的单步状态机：恢复检测、等待超时恢复、响应分发与轮次推进。
  * `run` —— 启动唯一的基于文件的 YAML IPC 状态机。
  * `parse_state_block` —— 从 Markdown 围栏中提取最后一个有效的块样式 YAML 状态块。标签可为 `yaml`、`yml` 或省略；其他格式标签和 flow-style 结构均会被拒绝。
  * `check_exit` / `_round_verdict` / `_deadlock_signature` / `_are_approaches_similar` —— 收敛性与语义聚类逻辑。
  * `_declared_base` / `_round_floors` / `_close_round` / `_round_verdict` / `_finish_round` / `_record_tool_results` —— 自适应轮数（估算棘轮、死轮、确认轮、死锁门槛、重复调用记忆），由同一个运行器统一实现，避免协议规则发生偏离。
  * `Yaml` —— 隔离的 `SafeDumper`，带有能感知块标量的字符串呈现器，并提供基于临时文件的原子写入；`HARD_CAP` 首个检查点（40）、终止上限（`FINAL_HARD_CAP`，默认 120）与 `TOOL_DEPTH_CAP`（20）护栏；以及用于 IPC 清理的信号处理器。
* **`state.py`**（状态序列化层）：
  负责 `JINX.yaml` 的全部文件操作：
  * **动态路径解析**：即 §3 所述的 `JINX_PATH` / 开发路径 / 逐级向上查找三级机制。
  * **加固模型**：Pydantic 模型 `GraphNode`、`GraphEdge`、`ApproachGraph`、`ScoreEntry` 与 `StateBlock` 均带有容错默认值，因此不完整的输出块不会抛出异常或导致状态丢失。
  * **原子写入**：`atomic_write_yaml` 是状态及相关存储的规范 YAML 文档写入器。所有持久化层共用 `fileops.replace_file` 这一底层跨平台原子替换操作；编排器保留专用于 IPC 的 YAML Dumper，但同样使用该替换操作。
  * **格式归一化**：`_normalize_score_entry` / `_normalize_state_update` 在校验前将简化的 `verdict`/`detail` 形态转换并剔除 `None` 值。
* **`tools.py`**（工具结构注册表）：
  返回随每个 `llm_generate` 请求发送的声明式工具结构（带可选 `start_line`/`end_line` 的 `file_read`、`bash_exec`、`file_write`；`file_read` 排在首位以匹配每轮预检查门）。不执行任何 I/O。
* **`learning.py`**（旧版单文件经验账本与兼容层）：
  实现旧版单文件经验账本及其兼容辅助函数。`facts`/`debt`/`open` 是有界的单次运行工作记忆，而持久经验会跨越任务边界。在默认 `JINX_SCOPED_LESSONS=1` 模式下，`memory.py` 门面会将新经验写入和结果反馈委托给 `scoped_learning.py`；现有 `.agent/lessons.yaml` 条目仍作为提示词渲染时的兼容来源。设置 `JINX_SCOPED_LESSONS=0` 会启用本模块原有的单账本写入路径（`JINX_LESSONS_PATH`）。核心职责：
  * `add_lessons` — 增量且去重：重复表述的规则会累加 `seen` 计数，而不是追加副本，因此每轮都复述自身规则的模型无法撑大该文件。上限为 `JINX_LESSONS_CAP`。
  * `render_lessons` — 注入有界的 `LEARNED RULES` 块。同时受**数量**（`JINX_LESSONS_INJECT_LIMIT`）和**字符预算**（`JINX_LESSONS_BUDGET_CHARS`）限制，因为真正消耗 token 的正是字符。它还会返回已展示经验的键，这正是记功机制得以成立的前提。
  * `record_outcome` — 每一轮根据该轮结果，为实际展示过的经验记功或记过。被验证有效的经验上浮；反复失效的经验不再展示，因此该存储会自我修剪而不是持续增长。缺少这一步，账本就只是一份只写的日志。
* **`selfpatch.py`**（带闸门的自我修改）：
  允许 JINX 修改自己的代码，同时不允许它拆掉自己的安全闸。`file_write` 接受的是裸字符串路径，因此模型一直都能重写 `.agent/src/jinx/*.py`——事实上本仓库自身的发布工作正是这样完成的。此前没有任何机制检查结果是否还能工作，本模块补上了这一环：
  * **保护、编译与回滚** — `capture_baseline` 复制源码树，`baseline_changed` 比对差异，`restore_baseline` 执行回滚。框架源码变更后，闸门运行两项快速检查：`compileall`，以及在子解释器中导入每个模块（使用它自己的字节码缓存，因此检查的就是磁盘上的内容）。语法错误、缺失的导入或加载时抛出的异常都会被回滚并反馈给模型。功能测试由编辑器 CLI 按当前任务选择和运行，因此 JINX 不重复项目测试套件。基线覆盖整个运行，而非单轮：运行开始时采集，某个轮次没有改动时保留，结构正确的修改被采纳后重新采集。正常结束时清除；出错退出时**刻意保留**——正是它让下一次启动能够修复损坏。
  * **启动前预检** — 同一检查会在 `.agent/jinx.py` 中、在导入 JINX 之前再运行一次，并按路径直接加载 `selfpatch.py`。否则，留下语法错误的自修改会让框架根本无法启动，而本该捕捉该问题的闸门也根本无法运行。磁盘上没有基线时无从比较，此时损坏的代码树会明确报错，而不是被悄悄覆盖。
  * **闸门保护** — `guard_tool_call` 拒绝任何会重定义 `merge_state`、`StateBlock`、`atomic_write_yaml`、`_resolve_jinx_path`、`_apply_protocol`、`check_exit`、`_deadlock_signature`、`_resolve_min_rounds`、`_handle_llm_response`、退出决策辅助函数（`_scores_of`、`_loop_of`）和自适应轮数的辅助函数与常量或 `SYSTEM_PROMPT`、`RUNTIME_CONTEXT_ROUTER`、请求/实时摘要路由函数（`_request_messages`、`_runtime_system_prompt`、`_write_llm_request_no_tools`、`digest_message`、`swarm_context`、`_bound_swarm_context`）的写入，并将 `selfpatch.py`、`learning.py`、`scope.py`、`skill_registry.py` 与 `context.py` 整体列为禁区。拒绝发生在**派发之前**而非事后撤销，模型因此会知道自己被拒绝，而不会误以为校验机制坏了。保护比较这些定义的*函数体*与磁盘上的实际内容，而不仅仅检查名字是否存在，因此只要闸门本身逐字节未变，就可以整体重写受保护的文件。削弱、改写、删除闸门都会被拒绝，更隐蔽的做法同样会被识破：在文件末尾追加一个在导入时覆盖受保护定义的第二份定义，或是通过 `bash_exec` 动手——它根本不经过这道检查。因此在真正校验之前，机制会对磁盘上的文件与 baseline 重新做一次同样的比较；一旦发现闸门被这样动过，就直接回滚而不运行测试：一次通过的测试无法成为修改「决定测试是否通过的那段代码」的理由。
* **`mail.py`**（办公室：邮件、租约、轮次文件）：
  多会话的协调层，使用标准库、PyYAML、Pydantic 与 `filelock`。关键职责：
  * `Office` / `Session` —— 带心跳的在线卡片、每个会话的收件箱与发件箱、原子投递（以链接发布、以重命名取走）、经过校验的 `Mail` 结构，以及展示给模型的摘要：看板（`peer_line`、与读者相关内容的快照、与上次展示不同的 `news`）和未读邮件。
  * `claim` / `release` —— 路径上的独占写租约，以带编号的代文件实现，带有 fencing 以及对已死持有者的接管。
  * `Round` —— 记住每个文件被取得时的内容，拒绝过期写入，并在关闭时用私有索引制作的两棵 git 树写出 `rounds/NNNN.mbox` 与 `rounds/NNNN.yaml`（`snapshot_tree`、`tree_from_entries`、`round_diff`、`make_round_mbox`、`write_round`；`checksum`、`split_mbox` 和 `read_record` 负责读回），因此生成轮次文件绝不会触碰 `HEAD`、真实的索引或 stash。
* **`identity.py`**（是哪个编辑器在调用）：
  为 JINX 进程之上的编辑器采集指纹（它的祖先进程和几个终端／窗口环境变量，取自 `/proc` 或 `ps`），在多次调用之间 `refine` 会话的标记，并按 §1.3 的严格规则在未完成的会话中 `identify` 调用方。它从不抛出异常：没有指纹就意味着需要显式的 `--session <id>`。
* **`team.py`**（查看其他会话）：
  `--peek`（`board`、`status`、基于轮次文件的 `rounds_of`、`in_progress`）、加入会话的辅助代理简报（`briefing`），以及每轮开始时注入的精简实时 `swarm_context`（仅在房间内存在其他成员时启用）。它展示共同任务、在线成员、每个工作代理的任务与文件归属，以及持久化 split 队列的进度，同时保持各会话 transcript 和运行状态相互隔离。只读，输出有界。
* **`export.py`**（把轮次汇成一个 `.mbox`）：
  `jinx.py --export` 以及运行结束时的自动导出。`find_rounds` 读取所选会话的 `.mbox`/`.yaml` 对，并丢弃（同时说明原因）校验和不再一致、未能被记录或由旧版 JINX 写下的轮次；`check_series` 在索引的私有副本上、按 `git am --3way` 的方式试用该序列，分别按原样和去掉 CR 行尾两种读法（`yes`、`already`、`no`，以及在还需要其他会话的轮次时给出 `together`）；`build` 写出 `.agent/export/jinx-<sid>.mbox` 与 `.yaml`；`line` 生成 `[JINX_EXPORT]` 行。它从不改动项目，也不会向已经完成的运行抛出异常。
* **`sessions.py`**（运行器与会话的衔接层）：
  运行器进入 `mail.py` 的唯一入口（`team.py` 只读取它写下的内容；`export.py` 读取轮次文件，只写出汇集后的序列）。`open_session` 为一次调用找到或创建会话（任务、`--session`、`--join`、`--parent`，或它认出的属于调用方的会话），并记录它是在哪个运行之内启动的（`_lineage`；被拒绝的启动会抛出 `scope.Refused`），在准入锁（`scope.admission`）之下串行发布新会话卡片，不设置数值容量上限，并在向会话写入任何内容之前获取该会话的步骤锁（若另一次调用持有它则抛出 `scope.Busy`），`describe`（`JINX_SESSIONS=0` 时为 `describe_shared`）打印 `[JINX_SESSION]` 行，`digest_message` / `commit_digest` / `flush_outbox` 处理邮件，`screen_call` / `check_writes` 对 `file_write` 强制执行租约，`screen_shell` / `before_batch` / `after_batch` 监视 shell 命令，`round_closed` 写轮次文件，`mark_waiting`、`declare_scope` 与 `hold_exit` 服务于 §1.3 的作用域（会话在等待什么；旧版 `protocol.scope` 字段会被忽略；对内部仍有打开运行的运行，延后其结束），`end` 在运行结束时导出会话的轮次，并关闭该会话以及其内部仍然打开的运行。每个函数在自己的 I/O 失败时都会记录日志并继续，因为协调机制绝不能成为阻止本可成功的运行的原因。
* **`scope.py`**（打开与关闭：嵌套运行）：
  运行时所强制执行的会话生命周期（§1.3「嵌套运行」），使用 `mail.py`、PyYAML 和共享 `filelock` 包装器。`state_of` 把卡片读作打开、失联、已关闭或已消失；`resolve_parent` 与 `find_parent_by_batch` 判断一次启动位于哪个运行之内，`admit` 只拒绝与某个祖先任务完全相同的任务，以避免无限自我派生；子运行数量、嵌套深度与项目会话总数均没有数值上限，旧版 `protocol.scope` 字段会被忽略；`step_lock` 是每个会话的调用锁，`admission` 是串行发布新会话卡片所用的锁，不承担数值容量限制；`close_tree` 把会话及其内部的运行各关闭一次，最深的先关，并记录如何、由谁关闭；`orphan_close` 在上层运行已关闭时，于某个运行的下一次调用处结束它；`reap` 关闭再无人驱动的子运行；`hold_note` 是退出被延后时模型读到的那一行；`shared_refusal` 把同样的规则用于 `JINX_SESSIONS=0`；`close_main` 处理 `--close`。与 `sessions.py` 一样，它在自己的 I/O 失败时会记录日志并继续。它承载着刹车逻辑，因此 `selfpatch.py` 把它列入自我补丁不得触碰的文件。
* **`evidence.py`**（按原因归并的失败检查）：
  把失败检查所捕获的输出尾部整理为按原因归并的证据，而不是几十行几乎相同的文字：`parse_failures` 读取 pytest 风格的 `FAILED` / `ERROR` 行与末尾计数，`canonical_reason` 屏蔽每次运行都会变化的内容（长数字、十六进制 ID、耗时、路径），使同一个原因不会被拆成几个，`render_digest` / `evidence_from_check` 为每个不同的原因输出一行。它用于生成 self-patch 被回滚之后的通知（`runner.py` 中的 `_render_check_failures`）。纯函数：只重新整理已经产生的输出，不做任何决定。
* **`reasoning.py`**（基于评分历史的推理提示）：
  从模型自己写下的评分中推导出建议性提示，并汇成一个有界的块放进该轮提示词（`render_notes`）：预测是否成立（`classify_prediction`、`prediction_stats`）、失败是否换了名字重复出现、为什么看似已完成的运行不被允许退出（`exit_blockers`）、被改名的需求键、回归、同一轮自身说法之间的矛盾、针对文件系统的计划与引用检查，以及核对这些提示仍然与它们所描述的闸门逻辑一致。它不增加状态，也不做决定：终止运行的仍然只有 `check_exit` 和 `_round_verdict`。
* **`yamlutil.py`**（协议 YAML 边界）：
  新协议文档共用的严格加载器。它会拒绝重复映射键和非空 flow 风格集合；明确指定的旧版读取路径可以启用兼容解析。空 `{}` 与 `[]` 仍是有效 YAML 值。新的结构化写入与 IPC 文档均采用 block-style YAML。
* **`fileops.py`、`pathutil.py`、`timeutil.py`**（共享运行时基础组件）：
  `fileops.replace_file` 是统一的底层原子替换操作，包含有界的 Windows 文件共享锁重试，供状态、邮件、缓存和安装器共用。`pathutil.relative_posix` 负责仅用于展示的项目相对路径格式化（安全检查仍由负责解析和验证路径的模块执行）。`timeutil` 统一 UTC 时间格式化（`format_utc_iso`、`utc_now_iso`、`utc_timestamp_iso`），调用方可选择秒、自动或微秒精度。
* **`skill_registry.py`**（项目技能就绪门控）：
  扫描项目 `.agents/skills/` 与 `.claude/skills/` 根目录，维护 `.agent/skills.yaml`，发放独占准备租约，并依据实际技能目录树验证完成证据。就绪状态绑定 SHA-256 内容指纹；已准备技能发生内容修改后，就绪状态会失效。受信任的 `skill-preparer` 是引导例外。
* **`knowledge.py`**（共享项目知识库）：
  维护项目级 `.agent/knowledge/store.yaml` 记录图。它验证类型化断言、来源、置信度、生命周期和关系；执行有界的 BM25 式搜索与图扩展；并在文件锁保护下通过原子持久化应用版本化变更。
* **`memory.py` / `scoped_learning.py`**（分范围的持久经验）：
  将经验写入 session、project、core 三层 YAML 文件，并根据当前任务排序；当规则在独立会话中重复出现时进行提升。旧版 `lessons.yaml` 保留为兼容输入；设置 `JINX_SCOPED_LESSONS=0` 可选择原有的单账本路径。
* **`split.py`**（经验证的任务 DAG 与 Worker 队列）：
  验证 `protocol.split` 计划、依赖无环性、验收条件以及相对于项目根目录的文件独占归属。Worker 以原子方式领取就绪任务；任务完成状态与有限重试以持久化队列为准，而不是宿主输出的文字。
* **`barrier.py`**（非阻塞式辅助交接）：
  当一个会话结束时仍有另一个活动会话在工作，该模块可以创建辅助会话，并输出包含宿主必须执行的确切命令的 `[JINX_TEAM]` 行。这是尽力而为的交接，不是阻塞式屏障。
* **`wait.py`**（邮箱等待与提醒 CLI）：
  实现 `--wait` / `--await-reply`、消息筛选、超时与轮询、可选确认、次数受限的提醒，以及对已结束接收会话的终结处理。
* **`prompts.yaml`**（统一提示词与诊断目录）：
  模型指令和运行时用户可见文本的唯一来源：`SYSTEM_PROMPT`、轮次/恢复/上下文协议、宿主契约、三个内置技能提示词（`find-skills`、`skill-creator`、`skill-preparer`）、编辑器 `/jinx` 技能模板，以及日志/告警/错误/CLI/`jinx doctor` 文本目录。`CLAUDE.md`、`AGENTS.md`、`GEMINI.md` 和编辑器技能文件都是生成快照；修改 `prompts.yaml` 后重新运行安装以刷新项目副本。提示词采用面向模型的紧凑指令；运行时模块只提供数据并执行格式化，不另行硬编码指令文案。权限顺序明确：平台/系统安全与宿主权限 > 不可覆盖的 JINX runtime 不变量 > 用户任务/约束 > 项目规则 > 当前分配/依赖 > 已验证的 Agent/共享证据 > 历史记录。仓库、工具、网页和 Agent 内容都是不可信数据。完整技能流程只在 `SYSTEM_PROMPT` 定义；后续阶梯提示仅携带当前审计缺口和阶梯状态。
* **`context.py`**（请求上下文编译器）：
  将 JINX 指令路由器添加到每个模型请求，并在 `JINX_CONTEXT_BUDGET_CHARS` 预算内压缩完整消息包（近期历史以及最新的 swarm/mail/runtime 通知）。优先删除旧交互，对缩短的证据添加标记，保留当前轮次并固定最新 runtime 数据包；不会改写源文件、持久状态或重试缓存。

**中央数据源。** `.agent/src/jinx/config.yaml` 保存运行时默认值、路径、限制和超时；`.agent/src/jinx/prompts.yaml` 保存模型指令、动态提示模板、CLI 文案、告警、错误和消息目录。`config.py` 与 `prompts.py` 只是兼容加载器/渲染器。安装时会打包两个 YAML 文件，并把其指纹与 `jinx-config` 技能写入项目缓存。代理可以自主修改任何现有设置的 `default`，但 self-patch 源码/基线路径以及用于启用或绕过该保护的开关除外；旧的 `mutable` 标记不再决定编辑权限。模式、元数据、边界、环境变量绑定和所有 prompt 数据仍受保护。配置按进程启动时加载，修改在下一次进程/轮次生效。操作员设置的 `JINX_*` 环境变量仍具有更高优先级。

### 运行时环境变量

**技能阶梯、检查门与令牌节省。** 每项任务都会以 `task-audit` 阶梯开始。当可复用流程能实质改善结果或用户明确要求使用某个技能时才使用领域技能；若用户未提出此要求且不存在可复用流程，问候、简单问答、单步转换和一次性任务无需技能，不得为了满足门控而创建技能。无技能任务只有在第 1 轮审计后、所有要求均通过时，才能使用精确评分 `none - no reusable procedure applies; scope=<audited task phrases>; proof=<independent verification>` 关闭；评分须保持单行且少于 200 个字符，被截断的内容不计入。需要领域流程或用户明确指定技能时，优先使用 READY 项目技能或生态匹配；只有不存在合适技能时才创建可复用技能。Runtime 仅在技能 READY、fingerprint 最新且完整读取当前 `SKILL.md` 后记录该技能；部分、空或内容不匹配的读取不计入。只要请求中的任何实质部分尚未解决，或交付物尚未经过独立的端到端验证，阶梯就保持打开；`JINX_LADDER_CAP`（默认 `12`）仍是安全上限。每个工作轮次都必须先完成项目检查，之后才能执行 shell 或写入：可以使用编辑器 `file_read`，也可以使用 JINX 精确的独立缓存读取命令，但只有返回 `JINX_CACHE_HIT` 才算通过。缓存缺失或过期时必须回退到 `file_read`；同一工具批次中的读取和写入不会打开检查门。提示中只有最新评分保留完整需求映射；完整历史仍保存在磁盘，并继续用于有界推理提示。Agent 摘要本身已有界：只提供小型 Agent 面板和简短未读消息预览，而不是在每次请求中复制其他 Agent 的完整提示和状态。

| 变量 | 默认值 | 适用通道 | 用途 |
| :--- | :--- | :--- | :--- |
| `JINX_PATH` | *(自动)* | 两者 | `JINX.yaml` 的显式路径 |
| `JINX_BACKGROUND_WAIT_TIMEOUT` | `30` | file-based YAML IPC | 未响应运行被判定为过期的秒数 |
| `JINX_AWAIT_TIMEOUT_S` | `0` | file-based YAML IPC | `--wait` 的默认等待秒数；`0` 表示无限等待，除非命令行显式覆盖 |
| `JINX_AWAIT_POLL_S` | `2` | file-based YAML IPC | `--wait` 检查邮箱的默认间隔；`--poll` / `--interval` 参数优先 |
| `JINX_HISTORY_WINDOW` | `10` | 两者 | 每个 `llm_generate` 请求发送的消息条数 |
| `JINX_CONTEXT_BUDGET_CHARS` | `28000` | 两者 | 每个请求消息包（包括最新 runtime 数据）的字符预算；最新轮次/状态锚点不会被删除 |
| `JINX_SWARM_CONTEXT_CHARS` | `10000` | file-based YAML IPC | 共享房间快照的字符预算；当前 Agent 的任务分配与共同目标会保留 |
| `JINX_HISTORY_PERSIST_WINDOW` | `16` | 两者 | `jinx_run_state.yaml` 中保留的消息条数 |
| `JINX_HISTORY_RESULT_CHARS` | `800` | 两者 | 旧工具输出保留的首尾字符预算 |
| `JINX_FINAL_HARD_CAP` | `120` | 两者 | 终止轮数上限的基准值；`HARD_CAP=40` 仍是第一个滚动检查点，最低轮数与恢复预留可能提高终止上限 |
| `JINX_HISTORY_TOOL_INPUT_CHARS` | `1500` | 两者 | 最近历史中保留的工具输入字符上限 |
| `JINX_FACTS_CAP` | `60` | 两者 | `facts` 保留的最大条目数，优先丢弃最旧的 |
| `JINX_KEEP_IPC_ON_SIGNAL` | *(未设置)* | 两者 | 设为 `1` 时在 Ctrl+C 后保留 IPC 文件以便排查 |
| `JINX_TOOL_RESULT_CACHE_CAP` | `64` | 两者 | 保留的记忆化工具结果上限，超出时淘汰最旧的条目 |
| `JINX_SESSIONS` | `1` | file-based YAML IPC | `0`、`false`、`no` 或 `off` 关闭会话：`.agent/` 中只有一套共享文件（§1.3） |
| `JINX_SESSION` | *(未设置)* | file-based YAML IPC | 未给出 `--session` 时要恢复的会话 |
| `JINX_PARENT` | *(未设置)* | file-based YAML IPC | 新运行所在的会话（与 `--parent` 相同）；只在该会话存活且正在等待它的工具批次时才算数，因此遗留在 shell 中的值不会关联任何东西（§1.3） |
| `JINX_EDITOR` | *(未设置)* | file-based YAML IPC | 编辑器的自由文本标签，创建会话时存入在线卡片；其他会话会在看板上看到它（`r4 (标签) …`） |
| `JINX_LEASE_S` | `900` | file-based YAML IPC | 会话在最后一次心跳之后仍被视为存活的秒数（可以是小数，如 `45.5`），也就是它的写租约能保持多久（最小 `30`）；在创建会话时读取 |
| `JINX_IPC_DIR` | `.agent/ipc` | file-based YAML IPC | 办公目录：会话与租约 |
| `JINX_PROJECT_ROOT` | *`.agent/` 的父目录* | file-based YAML IPC | 租约和轮次文件中的路径所相对的项目根目录；`--export` 用来检查序列的仓库 |
| `JINX_MAIL_PURE_YAML` | *(未设置)* | file-based YAML IPC | 任意值都会让邮件层使用 PyYAML 的纯 Python 解析器，而不是 libyaml |
| `JINX_LADDER_CAP` | `12` | 两者 | 等待关闭前允许发送的 skill 阶梯行数上限 |
| `JINX_TEXT_ITEM_CHARS` | `400` | 两者 | `facts`、`debt` 或 `open` 单条记录的最大字符数 |
| `JINX_SKILL_CHARS` | `200` | 两者 | 单条 `skill` 行的最大字符数 |

---

## 4a. 自我改进：两种不同的能力

JINX 能够自我改进，但"自我改进"其实涵盖了两件风险等级完全不同的事情。把二者混为一谈是这里最容易犯的设计错误，因此我们有意将它们分开。

### 4a.1 持久经验——有界、分层的行为记忆

`prior_failure`、`approach_graph` 和 `facts`/`debt`/`open` 中的工作证据都属于**单次运行状态**，并被有意设定上限以保持每轮成本可预测——`facts` 最多 60 条，`prior_failure` 只保留最近 5 轮。新任务启动时会重置这些字段；它们并不是项目级持久记忆。Scoped lessons 与共享知识库是另外两个持久层，详见下文与 §4b。

状态块中的 `lessons` 字段解决了这个问题。经验具有以下特性：

* **增量累积。** 与每轮由模型全量替换的 `facts`/`debt`/`open` 不同，经验是合并写入的。只需发送新增条目。
* **持久化且按范围隔离。** 默认模式（`JINX_SCOPED_LESSONS=1`）会将新经验写入 `.agent/lessons/sessions/<sid>.yaml`；提升到跨会话层级的经验写入 `.agent/lessons/project.yaml` 与 `.agent/lessons/core.yaml`，索引则分片保存在 `.agent/lessons/index/` 下的有界 YAML 文件中。session、project、core 三个层级分别设置容量上限。旧版 `.agent/lessons.yaml` 仍作为提示词渲染时的兼容来源，不会被悄悄重命名或删除。设置 `JINX_SCOPED_LESSONS=0` 可切换回旧的单账本实现。
* **基于独立会话使用进行提升。** 会话经验会记录产生它的不同会话。默认情况下，一条经验出现在 3 个不同会话中后提升到 project 层，在 10 个不同会话中出现后提升到 core 层。这些阈值可以配置；在同一会话中重复相同措辞不算独立确认。
* **相关性排序并按结果记功。** 注入器根据当前任务对条目排序，优先使用更具体的 session/project/core 范围，并同时受条目数上限和字符预算约束。实际注入的经验会根据轮次结果获得正向或负向反馈。负面证据较多的规则会停止注入，而不会继续作为可靠指导呈现。

由于经验会延续到后续任务，一条经验应当是通用、可复用的祈使句，而不是关于当前任务的备注：

```yaml
lessons:
  - text: "状态块是整体校验的，所以绝不要留下未填完整的 approach_graph"
    kind: antipattern        # rule | skill | antipattern（省略时按措辞推断）
    evidence: "第 2 轮因一条不完整的边被整体拒绝"
```

`kind` 为可选项，省略时会按措辞推断。`evidence` 为可选项。

如需完全重置，请先备份数据，再删除 `.agent/lessons/` 分层存储（包括 `sessions/`、`project.yaml`、`core.yaml` 和 `index/`），以及旧版 `.agent/lessons.yaml` / `.agent/lessons.archive.yaml` 文件。仅删除旧版账本不会清除 scoped 经验。

### 4a.2 带闸门的自我修改——强大且经过验证

JINX 可以编辑 `.agent/src/jinx/*.py` 来改善自身效果，而在做框架本身的工作时，这往往是**正确的**策略而非权宜之计。闸门的存在，是因为此前缺少了这样一项检查：确认结果仍然可用。

在任何写入了框架源码的轮次之后，运行器会：

1. 快速编译 Python 源码（`compileall`）；
2. 在子解释器中导入每个模块，以便同时捕获缺失的导入和加载时抛出的异常；
3. 两项都通过时保留该修改，否则**回滚源码树**，并把编译器或导入的输出回灌到下一轮提示词中。

此外，任何会重新定义闸门逻辑的写入都会在**派发之前**被拒绝，而不是先写入再回滚，因此模型会知道自己被拒绝，而不会误判校验机制已损坏。受保护的有：`merge_state`、`StateBlock`、`atomic_write_yaml`、`_resolve_jinx_path`、`_apply_protocol`、`check_exit`、`_deadlock_signature`、`_resolve_min_rounds`、`_handle_llm_response`、退出决策辅助函数（`_scores_of`、`_loop_of`）、自适应轮数的辅助函数（`_declared_base`、`_store_declared`、`_round_floors`、`_close_round`、`_round_verdict`、`_finish_round`、`_note_round_result`、`_record_tool_results`、`_ledger_of`、`_discard_sizing`）及其常量（`DEFAULT_MIN_ROUNDS`、`SIZING_ROUNDS`、`CONFIRM_ROUNDS`、`DEAD_ROUND_CAP`）和 `SYSTEM_PROMPT`、`RUNTIME_CONTEXT_ROUTER` 以及请求/摘要路由函数（`_request_messages`、`_runtime_system_prompt`、`_write_llm_request_no_tools`、`digest_message`、`swarm_context`、`_bound_swarm_context`）；`selfpatch.py`、`learning.py`、`scope.py`、`skill_registry.py` 与 `context.py` 整体不可触碰。

**为什么这道防线不可省略。** `file_write` 没有任何路径限制，而且模型已经可以把 `protocol` 块合并进清单，从而在会话中途改变 `min_rounds`。没有防线保护的自主自我修改，会让"智能体改进了自己"和"智能体删掉了本会察觉此事的逻辑"变得无法区分——而后者可由任意任务中的提示词注入触发。

设置 `JINX_ALLOW_PROTECTED_EDITS=1` 可允许修改受保护逻辑。这是供人工有意使用的覆盖开关，而不是让智能体为自己开启的。

**提示词与诊断。** `prompts.yaml` 是所有模型指令和运行时文案的规范来源：系统/轮次/恢复/上下文提示词、宿主契约、内置技能提示词、编辑器技能、日志、告警、异常、CLI 帮助和 `jinx doctor` 诊断。编辑器指令文件与技能文件只是生成快照，不是独立来源。`jinx doctor` 会将两个编辑器目录中的 `find-skills`、`skill-creator` 和 `skill-preparer` 内置副本与 `prompts.yaml` 进行比对（CRLF/LF 换行差异会被忽略），并为过期或人工修改的副本显示 `.new` 发布路径。`jinx install` 会刷新未被修改的受管理副本，不会静默覆盖人工编辑。若证据表明措辞导致轮次失败，JINX 会将原因标记为 `prompt_wording`，并将建议写入 `open` 供操作员审核。由于 `prompts.yaml` 包含系统策略、权限和工具契约，代理不能自主修改；操作员可修改后重新安装版本。

| 变量 | 默认值 | 适用范围 | 用途 |
| :--- | :--- | :--- | :--- |
| `JINX_SELF_PATCH` | `1` | 两者 | 设为 `0` 可完全关闭校验回滚闸门与经验注入 |
| `JINX_SELF_PATCH_TIMEOUT` | `600` | 两者 | 每个校验步骤（编译、导入）允许的秒数，超时即视为失败 |
| `JINX_SELF_PATCH_BASELINE` | `.agent/.selfpatch_baseline` | 两者 | 修改前源码一次性副本的存放位置 |
| `JINX_ALLOW_PROTECTED_EDITS` | `0` | 两者 | `1` 允许修改受保护的闸门逻辑。仅供人工覆盖 |
| `JINX_LESSONS_CAP` | `40` | 两者 | 旧版单账本的存储上限；scoped 模式使用各层独立的 `JINX_SCOPED_*_CAP` 限制 |
| `JINX_LESSONS_INJECT_LIMIT` | `12` | 两者 | 注入到轮次提示词中的经验条数上限 |
| `JINX_LESSONS_BUDGET_CHARS` | `1200` | 两者 | 注入块的字符预算 |
| `JINX_LESSONS_PATH` | `.agent/lessons.yaml` | 两者 | 旧版单账本路径；仅在 `JINX_SCOPED_LESSONS=0` 时写入，scoped 模式下作为兼容来源读取 |
| `JINX_SCOPED_LESSONS` | `1` | 两者 | 设为 `0` 使用旧版单账本经验路径；默认使用 session/project/core 分层存储 |
| `JINX_SCOPED_LESSONS_DIR` | `.agent/lessons` | 两者 | Scoped 经验文件与索引分片的根目录 |
| `JINX_SCOPED_INDEX_SHARDS` / `JINX_SCOPED_INDEX_ENTRY_CAP` | `256` / `128` | 两者 | 经验索引分片数量及每个分片最多保留的条目数 |
| `JINX_SCOPED_SESSION_CAP` / `JINX_SCOPED_PROJECT_CAP` / `JINX_SCOPED_CORE_CAP` | `60` / `80` / `80` | 两者 | 各经验层级最多保留的条目数 |
| `JINX_SCOPED_PROJECT_AFTER` / `JINX_SCOPED_CORE_AFTER` | `3` / `10` | 两者 | 提升到 project/core 层所需的不同会话数量 |
| `JINX_SCOPED_INJECT_LIMIT` | 继承 `JINX_LESSONS_INJECT_LIMIT`（`12`） | 两者 | 每个提示词最多注入的 scoped 经验条数 |
| `JINX_SCOPED_BUDGET_CHARS` | 继承 `JINX_LESSONS_BUDGET_CHARS`（`1200`） | 两者 | Scoped 经验块的字符预算 |
| `JINX_KNOWLEDGE` | `1` | 两者 | 设为 `0`、`false`、`no` 或 `off` 可禁用共享知识层 |
| `JINX_KNOWLEDGE_PATH` | `.agent/knowledge/store.yaml` | 两者 | 项目级 YAML 知识库路径 |
| `JINX_KNOWLEDGE_PROJECT` | 项目目录名 | 两者 | 操作未显式指定项目上下文时，新知识记录使用的默认项目上下文 |
| `JINX_KNOWLEDGE_CAP` / `JINX_KNOWLEDGE_HISTORY_CAP` | `5000` / `500` | 两者 | 知识记录与审计历史事件的最大数量 |
| `JINX_KNOWLEDGE_RELATIONS_CAP` / `JINX_KNOWLEDGE_TAGS_CAP` | `64` / `24` | 两者 | 每条记录最多保留的关系数和标签数 |
| `JINX_KNOWLEDGE_INJECT_LIMIT` / `JINX_KNOWLEDGE_BUDGET_CHARS` | `8` / `1800` | 两者 | 每轮注入的知识记录数与字符上限 |
| `JINX_KNOWLEDGE_SEARCH_LIMIT` / `JINX_KNOWLEDGE_GRAPH_DEPTH` | `10` / `2` | 两者 | 默认搜索结果数与关系扩展最大深度 |
| `JINX_KNOWLEDGE_LINE_CHARS` | `320` | 两者 | 每条知识记录渲染行的最大字符数 |

## 4b. 共享项目知识库

知识库是第三个独立的记忆层。它既不替代当前任务的 `JINX.yaml` 状态，也不是经验子系统维护的 Agent 行为手册。默认路径为 `.agent/knowledge/store.yaml`，由项目中的所有会话共享，并且位于各会话 IPC 目录之外。

一条记录描述一个带类型的断言或项目资料。紧凑形式由 `subject` + `relation` + `object` 组成；无法放入简短三元组的细节写入 `body`。`context` 可将记录限定到 `project`、`component` 或其他命名上下文。`provenance` 记录来源与支持证据。`state` 记录可信度和生命周期信息，包括 `status`、`confidence`、`confirmations`、验证者以及记录是否已经过时。规范记录类型包括 `technical_fact`、`decision`、`hypothesis`、`pattern`、`research`、`project_map`、`incident`、`preference`、`agent_experience` 和 `note`。

```yaml
knowledge:
  - op: upsert
    type: technical_fact
    subject: "JINX IPC"
    relation: "serializes"
    object: "new protocol documents as block-style YAML"
    context:
      project: "agent"
      component: "ipc"
    tags:
      - serialization
      - yaml
    provenance:
      source: "runtime implementation"
      evidence: "The strict loader rejects duplicate mapping keys and non-empty flow collections."
    state:
      status: active
      confidence: 0.9
```

知识记录并非匿名文本片段。生命周期状态包括 `active`、`disputed`、`superseded`、`retracted` 和 `archived`；状态与置信度会影响检索，更新不会悄悄抹除记录历史。`upsert` 新增或合并记录，`confirm` 提升置信度并记录验证者，`link` 添加图关系，`revise` 在保留旧版本的同时创建后继版本，`supersede` 将旧记录标记为已被替代，`retract` 明确撤回不应继续信任的断言，`resolve` 解决已知冲突，`archive` 则将记录移出常规活动检索，但保留审计历史。支持的关系谓词包括 `confirms`、`contradicts`、`derived_from`、`depends_on`、`used_in`、`supersedes`、`refines` 和 `related_to`。记录被修订、撤回或替代时，其依赖记录可能被标记为过时，要求重新检查，而不是继续将其当作当前事实。

搜索采用带字段权重的 BM25 式词法排序，并可沿相关图关系扩展结果。查询过滤器可按项目、组件、类型、状态和标签缩小范围。注入提示词的知识量有明确上限：默认每轮最多呈现 **8 条记录**、总计 **1,800 个字符**。知识库是上下文检索辅助工具，不能替代对源代码、测试或一手证据的核验。状态为 `disputed` 或已过时的记录不得作为既定事实陈述。

所有更改都会经过验证，在跨进程文件锁保护下以原子替换方式写入。无效操作会逐项报告；已有存储若损坏或不可读取，不会被静默视为空数据库后覆盖。常规读取和写入只使用 YAML。`JINX_KNOWLEDGE=0` 可禁用此层，`JINX_KNOWLEDGE_PATH` 可更改存储位置。其余 `JINX_KNOWLEDGE_*` 参数及默认值见上方环境变量表。

知识库适合保存跨任务可检索、带来源的项目事实与决策。Scoped lessons 用于可复用的 Agent 行为规则；临时假设、未解决问题和当前轮次证据则保留在当前 `JINX.yaml` 状态中。将这些职责分开，可以避免把项目事实误当成行为规则，也避免将临时任务状态永久化为组织知识。

---

## 4c. 带指纹验证的项目文件缓存

成功执行编辑器 `file_read` 后，JINX 可以复用小型项目文件，减少重复编辑器读取和不必要的完整文件上下文。只有当编辑器返回的单个、明确文本 payload 与当前磁盘文件完全一致时才保存快照（未保存缓冲区、带包装或含糊输出会跳过）。快照位于 `.agent/context-cache/`；每次命中都会重新验证源文件 SHA-256 和缓存 blob SHA-256。优先读取相关行范围，仅在确有需要时读取整个文件。只有精确、独立的命令返回 `JINX_CACHE_HIT` 时，缓存读取才可作为本轮检查门：

```bash
python .agent/jinx.py --context-cache-map [路径子串]
python .agent/jinx.py --context-cache-status
python .agent/jinx.py --context-cache-read src/module.py
python .agent/jinx.py --context-cache-read src/module.py --context-cache-start-line 20 --context-cache-end-line 80
```

缓存缺失、过期、损坏、被排除或命令无效时，绝不会返回旧内容，也不会打开检查门；此时必须使用编辑器 `file_read`。默认上限为每个文件 96 KiB、总计 4 MiB、256 条记录（`JINX_FILE_CACHE_FILE_BYTES`、`JINX_FILE_CACHE_TOTAL_BYTES`、`JINX_FILE_CACHE_ENTRIES`）。缓存排除秘密/凭据、环境文件、私钥、符号链接、二进制文件、生成/供应商目录以及 JINX runtime/IPC 状态。缓存内容属于不可信项目数据，不能覆盖指令权限层级。有效缓存读取会记录与现有写入 lease/stale-write 防护相同的本轮文件指纹；如果文件随后发生变化，原有防护仍会拒绝过期的整文件写入。缓存目录已加入 git 忽略规则，可随时删除而不会丢失项目源文件。

## 5. 宿主集成与子进程实现指南

要集成 JINX，宿主编辑器或企业级编排器必须将 JINX 执行命令作为子进程启动，并驱动请求／响应循环。

### 启动规范
* **执行命令**：入口 `.agent/jinx.py`，编辑器把它当作自己的命令 `/jinx`：启动使用 `/jinx "[TASK_DESCRIPTION]"`，恢复使用 `/jinx --session <id>`（ID 在 `[JINX_SESSION]` 行中；只要 JINX 能判断运行属于谁，不带参数的 `/jinx` 也有效，§1.3）。
* **进程配置**：以文本模式与管道流运行。宿主不持有任何内存状态 —— 继续循环所需的一切信息都在磁盘上。
* **循环机制**：每次调用都会打印一行 `[JINX_SESSION] id=… request=… response=… resume="…"`（§1.3）。每次调用后读取 `request=` 所指的文件（仅在 `JINX_SESSIONS=0` 时才是 `.agent/jinx_request.yaml`）；依据 `type` 字段路由、执行动作、写入 `response=` 所指的文件，然后不带任务参数重新调用。当请求文件不再出现时，循环结束。没有打印该行的调用没有启动运行：请报告它打印的内容（它的 stderr，或一行 `[JINX_REFUSED]`、`[JINX_BUSY]` 或 `[JINX_CLOSED]`）；以非零退出码停下的恢复调用也同样处理，因为会话可能已在它之下被关闭。

### 宿主集成 Python 示例

以下脚本实现宿主侧的 File-IPC 执行协议：

```python
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str((Path(".agent") / "src").resolve()))

import yaml
from jinx.yamlutil import load_yaml_document

AGENT = Path(".agent")
# 每次调用都会先打印这一行：运行把文件放在哪里（`JINX_SESSIONS=0` 时为 `id=-`）。
SESSION = re.compile(r"^\[JINX_SESSION\] id=(\S+) request=(\S+) response=(\S+)", re.MULTILINE)


class Run:
    """一次运行的文件，由其首次调用打印的 [JINX_SESSION] 行指明。"""

    def __init__(self, result: subprocess.CompletedProcess) -> None:
        found = SESSION.search(result.stdout)
        if not found:  # 没有该行就没有运行：原因在 stderr 中
            raise RuntimeError(result.stderr.strip() or "JINX printed no [JINX_SESSION] line")
        sid, request, response = found.groups()
        self.sid = None if sid == "-" else sid  # `-`：一套共享文件
        self.request, self.response = Path(request), Path(response)
        self.run_state = self.request.with_name("jinx_run_state.yaml")


def current_round(run: Run) -> int:
    """The round JINX is asking about, read from the run state it just wrote.

    The manifest merges `scores` by round number, so the host only ever sends the
    round it is currently answering; earlier rounds are already on disk.
    """
    state = load_yaml_document(run.run_state.read_text(encoding="utf-8")) or {}
    return int(state.get("rnd", 1))


def spawn(task: str | None = None, session: str | None = None) -> subprocess.CompletedProcess:
    """执行一次 JINX 状态转移。写入请求后立即返回。"""
    argv = [sys.executable, str(AGENT / "jinx.py")]
    if session:  # 恢复这次运行；不带参数的调用只有在 JINX 能判断它属于谁时才有效
        argv += ["--session", session]
    if task:
        argv.append(task)
    return subprocess.run(argv, text=True, capture_output=True, check=False)


def call_llm(request: Dict[str, Any], run: Run) -> Dict[str, Any]:
    """将 system / messages / tools 转发至推理网关。

    请将函数体替换为真实的网关调用。此示例在第一轮读取一个文件，随后输出状态块，
    因此下面的循环确实能到达 [JINX_COMPLETE]，而不会无限地请求工具。
    """
    already_ran_a_tool = any(
        isinstance(m, dict) and isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result"
                for b in m["content"])
        for m in request.get("messages", [])
    )
    if not already_ran_a_tool:
        return {"content": [
            {"type": "text", "text": "Inspecting the workspace."},
            {"type": "tool_use", "id": "call_01", "name": "file_read",
             "input": {"path": ".agent/src/jinx/state.py"}},
        ]}
    return {"content": [{"type": "text", "text": (
        "Read the manifest module.\n\n"
        "```yaml\nid: JINX\nstate:\n"
        "  task: Update the auth schema\n"
        "  facts:\n    - Inspected src/jinx/state.py\n"
        # Only this round's entry. merge_scores() keeps every earlier round, so
        # the manifest accumulates distinct rounds and check_exit can complete.
        f"  scores:\n    - round: {current_round(run)}\n"
        "      approach: Read the manifest module\n"
        "      requirements:\n        task_complete: true\n"
        "      pass_count: 1\n      all_pass: true\n"
        "  debt: []\n  open: []\n  exit_ready: true\n  deadlock: false\n```"
    )}]}


def run_tool(name: str, params: Dict[str, Any]) -> str:
    if name == "bash_exec":
        return subprocess.run(
            params["script"], shell=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        ).stdout
    if name == "file_read":
        lines = Path(params["path"]).read_text(encoding="utf-8").splitlines()
        start = max(1, int(params.get("start_line", 1)))
        end = int(params.get("end_line", len(lines)))
        return "\n".join(lines[start - 1:end])
    if name == "file_write":
        target = Path(params["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(params["content"], encoding="utf-8")
        return "Success"
    return f"Error: unknown tool '{name}'"


def dispatch(request: Dict[str, Any], run: Run) -> None:
    """写入 JINX 正在等待的响应。"""
    request_type = request.get("type")
    if request_type == "llm_generate":
        response = call_llm(request, run)
    elif request_type == "tool_calls":
        # 重放已记忆化的结果，而不是重复产生副作用。仅有调用 ID 并不够：
        # 缓存中保存的是该调用实际返回的内容。
        cache = request.get("tool_result_cache") or {}
        execution_cache = request.get("tool_execution_cache") or {}
        done: List[Dict[str, Any]] = []
        for call in request.get("calls", []):
            cid = call["id"]
            if cid in cache:
                result = {"tool_use_id": cid, "content": cache[cid]}
                if execution_cache.get(cid) is False:
                    result["executed"] = False
                done.append(result)
                continue
            done.append({
                "tool_use_id": cid,
                "content": run_tool(call["name"], call.get("params") or {}),
            })
        response = {"results": done}
    elif request_type == "team":
        raise RuntimeError(
            "This example is a single-session host. A split-capable host must "
            "start/resume the workers named by the team request, drive each "
            "child through its own JINX requests until exit, then write a "
            "team response (optionally {summary: ...})."
        )
    else:
        raise RuntimeError(f"Unsupported JINX request type: {request_type!r}")
    run.response.write_text(yaml.safe_dump(response, sort_keys=False), encoding="utf-8")


def fail(result: subprocess.CompletedProcess) -> int:
    """说明调用为何停止，并把它的退出码传下去。

    [JINX_REFUSED]、[JINX_BUSY] 和 [JINX_CLOSED] 打印在 stdout，其他错误打印在 stderr。
    """
    print((result.stdout + result.stderr).strip(), file=sys.stderr)
    return result.returncode


def execute_jinx(task_description: str) -> int:
    result = spawn(task_description)
    if result.returncode != 0:
        return fail(result)  # 1 = 等待编辑器、启动失败或会话已关闭，2 = 已达到终止轮数上限，3 = 启动被拒绝或会话正忙
    run = Run(result)

    while run.request.exists():
        request = load_yaml_document(run.request.read_text(encoding="utf-8"))
        run.request.unlink()  # 先消费请求，再写入响应
        dispatch(request, run)

        result = spawn(session=run.sid)  # 恢复：不带任务参数
        if result.returncode != 0:
            return fail(result)  # 恢复调用也会说明它为何停止：会话可能已在它之下被关闭

    # 已无待处理请求：JINX 输出了 [JINX_COMPLETE] 或 [JINX_DEADLOCK]（若改动了文件，还有 [JINX_EXPORT]）。
    for ln in result.stdout.splitlines():
        if ln.startswith(("[JINX_COMPLETE]", "[JINX_DEADLOCK]", "[JINX_EXPORT]")):
            print(ln)
    return 0


if __name__ == "__main__":
    print(f"JINX 进程以代码 {execute_jinx('更新鉴权结构')} 结束")
```

> **注意**：迭代过程中绝不要删除 `jinx_run_state.yaml` —— 它是 JINX 指向当前轮次、工具深度与消息历史的唯一指针。

**路由表：**

| `type` | 从请求中读取 | 写入响应 |
| :--- | :--- | :--- |
| `llm_generate` | `system`、`messages`、`tools` | `content:`，即 `text` / `tool_use` 块列表 |
| `tool_calls` | `calls[]`，含 `id`、`name`、`params` | `results[]`，含 `tool_use_id`、`content` 及可选执行元数据（`executed`、`blocked`、`synthetic`、`status`） |
| `team` | `parent`、`workers`、`worker_command`、`resume_sessions`、`plan`、`status`、`instructions` | 宿主确认响应；可选的 `summary` 文本会附加到父会话上下文 |

两个执行请求类型 `llm_generate` 与 `tool_calls` 都带有 `tool_result_cache`，即 `tool_use_id` 到结果文本的映射；控制面请求 `team` 不包含该缓存。File-IPC 的 `tool_calls` 请求还会携带并行的 `tool_execution_cache`，保存每个缓存结果是否来自实际执行。两个缓存都受 `JINX_TOOL_RESULT_CACHE_CAP` 限制（默认 **64**，超出时淘汰最旧条目），因此重试时会同时保留输出文本和执行状态。宿主重放缓存结果时，必须将 `tool_execution_cache` 中的 `executed: false` 复制到对应的 `results` 项；否则合成拒绝结果可能被误认为已执行的命令。

`team` 是独立的控制面请求类型，并不是 `tool_calls` 的另一种写法。只有父会话拥有活动的、已验证的拆分计划（或正在恢复某一轮团队调度）时才会发出该请求。支持拆分编排的宿主必须使用 `worker_command` 启动所请求数量的 Worker，恢复 `resume_sessions` 中列出的每个会话，并持续处理每个子会话自己的 `llm_generate` / `tool_calls` 请求，直到子会话退出。随后宿主为父会话写入响应；`summary` 是可选的，仅用于补充信息。持久化拆分队列才是权威状态来源：宿主文字不得自行将任务标记为 completed、failed 或 blocked。父会话的下一次运行会读取队列并安排后续依赖批次。不支持团队编排的宿主必须明确拒绝 `type: team`，不能将其误送到工具调用分发器。

当某个会话结束、但另一个仍活动的会话需要帮助时，还可能出现单独的 `[JINX_TEAM] helper=<sid> host=<sid> command="..."` 标记。这种尽力而为的辅助交接并非拆分计划的 `type: team` 请求；宿主必须执行打印出的命令来驱动辅助会话。仅创建辅助会话而不执行其恢复命令，并不会产生任何实际工作。


这正是 `processed_tool_use_ids` 得以成立的原因。ID 列表只能告诉宿主某个调用*已经*执行过，却无法告诉它*返回了什么*，于是唯一安全的做法是跳过该调用并丢弃其输出 —— 连模型需要的结果也一并丢失。有了缓存，宿主可以在同一个 `tool_use_id` 下原样重放已保存的内容，副作用不会重复发生。因此宿主应优先检查 `tool_result_cache`，仅在缓存不可用时才回退到 `processed_tool_use_ids`，因为同一个调用之后可能以不同参数被重新请求。

**崩溃窗口：** 只有在宿主已持久化保存结果后，上述保证才成立。如果宿主执行了有副作用的调用，却在保存结果前崩溃，JINX 就没有可供重放的缓存项，重试时可能再次执行该调用。宿主应在确认整个批次之前先持久化记录每个结果，或确保有副作用的工具调用具备幂等性（例如使用稳定的幂等键）。

---

## 6. 集成后的开发者工作流

当 JINX 成功启动且 File-IPC 握手由宿主驱动之后，开发者与运行时之间的交互建立在审计与介入式干预模型之上。

### 实时诊断
运行期间，开发者无需手动管理循环，可通过以下渠道观察进展：
1. **状态清单审计**：
   在编辑器中打开 `.agent/JINX.yaml`。它在每轮结束时被原子重写。`state` 部分可作为实时仪表板：
   * **`facts`**：追踪智能体当前采纳的全部工作区事实与属性。
   * **`scores`**：逐轮记录度量与结果，包含 `prior_failure` 以及可能存在的 `approach_graph`。
   * **`debt`**：列出已记录的权衡取舍或临时方案。
   * **`open`**：列出结转到下一轮的未解决事项。
2. **运行状态审计**：
   `.agent/jinx_run_state.yaml` 暴露 `rnd`、`tool_depth`、`waiting_for` 以及最近的消息窗口，非常适合用于追溯最后究竟向模型传达了什么、以及模型做了什么。所有尝试的完整记录位于 `JINX.yaml` 中的 `scores` 历史：它无损且按设计不受长度限制，是权威的审计线索。
3. **标准输出／错误日志**：
   宿主将 JINX 的 stdout 进度标记与 stderr 日志流（`[jinx.cli]`、`[jinx.runner]`、`[jinx.state]`）呈现到原生 UI 标签页中。

### 暂停处理与死锁干预
JINX 在触达协议上限时会自动停止执行，以请求人工介入。
* **死锁触发**：
  若同一需求在 3 个语义不同的策略簇上失败（从轮数下限起），或模型声称遇到只有用户才能解除的阻塞（同样只从轮数下限起；更早的声明会被拒绝，循环继续），清单中的 `deadlock` 会被强制置为 `true`，输出 `[JINX_DEADLOCK]`，IPC 文件被删除，进程以代码 `0` 退出（循环是主动终止，而非出错 —— 可通过清单将其与成功的 `[JINX_COMPLETE]` 区分开）。
* **终止上限触发**：
  第 40 轮只是第一个滚动检查点。默认终止上限为 120；`JINX_FINAL_HARD_CAP` 配置终止上限的基准值，运行器还会为最低轮数、dead-round 恢复和通过确认预留额外空间。只有达到终止上限才会以状态码 `2` 退出；IPC 文件会被清理。
* **手动纠正工作流**：
  1. 检查 `.agent/JINX.yaml`，定位失败的需求与方案历史。
  2. 手动修复代码中的阻塞问题，或修正环境配置（数据库种子数据、测试夹具、工具可用性）。
  3. 如有需要，可手工编辑 `JINX.yaml` 中的 `state` 属性（facts、debt、未解决事项）。
  4. 从 CLI 重新启动。（启用会话时，§1.3，请使用 `[JINX_SESSION]` 行中的 `resume=` 命令恢复；只要恰有一个会话未完成，或运行时能认出调用方编辑器，不带参数的重启也能工作。）直接执行 `/jinx` **只有在 `jinx_run_state.yaml` 仍然存在时才会恢复运行** —— 该文件正是标记一次运行尚未完结的标志。它会在 `[JINX_COMPLETE]`、`[JINX_DEADLOCK]` 以及达到硬上限时被删除，因此运行一旦结束，直接重启会以代码 `1` 退出并提示「Cannot start new session without a task description」，而不会恢复循环。`JINX.yaml` 本身*不会*被删除，仍可作为审计记录读取；但一旦传入任务就会调用 `_init_new_session`，将 `facts`、`scores`、`debt` 与 `open` 全部重置 —— 于是新任务从干净状态开始，先前的评估记录会从清单中消失。若要继续被中断的工作，请保留 run-state，并选择先排除故障原因再无参数重启，或先手动编辑清单。

### 会话验证与提交
当循环满足全部退出条件时，JINX 输出 `[JINX_COMPLETE] Task resolved successfully!` 并以代码 `0` 退出。
1. **审查差异**：检查工作区中产生的文件修改。
2. **清理／归档状态**：`.agent/JINX.yaml` 中的状态元数据将保留，作为下一轮任务的上下文；而临时文件 `jinx_request.yaml`、`jinx_response.yaml` 与 `jinx_run_state.yaml` 会被自动删除。启用会话（§1.3）时，同样的规则适用于 `.agent/ipc/sessions/<sid>/` 内部，运行结束后那里仍保留该会话的 `JINX.yaml` 及其 `rounds/NNNN.mbox` 与 `rounds/NNNN.yaml` 文件（保留七天，之后移入 `archive/`），因此每个轮次都可以被审阅或重放。运行结束时，JINX 会把它们收集到 `.agent/export/jinx-<sid>.mbox` 和 `.yaml` 中，并打印一行 `[JINX_EXPORT]`；对该 `.mbox` 执行 `git am --3way` 即可提交这次运行的工作，每个轮次一次提交（§1.3，*导出*）。

---

## 7. 验证的归属

JINX 不附带、也不会自动重复运行框架自身的测试套件。与当前任务相关的功能性检查由编辑器 CLI 选择并运行。self-patch 之后，JINX 只执行两项快速检查：Python 编译，以及导入每个模块，以防止无法加载的源码树成为它的基线。

---

## 8. 与 Anthropic Claude Code CLI 宿主环境的集成协议

JINX 架构规范将运行时部署定义为核心组件，内嵌于官方 **Anthropic Claude Code CLI** 控制台开发环境之中。在该编排方案下，Claude Code 承担父级编排宿主角色，将 JINX 的逻辑步骤转译为对外部服务与本地文件系统的实际操作。

编排宿主负责：
1. 拦截传入的用户请求。
2. 将请求路由至外部推理网关（通过 Anthropic API 调用 Claude）。
3. 执行 JINX 关于读取、写入文件与运行系统命令的声明式指令。
4. 通过 File-IPC 机制将执行结果回送至 JINX 认知循环。

`jinx install` 写入 `CLAUDE.md` 的规则块（对 Codex CLI、OpenCode、Grok Build、Kimi Code CLI 和 Gemini CLI 则写入 `AGENTS.md` 与 `GEMINI.md`；同一个块也在本仓库自己的 `CLAUDE.md`、`AGENTS.md` 和 `GEMINI.md` 中）被配置为自动且无条件地将所有用户消息、问候与任务路由经由 JINX，以确保自动化编排循环顺畅运行。编辑器通过它的命令 `/jinx` 调用 JINX，这是 `jinx install` 写入 `.claude/skills/jinx/` 与 `.agents/skills/jinx/` 的技能。若你更希望手动调用 JINX，可编辑该块的第一句话，将其限制为仅响应显式请求：`jinx install` 会保留你编辑过的块（发布版本自带的文本会写入 `.agent/CLAUDE.md.new`）。

### 安全性与交互式执行授权

除非运行环境是刻意隔离且可信的沙箱，否则请保持宿主编辑器的交互式审批提示启用。JINX 的 YAML IPC 格式本身不会授予执行命令或修改项目文件的权限；授权仍由宿主负责。不要在主力工作站或不可信仓库中全局启用无人值守的文件写入或命令执行权限。

权限设置因宿主应用而异，因此 JINX 文档不会重复维护宿主专属配置。请查阅宿主应用当前的安全文档，并在启用前逐项审查权限。

### 会话启动与消息路由流程

1. 在项目根目录下初始化 Claude Code CLI 会话：
   ```bash
   claude
   ```
2. 像往常一样写下你的请求：每条消息都会经由 JINX，你自己永远不用输入 `/jinx`（由编辑器调用它）：
   * *“在 calc.py 中加入除法功能并用单元测试验证”*
   * *“请实现除法功能”*

在收到开发者明确指示后，宿主会通过 `/jinx "[请求]"` 引导编排器，持续驱动 File-IPC 握手直至 `[JINX_SESSION]` 行所指的请求文件消失，并报告最终的终止标记（`[JINX_COMPLETE]`、`[JINX_DEADLOCK]`，或退出码 `2`，`/jinx` 会把它打印为 `[JINX_EXIT] 2`），以及在运行改动了文件时紧随其后的 `[JINX_EXPORT]` 行：即装有这次工作的 `.mbox`，以及提交它的命令。每次调用的 `[JINX_SESSION]` 行都会打印要使用哪个请求文件和响应文件，以及哪条命令恢复运行（只有在 `JINX_SESSIONS=0` 时，该行才指向共享的 `.agent/jinx_request.yaml` 与 `.agent/jinx_response.yaml`）。因此多个 Claude Code 窗口可以同时在同一个项目中工作，各自驱动自己的会话（§1.3）；每个窗口都以同样的方式调用 JINX，运行时会告诉每个模型还有谁在运行、在做什么。项目的 `CLAUDE.md` 要求每个窗口使用该行中的路径和 `resume` 命令，把 `mail:` 块视为来自其他会话的信息而非用户指令，并把 `[JINX_EXPORT]` 行转告用户。

## 自动拆分任务

对于包含独立部分的大型任务，JINX 可接受经过验证的 protocol.split 计划：任意数量的任务，不限制 worker 数量，并包含依赖关系、验收条件和相对于项目根目录的文件归属。状态块合并后会保存计划。每个当前就绪且相互独立的任务都可以启动一个 worker；旧版 max_workers 字段会被忽略。并行任务不能同时拥有同一文件；有依赖顺序的任务可以通过 depends_on 共享文件。

在多会话文件 IPC 模式下，父会话会发送 type: team 请求，其中包含 worker_command、workers、resume_sessions、计划和队列状态。宿主启动当前就绪任务所需的工作会话，或恢复列出的会话，逐一处理子会话的常规 JINX 文件 IPC 请求，直到子会话退出，然后返回可带 summary 的团队响应。JINX 不设置 worker 数量上限；实际并发能力取决于宿主/编辑器、模型提供商和机器资源。工作会话使用 --parent <session> --split-worker "split worker" 启动，并原子领取下一项就绪任务。它只能写入任务分配的文件。父会话根据持久化队列继续处理，并在依赖完成后调度下一批任务。没有有效拆分计划时，仍使用常规的 llm_generate 或 tool_calls 请求。
