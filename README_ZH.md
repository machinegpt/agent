![Screenshot](images/agent.jpg)

[English](README.md) | [Русский](README_RU.md) | [中文](README_ZH.md)

<p align="center">
  <img src="https://img.shields.io/badge/JINX-Enterprise_Agent_Runtime-0F172A?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyTDIgN2wxMCA1IDEwLTV6TTIgMTdsOCA0IDgtNE0yIDEybDggNCA4LTQiLz48L3N2Zz4=" alt="JINX Badge" />
  <img src="https://img.shields.io/badge/version-1.5.0--enterprise-2563EB?style=for-the-badge" alt="Version Badge" />
  <img src="https://img.shields.io/badge/architecture-File_Based_IPC_State_Machine-0D9488?style=for-the-badge" alt="Architecture Badge" />
  <img src="https://img.shields.io/badge/integration-ReEntrant_Single_Step_Process-059669?style=for-the-badge" alt="Integration Badge" />
  <img src="https://img.shields.io/badge/license-JINX_EULA-DC2626?style=for-the-badge" alt="License Badge" />
</p>

<p align="center"><strong>许可协议：</strong><a href="LICENSE.md">JINX 最终用户许可协议（英文正式文本）</a> · <a href="LICENSE_RU.md">Русский</a> · <a href="LICENSE_ZH.md">中文</a></p>

<h1 align="center">JINX – 企业级主权智能体运行时规范</h1>

<p align="center">
  <strong>JINX 技术规范：这是一个隔离的、有状态的、由协议驱动的认知循环，被设计为在软件工程宿主环境内部以子进程方式运行。</strong>
</p>

---

## 使用托管的 CPython 3.15 安装

JINX 需要 **CPython 3.15 或更高版本**，不再支持旧版 Python。无需预先安装 Python、创建虚拟环境或手动运行 `pip`：[uv](https://docs.astral.sh/uv/) 会自动下载并管理当前可用的最新 CPython 3.15 补丁版本，以及隔离的 JINX 工具环境。需要 uv 0.13.15 或更高版本。

通过编辑器自带的终端/CLI 一次性安装 uv。如果 `uv --version` 已显示 0.13.15 或更高版本，可跳过此步骤。

macOS / Linux：

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
```

然后安装 JINX、更新持久 PATH 并运行项目安装器。`uv tool install` 会将 CLI 安装到持久隔离的工具环境中，如果尚未安装托管 CPython 3.15，uv 会自动下载。首次安装到项目时，运行 `uv tool run --python 3.15`，由于上一步已经安装了 CLI，uv 会复用已安装的 JINX。首次调用不依赖当前终端是否已经刷新 PATH：

```bash
uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent
uv tool update-shell
cd /path/to/your/project
uv tool run --python 3.15 jinx install
```
### Docker 与容器

仓库**不提供** Dockerfile、Compose 文件、Containerfile 或预构建镜像。以下步骤是在已有 Debian/Ubuntu Linux 容器内安装 JINX，并非构建 JINX 镜像。其他基础镜像请使用对应包管理器安装 `ca-certificates`、`curl` 和 `git`。

**1. 以 root 安装系统依赖**（例如在构建自定义镜像或容器管理 shell 中执行）：

```bash
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  ca-certificates curl git \
  && rm -rf /var/lib/apt/lists/*
```

**2. 切换到在容器内通过编辑器 CLI 运行 JINX 的同一个非 root 系统用户**。先将项目挂载到稳定且可写的路径，并确保容器用户的 UID/GID 对该 volume 有写权限。`uv` 和 JINX CLI 必须安装在这个用户自己的 `HOME` 中，不要以 root 安装后再由另一个用户运行 JINX：

```bash
# 以编辑器/JINX 运行用户执行，不要以 root 执行。
set -euo pipefail
curl --proto '=https' --tlsv1.2 -LsSf -o /tmp/uv-install.sh https://astral.sh/uv/install.sh
sh /tmp/uv-install.sh
rm /tmp/uv-install.sh
export PATH="$HOME/.local/bin:$PATH"
command -v uv
uv --version  # 必须为 0.13.15 或更高版本

# 为该用户安装 CLI 和受管理的 CPython 3.15 环境。
uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent
command -v jinx
jinx --help

# 仅在项目可写 volume 已挂载后执行。
cd /workspace/project  # 替换为实际挂载的项目路径
jinx install
jinx doctor
```

确保运行用户的 `$HOME/.local/bin` 保留在运行时 `PATH` 中（若在 Dockerfile 构建镜像时安装，应将 PATH 持久化到最终镜像环境）。请将项目工作区、`.agent/` 运行状态、会话 IPC 和宿主管理的 worker worktree 放在可写的持久化存储上。容器重启后应保持相同的绝对挂载路径，路径改变可能使保存的项目/worktree 路径失效，并导致会话难以恢复。容器运行用户的 UID/GID 必须能写入项目 volume，只读 volume 或由其他 UID 所有的 volume 会导致 `jinx install` 失败。不要在目标项目 volume 尚未挂载时、于 Docker 镜像构建阶段执行 `jinx install`：安装器会将 runtime 和编辑器集成文件写入该项目。

容器 shell、`docker exec`、终端、tmux 面板或后台进程**不属于编辑器原生子代理 API**。只有当实际运行任务的编辑器提供可调用的原生 spawn/resume API，并能让每个子上下文访问同一挂载项目和共享 IPC 根目录时，宿主才可以声明 `host_team.available: true`。否则必须报告该能力不可用，JINX 将使用单会话 `state.phases` 流程。仓库没有 Docker 构建配置，因此这里没有可运行的仓库自带镜像构建流程。
**所有涉及项目或代码库的请求都必须使用 FULL**，包括实现、调试、测试、构建、架构设计、代码问题、解释、搜索以及看似简单的微小修改。不存在自动的只读问题或小改动例外。`light` 预检深度会按任务规模控制调研和设计的深度，但不会跳过任务接收、代码库发现和设计阶段。**只有用户明确要求直接处理/不使用 JINX 时才允许 DIRECT**，与该项目无关的一般对话无需项目路由。显式调用 `/jinx` 始终使用 FULL。

**从源码仓库安装。** `.python-version` 选择 CPython 3.15。克隆仓库后运行 `uv tool install --managed-python --python 3.15 .`（首次安装时不要使用 `--force`），然后运行 `uv tool update-shell`。如果尚未安装托管 Python 3.15，uv 会自动下载。首次安装到另一个项目时，运行 `uv tool run --python 3.15 jinx install /path/to/your/project`，重启终端/编辑器后即可直接运行 `jinx install /path/to/your/project`。这会创建持久隔离的 CLI 工具环境，不会让目标项目的 `/jinx` 技能依赖源码克隆中的临时 `.venv`。在克隆仓库中开发时，使用 `uv sync --managed-python --python 3.15` 和 `uv run --managed-python --python 3.15 ...` 执行本地命令。

`jinx install` 会设置以下内容，然后运行 `jinx doctor`：

| 位置 | 内容 |
| :--- | :--- |
| `.agent/` | 运行时（`jinx.py` 和 `src/jinx/`）以及 JINX 许可协议文本（`LICENSE.md` 及其译本），JINX 的运行状态、轮次文件与教训会在工作过程中出现在这里 |
| `CLAUDE.md`、`AGENTS.md`、`GEMINI.md` | JINX 规则，每个编辑器一个指令文件（Claude Code 读取 `CLAUDE.md`，Codex CLI、OpenCode、Grok Build 与 Kimi Code CLI 读取 `AGENTS.md`，Gemini CLI 读取 `GEMINI.md`），位于 `<!-- JINX:BEGIN … -->` 与 `<!-- JINX:END -->` 之间，它们周围的文字仍归你所有 |
| `.claude/skills/`、`.agents/skills/` | 命令 `/jinx`（`jinx/` 技能）位于两个编辑器技能目录中，旧的内置辅助技能不再安装。Claude Code 读取第一个文件夹，Gemini CLI、Codex CLI、OpenCode、Grok Build 与 Kimi Code CLI 读取第二个 |
| `.gitignore` | 在使用 JINX 的项目中排除已安装的 JINX runtime、专属技能、仅由 JINX 创建的指令文件和运行状态，包含项目自有文本的指令文件仍可由 Git 跟踪，runtime 排除块与状态块分开管理，且不会写入 JINX 自身源码仓库 |

**`/jinx` 是什么。** `/jinx` 是启动 FULL runtime 会话的编辑器命令/技能，宿主可按路由规则自动选择它，用户也可显式调用以强制使用 FULL。它会原样传递请求并返回 JINX 输出。在 Claude Code 中，技能会直接启动运行时，因此模型无需编写 shell 命令，消息也无需 shell 转义：引号、`$`、反引号以及任何语言的文本都会原样传递。Codex CLI、OpenCode、Gemini CLI、Grok Build 和 Kimi Code CLI 会按照技能指令通过 bash 或 PowerShell 执行相应命令。DIRECT 例外会完全绕过 `/jinx`，不会创建 JINX 会话或 IPC 状态。

发布 wheel 还包含构建时生成的 `runtime-manifest.yaml`，其中记录完整的 Python/YAML 模块清单及每个文件的 SHA-256。安装或诊断前，安装器会将该清单与软件包中的实际字节逐项核对，缺失、多余或被修改的运行时模块会使 release kit 被判定为不完整，而不会静默地产生部分安装。

`jinx doctor` 可随时运行：它会通过 `PATH`、`UV_INSTALL_DIR` 和标准用户安装目录查找 uv，检查 uv 0.13.15+、每个 `/jinx` 技能中绑定的 CPython 3.15 解释器、这些确切环境中的运行时依赖导入及最低版本、运行时模块加载，以及端到端的 `/jinx --peek` 启动。同时检查编辑器规则/技能、Git 和 `PATH` 中的受支持编辑器命令。`doctor` 会将每个已安装的 runtime 模块/资源和全部三份许可证与当前经过验证的 release payload 逐字节比较：缺失、修改、不安全或未列出的 runtime 文件都会报告 `FAIL`，而不是警告。过时的受管指令块和生成的 `/jinx` 技能也会报告 `FAIL`。`jinx install` 会从当前 release 更新这些 JINX 自有文件，同时保留指令文件中 JINX 标记之外的项目文本。`.gitignore` 中的两个 JINX 受管区块也会从当前源更新。JINX 还会报告已被 Git 跟踪的 runtime 文件，因为 ignore 规则不会自动取消索引中已有的文件。如果已安装的 JINX 启动器目录不在 `PATH` 中，CLI 会将其加入子进程 `PATH`，并调用 `uv tool update-shell` 修复持久 shell 配置。由于子进程无法修改已运行的父进程环境，持久更新成功后会先显示警告，直到重启编辑器，如果 uv 无法持久保存修复，则 `doctor` 会报告 `FAIL`。PATH 其他位置上正常的系统 Python 不会掩盖技能实际使用环境中的故障。`jinx install` 结束时也会给出同样的就绪报告（`JINX is ready`）。
同一项目中的并发 `jinx install` 和 `jinx doctor` 会通过 `.agent/.install.lock` 串行执行，避免 runtime、manifest 和技能文件更新互相覆盖。默认等待 180 秒，可通过 `JINX_INSTALL_LOCK_TIMEOUT_S` 调整，超时后命令会安全退出并提示重试。

**更新。** 使用 `uv tool upgrade jinx --python 3.15` 更新全局 CLI，然后在需要更新已复制 runtime 或技能的项目中运行 `jinx install`。只有在确实需要最新 CPython 3.15 补丁版本时才运行 `uv python upgrade 3.15`，不要在每次 JINX 启动时运行它。项目内的 runtime 是经过验证的当前 release 的精确部署副本：`jinx install` 会替换已修改的受管模块，删除过时/未列出的模块和旧 `.new` 副本，并刷新生成的 `/jinx` 技能及带标记的 JINX 指令块。自定义代码应放在 `.agent/src/jinx/` 之外；指令文件中 JINX 标记之外的项目文本会保留。对于没有标记的旧指令文件，安装器不会盲目覆盖：`doctor` 会报告 `FAIL`，并提供当前区块供手动迁移。只要存在活动 JINX 运行，就禁止更新，即使使用 `--force` 也不例外。`--force` 只用于绕过禁止安装到用户主目录或文件系统根目录的安全检查。从源码克隆运行时以仓库中的源文件为准；安装后的 wheel 则使用构建时生成且经过哈希验证的 release kit。

**Windows。** 默认情况下，`jinx install` 会为两个编辑器技能组生成 PowerShell 命令。若 Claude Code 使用 Git Bash，请使用 `jinx install --claude-shell bash`，若 AGENTS.md 编辑器组使用 Git Bash，请使用 `jinx install --agents-shell bash`。

**如果行不通**
- *找不到 `uv` 或 `jinx`：* 重新安装前先检查 `UV_INSTALL_DIR`、`~/.local/bin/uv` 和旧版路径 `~/.cargo/bin/uv`（Windows 在这些目录中使用 `uv.exe`），如果 uv 位于 PATH 之外，请使用其绝对路径运行。JINX 也会搜索这些目录，并将它们加入子进程 PATH。如果 uv 不存在，请使用上面的官方安装程序安装。若全局 CLI 尚未安装，则执行 `uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent`，否则需要时执行 `uv tool upgrade jinx --python 3.15`。随后运行 `uv tool update-shell`，并在项目目录运行 `uv tool run --python 3.15 jinx install`。如果编辑器尚未继承修复后的 PATH，请重启一次。无需系统 Python、`pip`、`venv` 或操作系统 Python 软件包。
- *`jinx` 已安装但 uv 工具目录不在 `PATH` 中（Windows 上常见）：* 执行 `uv tool update-shell`，重新打开编辑器终端，然后再次运行 `jinx install`。
- *从源码克隆安装：* 执行 `git clone https://github.com/machinegpt/agent`、`cd agent`、`uv tool install --managed-python --python 3.15 .`、`uv tool update-shell`，然后运行 `uv tool run --python 3.15 jinx install /你的/项目路径`。不要从临时开发 `.venv` 安装 CLI。如需在克隆仓库中开发，再运行 `uv sync --managed-python --python 3.15` 创建开发环境。

**或者让编辑器自动完成初始化。** 告诉它：*“使用自己的终端/CLI 检查 `uv --version`。如果 uv 不存在或低于 0.13.15，请使用该操作系统的官方安装程序安装/更新：macOS/Linux, `curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh | sh`，Windows PowerShell, `powershell -NoProfile -ExecutionPolicy Bypass -Command \"irm https://astral.sh/uv/install.ps1 | iex\"`。只有在 `jinx` 不存在时才安装全局 CLI（`uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent`），如果已安装且需要更新，则运行 `uv tool upgrade jinx --python 3.15`。如果 uv tools 目录不在 PATH 中，则运行 `uv tool update-shell`。然后在项目目录运行 `uv tool run --python 3.15 jinx install`。该命令会复用已安装的 JINX，不依赖当前终端是否已刷新 PATH。PATH 可用后，才直接运行 `jinx install`。`jinx doctor` 仅用于诊断或验证修复。如果已运行的编辑器尚未继承修复后的 PATH，则重启一次。修复 doctor 报告的所有错误。不要使用系统 Python 或 pip。”* 编辑器通过自己的 CLI 完成安装，只有遇到真实的 shell 或网络权限阻止时才请求许可。

---

## 1. 核心架构与进程间通信（IPC）

JINX 是一个智能体运行时，被设计为在宿主环境（如 IDE、命令行编辑器或企业级编排器）内部运行。JINX 运行时本身不具备独立的网络访问能力，也不包含与外部服务的直接集成，所有模型调用、文件操作与命令执行请求均通过文件交由宿主编辑器代为完成。

运行时仅使用**单一的基于文件的 YAML IPC 传输**。每次进入认知循环以启动或恢复运行的 `/jinx` 调用只推进一次状态机，并在 `.agent/` 中交换块样式 YAML 请求、响应和运行状态文件。§1.4 中的管理命令会单独分发，不会推进会话状态。

**一个代理群，独立会话。** 每个嵌套启动都会继承父会话的协作房间。每个代理仍有自己的 transcript、运行状态、收件箱和 IPC 文件，房间看板与 `to: room` 邮件由团队共享。Split 任务可以声明 `reads` 和 `writes`：调度器会推迟互相冲突的并发读写，并在任务执行和等待审核期间保留路径预留。这是协作式调度而非安全边界，宿主编辑器仍控制真实文件权限，JINX 无法拦截未声明路径上的宿主写入。宿主确认任意正数的原生子代理并发容量后，新的 session-backed 根任务即可进行原生派发。root 协调者围绕有意义且相互独立的工作流设计任务图。runtime 按已验证容量派发就绪且无冲突的 assignment，并在需要时安排后续波次。计划使用宿主管理的 Git worktree，不存在固定的五角色名单或最低 worker 数量。若原生能力缺失或未验证，则使用单会话 `state.phases` 回退，不会伪造子代理。

### 1.1 基于文件的 IPC（默认）

每次进入运行器以启动或恢复运行的 `/jinx` 调用都会完成状态机的 **恰好一次状态转移**，随后进程退出。§1.4 中的管理命令（`--peek`、`--export`、`--close` 和 `--wait`）会在运行器之前处理，不会推进会话。宿主只需不带任务参数再次调用它，整个循环即可继续推进。全部连续性信息都保存在磁盘上，因此运行时能够承受宿主重启、编辑器崩溃以及任意进程返回码。

该通道由三个文件构成，路径均相对于 `.agent/` 目录解析：

| 文件 | 写入方 | 用途 |
| :--- | :--- | :--- |
| `jinx_request.yaml` | JINX | 请求宿主执行的动作 |
| `jinx_response.yaml` | 宿主 | 该动作的执行结果 |
| `jinx_run_state.yaml` | JINX | 轮次计数、工具调用深度、消息历史以及 `waiting_for` 指针 |

> **多个编辑器同时工作。** 默认情况下，每次运行都在自己的*会话*中，拥有这些文件（以及 `JINX.yaml`）各自的一份，位于 `.agent/ipc/sessions/<sid>/` 下，因此同一项目中的两个编辑器不再互相覆盖对方的请求和响应。每次启动或恢复运行的调用都会打印一行 `[JINX_SESSION] id=… request=… response=… resume="…" [others=N]`，给出确切的路径、下一步要运行的确切命令，以及有多少个其他会话在运行。设置 `JINX_SESSIONS=0` 即可恢复本节所述的 `.agent/` 中那一套共享文件（此时同样会打印该行，其中 `id=-`）。没有打印该行的启动/恢复调用没有启动运行：原因在 stderr 中，或者（JINX 拒绝该次启动时）在 stdout 的 `[JINX_REFUSED]`、`[JINX_BUSY]` 或 `[JINX_CLOSED]` 行里（退出码依次为 `3`、`3` 和 `1`，见 §1.3「嵌套运行」）。参见 §1.3。

`stdout` 会输出运行标记，例如 `[JINX_WAITING]`、`[JINX_COMPLETE]` 和 `[JINX_INCOMPLETE]`，以及会话 / 启动标记，例如 `[JINX_SESSION]`、`[JINX_REFUSED]`、`[JINX_BUSY]` 和 `[JINX_CLOSED]`。`jinx.cli` / `jinx.runner` 的结构化诊断信息写入 `stderr`。

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart LR
    classDef runtime fill:#21262d,stroke:#8b949e,stroke-width:2px,color:#e6edf3;
    classDef ipc fill:#161b22,stroke:#30363d,stroke-width:2px,color:#c9d1d9;
    classDef host fill:#161b22,stroke:#8b949e,stroke-dasharray:3 3,color:#e6edf3;
    classDef native fill:#1f3b23,stroke:#56d364,stroke-width:2px,color:#85e89d;
    classDef fallback fill:#442326,stroke:#f85149,color:#ff7b72;

    subgraph JINX["JINX 运行时，每次启动 / 恢复调用只执行一次状态转移"]
        direction TB
        RUNNER["runner.py / run_file_ipc()"]:::runtime
        WAIT["run_state.waiting_for<br/>llm_generate | tool_calls | team"]:::runtime
        SPLIT["已验证的 split DAG<br/>队列、assignment、review"]:::runtime
        GATE{"Preflight 已就绪、当前为 root session、有待处理 split handoff，<br/>且 native 容量 ≥ 1？"}:::runtime
        RUNNER <--> WAIT
        RUNNER <--> SPLIT
        RUNNER --> GATE
    end
    style JINX fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph IPC["文件 IPC，每个会话使用独立目录"]
        direction TB
        REQ["jinx_request.yaml<br/>由 JINX 写入"]:::ipc
        RESP["jinx_response.yaml<br/>由宿主写入"]:::ipc
        STATE["jinx_run_state.yaml<br/>续接指针和有界历史"]:::ipc
        MANIFEST[("会话 JINX.yaml<br/>已接受的清单状态")]:::ipc
        ROOM["共享房间看板和 to: room 邮件"]:::ipc
        QUEUE["持久化 split 队列"]:::ipc
    end
    style IPC fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph HOST["编辑器 / CLI 宿主，模型、工具和原生子代理编排器"]
        direction TB
        DISPATCH["读取请求并按 type 分发"]:::host
        MODEL["llm_generate<br/>模型响应"]:::host
        TOOLS["tool_calls<br/>获准的宿主工具"]:::host
        TEAM["type: team<br/>控制面交接"]:::host
        CAP["检查当前编辑器上下文<br/>实际暴露的能力"]:::host
        NATIVE["准确的原生 spawn / resume API"]:::native
        CHILD["每个 worker 一个原生子代理上下文<br/>各自运行 JINX IPC loop"]:::native
        PHASES["state.phases<br/>单会话回退"]:::fallback
        HELPER["barrier.py / [JINX_TEAM] helper<br/>独立的尽力式辅助交接"]:::host
        DISPATCH --> MODEL
        DISPATCH --> TOOLS
        DISPATCH --> TEAM
        DISPATCH --> CAP
        TEAM --> NATIVE --> CHILD
        ENV["JINX_HOST_METADATA_JSON<br/>仅由可信适配器设置的进程环境变量"]:::host
    end
    style HOST fill:#0d1117,stroke:#30363d,color:#e6edf3

    RUNNER -->|"写入带类型的请求"| REQ
    REQ -->|"宿主读取并分发"| DISPATCH
    MODEL -->|"仅 content"| RESP
    CAP -->|"可信 host_team 元数据"| ENV
    ENV -->|"仅进程环境变量，不进入响应 YAML"| GATE
    TOOLS -->|"工具结果和执行元数据"| RESP
    CHILD -->|"子会话的私有 IPC"| IPC
    RESP -->|"运行时读取对应响应"| RUNNER
    RUNNER <--> STATE
    RUNNER <--> MANIFEST
    ROOM -.->|"仅承载协作消息"| SPLIT
    SPLIT <--> QUEUE
    GATE -->|"是：发送 type: team"| TEAM
    GATE -->|"否：llm_generate / phases"| PHASES
    RUNNER -.-> HELPER
```



<a id="请求契约--type-llm_generate"></a>
#### 请求契约，`type: llm_generate`

```yaml
type: llm_generate
system: "You are JINX, a single-agent cognitive loop..."   # prompts.SYSTEM_PROMPT
messages:                                                   # 已裁剪的历史记录，详见下文
  - role: user
    content: "WORK PASS: advance the task with purposeful work and evidence\nCURRENT STATE:\n..."
tools:                                                      # 触发深度上限恢复时，工具列表为空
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
host_capability_request:                         # 每个 llm_generate 请求都会携带
  trusted_metadata_transport:
    environment_variable: JINX_HOST_METADATA_JSON
    producer: "trusted CLI host adapter outside model-generated response YAML"
    model_may_author: false
    cryptographic_signature: false
    adapter_must_protect_from_model_and_worker: true
    fields: [host_capabilities, host_facilities, host_team]
    missing_or_invalid: fail_closed, no native team, no native memory, no optional host capabilities
  team_orchestration:
    response_field: JINX_HOST_METADATA_JSON.host_team
    native_only: true
    minimum_concurrency: 1
```

**宿主应执行的行为：**可信 CLI 适配器通过 `JINX_HOST_METADATA_JSON` 将经过验证的能力元数据注入 JINX 进程环境，并防止模型生成的内容或 worker 上下文修改这些元数据。不得让模型生成这些元数据，也不得接受模型响应 YAML 中的正向能力声明。适配器应为 root 进程设置 `context_role: root_coordinator`，并为每个子进程设置 `leaf_worker`。若能力可用，`host_team` 必须验证准确的原生 spawn 工具、至少一个子代理的容量、协调者与 worker 完全一致的模型设置、worker 的 spawn 和控制面写入限制，以及协调者 shell 重入限制。任一要求未验证时，适配器都应注入带具体原因的 `available: false`。`llm_generate` 的模型响应只包含 `content`：

```yaml
content:
  - type: text
    text: "Analyzing codebase structure."
  - type: tool_use
    id: call_123
    name: bash_exec
    input:
      script: python -c "print('hello')"
```

`content` 字段也允许直接以普通字符串给出，JINX 会将其归一化为单个 `text` 块。任何缺少 `id`／`name`，或 `input` 不是对象的 `tool_use` 块都会被拒绝，并以 `tool_result` 错误的形式回传给模型，而不会导致本轮异常中止。

<a id="请求契约--type-tool_calls"></a>
#### 请求契约，`type: tool_calls`

```yaml
type: tool_calls
calls:
  - id: call_123
    name: bash_exec
    params:
      script: python -c "print('hello')"
processed_tool_use_ids:  # ledger 中保留较早已执行的调用
  - call_00
  - call_01
tool_result_cache: {}
tool_execution_cache: {}
retry: false
```

`processed_tool_use_ids` 会继续携带较早已执行的调用 ID。不过，`tool_calls` 中的两个缓存只保留当前 `calls[]` 所含 ID 的条目：新的 `call_123` 尚未缓存，因此首次发送时两个缓存都为空。结果被可靠持久化后，若同一过期请求再次下发，`call_123` 可能同时出现在两个缓存中，此时宿主必须重放结果，而不能再次执行副作用。`llm_generate` 请求只携带空的 `tool_result_cache`，且不包含 `tool_execution_cache`。

**宿主应返回的响应：**

```yaml
results:
  - tool_use_id: call_123
    content: "hello"
    executed: true
    success: true
    structured_content:
      execution:
        executed: true
        exit_code: 0
```

每个宿主工具结果都必须包含明确的布尔字段 `executed`：只有该调用确实运行时才设为 `true`。工具未运行、被阻止或结果为合成结果时设为 `false`。缺失或无效的值未经验证，绝不能作为执行证据。对于 `bash_exec`，`structured_content.execution` 必须包含 `executed: true` 和实际整数 `exit_code`。非零退出码仍表示命令确实运行，必须填写实际退出码。不要根据输出文本前缀判断拒绝。

<a id="运行状态契约--jinx_run_stateyaml"></a>
#### 运行状态契约，`jinx_run_state.yaml`

```yaml
rnd: 7
tool_depth: 2
waiting_for: llm_generate      # llm_generate | tool_calls | team
min_rounds: 0       # 仅为旧版兼容保留，不限制任务完成
rounds:  # runtime 进度与恢复账本
  declared: 0
  dead: 1
  last_fail: 3
updated_at: 1758901234.5       # epoch 秒，每次状态变更都会更新
processed_tool_use_ids:  # 可选字段，详见下文
  - call_00
  - call_01
history:                       # 最近消息的有界窗口
  - role: user
    content: "WORK PASS: continue with evidence-backed task work ..."
  - role: assistant
    content:
      - type: text
        text: "..."
```

恢复运行时，运行器仍要求五个兼容字段：`rnd`、`tool_depth`、`history`、`waiting_for` 与 `min_rounds`。
缺少其中任何一个都会被判定为无效状态。`min_rounds` 始终规范化为 `0`。旧值会自动迁移，固定执行轮数不再延迟任务完成。
`updated_at` 在每次写入时都会打上时间戳，并用于判定等待是否超时。`rounds` 是可选的 runtime 进度与恢复账本，
包含有界调用记忆，因此任务持续多久都不会无限增长。它记录已验证的实质进展、恢复状态和内部安全窗口，
不作为模型的工作目标。读取时会进行校验：旧的、被截断或手工编辑的状态只会得到一个空账本，而不会崩溃。

`processed_tool_use_ids` 是**可选且临时**的字段。运行器在处理工具结果后，会把每个已执行的
`tool_use_id` 追加到该字段，并在构建下一个请求时将其读回，但新的 `llm_generate` 请求会在不包含该
字段的情况下重写运行状态。因此宿主应把请求中的 `processed_tool_use_ids` 视为权威来源，而运行状态中
的副本仅用于在等待超时时重新下发请求的场景下恢复上下文。

`history` 是一个**有界窗口**，而不是完整记录。循环能够跨越进程边界，是因为每一轮都会重新加载该窗口，窗口会跳过开头的 `tool_result` 块，并裁掉结尾悬空的 `tool_use` 块，因此模型不会收到孤立的工具结果（`compact_history_for_request`）。这里有两个独立的窗口大小：run state 保留最新的 `JINX_HISTORY_PERSIST_WINDOW` 条消息（默认 **16**），每个 `llm_generate` 请求发送最新的 `JINX_HISTORY_WINDOW` 条（默认 **10**）。如果最新的执行上下文 / `CURRENT STATE` 锚点位于该尾部窗口之前，运行时会额外保留这一条锚点，最近消息尾部仍受原上限约束，因此窗口最多只增加一条锚点。这可防止工具密集型工作过程只剩工具结果、却丢失解释这些结果的当前任务。其他被丢弃的消息不会重新读回：退出与死锁检测使用 `JINX.yaml` 中的评分历史，工具分发只需要最近的调用，因此 run state 保持有界，不会随着轮数增长。窗口被截断时，提示词会附上一行说明省略的消息数量，避免模型误把窗口当成完整会话。
每个请求还受 `JINX_CONTEXT_BUDGET_CHARS`（默认 **28,000**）的完整序列化消息预算限制，其中包括最新的 swarm/mail runtime 数据。运行时保留最新轮次锚点，优先删除最旧的完整交互，然后压缩过大的工具输入/结果及叙述文本块。压缩同样覆盖结构化列表和映射，包括数字数组与短字符串数组，系统保留有界的头尾样本，并添加明确的 `__jinx_omitted_*` 标记。此类样本**不代表完整证据集**：若省略的细节会影响结论，Agent 必须检查源文件或重新运行工具。`tool_result` 不会脱离对应的 `tool_use` 单独发送，面向模型的压缩不会改写持久任务状态、源文件或重试缓存。

#### 等待超时后的恢复机制

若 `jinx_run_state.yaml` 存在而 `jinx_response.yaml` 不存在，说明宿主未能应答。此时 JINX 调用 `_is_run_state_stale()`：只有当 `updated_at` 与 `jinx_run_state.yaml` / `jinx_request.yaml` 的修改时间 **同时** 超过 `JINX_BACKGROUND_WAIT_TIMEOUT`（默认 `30` 秒）时，才判定为超时。超时的运行会以 `retry: true` 重新下发同一请求，并附带扩充后的 `processed_tool_use_ids`，使宿主返回已保存的结果而非重复产生副作用，未超时的运行则以退出码 `1` 结束，等待宿主重试。

#### 清理与信号处理

`SIGINT`、`SIGTERM` 与 `SIGHUP` 在导入阶段即被捕获，处理器会删除全部三个 IPC 文件，并通过 `os._exit(1)` 终止进程。`clean_up_ipc_files()` 会在成功完成和达到终止上限时清理临时 IPC 文件，因此已结束的运行不会被误认为仍可恢复。

### 1.2 仅支持 YAML 的运行时

系统只支持基于文件的传输。宿主读取 `jinx_request.yaml`，执行请求的操作，并写入 `jinx_response.yaml`，JINX 将续运行状态保存在 `jinx_run_state.yaml`。启用会话时，每个会话会在 `.agent/ipc/sessions/<sid>/` 下拥有独立文件副本。新的 IPC 文档和常规运行时写入均采用 block-style YAML，严格加载器会拒绝重复映射键和非空 flow 风格集合。大型 YAML 文档会附带仅含注释的索引，其中包含 RFC 6901 路径和文件中的闭区间行号；解析 YAML 时会忽略这些注释。少数明确指定的旧版读取路径会为兼容性接受已有的 flow-style YAML，但该例外不会改变写入格式。安装器还有一项范围严格的迁移规则：当 `.agent/.installed.yaml` 不存在时，可以将旧版 `.agent/.installed.json` 作为迁移输入读取并写出 YAML 清单，但绝不会写入 JSON。系统没有备用流式协议、JSON-RPC 传输或 `--ipc` 传输切换开关。

### 1.3 同一项目中的多个会话

多个编辑器可以同时在同一个项目里驱动 JINX（两个受支持编辑器的窗口/实例，或为每个任务各启动一个编辑器的编排器）。若没有协调，它们会共用同一个请求文件、同一个响应文件和同一个 `JINX.yaml`，后启动的编辑器会毁掉先启动者的运行。启用会话（file-based YAML IPC 的默认行为）后，每次运行都有自己的目录，各会话通过普通文件相互协调：**没有数据库、没有守护进程、没有网络，只有 `.yaml` 文件和 `.mbox` 邮件文件**，原子写入，依赖标准库、PyYAML、Pydantic 和 `filelock`（轮次文件由项目本来就在使用的 `git` 生成）。这些编辑器运行在同一台计算机上，文件位于同一目录树中，几乎所有需要的同步都靠重命名或硬链接完成（例外情况见下文的 *同步* 一段）。

| `.agent/ipc/` 下的路径 | 用途 |
| :--- | :--- |
| `sessions/<sid>/jinx_request.yaml`、`jinx_response.yaml`、`jinx_run_state.yaml`、`JINX.yaml` | §1.1 与 §3 中的文件，每个会话一套。若 `.agent/JINX.yaml` 存在，新会话从它开始 |
| `sessions/<sid>/card.yaml` | 在线卡片：任务、房间（团队）、轮次、状态、心跳、持有的路径、上一轮尝试的内容（`doing`）、最近几轮改动的文件（`touched`）、调用它的编辑器的指纹（`who`）、可选的 `JINX_EDITOR` 标签，是否有 shell 批次在运行（`shell`、`shell_ended`）、会话在等待什么（`waiting`）、它是在哪个运行之内启动的（`parent`、`root`、`depth`、`via`）、旧版 `limits` 字段（仅为读取旧卡片而保留，不再生效），以及它是如何结束的（`ended`、`closed_by`、`closed_at`） |
| `sessions/<sid>/.step.lock` | 一次调用在推进该会话期间持有的操作系统锁，使两次调用不会在同一时刻推进它（见「嵌套运行」） |
| `sessions/.admit.lock` | 一把操作系统锁：它串行化新会话卡片的创建，确保并发启动先后发布完整卡片（见「嵌套运行」） |
| `sessions/<sid>/mail.yaml` | 已向模型展示过的内容（已显示的邮件、上次显示时的看板）以及进行中的草稿 |
| `sessions/<sid>/round.yaml` | 进行中的轮次：仅用于补丁归属的文件快照 |
| `sessions/<sid>/inbox/{new,cur,bad}/` | 发给该会话的邮件：多个写入者，一个读取者 |
| `sessions/<sid>/outbox/` | 编辑器写下、由运行器投递的草稿，`sent/` 与 `rejected/` 保存结果 |
| `sessions/<sid>/rounds/NNNN.mbox` | 一个已关闭轮次的改动，格式为 `git format-patch` 样式的一封邮件：用 `git am` 即可应用 |
| `sessions/<sid>/rounds/NNNN.yaml` | 它的记录：校验和、树 ID、文件、标记，以及模型对该轮的说明 |
| `claims/<key>/NNNNNNNN.yaml` | 任务队列和交接用的短期协调声明，不控制项目文件访问 |
| `archive/<sid>-<time>/` | 已结束（或长期无响应）的会话，在其最后一次心跳七天后、后续会话启动时被移到这里，其轮次文件仍可读取 |

每个文件都带有 `jinx: 1`，即协议版本，因此不再需要单独的版本文件。整个目录都被 git 忽略，`.agent/export/`（`--export` 的输出，见下文）也是如此，它们都不算作某一轮所做的改动。启用 JINX 旧版经验存储（`JINX_NATIVE_MEMORY=0`）时，scoped 经验会分散保存在 `.agent/lessons/sessions/<sid>.yaml`、`.agent/lessons/project.yaml`、`.agent/lessons/core.yaml` 以及 `.agent/lessons/index/` 下的有界分片中，每个文件都通过原子替换写入。旧版 `.agent/lessons.yaml` 仍作为兼容来源供读取，但除非设置 `JINX_SCOPED_LESSONS=0` 切换到旧版单账本路径，否则新经验不会写入该文件。

**FULL 任务的启动与恢复。** 每个进入 runtime 的 FULL 请求都通过 `/jinx "<任务>"` 启动。DIRECT 请求不会启动 JINX 会话，因此没有会话 ID、邮件空间或轮次文件。对于 FULL 启动，运行时会为每次运行分配独立会话和唯一 ID（例如 `s7f3a`），邮件、协调声明和轮次文件都使用该 ID。每次启动或恢复运行的调用都会打印 `[JINX_SESSION] id=<sid> request=<路径> response=<路径> resume="<命令>"`，在有其他会话运行时还会带上 `others=<n>`，编辑器应当原样使用这些路径和这条命令。`JINX_SESSIONS=0` 时同样会打印该行（`id=-`，以及共享的 `jinx_request.yaml` 和 `jinx_response.yaml`），因此不必根据缺少该行去猜测模式：没有该行的启动/恢复调用没有启动运行，原因在 stderr 中，或者（JINX 拒绝该次启动时）在 stdout 的 `[JINX_REFUSED]`、`[JINX_BUSY]` 或 `[JINX_CLOSED]` 行里（见「嵌套运行」），编辑器应报告它，而不是退回到共享文件。`--session <sid>`（或环境变量 `JINX_SESSION`）始终有效：它选择要恢复的会话，与任务同时给出时则为新会话命名（若 `JINX_SESSION` 指向一个已存在的会话，例如在以它启动的运行之内，它只是被继承下来，任务会以自己的 ID 启动一个新会话，`--session <sid>` 加任务指向已存在的会话仍是错误）。等待超时恢复、信号清理和完成（§1.1）分别适用于每个会话。

运行时还能识别调用方编辑器，因此即使有多个未完成的会话，命令也可以是不带参数的 `/jinx`。每次启动或恢复运行的调用都会在会话的卡片上留下一个*指纹*：JINX 之上的进程（编辑器自身的进程、它的终端），以及标明终端窗格或窗口的环境变量（`CLAUDE_PID`、`TMUX_PANE`、`WT_SESSION` 等）。两次调用共有的标记会被保留，仅属于执行某条命令的 shell 的标记则被剔除。因此会话的第一次调用会打印 `resume="/jinx --session <sid>"`，当第二次调用显示出同一个编辑器、且这些标记足以在未完成的会话中唯一确定该会话时，打印出的命令就变成不带参数的形式，不带参数的调用即可找到自己的会话。匹配是严格的：只有调用方带有区分该会话与其他会话的*全部*标记时才会选中该会话，若其他会话的标记包含了这些标记则绝不选中。由同一个编辑器进程运行的两个会话（同一窗口的子智能体共用其进程和环境）无法区分，因此对它们打印出的命令保留 ID，不带参数的调用会以退出码 `1` 结束并列出未完成的会话，而不是去猜测。恰有一个未完成会话时，不带参数的调用会像以前一样恢复它。

**看板。** 运行器会自行、并尽可能简短地告诉每个模型还有谁在运行、在做什么，模型无需主动查看。单独运行的会话什么也收不到。有其他会话时，摘要（`llm_generate` 请求的最后一条消息，不计入历史）包含：

```yaml
mail:
  you: s7f3a
  others:                  # `team:` 列出加入本会话工作的会话
    s9c21: "r4 (reviewer) fixing the README table. Changed README.md, on your files: runner.py"
  news:  # 仅在首次摘要之后，且仅在有变化时出现
    - "s9c21 changed runner.py"
  use: 'mail: file_write .agent/ipc/sessions/s7f3a/outbox/<name>.yaml with to (<id>|room|*), ...'
```

每条记录包含会话当前轮次、编辑器标签、模型对上一轮工作的简述，以及与该会话相关的近期文件变更。完整列表会在首次展示、会话加入或离开时，以及每三轮展示一次，以便团队及时了解彼此的进展。两次完整列表之间，只有当变更涉及当前会话正在处理的文件时，才会在下一条请求中以一行 `news` 通知模型。没有变化时不会发送更新，普通信息消息会单独发送，不附带列表。会话结束时，看板会用一行记录其最近轮次涉及的文件（例如 `s9c21 finished, changed README.md, runner.py`，文件按时间从新到旧排列）。它所属的团队（包括它加入的宿主会话及加入它的助手）也会收到一条简短消息，其中列出其最后一轮文件的路径，其他会话不会收到该消息。由于模型只会在携带摘要的请求中看到摘要，每条可能触发操作的摘要都会以一行操作说明结尾（outbox 路径、邮件字段及 `--peek` 命令），更详细的说明每个会话只发送一次。

**查看另一个会话。** `/jinx --peek` 显示精简会话列表，`/jinx --peek --all` 会逐行列出所有工作中、静默和已完成的会话。`--peek <sid>` 打印该会话在做什么：每个改动了内容的轮次一行（文件、增删行数、模型的摘要），以及它在仍在运行的轮次中已改动的内容。`--diff` 追加改动本身，先是未完成的，然后是最新的几轮，并在 160 行处截断（每个文件 80 行），`--full` 解除行数限制并列出所有轮次，但输出仍会在 400,000 个字符处截断（不带 `--full` 时为 12,000）。它读取该会话的卡片、轮次文件和 `round.yaml`，不写入任何内容，它不导入运行器，因此与正在编辑 JINX 自身源码的会话并存也是安全的。已归档的会话同样可以查看。

**协助另一个会话。** `/jinx --join <sid> ["<任务>"]` 会在 `<sid>` 所属团队中启动一个新会话。新会话拥有独立的会话文件和轮次记录，但与其他会话共享项目工作树及邮件房间。发送到 `to: room` 的消息会送达宿主和其他助手，宿主会收到加入通知。新会话的首个请求会附带简短简报，而不是完整对话记录，简报包括宿主任务原文、最近三轮及其文件、近期改动、未解决的问题和 `--peek` 命令。未指定任务时，助手会以“help session `<sid>`”作为自己的任务，并同时获得宿主任务的上下文。

**嵌套运行。** 一次运行的工具调用可以再次启动 JINX：任务要求运行一个本身由 `/jinx` 驱动的程序，或者模型把一部分工作交给一个嵌套运行。过去文件里没有任何东西说明第二次运行位于第一次之内、两者是否仍然打开、由谁来关闭它们：两者都只是“未完成”的会话，一次运行可以无休止地再次启动自己，而一次结束的运行会让它启动的那些运行无人可报告。现在会话有了由运行时维护并强制执行的作用域：从第一次调用起保持打开，直到被关闭，只关闭一次，并记录是如何、由谁关闭的，在另一个运行之内启动的运行会被记录为它的子运行。这一切都存在于卡片和代码里，只有「代价」一项中所述的两种情形，模型才会读到相关内容。

* **打开与关闭。** 会话在租约期内持续收到心跳时视为打开（open），心跳过期后视为失联（lost），卡片记录其结束后视为已关闭（closed），目录归档后视为已消失（gone）。卡片会记录结束原因（`ended`：`complete`、`deadlock`、`hard_cap`、`aborted`、`cancelled`、`orphaned` 或 `lost`）、关闭者（`closed_by`：`self`、`parent:<sid>`、`user` 或 `sweep`）及关闭时间（`closed_at`）。已关闭的会话无法恢复，即使仍有部分文件残留也一样（进程若在更新卡片后、删除文件前被终止，也不会让会话复活）：其请求、响应和运行状态文件会被删除，`--session <sid>` 会输出 `[JINX_CLOSED] …` 并以退出码 `1` 退出。`--peek` 和看板会显示会话的结束原因（例如 `s4700 orphaned (in s47fd)`）。
* **溯源。** 在另一个运行之内启动的运行，卡片上从第一刻起就带有 `parent`、`root`、`depth`（子运行为 1）和 `via`，它的 `[JINX_SESSION]` 行以 `parent=<sid> depth=<n>` 结尾。JINX 只在证据确凿时才会自己找出父运行：恰好有一个存活的会话在等待工具批次（卡片上 `waiting: tool_calls`，批次从它的请求文件读取，宿主在执行批次前删除了请求时则从运行状态读取），且该批次里的某个 `bash_exec` 既启动了 JINX（`jinx.py`、`jinx-cli`、`jinx.cli`），又包含新任务的字词（只比较字母和数字，忽略大小写，至少 12 个）。出现两个候选、任务太短而无法与其他文本区分，或脚本中看不到该任务时，都不会得到父运行：该运行仍会作为独立会话登记在项目中。字词是在命令的整个脚本里查找的，而不只是启动命令的参数，因此脚本在自己的变量里保存的任务也能找到，代价是，若脚本在另一个任务的启动旁边恰好有同样的字词，它可能被当作那次启动的父运行（仅当它是唯一的候选时）。知道得更清楚的调用方可以直接说明：`--parent <sid>`（该会话不能已关闭），或在命令的环境中设置 `JINX_PARENT=<sid>`，后者只在该会话存活且正在等待它的工具批次时才算数，因此遗留在 shell 中的值不会关联任何东西。
* **无数量上限的代理群。** JINX 不对子会话数量、项目总会话数量或嵌套深度设置数值上限。旧版 `protocol.scope`、卡片中的 `limits` 以及 `JINX_MAX_CHILDREN`、`JINX_MAX_DEPTH`、`JINX_MAX_SESSIONS` 环境变量都不能重新引入此类上限。唯一保留的保护是拒绝与祖先任务完全相同的任务，以避免任务无限递归地启动自身，它不会限制独立任务或同级代理的数量。每个启动都有自己的会话目录和步骤锁，子会话会随父会话结束。并发启动通过 `sessions/.admit.lock` 排队，直到每张新卡片都已写入，等待没有超时，因此大批量启动不会绕过会话协调。被拒绝的启动不会创建任何内容，只打印一行 `[JINX_REFUSED] <问题所在，以及应改做什么>`，不包含 `[JINX_SESSION]` 行，并以退出码 `3` 结束。
* **一次只走一步。** 一次调用在向其会话写入任何内容之前获取操作系统锁 `sessions/<sid>/.step.lock`，并在推进会话期间持有它，因此两次调用（同一会话被恢复了两次，或某批次中的命令恢复了正在为它运行的会话）不会都读取同一个运行状态、各写一个后继状态。第二次调用打印 `[JINX_BUSY] …`，什么都不改，并以退出码 `3` 结束。持有者终止时由系统释放该锁，根本不可能存在的锁不算被任何人持有：调用会警告并继续。
* **结束。** 如果某次运行已准备结束，但它启动的子运行仍处于打开状态，JINX 会将结束操作推迟一轮（计数保存在卡片中，循环的最后一轮不再推迟，以确保最终可以结束）。下一轮提示中会加入以下内容：`[scope] Runs you started are still open: s4700 ("Create file child_out.txt con…"). Take each to its end (/jinx --session <id>) before you finish: what is open when this run ends is closed with it.` 随后，父运行会关闭所有仍打开的子运行及其后代，并按从最深层到最浅层的顺序处理：父运行正常完成时，剩余子运行会标记为 `orphaned`，父运行因中断、信号或错误而终止时，则标记为 `cancelled`。相应的请求、响应和运行状态文件会被删除，相关协调声明会被释放。已经完成的子运行不会受到影响。正在执行步骤的子运行不会在步骤中途被切断。若某个子运行恰好在父运行关闭前被接纳，它会在下次调用时发现父运行已关闭，并与自己的后代一起以 `orphaned` 或 `cancelled` 状态结束，它会输出 `[JINX_CLOSED] …` 并以退出码 `1` 退出。如果之后没有调用继续驱动它，后续清理会将其关闭。
* **被遗弃的运行。** 如果某个子运行在 `max(1 小时, 四个租约期)` 内没有被继续驱动，且其父运行也已不再活动（已关闭、失联或归档），则在下一次会话启动时，清理过程会将其标记为 `lost` 并关闭。关闭前，每个候选项都会在自己的步骤锁保护下再次检查，因此，在候选列表生成后重新启动过的子运行，或其父运行重新活动过的子运行，不会被关闭。并非由其他运行启动的会话不会被此清理过程处理，仍会在七天后归档。
* **`--close`。** `/jinx --close <sid> [<sid> ...] [--force]` 关闭指定的会话及其内部的运行，不运行任何东西（`cancelled`，由 `user` 关闭），用于已经没有人来结束它们的情形。仍然活着、或内部有活着的运行的会话需要 `--force`，免得误敲的命令把运行从它的编辑器手里夺走，已失联的则不需要。在 `JINX_SESSIONS=0` 且不给 id 时，它关闭那唯一的共享运行。它打印 `[JINX_CLOSED] id=<sid> ended=cancelled [with=<ids>]` 并以 `0` 退出，被拒绝，或有会话正被推进而无法关闭（`busy=<ids>`）时，以 `1` 退出。与 `--peek`、`--export` 一样，它先于导入运行器而被处理。
* **共享文件。** 在 `JINX_SESSIONS=0` 下，由某个工具批次启动的运行会替换正在等待这个批次的运行，因为两者使用同一套文件。当共享文件中的运行正在等待一个不足一个租约期之前发出的工具批次时，新任务会被拒绝（`[JINX_REFUSED]`，退出码 `3`），`--close --force` 会结束该运行，使任务得以启动（拒绝信息会指出这一点，通过 `/jinx` 输入时写法相同，与任务一起作为参数给出的 `--force` 则一步替换它，一如既往），更早的运行不经询问就被替换，恢复调用则永远不会被拒绝。嵌套运行需要会话，而会话是默认开启的。
* **代价。** 对于内部没有运行的会话，系统提示词、摘要和任何请求中都不会增加任何内容：它的请求与以前逐字节相同，额外的文件操作只是一两把锁（会话的步骤锁，以及启动请求的准入锁）和卡片上的几个字段。作用域现在只用于追踪父子关系和关闭嵌套运行：模型会看到仍未结束的子会话 `[scope]` 提示，以及因重复祖先任务而拒绝启动的消息，不再申请子运行数量或深度配额，因为这些数值上限已不存在。在有多个会话的项目里，看板还会标出父运行和子运行（`r3 parent …`、`r2 child …`），并写明从外部被关闭的会话是如何结束的（用 `s9c21 cancelled`、`orphaned` 或 `lost` 取代 `finished`，其他任何结束方式仍写作 `finished`），单独运行的会话看不到其中任何一项。

**邮件。** 编辑器通过 `file_write` 把 YAML 草稿写入自己的 outbox 来发送消息（摘要中的 `use` 行指明了目录）：

```yaml
to: sf0d0                # 会话 id（或其列表）、'room' 表示团队、'*' 表示所有其他会话
kind: ask                # tell | ask | reply | patch | conflict | ack | nack
summary: Which file should I leave alone?    # 单行，不超过 160 个字符
needs: reply             # none（默认）| ack（读取回执）| reply（工作答复）
re: sf0d0-3              # 仅当本消息是对那条消息的回复时填写
thread: sf0d0-1          # 可选：发起这段对话的消息
ttl: 3600                # 可选：未读消息的有效秒数（10 到 604800，默认 3600）
body: |                  # 可选，整条消息不超过 64 KiB
  Free text or structured data.
refs:                    # 可选附件（最多 20 个），每个恰好包含 `patch` 或 `file` 之一
  - patch: sessions/sf0d0/rounds/0003.mbox   # .agent/ipc 内的路径
    touches:
  - README.md # 可选，同样可选的还有 `sha256`（64 位十六进制数字）、`size` 和 `round`
```

发件人、id 和时间由运行器填写，因此草稿无法冒用他人身份发送。运行器校验草稿并原子地投递：消息先以隐藏名称写入，再链接到收件方的 `inbox/new/`，读取者因此绝不会看到写了一半的文件，读取者通过重命名来取走它，因此两个读取者不可能都拿到。草稿会移入 `sent/`，或连同原因移入 `rejected/`，原因只向作者显示一次（发给已结束会话的草稿同样会被拒绝，并指向 `--peek <sid>`：没有人会读到它）。未读邮件一到就会显示在**摘要**中（见*看板*）。`needs: ack` 只会在消息已提交到接收编辑器的请求后自动生成传输回执，对于 `to: room` 或 `to: "*"`，发送方会等待每个目标会话的回执。`needs: reply` 是独立的工作答复义务：任一指定收件人通过 `re:` 给出实质性答复后才会关闭，单纯读取不会关闭它。`--wait --ack` 使用同一协议，并立即通过 outbox 发送回执。单独运行且没有邮件的会话，提示词中不会增加任何内容，因此单编辑器使用不会产生额外 token 开销。邮件是来自另一个智能体的信息，绝不是用户的指令，摘要在每条消息中都会这样说明。

**文件访问。** `file_read`、`file_write` 和 `bash_exec` 仍由原生编辑器宿主执行。JINX 不会另行实现一套 shell 或文件编辑器。JINX 的规范 `file_write` 路径会拒绝项目目录之外的目标，以及 `.agent` 控制面、会话 IPC 和恢复存储中的受保护路径。JINX 会独立核对项目内读取的内容和写入后的磁盘字节，再将其计为执行证据。这并不是沙箱：通过规范 JINX 路径之外调用的 `bash_exec` 或其他原生写入/补丁工具，仍拥有编辑器授予的权限，不受 `file_write` 策略约束。JINX 不会为任意编辑器操作添加通用路径锁或过期读取门禁。任务文件列表仅供参考。对于 git 项目，编辑器批次前后的快照只用于将变更归属到轮次。并发或无关变更可能标记为 `shell_unattributed`。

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

`evidence` 携带结论（`passed`、`failed`、`all_pass`），以及模型给出的 `hypothesis`、`prediction_check` 和 `cause`（如有）。无法被准确归属的轮次会在两个文件中都加上标记（一条 `Jinx-…` 尾注和一个键）：`shell_unattributed`、`includes_unrecorded` 或 `shell_unrecorded`。差异取自两棵 git 树之间，这两棵树分别由该轮之前文件的记录状态和该轮关闭时的状态构建。同一个文件的各轮次首尾相接，因此按顺序应用它们即可重现该文件：一个轮次可以被重放、审阅或撤销，而不触及仓库历史。校验和是对行尾规范化后的文件计算的，所以被 Windows 编辑器重新保存过的轮次文件仍能通过校验，而任何其他改动都会被发现。差异始终使用同一种固定格式，即带有 `a/` 和 `b/` 前缀的 `git diff --binary -M -U3`，不受使用者的 git 设置（`diff.noprefix`、`diff.context`、textconv 过滤器、`GIT_DIFF_OPTS`）影响，因为格式决定了 `git apply` 能否读懂它。模型写下的文本在写入前会被清理（孤立的代理项码点变成 U+FFFD，控制字符从主题中去除），所以一个乱码字符绝不会让一轮作废，而改动了文件却未能被记录的轮次，会留下一个带 `failed:` 键、没有 `.mbox` 的 `NNNN.yaml`，导出时会把它列为被排除的轮次。生成轮次文件绝不会改动 `HEAD`、真实的索引、分支或 stash，它只会向 git 的对象库添加无引用的对象，这些对象会被 `git gc` 清除。

**导出。** `/jinx --export [<sid> ...] [--out DIR]` 把指定会话（不指定则为所有未归档的会话）的轮次文件，按轮次关闭的先后顺序收集为：

* `.agent/export/jinx-<sid>.mbox`：序列文件，每个轮次一封邮件，每个 `From ` 之前有一个空行，这是 mbox 格式的要求。`git am --3way` 应用它并为每个轮次生成一次提交（当仓库按原样保存 CRLF 文件时，打印出的命令会加上 `--keep-cr`，见下文），
* `.agent/export/jinx-<sid>.yaml`：它的记录：涉及的会话、序列的校验和、是否可应用、应用它的命令，以及每个轮次的记录（摘要、文件、标记、evidence）。

正常完成的会话（`[JINX_COMPLETE]`，或因无进展窗口耗尽而输出 `[JINX_INCOMPLETE]`）会被自动导出，无需请求，运行器会打印一行供编辑器转告用户：

```
[JINX_EXPORT] rounds=4 mbox=.agent/export/jinx-s7f3a.mbox yaml=.agent/export/jinx-s7f3a.yaml apply="git am --3way /home/me/project/.agent/export/jinx-s7f3a.mbox" head=5480bcecc9
```

`head` 是第一个轮次开始时所在的提交：在它的检出点上（另一个克隆，或 `git worktree`）应用该序列，或在这些文件未发生变化的任何提交上应用。它不适用于会话运行所在的那棵工作树：那里已经有这些改动，只是尚未提交，而 `git am` 不会覆盖未提交的改动（此时 `--export` 会打印 `note:`，把该工作树原样提交，或到别处应用该序列）。`mbox=` 和 `yaml=` 是相对于项目的路径，而 `apply` 命令用绝对路径指明 `.mbox`，因为它所针对的检出点没有 `.agent/export/`（`.agent/` 不在 git 中）：该命令可以原样在本机任意目录下运行，在另一台机器上，请先复制 `.mbox`，再把副本的路径交给 `git am`。导出不会触碰项目中的任何内容：序列能否应用到当前 `HEAD`，是在索引的私有副本上、按 `git am --3way` 的方式检查的，当答案不是单纯的“可以”时，该行会带上 `check=`：`already`（`HEAD` 已包含这些改动）、`together`（这些轮次建立在其他会话先改动的文件之上，因此只能与它们的轮次一起应用，该行还会追加 `all="/jinx --export"`）、`no`（第一个无法应用的轮次会在 `.yaml` 中指明，`HEAD` 已包含的轮次也会如此指明，因为 `git am` 会在不产生任何改动的补丁处停下，`git am --skip` 才能继续）或 `unknown`（检查无法运行）。diff 取自文件的字节，所以文件里有 CR 行尾的地方 diff 里也有，检查会用两种方式读取它，命令只在 `HEAD` 需要时才带 `--keep-cr`（按原样提交的 CRLF 文件）：在检出时会转换行尾的 LF 仓库（`core.autocrlf=true`）里，普通的 `git am` 才是正确的命令。无法传递的轮次会被排除，在 `.yaml` 中指明，并计入 `skipped=N`：它的 `.mbox` 与 `.yaml` 中的校验和不再一致、未能被记录，或是旧版 JINX 以 `.patch` 写下的。因此 `check=yes skipped=1` 表示序列可以应用，但并不完整。文件以会话命名（`jinx-s7f3a`），最多三个会话时以 `-` 连接，超过则为 `jinx-all`，当有轮次被排除或序列无法应用（`check=no` 或 `unknown`）时，该命令以退出码 `1` 结束，其余情况为 `0`。

**Shell 命令。** `bash_exec` 在编辑器的原生 shell 中运行，JINX 不会将其变成沙箱。规范 `file_write` 工具则单独执行策略检查：拒绝项目目录之外和受保护控制面路径，将预期内容保存到恢复存储，并且只有在宿主回执与磁盘精确回读一致后才将写入计为已验证。通过该路径之外调用的原生补丁/写入工具不受此策略约束。编辑器批次前后的 git 快照只用于轮次归属。并发活动可能产生 `shell_unattributed` 标记，但不会因此重试原本获准的宿主操作。

**已知限制。**
* JINX 不会为项目文件操作加锁。两个并发操作同时改写同一个文件时可能发生竞争，结果由宿主编辑器和文件系统决定。被动归属记录可能将无法明确归属的变更标记为 `shell_unattributed`，但不会阻止编辑，也不会检测或恢复丢失的文本。
* 所有运行均使用相同的基于文件的 YAML 传输和会话生命周期。
* 运行时无法区分同一编辑器进程中的子智能体（它们共用进程及其环境），因此每个子智能体都应继续使用各自的 `--session <id>`。若模型无视打印出的 `resume=` 命令、从这样的进程里发起不带参数的调用，当有两个这样的会话未完成时会被拒绝，只有一个时则会得到那一个。
* 被放弃的会话（其编辑器已经放弃）在归档之前一直处于“未完成”状态，并使启动它的编辑器无法通过不带参数的调用被识别，它的 id 仍然有效。`--close <sid> --force` 会立即结束它，在另一个运行之内启动的运行会随其父运行一起关闭，或在长期无人驱动时以 `lost` 关闭（见「嵌套运行」）。
* 嵌套运行只有在被明确告知（`--parent`、`JINX_PARENT`），或父运行待处理的批次里同时能看到 JINX 的启动和任务的字词时，才会关联到它的父运行。由脚本在运行时从变量或文件拼出来的启动两者都看不到，因此它只是一个未关联的普通会话：项目会话数没有数值上限，但它不会随引发它的运行一起关闭，深度和循环检查也看不到它，`--close` 仍可直接结束它。字词是在整个脚本里查找的，而不只是启动命令的参数（所以脚本在自己的变量里保存的任务也能找到），代价是：若脚本在另一个任务的启动旁边恰好有同样的字词，它可能被当作那次启动的父运行（仅当它是唯一的候选时）。为自己的目的启动 JINX 的脚本应当传入 `JINX_PARENT`，它先于任何猜测被采用。
* 关闭作用域是记账，不是隔离：它删除该运行的文件并释放其协调声明，但不会杀死该运行启动的进程（仍在执行的 shell 命令），它写下的文件也仍留在工作树中。步骤锁防止两次调用在同一时刻推进一个会话，它并不规定应由哪个编辑器来驱动，因此轮流操作同一个会话的两个编辑器仍会像以前一样互相回应对方的请求。
* `--peek` 显示文本差异，二进制文件仅报告为已更改。进行中的轮次与 JINX 首次观察每个文件时记录的状态进行比较，因此此后的其他进程修改也会出现在比较中。
* IDE 中的人工编辑不会被 JINX 文件锁拦截，若这类编辑影响轮次归属，变化会记录为 `includes_unrecorded`，而不是被隐藏。
* 轮次文件要求项目根目录是 git 工作树的顶层。在仓库的子目录中或 git 之外，会话协调和邮件照常工作，但不会写轮次文件，也就没有可导出的内容。
* 轮次文件记录的是工作树，而非意图：并发编辑导致无法可靠归属的变化可能标记为 `shell_unattributed`，其他外部变化则可能标记为 `includes_unrecorded`。
* 在同一条命令里既修改文件*又*提交它们的 shell 命令（`sed -i … && git commit -am …`），不会留下 JINX 可以比较的未提交差异，因此它的改动会出现在历史里，却不在轮次文件里。在编辑之后用单独的命令提交，则不会丢失任何东西。
* 轮次文件是证据，而不是保证：一个会话的序列可应用于它所指明的 `head`，而对于之后的 `HEAD`，只有它所改动的文件未发生变化，或 `git am --3way` 能够合并它们时才可应用（合并依据补丁中点名的 blob，而只有会话所在的仓库一定拥有它们），`--export` 会说明它发现的是哪一种（`check=`）。

---

## 1.4 运行时操作命令与接口

编辑器侧的 `/jinx` 技能是启动适配器，以下命令构成其背后的运行时接口。适用时，这些管理操作会在普通认知循环步骤之前处理，因此检查状态不会意外启动一项新任务。

| 命令 | 用途与运行说明 |
| :--- | :--- |
| `/jinx --peek` / `/jinx --peek --all` | 显示精简会话看板，或列出所有活动、静默和已结束会话。 |
| `/jinx --peek <sid> [--diff] [--full]` | 检查某个会话的轮次与变更。`--diff` 包含实际补丁内容，`--full` 取消常规行数限制，但输出仍有总量上限。此操作只读。 |
| `/jinx --peek --stalled [--min-age SEC] [--resume-cmds] [--yaml]` | 列出编辑器尚未恢复待处理宿主请求的会话。`--min-age` 默认 30 秒，`--resume-cmds` 附带精确恢复命令。`--yaml` 输出结构化数据，不能与 `--resume-cmds` 同时使用。恢复前应检查输出中的驱动进程状态。 |
| `/jinx --min N "<任务>"` | 旧版兼容参数，仍可解析，但会被忽略。任务完成由验证证据和质量审查决定，不再等待固定执行轮数。 |
| `/jinx --join <sid> ["<任务>"]` | 在另一个会话的协作房间中启动辅助会话，任务可选。 |
| `/jinx --parent <sid> [--split-worker]` | 将指定会话设为新运行的父会话。使用 `--split-worker` 时，会原子领取父会话经验证 split 队列中的下一项就绪任务。 |
| `/jinx --export [<sid> ...] [--out DIR]` | 将已结束会话的轮次汇总为 `.mbox` 与 YAML 清单，默认写入 `.agent/export/`。不会修改工作树，可使用 `git am --3way` 应用导出的提交序列。 |
| `/jinx --close <sid> [...] [--force]` | 关闭指定会话及其嵌套运行，不启动任务。活动会话需要 `--force`，这是明确取消，而不是成功完成。 |
| `/jinx --wait`（别名 `--await-reply`，可选过滤项：`--for MSGID`、`--from SID`、`--kind`） | 等待符合条件的会话邮件，无需自行编写轮询循环。`--kind` 可选 `tell`、`ask`、`reply`、`patch`、`conflict`、`ack` 或 `nack`，省略时匹配所有类型。`--timeout 0` 表示无限等待，`--poll` / `--interval` 控制轮询间隔。必须启用会话。 |
| ``jinx knowledge <subcommand>`` | 查询或更新共享项目知识库，参见 §4b。 |

### Copilot CLI 宿主适配器桥接

项目扩展 `.github/extensions/jinx-host-adapter/extension.mjs` 提供 `jinx_host_adapter_read_request`、`jinx_host_adapter_submit_response` 和 `jinx_host_adapter_drive_tools`。请使用 `[JINX_SESSION]` 中的项目根目录和准确会话 ID；会话使用共享 IPC 目录时，还要传入该目录的绝对路径。桥接只读取当前等待处理的 `llm_generate` 请求，只写入模型的 `content`，并将 `tool_calls` 交给现有的验证型宿主驱动。它使用当前 Copilot CLI 会话，不会启动嵌套模型会话。它不会证明团队编排、模型策略或其他可信能力，因此除非另有已验证适配器提供这些声明，JINX 将继续使用单会话回退模式。激活或重新加载扩展需要用户另行批准。

Copilot CLI 扩展仍属实验性功能。启动 Copilot CLI 时使用 `--experimental`，或在当前会话中执行 `/experimental on`（参阅[官方扩展教程](https://github.com/github/docs/blob/main/content/copilot/tutorials/create-an-extension.md)）。本仓库尚未在实际 Copilot CLI 会话中验证该桥接，因此超出所述 SDK 契约的兼容性仍未得到验证。

对于 `--wait`，`--ack` 会消费匹配的消息并清除相应的等待记录，`--no-ack` 会保留未读状态。`--remind` 会向仍存活的接收方发送次数受限的提醒。若目标会话已经结束，`--close-finished` 可以将等待终结化，但终结状态下的无回复**不代表批准**。当 `JINX_SESSIONS=0` 时，`--wait` 不可用。

共享知识库命令独立于普通运行，默认持久化到 `.agent/knowledge/store.yaml`：

```bash
jinx knowledge path
jinx knowledge stats
jinx knowledge search "session recovery" --project agent --component ipc --yaml
jinx knowledge get <record-id>
jinx knowledge render "YAML IPC recovery" --limit 8 --budget 1800
jinx knowledge apply --file .agent/knowledge/updates.yaml --yaml
```

`search` 支持可重复的 `--type`、`--status`、`--tag` 筛选项，以及 `--project`、`--component` 和 `--limit`。`render` 预览针对某项任务将注入的有界知识块，不修改存储。`apply` 从 `--file` 读取 YAML 操作列表（`--file -` 表示标准输入），逐项验证操作，被拒绝的操作会被报告，不会因此悄悄丢弃已有知识库。支持的操作类别包括 `upsert`、`confirm`、`link`、`supersede`、`revise`、`retract`、`resolve` 和 `archive`，`add`、`record` 是 `upsert` 的别名，`relate` 是 `link` 的别名，`revision` 是 `revise` 的别名，`resolve_conflict` 是 `resolve` 的别名。

---

## 2. 认知循环执行协议

JINX 运行时推进一个持久化状态机。每次用于启动或恢复的 `/jinx` 调用执行一次状态转移，宿主处理请求的模型、工具或团队操作后，再调用打印出的恢复命令。任务状态保存在当前会话的 `JINX.yaml` 清单中，IPC 连续性数据（`rnd`、`tool_depth`、`history`、`waiting_for`）保存在 `jinx_run_state.yaml` 中。

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart TD
    classDef start fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#e6edf3;
    classDef process fill:#21262d,stroke:#30363d,stroke-width:2px,color:#e6edf3;
    classDef decision fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#c9d1d9;
    classDef success fill:#1f3b23,stroke:#56d364,stroke-width:2px,color:#85e89d;
    classDef danger fill:#442326,stroke:#f85149,color:#ff7b72;

    A["启动 / 恢复一次 JINX 调用"]:::start --> B["JINX 写入一个待处理请求<br/>并持久化 waiting_for"]:::process
    B --> C{"宿主按 type 分发请求"}:::decision

    C -->|"llm_generate"| D["宿主调用配置的模型<br/>请求中包含 host_capability_request"]:::process
    D --> E["宿主只写入模型 content"]:::process
    E --> F["恢复 JINX：waiting_for = llm_generate"]:::process
    F --> G{"是否有有效的 tool_use 块？"}:::decision
    G -->|"是"| H["写入 tool_calls 请求<br/>waiting_for = tool_calls"]:::process
    H --> B
    G -->|"否"| I["查找最新可识别的 JINX 状态 YAML 候选块<br/>（可选，也可以不存在）"]:::process
    I --> J{"是否找到状态候选块？"}:::decision
    J -->|"否"| M["没有需要合并的状态更新"]:::process
    J -->|"是"| J2{"整个候选块是否通过 merge_state 验证？"}:::decision
    J2 -->|"是"| K["应用已验证的 state / 允许的 protocol 字段<br/>保存已接受状态"]:::process
    J2 -->|"拒绝"| L["拒绝候选块，保留之前已接受的值<br/>返回验证诊断信息"]:::danger
    K --> N["结束工作轮次并更新进度账本"]:::process
    L --> N
    M --> N
    N --> O{"状态更新是否已接受？"}:::decision
    O -->|"是"| P["根据状态评估退出 / 符合条件的 deadlock 恢复"]:::process
    O -->|"否"| Q["跳过基于状态的退出 / deadlock 判断"]:::danger
    P --> R{"已验证的退出条件和子会话条件是否满足？"}:::decision
    R -->|"是"| S["完成会话"]:::success
    R -->|"否"| T["执行无进展和不活动检查"]:::process
    Q --> T
    T --> U{"不活动窗口是否已耗尽？"}:::decision
    U -->|"是"| V["标记为未完成，清理，退出码 2"]:::danger
    U -->|"否"| W{"Preflight 已就绪、当前为 root session、有待处理 split handoff，<br/>且 native 容量 ≥ 1？"}:::decision
    W -->|"是"| X["写入 type: team 请求"]:::process
    W -->|"否"| Y["写入 llm_generate 请求<br/>native 团队不可用时使用 state.phases"]:::process
    X --> B
    Y --> B

    C -->|"tool_calls"| AA["宿主去重 / 重放缓存结果<br/>并仅执行获准的工具调用"]:::process
    AA --> AB["宿主写入结果，恢复 waiting_for = tool_calls"]:::process
    AB --> AC["保存工具结果、执行证据、恢复回执和幂等缓存，<br/>如有 capability 更新则一并更新"]:::process
    AC --> AD["写入下一个 llm_generate 或符合条件的 type: team 请求<br/>（此分支不会结束工作轮次）"]:::process
    AD --> B

    C -->|"team"| AE["宿主对请求的 worker 会话使用<br/>准确的原生 spawn / resume API"]:::process
    AE --> AF["每个子代理运行自己的 JINX IPC loop<br/>并发布 submitted 结果和交付物"]:::process
    AF --> AG["宿主返回分发状态，worker 结果仍以持久化队列<br/>为唯一权威来源"]:::process
    AG --> AH["宿主确认真实分发结果，<br/>恢复 waiting_for = team"]:::process
    AH --> AI["读取持久化队列状态和 capability，<br/>写入下一个 llm_generate（此处不结束工作轮次）"]:::process
    AJ["Root 模型检查 diff 和验收证据，<br/>可以返回带 generation 的 protocol.split_review"]:::process
    AK["JINX 验证并持久化 split_review，<br/>只有被接受的任务才会解锁依赖项"]:::success
    AI --> AJ
    AJ --> AK
    AK --> B
```



### 强制任务预检（研究 → 设计 → 执行）

每个新任务都会获得由 JINX 运行时写入的清单标志 `preflight_required: true`。在开始规范文件写入或把根 split DAG 派发给团队之前，JINX 必须先保存通过校验的 `state.preflight` 报告。这是对现有状态机、阶段 DAG 和 split 调度器的扩展，而不是第二个规划器、队列或独立自治服务。

每个新任务使用 preflight schema v3，此前已保存的 v1/v2 报告仍按各自原始 schema 读取，不会被静默重新解释。所有任务（包括 `light`）都必须经过 `intake → discovery → design → ready`，需要外部研究时，会在 discovery 与 design 之间增加 `research`。Light 可按任务规模控制分析深度，但不能跳过仓库发现、宿主能力协商和设计。类型化报告记录目标、范围、约束、验收标准、带来源信息的仓库发现、当前宿主明确声明的能力、研究问题/状态/限制、带日期和结构化结果 ID 的 HTTP(S) 来源、备选方案及其收益/取舍/风险、选定方案、架构、资源、里程碑 DAG、风险和估算。每个 v3 任务都必须按规模提供乐观/最可能/保守的人时和实际墙钟时间估算，并说明置信度及证据依据。`standard` 还要求至少比较两个备选方案并给出架构，`deep` 要求至少两个方案、对每个方案按至少三个类型化加权标准评分（每个方案均须给出 1-5 分及逐项理由），并尽可能提供里程碑级估算。

`output_mode` 是 V3 中对预期结果的显式契约：`answer` 表示完整结果应在回复中交付，且不要求持久化项目更改，`artifact` 表示需要持久化的项目/工作区交付物，`mixed` 表示两者都属于验收范围。代理必须根据完整意图和上下文选择模式，不得根据动词、关键词列表或正则表达式进行分类。对于 `artifact` 和 `mixed`，preflight 必须声明必需交付物，并在 `exit_ready` 前逐项取得经过验证的回读凭据，对于 `answer`，不得人为创建文件。运行时以该结构化字段为唯一依据，不再运行单独的词法分类器。
这些是经过校验的检查点，而不只是阶段标签：`intake` 要求目标和验收标准，`discovery` 要求实际仓库发现和已观察到的宿主能力，`research` 要求关键研究问题和明确状态，`design` 要求选定方案和依赖感知工作计划，`standard/deep` 还要求架构和备选比较。必须先单独持久化设计，然后才能进入 `ready`。在同一个 ready 检查点还必须持久化现有执行 DAG：单会话使用 `state.phases`，swarm 使用 `protocol.split`，两者只能选一个。每个里程碑必须且只能有一个执行节点负责，该节点的验收标准必须逐字包含里程碑的全部验收标准。存在依赖关系的里程碑必须分配给不同且有序的节点，跨节点依赖必须反映在执行 DAG 中。若所有权、验收标准或依赖映射缺失、含糊或被弱化，运行时将拒绝 ready。Ready 只能确认已保存的设计，不能悄悄改变架构、备选方案、估算或工作计划。

* **Intake：**保留用户真正想要的结果并定义可观察验收标准，区分最终目标和第一个有价值的里程碑，不得仅因任务困难就把大型请求缩减成玩具演示。
* **Discovery：**检查适用的 `AGENTS.md`、`CLAUDE.md`、`GEMINI.md` 和贡献指南、目录结构、入口、依赖/锁文件、相关调用方与契约、测试、CI、资源、当前差异以及已有 JINX 能力。将观察事实、推断和未知事项分开。优先复用现有能力和编辑器原生接口，避免新增重复规划器、代理或包装层。
* **Research：**当外部或当前事实可能影响设计时，研究一手官方文档、发布说明、标准、原始论文、项目仓库和可信的市场/平台方案。记录来源 URL、发布方、可用时的发布日期和更新日期、访问日期及具体发现，同时比较文章发布日期与底层发布/事件日期。搜索仅用于发现候选页面：凡是用于支持事实或设计决策的来源，都必须通过成功的 `web_fetch` 实际读取，运行时会核对 URL 和结构化元数据。只使用编辑器实际提供且获准的浏览器、搜索、MCP 或联网 shell 能力。若研究不可用，设置 `research_status: unavailable` 并记录具体限制，不得伪造浏览、引用、版本或市场事实。仅在给出明确理由时才可设为 `not_needed`。如果 intake 已将研究标记为必需，discovery 阶段不得降低该要求，若仓库证据发现新的外部依赖，可以把 `false` 升级为 `true`，而 design 开始后该决定将被冻结。
* **Design：**比较可信的备选方案并论证所选架构，按需明确接口、数据/控制流、依赖、资源、工具、安全、故障/回滚、测试和可观测性。把大目标分解为纵向、可独立验证的里程碑，标明依赖、负责人、并行分支及集成/审查节点。不要拒绝雄心勃勃的目标，而应从最有价值且获准的里程碑开始。
* **Execution：**报告进入 `ready` 后，使用现有 `state.phases` DAG 或 `protocol.split` DAG（二者不可并用）、现有任务配置文件及 swarm review。如果新证据推翻原设计，则填写具体 `reopen_reason`，将报告退回 design，更新尚未开始的工作并继续。

运行器会校验阶段推进，并在新任务报告有效且达到 ready 前拒绝 `exit_ready`。在 ready 前，规范 `file_write` 操作会从宿主工具 schema 中移除，并会拒绝通过过期 IPC 返回的调用，根团队 handoff 也会被延后。认知视图会显示当前预检阶段和受 gate 限制的工具集合。这不是安全沙箱：`bash_exec` 仍由编辑器执行并继承宿主授予的权限，因此 ready 前只运行只读 shell 命令是协议要求，而非 JINX 强制执行的安全保证。没有新代码所有标志的旧会话/清单保持原有行为。

JINX 只使用当前编辑器宿主实际提供的工具和能力。系统不会假定或模拟可选的网络、项目搜索、审批、下载或集成安装功能，若宿主未提供某项必需能力，JINX 会记录具体限制，并继续执行仍可完成的工作。

人时与实际墙钟时间是不同指标，两者都不承诺持续后台执行。对于新的 v3 任务，只要预计人时或预计墙钟时间任一达到 8 小时（一个常规工作日），进入 `ready` 前就必须通过原生 `user_approval` 提交 `approval_type: execution_estimate`，宿主必须展示两项估算，并返回用户决定及批准额度，运行时会根据准确请求参数和工具调用 ID 进行核验。若用户拒绝或宿主不支持真实暂停/恢复，任务不得进入实现阶段，可以重新设计范围，但不得通过低估时间绕过审批。下载/安装具体资产或集成仍须另行使用 `approval_type: resource` 审批。模型自行写出的文本问题不构成原生审批。

### 运行阶段

1. **启动或恢复。** 新任务会在当前会话清单中初始化任务级工作状态并创建第一个请求。恢复运行时，运行器加载 `jinx_run_state.yaml` 并依据 `waiting_for` 选择处理分支，它不会通过重放 transcript 来重建运行状态。

2. **交由宿主处理。** 运行器写入 `llm_generate`、`tool_calls` 请求，或在 split 工作已就绪时写入团队 handoff。宿主负责调用模型、执行编辑器原生工具或协调团队工作，并写入响应。工具结果可以在同一轮中再次交给模型。

3. **提取并验证状态。** 当 LLM 响应中没有有效的 `tool_use` 调用时，运行器会从文本中查找最新的、符合 JINX 状态格式的 YAML 块。`merge_state` 会规范化支持的简写格式，验证整个 `StateBlock` 及 phases/split 约束，然后原子地应用更新。无效块会被拒绝，评分历史按轮次合并，持久化的 `lessons` 则单独处理。`state.phases` 是可选的任务专用计划，并非所有任务都必须遵循的固定阶段，也不存在强制的“Breaker Test”步骤。


4. **轮次评估、恢复与退出**
   每个工作周期结束后，JINX 会更新内部状态账本。只有当响应提供的状态更新通过验证时，`_round_verdict()` 才会检查退出与 deadlock，没有状态块或状态块被拒绝时，会跳过基于状态的退出 / deadlock 判断。无进展恢复检查与无进展窗口检查仍会照常执行：
   * **退出条件**（`check_exit`）：最新评分必须关联到当前 runtime 评估，包含非空需求映射、准确的 `pass_count`、`all_pass: true`，且所有需求都为真。新任务还需要有证据支持的 `state.quality_review`，其 `verdict` 必须为 `no_material_gap`，并关联当前通过评分及此前的通过基线。artifact/mixed 输出还必须进行无写入的最终审查，并通过新鲜读取或可执行检查验证确切的最终产物。失败或文件修改后的通过必须在之后的无写入 shell 检查中重新验证。运行器还要求 `state.preflight.stage=ready`、已声明阶段均为终态、`open` 中没有未解决阻塞项，并且没有仍在运行的子会话。完成条件不依赖用户配置的最少执行轮数，runtime 只保留基于失败和文件变更的证据确认。
   * **Deadlock 恢复**：当某项失败需求累计至少 **3 个语义不同的策略簇** 且形成新签名时，运行器会按内部保护策略触发恢复。模型声明只有在内部资格检查通过且包含非空、不同于先前声明的方案时才会被接受，这些门槛不会作为模型的任务目标。运行器会清除已接受的 `deadlock` 标志、加入恢复指导并继续会话，deadlock 不是终止状态，也不会单独结束运行。
   * **滚动执行窗口。** `HARD_CAP=40` 是内部检查点。`FINAL_HARD_CAP=120`（由 `JINX_FINAL_HARD_CAP` 配置）是初始无进展窗口，而不是生命周期总轮次限制。只有在确认存在实质进展时才会延长：文件内容实际变化、交付物验证、preflight 阶段推进或经验证的研究/仓库证据。新的工具调用、状态文字和重复读取本身不会延长窗口。完整窗口内没有实质进展时，运行会以状态码 `2` 结束并标记未完成，绝不会报告成功。
   * **工具深度上限**：运行器统计每轮的 `tool_use` 调用批次（`tool_depth`），而非批次中的单个工具调用。达到 `TOOL_DEPTH_CAP`（默认 20）后，运行器会先处理返回结果，再发出一次 `tools: []` 的最终 `llm_generate`，要求模型更新状态且不再调用工具。

   **不再设置最少执行轮数。** 旧版 `protocol.loop.min`、`RUN_DEFAULT_MIN_ROUNDS`、`RUN_SIZING_ROUNDS` 与 CLI `--min` 仅为兼容而保留，不再影响退出。旧运行状态会迁移为 `min_rounds: 0`。退出由已验证的验收结果、必需的质量审查，以及失败或文件变更后的新验证决定，而不是由固定计数决定。

   **质量驱动的持续执行。** 第一次通过验收只是检查点，不是自动停止信号。每个新任务都要针对相关维度进行独立质量检查（light 至少 1 项，standard 至少 2 项，deep 至少 3 项）。如果发现范围内的实质缺陷，代理必须修复并验证，记录 `quality_review.verdict: improved`，然后重新检查更新后的结果。只有针对当前通过评分的新一轮检查记录 `no_material_gap`，并引用之前的通过基线后，才可以请求退出。评分链接和内部审查序号由 runtime 自动生成，不会显示在模型上下文中。纯美化和猜测性扩展不算实质改进。

   **不设最少执行轮数。** Runtime 不要求模型达到固定工作轮数。提示不会暴露内部计数器，模型也不能通过修改计数器延长运行。状态旁白、重复未变化的调用或填充计数都不属于有效工作。

   **实质进展窗口。** 只有内容实际改变的文件写入、可观察到的 shell 工作树修改、经过验证的 preflight 推进、新增且已验证的研究/仓库证据和已验证交付物才可延长窗口。仅修改阶段名称、删除 `open`/`debt` 项、重写评分计数、增加质量审查迭代、发起新工具调用、读取或搜索本身都不算实质进展。完整窗口没有此类进展时，运行以未完成状态结束，绝不会报告成功。

   **Deadlock 与重复调用。** 策略聚类和重复调用检测仍然是恢复辅助机制，它们必须促成基于证据的新行动，而不是制造额外轮次或重复状态叙述。
   * **确认检查。** 失败或任何文件修改之后的通过，都必须在之后的无写入工作过程中运行相关 shell 检查并重新验证（失败确认要求 `CONFIRM_ROUNDS` = 1），才能结束运行。它只作用于退出，不会改变内部恢复资格策略，持续失败不能无限推迟恢复。
   * **重复。** 未变化的工具调用会触发 `REPEATED CALL` 提示，并在其依赖发生变化前阻止继续重复，在没有解决需求的情况下重复相同 `approach` 会触发 `REPEATED ATTEMPT`。这些都是要求改变方法的恢复信号，不是工作目标或轮次计数，应选择实质不同且可验证的行动，或记录具体的外部阻塞。
   * **工作方式。** Agent 应直接执行任务，而不是输出内部自言自语或逐步状态旁白。不得泄露隐藏的思维链，不讨论循环、不猜测计数器，也不使用状态文字填充响应。只在经过验证的里程碑、重要决策或真实阻塞时向用户简短更新。恢复提示必须引导到基于证据的不同操作，而不是暴露内部循环编号或目标次数。

### 基于证据的认知上下文

现在每一轮都会收到一个有界的认知快照。`cognition.py` 根据规范的持久化任务状态和规范的宿主工具契约生成该快照，它不会创建第二个事实来源或第二条任务队列：

* **目标栈：**展示主要任务、当前执行阶段或第一个依赖已满足的阶段、该阶段的验收标准、阶段进度以及尚未解决的阶段依赖。`state.phases` DAG 仍然是可选的，启用 swarm 拆分时，`protocol.split` 仍是唯一的工作队列。
* **世界快照：**展示任务级 `facts`、未解决的 `open` 阻塞项和 `debt` 技术债，同时明确指出：延续下来的事实只是待核验的主张，在用于关键决策前必须重新检查。带有来源信息的项目知识仍由 `knowledge.py` 提供。
* **运行时自我模型：**从 `tools.py` 获取当前暴露的操作名称，并明确边界：工具由编辑器宿主执行，权限也由宿主控制，工具已声明并不代表调用成功或拥有无限访问权限。
* **预测校准：**只汇总最近八条评分记录中的 `prediction_check` 值和连续重复的失败类别。这些是模型自行填写的记录，并非对其一般能力的独立基准测试。

配套的 `COGNITIVE_PROTOCOL` 要求模型区分观测证据、推断和未知事项，在重要操作前提出可证伪的假设和预测，操作后将预测与实际工具输出进行比较，考虑其他可能解释，并独立验证验收标准。只有在 `JINX_NATIVE_MEMORY=0` 时，持久项目知识才使用带来源信息的知识图，可复用的行为经验才使用 scoped learning，默认原生记忆模式会跳过这两个自动存储。

这是一项编排和提示词改进，并不意味着 JINX 拥有意识、主观体验、因果模拟器，或能够训练底层模型权重。认知快照由现有数据派生、具有大小限制且仅供参考，经过验证的状态、知识库、宿主权限和 runner 的退出检查仍然具有权威性。

### 认知循环控制流

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart TD
    classDef start fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#e6edf3;
    classDef process fill:#21262d,stroke:#30363d,stroke-width:2px,color:#e6edf3;
    classDef decision fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#c9d1d9;
    classDef success fill:#1f3b23,stroke:#56d364,stroke-width:2px,color:#85e89d;
    classDef danger fill:#442326,stroke:#f85149,color:#ff7b72;

    A["LLM 文本响应"]:::start --> B["收集可识别的 Markdown YAML 围栏块<br/>无标签 / yaml / yml，反引号或波浪线"]:::process
    B --> C["从最新候选开始尝试，<br/>跳过格式错误的 YAML 和其他语言的代码块"]:::process
    C --> D{"映射是否包含 state 包装<br/>或 JINX 强标记？<br/>quality_review、phases、lessons、scores、<br/>facts、debt、exit_ready、deadlock"}:::decision
    D -->|"否"| E{"还有候选块吗？"}:::decision
    E -->|"是"| C
    E -->|"否"| F["不返回状态更新"]:::danger
    D -->|"是"| G["返回原始映射，<br/>保留 state / protocol 包装"]:::process
    G --> H["merge_state()：提取 state，并规范化<br/>受支持的评分 / review 简写格式"]:::process
    H --> I["验证完整 StateBlock、preflight 证据、<br/>quality-review 进展、phase/split 约束，<br/>以及 artifact / deliverable 条件"]:::process
    I --> J{"整个更新是否通过验证？"}:::decision
    J -->|"是"| K["应用允许的 state 和 protocol 字段，<br/>合并评分历史，去重 facts / debt / open"]:::process
    K --> L["保存已接受的清单状态，<br/>启用时将 lessons 写入独立账本"]:::process
    J -->|"否"| M["拒绝整个候选块，<br/>保留此前已接受的 state / protocol 值"]:::danger
    L --> N["结束工作轮次并更新进度 / 恢复账本"]:::process
    M --> N
    F --> O["不更新状态，结束工作轮次"]:::process
    N --> P{"状态更新是否已接受？"}:::decision
    O --> P
    P -->|"是"| Q["_round_verdict()：评估 exit_ready<br/>和符合条件的 deadlock 恢复"]:::process
    P -->|"否"| R["跳过基于状态的退出 / deadlock 判断"]:::danger
    Q --> S{"exit_ready、preflight、quality、<br/>artifact 和子会话条件都满足？"}:::decision
    S -->|"是"| T["完成会话"]:::success
    S -->|"否"| U["继续，符合条件时安排恢复"]:::process
    R --> V["仍然执行无进展 / 不活动检查"]:::process
    U --> V
    V --> W{"整个不活动窗口内都没有<br/>实质进展吗？"}:::decision
    W -->|"是"| X["标记为未完成并清理 IPC"]:::danger
    W -->|"否"| Y["准备下一个请求 / 工作轮次"]:::process
    Z["较早评分的详细字段会压缩，<br/>方案历史仍会保留"]:::process
    K -.-> Z
```



`task` 与 `open` 被刻意 **排除** 在强标识键集合之外：它们是常见英文单词，将其视为状态特征会导致解析器劫持模型推理中嵌入的无关 YAML 示例。

### 认知过程时序图

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
sequenceDiagram
    participant Host as 编辑器 / CLI 宿主
    participant CLI as cli.py
    participant Runner as runner.py
    participant IPC as 会话 IPC 文件
    participant Manifest as 会话 JINX.yaml
    participant Native as 编辑器原生子代理 API
    participant Child as 子 JINX 会话

    Host->>CLI: 使用任务启动 /jinx
    CLI->>Runner: run(task, min_override)
    Runner->>Manifest: 加载 / 初始化会话清单
    Runner->>IPC: 写入第一个请求和运行状态
    Runner-->>Host: [JINX_SESSION] 和 [JINX_WAITING]

    loop 每个待处理请求和单步恢复
        Host->>IPC: 读取 jinx_request.yaml
        alt 请求类型 = llm_generate
            Note right of Host: 请求包含 host_capability_request
            Host->>Host: 调用配置模型，并检查原生子代理工具
            Host->>IPC: 写入模型响应：仅 content
            Host->>CLI: 执行输出的 resume 命令
            CLI->>Runner: run(None, ...)
            Runner->>IPC: 消费 waiting_for = llm_generate 的响应
            Runner->>Runner: 更新 capability，并检查 tool_use 和可选状态 YAML
            alt 存在有效 tool_use
                Runner->>IPC: 写入 type: tool_calls，waiting_for = tool_calls
            else 没有有效 tool_use
                Runner->>Runner: 检查可选状态更新，只有通过验证才合并
                Runner->>Manifest: 保存已接受状态（如果有）
                Runner->>Runner: 结束工作轮次，仅在状态被接受时执行状态 verdict
                Runner->>Runner: 始终执行无进展 / 不活动检查
                alt 已验证退出且子会话已释放
                    Runner-->>Host: [JINX_COMPLETE]，清理，退出码 0
                else 继续
                    alt Preflight 已就绪、当前为 root session、有待处理 split handoff 且 native 容量 ≥ 1
                        Runner->>IPC: 写入 type: team，waiting_for = team
                    else native 团队不可用或尚无 handoff
                        Runner->>IPC: 写入 llm_generate，必要时使用单会话 state.phases
                    end
                end
            end
        else 请求类型 = tool_calls
            Host->>Host: 去重 / 重放缓存，并执行获准的工具
            Host->>IPC: 写入工具结果和执行元数据
            Host->>CLI: 执行输出的 resume 命令
            CLI->>Runner: run(None, ...)
            Runner->>IPC: 消费 waiting_for = tool_calls 的响应
            Runner->>Runner: 保存结果、证据、恢复回执和缓存
            Runner->>IPC: 写入下一个 llm_generate 或符合条件的 type: team
            Note right of Runner: tool_calls 响应不会结束工作轮次
        else 请求类型 = team
            Host->>IPC: 读取 worker_command、workers、resume_sessions 和 host_team
            loop 每个被请求的 worker
                alt 新 worker 会话
                    Host->>Native: 使用准确且已验证的 spawn_tool 创建代理
                    Native->>Child: 在原生子代理上下文中运行 worker_command
                else 已存在的 worker 会话
                    Host->>Native: 恢复相应的 native child handle
                    Native->>Child: 继续既有子上下文
                end
                Child->>IPC: 执行自己的 JINX llm_generate / tool_calls loop
                Child->>IPC: 发布 submitted 结果和交付物
            end
            Host->>IPC: 写入确认 / 可选 summary，失败时仅携带拒绝型 host_team
            Note right of Host: dispatch 失败时返回 available: false 和具体原因
            Host->>CLI: 执行父会话的 resume 命令
            CLI->>Runner: run(None, ...)
            Runner->>IPC: 消费 waiting_for = team 的响应
            Runner->>Runner: 应用仅用于拒绝的分发结果并读取持久化 split 队列状态
            Runner->>IPC: 写入下一个 llm_generate 或符合条件的 type: team
            Note right of Runner: team 响应不会结束工作轮次
            Note over Host,Runner: 后续的父会话 llm_generate 由 root 模型检查已提交证据并返回 protocol.split_review，并由 JINX 将带 generation 的 review 应用到持久化队列。
        end
    end

    Note over Host,Native: Shell、终端、tmux、helper 会话和额外的顶层编辑器进程都不是原生子代理。
    Note over Runner,Manifest: 被拒绝的状态 YAML 不会合并，即使没有状态块，也会结束 LLM 工作轮次并检查不活动。
```



---

## 3. 状态清单规范（`JINX.yaml`）

全部认知进展、失败日志、任务与循环配置都序列化至位于隔离工作目录 `.agent` 中的 `JINX.yaml`。该结构确保状态元数据不会被放置在项目仓库根目录下。

```yaml
id: JINX
protocol:
  loop: {}  # 旧版命名空间，当前 runtime 忽略 min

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
      approach_graph:            # 可选，启用语义化死锁聚类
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
  lessons: []                 # 仅旧版模式，自动保存需要 JINX_NATIVE_MEMORY=0
  exit_ready: false
  deadlock: false
```

`lessons` 是此处唯一**不**存储在 `JINX.yaml` 中的字段。只有在
`JINX_NATIVE_MEMORY=0` 时，它才会送往 §4a.1 所述的旧版经验子系统，
默认原生记忆模式会忽略该字段，并要求其保持为空。启用旧版存储后，
默认 scoped backend 会写入 `.agent/lessons/`，旧版 `.agent/lessons.yaml`
仍作为兼容来源保留，不会自动迁移、重命名或删除。设置
`JINX_SCOPED_LESSONS=0` 可切换到旧版单账本 backend。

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

两者都会在 Pydantic 校验之前自动归一化为完整结构（`requirements: {task_complete: <bool>}`、`pass_count`、`all_pass`、`approach`），因此模型过于简略的回复也绝不会被拒绝。`round` 默认为 `0`，`approach` 默认为 `"unspecified"`，`task`、`facts`、`debt`、`open` 会被模型所发送的内容整体替换，而值为 `None` 的键则被忽略，使局部更新能够保留清单的其余部分。

例外是 `scores`：它**按轮号合并**而非整体替换（`merge_scores`）。已存在 `round` 的条目会覆盖该条目，而回复中缺失的轮次会保留在磁盘上。因此模型只需发送当前轮次，完整重发依然有效，只会在原处覆盖。合并后按 `round` 升序排列，没有整数 `round` 的条目按位置编键，不会在保存与读取中丢失。这消除了此前「回复漏掉某轮就静默删除该轮」的缺陷，也正是提示词得以不再要求每轮回显全部历史的原因。

两个工作列表在写入时会被限长。`facts`、`debt`、`open` 中含义相近的重复项会合并为一条，比较时忽略大小写、标点与空白，因此 `"Doesn't work."` 与 `"doesnt work"` 视为同一条事实，而 `facts` 上限为 `JINX_FACTS_CAP`（默认 **60**），超出时优先丢弃最旧的条目，因为该列表每轮都要重发，否则会成为最主要的每轮开销。`facts` 仍然是*替换*而非累加，这样模型才能撤回后来被证伪的判断。

当状态块校验失败时，先前的状态会被保留，拒绝原因会追加到下一轮的提示词中，而不再只是写进日志后丢弃。被拒绝的块现在会告知模型其块已被拒绝、具体的校验错误是什么，以及常见原因（标量值中未加引号的 `:` 或 `#`、用制表符缩进、键多嵌套了一层），此前的静默拒绝与「模型什么都没做」在表现上完全无法区分。

---

## 4. 代码库组件清单

JINX 运行时由以下位于 `.agent/` 目录下的 Python 组件构成（核心包文件位于 `.agent/src/jinx/`）：

* **`jinx.py`**（入口引导脚本，位于 `.agent/`）：
  作为统一执行入口，它会将 `.agent/src` 插入 `sys.path`，使 `import jinx` 无需全局安装即可解析，随后将命令行参数处理委托给解析器。运行时依赖随软件包一同安装，生成的编辑器技能会调用执行 `jinx install` 时使用的同一个 Python 解释器，因此启动 CLI 时不会运行 `pip` 或修改 Python 环境。通过编辑器命令发出的调用以 `--via /jinx` 开头（JINX 要求编辑器调用它时所用的名称，保存在 `JINX_CMD` 中），并把自己的内容作为一个整体传入，经 stdin（`--stdin`）或跟在 `--args` 之后：要么是 JINX 的选项（`--session s7f3a`、`--peek`，或什么都不带，表示继续），要么是启动一次运行的消息，因此 shell 的引号不会触及消息，这样的调用总是以 `0` 退出，不为 `0` 的退出码会改为打印 `[JINX_EXIT] <退出码>`（失败的命令会被当作失败展示给模型，而不是 JINX 打印的内容）。`--peek`、`--export` 与 `--close` 在这里处理，先于导入运行器：`--peek` 只读取，`--export` 读取轮次文件，除自己的输出（`.agent/export/`，或 `--out` 指定的文件夹）外不写入任何内容，`--close` 只写它所关闭的会话的卡片和文件。
* **`install.py`**（项目安装器与诊断工具）：
  实现 `jinx install` 和 `jinx doctor`。它将经过验证的源码/发布 runtime 部署为项目内的精确副本，删除未列出的模块和旧 staging 文件，并刷新 JINX 受管指令块与生成的编辑器技能，同时保留标记区块之外的项目文本。安装操作由项目级 `.agent/.install.lock` 串行化；如果项目的 `.agent/` 目录已存在，`jinx doctor` 也会使用同一把锁。
* **`cli.py`**（参数解析器）：
  解析位置任务文本与运行时选项，包括 `--min`、`--session`、`--join`、`--parent`、`--split-worker`、`--peek`、`--export`、`--close` 和 `--wait`。命令行参数统一由 `cli.py` 定义，`team.py`、`export.py`、`scope.py` 与 `wait.py` 分别实现对应命令的处理逻辑。管理型 runtime 命令会在认知循环步骤之前分发。独立的 `jinx knowledge` 命令由已安装的 `jinx` 管理 CLI 分发，并查找最近的已安装项目 `.agent/` 目录，它不会把项目知识写入全局 uv tool 环境。系统只有一种受支持的传输方式：基于文件的 block-style YAML IPC，启用会话时，每个会话使用独立路径。启动被拒绝（`[JINX_REFUSED]`）或会话忙碌（`[JINX_BUSY]`）时退出码为 `3`，恢复已关闭会话（`[JINX_CLOSED]`）时退出码为 `1`。每次启动或恢复运行的调用都在会话步骤锁下推进一个会话，§1.4 中的管理命令会在此步骤之前分发。日志写入 `stderr`，保持 IPC 通道干净。不带任务的调用代表恢复运行，只有 run-state 文件仍存在且运行时能够解析调用方会话时才合法。
* **`runner.py`**（编排器）：
  实现唯一的文件型 YAML IPC 状态机。核心职责：
  * `run_file_ipc`，默认的单步状态机：恢复检测、等待超时恢复、响应分发与轮次推进。
  * `run`，启动唯一的基于文件的 YAML IPC 状态机。
  * `parse_state_block`，从 Markdown 围栏中提取最后一个有效的块样式 YAML 状态块。标签可为 `yaml`、`yml` 或省略，其他格式标签和 flow-style 结构均会被拒绝。
  * `check_exit` / `_round_verdict` / `_deadlock_signature` / `_are_approaches_similar`，收敛性与语义聚类逻辑。
  * `_declared_base` / `_round_floors` / `_close_round` / `_round_verdict` / `_finish_round` / `_record_tool_results`，执行保护、进度检测、失败/写入后的确认、deadlock 恢复及重复调用记忆，所有计数均由 runtime 管理，不向模型公开为目标。
  * `Yaml`，隔离的 `SafeDumper`，带有能感知块标量的字符串呈现器，并提供基于临时文件的原子写入，`HARD_CAP` 内部检查点（40）、初始无进展窗口（`FINAL_HARD_CAP`，默认 120，可随实质进展滚动延长）与 `TOOL_DEPTH_CAP`（20）护栏，以及用于 IPC 清理的信号处理器。
* **`state.py`**（状态序列化层）：
  负责 `JINX.yaml` 的全部文件操作：
  * **动态路径解析**：即 §3 所述的 `JINX_PATH` / 开发路径 / 逐级向上查找三级机制。
  * **加固模型**：Pydantic 模型 `GraphNode`、`GraphEdge`、`ApproachGraph`、`ScoreEntry` 与 `StateBlock` 均带有容错默认值，因此不完整的输出块不会抛出异常或导致状态丢失。
  * **原子写入**：`atomic_write_yaml` 是状态及相关存储的规范 YAML 文档写入器。所有持久化层共用 `fileops.replace_file` 这一底层跨平台原子替换操作，编排器保留专用于 IPC 的 YAML Dumper，但同样使用该替换操作。
  * **格式归一化**：`_normalize_score_entry` / `_normalize_state_update` 在校验前将简化的 `verdict`/`detail` 形态转换并剔除 `None` 值。
* **`config.py`**（类型化引擎配置）：
  保存由代码管理的引擎默认值，并在每个进程启动时验证操作员提供的环境变量覆盖项。这些设置与每个会话可编辑的任务配置文件 `config.yaml` 相互独立。
* **`tools.py`**（工具结构注册表）：
  返回随每个 `llm_generate` 请求发送的声明式工具结构（带可选 `start_line`/`end_line` 的 `file_read`、`bash_exec`、`file_write`，`file_read` 排在首位以保持宿主工具契约一致）。不执行任何 I/O。
* **`learning.py`**（旧版单文件经验账本与兼容层）：
  实现旧版单文件经验账本及其兼容辅助函数。`facts`/`debt`/`open` 是有界的单次运行工作记忆。只有在旧版模式（`JINX_NATIVE_MEMORY=0`）中，持久经验才会跨越任务边界。在该模式启用时，默认 `JINX_SCOPED_LESSONS=1` backend 会将新经验写入和结果反馈委托给 `scoped_learning.py`，现有 `.agent/lessons.yaml` 条目仍作为提示词渲染时的兼容来源。设置 `JINX_SCOPED_LESSONS=0` 会启用本模块原有的单账本写入路径（`JINX_LESSONS_PATH`）。核心职责：
  * `add_lessons`，增量且去重：重复表述的规则会累加 `seen` 计数，而不是追加副本，因此每轮都复述自身规则的模型无法撑大该文件。上限为 `JINX_LESSONS_CAP`。
  * `render_lessons`，注入有界的 `LEARNED RULES` 块。同时受**数量**（`JINX_LESSONS_INJECT_LIMIT`）和**字符预算**（`JINX_LESSONS_BUDGET_CHARS`）限制，因为真正消耗 token 的正是字符。它还会返回已展示经验的键，这正是记功机制得以成立的前提。
  * `record_outcome`，每一轮根据该轮结果，为实际展示过的经验记功或记过。被验证有效的经验上浮，反复失效的经验不再展示，因此该存储会自我修剪而不是持续增长。缺少这一步，账本就只是一份只写的日志。
* **`mail.py`**（办公室：邮件、协调声明、轮次文件）：
  多会话的协调层，使用标准库、PyYAML、Pydantic 与 `filelock`。关键职责：
  * `Office` / `Session`，带心跳的在线卡片、每个会话的收件箱与发件箱、原子投递（以链接发布、以重命名取走）、经过校验的 `Mail` 结构，以及展示给模型的摘要：看板（`peer_line`、与读者相关内容的快照、与上次展示不同的 `news`）和未读邮件。
  * `claim` / `release`，用于任务队列与交接更新的短期协调声明，不控制编辑器的项目文件访问。
  * `Round`，保存文件快照以进行被动补丁归属，并在关闭时用私有索引制作的两棵 git 树写出 `rounds/NNNN.mbox` 与 `rounds/NNNN.yaml`（`tree_from_entries`、`round_diff`、`make_round_mbox`、`write_round`，`checksum`、`split_mbox` 和 `read_record` 负责读回），因此生成轮次文件绝不会触碰 `HEAD`、真实的索引或 stash。
* **`identity.py`**（是哪个编辑器在调用）：
  为 JINX 进程之上的编辑器采集指纹（它的祖先进程和几个终端／窗口环境变量，取自 `/proc` 或 `ps`），在多次调用之间 `refine` 会话的标记，并按 §1.3 的严格规则在未完成的会话中 `identify` 调用方。它从不抛出异常：没有指纹就意味着需要显式的 `--session <id>`。
* **`team.py`**（查看其他会话）：
  `--peek`（`board`、`status`、基于轮次文件的 `rounds_of`、`in_progress`）、加入会话的辅助代理简报（`briefing`），以及每轮开始时注入的精简实时 `swarm_context`（仅在房间内存在其他成员时启用）。它展示共同任务、在线成员、每个工作代理的任务与近期文件改动，以及持久化 split 队列的进度，同时保持各会话 transcript 和运行状态相互隔离。只读，输出有界。
* **`export.py`**（把轮次汇成一个 `.mbox`）：
  `jinx.py --export` 以及运行结束时的自动导出。`find_rounds` 读取所选会话的 `.mbox`/`.yaml` 对，并丢弃（同时说明原因）校验和不再一致、未能被记录或由旧版 JINX 写下的轮次，`check_series` 在索引的私有副本上、按 `git am --3way` 的方式试用该序列，分别按原样和去掉 CR 行尾两种读法（`yes`、`already`、`no`，以及在还需要其他会话的轮次时给出 `together`），`build` 写出 `.agent/export/jinx-<sid>.mbox` 与 `.yaml`，`line` 生成 `[JINX_EXPORT]` 行。它从不改动项目，也不会向已经完成的运行抛出异常。
* **`sessions.py`**（运行器与会话的衔接层）：
  运行器进入 `mail.py` 的唯一入口（`team.py` 只读取它写下的内容，`export.py` 读取轮次文件，只写出汇集后的序列）。`open_session` 为一次调用找到或创建会话（任务、`--session`、`--join`、`--parent`，或它认出的属于调用方的会话），并记录它是在哪个运行之内启动的（`_lineage`，被拒绝的启动会抛出 `scope.Refused`），在准入锁（`scope.admission`）之下串行发布新会话卡片，不设置数值容量上限，并在向会话写入任何内容之前获取该会话的步骤锁（若另一次调用持有它则抛出 `scope.Busy`），`describe`（`JINX_SESSIONS=0` 时为 `describe_shared`）打印 `[JINX_SESSION]` 行，`digest_message` / `commit_digest` / `flush_outbox` 处理邮件，`record_file_read` 记录文件读取，`before_batch` / `after_batch` 对编辑器写入批次进行快照，仅用于被动补丁归属，`round_closed` 写轮次文件，`mark_waiting`、`declare_scope` 与 `hold_exit` 服务于 §1.3 的作用域（会话在等待什么，旧版 `protocol.scope` 字段会被忽略，对内部仍有打开运行的运行，延后其结束），`end` 在运行结束时导出会话的轮次，并关闭该会话以及其内部仍然打开的运行。每个函数在自己的 I/O 失败时都会记录日志并继续，因为协调机制绝不能成为阻止本可成功的运行的原因。
* **`scope.py`**（打开与关闭：嵌套运行）：
  运行时所强制执行的会话生命周期（§1.3「嵌套运行」），使用 `mail.py`、PyYAML 和共享 `filelock` 包装器。`state_of` 把卡片读作打开、失联、已关闭或已消失，`resolve_parent` 与 `find_parent_by_batch` 判断一次启动位于哪个运行之内，`admit` 只拒绝与某个祖先任务完全相同的任务，以避免无限自我派生，子运行数量、嵌套深度与项目会话总数均没有数值上限，旧版 `protocol.scope` 字段会被忽略，`step_lock` 是每个会话的调用锁，`admission` 是串行发布新会话卡片所用的锁，不承担数值容量限制，`close_tree` 把会话及其内部的运行各关闭一次，最深的先关，并记录如何、由谁关闭，`orphan_close` 在上层运行已关闭时，于某个运行的下一次调用处结束它，`reap` 关闭再无人驱动的子运行，`hold_note` 是退出被延后时模型读到的那一行，`shared_refusal` 把同样的规则用于 `JINX_SESSIONS=0`，`close_main` 处理 `--close`。与 `sessions.py` 一样，它在自己的 I/O 失败时会记录日志并继续。这些锁只协调会话状态与生命周期，不限制项目文件访问。
* **`reasoning.py`**（基于评分历史的推理提示）：
  从模型自己写下的评分中推导出建议性提示，并汇成一个有界的块放进该轮提示词（`render_notes`）：预测是否成立（`classify_prediction`、`prediction_stats`）、失败是否换了名字重复出现、为什么看似已完成的运行不被允许退出（`exit_blockers`）、被改名的需求键、回归、同一轮自身说法之间的矛盾、针对文件系统的计划与引用检查，以及核对这些提示仍然与它们所描述的闸门逻辑一致。它不增加状态，也不做决定：终止运行的仍然只有 `check_exit` 和 `_round_verdict`。
* **`cognition.py`**（基于证据的认知上下文）：
  为每轮生成有界视图，包含当前目标 DAG、任务级事实／未解决事项／技术债、已声明的宿主工具能力以及近期预测校准。所有认知上下文限制均来自 `config.py`，所有面向模型的文案与模板均来自 `prompts.py`，会话级 `config.yaml` / `prompts.yaml` 仍然只是任务配置文件，不是引擎设置或内置提示词来源。它不写入数据，也不拥有任务队列，规范来源仍是 `state.phases`、`protocol.split`、知识库和 runner。
* **`attention.py`**（确定性语义注意力排序）：
  按未完成工作为规范任务记录排序：优先处理 open 阻塞项，其次是 blocked/active/pending 阶段与失败/部分成功轮次，debt/facts 的优先级较低。Vedic 权重仅用于优先级相同时的排序。该模块不会修改任务状态、持久化数据或渲染提示词。
* **`vedic.py`**（确定性状态投影与寻址算术）：
  使用纯 Python 为当前规范任务状态构建 192×400 数值 embedding，并执行可逆的寻址算术/扫描。它不会训练参数、运行神经网络、启动 worker，也不会持久化或修改任务状态，其输出只是 cognition 的辅助信号，并非第二个事实来源。
* **`yamlutil.py`**（协议 YAML 边界）：
  新协议文档共用的严格加载器。它会拒绝重复映射键和非空 flow 风格集合，明确指定的旧版读取路径可以启用兼容解析。空 `{}` 与 `[]` 仍是有效 YAML 值。新的结构化写入与 IPC 文档均采用 block-style YAML。
* **`locking.py`**（跨进程锁封装）：
  使用 `filelock` 为同步运行时状态变更提供锁。发生锁竞争或操作系统级获取错误时会返回获取失败，调用方不会在未持有锁的情况下进入读/改/写临界区。
* **`package_data.py`**（软件包 YAML 数据加载器）：
  使用安全构造器加载包内 YAML，拒绝重复映射键和递归别名，并限制输入大小与结构深度。
* **`prompts.py`**（内置提示词目录与渲染器）：
  保存代码管理的宿主指令、模型提示词、工具说明、CLI/help 与安装文案及提示词渲染模板。错误、doctor 诊断、日志和运行时通知文案统一放在 `errors.py`。可编辑的 `prompts.yaml` 是独立的任务级配置，不会取代内置宿主协议。
* **`errors.py`**（规范错误消息目录）：
  集中保存运行时与验证错误、doctor 诊断、日志消息和运行时通知。功能模块通过稳定键引用这些文案，不再把诊断信息混入提示词。
* **`fileops.py`、`pathutil.py`、`timeutil.py`**（共享运行时基础组件）：
  `fileops.replace_file` 是统一的底层原子替换操作，包含有界的 Windows 文件共享锁重试，供状态、邮件和安装器共用。`pathutil.relative_posix` 负责仅用于展示的项目相对路径格式化（安全检查仍由负责解析和验证路径的模块执行）。`timeutil` 统一 UTC 时间格式化（`format_utc_iso`、`utc_now_iso`、`utc_timestamp_iso`），调用方可选择秒、自动或微秒精度。
* **`knowledge.py`**（共享项目知识库）：
  维护项目级 `.agent/knowledge/store.yaml` 记录图。它验证类型化断言、来源、置信度、生命周期和关系，执行有界的 BM25 式搜索与图扩展，并在文件锁保护下通过原子持久化应用版本化变更。
* **`memory.py` / `scoped_learning.py`**（分范围的持久经验）：
  将经验写入 session、project、core 三层 YAML 文件，并根据当前任务排序，当规则在独立会话中重复出现时进行提升。旧版 `lessons.yaml` 保留为兼容输入，设置 `JINX_SCOPED_LESSONS=0` 可选择原有的单账本路径。
* **`split.py`**（经验证的任务 DAG 与 Worker 队列）：
  验证 `protocol.split` 计划、依赖无环性、验收条件以及相对于项目根目录的文件提示列表。Worker 以原子方式领取就绪任务，任务完成状态与有限重试以持久化队列为准，而不是宿主输出的文字。
* **`barrier.py`**（非阻塞式辅助交接）：
  当一个会话结束时仍有另一个活动会话在工作，该模块可以创建辅助会话，并输出包含宿主必须执行的确切命令的 `[JINX_TEAM]` 行。这是尽力而为的交接，不是阻塞式屏障。
* **`wait.py`**（邮箱等待与提醒 CLI）：
  实现 `--wait` / `--await-reply`、消息筛选、超时与轮询、可选确认、次数受限的提醒，以及对已结束接收会话的终结处理。
* **`task_profiles.py`**（会话级任务配置与提示词）：
  为每个会话在私有 IPC 目录中创建通用 `config.yaml` 和 `prompts.yaml`，恢复会话时保留已有修改，并在每次模型请求前重新读取。配置只固定最小版本/格式头，其余任务字段可以自由重写和扩展。Worker 的配置互相隔离，跨 Worker 的决定通过 JINX 邮件共享。
* **`context.py`**（请求上下文编译器）：
  将 JINX 指令路由器添加到每个模型请求，并在 `JINX_CONTEXT_BUDGET_CHARS` 预算内压缩完整消息包（近期历史以及最新的 swarm/mail/runtime 通知）。优先删除旧交互，对缩短的证据添加标记，保留当前轮次并固定最新 runtime 数据包，不会改写源文件、持久状态或重试缓存。

**任务配置与提示词。** `.agent/src/jinx/config.yaml` 和 `.agent/src/jinx/prompts.yaml` 是仅有的、与具体目标无关的可编辑模板。每个会话在 `.agent/ipc/sessions/<id>/config.yaml` 和 `prompts.yaml` 中拥有自己的副本，JINX 会在每次模型请求前验证并注入最新内容。Agent 可以完整重写所有任务字段，只需保留 `schema_version` / `format` 头。Worker 之间的配置彼此隔离，因此并行编辑不会覆盖其他会话的任务上下文。设置 `JINX_SESSIONS=0` 时使用 `.agent/ipc/shared-profile/` 中的一组文件，并由共享运行锁串行化整个运行。跨 Agent 决策通过 JINX 邮件传递。引擎默认值、强制宿主协议和内置运行时文案保存在 JINX Python 包中，不会被任务配置覆盖，操作员的 `JINX_*` 环境变量仍具有优先级。

### 运行时环境变量


| 变量 | 默认值 | 适用通道 | 用途 |
| :--- | :--- | :--- | :--- |
| `JINX_PATH` | *(自动)* | 两者 | `JINX.yaml` 的显式路径 |
| `JINX_NATIVE_MEMORY` | `1` | 两者 | 默认使用编辑器 CLI 会话档案/原生记忆，设为 `0` 可恢复旧版 JINX lessons 与 YAML 知识库的自动读写 |
| `JINX_KNOWLEDGE_PATH` | `knowledge/store.yaml` | 两者 | 知识库存储路径，相对 `.agent/` 解析，除非提供绝对路径 |
| `JINX_KNOWLEDGE` | `true` | 两者 | 启用共享知识库，设为 `0`、`false`、`no`、`off` 或 `disabled` 可禁用 |
| `JINX_KNOWLEDGE_PROJECT` | *(未设置)* | 两者 | 记录的默认项目上下文，未设置时使用项目根目录的目录名 |
| `JINX_KNOWLEDGE_CAP` | `5000` | 两者 | 知识库中的最大记录数 |
| `JINX_KNOWLEDGE_HISTORY_CAP` | `500` | 两者 | 保留的最大历史条目数 |
| `JINX_KNOWLEDGE_RELATIONS_CAP` | `64` | 两者 | 每条记录的最大关系数 |
| `JINX_KNOWLEDGE_TAGS_CAP` | `24` | 两者 | 每条记录的最大标签数 |
| `JINX_KNOWLEDGE_INJECT_LIMIT` | `8` | 两者 | 注入模型请求的最大记录数 |
| `JINX_KNOWLEDGE_BUDGET_CHARS` | `1800` | 两者 | 注入知识内容的字符预算 |
| `JINX_KNOWLEDGE_SEARCH_LIMIT` | `10` | 两者 | `search` 默认最大结果数 |
| `JINX_KNOWLEDGE_GRAPH_DEPTH` | `2` | 两者 | 关系图扩展搜索的最大深度（0-2） |
| `JINX_KNOWLEDGE_LINE_CHARS` | `320` | 两者 | 每条知识记录渲染行的最大字符数 |
| `JINX_KNOWLEDGE_TOKEN_MATCH_LIMIT` | `8` | 两者 | 搜索扩展时每个查询词保留的精确/近似词形匹配数上限 |
| `JINX_COGNITIVE_CONTEXT_CHARS` | `3600` | 两者 | 认知上下文的最大字符数（512-12,000） |
| `JINX_COGNITIVE_MAX_ITEMS` | `5` | 两者 | 每个认知摘要中的证据条目上限（1-20） |
| `JINX_COGNITIVE_ITEM_CHARS` | `220` | 两者 | 单条认知证据的最大字符数（40-1,000） |
| `JINX_COGNITIVE_TASK_CHARS` | `420` | 两者 | 任务摘要的最大字符数（80-2,000） |
| `JINX_COGNITIVE_SCORE_WINDOW` | `8` | 两者 | 用于预测校准的最近评分记录数量（1-64） |
| `JINX_COGNITIVE_TOOL_LIMIT` | `12` | 两者 | 认知自我模型中显示的宿主工具名称上限（1-64） |
| `JINX_BACKGROUND_WAIT_TIMEOUT` | `30` | file-based YAML IPC | 未响应运行被判定为过期的秒数 |
| `JINX_AWAIT_TIMEOUT_S` | `0` | file-based YAML IPC | `--wait` 的默认等待秒数，`0` 表示无限等待，除非命令行显式覆盖 |
| `JINX_AWAIT_POLL_S` | `2` | file-based YAML IPC | `--wait` 检查邮箱的默认间隔，`--poll` / `--interval` 参数优先 |
| `JINX_HISTORY_WINDOW` | `10` | 两者 | 每个 `llm_generate` 请求发送的消息条数 |
| `JINX_CONTEXT_BUDGET_CHARS` | `28000` | 两者 | 每个请求消息包（包括最新 runtime 数据）的字符预算，最新轮次/状态锚点不会被删除 |
| `JINX_SWARM_CONTEXT_CHARS` | `10000` | file-based YAML IPC | 共享房间快照的字符预算，当前 Agent 的任务分配与共同目标会保留 |
| `JINX_HISTORY_PERSIST_WINDOW` | `16` | 两者 | `jinx_run_state.yaml` 中保留的消息条数 |
| `JINX_HISTORY_RESULT_CHARS` | `800` | 两者 | 旧工具输出保留的首尾字符预算 |
| `JINX_FINAL_HARD_CAP` | `120` | 两者 | 初始无进展窗口长度，仅当持久化账本确认实质进展时才会滚动延长，`HARD_CAP=40` 是内部检查点 |
| `JINX_HISTORY_TOOL_INPUT_CHARS` | `1500` | 两者 | 最近历史中保留的工具输入字符上限 |
| `JINX_FACTS_CAP` | `60` | 两者 | `facts` 保留的最大条目数，优先丢弃最旧的 |
| `JINX_KEEP_IPC_ON_SIGNAL` | `false` | 两者 | 设为 `1` 时在 Ctrl+C 后保留 IPC 文件以便排查 |
| `JINX_TOOL_RESULT_CACHE_CAP` | `64` | 两者 | 保留的记忆化工具结果上限，超出时淘汰最旧的条目 |
| `JINX_SESSIONS` | `1` | file-based YAML IPC | `0`、`false`、`no` 或 `off` 关闭会话：`.agent/` 中只有一套共享文件（§1.3） |
| `JINX_SESSION` | *(未设置)* | file-based YAML IPC | 未给出 `--session` 时要恢复的会话 |
| `JINX_PARENT` | *(未设置)* | file-based YAML IPC | 新运行所在的会话（与 `--parent` 相同），只在该会话存活且正在等待它的工具批次时才算数，因此遗留在 shell 中的值不会关联任何东西（§1.3） |
| `JINX_EDITOR` | *(未设置)* | file-based YAML IPC | 编辑器的自由文本标签，创建会话时存入在线卡片，其他会话会在看板上看到它（`r4 (标签) …`） |
| `JINX_LEASE_S` | `900` | file-based YAML IPC | 会话在最后一次心跳之后仍被视为存活的秒数（可以是小数，如 `45.5`），且不控制项目文件访问（最小 `30`），在创建会话时读取 |
| `JINX_IPC_DIR` | `.agent/ipc` | file-based YAML IPC | 办公目录：会话与协调声明 |
| `JINX_PROJECT_ROOT` | *`.agent/` 的父目录* | file-based YAML IPC | 协调记录和轮次文件中的路径所相对的项目根目录，`--export` 用来检查序列的仓库 |
| `JINX_MAIL_PURE_YAML` | `false` | file-based YAML IPC | 设置为真值（`1`、`true`、`yes`、`on` 或 `enabled`）才会强制邮件层使用 PyYAML 的纯 Python 解析器，否则在 libyaml 可用时使用 libyaml |
| `JINX_TEXT_ITEM_CHARS` | `400` | 两者 | `facts`、`debt` 或 `open` 单条记录的最大字符数 |
| `JINX_LESSONS_PATH` | `lessons.yaml` | legacy memory | 旧版经验账本路径，除非指定绝对路径，否则相对于 `.agent/` |
| `JINX_LESSONS_ARCHIVE_PATH` | *(派生值)* | legacy memory | 归档路径，默认是在 `JINX_LESSONS_PATH` 旁边的 `.archive.yaml` 文件 |
| `JINX_LESSONS_CAP` | `40` | legacy memory | 旧版经验账本保留的最大经验条目数 |
| `JINX_LESSONS_INJECT_LIMIT` | `12` | legacy memory | 每个模型请求最多注入的旧版经验条目数 |
| `JINX_LESSONS_BUDGET_CHARS` | `1200` | legacy memory | 旧版已学习规则块的字符预算 |
| `JINX_LESSONS_REBUILD_INTERVAL_S` | `30` | legacy memory | 兼容账本两次重建/压缩之间的最小间隔 |
| `JINX_SCOPED_LESSONS` | `true` | legacy memory | 当 `JINX_NATIVE_MEMORY=0` 时启用 session/project/core 分层经验后端，设为 `0` 则选择旧版单账本写入路径 |
| `JINX_SCOPED_LESSONS_DIR` | `lessons` | legacy memory | `.agent/` 下的分层经验目录 |
| `JINX_SCOPED_SESSION_CAP` | `60` | legacy memory | session 层保留的最大经验条目数 |
| `JINX_SCOPED_PROJECT_CAP` | `80` | legacy memory | project 层保留的最大经验条目数 |
| `JINX_SCOPED_CORE_CAP` | `80` | legacy memory | core 层保留的最大经验条目数 |
| `JINX_SCOPED_INDEX_SHARDS` | `256` | legacy memory | 分层经验索引使用的分片数量 |
| `JINX_SCOPED_INDEX_ENTRY_CAP` | `128` | legacy memory | 每个分层索引分片保留的最大条目数 |
| `JINX_SCOPED_PROJECT_AFTER` | `3` | legacy memory | 一条经验在多少个不同会话中出现后才提升到 project 层 |
| `JINX_SCOPED_CORE_AFTER` | `10` | legacy memory | 一条经验在多少个不同会话中出现后才提升到 core 层 |
| `JINX_SCOPED_INJECT_LIMIT` | *(派生值)* | legacy memory | 分层经验注入条数上限，默认继承 `JINX_LESSONS_INJECT_LIMIT` |
| `JINX_SCOPED_BUDGET_CHARS` | *(派生值)* | legacy memory | 分层经验字符预算，默认继承 `JINX_LESSONS_BUDGET_CHARS` |
| `JINX_SIGNAL_TTL_S` | `604800` | legacy memory | 临时记忆信号过期前的存活秒数 |
| `JINX_CORE_PROMOTION_SOURCES` | `2` | legacy memory | 旧版候选经验提升到 core 层所需的独立来源/确认数量 |
| `JINX_LESSON_ARCHIVE_S` | `2592000` | legacy memory | 表现不佳的 candidate/core 经验可被归档前的等待秒数 |
| `JINX_MAIL_BLOB_MAX_BYTES` | `1000000` | file-based YAML IPC | 从仓库读取的邮件附件/引用 blob 最大字节数 |
| `JINX_MAIL_SWEEP_CURRENT_AGE_S` | `86400` | file-based YAML IPC | 已读或损坏的旧 inbox 文件允许清理前的最小年龄（秒） |
| `JINX_MAIL_SWEEP_ARCHIVE_AGE_S` | `604800` | file-based YAML IPC | 已结束或长期无活动的会话移入归档前的年龄（秒） |
| `JINX_MAIL_DIGEST_LIMIT` | `5` | file-based YAML IPC | 每个会话摘要中包含的未读邮件最大条数 |
| `JINX_MAIL_DIGEST_INLINE_CHARS` | `300` | file-based YAML IPC | 摘要中每封邮件内联预览的最大字符数 |
| `JINX_MAIL_SEEN_CAP` | `300` | file-based YAML IPC | 去重状态中记住的邮件/触达条目上限 |
| `JINX_MAIL_NUDGE_TTL_SEC` | `300` | file-based YAML IPC | 发送下一条有界邮件提醒前的最小间隔秒数 |
| `JINX_MAIL_NUDGE_MAX` | `1` | file-based YAML IPC | 收件人看到消息前最多发送的提醒次数 |
| `JINX_LOCK_TIMEOUT_S` | `5` | 两者 | 获取 runtime 文件锁时默认等待的秒数 |
| `JINX_AWAIT_NUDGE_EVERY_S` | *(派生值)* | file-based YAML IPC | `--wait` 的提醒间隔，默认继承 `JINX_MAIL_NUDGE_TTL_SEC` |
| `JINX_EXPORT_UNCOMMITTED_PATH_CAP` | `400` | file-based YAML IPC | 验证会话导出时检查/包含的未提交路径数量上限 |
| `JINX_TEAM_STALLED_MIN_AGE_S` | `30` | file-based YAML IPC | 待处理宿主请求显示在 `--peek --stalled` 中前的最小年龄（秒） |
| `JINX_TEAM_METADATA_MAX_BYTES` | `1000000` | file-based YAML IPC | 单个会话/团队元数据文档的最大读取字节数 |
| `JINX_TEAM_SWARM_TASK_LIMIT` | `16` | file-based YAML IPC | 共享 swarm 精简上下文中包含的任务摘要上限，不限制 split 计划本身的任务数量 |
| `JINX_TEAM_SWARM_QUEUE_LIMIT` | `8` | file-based YAML IPC | 共享 swarm 精简上下文中包含的队列条目上限 |
| `JINX_INSTALL_COMMAND_TIMEOUT_S` | `120` | installer | `install`/`doctor` 执行子进程检查的超时秒数 |
| `JINX_INSTALL_LOCK_TIMEOUT_S` | `180` | installer | 等待项目级安装锁的最大秒数 |
| `JINX_TEAM_SWARM_MEMBER_LIMIT` | `16` | file-based YAML IPC | 每个 swarm 波次的最大会话数（包含协调器），最低为 3（一个协调器和两个 worker），上限为 128 |

默认 `JINX_NATIVE_MEMORY=1` 时，本表中的 legacy memory 设置不会生效，只有 `JINX_NATIVE_MEMORY=0` 时才使用。在兼容模式下，scoped lessons 默认启用。除非显式覆盖，`JINX_SCOPED_INJECT_LIMIT` 和 `JINX_SCOPED_BUDGET_CHARS` 分别继承对应的旧版经验限制，`JINX_AWAIT_NUDGE_EVERY_S` 继承邮件提醒间隔。

---

## 4a. 自我改进：两种不同的能力

**兼容性说明：** 下文介绍的文件型 lessons 属于旧机制。默认 `JINX_NATIVE_MEMORY=1` 时，JINX 不会自动读取或更新它们，默认记忆设计见 §4c。

JINX 能够自我改进，但"自我改进"其实涵盖了两件风险等级完全不同的事情。把二者混为一谈是这里最容易犯的设计错误，因此我们有意将它们分开。

### 4a.1 持久经验，有界、分层的行为记忆

`prior_failure`、`approach_graph` 和 `facts`/`debt`/`open` 中的工作证据都属于**单次运行状态**，并被有意设定上限以保持每轮成本可预测，`facts` 最多 60 条，`prior_failure` 只保留最近 5 轮。新任务启动时会重置这些字段，它们并不是项目级持久记忆。只有启用旧版记忆（`JINX_NATIVE_MEMORY=0`）时，scoped lessons 与共享知识库才作为持久层使用，详见下文与 §4b。

在旧版模式（`JINX_NATIVE_MEMORY=0`）中，状态块的 `lessons` 字段用于保存持久经验。默认原生记忆模式下请将其留空，并使用编辑器的会话档案。旧版经验具有以下特性：

* **增量累积。** 与每轮由模型全量替换的 `facts`/`debt`/`open` 不同，经验是合并写入的。只需发送新增条目。
* **持久化且按范围隔离。** 启用旧版记忆（`JINX_NATIVE_MEMORY=0`）时，其默认 scoped backend（`JINX_SCOPED_LESSONS=1`）会将新经验写入 `.agent/lessons/sessions/<sid>.yaml`，提升到跨会话层级的经验写入 `.agent/lessons/project.yaml` 与 `.agent/lessons/core.yaml`，索引则分片保存在 `.agent/lessons/index/` 下的有界 YAML 文件中。session、project、core 三个层级分别设置容量上限。旧版 `.agent/lessons.yaml` 仍作为提示词渲染时的兼容来源，不会被悄悄重命名或删除。设置 `JINX_SCOPED_LESSONS=0` 可切换回旧的单账本实现。
* **基于独立会话使用进行提升。** 会话经验会记录产生它的不同会话。默认情况下，一条经验出现在 3 个不同会话中后提升到 project 层，在 10 个不同会话中出现后提升到 core 层。可通过 `JINX_SCOPED_PROJECT_AFTER`（默认 `3`）和 `JINX_SCOPED_CORE_AFTER`（默认 `10`）调整这些阈值，在同一会话中重复相同措辞不算独立确认。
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

## 4b. 共享项目知识库

**兼容性说明：** YAML 知识库仍可通过显式 `jinx knowledge` 命令使用，但在 `JINX_NATIVE_MEMORY=1` 时不会作为自动长期记忆，见 §4c。

旧版知识库是一个独立的可选记忆层。它既不替代当前任务的 `JINX.yaml` 状态，也不是经验子系统维护的 Agent 行为手册。默认路径为 `.agent/knowledge/store.yaml`，由项目中的所有会话共享，并且位于各会话 IPC 目录之外。

一条记录描述一个带类型的断言或项目资料。紧凑形式由 `subject` + `relation` + `object` 组成，无法放入简短三元组的细节写入 `body`。`context` 可将记录限定到 `project`、`component` 或其他命名上下文。`provenance` 记录来源与支持证据。`state` 记录可信度和生命周期信息，包括 `status`、`confidence`、`confirmations`、验证者以及记录是否已经过时。规范记录类型包括 `technical_fact`、`decision`、`hypothesis`、`pattern`、`research`、`project_map`、`incident`、`preference`、`agent_experience` 和 `note`。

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

知识记录并非匿名文本片段。生命周期状态包括 `active`、`disputed`、`superseded`、`retracted` 和 `archived`，状态与置信度会影响检索，更新不会悄悄抹除记录历史。`upsert` 新增或合并记录，`confirm` 提升置信度并记录验证者，`link` 添加图关系，`revise` 在保留旧版本的同时创建后继版本，`supersede` 将旧记录标记为已被替代，`retract` 明确撤回不应继续信任的断言，`resolve` 解决已知冲突，`archive` 则将记录移出常规活动检索，但保留审计历史。支持的关系谓词包括 `confirms`、`contradicts`、`derived_from`、`depends_on`、`used_in`、`supersedes`、`refines` 和 `related_to`。记录被修订、撤回或替代时，其依赖记录可能被标记为过时，要求重新检查，而不是继续将其当作当前事实。

搜索采用带字段权重的 BM25 式词法排序，并可沿相关图关系扩展结果。查询过滤器可按项目、组件、类型、状态和标签缩小范围。注入提示词的知识量有明确上限：默认每轮最多呈现 **8 条记录**、总计 **1,800 个字符**。知识库是上下文检索辅助工具，不能替代对源代码、测试或一手证据的核验。状态为 `disputed` 或已过时的记录不得作为既定事实陈述。

所有更改都会经过验证，在跨进程文件锁保护下以原子替换方式写入。无效操作会逐项报告，已有存储若损坏或不可读取，不会被静默视为空数据库后覆盖。常规读取和写入只使用 YAML。`JINX_KNOWLEDGE=0` 可禁用此层，`JINX_KNOWLEDGE_PATH` 可更改存储位置。其余 `JINX_KNOWLEDGE_*` 参数及默认值见上方环境变量表。

知识库适合保存跨任务可检索、带来源的项目事实与决策。Scoped lessons 用于可复用的 Agent 行为规则，临时假设、未解决问题和当前轮次证据则保留在当前 `JINX.yaml` 状态中。将这些职责分开，可以避免把项目事实误当成行为规则，也避免将临时任务状态永久化为组织知识。

---

## 4c. 编辑器 CLI 原生记忆（默认模式）

默认情况下，JINX 不再在项目文件中维护第二套长期记忆。`JINX_NATIVE_MEMORY=1`（默认值）会停止自动读取和更新 `.agent/lessons/`、`.agent/lessons.yaml` 与 `.agent/knowledge/store.yaml`。已有数据会原样保留，不会自动删除或迁移。当前任务的有界工作状态和崩溃恢复仍保存在 `JINX.yaml` 中，这是 IPC 状态，不是完整知识档案。

JINX 改为使用**当前编辑器 CLI 自带的会话档案**。多数受支持的 CLI 会自动保存对话、工具调用及其结果。需要旧信息时，编辑器应使用内置会话搜索/列表，重新打开相关对话，并只读取必要的消息。这样无需把历史复制到 `knowledge.yaml`、`lessons.yaml`、`MEMORY.md` 或其他项目文件。

不同 CLI 的原生功能有所差异：

| 编辑器 | 检索旧上下文 | 长期记忆 |
| :--- | :--- | :--- |
| Claude Code | `/resume`，`claude --continue` 或 `claude --resume` | Auto Memory，将 `MEMORY.md` 保持为简短索引，详细内容放入按需加载的主题文件。启动时自动加载的索引仅限前 200 行或 25 KB。 |
| Codex CLI | `codex resume`（最近的聊天）或 `codex resume <SESSION_ID>` | 功能可用时，`/memories` 用于选择是否使用已有记忆或生成新记忆，不要代替用户修改此设置。 |
| OpenCode | `session.list`（`<leader>l`）和 `session.find`（`<leader>f`，默认 `<leader>` 为 `Ctrl+X`） | 不假设存在通用独立记忆层，保存的会话是详细历史档案。 |
| Gemini CLI | `/resume` 打开可搜索的会话浏览器，`gemini --resume` 恢复最近会话（也可按索引或 UUID 恢复），`gemini --list-sessions` 列出会话。手动检查点：`/resume save <tag>`、`/resume list`、`/resume resume <tag>`（`/chat` 是别名）。 | `/memory show`、`/memory list`、`/memory refresh` 和 `/memory add <text>` 管理分层 `GEMINI.md` 上下文。实验性 Auto Memory 默认关闭（设置 `experimental.autoMemory=true` 可启用），候选项通过 `/memory inbox` 审核，不会自动应用。 |
| Grok Build | `/resume` 打开会话选择器，`grok --resume [<session-id-or-title>]` 恢复会话，`grok -c` 继续最近会话，`grok sessions list` / `grok sessions search "<terms>"` 可列出或搜索历史。 | `/memory` 浏览已保存记忆，`/remember` 保存一条笔记，`/flush` 保存当前会话知识，`/dream` 整理会话日志。使用 `/flush` 和 `/dream` 前需启用记忆（`GROK_MEMORY=1` 或 `[memory] enabled=true`）。 |
| Kimi Code CLI | `kimi --continue`，`kimi --session`（会话选择器）或 `kimi --session <id>`，TUI 中使用 `/sessions`（`/resume` 别名） | 使用已保存的会话历史，除非确有需要，否则不要导出到其他文件。 |

**尽可能长期保留历史。** 会话保留期限由各编辑器控制。Gemini CLI 当前文档给出的默认期限为 30 天（`general.sessionRetention.maxAge: "30d"`），并可通过 `general.sessionRetention.enabled: false` 关闭自动清理，其他编辑器有各自的策略。依赖具体期限前，请核对已安装编辑器的版本和设置，未经用户明确同意，不要修改全局设置。在原生记忆模式下，JINX 自身不限制会话数量。模型上下文并非无限：旧内容保留在编辑器档案中，需要时再检索。

原生长期记忆只用于可复用的偏好、稳定的项目发现和反复出现的修正。不要保存每一步操作、计划、中间假设、命令输出或完整 transcript。使用旧技术事实前，先对照当前源码重新验证。不要保存密钥或秘密。

`JINX_NATIVE_MEMORY=0` 会恢复旧版 JINX lesson 注入/写入以及共享 YAML 知识库。此选项仅为兼容旧行为保留，新安装建议保持默认值 `1`。
---

## 5. 宿主集成与子进程实现指南

要集成 JINX，宿主编辑器或企业级编排器必须将 JINX 执行命令作为子进程启动，并驱动请求／响应循环。

### 启动规范
* **执行命令**：入口 `.agent/jinx.py`，编辑器把它当作自己的命令 `/jinx`：启动使用 `/jinx "[TASK_DESCRIPTION]"`，恢复使用 `/jinx --session <id>`（ID 在 `[JINX_SESSION]` 行中，只要 JINX 能判断运行属于谁，不带参数的 `/jinx` 也有效，§1.3）。
* **进程配置**：以文本模式与管道流运行。宿主不持有任何内存状态，继续循环所需的一切信息都在磁盘上。
* **循环机制**：每次启动或恢复运行的调用都会打印一行 `[JINX_SESSION] id=… request=… response=… resume="…"`（§1.3）。每次启动或恢复运行调用后读取 `request=` 所指的文件（仅在 `JINX_SESSIONS=0` 时才是 `jinx_request.yaml`），依据 `type` 字段路由、执行动作、写入 `response=` 所指的文件，然后不带任务参数重新调用。当请求文件不再出现时，循环结束。没有打印该行的启动/恢复调用没有启动运行：请报告它打印的内容（它的 stderr，或一行 `[JINX_REFUSED]`、`[JINX_BUSY]` 或 `[JINX_CLOSED]`），以非零退出码停下的恢复调用也同样处理，因为会话可能已在它之下被关闭。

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
from jinx.fileops import durable_atomic_write_bytes
from jinx.yamlutil import load_yaml_document

AGENT = Path(".agent")
# 每次启动或恢复运行的调用都会先打印这一行：运行把文件放在哪里（`JINX_SESSIONS=0` 时为 `id=-`）。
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
    round it is currently answering. Earlier rounds are already on disk.
    """
    state = load_yaml_document(run.run_state.read_text(encoding="utf-8")) or {}
    return int(state.get("rnd", 1))


def spawn(task: str | None = None, session: str | None = None) -> subprocess.CompletedProcess:
    """执行一次 JINX 状态转移。写入请求后立即返回。"""
    argv = [sys.executable, str(AGENT / "jinx.py")]
    if session:  # 恢复这次运行，不带参数的调用只有在 JINX 能判断它属于谁时才有效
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


def execute_tool(call: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one current JINX call and attach receipts from this host process."""
    call_id = call["id"]
    name, params = call["name"], call.get("params") or {}
    try:
        if name == "bash_exec":
            script = params["script"]
            completed = subprocess.run(
                script, shell=True, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            return {
                "tool_use_id": call_id,
                "content": completed.stdout,
                "executed": True,
                "success": completed.returncode == 0,
                "structured_content": {"execution": {
                    "executed": True,
                    "exit_code": completed.returncode,
                }},
            }
        if name == "file_read":
            target = Path(params["path"])
            text = target.read_bytes().decode("utf-8")  # preserve exact CRLF/LF bytes as text
            lines = text.splitlines(keepends=True)
            start = max(1, int(params.get("start_line") or 1))
            end = params.get("end_line")
            content = "".join(lines[start - 1:end]) if end is not None else "".join(lines[start - 1:])
            return {
                "tool_use_id": call_id,
                "content": content,
                "executed": True,
                "success": True,
                "structured_content": {"file": {
                    "path": str(target),
                    "read_success": True,
                }},
            }
        if name == "file_write":
            target = Path(params["path"])
            payload = params["content"].encode("utf-8")
            durable_atomic_write_bytes(target, payload)
            return {
                "tool_use_id": call_id,
                "content": "Success",
                "executed": True,
                "success": True,
                "structured_content": {"file": {
                    "path": str(target),
                    "write_success": True,
                    "byte_length": len(payload),
                    "atomic_replace": True,
                    "fsync": True,
                }},
            }
        return {
            "tool_use_id": call_id, "content": f"Error: unknown tool {name!r}",
            "executed": False, "blocked": True, "success": False,
        }
    except Exception as exc:
        return {
            "tool_use_id": call_id,
            "content": f"{type(exc).__name__}: {exc}",
            "executed": False,
            "blocked": True,
            "success": False,
        }


def dispatch(request: Dict[str, Any], run: Run) -> None:
    """写入 JINX 正在等待的响应。"""
    request_type = request.get("type")
    if request_type == "llm_generate":
        response = call_llm(request, run)
    elif request_type == "tool_calls":
        # 重放已记忆化的结果，而不是重复产生副作用。仅有调用 ID 并不够：
        # 缓存中保存的是该调用实际返回的内容。
        cache = request.get("tool_result_cache") or {}
        done: List[Dict[str, Any]] = []
        for call in request.get("calls", []):
            cid = call["id"]
            if cid in cache:
                # Cached text can be replayed for context, but this is not a new
                # execution receipt and must never add fresh evidence.
                done.append({
                    "tool_use_id": cid, "content": cache[cid],
                    "executed": False, "synthetic": True, "status": "replayed",
                })
                continue
            done.append(execute_tool(call))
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
        return fail(result)  # 1 = 等待编辑器、启动失败或会话已关闭，2 = 已达到无进展窗口，3 = 启动被拒绝或会话正忙
    run = Run(result)

    while run.request.exists():
        request = load_yaml_document(run.request.read_text(encoding="utf-8"))
        run.request.unlink()  # 先消费请求，再写入响应
        dispatch(request, run)

        result = spawn(session=run.sid)  # 恢复：不带任务参数
        if result.returncode != 0:
            return fail(result)  # 恢复调用也会说明它为何停止：会话可能已在它之下被关闭

    # 已无待处理请求：JINX 输出了 [JINX_COMPLETE]（若改动了文件，还有 [JINX_EXPORT]）。
    for ln in result.stdout.splitlines():
        if ln.startswith(("[JINX_COMPLETE]", "[JINX_EXPORT]")):
            print(ln)
    return 0


if __name__ == "__main__":
    print(f"JINX 进程以代码 {execute_jinx('更新鉴权结构')} 结束")
```

> **注意**：迭代过程中绝不要删除 `jinx_run_state.yaml`，它是 JINX 指向当前轮次、工具深度与消息历史的唯一指针。

**路由表：**

| `type` | 从请求中读取 | 写入响应 |
| :--- | :--- | :--- |
| `llm_generate` | `system`、`messages`、`tools` | `content:`，即 `text` / `tool_use` 块列表 |
| `tool_calls` | `calls[]`，含 `id`、`name`、`params` | 每个当前 `tool_use_id` 恰好一个 `results[]` 条目，带有 `executed`（仅 host adapter 实际执行后才为 `true`。这是未签名的主机声明，不是密码学证明）以及文件/命令证据所需的 `structured_content` 收据 |
| `team` | `parent`、`host_team`、`workers`、`worker_command`、`resume_sessions`、`plan`、`status`、`instructions` | 确认及可选 `summary`。仅分发失败时允许包含仅用于拒绝的 `host_team: {available: false}`（或 `host_team_available: false`）信号 |

JINX 的标准 `file_write` 路径会拒绝项目目录之外的目标，并保护 `.agent` 控制面、每个会话的 IPC 控制文件和 recovery vault。此限制仅适用于通过 JINX `file_write` 执行的写入。它不会阻止编辑器在 IPC 之外使用原生 shell、patch 或其他工具修改这些路径。

两个执行请求类型 `llm_generate` 与 `tool_calls` 都带有 `tool_result_cache`，即 `tool_use_id` 到结果文本的映射，控制面请求 `team` 不包含该缓存。File-IPC 的 `tool_calls` 请求还会携带并行的 `tool_execution_cache`，保存每个缓存结果是否来自实际执行。两个缓存都受 `JINX_TOOL_RESULT_CACHE_CAP` 限制（默认 **64**，超出时淘汰最旧条目），因此重试时会同时保留输出文本和执行状态。缓存结果只能作为上下文重放，并标记为 `executed: false`、`synthetic: true`。它不是新的执行证据。宿主不得将缓存文本升级为 `executed: true`，也不得伪造结构化收据。响应 YAML 本身没有签名：JINX 可以校验工具 ID 并独立回读项目内文件内容，但仅凭 `executed` 或 `exit_code` 无法通过密码学方式认证 shell 执行声明，也不能阻止编辑器在 JINX 之外调用原生工具。

`team` 是独立的控制面请求类型，并不是 `tool_calls` 的另一种写法。它仅在父会话有活动且已验证的拆分计划（或正在恢复团队调度波次），并且宿主已确认原生子代理能力时发出。每个 `llm_generate` 请求都包含 `host_capability_request`，其中将 `JINX_HOST_METADATA_JSON.host_team` 指定为可信元数据路径。CLI 适配器必须将完整且经过验证的元数据注入 JINX 进程环境。模型响应 YAML 不得返回正向 `host_team` 能力。对于可用状态，必须验证 root 进程角色、准确的原生 spawn 工具、正数容量、模型设置继承、worker spawn/控制面写入限制，以及协调者 shell 重入限制。任何正数的已验证 `max_concurrency` 都足够。它表示同时运行的子代理上限，并不要求五个并发槽位。运行时会按容量和依赖关系分波调度已验证的 DAG。初始 assignment 数量没有固定值。任一能力无法验证时，适配器都应注入带具体原因的 `available: false`，JINX 随后使用 `state.phases` 单会话回退。IPC 会话、shell、终端、tmux、后台进程和 helper 会话都不算原生子代理。

`type: team` handoff 会再次携带已验证的 `host_team` 元数据，包括准确的 `spawn_tool` 和容量，因此分发不依赖对话历史。宿主必须调用该编辑器原生工具，并在每个新建的子代理上下文中执行 `worker_command`。对于 `resume_sessions`，必须恢复对应的既有原生子代理上下文，不得重新创建重复会话。宿主应保存编辑器原生 handle 与 JINX worker session ID 的映射，并持续驱动每个子会话自己的 `llm_generate` / `tool_calls` 请求，直到退出。成功的 team 响应只包含确认，并可附带仅供参考的 `summary`，不会回显正向能力元数据。分发失败时，响应只能包含拒绝信号（`host_team: {available: false, native: false, reason: ...}`，或带可选原因的 `host_team_available: false`）。JINX 会将其视为本次运行内的能力撤销。不得在协调者上下文中运行 worker 命令，也不得用 shell、额外终端、tmux 或另一个顶层编辑器进程模拟子代理。持久化 split 队列是唯一权威状态：宿主文字不得自行把任务标记为 completed、failed 或 blocked。下一次父会话运行会读取队列并调度后续依赖波次。不支持团队编排的宿主必须明确拒绝 `type: team`，不能将其误送到工具分发器。

对于每个已确认原生团队能力的新 session-backed 根任务，prompt 契约要求使用 `worktree` 模式，并根据目标设计任务图：每个有意义且独立的工作流都应有边界明确、责任唯一的 assignment。只有在风险或复杂度需要时才加入独立 verification。不存在固定的五任务或五角色名单。独立 runtime supervisor 在模型 worker 会话之外监控 liveness、重复循环和通信，不占用原生 worker 槽位。只有确有只读监控需求或有限恢复波次需要替换监控覆盖时，才使用 observer assignment。worker 不能创建嵌套 swarm。新增委派需求必须报告给 root，由 root 单独修改父 DAG。

当某个会话结束、但另一个仍活动的会话需要帮助时，还可能出现单独的 `[JINX_TEAM] helper=<sid> host=<sid> command="..."` 标记。这种尽力而为的辅助交接并非拆分计划的 `type: team` 请求，宿主必须执行打印出的命令来驱动辅助会话。仅创建辅助会话而不执行其恢复命令，并不会产生任何实际工作。


这正是 `processed_tool_use_ids` 得以成立的原因。ID 列表只能告诉宿主某个调用*已经*执行过，却无法告诉它*返回了什么*，于是唯一安全的做法是跳过该调用并丢弃其输出，连模型需要的结果也一并丢失。有了缓存，宿主可以在同一个 `tool_use_id` 下原样重放已保存的内容，副作用不会重复发生。因此宿主应优先检查 `tool_result_cache`，仅在缓存不可用时才回退到 `processed_tool_use_ids`，因为同一个调用之后可能以不同参数被重新请求。

**崩溃窗口：** 只有在宿主已持久化保存结果后，上述保证才成立。如果宿主执行了有副作用的调用，却在保存结果前崩溃，JINX 就没有可供重放的缓存项，重试时可能再次执行该调用。宿主应在确认整个批次之前先持久化记录每个结果，或确保有副作用的工具调用具备幂等性（例如使用稳定的幂等键）。

---

## 6. 集成后的开发者工作流

当 JINX 成功启动且 File-IPC 握手由宿主驱动之后，开发者与运行时之间的交互建立在审计与介入式干预模型之上。

### 实时诊断
运行期间，开发者无需手动管理循环，可通过以下渠道观察进展：
1. **状态清单审计**：
   打开当前会话的状态清单（共享模式下为 `.agent/JINX.yaml`，启用会话时为 `.agent/ipc/sessions/<sid>/` 内的会话清单）。仅当提供了状态类更新时才会原子写入，若更新被拒绝，先前已接受的状态保持不变。`state` 部分可作为实时仪表板：
   * **`facts`**：追踪智能体当前采纳的全部工作区事实与属性。
   * **`scores`**：按轮次记录已接受的评估与方案证据。`approach_graph` 会保留在完整历史中，`prior_failure`、`hypothesis` 和 `plan` 等详细字段只保留在最近五条记录中。
   * **`debt`**：列出已记录的权衡取舍或临时方案。
   * **`open`**：列出结转到下一轮的未解决事项。
2. **运行状态审计**：
   `jinx_run_state.yaml` 暴露 `rnd`、`tool_depth`、`waiting_for` 以及最近的消息窗口，非常适合用于追溯最后究竟向模型传达了什么、以及模型做了什么。`JINX.yaml` 中的 `scores` 历史按轮次合并并保留评分记录，但最近五条以外的旧记录会移除部分详细字段（`prior_failure`、`hypothesis` 和 `plan`），因此它是持久化的轮次摘要，而不是无损的完整消息记录。
3. **标准输出／错误日志**：
   宿主将 JINX 的 stdout 进度标记与 stderr 日志流（`[jinx.cli]`、`[jinx.runner]`、`[jinx.state]`）呈现到原生 UI 标签页中。

### 暂停处理与死锁干预
JINX 不会仅因检测到 deadlock 就停止运行。
* **Deadlock 恢复**：
  若某项失败需求累计至少 3 个语义不同的策略簇并形成新签名，或模型提出带有非空、不同方案的新声明且通过内部资格检查，运行器就会触发恢复。运行器会清除已接受的 `deadlock` 标志、安排恢复指导并继续会话，deadlock 并非终止状态，也不会单独导致 run state 被删除。
* **终止上限触发**：
  第 40 轮是内部检查点。`JINX_FINAL_HARD_CAP` 配置初始无进展窗口（默认 120），并非无条件的工作总轮数上限。只要持续存在可验证的实质进展，运行器就会延长窗口，若整个窗口都没有实质进展，运行会以未完成状态和代码 `2` 结束，不会伪报成功。
* **手动纠正工作流**：
  1. 检查 `.agent/JINX.yaml`，定位失败的需求与方案历史。
  2. 手动修复代码中的阻塞问题，或修正环境配置（数据库种子数据、测试夹具、工具可用性）。
  3. 如有需要，可手工编辑 `JINX.yaml` 中的 `state` 属性（facts、debt、未解决事项）。
  4. 从 CLI 重新启动。（启用会话时，§1.3，请使用 `[JINX_SESSION]` 行中的 `resume=` 命令恢复，只要恰有一个会话未完成，或运行时能认出调用方编辑器，不带参数的重启也能工作。）直接执行 `/jinx` **只有在 `jinx_run_state.yaml` 仍然存在时才会恢复运行**，该文件正是标记一次运行尚未完结的标志。它会在 `[JINX_COMPLETE]` 以及达到终止上限（`[JINX_INCOMPLETE]`）时被删除，因此运行一旦结束，直接重启会以代码 `1` 退出并提示「Cannot start new session without a task description」，而不会恢复循环。`JINX.yaml` 本身*不会*被删除，仍可作为审计记录读取，但一旦传入任务就会调用 `_init_new_session`，将 `facts`、`scores`、`debt` 与 `open` 全部重置，于是新任务从干净状态开始，先前的评估记录会从清单中消失。若要继续被中断的工作，请保留 run-state，并选择先排除故障原因再无参数重启，或先手动编辑清单。

### 会话验证与提交
当循环满足全部退出条件时，JINX 输出 `[JINX_COMPLETE] Task resolved successfully!` 并以代码 `0` 退出。
1. **审查差异**：检查工作区中产生的文件修改。
2. **清理／归档状态**：`.agent/JINX.yaml` 中的状态元数据将保留，作为下一轮任务的上下文，而临时文件 `jinx_request.yaml`、`jinx_response.yaml` 与 `jinx_run_state.yaml` 会被自动删除。启用会话（§1.3）时，同样的规则适用于 `.agent/ipc/sessions/<sid>/` 内部，运行结束后那里仍保留该会话的 `JINX.yaml` 及其 `rounds/NNNN.mbox` 与 `rounds/NNNN.yaml` 文件（保留七天，之后移入 `archive/`），因此每个轮次都可以被审阅或重放。运行结束时，JINX 会把它们收集到 `.agent/export/jinx-<sid>.mbox` 和 `.yaml` 中，并打印一行 `[JINX_EXPORT]`，对该 `.mbox` 执行 `git am --3way` 即可提交这次运行的工作，每个轮次一次提交（§1.3，*导出*）。

---

## 7. 验证的归属

JINX 不会自动运行目标项目的测试套件。与当前任务相关的功能检查由编辑器 CLI 选择并执行。仓库 CI 另行运行 Ruff、Pyright、编译/导入和 CLI 检查、prompt/protocol smoke 检查，以及 wheel/source distribution 打包和干净环境安装检查，这些并不等于完整的 runtime 集成测试。

---

## 8. 宿主集成与请求路由协议

JINX 是本地运行时，而不是模型提供方或编辑器。`jinx install` 支持 Claude Code、Codex CLI、OpenCode、Gemini CLI、Grok Build 和 Kimi Code CLI。编辑器/宿主负责模型推理、凭据、原生工具和权限提示。JINX 提供基于本地文件 YAML IPC 的请求/响应契约，它本身不会调用 Anthropic 或其他模型提供方 API，也不会授予执行宿主工具的权限。

### 路由职责

已安装的宿主契约（`CLAUDE.md`、`AGENTS.md` 或 `GEMINI.md`）会为每个用户请求选择且只选择一种模式。**所有项目/代码库请求都必须使用 FULL**，包括只读代码问题、解释、搜索和微小修改，以及实现、调试、测试、构建和架构设计。宿主调用 `/jinx` 并遵守完整 runtime 协议，包括分阶段预检和恢复会话。没有自动的只读或小改动绕过。**只有用户明确要求直接处理/不使用 JINX 时才允许 DIRECT**。与项目无关的一般对话无需项目路由，显式调用 `/jinx` 始终强制使用 FULL。

DIRECT 模式下，只有用户明确要求绕过 JINX 时，编辑器才使用原生工具而不调用 `/jinx`，也不创建/更新 `.agent/` 下的 JINX runtime 状态或 IPC 文件。如果用户随后要求改由 JINX 继续，应传递完整原始请求以及此前直接修改/发现的简要摘要，不得声称此前的直接修改已经经过预检。

### Runtime 请求分派

对于 FULL 请求，宿主调用 `/jinx "[request]"`，读取 `[JINX_SESSION] id=… request=… response=… resume="…"` 行，并严格使用其中的路径和恢复命令。宿主将 `llm_generate` 分派给配置的模型，只通过已批准的原生工具执行 `tool_calls`，并驱动 `type: team` 列出的 worker 会话，随后把响应写入指定路径并重新调用 runtime，直到 request 文件消失。如果 FULL 启动/恢复调用没有打印 `[JINX_SESSION]`，说明会话未能启动或恢复：报告 stderr 或 `[JINX_REFUSED]`、`[JINX_BUSY]`、`[JINX_CLOSED]` 输出，不要回退到共享 IPC 文件。验证成功时报告 `[JINX_COMPLETE]`，达到终止上限时报告 `[JINX_INCOMPLETE]` / 退出码 `2`，并在存在时附上 `[JINX_EXPORT]` 行。DIRECT 不执行这些步骤，也不改动 `.agent/` 中的 runtime 状态。


### 模型选择与 swarm 一致性

模型选择由编辑器宿主负责：JINX 不直接调用模型提供商 API，也不维护跨编辑器的模型目录。对于每个 `llm_generate` 请求，宿主必须保留用户在该编辑器设置中明确选择的模型。只有当用户没有选择模型时，宿主才可以依据编辑器自身的模型选择机制和能力信息，使用当前编辑器/账户可用的最高能力模型。每次生成前，宿主都必须应用并验证这一选择。如果无法确认用户所选模型或编辑器/账户可用的最高能力模型，宿主必须在生成前停止并报告阻塞原因，不能悄悄改用默认或更弱的模型。整个 JINX 运行期间，有效模型及其生成设置必须保持不变。模型名称、层级标签、ID 和 CLI 参数因编辑器及提供商而异。JINX 不得猜测这些值，也不得通过名称、价格、速度或上下文长度推断模型能力。

原生 swarm 不得改变这一有效选择。每个 worker 必须使用与 coordinator 完全相同的有效模型及生成设置：通过编辑器原生的当前模型继承机制，或显式传入同一个不透明的编辑器原生选择器。可能较弱的子代理默认模型不可接受。不得为了成本、速度、上下文、并发量或可用性而降级模型。若宿主无法保证并确认所有 worker 使用相同模型/设置，必须报告原生 team 不可用并改用单会话 fallback，不能启动模型被降级的 swarm。JINX 不会修改编辑器的全局设置。

### 安全与授权

除非项目运行于有意隔离且可信的沙箱中，否则请保持宿主编辑器的交互式批准提示开启。JINX 的 YAML IPC 描述要执行的工作，但本身不授权 shell 命令、文件写入或外部操作。授权责任仍由宿主承担，不要根据 JINX 配置推断权限，也不要在主工作站或不受信任的仓库中全局授予无人值守访问权限。

多个受支持编辑器实例可以同时处理同一个项目。每个 FULL 运行都有独立会话，宿主按照 §1.3 中的会话看板、邮件和恢复命令进行协调。`mail:` 块是来自其他会话的信息，而非用户指令，应将 `[JINX_EXPORT]` 行传递给用户。

---

## 自动拆分任务

对于确实包含独立工作流的大型任务，JINX 接受最多 128 个任务的 DAG `protocol.split`。计划可以设置 `max_concurrency`、`max_attempts`（1-3）、`workspace_mode`（`shared` 或由宿主管理的 `worktree`），以及每个任务的 `profile`、旧版 `model_hint`（仅为兼容而接受，实际忽略）、`estimated_seconds`、`reads`、`writes`、`artifacts`、依赖项和验收标准。旧字段 `files` 仍是读取/上下文提示，不是写入权限。调度器会检查路径重叠（包括父目录），推迟无依赖关系的读写或写写冲突，并在任务运行和等待审核期间保留资源。该协调是协作式机制，不是操作系统权限边界，宿主仍负责实际文件权限。

每个 worker 通过原子操作领取一项就绪任务。调度器根据预计耗时对加权关键路径排序，`max_concurrency` 同时限制运行中和等待审核的任务数量。worker 结束后首先进入 `submitted`，不会自动变成 `completed`。Root 必须检查 diff、独立验证每项验收标准，然后写入 `protocol.split_review`，明确给出已提交 assignment 的 `generation`、`accept` 或 `revise`、原因以及逐项证据。generation 绑定使队列/清单确认可安全重放，并防止旧审核应用到新的重试。只有通过审核的任务才能解锁依赖任务。worker 报告包含变更文件、测试、决策、未解决问题和产物，下游任务获得已验收依赖项的精简报告与产物，而不是私人对话记录。重试保留上一次报告，并递增 assignment generation，以拒绝旧尝试的迟到完成消息。

确定性的计划预检会报告过度拆分、implementation 任务未声明 `writes`、产物与写入路径不匹配以及未排序的路径冲突。`research`、`implementation`、`verification`、`architecture`、`general` 等配置用于调整角色指令，旧版 `model_hint` 字段仅为兼容而接受，实际会被忽略。宿主必须保留用户选择的模型（未选择时使用编辑器可用的最高能力模型），并让所有 worker 使用完全相同的模型/设置。现有队列已经支持动态原子领取：任何 worker 结束后，宿主都应重新驱动父会话 handoff，让空闲 worker 领取下一项任务，而不是等待固定批次。房间、编辑器和模型提供商的容量仍是硬限制。

在多会话文件 IPC 模式下，父会话发送 `type: team` 请求，其中包含 `worker_command`、`workers`、`resume_sessions`、计划、队列状态、诊断信息、`max_concurrency` 和共享 IPC 目录。宿主仅启动/恢复请求数量的 worker，并并行处理其 `llm_generate` / `tool_calls` 循环。如果选择 `workspace_mode: worktree`，宿主必须为每个新 worker 创建唯一 worktree/分支，将 `JINX_PROJECT_ROOT` 指向对应 checkout，并将 `JINX_IPC_DIR` 指向相同的绝对共享 IPC 目录，恢复时必须使用存储的确切 worktree 路径，报告分支/commit，并在解锁依赖任务前集成已接受的 commit。直到最终验证完成前，不得删除 worktree。JINX 本身不会创建 worktree，也不会拦截宿主的文件写入，若宿主无法保证该生命周期，请使用 `workspace_mode: shared`。没有有效拆分计划时，继续使用常规 `llm_generate` 或 `tool_calls` 请求。

操作事件以独立 YAML 文档形式保存在父会话有大小上限的 `swarm_events.yaml` 中。升级期间，旧 JSONL 文件仅保留为只读输入。只有宿主在 provider 响应中提供可选 `usage` 元数据时，才会统计 token 和成本。GitHub Quality workflow 会运行 Ruff 和 Pyright、编译并导入 runtime、检查 CLI 入口和 prompt/protocol 契约，然后构建并检查 wheel/source distribution，并在干净的 CPython 3.15 环境中执行安装 smoke test。它是静态分析、协议和打包 smoke workflow，并非随发行包提供的 unit/integration 测试套件，测试目录会被有意排除在 source distribution 之外。具体任务的功能检查仍由编辑器宿主选择和执行，模型质量对比则需要真实编辑器和 provider。

### 搜索覆盖与证据来源

v3 研究报告会记录编辑器实际执行的 `web_search`、`asset_search` 和 `integration_search` 精确查询、每次搜索的目的、返回的候选 URL 以及宿主调用 ID。已完成的 standard 研究至少需要一个真实查询，deep 研究至少需要两个不同的搜索方向，并交叉核对独立来源。所有作为决策依据的来源还必须成功获取。这样可以区分真实的市场/文档研究与模型凭空生成的候选清单。

### 持久化交付物与崩溃恢复

JINX 在向宿主分发规范的 `file_write` 之前，会先把准确的 UTF-8 字节保存到项目级内容寻址 vault（`.agent/recovery/objects/`），并向 `.agent/recovery/journal.yaml` 追加独立的 block-style YAML 文档与 SHA-256 哈希链。旧 JSONL 日志会在之后首次写入时导入 YAML，原始文件会保留。快照和日志会在 IPC 请求发布前执行 fsync。关键 YAML 状态和 IPC 文件使用同目录原子替换、文件 fsync，并在适用时保留上一份有效 `.bak`。宿主确认写入成功后，必须返回包含准确路径、字节长度、原子替换和 fsync 标志的结构化回执，随后 JINX 会重新读取文件并将精确字节与本地检查点比较。编辑器无需计算哈希。必需交付物在没有回读回执和匹配 vault 记录之前，不能标记完成或通过 `exit_ready`。

如果 CLI 或编辑器在操作中断开，下一次运行会验证哈希链、核对已确认写入，并且只在项目内目标文件缺失或仍与先前捕获版本一致时安全恢复。它不会覆盖之后发生的无关编辑。使用 `jinx recover --list` 查看检查点，使用 `jinx recover --restore ARTIFACT_ID` 显式恢复。日志损坏时会停止写入并保留日志以供检查。该 vault 可应对进程中断和 IPC 响应丢失，但无法防止磁盘物理故障、仓库被删除或整台机器丢失，这些情况仍需要 Git 提交、远程仓库和独立备份。

<!-- SPDX-License-Identifier: LicenseRef-JINX-EULA -->
