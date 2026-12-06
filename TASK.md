# Goal：部署 FlashWorld 并构建独立的 Image-to-3D 后端 API 服务

请进入 Goal 模式，以实际部署、工程实现、测试验证和代码交付为目标，持续推进任务，直到满足本文末尾定义的验收标准，而不是仅提供方案或安装建议。

## 1. 项目背景与最终目标

这是图像处理课程大作业项目，暂定主题为「穿越画境」，目标是将中国传统山水画转换为写实风景图，再生成可以在 Web 端交互浏览的三维场景。

整体系统包含两个核心阶段：

- Stage 1：Traditional Chinese Painting → Photorealistic Landscape Image。
- Stage 2：Photorealistic Landscape Image → Generative 3D Scene / 3D Gaussian Splatting。

本次任务只负责 Stage 2。

需要在当前远程 RTX PRO 6000 主机上部署 FlashWorld，基于预训练模型实现从单张真实风景图到三维 Gaussian 场景的生成，并将模型推理封装为独立的 HTTP API 服务，最终通过 Cloudflare Tunnel 向其他组员提供远程调用能力。

本次不开发项目前端，也不实现山水画写实化算法。

最终交付的后端应能够独立运行、独立测试、独立部署，并方便后续协作者继续开发。

## 2. 工作目录与 Git 仓库

指定工作目录：

`/home/3dsm/Desktop/JSWprobe/image_processing_final_project`

该目录目前为空。所有本项目自主开发的代码、配置模板、测试脚本和文档应放在该目录内。

我已经创建了公开 GitHub 仓库：

https://github.com/jsw24000/image_processing_final_project.git

请先检查目标目录、Git 仓库状态和远程仓库状态，再完成初始化及 remote 配置。

最终代码直接提交并 push 到该仓库的 main 分支。

注意：

- 目标目录位于 JSWprobe 目录下，需要确认父目录是否已经属于其他 Git 仓库。
- 必须将本项目作为独立 Git 仓库管理。
- 不得修改父级 JSWprobe 仓库的代码、Git 配置或历史记录。
- 如果远程仓库已经存在初始化提交，应正常保留并合并，不允许强制覆盖历史。
- 不允许使用 force push。
- 不得将模型权重、大型生成资产、环境目录、缓存文件、API Key、SSH 信息或其他敏感信息提交到公开仓库。
- 若 GitHub 认证或 push 权限存在问题，向我提供具体的解决指令。

## 3. 主机环境与安全边界

当前主机预计使用单张 NVIDIA RTX PRO 6000 GPU，请以实际检测结果为准。

首先检查：

- GPU 型号、显存容量及现有 GPU 进程。
- NVIDIA Driver 版本。
- CUDA Toolkit、nvcc 及 GPU Compute Capability。
- 操作系统及 Python、Conda、Git 等工具状态。
- CPU、内存和磁盘空间。
- `/data` 的实际挂载状态、容量和当前用户写入权限。
- GitHub、Hugging Face、必要软件源的网络可达性。
- 当前目录及上级目录已有的 AGENTS.md 等协作约定。

不要假设所有显存均可使用。如果 GPU 上已有其他用户或已有科研计算任务，应先识别相关进程和资源占用。

禁止自行终止其他用户的进程、现有科研任务、桌面服务、ToDesk、Xorg 等进程。

请使用独立的 Python/Conda 环境，不要污染 base 环境或其他已有科研环境。

不修改系统级 CUDA、显卡驱动、全局代理配置或防火墙，除非确实必要且得到我的明确授权。

普通项目内的代码修改、环境创建、依赖安装、模型下载、测试和 Git 提交可以自主完成。

涉及 sudo、修改系统权限、修改已有数据目录权限或其他高影响操作时，先向我说明原因，并提供需要我手动执行的精确命令。

## 4. 数据盘与存储规划

模型权重、Hugging Face 缓存、运行时资产、测试生成结果等大体积文件应优先存放在挂载的 `/data` 数据盘。

建议使用类似以下的独立目录结构，实际路径可根据主机现状合理调整：

```
/data/3dsm/image_processing_final_project/
├── models/
├── cache/
│   ├── huggingface/
│   ├── torch/
│   └── pip/
├── jobs/
├── assets/
└── logs/
```

如果 `/data` 不允许当前用户直接创建目录，不要自行对整个 `/data` 执行 chmod 或 chown。

应向我提供最小权限修改方案，例如在确认用户及路径正确后，由管理员创建本项目专属目录并赋予当前用户权限。

尽可能通过环境变量、配置文件和可配置路径管理存储位置，而不是在业务代码中硬编码机器专属绝对路径。

配置适当的 HF_HOME、TORCH_HOME 等缓存路径，避免模型权重被意外下载至系统盘。

所有需要保留的模型权重均应能够被后续服务重复使用，避免重复下载。

## 5. Phase 1：FlashWorld 官方模型部署

官方代码仓库：

https://github.com/imlixinyang/FlashWorld

请先阅读官方 README、requirements.txt、app.py、cli.py、examples 目录和相关核心推理代码，理解其真实运行机制。

不要仅根据第三方教程或预设版本进行安装。

具体任务：

1. 获取 FlashWorld 官方源码，记录实际使用的 Git commit SHA。
2. 检查官方预训练权重来源、下载方式及许可协议。
3. 创建独立的 Python/Conda 环境。
4. 根据实际 GPU 架构选择兼容的 PyTorch、CUDA 和相关依赖版本。
5. 安装 FlashWorld 必需依赖，包括其指定版本的 gsplat、diffusers、SPZ 等组件。
6. 下载并缓存全部必需的预训练权重。
7. 完成 GPU 推理及 Gaussian 渲染相关 CUDA 算子的兼容性验证。
8. 运行官方示例，实现完整的单图三维场景生成。
9. 验证 Gaussian PLY、SPZ 及可选预览视频的导出能力。

如果实际 GPU 为 RTX PRO 6000 Blackwell，应重点检查 sm_120 支持以及 CUDA 扩展编译兼容性。

在显存充足的情况下，优先测试官方默认推理模式。如果出现 OOM，再依据官方支持的配置逐步测试 CPU Offload 等方案。

不要为了安装可选的性能优化组件而阻塞基本部署。

模型源码建议作为独立的第三方依赖管理，例如固定 commit 的 Git submodule 或可复现的下载脚本。不要无必要地将整个上游仓库复制到本项目 Git 历史中。

如果确实需要修改上游代码以适配当前 GPU 或后端服务，应尽量通过 Adapter、兼容层或者独立 patch 实现，并记录修改原因。

完成本阶段后，应能够明确回答：

- FlashWorld 是否已经在本机实际运行成功？
- 实际使用的软件环境和模型版本是什么？
- 模型权重存放在哪里？
- 如何从单张图像生成 Gaussian 场景？
- 生成资产保存在哪里？
- 实际推理耗时及峰值显存是多少？

## 6. Phase 2：真实场景生成测试

不能仅以依赖安装成功或 Python import 成功作为模型部署成功的依据。

需要实际运行生成式推理，至少完成：

- 一个官方单图生成示例。
- 至少一个真实自然风景场景，例如包含山体、湖面、树木或建筑的图像。

如果当前没有我提供的专用风景测试图，可以选用具有明确使用权限的公开测试图片或合适的官方示例，并记录来源。

针对测试场景：

1. 导出 Gaussian PLY。
2. 导出 SPZ。
3. 尽可能生成新视角预览视频或多张渲染图。
4. 检查生成文件是否真实存在且非空。
5. 使用合适的读取器或渲染器验证文件能够解析，不要仅依靠文件扩展名判断成功。
6. 记录 Gaussian 数量、资产大小、生成耗时、峰值显存及实际使用的生成参数。
7. 检查不同相机视角下是否存在明显空洞、几何破碎和漂浮点。

尤其关注 FlashWorld 对山水场景的适用性，包括原视角保真度、横向平移、向前推进和适度环绕观察的表现。

不要求本阶段解决模型本身的所有几何问题，也不要求修改网络结构或重新训练模型，但需要如实记录生成质量及探索范围。

如果模型支持相机轨迹配置，请理解其输入格式，至少测试一种适合风景浏览的有效生成轨迹，并记录参数设置。

## 7. Phase 3：规范化后端工程架构

在成功运行官方模型的基础上，构建可长期维护的项目代码结构。

核心原则：

- 前后端完全分离。
- API 层与业务逻辑层分离。
- 模型推理与 HTTP 服务分离。
- 业务代码与第三方模型实现分离。
- 路径和运行参数统一配置。
- 生成任务与资产管理模块化。
- 避免过度工程化，优先构建清晰、可靠的最小可用系统。

参考目录结构如下，可根据实际情况合理调整：

```
image_processing_final_project/
├── AGENTS.md
├── README.md
├── .gitignore
├── .env.example
├── pyproject.toml
├── configs/
│   └── default.yaml
├── backend/
│   ├── __init__.py
│   ├── app.py
│   ├── api/
│   │   ├── routes.py
│   │   └── schemas.py
│   ├── core/
│   │   ├── config.py
│   │   └── logging.py
│   ├── services/
│   │   ├── world_generation/
│   │   │   ├── base.py
│   │   │   └── flashworld.py
│   │   ├── image_translation/
│   │   │   └── README.md
│   │   ├── job_manager.py
│   │   └── asset_manager.py
│   └── pipelines/
│       └── image_to_3d.py
├── third_party/
├── scripts/
│   ├── setup_env.sh
│   ├── download_models.sh
│   ├── smoke_test.py
│   ├── start_api.sh
│   ├── start_tunnel.sh
│   └── test_api.py
├── tests/
└── docs/
    ├── ARCHITECTURE.md
    ├── DEPLOYMENT.md
    ├── API.md
    └── VALIDATION_REPORT.md
```

目录结构只是参考，不需要机械地创建大量没有实际作用的文件。

需要特别为后续山水画写实化模块保留两种接入方式。

### 接入方式 A：独立写实化 API

其他组员将写实化模型部署为另一个服务。

前端先调用写实化服务获得真实风景图，再将真实风景图传入本项目的三维生成 API。

这种情况下，本项目只负责：

Photorealistic Image → 3D Scene。

### 接入方式 B：写实化模块集成到本项目

其他组员也可能直接在本项目中实现写实化模块，形成统一的端到端 Pipeline：

Traditional Painting → Image Translation → 3D Scene。

因此需要为未来的 Image Translation Service 以及 Pipeline Orchestration 保留明确的模块边界和扩展接口。

本次不要实现任何实际的写实化算法，不需要提供伪造的写实化结果，也不要提前依赖另一个尚未完成的服务。

当前默认工作模式始终为：

输入已经写实化的单张真实风景图，直接执行 FlashWorld 三维推理。

未来集成写实化模块时，不应该破坏已经实现的 Image-to-3D API。

## 8. Phase 4：FlashWorld 推理 Adapter

实现一个独立、可复用的 FlashWorld 推理封装。

根据官方源码决定是直接复用 Python 推理对象，还是使用可靠的 subprocess 调用官方 CLI。

建议优先实现可长期复用的 Python 推理接口，在条件允许时复用已加载的模型权重。

如果直接集成官方 Python 推理接口存在明显兼容性问题，可以先采用稳定的 CLI Adapter，并明确记录模型重复加载等性能开销。

建议统一模型接口包含以下能力：

- load：加载模型。
- generate：接收图像和生成配置，生成三维场景。
- export：导出三维资产。
- unload：在必要时释放模型资源。

推理输入至少包括：

- image_path。
- output_dir。
- seed。
- 可选的 prompt。
- 可选的生成配置或相机轨迹预设。

注意：必须先核对 FlashWorld 实际支持的参数和输入 JSON 格式，不能凭空假设官方存在某个 generate 接口或参数。

生成结果应包含：

- Gaussian PLY 路径。
- SPZ 路径。
- 可选预览图或视频路径。
- 实际使用的模型名称、版本、随机种子和推理参数。
- 推理耗时。
- 可获取的场景元数据。

如果能够可靠获得初始相机位姿、相机内参、场景坐标系及朝上方向、推荐观察轨迹等信息，应一并保存。

这些元数据对于未来前端实现从原始山水图进入三维场景非常有价值。

不能获得的数据不要伪造，应明确标记为 unavailable 或 null。

## 9. Phase 5：FastAPI HTTP 服务

使用 FastAPI 构建独立的后端 HTTP 服务。

服务应采用异步任务协议：HTTP 请求提交任务后立即返回 job_id，GPU Worker 在后台执行实际推理。

考虑到当前只有单张 GPU：

- 同一时间默认只运行一个 GPU 推理任务。
- 支持有上限的任务队列。
- 不允许多个 Uvicorn Worker 重复加载大型模型。
- 对任务状态进行可靠管理。
- 模型加载、推理和导出过程不能阻塞健康检查及任务状态查询接口。
- 对异常和 OOM 提供明确的错误状态，并尽可能恢复后续任务的执行能力。

建议使用 SQLite 或其他简单的持久化机制管理任务状态，避免服务重启后所有任务信息丢失。

不要求引入 Redis、Celery、Kubernetes 等复杂基础设施。

### API 1：健康检查

GET `/api/health`

用于检查 HTTP 服务是否正常运行，并尽可能返回：

- 服务状态。
- 模型是否就绪。
- GPU Worker 状态。
- 队列状态。

区分 HTTP 服务在线与模型已经可以正常推理，不要混为一谈。

公网健康检查避免暴露不必要的服务器详细信息。

### API 2：提交三维生成任务

POST `/api/generate`

使用 multipart/form-data 接收：

- image：JPEG 或 PNG 格式的写实风景图，必填。
- prompt：可选。
- seed：可选。

如有必要，可扩展为生成参数预设，但不要暴露官方模型未实现的参数。

成功提交后返回 HTTP 202，例如：

```json
{
  "job_id": "xxxxxxxx",
  "status": "queued"
}
```

每个任务使用独立目录保存输入和输出，避免任务之间相互覆盖。

### API 3：查询任务状态

GET `/api/jobs/{job_id}`

统一支持以下状态：

- queued
- running
- completed
- failed

对于 running 状态，可附带真实的阶段信息。

不要伪造精确的百分比进度。如果 FlashWorld 无法提供准确进度，使用阶段名称即可。

任务成功后，例如返回：

```json
{
  "job_id": "xxxxxxxx",
  "status": "completed",
  "model": "flashworld",
  "assets": {
    "spz": "/api/assets/xxxxxxxx/scene.spz",
    "ply": "/api/assets/xxxxxxxx/scene.ply",
    "metadata": "/api/assets/xxxxxxxx/metadata.json"
  }
}
```

如果存在预览视频，也可返回对应路径。

任务失败时应返回适合调用方阅读的错误信息，详细 traceback 写入服务器日志，不要直接向公网调用者暴露内部路径、密钥或其他敏感内容。

### API 4：下载三维资产

GET `/api/assets/{job_id}/{filename}`

提供实际生成的 SPZ、Gaussian PLY 和相关元数据下载。

要求：

- 支持较大文件的流式传输。
- 使用合理的 Content-Type。
- 仅允许访问指定任务目录中的合法资产。
- 防止路径遍历及访问任意服务器文件。
- 返回给调用方的资产地址能够通过实际 API Base URL 正确访问。
- 不要返回仅在 GPU 主机本地有效的绝对文件路径。

SPZ 作为未来 Web Demo 的优先加载格式，PLY 用于研究、编辑和备份。

### API 5：自动接口文档

保留 FastAPI 自动生成的 `/docs` 和 `/openapi.json`，并为所有重要接口补充清晰的字段说明。

同时撰写独立的 `docs/API.md`，使其他组员不需要阅读实现代码即可进行调用。

## 10. Phase 6：安全性与工程质量

由于目标是通过 Cloudflare Tunnel 向外部提供服务，必须注意基本安全措施。

至少实现：

- API Key 或等价的服务端身份认证。
- API Key 通过环境变量或本地非公开配置管理。
- 上传文件大小限制。
- 实际图片内容、尺寸和格式校验。
- 任务队列容量限制。
- 单 GPU 并发限制。
- 推理任务超时或可控的异常恢复机制。
- 安全的文件命名和资产下载机制。
- 可配置的 CORS 策略。
- 日志管理。
- 明确的 HTTP 错误码。
- 基本的磁盘占用管理策略。

不要将真实 API Key、Cloudflare 凭证、SSH 密钥、访问令牌或私有网络信息写入 GitHub 仓库。

`.env.example` 中只能提供占位符。

明确说明：长期有效的 API Key 不应被写入公开的浏览器前端代码。后续可由前端应用的服务端持有凭证，或者采用其他安全的临时授权方式。

实现必要的自动化测试，尽可能将 API 层测试与真实 GPU 推理测试分开。

可以使用 Mock Adapter 验证任务管理和 HTTP 协议，但 Mock 测试不能代替真实 FlashWorld 端到端推理测试。

## 11. Phase 7：本地 HTTP API 端到端测试

首先在远程 GPU 主机本地运行 FastAPI 服务。

建议默认绑定：

`127.0.0.1:8000`

使用 curl 或 Python requests 进行完整测试：

1. 健康检查。
2. 上传一张真实风景图。
3. 获取 job_id。
4. 查询任务状态。
5. 等待真实 FlashWorld 推理完成。
6. 获取 SPZ、PLY 及元数据的下载地址。
7. 通过 HTTP 下载生成资产。
8. 验证下载资产的完整性和可读取性。

另外测试：

- 非法图片输入。
- 错误的 API Key。
- 不存在的 job_id。
- 不合法的资产文件路径。
- 多个任务进入队列时的行为。
- 模型推理失败时的状态处理。
- 服务重启后已完成任务的状态及资产访问能力。

建议编写可重复执行的客户端测试脚本，例如：

`scripts/test_api.py`

使其能够接受 API Base URL、输入图片路径和 API Key 等参数，并自动完成提交、轮询、下载、验证全过程。

该脚本需要能够同时用于本机 API 测试和外部机器公网 API 测试。

## 12. Phase 8：Cloudflare Tunnel 部署与外部访问准备

在本地 API 完整测试成功后，再进行 Cloudflare Tunnel 配置。

参考官方文档：

https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/

检查当前主机是否已经安装 cloudflared，以及能否连接 Cloudflare 网络。

如未安装，优先使用官方可信发行渠道，在不破坏已有系统环境的前提下完成安装。

如果需要管理员权限，向我提供必要的手动安装命令。

优先使用 Quick Tunnel 进行课程项目开发和组员联调：

```
cloudflared tunnel --url http://127.0.0.1:8000
```

要求：

1. 在暴露公网接口之前，确保生成接口和资产下载接口已经配置身份认证、上传限制及队列限制。
2. 获取实际生成的 trycloudflare.com HTTPS URL。
3. 从远程主机测试该公网 URL 的健康检查。
4. 尽可能通过公网 URL 验证任务提交、状态查询和资产下载功能。
5. 使用 tmux 或其他合适的方式维持 API 服务和 cloudflared 进程。
6. 提供启动、停止、重启和查看日志的明确指令。
7. 不修改系统防火墙，不开放无必要的公网入站端口。
8. 检查 Cloudflare Tunnel 是否依赖我本地电脑提供的 SSH 反向代理或其他临时网络连接。如果存在依赖，必须明确告知我。
9. 不将实际临时 URL 和私密调用凭证写入公开 GitHub 仓库。

目前不要求配置付费服务、自有域名或正式 Named Tunnel。

Quick Tunnel 地址可能在重启后发生变化，因此不要将其硬编码到业务代码中。

如果公网连接成功，应将实际 URL 在当前 Codex 会话中反馈给我，并提供一组可在另一台机器上直接执行的测试命令。

外部独立机器的最终网络连通性测试由我手动完成。

你不需要为了等待我的外部测试而无限持续运行 Goal。

## 13. Phase 9：文档和协作者交接

必须认真撰写根目录下的 `AGENTS.md`。

该文档应当作为后续人类协作者及 Codex Agent 的项目级指导文件，包括：

- 项目背景及整体系统目标。
- 本项目当前实现的范围。
- Stage 1 与 Stage 2 的职责边界。
- 已有目录结构和各模块职责。
- FlashWorld 官方依赖的管理方式。
- 模型权重及大体积文件的存储约定。
- 环境配置方式。
- 如何运行真实模型推理。
- 如何启动 API 服务。
- 如何测试 API。
- 如何运行 Cloudflare Tunnel。
- GPU 使用和进程管理注意事项。
- 代码风格及配置管理原则。
- 测试及提交要求。
- 禁止提交的文件和敏感信息。
- 后续接入图像写实化模块的推荐方式。
- 当前已知问题和技术限制。

AGENTS.md 应当清晰、具体、可执行，不要堆砌空泛的工程原则，也不要重复记录容易变化的临时状态。

README.md 应重点面向人类协作者，至少包含：

- 项目简介。
- 系统架构。
- Quick Start。
- 环境安装。
- 权重下载。
- 模型推理。
- API 启动。
- 客户端调用示例。
- Cloudflare Tunnel 联调方式。
- 三维资产格式。
- 后续扩展方式。
- 第三方模型引用及许可协议。

尽可能提供可复现的安装脚本、环境版本记录和配置模板。

另外撰写 `docs/VALIDATION_REPORT.md`，记录本次部署实际执行的测试、结果、耗时、显存和未解决问题。

文档中应明确区分真实测试结果、官方报告数据和未来计划。

建议维护简洁的执行计划及进展记录，避免长任务执行期间因上下文压缩而丢失关键决策。

## 14. Phase 10：Git 交付

在完成部署、真实模型测试、API 测试及 Cloudflare Tunnel 验证后，进行 Git 提交。

提交前检查：

- git status。
- git diff。
- 所有新增文件。
- .gitignore 是否完整。
- 是否意外包含模型权重或大型生成资产。
- 是否意外包含 API Key、代理地址中的认证信息、SSH 凭证或其他敏感内容。
- 第三方代码及依赖许可是否正确保留。
- README 和 AGENTS.md 是否与实际代码行为一致。

建议采用有意义的阶段性 commit，保持提交历史清晰。

最终将代码 push 到：

https://github.com/jsw24000/image_processing_final_project.git

目标分支：

main。

push 后检查本地与远程提交状态，记录最终 commit SHA。

只提交代码、配置模板、必要的轻量测试资源和文档，不提交模型权重、缓存、运行时资产及私密配置。

## 15. Goal 完成标准

以下条件应全部满足，才能认为本次任务已经完成，并可以结束 Goal 模式：

- FlashWorld 已经在当前单 GPU 主机上完成实际部署。
- 已经真实运行至少一个官方示例及一个自然风景场景的生成推理。
- 已经成功导出并验证 Gaussian PLY 和 SPZ 文件。
- 模型权重及大体积运行文件按照约定存放在数据盘或经确认的合理位置。
- 已经形成独立且结构清晰的后端工程。
- 已经为未来集成或独立调用山水画写实化模块保留合理扩展边界。
- FastAPI 已经实现图像上传、生成任务提交、状态查询、资产下载等接口。
- 已经通过真实 FlashWorld 模型完成本地 HTTP API 端到端测试。
- 已经完成必要的安全措施和异常处理测试。
- 已经启动 Cloudflare Tunnel，获得公网 HTTPS URL，并尽可能从当前主机验证该 URL。
- 已经为我提供另一台机器上的完整公网 API 测试指令。
- 已经提供 AGENTS.md、README.md、部署文档、API 文档和验证报告。
- 自主开发的代码已经成功提交并 push 至指定 GitHub 仓库 main 分支。

最后输出一份清晰的交付报告，包含：

1. 实际完成的工作。
2. 当前项目目录结构。
3. 使用的 FlashWorld commit、权重及环境版本。
4. 模型权重与运行数据路径。
5. 真实推理测试结果、耗时、峰值显存和三维资产大小。
6. API 接口及调用示例。
7. 当前公网 API Base URL。
8. 外部机器测试命令。
9. 服务启动、停止、重启和日志查看命令。
10. GitHub 最终提交 SHA。
11. 尚未解决的问题和需要我手动处理的事项。

外部独立机器上的最终验证不属于本次 Codex Goal 必须亲自完成的操作。只要公网服务已经成功启动，并且已经准备好可执行的外部测试流程，就可以将任务标记为等待人工验收。

## 16. 执行方式

请先检查环境，然后建立可执行的阶段性计划，并直接开始实施。

遇到常规依赖问题、版本冲突、代码错误或测试失败时，优先自主排查、修复和重新验证。

不要只生成代码后就结束，不要用 Mock 推理冒充真实模型推理，不要将未经执行的测试描述为已通过。

对于必须由我提供权限、凭证、GPU 使用授权或外部网络协助的问题，提供具体证据、原因和精确操作命令。

如存在无法绕过的阻塞，应清楚区分已经完成的工作、未完成的验收项及解除阻塞所需的条件，不要错误宣告整个 Goal 已完成。

坚持代码简洁、模块边界清晰、命名准确、配置可复现、日志可追踪的原则。

本次不追求复杂的生产级基础设施，也不开展额外模型训练、前端开发或写实化算法研发。

以真实可运行、可验证、可协作的 FlashWorld 三维生成后端为唯一核心交付目标。
