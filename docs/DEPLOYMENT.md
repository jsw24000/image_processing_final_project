# 部署与运维

## Lyra 2.0 内部科研试用及独立实验

以 [迁移任务](LYRA2_MIGRATION.md)及 [Lyra 验证报告](LYRA2_VALIDATION_REPORT.md)为准。
本机真实 81/161 帧完整链路及独立目录的真实 HTTP E2E 已通过，但自由视角收益不足。
用户后续明确要求接入，并确认许可允许经现有入口进行团队内部科研远程测试。
本机服务现选择 Lyra，保留 FlashWorld 环境及回退；不是质量验收通过的声明。
下面先列独立安装/评测工具，服务切换见本节末尾。安装完成不能作为真实生成证据。

大文件通道通过私密 `LYRA2_DOWNLOAD_PROXY` 环境变量设置，值由实际网络环境提供，
不写入公开文档。它只影响当前进程，并同时覆盖大小写代理变量。先实查数据盘与 GPU。

本机近期容易死机，后续 Lyra 模型、导出与渲染入口默认只绑定 1 个逻辑 CPU，
库线程为 1，进程 nice=10，子进程继承；不修改其他进程或系统配置。不要并行运行
CPU 深度模型或压力测试。已完成的早期耗时没有该限制，不能混作同配置性能。

```bash
bash scripts/setup_lyra2.sh base
bash scripts/setup_lyra2.sh runtime
bash scripts/setup_lyra2.sh extensions
# 可选下载加速器，独立工具环境；不改变模型依赖。
bash scripts/setup_lyra2_download_tools.sh
source scripts/lyra2_env.sh
python scripts/download_lyra2_models.py
python scripts/download_lyra2_models.py --lock configs/lyra2-aux-model-lock.json
python scripts/download_lyra2_models.py --lock configs/lyra2-torchhub-lock.json
python scripts/check_lyra2_cuda.py --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/cuda.json"
```

锁文件若只更新了许可或说明，完整文件可用 `--verify-only` 重新校验并生成对应 manifest，
不必重复下载。该选项仍读取真实文件并核对大小和 SHA256。

组件检查和权重校验全部通过后，再确认队列为空、协调停止本项目 Worker，并执行
本地官方示例。81 帧完整链路已在本机运行通过；输出目录必须尚不存在：

```bash
python scripts/run_lyra2.py --official-example 1 --frames 81 \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/official-example-1-81-new"
```

评测入口顺序执行视频和重建，后者重新读取 PLY 渲染 GS 视频，再转为标准 SPZ v3。
它拒绝已有 GPU compute 进程，超时仅回收自己创建的进程组，不管理 API/tunnel。
两阶段日志、组件耗时、Torch 峰值、采样 NVML/CPU 峰值及输入校验存于实验目录。
`--stage reconstruction` 只能复用同一记录输入/seed/frame 的已完成 DMD 视频；
不得把原始 DMD 视频当成最终 GS 的渲染能力证据。

项目输入可以通过 `estimate_lyra2_depth.py --device cuda --image ... --output ...`
得到真实深度记录，再交给 `prepare_lyra2_inputs.py --depth-report ... --image ...
--trajectory landscape --output ...`。目录均须在数据盘 `assets/lyra2_validation` 下。
GPU 深度检查也需先协调空闲的原服务；`lyra2_evaluate.sh --estimate-depth ...` 与普通
评测共用队列/所有权检查及退出恢复。长任务建议在本项目独立 tmux 会话执行，实际
进度仍以进程、阶段日志和 evaluation.json 为准，不能只看会话名。

本组山水更接近 704×480；深度估计和输入准备均指定 `--resolution 480,704`，同一
源图及预处理必须匹配。需要复现已准备的单核 161 帧轨迹时，可在项目根目录执行：

```bash
source scripts/runtime_env.sh
tmux new-session -d -s painting-world-lyra2-eval -c "$PROJECT_ROOT" \
  bash scripts/lyra2_evaluate.sh \
  --inputs "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/prepared/realistic-orbit30-704-161" \
  --frames 161 \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/orbit30-704-161-new"
```

它要求原 API 已启动且空闲，核对所属会话和 GPU 进程后才暂停 API；视频、重建和
标准导出顺序执行，退出恢复原 API，不修改 ngrok。输出目录必须是新目录；不要为
确认日志或前端读取问题重复生成。查看日志和主动中止仅限这个明确创建的会话：

```bash
tail -f "$FLASHWORLD_DATA_ROOT/logs/lyra2-evaluation-console.log"
# 只结束上面日志查看：Ctrl-C；不会终止模型。
# 确认该会话属于本任务后，正常中断实验：
tmux send-keys -t painting-world-lyra2-eval C-c
```

若机器重启或实验异常退出，恢复方式如下；按 `.env` 中的模型选择恢复 API，
必须看到本地健康成功，再启动原 ngrok，避免启动竞态：

```bash
source scripts/runtime_env.sh
bash scripts/services.sh start api
curl --noproxy '*' --fail http://127.0.0.1:8000/api/health
# 上一步成功后执行：
bash scripts/services.sh start ngrok
```

实际本机安装与运行已经验证，未在本轮再次删除重建整个 prefix 或在外部新机器完成
一键安装验收。依赖快照、固定来源构建及详细限制见验证报告。
`--depth-scale` 表示手工名义尺度，不能宣称为模型估计或米制测量。
`render_lyra2_comparison.py` 已实际读取并渲染官方及三种写实场景，按各自渲染深度生成
匹配幅度的自由视角。导出会为 SPZ v3 的位置范围统一缩放场景及全部相机平移，
同时调整 Gaussian log-scale，保留 SH、opacity 与旋转。官方原始资产仍在
`reconstruction/`；导出的 `scene.ply`、`scene.spz` 必须使用同目录 `scene_cameras.npz`，
不能混用原始重建相机。已知变换见 `coordinate_system.json`，米制尺度仍为 null。

```bash
python scripts/render_lyra2_comparison.py --scene-dir /path/to/evaluation-case \
  --lyra-cameras /path/to/evaluation-case/scene_cameras.npz --width 832 --height 480 \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/native-render"
```

两模型对照可显式增加 `--horizontal-fov 70`，保存实际渲染相机。原生视角也核对参考
GS 视频；PLY/SPZ 的一致性不能证明重建几何正确。`compose_lyra2_evidence.py` 从真实
输出组成标注图，不运行模型。工具的完成状态与质量结论见验证报告。

上述命令是独立评测工具；API 集成另外经过真实 HTTP 验证，不能把评测命令当作服务。

### 服务端模型选择与回退

在私有 `.env` 设置以下内容（不要重复设置同一个变量），保持 mode 600：

```dotenv
WORLD_GENERATION_MODEL=lyra2_dmd
LYRA2_FRAMES=161
LYRA2_RESOLUTION=480,704
```

新部署默认仍是 `flashworld`。Lyra 需要上述独立环境、干净固定源码及三个匹配 manifest；
运行时完全离线。默认模型目录与任务目录均使用原 `FLASHWORLD_DATA_ROOT`。
仅在隔离 HTTP 测试时用 `LYRA2_DATA_ROOT` 指定原模型存储根、另用其子目录存放测试任务。
不复制权重，不允许模型或任务静默落到系统盘。

确认 health 的 queued/running 均为 0、worker idle 后执行：

```bash
bash scripts/services.sh restart api
curl --noproxy '*' --fail http://127.0.0.1:8000/api/health
```

health 的 model 应为 lyra2_dmd；空闲 model_ready=false 正常。原 API Key、入口、
Stage 1、数据库和资产路径保持兼容。已有 ngrok 无需重启。帧数 161、704×480 的
单核真实 HTTP 测试约 376 秒（含下载验证），SPZ 约 154 MB；客户端持续轮询，不重发。
队列仍仅串行运行一项 GPU 任务。预览来自最终 GS，观测视频留在私有任务目录。

回退时将 `.env` 中 WORLD_GENERATION_MODEL 改为 flashworld，队列空闲后按上面方式
重启 API，并检查 health.model。已入队任务使用其持久化模型，历史模型归属不会变化。
不能在失败时静默回退并将结果标为 Lyra。

探索范围及网页负载可分别调整。下列是本轮新增的研究参数组合；真实运行和质量
结论以 LYRA2_VALIDATION_REPORT 的追加记录为准，不把参数解析或 CPU 测试当推理成功：

```dotenv
LYRA2_FRAMES=321
LYRA2_RESOLUTION=auto
LYRA2_ORBIT_DEGREES=90
LYRA2_GS_DOWN_RATIO=4
LYRA2_DA3_MAX_FRAMES=64
LYRA2_DEFAULT_TRAJECTORY=orbit
```

帧数允许 81/161/321/481；环绕角允许 15/30/60/90/180；GS 下采样允许 2/4，重建视图
上限允许 32/64/128。下采样改变 GS 空间网格，视图上限均匀选取整条视频而非截取前
N 帧；因此可以保留整段探索覆盖并减少点数，但细节和薄结构可能变差。点数不是硬性
预算，最终以 reader 读取结果为准。扩大帧数不等于扩大路径，需同时改变轨迹。
默认轨迹设置仅作用于省略 trajectory 的 Lyra 请求；FlashWorld 默认值保持 landscape。
旧任务资产不被重导出覆盖；更改配置后只影响新生成，浏览器性能须在笔记本实测。

auto 只在 512×512 和 704×480 中选择填充比例较小的一项；方图不再为了横幅尺寸
复制两侧边缘，接近横幅的输入沿用既有尺寸。其他比例仍可能有少量填充。方形视频的
DA3 process_res 明确设为 504，使 14 像素 patch 与 GS 下采样 4 的网格兼容；704 横幅
保持上游按视频长边推导的 704（实际网格 476×700）。此前这里写成“上游默认 518”
有误，已修正。832 横幅在 GS 下采样 2 时保持 832，倍率 4 时用 784，得到兼容的
448×784 网格。实际参数、预处理网格及输入变换写入每个任务的 metadata。
生成前会通过固定版本的官方 InputProcessor 检查实际网格，防止尺寸不兼容时浪费视频生成。

仅 Lyra 支持单次请求 `trajectory=lookback`：固定 481 帧、128 个重建视图、GS 下采样
4，向前移动 0.6 个名义深度并连续回转 180°，不改变普通 orbit 默认值。该实验不进行
碰撞检查，也不保证绕到建筑背面或生成真实的背面。它同时改变路径、帧数和观察数，
不能当作单变量基准；应先复用已有写实图验证，避免为调参再次调用收费 Stage 1。

若 Lyra 视频成功但重建失败，可由本机维护命令复用视频。先等待队列为空、核对
GPU 所有权，再执行以下命令（FAILED_LYRA_JOB_ID 为原失败任务的 32 位 ID）：

```bash
(
  set -euo pipefail
  source scripts/runtime_env.sh
  trap 'bash scripts/services.sh start api' EXIT
  bash scripts/services.sh stop api
  python scripts/recover_lyra2_reconstruction.py --job-id "$FAILED_LYRA_JOB_ID"
)
```

命令输出原 ID → 新 ID，随后正常 API/Worker 串行处理。原失败记录、日志和视频保持，
新任务仅重建、导出；metadata.recovery 标注来源，timing 标注恢复总耗时不含保留视频。
这是持有数据目录权限的本机维护能力，HTTP 不接受 resume_from_job_id，也没有自动
重试收费写实化或生成的接口。活动 API 锁、非失败任务、错误模型或缺失视频会被拒绝。

集成验证工具会检查空闲及 GPU 所有权，暂时停止原 API，在 8001 上运行隔离 Lyra API，
退出恢复原服务；测试期间原公网入口会短暂不可用。仅在集成改动需要验证时运行：

```bash
bash scripts/test_lyra2_http.sh /path/to/landscape.png \
  "$FLASHWORLD_DATA_ROOT/assets/lyra2-http-new"
```

不要为查看已有结果再次生成。已完成任务可以使用 test_api.py --job-id 重新下载验证。

## 已检测主机

Ubuntu 22.04.5，RTX PRO 6000 Blackwell Workstation Edition（97887MiB，sm_120），
驱动 570.211.01，CUDA Toolkit / nvcc 12.8.93，约 188GiB 内存。
不要替换系统驱动或 CUDA，不改全局代理或防火墙。实际验证状态见 VALIDATION_REPORT。

## 专属数据盘与独立环境

先确认 GPU 无其他计算任务、数据盘确实挂载且可写：

```bash
nvidia-smi
findmnt /data
df -hT /data
test -w /data/3dsm/image_processing_final_project
```

新机器若目录不存在，管理员仅创建专属目录（替换成实际账户，不修改整个 /data）：

```bash
sudo install -d -o 3dsm -g 3dsm -m 750 /data/3dsm/image_processing_final_project
```

工作目录必须是独立仓库，不对父级 JSWprobe 做 Git 操作。新 clone：

```bash
git clone https://github.com/jsw24000/image_processing_final_project.git
cd image_processing_final_project
cp .env.example .env
chmod 600 .env
# 编辑 .env，以随机生成的 key 替换占位符；不要提交该文件。
python -c 'import secrets; print(secrets.token_urlsafe(32))'
bash scripts/setup_env.sh
bash scripts/download_models.sh
source scripts/runtime_env.sh
python scripts/check_cuda.py
```

安装脚本拒绝把大文件写到根文件系统。使用项目专属 Conda prefix，Python 3.10；
PyTorch 2.8.0/torchvision 0.23.0 cu128，其他模型依赖和上游 Git SHA 均固定。
脚本不会安装可选 SageAttention 或 spaces，不会执行上游 Spaces 的系统安装分支。
首次安装包括 CUDA 扩展编译，需要编译器、nvcc 和足够内存；MAX_JOBS 默认 8。
本次完整版本快照位于 `configs/requirements-lock.txt`，实测结果见验证报告。

权重包括 FlashWorld model.ckpt 约 20.94GB，以及 Wan 的 tokenizer/scheduler、
text_encoder、transformer、vae，总共约 55GB；缓存只下载一次复用。
另需环境、编译缓存和若干 GB/场景的结果空间。
`models/manifest.json` 保存本机路径和固定 revision，服务只离线加载。
Adapter 在初始化期间将官方 loader 指向固定本地 snapshot，避免分片 Hub loader 的
离线元信息请求；初始化后恢复原 loader 方法，不修改上游源码。

目录：

```text
$FLASHWORLD_DATA_ROOT/
├── models/manifest.json
├── cache/{huggingface,torch,pip,tmp,extensions,conda,uploads}/
├── envs/flashworld/
├── bin/cloudflared
├── assets/                    # 手工真实模型验证与 HTTP 下载副本
├── jobs/<id>/{upload.png,output/}
├── jobs.sqlite3
└── logs/
```

缓存环境由 `scripts/runtime_env.sh` 统一设置。修改数据根时要重新建立对应模型缓存/
manifest；不要把另一个项目的数据目录当作本项目输出目录。
HF 网络需要现有可用网络；运行服务使用离线缓存，断开下载代理不应触发重新下载。

## 真实推理

在独占本项目 GPU Worker 时执行，不与常驻 API 推理并行：

```bash
source scripts/runtime_env.sh
python scripts/smoke_test.py --official-json third_party/FlashWorld/examples/1.json \
  --output "$FLASHWORLD_DATA_ROOT/assets/official-example"
python scripts/fetch_test_image.py
python scripts/smoke_test.py --image "$FLASHWORLD_DATA_ROOT/assets/fronalpstock.jpg" \
  --prompt 'A photorealistic alpine mountain landscape with forests, cliffs and villages.' \
  --trajectory landscape --seed 42 --output "$FLASHWORLD_DATA_ROOT/assets/landscape"
```

默认采用官方无 CPU offload 模式。只有出现实际 OOM 才逐步设置
FLASHWORLD_OFFLOAD_T5=true，再考虑 OFFLOAD_TRANSFORMER_DURING_VAE/OFFLOAD_VAE。
OFFLOAD_VAE 会明显变慢；不要把不同 offload 的测量结果混为同一设置。
输出 metadata.json 包括实测耗时、峰值 CUDA allocator 显存、点数、文件校验值和相机。

## 本地 API 与自动验证

2026-12-08 新增的预处理透传和写实化服务使用相同 API 进程。依赖、供应商私密配置、
前端接入和免费/计费测试边界见 [交接模块接入](IMAGE_SERVICES.md)。

```bash
source scripts/runtime_env.sh
python -m pytest
bash scripts/services.sh start api
python scripts/test_api.py --base-url http://127.0.0.1:8000 \
  --image "$FLASHWORLD_DATA_ROOT/assets/fronalpstock.jpg" \
  --output "$FLASHWORLD_DATA_ROOT/assets/http-local"
```

API 只绑定 127.0.0.1，单 Uvicorn worker，不使用 --reload 或 --workers 2。
模型懒加载；health 在线不代表模型已热身。首次任务含冷加载，默认任务时限 1800 秒。
再次验证旧任务/重启：先 `services.sh restart api`，再运行客户端 `--job-id <ID>`
替代 --image，下载到另一个数据盘目录。重启会中断当前 running，不丢失 queued/completed。

所有重要参数见 `.env.example` 与 `backend/core/config.py`。CORS_ORIGINS 是 JSON 数组，
默认空数组；不建议通配 origin。上传限制、图片尺寸、队列、时限、磁盘配额均可配置。

## 服务器直接运行 ngrok

此方式让 GPU 主机上的 ngrok 客户端直接转发本机 API，前端仍由协作者各自运行。
API 继续只监听 `127.0.0.1:8000`，无需开放校园网入站端口，也不需要笔记本 SSH 中转。
服务器必须能向 ngrok 建立出站 TLS 连接；连接成功前不能把安装完成称为公网服务已就绪。

以下均在 **GPU 主机终端** 执行，不是在 Windows 本地 PowerShell 执行：

```bash
cd /home/3dsm/Desktop/JSWprobe/image_processing_final_project
source scripts/runtime_env.sh
python scripts/manage_ngrok.py install
python scripts/manage_ngrok.py diagnose
python scripts/manage_ngrok.py configure
```

安装器使用 `configs/ngrok-lock.json` 固定的 Linux x86-64 版本和官方归档 SHA256，
校验压缩包后仅提取 `ngrok` 普通文件到数据盘 `bin/`，无需 sudo 或修改系统环境。
ngrok 客户端是独立许可的软件；本仓库仅保存下载锁定信息，不分发其二进制。

`configure` 在交互终端隐藏输入 Authtoken，保存到
`$FLASHWORLD_DATA_ROOT/config/ngrok.yml`，权限为 600；已有配置默认拒绝覆盖，
确需更换时使用 `configure --replace` 并保留原有代理选择参数。
令牌不应写进命令行、聊天、截图或 Git。不要把它与后端 `FLASHWORLD_API_KEY` 混淆。
上面的命令选择直连。若主机需要现有 HTTP(S) 代理，诊断和配置命令增加
`--use-env-proxy`；它只修改本项目 ngrok 配置，不修改系统代理。
**ngrok 的 HTTP(S) 代理连接功能要求 Pay-as-you-go 套餐**，免费账号会返回
`ERR_NGROK_9009`。账号充值余额不等于开通这一功能，套餐变更和付款由用户自行操作。
本机 2026-12-11 升级前实测代理连接受到该限制；直连曾发布入口但心跳断开。
用户升级后，已使用原令牌及私密代理配置建立服务器端连接，公网健康、鉴权、元数据、
SPZ 分段和完整下载均通过；API 与 ngrok 当前保持运行。实测证据见
[VALIDATION_REPORT.md](VALIDATION_REPORT.md#2026-12-11套餐升级后的服务器端-ngrok-公网验证)。
日后需要启动时执行：

```bash
bash scripts/services.sh start ngrok
bash scripts/services.sh logs ngrok
```

无需再次粘贴令牌。其他机器首次配置、或确需更换配置时，才使用以下命令：

```bash
python scripts/manage_ngrok.py configure --use-env-proxy
# 已有配置确需替换时，额外传入 --replace
```

无令牌的 `diagnose` 可分别测试两条路径。3.39.13 的代理诊断在本机出现过
`invalid IP-literal`，因此诊断结果须结合真实客户端日志和公网 HTTP 检查判断。
不会关闭 TLS 或证书撤销校验。诊断报告只保存到数据盘私密日志目录。

配置默认关闭 ngrok 本地管理页面、请求体检查数据库、远程管理和自动更新。
启动前会检查本地 API 健康和无 Key 的状态/资产访问必须返回 401。

```bash
bash scripts/services.sh start api
bash scripts/services.sh start ngrok
bash scripts/services.sh logs ngrok
```

从日志中的成功连接/启动入口记录取得实际 HTTPS 地址。`start` 返回或 tmux 会话存在
都不能证明公网已可用；还需验证公网 `/api/health`、无 Key 401，以及已完成任务的
状态、元数据和 SPZ 分段下载。验证可复用已有资产，不需要重复付费生成。
日志含当前公网地址，保持私密。`logs` 按 Ctrl-C 只结束查看，不会停止服务。

```bash
bash scripts/services.sh status ngrok
bash scripts/services.sh stop ngrok
bash scripts/services.sh restart ngrok
```

这些命令只管理 `painting-world-ngrok` 会话，不重启 API 或终止其 GPU 任务。
若同一账号/域名仍被笔记本客户端占用，先按 ngrok 的实际错误码处理连接限制，
不要同时争用同一入口。服务器入口验证成功后即可结束笔记本 SSH 转发。
主机重启后需重新启动，当前不配置系统服务或开机自启。

协作者在各自的前端 `.env.local` 更新 `FLASHWORLD_API_BASE` 为实际入口地址，
保留原来的后端 Key，并重启 Vite。Base URL 不带 `/api` 或 `/docs`。
例如在 Windows 前端仓库编辑已忽略的 `.env.local` 后，结束旧 dev 进程，再运行
`npm run dev`；首次安装依赖才需 `npm ci`。浏览器打开 Vite 输出的本地页面地址，
后端公网地址只用于 API 转发。前端 `/api` 代理继续发送
`ngrok-skip-browser-warning: 1`，保留 `X-API-Key` 注入，浏览器通过同源代理访问。
目前的路径是：浏览器 → 本机 Vite/Node 代理 → ngrok HTTPS 入口 → GPU 主机
`127.0.0.1:8000`。不再依赖笔记本 SSH 转发或笔记本 ngrok。后端 Key 仅留在可信
Node 进程配置中；ngrok Authtoken 和图像供应商 Key 不提供给前端。
免费流量额度、提示页和客户端网络问题不会因为迁移到 GPU 主机而自动消失。

官方资料：[Linux 安装](https://ngrok.com/download/linux)、
[连接诊断](https://ngrok.com/docs/gateway/agent/connectivity)、
[配置](https://ngrok.com/docs/gateway/agent/config/v3)、
[代理套餐限制](https://ngrok.com/docs/errors/err_ngrok_9009)。

## Cloudflare Quick Tunnel（原有可选方式）

先通过本地真实 HTTP 测试，确认认证/上传/队列限制，再开放公网。
无需账户、域名、sudo 或防火墙入站规则。安装到数据盘用户目录：

```bash
source scripts/runtime_env.sh
python scripts/install_cloudflared.py
bash scripts/services.sh start tunnel
tail -n 40 "$FLASHWORLD_DATA_ROOT/logs/tunnel-console.log"
```

安装器从 Cloudflare 官方 GitHub release 下载固定 2026.12.0，并检查发行 SHA256。
start_tunnel 先检查本地 health、无 key 的生成和资产请求均被拒绝，再创建 Quick Tunnel。
默认 HTTP/2（出站 TCP 7844）；可用环境变量 FLASHWORLD_TUNNEL_PROTOCOL=quic 选择 UDP。
Quick Tunnel API 的申请还需要 HTTPS 网络。HTTP_PROXY 并不保证 edge 连接可用。
Tunnel 进程默认清除代理环境变量，仅影响该进程，不修改系统代理配置；
确需现有代理协助申请地址时可显式设置 FLASHWORLD_TUNNEL_USE_PROXY=true。
不修改系统代理、路由或防火墙。端口受限时提供证据并由用户调整外部网络。

当前临时 HTTPS 地址只在会话或本机私密日志中提供，不能提交公开仓库。
Quick Tunnel 无持续可用性保证、重启换域名、无 SSE；本服务使用轮询。
[Cloudflare 官方说明](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)。

## 外部机器测试

无需 GPU，只需本仓库客户端脚本。取得会话中的实际 URL 和私下共享的 key：

```bash
python -m pip install httpx numpy plyfile
read -rp 'Current HTTPS Base URL: ' API_BASE
read -rsp 'API key: ' FLASHWORLD_API_KEY; echo
export API_BASE FLASHWORLD_API_KEY
curl --fail-with-body "$API_BASE/api/health"
python scripts/test_api.py --base-url "$API_BASE" --image /path/to/landscape.jpg \
  --seed 42 --trajectory landscape --output ./remote-scene
unset FLASHWORLD_API_KEY
```

外部独立机器最终连通性由用户人工验证，不要求 Agent 等待完成。
不要将 key 加入网页 bundle、截图、公开 issue 或 Git commit。

## 启停与日志

以下用于已经完成安装的 GPU 主机，在主机终端执行；Windows 客户端可先 SSH 登录。
先进入项目根目录；本次部署的位置如下，其他机器替换为实际路径：

```bash
cd /home/3dsm/Desktop/JSWprobe/image_processing_final_project
```

脚本会自动读取项目 `.env` 并使用数据盘上的独立环境，无需手动激活 Conda，
也无需再次安装环境或下载模型。当前使用 tmux 后台运行，**未配置开机自启**；
关闭 SSH 或客户端不影响服务，主机重启后需要重新执行下面的启动步骤。

### 启动

先启动 API，等默认端口 8000 的健康检查返回 HTTP 200，再启动公网 Tunnel。
以下 curl 会重试连接，等待 API 完成启动；如修改了 FLASHWORLD_PORT，请同步替换端口。

```bash
bash scripts/services.sh start api
curl --noproxy '*' --fail --retry 15 --retry-connrefused --retry-delay 2 \
  http://127.0.0.1:8000/api/health
bash scripts/services.sh start tunnel
```

若健康检查仍失败，先查看 API 日志并处理错误，再启动 Tunnel。
启动命令遇到已存在的对应 tmux 会话会直接返回，不会重复启动。
模型按任务懒加载，首次启动时 health 返回 `model_ready: false` 仍可提交任务。

### 关闭

先关闭公网 Tunnel，再关闭 API 和它管理的 GPU Worker：

```bash
bash scripts/services.sh stop tunnel
bash scripts/services.sh stop api
```

只关闭 Tunnel 时，本地 API 和 GPU Worker 仍会运行。关闭或重启 API 会中断
正在生成的任务；这些任务会标记为 failed/interrupted，等待任务与已完成结果保留。
希望保留当前生成时，请等该任务完成后再关闭 API。

### 重启

仅重启 API（保留正在运行的 Tunnel 及其公网地址）：

```bash
bash scripts/services.sh restart api
```

仅重启 Tunnel（API 需已启动；**公网地址会更换**）：

```bash
bash scripts/services.sh restart tunnel
```

重启 Tunnel 后，从日志取得新地址并更新客户端的 Base URL。

若日志反复出现 `Unauthorized: Tunnel not found`，说明 Cloudflare 不再认可当前
临时 Tunnel 注册；这与 FLASHWORLD_API_KEY 无关。`start tunnel` 遇到已有会话只会
返回 already exists，不会重新注册。此时用上述 `restart tunnel` 重建入口，取得新地址
后更新前端 FLASHWORLD_API_BASE 并重启 Vite；后端 API 和调用密钥无需更改。
停止脚本最多等待约 40 秒，覆盖 cloudflared 默认约 30 秒的优雅退出时间。
若新建阶段出现 `429: Tunnelstore request failed`，Cloudflare 暂时拒绝了注册申请；
不要高频循环 start/restart。保留本地 API，退避后再尝试，并以日志中的新注册成功事件
和公网 /api/health 为准。新地址尚未验证前，不要把会话存在当作公网已恢复。

### 状态与日志

```bash
bash scripts/services.sh status api
bash scripts/services.sh status tunnel
curl --noproxy '*' --fail http://127.0.0.1:8000/api/health
```

`status` 的 running/stopped 仅表示对应 tmux 会话是否存在；API 是否正常、模型
是否就绪及队列状态需结合健康检查。日志查看命令按需选一个执行：

```bash
bash scripts/services.sh logs api
```

```bash
bash scripts/services.sh logs tunnel
```

`logs` 会持续跟随输出；此时按 Ctrl-C 只退出日志查看，不会关闭后台服务。
默认日志目录为 `/data/3dsm/image_processing_final_project/logs/`，
两个 console 文件分别是 `api-console.log` 和 `tunnel-console.log`。
Tunnel 日志含本机当前临时公网地址，勿提交到公开仓库。

仅管理 `painting-world-api`、`painting-world-tunnel` 和 `painting-world-ngrok` tmux session；
不操作其他会话。ngrok 的操作方式见前面的专门章节。
如需进入会话，可用 `tmux attach -t painting-world-api` 或
`tmux attach -t painting-world-tunnel`；按 Ctrl-b 后松开，再按 d 可分离并保持服务运行。
进入服务会话后按 Ctrl-C 会停止该服务；日常关闭请使用上述 stop 命令。
详细应用日志：数据根目录下 `logs/api.log`、`logs/worker.log`，按 10MiB 轮转、3 个备份。
console 日志供查看上游输出和 tunnel URL，需在停止对应服务后自行归档或截断。

模型或接口异常：先查 job_id 的错误状态，再查应用日志，不把 traceback 发给公网调用者。
磁盘清理仅针对终态任务，默认 7 天/100GiB，历史任务会变成 expired。清理权重需人工决定。
