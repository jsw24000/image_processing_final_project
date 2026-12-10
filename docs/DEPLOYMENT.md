# 部署与运维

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

## Cloudflare Quick Tunnel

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

仅管理 `painting-world-api` 和 `painting-world-tunnel` tmux session；不操作其他会话。
如需进入会话，可用 `tmux attach -t painting-world-api` 或
`tmux attach -t painting-world-tunnel`；按 Ctrl-b 后松开，再按 d 可分离并保持服务运行。
进入服务会话后按 Ctrl-C 会停止该服务；日常关闭请使用上述 stop 命令。
详细应用日志：数据根目录下 `logs/api.log`、`logs/worker.log`，按 10MiB 轮转、3 个备份。
console 日志供查看上游输出和 tunnel URL，需在停止对应服务后自行归档或截断。

模型或接口异常：先查 job_id 的错误状态，再查应用日志，不把 traceback 发给公网调用者。
磁盘清理仅针对终态任务，默认 7 天/100GiB，历史任务会变成 expired。清理权重需人工决定。
