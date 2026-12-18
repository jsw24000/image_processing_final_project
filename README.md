# 穿越画境 · Image-to-3D 后端

将一张风景图交给 Lyra 2.0 DMD 或 FlashWorld，生成可供 Web 端使用的 Gaussian 场景。
实现单 GPU Stage 2，并接入图片校验透传、小波与边缘参考处理和外部写实化供应商。
写实化对长边 ≤ 512 像素的画默认先做 Real-ESRGAN ×2。启用前请按
[Stage 1 配置](docs/IMAGE_SERVICES.md) 准备本地权重。前端在独立仓库开发。
已在 RTX PRO 6000 Blackwell 完成官方示例、自然风景、本地/公网真实 HTTP 测试、
重启恢复和单 Worker 队列复用。实测数值与几何限制见 [验证报告](docs/VALIDATION_REPORT.md)。

2026-12-15 增加独立离线基线：冻结已有写实 GS 的几何/透明度，用原画和冻结 VGG
特征监督只优化颜色。已实际交付 PLY/SPZ 与连续多视角渲染，不部署新 API；
效果与限制、复现命令见[颜色优化基线报告](docs/GS_APPEARANCE_BASELINE_20261215.md)。

Lyra 2.0 DMD 已完成独立部署、真实 81/161 帧评测和真实 HTTP 全链路验证。
这组山水的最终 GS 质量没有稳定超过 FlashWorld；用户在了解结论并确认许可后，
明确要求通过原入口进行团队内部科研试用。本机服务因此选择 `lyra2_dmd`，
保留 FlashWorld 回退。新部署的配置默认仍为 `flashworld`。完整结果见
[迁移任务](docs/LYRA2_MIGRATION.md)与 [Lyra 验证报告](docs/LYRA2_VALIDATION_REPORT.md)。

2026-12-12 按“覆盖范围和网页交互优先”的要求，新增并实测轻量大角度配置：
321 帧、90° 环绕、64 个重建视图、GS 下采样倍率 4，得到约 119 万 GS / 19.6 MB SPZ。
本机新任务使用该试用默认值，旧资产保留。画面细节更软，路径外仍可能缺失，不代表
完整 360° 重建；笔记本 FPS 需本地验证。前端交接见
[给笔记本 Codex 的 prompt](docs/FRONTEND_CODEX_PROMPT.md)。

随后排查方图长条伪影：旧横幅输入处理在两侧各复制 112 像素。本机改用受限 auto
尺寸，方图为 512×512，横幅沿用 704×480。另提供单次请求 lookback 实验预设
（481 帧、前进并回转 180°、128 个重建视图）；普通请求仍默认 90° 环绕。
它不保证建筑背面或完整全景，实际 HTTP、恢复记录及侧后方检查见 Lyra 验证报告末尾。

```text
Stage 1（后续协作）                  本仓库 Stage 2
传统山水画 → 写实风景图 ──────> authenticated FastAPI → persistent queue
                                                    → single GPU model worker
                                                      (Lyra DMD → video → GS / FlashWorld)
                                                    → SPZ / PLY / previews / metadata
```

## Quick Start

需要 NVIDIA GPU、CUDA 12.8、独立可写数据盘、Conda、Git 和 tmux。
当前部署目标为单 RTX PRO 6000 Blackwell（sm_120），PyTorch 使用 cu128。

```bash
git clone https://github.com/jsw24000/image_processing_final_project.git
cd image_processing_final_project
cp .env.example .env
chmod 600 .env
# 在 .env 设置 FLASHWORLD_DATA_ROOT 和随机 FLASHWORLD_API_KEY（32+字符）
python -c 'import secrets; print(secrets.token_urlsafe(32))'
bash scripts/setup_env.sh
bash scripts/download_models.sh
source scripts/runtime_env.sh
python scripts/check_cuda.py
python scripts/fetch_test_image.py
python scripts/smoke_test.py --image "$FLASHWORLD_DATA_ROOT/assets/fronalpstock.jpg" \
  --output "$FLASHWORLD_DATA_ROOT/assets/landscape"
bash scripts/services.sh start api
python scripts/test_api.py --base-url http://127.0.0.1:8000 \
  --image "$FLASHWORLD_DATA_ROOT/assets/fronalpstock.jpg" \
  --output "$FLASHWORLD_DATA_ROOT/assets/http-local"
```

下载前先核对挂载、权限和容量。若无专属目录，管理员的最小创建命令见
[部署指南](docs/DEPLOYMENT.md)。上面是 FlashWorld 安装流程，权重约 55GB；
Lyra 独立安装的主权重约 97GB，辅助权重、环境和结果另需空间。均放在数据盘。
源码由固定 commit 的下载脚本管理，运行时离线复用权重，无需重复下载。

## API

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | /api/health | HTTP、模型、Worker 与队列状态，公开 |
| POST | /api/preprocess | 校验 JPEG/PNG，原字节、原格式透传 |
| POST | /api/realistic | 内部参考处理后调用外部供应商，返回 RGB PNG |
| POST | /api/generate | 上传 JPEG/PNG、prompt/seed/trajectory，立即返回 202/job_id |
| GET | /api/jobs/{job_id} | queued/running/completed/failed 与资产相对 URL |
| GET | /api/assets/{job_id}/{filename} | 认证流式下载，支持 Range |
| GET | /docs、/openapi.json | 接口文档 |

除健康检查外的 `/api/*` 需 `X-API-Key`，凭证放在本地 `.env` 或可信应用服务器，
不能写入公开网页前端代码。默认最多 3 个等待任务、1 个 GPU 推理；SQLite 持久化，
子进程隔离模型加载/推理/导出，超时与错误后回收整个所属进程组。服务端通过
`WORLD_GENERATION_MODEL` 选择模型，前端不增加参数；任务入队时固定模型，历史任务
不会随默认值变化。上传、图像大小、CORS、磁盘保留期
均可配置。完整协议与错误码见 [API 文档](docs/API.md)。

```bash
source scripts/runtime_env.sh
curl --fail-with-body -H "X-API-Key: $FLASHWORLD_API_KEY" \
  -F "image=@$FLASHWORLD_DATA_ROOT/assets/fronalpstock.jpg;type=image/jpeg" \
  -F seed=42 http://127.0.0.1:8000/api/generate
```

## 公网联调

本地真实 HTTP 测试通过后：

```bash
source scripts/runtime_env.sh
python scripts/install_cloudflared.py
bash scripts/services.sh start tunnel
bash scripts/services.sh logs tunnel
```

使用日志中的当前 trycloudflare HTTPS Base URL；不提交真实临时 URL 或调用凭证。
外部机器执行同一个 `scripts/test_api.py` 即可提交、轮询、下载并验证，完整指令见
[部署指南](docs/DEPLOYMENT.md#外部机器测试)。最终外部独立机器测试由用户完成。

日常启动、关闭、重启、健康检查和日志命令见
[部署指南：启停与日志](docs/DEPLOYMENT.md#启停与日志)。启动时先 API 后 Tunnel，
关闭时先 Tunnel 后 API。服务在 tmux 后台运行，关闭 SSH 不影响服务；
当前未配置开机自启，主机重启后需手动启动。重启 Tunnel 会更换公网地址。

## 输出与扩展

- **SPZ v3**：压缩 Gaussian 格式，未来 Web Demo 的优先加载资产；viewer 需支持 v3。
- **PLY**：标准 3DGS DC/f_rest、opacity logit、log scale、wxyz quaternion，可研究/编辑/备份。
- **metadata.json**：参数、版本、相机、裁剪、耗时、显存、点数及 SHA256；未知物理尺度为 null。
- **preview.mp4 / PNG**：生成轨迹上的新视角。单图生成不保证远距离自由探索或完整 360° 几何。

原画分支调用 preprocess → generate → jobs → assets；写实分支先调用 realistic，
再复用同一流程。配置、收费边界和实测状态见 [交接模块接入](docs/IMAGE_SERVICES.md)。
直接 Image-to-3D 接口保持不变，模块边界见 [架构](docs/ARCHITECTURE.md)。
协作者/Agent 先读 [AGENTS.md](AGENTS.md)。CPU 测试 `python -m pytest` 仅验证协议及
故障管理，不能替代真实 GPU 模型与真实 HTTP 测试。

## 第三方模型

感谢 [FlashWorld](https://github.com/imlixinyang/FlashWorld)（Li et al., ICLR 2026）、
Wan、gsplat、diffusers 和 SPZ。FlashWorld **代码 Apache-2.0，权重 CC-BY-NC-SA-4.0**，
二者不可混同。固定 SHA、图片署名、许可与兼容处理见 [第三方说明](docs/THIRD_PARTY.md)。
