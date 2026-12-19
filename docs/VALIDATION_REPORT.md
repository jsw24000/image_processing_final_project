# 实测验证报告

同日追加减点及大角度试用：复用已有写实图，321 帧、90° 环绕、64 重建视图、
GS 下采样 4，真实 HTTP 测试得到 1193280 GS、19560493-byte SPZ，约 422 秒含完整
下载校验。已设为本机新任务试用默认值；细节更软、边缘仍有缺失，未承诺笔记本 FPS
或完整 360°。实际参数、资源和图像证据见 [Lyra 报告末尾](LYRA2_VALIDATION_REPORT.md)。

2026-12-12 补充：用户前端的原画查询 500 确认为 Vite 连接超时，后台 Lyra 任务实际
completed；写实化 502 的旧日志无法区分网络与响应解析原因。当前供应商 /models
只读检查及已完成 Lyra 资产的公网分段检查通过，未重跑收费写实化或 GPU 生成。
补充分阶段私有诊断日志后 70 项 CPU 回归通过；详见
[网络排查记录](NETWORK_TROUBLESHOOTING.md)。

2026-12-11 补充：Lyra 2.0 DMD 已完成独立部署、官方示例与项目 81/161 帧真实
视频→GS 评测，单核项目任务约 319/340 秒。自由视角对照未证明足够收益；用户随后
明确要求并确认许可，追加经原入口的团队内部科研试用。Lyra 真实 HTTP E2E 及
FlashWorld 真实回退回归均通过，当前服务选择 Lyra；保留 Stage 1、原 API 与历史资产。
详细版本、命令、耗时、显存、资产、失败记录和验收决定见
[LYRA2_VALIDATION_REPORT.md](LYRA2_VALIDATION_REPORT.md)。以下为原 FlashWorld 历史验收。

日期：2026-12-06（Asia/Shanghai）。验收依据：根目录 TASK.md。
本报告的生成、CUDA、文件读取、HTTP 和公网结果均来自本机实际执行；外部独立机器
最终测试由用户手动完成。公网临时 URL 和私密凭证只在会话/本机私密文件中提供。

## 验收状态

| 项目 | 结果 | 证据 |
|---|---|---|
| 独立仓库、父仓库隔离 | passed | 本目录独立 .git；父 JSWprobe 文件/配置/历史未修改 |
| 单 GPU、驱动、nvcc、数据盘权限 | passed | RTX PRO 6000 sm_120；专属数据根重新核对挂载与写权限 |
| 源码、依赖、权重与许可 | passed | 固定 SHA；10 个必需大权重文件合计 55,116,358,488 bytes，全部 SHA256 核验 |
| Blackwell CUDA / FP8 / gsplat | passed | 实际 BF16、FP8 scaled_mm、gsplat CUDA rasterization 执行成功 |
| 官方示例及自然风景生成 | passed | 两个独立真实模型进程，读取 PLY/SPZ 并导出视频与 PNG |
| 模块化后端与 Stage 1 边界 | passed | API / queue / pipeline / adapter 分离；Stage 1 仅保留集成契约 |
| 安全与异常协议 | passed | 9 项 CPU/格式测试及真实 TCP HTTP 错误码测试，详见下文 |
| 本地真实 HTTP E2E | passed | 提交→轮询→完整下载→PLY/SPZ reader、SHA256/字节数验证 |
| 重启持久化 | passed | completed 状态保存，元数据字节一致，PLY/SPZ Range 下载一致 |
| 真实多任务与模型复用 | passed | 两个等待任务、一个运行任务；只有一个 GPU Worker，后续两次复用权重 |
| Cloudflare 公网联调 | passed | Quick Tunnel 注册；公网健康、生成、查询、全部资产下载及完整读取验证 |
| 外部独立机器测试 | manual | 完整客户端和指令已提供；不属于本 Goal 必须亲自执行的测试 |
| Git 交付 | passed | 功能提交 `863412a7930bf44e99e6537c84336962a3d836e0` 已正常推送并核验 origin/main；后续交接文档提交以 main HEAD 为准 |

## 实际版本与运行配置

- Ubuntu 22.04.5，128 个逻辑 CPU，约 188GiB 内存。
- RTX PRO 6000 Blackwell Workstation Edition，97887MiB，Compute Capability 12.0。
- NVIDIA Driver 570.211.01，CUDA Toolkit / nvcc 12.8.93。
- Python 3.10.22，PyTorch 2.8.0+cu128，torchvision 0.23.0+cu128。
- diffusers 0.36.0.dev0、gsplat 1.5.2、SPZ 1.1.0、transformers 4.57.0。
- FastAPI 0.123.0、Starlette 0.50.0、Pydantic 2.11.10、Uvicorn 0.38.0。
- FlashWorld source：`424db4487de308a39e5137afbe85e7568a96193f`。
- FlashWorld checkpoint revision：`6a8e88c6f88678ac098e4c82675f0aee555d6e5d`。
- Wan revision：`b8fff7315c768468a5333511427288870b2e9635`。
- gsplat / diffusers / SPZ Git SHA 见 `configs/model-lock.json`；完整安装快照见
  `configs/requirements-lock.txt`。上游源码保持干净。

所有真实测试使用默认无 CPU offload 模式、无可选 SageAttention。官方实现的 FP8
transformer、BF16 VAE/reconstruction 与 PyTorch SDPA 路径实际运行成功。
生成分辨率 704×480，24 个 anchor cameras，4 个官方 denoising timesteps
`[0,250,500,750]`，视频 15fps。官方示例 image_index=6，其他测试 image_index=0。

输入：固定源码 `examples/1.json` 的湖岸图；Hannes Röst 的 Fronalpstock 山地摄影全景
（1280×575 缩略图，模型中心裁剪为 704×480）。来源、署名与许可见 THIRD_PARTY.md。
风景 prompt 为 `A photorealistic alpine mountain landscape with forests, cliffs and villages.`。

## 真实推理测量

单位：秒、GiB、MiB。冷加载列仅是模型初始化；生成总耗时不含冷加载，包含推理、视频、
导出、完整读取/校验及三张额外渲染图。推理+视频列直接测量官方 generate 调用，
不能把它当成论文中仅网络推理的秒级指标。显存为 PyTorch allocator 峰值（分配/保留），
包含生成与预览，不是声称 nvidia-smi 的连续采样峰值。

| 测试 | seed | 冷加载 s | 推理+视频 s | 生成总计 s | 峰值分配/保留 GiB | SPZ MiB |
|---|---:|---:|---:|---:|---:|---:|
| 官方湖岸示例 | 42 | 42.40 | 11.37 | 32.21 | 42.21 / 49.38 | 67.91 |
| 自然山地 / landscape | 42 | 30.36 | 11.34 | 32.73 | 42.21 / 49.38 | 64.01 |
| 本地 HTTP / landscape | 42 | 29.19 | 11.30 | 32.63 | 42.21 / 49.38 | 64.01 |
| 公网 HTTP / landscape | 42 | 30.13 | 11.38 | 32.51 | 42.21 / 49.38 | 64.01 |
| 真实队列 / forward | 43 | 0.00 | 10.86 | 36.35 | 42.21 / 49.38 | 63.82 |
| 真实队列 / orbit | 44 | 0.00 | 10.15 | 32.07 | 42.21 / 49.38 | 62.94 |

每次均导出 **4,055,040 个 Gaussian**、degree-2 SH。PLY 均为 **665,027,567 bytes
（634.22MiB）**，无 opacity pruning。SPZ 为 v3，有损压缩；均由完整 SPZ C++ reader
读取，PLY 由 plyfile 和 SPZ 的标准 PLY converter 读取。文件内容有限值检查、点数、
文件大小及 SHA256 保存在各自 metadata.json。HTTP 下载逐文件核对 SHA256/字节数。

官方与自然风景的 MP4 由 ffprobe 实际解析：H.264、704×480、346 帧、15fps、23.067s，
文件分别为 11,028,040 和 17,362,904 bytes。预览是新视角渲染，不是重复播放输入照片。

## 多视角质量与探索范围

已观察官方原视角/末视角、山地原图/重建/生成末视角，以及山地同一场景的 reference、
lateral、forward、orbit 四个探查视角，各有 PLY 和解码 SPZ 的渲染。探查横移/前进
距离为 0.1376817 **生成坐标单位**（0.15×T_norm）；环绕 5°，半径 1.835756。
这不是米制标定。实际生成的 landscape 轨迹是 x:0→0.45、z:0→-0.8、yaw:0→0.08rad。

- 原视角保留山脊、树林、村落与湖岸的大体布局；高频纹理变软、局部建筑/云和植被被重绘。
- 前推与生成轨迹末端可形成放大和视差，但远山深度、近景拉伸不应当视为真实测量。
- 横移右边缘和小环绕左边缘出现明显糊带/边界覆盖不足，局部纹理有扩散、拉伸。
  中心抽样视图未见大片白色空洞；不能据此保证整个场景没有漂浮点或几何破碎。
- PLY 与解码 SPZ 的四视图平均绝对 RGB 差为 **0.008480668 / [0,1]**。
  这是压缩对比，不是对 ground truth 的重建精度或论文 benchmark。

当前适合沿有限相机路径浏览；不具备完整闭合、可靠远距离自由漫游或 360° 几何保证。
没有修改网络或训练来掩盖这些模型限制。生成相机和内参来源明确记录为官方 JSON /
人工预设，原照片真实标定、物理外参、重力方向与米制尺度未知项为 null。
metadata 同时给出初始生成相机 C2W、像素 K、归一化轨迹与导出坐标变换。

## HTTP、队列和恢复

本地 `scripts/test_api.py` 实际完成 202 提交、阶段轮询、全部资产下载与完整 reader
校验，客户端总耗时 **80.55s**；GPU 工作期间健康检查最大 **0.0059s**。
公网同一客户端经实际 HTTPS Quick Tunnel 完成同样流程，总耗时 **243.62s**，
轮询期间健康检查最大 **0.1223s**。这些客户端总耗时包含网络与大文件校验。

真实队列测试在公网任务运行时又提交 forward/orbit：观测 queued=2、running 最大=1，
全过程只有一个 GPU Worker PID，三项任务全部完成；两个后续任务 model_reused=true，
本任务模型加载耗时为 0。没有用多个 Uvicorn worker 重复加载模型。

真实服务重启后，旧 completed 记录保留，metadata 字节相同；PLY/SPZ 的 206 Range
首 64KiB 与此前完整校验的下载文件相同。下载仍要求认证，模型在下一任务时重新载入。

真实 TCP HTTP 检查：health/docs/openapi=200；无 key / 错 key=401；损坏图片=422；
未知 job=404；编码目录穿越=404；超限上传=413。单 key 服务不做用户间任务隔离。

`python -m pytest`：**9 passed**（模型环境 Python 3.10）。早期独立 Python 3.13
测试环境也完成 8 项协议测试。测试包括上传/CORS、队列上限、Range、路径和符号链接、
重启 running 中断/queued 恢复、终态清理/磁盘不足，以及完整 SPZ round-trip。
OOM、超时、进程崩溃由明确标记的 CPU 协议 Worker 注入，均验证失败后下一个任务可完成；
未刻意耗尽真实 GPU 显存。真实 FlashWorld E2E 为上述六项独立证据，不由 mock 替代。
测试仅有上游 TestClient/AnyIO 弃用警告；Ruff 检查通过。

## 已复现问题与适配决策

1. 上游 requirements 为 PyTorch 2.6；本机选择并实测官方 2.8.0+cu128（含 sm_120）。
2. 固定 diffusers 在 Hub ID 的离线分片路径仍调用 model_info，首轮真实加载失败。
   Adapter 在初始化期间把五个组件重定向到固定本地 snapshot，并恢复原 loader 方法；
   模型类、网络和权重未替换。后续真实加载与全部推理均在 Hub offline 模式成功。
3. 官方 PLY 全部 SH 列命名 f_dc，改为标准 DC/f_rest 通道优先布局。
4. 官方 SPZ quaternion 排列实测不符合 xyzw。以非对称 quaternion 复现后，
   改用 SPZ 官方标准 PLY converter；完整 round-trip 的方向、SH、位置验证通过。
5. chunked 超限原被框架转换为 400，修正后实际返回 413。

## 公网与网络依赖

官方 cloudflared **2026.12.0**，发行二进制 SHA256 核验成功。
Quick Tunnel 已在 tmux 中注册，协议 HTTP/2，edge location hkg11。
cloudflared 进程清除 HTTP(S)/ALL_PROXY 后实际连接成功；未配置 SSH 反向代理，
未修改防火墙、系统驱动、CUDA 或全局代理。公网健康检查直连和现有主机代理路径均成功，
完整公网客户端使用直连。下载权重时使用了主机现有网络代理和官方 CDN 分块直连；
权重缓存齐全后模型通过固定本地路径离线载入。

初次公网直连健康请求约 19.59s、经现有代理约 1.87s，说明网络路径有差异；
不把这类客户端网络时延归因于 GPU 阻塞。没有发现依赖用户本地电脑 SSH 反向代理的连接。
外部独立机器最终连通性仍由用户按 DEPLOYMENT.md 手动验证，不等待其结束。
Quick Tunnel 重启会换域名、无持续可用性保证；实际 URL 不提交公开仓库。

## 路径、证据和后续事项

专属数据根 `/data/3dsm/image_processing_final_project`：

- 权重：`cache/huggingface/hub/`；固定路径清单 `models/manifest.json`。
- 环境：`envs/flashworld/`；其余编译、pip、Torch 缓存也在数据盘。
- 独立真实生成：`assets/official-example/`、`assets/landscape/`（含 probes）。
- HTTP 全量下载副本：`assets/http-local/`、`assets/http-public/`。
- 持久任务、输出与状态：`jobs/<id>/output/`、`jobs.sqlite3`。
- 私密执行证据：`logs/cuda-check.log`、`pytest-model-env.log`、`official-example.log`、
  `landscape.log`、`http-local.log`、`http-public.log`、`http-negative.json`、
  `http-restart.json`、`http-real-queue.json`、`tunnel-console.log`。

默认终态资产保留 7 天、jobs 目录 100GiB 清理阈值；模型权重不会随任务清理。
当前未解决事项为模型的边缘几何限制与外部机器人工测试；不需要新增管理员操作。
本段为 2026-12-06 的 Stage 2 交付快照；2026-12-08 的交接模块扩展见下节。
长期生产部署、Named Tunnel 与独立前端页面验收仍需单独安排。

Git 提交前已审计全部 57 个版本化文本文件（约 170KB），未包含实际 API key、
临时公网 URL、模型权重、环境、运行资产或 SSH 私钥。原远端为空，普通 push 创建 main，
没有 force push。仅本仓库设置了已核验 GitHub 账户的 noreply 作者身份，未改父级/全局配置。

## 2026-12-08：交接模块与两条真实分支

原压缩包及解压目录已忽略，部署代码迁入 backend/services/image_translation。
preprocess 校验后原字节透传，realistic 使用队友小波/边缘参考算法和外部供应商。
独立模型环境只新增 PyWavelets 1.8.0，保留原 OpenCV、NumPy 和 Torch 版本。

用户明确授权一次发送交接画作到 4Router 的 /v1/images/edits、使用 gpt-image-2 / medium。
该次真实写实化成功，474×230 画作得到 1184×560 PNG，HTTP 往返约 43.406 秒。
已观察实际返回图像；未用交接包内已有 realistic_example.png 替代新生成。

| 分支 | 模型冷加载 s | 推理与视频 s | 生成总计 s | 客户端全流程 s | SPZ bytes |
|---|---:|---:|---:|---:|---:|
| 原画 → preprocess → 3D | 41.393 | 11.292 | 31.027 | 91.081 | 66,824,237 |
| 写实化 → preprocess → 3D | 0（复用） | 10.667 | 31.698 | 86.683 | 71,343,123 |

客户端全流程含上传、下载全部资产和读取校验；写实分支还含 43.406 秒供应商等待。
两次均为 4,055,040 个 Gaussian、SPZ v3、665,027,567-byte 标准 PLY。
两份资产完整 SHA256、plyfile 和 SPZ C++ reader 校验均通过。透传字节完全一致。
GPU 工作期间本机健康响应最大 0.0174 秒 / 0.0060 秒。

公网验证通过已有主机代理完成：health/docs 为 200，187,741-byte 原画的 preprocess
返回 200 且字节完全一致；两任务均 completed；SPZ Range 返回 206，64KiB 内容与本机
完整下载一致。无 Key 为 401，无效图片的 realistic 为 422；公网检查没有调用供应商。
真实写实化通过本机 HTTP 完成，未为重复测试公网而再次调用计费接口。

22 项 CPU/格式测试、Ruff、pip check 通过。供应商协议测试使用 MockTransport，
测试 GPU Worker 是明确的协议桩；真实 GPU 结果只来自上表所列生产 Worker。

测试过程中发现 CPU 套件继承运行环境的供应商配置，曾意外进入真实调用路径；已终止。
无法从本机确认该额外尝试是否被供应商接受或计费，不将其计作成功的写实化调用。
现 tests/conftest.py 自动删除供应商配置并禁止真实 HTTPTransport 请求，最终完整
测试在双重隔离下通过。后续不再发起真实生图请求。

证据位于数据根 assets/handoff-e2e-20261208-1/（各分支 state.json、metadata、完整资产），
以及 logs/handoff-e2e-20261208-1.log、handoff-realistic-e2e-20261208-1.log、
handoff-public-20261208.json。临时公网地址和密钥不提交仓库。
独立前端的浏览器初始视角、画面交互和外部独立机器仍需人工验收；本次验证的是其
实际 HTTP 调用协议与真实生成资产，未声称完成浏览器截图或生产前端部署。

## 2026-12-11：服务器端 ngrok 迁移准备（公网待验证）

此阶段只迁移公网连接方式，不修改模型、图像算法或 FastAPI 协议。
数据盘 `/data` 实测为可写 ext4，安装前约有 6522 GiB 可用空间。
普通用户安装官方 ngrok **3.39.13 / linux-amd64**，压缩包 **12,184,811 bytes**，
SHA256 为 `233e0647849913e6404150c1e9c5e4f31c1368aefee330958d038d7afecb8f2e`，
与官方发布归档一致。固定下载信息见 `configs/ngrok-lock.json`；二进制不进入 Git。

用户通过交互终端隐藏输入 Authtoken，配置保存在数据盘 `config/ngrok.yml`，
模式 600。真实客户端 `config check` 通过，管理页面、请求检查数据库、远程管理
和自动更新默认关闭。启动包装器过滤配置中的令牌和代理值，并清理客户端继承的
应用密钥。生产 API 持续只监听 `127.0.0.1:8000`，未修改防火墙或系统代理。

本阶段实际结果：

- 经现有 HTTP 代理到达 ngrok 后，真实账号返回 **ERR_NGROK_9009**，
  要求 **Pay-as-you-go** 套餐；用户表示稍后在自己的账号操作，本阶段没有升级或付款。
- 直连曾建立会话；增加客户端心跳容忍至 60 秒后曾发布入口，但仍发生心跳超时和重连。
  因此不能将直连登记为稳定可用的公网部署，也不对外发布该临时地址。
- 无令牌代理诊断报告还出现外部 DNS 超时及 `invalid IP-literal`；真实客户端结果
  比通用诊断更有判定价值。私密报告和连接日志留在数据盘日志目录，不提交 Git。
- 已停止本项目 `painting-world-ngrok`，原令牌和代理配置保留，等待套餐就绪后重启验证。
- 本阶段没有新增真实 GPU 推理或付费写实化请求；尚未完成新入口下的资产下载验证。

验证：Ruff、shell 语法检查、新增 5 项凭据安全测试通过。整套 CPU 协议、队列、
失败恢复、图片供应商 MockTransport 与文件格式测试在主机正常进程权限下
**27 passed，1 项上游弃用警告，耗时 7.67 秒**。最初的沙箱测试在进程/套接字相关
等待处阻塞，已仅终止本轮自己的测试进程，未将该次运行报告为通过。

升级后操作及未完成验证见 [DEPLOYMENT.md](DEPLOYMENT.md#服务器直接运行-ngrok)：
启动 ngrok，确认真实连接后验证公网 health=200、无 Key=401、既有任务元数据和 SPZ
分段下载，再由独立电脑手动完成前端加载。无需为此重复付费生图。

## 2026-12-11：套餐升级后的服务器端 ngrok 公网验证

用户确认套餐升级后，复用数据盘已有的模式 600 私密配置和 HTTP 代理启动
`painting-world-ngrok`，客户端于北京时间 **12:08:00** 发布 HTTPS 入口。
本次不再出现 `ERR_NGROK_9009`；连接验证期间没有心跳超时或重连错误。
API 与 ngrok 保持运行，Cloudflare 会话未启动，没有修改系统代理或防火墙。
这里记录的是本次实测，不代表长期可用性保证。

使用既有已完成任务，通过公网入口执行只读检查，结果如下：

| 检查 | 实测结果 |
| --- | --- |
| `/api/health` | 200，model_ready=true、worker=idle；首次约 1.35 秒 |
| 不带 Key 读取任务或 SPZ | 均为 401 |
| 带 Key 读取任务和 metadata.json | 均为 200；元数据 20,050 字节 |
| SPZ Range `bytes=0-1048575` | 206，1,048,576 字节，与本地相同字节段逐字节一致 |
| 完整 SPZ | 200，70,084,813 字节，约 68.144 秒，SHA256 与 metadata 一致 |
| 完整下载后再次检查 health | 200 |

完整 SPZ SHA256：`3cacc7971fdd618e80df54d6b619f066f10a8ee9e8db5edf0d9f0be5e54a2d04`。
详细报告保存在数据盘 `logs/ngrok-public-20261211.json`，模式 600；其中包含实际入口
和任务标识，保持私密，不提交 Git。校验流式消费完整响应，没有再次生成或复制大资产。

检查了协作者仓库当前 `vite.config.js`：`FLASHWORLD_API_BASE` 指定代理目标，
`FLASHWORLD_API_KEY` 由 Node 注入，已有 `ngrok-skip-browser-warning: 1`。
因此此次切换只需更新前端私密 `.env.local` 中的地址、保留原 Key、重启 Vite。
服务器不需要笔记本 SSH/ngrok 中转；独立电脑的浏览器场景加载仍由用户手动验收。
本阶段没有新增 GPU 推理、付费写实化请求或模型代码变更，未重复 CPU 测试。

## 2026-12-12：方图及侧后覆盖追加验证

当前内部科研服务仍为 Lyra 2.0 DMD，普通任务采用 321 帧/90°/64 重建视图/GS 下采样
4，并使用受限 auto 尺寸以避免方图两侧各 112 像素复制条带。另完成 481 帧回望预设
真实主 API HTTP 流程，任务 3bc41d51b18d430a937be1c347d1a32d，1843200 GS、
29.3 MB SPZ，全部资产读取和完整校验通过。最初方图任务的 DA3 网格失败、保留视频
后的独立重建恢复与这次 HTTP 成功分开记录。

回望条件为 180°，重建估计仅约 142°；独立侧后方 PLY/SPZ 渲染仍有薄片、拉伸和
空缺，因此保持为可选实验，未证明完整全景或稳定优于 FlashWorld。全套 77 项 CPU
回归及 Ruff 通过；API 已恢复，原 ngrok 的健康、鉴权、任务和 4 KB Range 读取通过。
实际参数、资源限制、耗时、校验和与画质证据见
[Lyra 验证报告的方图追加记录](LYRA2_VALIDATION_REPORT.md#2026-12-12-下午方图条带及角度失配排查)。

随后用户的两条横幅回望任务因包装器错误设置 process_res=518 而重建失败。已恢复
704 横幅的原生长边设置、增加官方预处理器网格检查，并通过本机维护工具将两项
真实已生成视频恢复为新的 queued 任务。原失败行保留，正式 Worker 实际 CUDA
重建及 HTTP 全部资产下载校验通过；未重复 DMD 或收费写实化。最新 88 项 CPU
回归及 Ruff 通过，原公网入口鉴权与小范围读取正常。新 ID、耗时及校验和见
[横幅回望恢复记录](LYRA2_VALIDATION_REPORT.md#2026-12-12横幅回望失败与重建恢复)。

## 2026-12-14：古风单图与直接多图离线对照

按用户要求未启动 API/隧道。原图完成 MoGe、321 帧 DMD、ViPE/DA3、PLY/SPZ
流程；另以同一 Lyra DA3 重建权重直接输入原图及两张用户给定 GPT 视图，追加
三帧 DMD 控制与 GS 下采样 2/4 对照。全部 5 组真实重建和导出 reader/CRC/SHA256
检查通过，90 项 CPU 回归、Ruff 通过；所有实际模型/导出/渲染单逻辑 CPU、库线程
1、nice 10、串行 GPU，无额外收费调用。源码和权重 revision 保持固定。

单图视频 352.635 s，重建 95.415 s，编排 451.680 s（首帧 MoGe 另计）；GPU
采样峰值 78639005696 bytes，重建进程树 RSS 峰值 21101543424 bytes。较密三图
39.653 s、221760 GS；完整流程 1193280 GS。观察数量与相机估计不同，不作等质量
加速结论。DMD 后段已有画墙/折页，三图侧后方仍不稳定，导出成功不意味着几何达标。
真实视频、相机、参数、校验和、命令和限度见[完整实测报告](LYRA2_MULTIVIEW_TEST_20261214.md)。

## 2026-12-14：多图重建接口

新增 POST /api/generate/multiview，复用原单进程 GPU 队列及 SPZ/PLY/相机协议，
直接使用同一 DA3 重建权重；输入默认 2–8 张、合计 10 MiB、第一张为参考图，
不调用 DMD/ViPE 或收费图片服务。mode 持久化，旧任务缺省 single_image。
“回望实验”界面名称改为“大视角重建（实验）”，仍使用 trajectory=lookback。

隔离临时 loopback HTTP 实测三图成功：53.221 s 客户端端到端、47.857 s 后台编排，
221760 GS、SPZ 3410291 bytes，与离线同图密度 2 的 SPZ 字节一致；8 项资产下载、
真实 reader/CRC/SHA、4 KiB Range 206、兼容相机核对通过。模型阶段 GPU 采样峰值
14141095936 bytes、进程树 RSS 21101969408 bytes；单逻辑 CPU [127]、线程 1、nice 10。
94 项 CPU 回归、Ruff 通过。未重跑单图 DMD、未改生产数据库、未做公网或前端浏览器
验收；临时服务正常关闭，常驻服务保持关闭。详细命令及限制见
[多图 HTTP 验证](LYRA2_VALIDATION_REPORT.md#2026-12-14多图重建-http-接入)。

## 2026-12-14：古风提示词视频对照

用户要求只换 prompt。固定原图、seed 42、321 帧/90°、初始深度及相机，复用旧
视频为基线，完成新词 DMD 视频。实际条件数组、非 prompt 请求、部署锁、软件、
四次四步执行均核对一致；两段原生视频及并排成片完整解码，输出 SHA256 已记录。
新视频 CLI 295.299 s；GPU 采样峰值 79207333888 bytes、RSS 18874703872 bytes；
单 CPU [127]、库线程 1、nice 10。API 关闭，无收费调用或默认提示词修改。

新词消除了对照帧中明显的灰色顶面/室内墙角，视觉解释有改善；侧视山体仍偏薄片，
未验证 GS 或共享几何收益。本轮未运行 GS 重建，不能宣称完整 pipeline 成功。
完整参数、两版 prompt、视频与结论范围见
[提示词单因素对照](LYRA2_PROMPT_ABLATION_20261214.md)。

## 2026-12-15：离线固定几何的 GS 古风颜色基线

已实现并真实执行 scripts/optimize_gaussian_appearance.py。使用用户 test1.png
作为风格参考、已有 e8862bba… 写实 GS 作为底座，冻结官方 VGG16 特征，优化 SH0
颜色。没有图像生成专家、重新写实化或 DMD/DA3 推理。最终导出 1193280 点 PLY/SPZ，
所有非颜色字段及点序不变，独立重载两种格式核对；81 个渲染视角 alpha 与 expected
depth 最大差均为 0。交付三组真实 GS 对照、独立保留相机图和连续视频，非二维后处理。

20 步检查后，600 / 1000 步优化分别 7.161 / 14.709 s；含准备/导出/预览的 CLI
进程树 34.038 / 40.264 s，峰值 GPU 1369440256 / 1786773504 bytes、RSS
2522550272 / 2560393216 bytes。单 CPU [127]、库线程 1、nice 10。97 项 CPU 回归、
Ruff 通过；生产 API/Worker 未变，不重复无关 HTTP 推理，服务保持关闭。

观察到纸色/墨色及纹理变化，原画皴法、树叶和建筑线条尚未充分迁移。损失与内容
保真存在权衡，未建立最终高质量风格重建结论。完整参数、固定权重 SHA、复现命令、
文件及限制见[基线实测报告](GS_APPEARANCE_BASELINE_20261215.md)。

## 2026-12-16：共享几何古风外观服务与前端交接

新增认证style/options及jobs/{photoJobId}/stylize，先写实GS再风格化、gamma默认
balanced=.75，范围.3–.95；保留原单图/多图及FlashWorld回退。真实StyleID+GS队列
704×480默认/自定义.65与512×512三次通过，约148.463/149.597/128.606秒；各自又经
真实loopback TCP单worker下载全部资产并校验SHA、401与206。未调用收费接口或重跑
DMD/DA3。110项CPU回归及Ruff通过；失败尝试和父命令中断记录保留。

PLY/SPZ冻结几何/透明度/点序，提供双RGBA8颜色表和交互manifest。前端建议左键拾取
后固定三维软球混色，首版禁用无共享索引的LoD；笔记本实现与FPS未验收。生产API仍
关闭，临时服务已关闭。设置、计时/显存范围、命令和限制见
[双外观API实测](DUAL_APPEARANCE_API_VALIDATION_20261216.md)，实施交接见
[前端Codex Prompt](FRONTEND_DUAL_APPEARANCE_CODEX_PROMPT.md)。

## 瘦高图重复条纹：整图仿射预处理修正

用户要求保留整张图，明确选择横纵独立缩放。原写实任务e3f80266…的640×1040图片，
旧路径缩放315×512，再左右复制98/99列；输入图和视频0/160/320帧已实际查看，
条纹先于视频出现，视频把它解释为墙状结构。新策略为full_image_affine_resize_v2：
整图直接512×512，sx=.8、sy=.4923076923，相对横向展宽1.625倍；无crop、无pad、
保留面积100%。已查看新输入图，未再出现原两侧复制色条。不能据此保证生成几何。

auto尺寸仍仅512×512/704×480，新增EXIF方向一致处理。仿射矩阵也作用于假设源K；
生产深度路径则继续对精确同一预处理像素估计MoGe相机，不套用旧补边K。新增测试覆盖
瘦高、超宽、方图、普通横图、完整图边界映射、独立sx/sy、像素边缘非复制和EXIF。
116项CPU回归与Ruff通过。`/api/preprocess`仍保持字节透传，不改变Stage1/FlashWorld。

真实测试仅运行原瘦高写实图的GPU MoGe首帧深度及相机/轨迹准备，没有重跑DMD、DA3、
GS外观拟合或收费API，没有下载。CPU[127]/线程1/nice10；MoGe加载7.430s，推理2.135s，
PyTorch allocated峰值2869897216 bytes，reserved3024093184 bytes；有效深度像素169396。
证据位于数据盘 `assets/lyra2_validation/affine-preprocessing-20261217/lyra-depth` 和
`lyra-inputs`，源历史文件未改。历史证据里的MoGe provenance仍沿用旧文案“padded”，
本次preprocessing明确padding_mode=none；已将新代码文案改为preprocessed。

执行方法：source scripts/lyra2_env.sh 后，以该任务upload.png分别调用
scripts/estimate_lyra2_depth.py（--resolution 512,512 --device cuda），再将depth.json
传给scripts/prepare_lyra2_inputs.py的--depth-report（--resolution 512,512 --frames 81）。
确认队列空闲后短暂停止本项目API释放worker，深度验证结束恢复API，ngrok保持运行。
此次验证只证明新输入、首帧深度和准备阶段兼容，尚未验证完整新视频/GS画质收益。

## 2026-12-17 写实化小图超分

本地 Windows、Python 3.10、PyTorch 2.4.0+cu121、PyWavelets 1.8.0、OpenCV 4.11。
真实加载 [v0.2.1 x2plus 权重](THIRD_PARTY.md)，CPU 单线程、FP32、整图推理。
Stage 1 服务通过 `httpx.MockTransport` 接收模拟的供应商响应，未发外部生图请求。

| 检查 | 结果 |
|---|---|
| 474×230 PNG | 三张参考图均为 948×460，db4 三级，PNG 合计 1,445,257 字节，每次仅发出一个模拟请求 |
| 同图两次服务调用 | 含进程启动、超分、参考图和模拟响应分别为 19.687 s、29.469 s。每 50 ms 采样，子进程 RSS 峰值分别为 894,283,776 和 894,455,808 字节 |
| 与同一画作先前 CUDA 超分结果对照 | 8 位 RGB 通道最大绝对差 1，平均绝对差 0.03343 |
| 奇数尺寸与大图 | 129×65 → 258×130，1133×893 跳过超分后为 1024×807 |
| 2 秒超时 | 真实子进程已退出，服务报 504，并发锁释放，模拟供应商调用次数为零 |

`python -m pytest tests/test_super_resolution.py` 通过 10 项。Windows 缺少 Linux
`fcntl`，完整 API 与队列套件无法直接收集。另在 Python 3.13 测试进程内模拟
`fcntl`，运行 `test_api.py::test_image_services_require_auth_and_file`、
`test_image_translation.py` 和 `test_image_services_cli.py` 中无需启动 Stage 2
子进程的 15 项，全部通过。改动范围的 Ruff 和下载脚本的 `bash -n` 通过。
本次未在 Linux 服务器部署或重新下载权重，未验证文件锁、队列重启、真实供应商或
3D 输出。CPU 与 CUDA 结果接近只说明这张图的超分实现一致，生成纹理可能偏离原画。

准备好服务器配置和权重后，可离线复查三张参考图的尺寸与处理记录。以下命令只调用
参考图处理函数，不连接供应商。

```bash
source scripts/runtime_env.sh
python - /path/to/painting.png <<'PY'
import asyncio
import sys
from pathlib import Path
from backend.core.config import Settings
from backend.services.image_translation.service import prepare_references

data = Path(sys.argv[1]).read_bytes()
files, meta = asyncio.run(prepare_references(data, Settings()))
print(meta)
PY
```

2026-12-18 复查时将超分子进程的读取顺序调整为先接收限长 RGB，再校验权重，
避免权重异常时提前关闭管道。用 512×512 输入和损坏的权重验证返回 503，
未请求供应商。上述 10 项独立测试、15 项模拟文件锁的测试和 Ruff 再次通过。
同一 474×230 样图经真实 CPU 超分和一次模拟供应商请求耗时 30.172 秒，
子进程采样 RSS 峰值 894,427,136 字节，三张 PNG 的 SHA-256 均与调整前一致。

## 2026-12-19：最新三组双外观GS Demo视频

直接重载三组已完成任务的scene.spz/painting.spz，不运行生成模型或收费接口：
fb8af97dc22347e08556be96dbbbccf8（4730880核）、430d31778f064109b813badcc464cef1
及428aabd4ad414d95886e446d3334eb9e（各3625216核）。输入SPZ按manifest验证SHA，
解码后两套位置、尺度、旋转和透明度torch.equal通过，渲染时共享几何仅换颜色。

复用各任务lyra/scene_cameras.npz内重建相机，不强行将DMD条件轨迹当作最终相机。
平移线性插值、旋转SLERP，原路径范围内取241帧、24FPS。每组输出photo/painting
单独视频、并排side-by-side，以及写实正向→终点原位硬切古风→原路返回的roundtrip。
单程10.042s，往返20.083s；独立渲染1056×720或768×768（原生相机尺寸1.5倍，
同步放大K），并排加36px英文标题栏。不是对生成视频或二维目标图拼接冒充GS。

12个MP4全部ffprobe核对帧数、尺寸、帧率，并经FFmpeg完整解码无错误、SHA256记录。
只人工抽查一张并排中间帧，未大范围审片。不能据此宣称所有视角无伪影，也未执行
新的直线前进轨迹；沿既有近90度orbit的实际估计相机渲染可减少越出重建覆盖范围。

输出位于数据盘assets/lyra2_validation/demo-latest-three-20261219，子目录按任务前8位
命名，manifest.json记录源任务、轨迹、相机hash、实际参数和每个视频校验信息；
demo-videos.zip含12个MP4及说明/元数据，83308497 bytes。无生成资产入Git。
CPU[127]/库线程1/nice10，按场景串行GPU渲染，编码子进程同样继承单核亲和性；
本次未采集完整峰值显存与精确运行时，不作为性能基准。开始前确认队列空闲、GPU无
计算进程、数据盘挂载/空间可写；短暂停API防止争用，结束自动恢复，health=200、
queued/running=0、GPU无遗留计算进程。Ruff及diff检查通过，无生产接口代码修改。

复现：source scripts/lyra2_env.sh后运行scripts/render_dual_demo.py，传--root专用数据根、
--output新建的assets/lyra2_validation目录、--jobs上述三个完整ID。脚本拒绝覆盖已有
输出，新增独占api.lock、GPU空闲和数据盘空间检查；运行前需协调停止本项目API。

## 2026-12-19：三组Demo前进深入版及无边框并排

对同三组任务再次直接渲染GS，新增--trajectory forward：从实际重建首相机出发，
固定朝向和焦距，沿光轴向前平移，距离为首视图可靠中心期望深度P25的20%，用
smoothstep缓动。实际名义距离fb8af97d为2.160276、430d3177为4.580059、428aabd4为
4.892564（均非米）。这是保守的自定义路径，不是原orbit轨迹，也非碰撞检测导航。
并排画面取消36px标题栏及全部文字和外边距，左写实、右古风，内容铺满；原orbit
输出保留不覆盖。往返版仍为写实深入→同相机终点硬切古风→沿原路返回。

输出assets/lyra2_validation/demo-forward-clean-20261219，每组独立写实/古风、并排、
往返共12个MP4，24FPS，241/482帧和尺寸/完整解码/SHA全部通过；另核对相机朝向/
K固定、位移长度符合记录、并排与独立视频同高无额外标题栏。仅查看一个终点样本，
没有大范围审片。forward-demos.zip为28793246 bytes，含视频及说明/元数据。
CPU[127]/线程1/nice10，独占api.lock按场景串行渲染，无新增模型生成/收费调用。
结束后API恢复health=200、GPU无遗留计算进程；Ruff和diff检查通过。
