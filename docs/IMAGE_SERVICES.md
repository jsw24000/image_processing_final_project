# 交接模块接入与前后端闭环

接收日期：2026-12-08。队友的 handoff_backend v1.1 已整理到
`backend/services/image_translation/`。部署不依赖原解压目录，原压缩包和目录均加入
`.gitignore`，其中 `.env` 不得提交。原 ZIP 的 SHA256：
`e4a1c96f07eeaa444c1a1e8c9c174a9bb86a200f9f86e42d56eb8a50f156e067`。

2026-12-12 的前端查询 500 与写实化 502 排查见
[网络与供应商故障记录](NETWORK_TROUBLESHOOTING.md)。原画后台任务已完成；前端不能
把单次状态查询断线当作模型失败。供应商日志新增分阶段异常类型，仍不自动重试付费请求。

## 模块与接口

- processing.py 保留队友的小波、边缘、参考图与提示词算法，仅用于写实化内部。
- provider.py 调用 OpenAI-compatible multipart image edits，兼容 base64/HTTPS
  图片响应。下载不携带供应商密钥，不跟随重定向或下载私网地址，限制响应体积。
- service.py 管理校验、Settings、参考图处理、异步请求、并发限制与安全错误。
- super_resolution.py 负责启动和回收独立 CPU 子进程，realesrgan.py 只在子进程中加载模型。
- backend/api/image_handlers.py 管理上传和 HTTP 响应，复用既有鉴权与流式请求体限制。

`POST /api/preprocess` 校验并保留源文件每个字节；JPEG 返回 image/jpeg，PNG 返回
image/png。原图、EXIF、尺寸、像素和元数据均不改变，不调用生图供应商。

`POST /api/realistic` 先校正 EXIF 方向，把透明像素合成到白底，再按原画长边选择处理方式。

| 原画长边 | 参考图处理 | 示例 |
|---|---|---|
| ≤ 512 px | 直接用 RealESRGAN_x2plus 放大 2 倍 | 474×230 → 948×460 |
| 513–1024 px | 保持尺寸 | 800×600 → 800×600 |
| > 1024 px | INTER_AREA 等比缩到长边 1024 | 1133×893 → 1024×807 |

参考图依次为处理后的输入图（保留文件名 `original.png`）、小波结构图和融合边缘图。
三图同尺寸。后两图都从第一图生成，分别使用 Lab 亮度 db4 最多三级重建
（0.8/0.5/0.2）和多尺度 Canny。超分结果直接使用，不与原画混合。
CLAHE 和边缘感知重建默认关闭。三图只提交一次，响应为 RGB PNG 二进制。

```text
原画分支：painting → preprocess → generate → jobs → assets.spz → Spark
写实分支：painting → realistic → preprocess → generate → jobs → assets.spz → Spark
```

两条 3D 任务仍由唯一 GPU Worker 排队执行。直接 /api/generate 不依赖写实化服务。
协议闭环不代表准确几何、原画输入的最佳画质或完整 360° 世界。

## 安装与服务端配置

已有独立环境只新增 PyWavelets 1.8.0，继续使用 opencv-python 4.12.0.88，不叠加
opencv-python-headless，不升级 NumPy、PyTorch 或系统 CUDA。新安装由 pyproject 管理。

```bash
source scripts/runtime_env.sh
python -m pip install -e '.[test]'
python -m pip check
```

### 准备 Real-ESRGAN 权重

使用 `scripts/setup_env.sh` 已安装的 PyTorch。部署时在有写权限的独立数据盘执行
`bash scripts/download_realesrgan.sh`，从官方 v0.2.1 发布页下载约 64 MiB 的
`RealESRGAN_x2plus.pth` 到 `$FLASHWORLD_DATA_ROOT/models/`。脚本核对 SHA-256，
已有文件只校验。也可以用 `FLASHWORLD_IMAGE_SR_WEIGHTS` 指定已下载文件的绝对路径。

运行时离线校验同一份权重，以单线程 CPU 子进程执行推理。总超时包括启动进程、
超分、生成参考图和供应商请求。超分未完成就超时会终止子进程。需要超分但权重
缺失、校验失败或推理异常时返回 503，不向供应商发请求。大图不加载模型。
可显式设置 `FLASHWORLD_IMAGE_SR_ENABLED=false` 恢复原先的小图处理方式。
超分可能补出原画中不存在的纹理，实测耗时和限制见 [验证报告](VALIDATION_REPORT.md)。

### 服务配置

在项目根目录私密 .env（权限 600）配置：

```dotenv
IMAGE_API_BASE_URL=https://your-image-provider.example/v1
IMAGE_MODEL=your-image-model
IMAGE_API_KEY=your-private-provider-key
FLASHWORLD_IMAGE_QUALITY=medium
FLASHWORLD_IMAGE_TIMEOUT_SECONDS=180
FLASHWORLD_IMAGE_SR_ENABLED=true
```

IMAGE_API_KEY 只用于服务器向生图供应商认证，FLASHWORLD_API_KEY 则用于可信客户端
向本后端认证，二者不能混用。启动脚本自动导出 .env，Settings 也可直接读取。
队列为空时执行 `bash scripts/services.sh restart api` 加载新配置，无需重启 Tunnel。
未配置供应商时 preprocess 和直接 generate 仍可用，realistic 明确返回 503。

整个写实化流程默认超时 180 秒，一次只接受一个请求；并发占满为 429，错误供应商
响应为 502，未配置/缺依赖为 503，超时为 504。错误正文脱敏，不自动重试可能计费的
请求，客户端中止也不保证供应商取消。所有输入输出使用同一份 Settings 图片限制。

## 独立前端接入

前端仓库：[sfgg662/Image-Processing-Frontend](https://github.com/sfgg662/Image-Processing-Frontend)，
已审阅版本为 `470baa8846184032200f66974f943d762a8fc627`。其 API 路径、image 字段、
job_id、状态及 assets.spz 已匹配本次实现，无需改前端请求协议。

协作者在前端仓库根目录的私密 .env.local 配置：

```dotenv
FLASHWORLD_API_BASE=https://current-backend-base.example
FLASHWORLD_API_KEY=the-private-backend-key
```

Base URL 不带 /api 或 /docs；变量名是 FLASHWORLD_API_BASE。运行 `npm ci` 和
`npm run dev`，打开本机 Vite 地址（通常 127.0.0.1:5173）。Node 开发代理注入
X-API-Key，浏览器不保存供应商密钥或长期后端密钥，无需开放 GPU 服务 CORS。
代理只在 dev 服务中生效，生产 dist 仍需可信应用代理，禁止把 Key 打进公开 JS。
代理等待时间应大于服务器写实化总超时；本机当前为 600 秒，可让代理等待 660 秒。
不要自动重试付费 POST。服务器直接运行 ngrok 的安装、令牌配置与启停见
[DEPLOYMENT.md](DEPLOYMENT.md#服务器直接运行-ngrok)，所有协作者仍使用同一个实际公网入口。

前端 Spark 查看器目前固定初始相机，后续应读取 metadata.json 的
camera.generation_input_c2w_exported 和 generation_input_intrinsics_pixels。
API/资产验证不等于完成浏览器画面与初始视角的人工验收。

## 验证与复现

CPU 测试使用模拟供应商与测试 Worker，验证协议、错误与安全边界，不能作为真实
供应商或真实 GPU 推理成功的依据：

```bash
source scripts/runtime_env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

免费原画分支的真实 HTTP / GPU 验证：

```bash
python scripts/test_image_services.py --base-url http://127.0.0.1:8000 \
  --image /path/to/painting.png --output "$FLASHWORLD_DATA_ROOT/assets/image-services-test"
```

获得用户对具体外部服务和费用的明确授权后，才可添加 --realistic，调用一次可能
计费的真实写实化请求，再经既有 GPU 服务生成资产并下载验证。CLI 不自动重试；
失败后可在同一输出目录添加 --resume，复用保存的图片、任务 ID 和已完成验证的分支。
供应商若已接受但没返回图片，不能为重试而盲目再次请求，应先确认计费情况。
CLI 会在发出请求前记录 provider_request_started；若没有保存的图片，--resume 会拒绝
再次请求供应商，避免把断线或超时转化为重复计费。

脚本核对原图字节透传、HTTP 状态和资产 SHA256，完整读取 PLY 与 SPZ，并统计健康
响应延迟。真实数据和日志只存数据盘；实测结果见 VALIDATION_REPORT.md。
交接包 realistic_example.png 仅是交付样例，不能冒充本次新供应商调用成功的证据。
