# API 调用约定

API 支持服务端选择 `flashworld` / `lyra2_dmd`，上传、轮询和下载协议保持兼容。
本机按用户明确要求启用 Lyra 团队内部科研试用；这不代表质量门槛已通过。
真实 HTTP 验证及质量限制见 [Lyra 验证报告](LYRA2_VALIDATION_REPORT.md)。

本地 Base URL：`http://127.0.0.1:8000`。公网 Base URL 由当前 Quick Tunnel 输出，
只在私下会话交付，不能硬编码或提交仓库。所有路径相对于同一个 origin。

除 `/api/health` 外，所有 `/api/*` 请求必须携带 `X-API-Key`。使用 HTTPS 传输公网
凭证。长期 key 由可信应用服务器持有，不能放入公开浏览器 JavaScript；CORS 并不能保密。
当前单 key 服务不实现用户间资产隔离。自动文档 `/docs`、`/openapi.json` 可直接打开。

## GET /api/health

无需认证，200 表示 HTTP 在线，示例：

```json
{"status":"ok","model_ready":false,"model":"lyra2_dmd","worker":"idle","supervisor_alive":true,
 "queue":{"queued":0,"running":0,"capacity":3}}
```

首次任务前模型尚未加载。worker busy 不妨碍健康检查和状态查询。
健康响应不公开 GPU 型号、服务器路径或进程详情。

另含 `capabilities.multiview`：`enabled`、`min_images`、`max_images`、
`max_total_upload_bytes`。目前默认 2–8 张、合计 10485760 bytes；以运行中响应为准。
FlashWorld 默认服务的 enabled=false，不提供该重建入口。

## POST /api/preprocess

需 X-API-Key，上传 multipart 文件字段 image，限制与 generate 使用同一份 Settings。
检查实际 JPEG/PNG 内容、像素可解码性、尺寸和体积后，HTTP 200 **原字节返回**。
Content-Type 为实际编码对应的 image/png 或 image/jpeg；不修改 EXIF、像素、尺寸、
元数据，不进行小波/边缘算法或外部调用。后续 generate 仍自行规范化输入。

## POST /api/realistic

同样接收 multipart image，需 X-API-Key。默认对长边 ≤ 512 像素的画使用
Real-ESRGAN ×2，更大的画只在长边超过 1024 时等比缩小。用同一张处理后的图
准备输入参考图、小波结构图和融合边缘图，按此顺序
调用服务端配置的 /images/edits 供应商；成功 HTTP 200 返回 RGB PNG 二进制，
Content-Type 为 image/png，不返回 URL、base64 或任务 JSON。

服务端 .env 配置 IMAGE_API_BASE_URL、IMAGE_API_KEY、IMAGE_MODEL；默认 quality=medium，
整个流程默认超时 180 秒。每次只允许一个写实化请求，并发占满返回 429 / Retry-After: 30。
供应商未配置或依赖缺失返回 503。需要超分时若权重缺失、校验或推理失败，
会在调用供应商前返回 503。供应商失败或非法结果为 502，含超分的整体超时为 504。
错误 JSON 使用 detail，隐藏供应商响应正文与凭证。**不自动重试可能已计费的请求**。
浏览器取消不保证供应商取消。CPU 处理与异步网络不占用 FlashWorld GPU 队列。

前端约定见 [独立前端仓库 API.md](https://github.com/sfgg662/Image-Processing-Frontend/blob/master/API.md)，
部署和测试说明见 [IMAGE_SERVICES.md](IMAGE_SERVICES.md)。

## POST /api/generate

multipart/form-data：

| 字段 | 类型 | 默认 / 说明 |
|---|---|---|
| image | 文件，必填 | 真实 JPEG/PNG 内容，MIME image/jpeg 或 image/png；≤10MiB，最短边≥64，≤24M 像素；不接受动画 |
| prompt | string | 空字符串；≤2000 字符，描述实际风景 |
| seed | integer | 42，范围 0…4294967295 |
| trajectory | enum | landscape / lateral / forward / orbit；Lyra 另支持 lookback；省略时使用模型的服务端默认值 |

输入会应用 EXIF 方向、移除元数据并转 RGB PNG；原始上传字节另存于私有任务目录。
FlashWorld 再中心裁剪/缩放至 704×480；新部署的 Lyra 基线等比缩放并边缘填充至
704×480、生成 161 帧。本机在 2026-12-12 选择 321 帧、90° 环绕、auto 尺寸的科研
试用配置，方图为 512×512；具体设置以任务 metadata 为准。
模型和帧数由服务端配置，不能在上传时指定。
Lyra 另有受限的服务端探索角度、重建视图数与 GS 下采样参数，实际设置记录在每个
任务的 metadata.parameters（含实际分辨率、DA3 process_res）；不可从前端传任意上游参数。显式 trajectory 始终优先，
省略时 Lyra 使用 LYRA2_DEFAULT_TRAJECTORY，FlashWorld 仍使用 landscape。
LYRA2_RESOLUTION=auto 会在既有 704×480 与方形 512×512 中选择填充较少的形状，
实际尺寸与填充仍记录在 metadata。它不能保证所有长宽比均无人工边缘。

Lyra 的实验 lookback 预设固定采用 481 帧、128 个重建观察、GS 下采样 4；沿初始
方向前进 0.6 个名义深度，同时平滑转向 180°。这是回看已有位置，不等于绕到每个
物体背后；没有碰撞检查。该预设只对单次请求生效，不替换默认 90° 环绕。
FlashWorld 请求 lookback 返回 422。实际效果与已执行记录见 Lyra 验证报告。
输入应已完成写实化，不执行山水画转照片。

成功立即返回 202：`{"job_id":"32位小写十六进制ID","status":"queued"}`。
队列有界，只有一个 GPU 推理进程；不把长推理挂在一个 HTTP 请求上。

```bash
read -rsp 'API key: ' FLASHWORLD_API_KEY; echo
export FLASHWORLD_API_KEY
export API_BASE='http://127.0.0.1:8000'
curl --fail-with-body -H "X-API-Key: $FLASHWORLD_API_KEY" \
  -F 'image=@landscape.jpg;type=image/jpeg' -F seed=42 -F trajectory=landscape \
  "$API_BASE/api/generate"
```

## POST /api/generate/multiview

需 X-API-Key，只在当前服务器选择 Lyra 时可提交。multipart 使用重复的 `images`
文件字段，默认 2–8 张实际 JPEG/PNG，按提交顺序保留。第一张为参考图，其余是同一
场景的补充视角；原图计入张数。单张尺寸限制与 `/api/generate` 相同，所有图片字节
总和共享 `FLASHWORLD_MAX_UPLOAD_BYTES`（默认 10 MiB），请求体额外只允许 64 KiB
的 multipart 开销。逐图验证、统一规范化，原字节私有保留；任一非法图使整次请求失败。

只接受 images 字段；不要提交 image、prompt、seed、trajectory、相机或内部路径。
图片应为分开的视图，不能把拼接的三联图当三张观测。后台不会替用户生成多视图。
成功返回与单图相同的 202 JobAccepted，共享队列、GPU Worker、时限、鉴权和资产保留。
401/413/415/422/429/503/507 的含义与已有接口一致；队列满时 Retry-After: 30。

```javascript
const body = new FormData();
for (const file of orderedViews) body.append('images', file);
// 应经现有可信 Node 代理注入 X-API-Key；浏览器不持有长期 Key。
const response = await fetch('/api/generate/multiview', {method: 'POST', body});
```

该模式直接使用固定版 Lyra DA3，两次推理估计相机并重建；不调用 MoGe、DMD、ViPE
或写实化供应商。密度为独立设置 `LYRA2_MULTIVIEW_GS_DOWN_RATIO=2`（可选 2/4），
不继承 lookback。`LYRA2_MULTIVIEW_MAX_IMAGES` 默认 8、允许 2–16；修改属服务器配置。
分辨率策略沿用 LYRA2_RESOLUTION，以参考图决定整组统一尺寸，不裁切原构图。
少量未标定生成图不保证真实几何、背面完整性，也不保证与另一写实 GS 共用几何。

轮询仍为 `/api/jobs/{job_id}`，`mode=multiview`。返回同名 SPZ/PLY、metadata、
preview、input 和三张 view PNG，沿用现有查看器；`preview.mp4` 是最终 GS 的相机
插值渲染，不是视频生成结果或额外观测。metadata 中 `parameters.input_views` 表示
真实输入张数，`parameters.preview_render_frames` 表示预览帧数；`dmd=false`，
`dmd_executions=[]`。相机仍使用兼容的 OpenGL C2W 字段，来源为 DA3 估计；其内参
对应实际处理后的预览尺寸，物理尺度、方向和真实标定保持未知。

## “大视角重建（实验）”名称

前端原“回望实验”显示名称改为“大视角重建（实验）”，单图请求仍发送
`trajectory=lookback`，兼容已有客户端、历史记录和恢复工具。它是前进 0.6 个名义
深度并回转 180°，固定 481 帧、128 重建视图、GS 下采样 4；不是完整全景承诺。
它只属于单图模式，多图模式不显示/发送视频轨迹选项。

## GET /api/jobs/{job_id}

200：status 为 queued/running/completed/failed，stage 为实际阶段或 null，
created_at/updated_at 为 Unix 秒。阶段包括 starting、loading_model、preprocessing、
inference_and_preview、exporting、validating；Lyra 还包括 video_generation、
pose_estimation、gaussian_reconstruction，不提供虚构的百分比。
`model` 是入队时持久化的模型名；没有该字段的历史请求视为 FlashWorld。
`mode` 为 single_image 或 multiview；旧记录没有 mode 时解释为 single_image。
多图任务的 model 仍为 lyra2_dmd，以保持部署与旧查看器兼容，实际分支以 mode 和
metadata.parameters.dmd 为准，不可由模型名推断执行过 DMD。

completed 示例（省略时间字段）：

```json
{"job_id":"…","status":"completed","stage":null,"model":"flashworld",
 "assets":{"spz":"/api/assets/…/scene.spz","ply":"/api/assets/…/scene.ply",
 "metadata":"/api/assets/…/metadata.json","preview":"/api/assets/…/preview.mp4"},
 "error":null,"expired":false}
```

另有 input、view_start、view_input、view_end 图像。用 `API_BASE + assets.spz` 下载，
下载同样需要 key。不要把返回路径当作 GPU 主机文件路径。

Lyra 的 preview 和视图 PNG 来自最终 Gaussian 场景渲染。DMD 观测视频、深度、
条件相机及重建相机保存在私有任务目录，不新增公开下载路径。metadata 的旧兼容字段
`camera.generation_input_c2w_exported` 在 Lyra 中表示导出 GS 的首个重建参考相机
（OpenGL C2W），不是 DMD 条件相机；来源另有明确标记，生成到重建的未知变换为 null。
Lyra 按任务启动独立环境并释放 CUDA，空闲时 `model_ready=false` 正常；HTTP health
及队列仍可用。既有 161 帧任务约 6 分钟，本机 321 帧减点测试约 7 分钟；排队另计。
客户端应持续轮询并恢复临时查询断线，不能因此重复提交。

failed 的 error 包含 code/message，不含 traceback/内部路径；错误码包括
out_of_memory、generation_failed、timeout、worker_exited、interrupted。
失败会回收模型进程；后续任务可重新加载。默认时限 1800 秒包含冷加载与资产导出验证。
客户端停止轮询不会取消服务器任务；当前未提供取消接口。

## GET /api/assets/{job_id}/{filename}

completed 后可下载结果清单中的资产。SPZ/PLY 为 application/octet-stream，
JSON 为 application/json，预览视频 video/mp4，PNG 为 image/png。
流式响应支持 HTTP Range，使用私有 no-store 缓存策略。
只能使用清单中的固定文件名；上传原文件、任意路径、符号链接不可下载。

默认超过 7 天或终态资产总量达到清理阈值后可能过期。状态仍可查，expired=true、
assets={}，旧资产 URL 返回 410。请及时下载。

## 错误状态

| HTTP | 含义 |
|---|---|
| 400 | 非法请求头或无法解析的 multipart |
| 401 | key 缺失或错误，在读取上传体前拒绝 |
| 404 | 未知任务、非法 ID、无权访问的文件路径或资产尚未完成 |
| 410 | 资产已过期 |
| 413 | 文件/流式请求体超过限制 |
| 415 | 不支持的声明 MIME 或实际图片格式 |
| 422 | 损坏图片、图片尺寸、seed/prompt/trajectory 不合法 |
| 429 | 等待队列已满，Retry-After: 30 |
| 502 | 写实化供应商失败或生成图片无效 |
| 503 | 调度线程不可用，需管理员检查 |
| 504 | 写实化超时；禁止自动重试付费请求 |
| 507 | 可用磁盘容量低于配置阈值 |

认证通过后具体任务错误通过 failed 状态传达，不用 HTTP 500 冒充长任务进展。

## 完整客户端

客户端只需 Python 3.10+ 和 `httpx numpy plyfile`，不需要 GPU 或下载模型：

```bash
python -m pip install httpx numpy plyfile
python scripts/test_api.py --base-url "$API_BASE" --image landscape.jpg \
  --output ./downloaded-scene --trajectory landscape --seed 42
```

脚本自动检查健康与错误 key、提交、轮询、下载所有资产，校验 SHA256/字节数，
用 plyfile 读取 PLY、完整解压 SPZ 检查 gzip CRC/头部与 Gaussian 数量；安装 spz 时还
调用完整 SPZ reader。服务器生成阶段始终使用完整 SPZ reader。
凭证来自 FLASHWORLD_API_KEY 或 `--key-file`（只包含 key 的私密文件），不会写入结果。

`--job-id ID` 可验证重启后的旧任务，避免重复推理；`--trust-env` 才使用现有代理环境。
返回相对路径拼接当前 Base URL，因此本地及公网使用同一客户端。

## 共享几何双外观（2026-12-16）

默认前端应按 `realistic → generate(写实图) → jobs/{photoJobId}/stylize(原画)` 顺序调用。
保留单图/多图入口；不再默认独立重建原画。收费写实化仍需显式操作且不自动重试。

`GET /api/style/options` 需要鉴权，返回可用模型、gamma 范围 `[0.3,0.95]`、默认
balanced `0.75`、faithful `.9` / painterly `.5` / strong `.3` 等预设。较高 gamma
保留更多内容 query，只是参数倾向，不能保证语义完全不变。

`POST /api/jobs/{photoJobId}/stylize` 需要鉴权，multipart 仅接受：

| 字段 | 含义 |
|---|---|
| painting | 原画 PNG/JPEG，沿用原上传体积、尺寸和安全检查 |
| gamma | 可选有限浮点数，默认0.75，范围0.3–0.95 |

返回202及独立 job_id。源必须是未过期、已完成、保留视频和重建相机的单图 Lyra
任务，暂支持704×480和512×512；multiview/未完成/历史FlashWorld/过期源返回409
，不支持的尺寸同样在入队前拒绝。队列满429，磁盘不足507，监督器不可用503。
不接受内部文件路径、模型、恢复选项或任意模型超参数。源快照与清理共用锁，复制后
独立于源任务保留期，源目录不变；每个派生任务按现有策略单独过期。

沿用 `GET /api/jobs/{id}`，新模式为 appearance，增加 source_job_id 和 gamma；旧任务
字段可空。阶段为 keyframe_selection、keyframe_stylization、appearance_optimization、
appearance_export。不提供虚构进度。使用同一个持久化队列、单独占GPU进程组、超时与
重启恢复。完整报告及模型路径只保留在服务器，不经状态接口公开。

完成后 assets：spz/ply/metadata/preview 为写实基础资产，painting_spz/painting_ply/
painting_preview 为古风；appearance_manifest、photo_colors、painting_colors 用于局部
交互。继续从返回的相对URL认证下载，支持Range。manifest 中相对文件名仅在该job的
allowlist中解析；未完成任务不得读取半成品。

颜色表为基础SPZ解码顺序的N×RGBA8，A=255占位不参与透明度，RGB是已解码SH0
颜色（不附加sRGB变换）。包内校验PLY全部非颜色字段，以及两SPZ位置/尺度/旋转/
透明度/点序完全相等；另检查PLY→SPZ位置误差。manifest附文件大小和SHA256。
前端必须确认其解码器保留原始核ID，禁止把排序/LoD索引误作颜色索引。

gamma 调整只新增派生任务，不重复写实化/视频/几何重建。浏览器整体切换和局部穿越
使用两套颜色混合，不需要新任务。三维球半径以稳健场景对角线为基准，未知物理尺度
为null；方案、渲染器限制与完整实施步骤见
[前端Codex Prompt](FRONTEND_DUAL_APPEARANCE_CODEX_PROMPT.md)。前端在另一台机器，
该文档是交接，不能当作浏览器实现或笔记本性能验收。
