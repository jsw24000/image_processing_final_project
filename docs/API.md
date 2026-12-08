# API 调用约定

本地 Base URL：`http://127.0.0.1:8000`。公网 Base URL 由当前 Quick Tunnel 输出，
只在私下会话交付，不能硬编码或提交仓库。所有路径相对于同一个 origin。

除 `/api/health` 外，所有 `/api/*` 请求必须携带 `X-API-Key`。使用 HTTPS 传输公网
凭证。长期 key 由可信应用服务器持有，不能放入公开浏览器 JavaScript；CORS 并不能保密。
当前单 key 服务不实现用户间资产隔离。自动文档 `/docs`、`/openapi.json` 可直接打开。

## GET /api/health

无需认证，200 表示 HTTP 在线，示例：

```json
{"status":"ok","model_ready":false,"worker":"idle","supervisor_alive":true,
 "queue":{"queued":0,"running":0,"capacity":3}}
```

首次任务前模型尚未加载。worker busy 不妨碍健康检查和状态查询。
健康响应不公开 GPU 型号、服务器路径或进程详情。

## 图片处理占位接口

`POST /api/preprocess` 和 `POST /api/realistic` 接收 `multipart/form-data` 的 `image` 文件字段，均需 `X-API-Key`。当前两个路由分别由 `preprocess()` 和 `realistic()` 提供，收到有效请求后返回 HTTP 501 和包含 `detail` 的 JSON，处理算法与生图模型调用尚未实现。未来成功响应需要返回图片二进制并设置 `image/png` 或 `image/jpeg`。详细的前端对接需求见项目的 `frontend/API.md`。

## POST /api/generate

multipart/form-data：

| 字段 | 类型 | 默认 / 说明 |
|---|---|---|
| image | 文件，必填 | 真实 JPEG/PNG 内容，MIME image/jpeg 或 image/png；≤10MiB，最短边≥64，≤24M 像素；不接受动画 |
| prompt | string | 空字符串；≤2000 字符，描述实际风景 |
| seed | integer | 42，范围 0…4294967295 |
| trajectory | enum | landscape / lateral / forward / orbit，默认 landscape |

输入会应用 EXIF 方向、移除元数据并转 RGB PNG；模型再中心裁剪/缩放至 704×480。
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

## GET /api/jobs/{job_id}

200：status 为 queued/running/completed/failed，stage 为实际阶段或 null，
created_at/updated_at 为 Unix 秒。阶段包括 starting、loading_model、preprocessing、
inference_and_preview、exporting、validating，不提供虚构的百分比。

completed 示例（省略时间字段）：

```json
{"job_id":"…","status":"completed","stage":null,"model":"flashworld",
 "assets":{"spz":"/api/assets/…/scene.spz","ply":"/api/assets/…/scene.ply",
 "metadata":"/api/assets/…/metadata.json","preview":"/api/assets/…/preview.mp4"},
 "error":null,"expired":false}
```

另有 input、view_start、view_input、view_end 图像。用 `API_BASE + assets.spz` 下载，
下载同样需要 key。不要把返回路径当作 GPU 主机文件路径。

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
| 503 | 调度线程不可用，需管理员检查 |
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
