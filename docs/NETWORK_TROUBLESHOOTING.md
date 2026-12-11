# 前端 500 与写实化 502 排查记录

日期：2026-12-12，Asia/Shanghai。当前服务选择 Lyra DMD。

## 原画分支：一次查询连接超时，后台任务已成功

用户前端终端在 2026-12-11 23:58:38 报告：

```text
[vite] http proxy error: /api/jobs/<job_id>
AggregateError [ETIMEDOUT]
    at internalConnectMultiple (node:net)
```

这是 Vite/Node 在连接配置的公网后端时发生的网络错误；浏览器看到的 500 来自代理，
不是 Lyra 推理失败。仅凭这个聚合错误不能断定是 IPv6、DNS、代理节点或哪一段路由。
它也不是已有长任务 HTTP 请求一直挂起：generate 已返回 202，失败的是单次 GET 状态查询。

后端真实任务 `ad49f56b2ea8457585b079e9eb9f1f53` 在 23:54:48 入队，
2026-12-12 00:00:37 completed，约 348.894 秒。模型为 lyra2_dmd，161×480×704，
9461760 GS；PLY 643400097 bytes，SPZ 122908267 bytes。原画任务及资产仍可读取。
不要因为网页显示失败再次提交；已返回的 job_id 应作为恢复查询的依据。

此次从后端主机经原公网入口、分别通过两条现有代理执行 health、该任务状态、元数据
及 SPZ 64 KiB 分段检查，两组均成功：health/status 200，metadata 与本地逐字节相同，
Range 206、bytes 0–65535/122908267 且内容相同。四个顺序请求合计约 26.007 / 27.797
秒，不能视作用户前端电脑的网络测量。完整下载在当前路径明显慢，已停止本轮自有
下载进程，未完成也未宣称全文件公网 SHA256 校验。私密证据在数据盘日志
frontend-failure-readonly-20261212.json；没有新建生成任务。

检查的公开前端版本为 `sfgg662/Image-Processing-Frontend` 的
`b621d8686af04f2925a372344d495e1f779617a5`。src/api.js 将任何非 2xx 转为异常，
src/main.js 的轮询没有针对临时网络错误恢复；一次代理 500 就把分支标为失败。
这会把“查询中断”和“服务器任务失败”混在一起。用户运行的本地版本仍以其文件为准。

前端应对 GET jobs/metadata/assets 做有限次数、带退避的重试，并保留用户取消；
只有服务器明确返回 status=failed 才显示模型任务失败。超过重试上限时显示网络中断、
保留 job_id 并允许继续查询。不要给 POST realistic/generate 自动重试，以免重复计费
或重复创建 GPU 任务。长任务期间应该持续进行短查询，不能用一次长连接替代队列协议。

在前端电脑用同一个 Vite 代理恢复读取（以下仅 GET，不调用生成）：

```powershell
curl.exe --fail http://127.0.0.1:5173/api/health
curl.exe --fail http://127.0.0.1:5173/api/jobs/ad49f56b2ea8457585b079e9eb9f1f53
curl.exe --fail --output recovered-scene.spz http://127.0.0.1:5173/api/assets/ad49f56b2ea8457585b079e9eb9f1f53/scene.spz
```

上述同源代理由 Node 注入服务端 Key；不要把长期 Key 写进公开网页脚本。
若 health 也出现 ETIMEDOUT，需在运行 Vite 的电脑排查其到公网入口的路由。
先核对当前 Base URL，再分别测试 IPv4/IPv6 和所使用的代理通道。只有证实某个地址族
失败时才考虑对该 Node 进程限定地址族；不要仅凭 AggregateError 就修改系统 DNS。
本轮未修改另一台电脑的前端代码或网络配置。

## 写实分支：外部供应商调用失败，原日志粒度不足

2026-12-11 23:54:07，后端 /api/realistic 返回 502，私有日志为
`Invalid provider response or unavailable network`。配置中供应商 Base、Key、模型均已
设置，模型名为 gpt-image-2。实际 API 进程的 HTTP(S) 代理协议为 http，客户端能正常
构造；12 月 10 日曾出现的无效 socks:// 配置错误不代表本次故障。

此次只读检查对同一已配置供应商的 GET /models：当前配置的本地代理返回 200，
约 4.731 秒，所选模型在列表中；另一条现有代理返回 200，约 2.775 秒；直连在
10 秒内 ConnectTimeout。两条代理只作用于诊断进程，没有切换主机或 API 的网络配置。

这证明当前配置及模型列表可访问，不证明 /images/edits 实际生图成功，也不能追溯
此前 502 一定是网络故障。原代码把连接错误、JSON/base64 解析和图片解码错误统一为
同一条日志，因此缺少当时的精确异常类型。HTTP 状态异常原本会记录具体状态，
本次旧日志没有这类信息。检查本身未调用付费生成，也没有自动补发此前请求。

此次补充私有错误日志的 phase 与 cause，区分 client_setup、provider_request、
provider_response、image_download_validation、image_download、image_decode，
仅记录固定阶段、受控错误说明及异常类名，不记录密钥、原异常正文、签名 URL 或
供应商响应。浏览器仍收到原有脱敏 502 提示，超时仍为 504，不重试。
新增模拟连接、非法 JSON/base64、非法图片四类回归，同时验证只调用一次、释放并发锁、
日志和响应不泄露敏感内容。这些测试不代表真实图片供应商已恢复生图。

全套 CPU 回归 70 项通过，Ruff 与 diff 检查通过。确认 GPU 队列为空后重启本项目 API
使日志改动生效，health 返回 200、model=lyra2_dmd、supervisor_alive=true、队列空闲。
没有更改 Key、供应商设置、模型设置、全局代理或现有 ngrok 入口。

favicon 404、浏览器扩展的 runtime.lastError 及 Edge LanguageDetector 提示，
与上述两个业务请求的错误链路无关。
