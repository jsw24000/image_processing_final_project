# 给笔记本 Codex 的前端修复任务

将下面整段交给笔记本、前端仓库目录中的 Codex。后端地址和 Key 继续从笔记本私有
`.env.local` 读取，不需要在聊天中发送。此任务只修改前端，不重复生成已有任务。

```text
请在当前笔记本上的 Image-Processing-Frontend 仓库实际修复网络恢复、下载进度和
大型 Gaussian 场景渲染问题，不要只给建议。先检查 AGENTS.md、Git 分支和未提交改动，
保留本地工作。公开仓库为 sfgg662/Image-Processing-Frontend；后端侧检查的参考版本为
b621d8686af04f2925a372344d495e1f779617a5，以本地实际代码为准，不要强制覆盖。

背景：GPU 后端已接入 Lyra 2.0 DMD，保留原 API。浏览器 -> Vite/Node 同源代理 ->
原 ngrok HTTPS -> GPU API。FLASHWORLD_API_BASE 和 FLASHWORLD_API_KEY 属于 Node
服务端私有设置。保留现有入口和 Key；不得将 Key 放入 VITE_*、浏览器代码或公开仓库。
图片写实化可能收费，POST /api/realistic 和 POST /api/generate 绝不自动重试。

已经确认的事实：
1. 前端状态查询出现过 Vite AggregateError ETIMEDOUT，以及 socket hang up，浏览器
   收到 500；后端任务仍继续完成。一次 GET 断线不能标记为模型生成失败。
2. 当前两个已完成任务：
   原画 530aa073ec03484cb529f7b9abd648f2，SPZ 123059097 bytes；
   写实 2dca8d913b214026bfceb42a13595b8e，SPZ 153719072 bytes。
   两者都是 completed、约 946 万 Gaussian。不要重新调用生图或提交生成来测试网络。
3. 此次写实化图片已实际成功返回。原画、写实 3D 由单 GPU 排队串行处理，等待时间
   包含队列；不能把长时间 queued 当成服务失效。
4. 后端支持认证 Range 下载，metadata.scene.files 包含实际字节数和 SHA256。
   后端正在另外验证较少 GS 和较大视频探索轨迹；前端须按每个任务的元数据工作，
   不要硬编码帧数、点数、模型名、相机或文件大小，也不在前端生成伪造几何。

请检查 src/api.js、src/main.js、src/viewer.js、src/viewer-camera.js、vite.config.js
及相关测试，完成这些改动：

A. 查询及恢复：
- 给 GET 状态/元数据增加有上限、带退避的临时错误重试（网络错误、408、429、500、
  502、503、504），保留取消；401/403/404/410 等明确错误不能无限重试。
- 为每次状态查询设置合理超时；任务整体允许至少后端 1800 秒时限并考虑排队。
  只有服务器明确 status=failed 才显示后台生成失败；断线显示可恢复的连接中断。
- 分别保存两分支 job_id 到 sessionStorage 或合适的本地存储，并提供“恢复已有任务”
  入口。刷新或恢复只能 GET 原任务和资产，不能重新 POST realistic/generate。
- 支持手动输入上述已有任务 ID，或使用 ?original_job=...&realistic_job=... 恢复。
  校验任务 ID、资产相对路径，继续拒绝外部 URL、目录穿越及重定向。
- 补充 Lyra 实际阶段 video_generation、pose_estimation、gaussian_reconstruction。

B. 下载：
- 流式读取 SPZ，显示已接收字节数、总字节数、实际百分比及测得的速度。
  总量未知时不伪造百分比。明确区分等待生成、下载、解码、上传 GPU、可交互。
- 一次连接断开后，保留本页已收到的数据，使用 Range 和合适的 If-Range 接着下载。
  核对 Content-Range 起点/总量；服务端忽略 Range 返回 200 时丢弃旧前缀再完整读取，
  防止重复拼接。核对最终大小，条件允许时校验 SHA256。
- 对连接建立/无数据停顿设超时，不能用很短的“总下载时限”截断持续有进度的大文件。
  有限重试失败后保留 job_id，让用户继续读取；用户主动取消必须及时生效。
- Vite 保持服务端 Key 注入及 ngrok-skip-browser-warning。可配置连接复用和合理的
  代理空闲超时（写实化后端目前最多 600 秒），但不能声称延长超时会根治网络断连。
  不要未经证据改系统 DNS、全局代理或强制某个 IP 地址族。

C. 渲染：
- 先实测网络、SPZ 解码、GPU 上传、排序与每帧绘制耗时，报告实际 FPS、分辨率、
  浏览器 GPU/WebGL 能力，区分网络慢与渲染慢。不要虚构性能数值。
- 本地版本使用 @sparkjsdev/spark 2.4.0 和 three 0.180.0；核对实际安装版本及对应
  官方 API 后再使用 LOD/点数预算/排序优化，不要编造参数。需要时浏览官方文档。
- 提供合理的默认渲染像素预算，例如限制 DPR，必要时降低渲染分辨率；只保留一套
  渲染循环，切换分支后释放旧场景和 GPU 资源，避免同时常驻两个百万级 GS 场景。
- 若支持 LOD 或显示预算，明确这是前端显示策略，并记录实际启用参数；保留下载到
  的原始资产，不把像素降采样说成 Gaussian 减点。不做阻塞主线程的大型 CPU 优化。
- 使用每个任务自己的 metadata 相机。Lyra 的 generation_input_c2w_exported 兼容
  字段是导出 GS 首个重建参考相机，并非 DMD 条件相机；未知物理尺度/朝向不得猜测。

验证：
- 在已有测试基础上增加模拟短暂查询失败后恢复、终态失败、取消、恢复任务不 POST、
  截断流 Range 续传、Range 被忽略、错误 Content-Range、下载大小不符等必要测试。
- 运行单元测试和 build；按仓库现有设施做浏览器检查。真实联网只读取上述已有任务，
  不重新生成，不调用付费写实化；外部调用失败时如实报告，不能用 Mock 声称真实联调。
- 启动本机 Vite，用现有任务确认恢复、下载、初始相机和切换释放。保存日志要脱敏。
- 最后用中文报告修改文件、测试结果、实测渲染数据、仍存在的网络/硬件瓶颈。
  不自动 push、合并或发布，除非我另有授权。
```
