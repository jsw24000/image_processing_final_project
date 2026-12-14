# 前端 Codex 交接：多图重建与大视角名称

下面整段可直接交给笔记本前端仓库的 Codex。后端协议详见 [API](API.md)。
本文件是前端实施要求，尚未在笔记本应用或浏览器验收。请继续使用已有私有入口和
Node 端 Key，不复制 GPU 主机路径、密钥或代理配置到浏览器。

```text
请在当前「穿越画境」前端仓库实际完成以下改动，先读取本仓库 AGENTS.md 和现有
上传、Stage 2 调用、任务恢复及 GS 查看器代码，保留当前未提交工作。

目标：为“原画场景”增加“多图重建”选项，上传同一古风场景的多张视角图，直接调用
后端 Lyra DA3；现有 GS 展示、下载、相机初始化和写实场景流程保持现有行为。
同时把原“回望实验”显示名称改成“大视角重建（实验）”。

1. 模式与上传交互
- 原画分支增加“单图重建 / 多图重建”选择，默认保留现有单图模式。多图模式允许
  当前原画作为第 1 张参考图，再添加补充视角；原图也计入张数，不是另加 2–8 张。
- 从 GET /api/health 的 capabilities.multiview 读取 enabled、min_images、max_images、
  max_total_upload_bytes。当前默认 2–8 张、合计 10485760 bytes，实际以响应为准。
  enabled=false 或能力字段缺失时禁用该选项并说明服务尚不支持，不把故障当模型结果。
- 提供缩略图、删除与顺序调整，清楚标记第一张为参考图。允许 JPEG/PNG；提交前检查
  数量及所有文件大小之和，给出明确提示；后端仍执行真实内容与尺寸验证。
- 提示：“上传同一场景、带有重叠内容的不同视角，每张文件一个视图；不保证完整背面。”
  不把三联拼图当三张图，不在浏览器生成假多视图，不自动调用 GPT Image。
- 多图模式隐藏或禁用视频轨迹选项。更换当前模式不能影响已经提交的任务。

2. 新接口的准确协议
- POST /api/generate/multiview，Content-Type 由浏览器给 FormData 自动生成。
- 文件字段必须是重复的 images，不是 image、images[] 或 JSON/base64：
    const form = new FormData();
    for (const file of orderedViews) form.append('images', file);
    await fetch('/api/generate/multiview', {method: 'POST', body: form, signal});
- 仅提交这些 images 字段，不发送 prompt、seed、trajectory、模型名、相机、内部路径
  或 resume_from_job_id；额外字段会返回 422。
- 继续经现有可信 Vite/Node 代理注入 X-API-Key。检查现有代理能透传 multipart 和新
  路径；Key 保持 Node 私有，不能放进 VITE_*、浏览器源码或 localStorage。
- 新接口立即返回 202 {job_id, status:"queued"}。它直接调用 DA3，不生成视频，也不
  调用付费写实化。原画多图提交不能隐式触发原画单图生成或写实化请求。
- 原有单图 POST /api/generate 与写实分支仍按现有流程工作。

3. 沿用任务与查看器
- 轮询仍为 GET /api/jobs/{job_id}。状态 queued/running/completed/failed 不变，增加
  mode:"single_image"|"multiview"，缺省按 single_image 兼容旧任务。
- model 仍是 lyra2_dmd；不能因模型名含 DMD 就在多图任务上显示“正在生成视频”。
  显示实际 stage，如 loading_model、gaussian_reconstruction、exporting、validating；
  多图模式省去视频阶段，不伪造百分比。
- completed 后 assets.spz、ply、metadata、preview、input、view_input/start/end 使用
  原有下载与展示流程。继续支持 Range 续传、完整大小/校验和检查及场景切换资源释放。
- metadata 的兼容相机字段保持不变，按每个任务自己的相机和实际尺寸初始化，禁止
  把另一分支相机、全局朝向或硬编码分辨率套到它上面。
- 多图 metadata.parameters.input_views 才是真实输入张数；preview_render_frames 是
  最终 GS 的相机插值预览帧数，不能显示成生成了这些观测；parameters.dmd=false。
- 持久化原画 job_id 与提交时模式，刷新只能恢复 GET 状态/资产；不自动重新 POST。
  仅服务器明确 status=failed 才显示后台生成失败；临时网络错误保留任务并有限重试 GET。
- 401、413、415、422、429、503、507 给出对应提示；POST 不自动重试，防止重复排队。

4. 名称修改
- 界面、帮助文案和测试里的“回望实验”改为“大视角重建（实验）”。
- 单图模式选中它时仍向 POST /api/generate 发送 trajectory=lookback，协议值不改。
  不要发 wide、panorama 或任意新值；历史保存的 lookback 也显示新名称。
- 说明可写：“前进并回转 180°，尝试扩大观察范围；不保证侧后方完整或质量提升。”
  默认视角保持现有服务器默认，多图模式完全不发送这个字段。

5. 验证与交付
- 为新接口 FormData 重复字段、数量/总大小限制、首图顺序、能力缺失/禁用、模式切换、
  任务恢复不重复 POST、422/429 错误提示、lookback 新名称与旧协议值增加必要测试。
- 运行本仓库已有测试和 build，按现有工具做浏览器检查；报告真实执行的结果。
- 后端当前未常驻启动，连接失败时如实报告，不擅自重复生成。没有额外授权时，联网
  验证只读现有任务，不能新建生成、调用收费写实化或 GPT Image。
- 不重写 GS 渲染器，不引入占用主线程的大型 CPU 计算，不自动 push 或发布。
- 最后用中文报告修改文件、测试结果和需要用户手动验收的项目。
```
