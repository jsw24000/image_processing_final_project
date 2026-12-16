# 前端 Codex 实施 Prompt：共享几何双外观与点击穿越

请直接在当前前端仓库完成实现、测试和说明。后端已新增以下协议，请先阅读当前前端组件、API 封装和已安装 Spark/Three 版本，再修改。不要重写无关页面，不需要改后端，不把说明当作已实现功能。

## 目标流程

原来的“原画单独重建 + 写实图单独重建”不再作为默认。新默认：

1. 保存用户上传的原画 File；可用 `POST /api/preprocess`（multipart `image`）验证，返回字节不变。
2. 用户提交后调用 `POST /api/realistic`（multipart `image=原画`），得到写实 PNG。涉及收费，禁止自动重试，包括超时后重试。
3. `POST /api/generate`，字段 `image=写实PNG`，其他 seed/trajectory 沿用已有选项；持久化返回的 `photoJobId`。轮询 `GET /api/jobs/{photoJobId}`。
4. 写实任务完成就可以预览写实 GS，同时调用 `POST /api/jobs/{photoJobId}/stylize`，multipart **`painting=原画`、`gamma=0.75`**，得到独立 `styleJobId`，继续轮询。无须再次调用 realistic/generate。
5. 古风任务完成后，使用其一组资产加载共享几何双外观。保留“写实场景 / 古风场景”整体切换，建议古风标签写“古风场景”，不要暗示原图真实几何被恢复。
6. 原单图和多图重建仍可作为高级/独立选项；`trajectory=lookback` 标签保持“大视角重建（实验）”。

接口经现有可信 Vite/BFF 代理使用；长期 `X-API-Key` 只在服务端代理环境，禁止写进浏览器代码、`VITE_` 变量、localStorage 或 URL。后端相对 URL 原样通过代理转发；资产支持 GET/Range。代理流式传输，保留 Content-Length/Range/206/Content-Type，配置合适超时。不要把二进制 SPZ 或颜色表转成 JSON/base64。

## γ 控件与队列

启动时读取认证的 `GET /api/style/options`。响应：

```json
{"enabled":true,"gamma":{"min":0.3,"max":0.95,"default":0.75,"presets":{"faithful":0.9,"balanced":0.75,"painterly":0.5,"strong":0.3}},"gamma_requires_new_job":true,"local_crossing_requires_new_job":false}
```

默认 balanced=0.75，滑条可用 step=0.05；显示“较高 γ 更倾向保持内容，较低 γ 更倾向绘画效果”，这只是参数倾向，不能承诺单调质量。提供明确“应用并重新生成古风外观”按钮，避免拖动时连发任务。γ 只影响 StyleID 目标生成，**与浏览器里的混合权重 t、点击半径无关**。

重新应用时使用原 `photoJobId` 和原画，只请求 stylize；不要使用旧 `styleJobId` 作为源。源任务失效/过期需要提示重新重建，不能静默再发收费请求。新外观完成前保留旧结果与相机，不显示半成品。新旧 manifest 的基础 scene.spz SHA256 相同时，只更新古风颜色纹理，可保留已有三维区域和控制器；不要重新加载几何或重置视角。禁止自动重试 POST；GET 网络短暂失败可退避重试，保留 job ID 可恢复轮询。409 表示源不符合要求（必须已完成、保留了视频/相机的单图 Lyra）；422 参数/图像错误，429 队列满，507 磁盘不足，503 worker 不可用。

状态仍为 queued/running/completed/failed；展示实际 stage，不编造进度百分比。风格任务阶段：keyframe_selection、keyframe_stylization、appearance_optimization、appearance_export。写实成功而古风失败时保留写实查看入口，独立显示风格错误和 job ID。

## 状态及资产合同

`GET /api/jobs/{styleJobId}` 新增 `mode="appearance"`、`source_job_id`、`gamma`；保留原状态字段。完成时 assets 含以下标签，值是相对 API 源的认证路径：

- `spz` / `ply` / `metadata`：写实基础场景及原相机元数据；`preview` 如源任务启用预览则提供。
- `painting_spz` / `painting_ply` / `painting_preview`：同几何古风资产。
- `appearance_manifest`：`dual-appearance.json`。
- `photo_colors` / `painting_colors`：逐高斯 RGBA8 二进制表。

manifest `schema="shared-gaussian-appearance-v1"` 包含 gaussian_count、SH0、files 的文件名/bytes/SHA256、颜色布局、空间尺度、γ和冻结字段校验。文件名只能经同一 job 的 allowlisted assets 解析，勿当作本机路径或跨域 URL。必须核对 schema、SH0、颜色表长度=4*N、文件 SHA256（可在 Web Worker 中算）、两个表的 count。颜色记录顺序是**基础 scene.spz 解码后的原始点索引**，不是视图排序索引，也不是 LoD 派生索引。

RGB 为 `clamp(0.5 + SH0*DC,0,1)` 后的 UNORM8，不额外自动套 sRGB 转换。A=255 是占位符，**沿用基础 GS alpha**，不要覆盖成不透明或重复乘 alpha。需用前端当前渲染器实际加载 scene.spz / painting.spz 的端点与着色器的 t=0 / t=1 对比，核查颜色空间和解码器是否量化/重排。若当前解码器重排，必须显式建立原始点 ID 映射；不能靠“文件点数一样”假设索引对齐。

几何位置、尺度、旋转、透明度、核数/顺序完全共享；使用**一份基础几何和两套颜色纹理**。整体切换更新 t/uniform，保留视角、缩放、控制器 target，不同时画两份深度冲突的 GS。

## 点击穿越：主方案是三维场景半径

实现“左键短点击拾取可见表面 → 在场景局部创建软边球形区域 → 球内切换另一种外观”。这会选中空间邻域，不是语义分割，也不是精确选择整栋建筑。

1. 保留原有左键拖动旋转。pointerdown/up 位移小于约5 CSS px且不是长按才判定点击；拖动、双指缩放、右键平移不产生区域。提供明确穿越模式开关、半径滑条、撤销、清空。
2. 将 clientX/Y 通过 canvas.getBoundingClientRect 转为 NDC；不要把 DPR 乘两次。使用当前 camera、当前 mesh matrixWorld 做射线拾取。优先核实当前 Spark 原生 raycast，选最近有效可见表面，考虑 minRaycastOpacity 约0.2–0.3。透明背景/无命中不创建区域；不要仅命中 scene bounding box 或远处背面核。若原生 raycast 对当前资产不可靠，实施深度/ID picking 并实际验证，不能随意用射线上任意距离代替命中点。
3. 射线 hit.point 通常是 world 坐标；用 mesh.worldToLocal 转到**基础 SplatMesh object 坐标**。局部区域保存 `{centerLocal, radiusLocal, feather, target, strength}`。统一模型 root 做等比缩放；若已有非均匀缩放，保持球度量一致（逆变换后的椭球或在统一 world 空间算距离），不要把世界半径直接当局部半径。
4. 默认半径读 manifest.interaction.default_radius，即稳健包围盒 p1–p99 对角线的5%。slider 使用 radius_fraction_range=[0.005,0.2]，不要用含极长伪影的全部包围盒。未知物理尺度不是米。
5. 屏幕圆环/球壳只做笔刷范围反馈，投影当前3D球显示；近距离透视球的投影不一定是完美圆形。区域一旦点击保存，不随相机旋转或缩放重算，切换应附着场景。旋转后露出的同一空间区域也受影响。
6. 可选第二模式“固定屏幕笔刷”：指定 CSS 像素半径，**只在点击瞬间**用命中深度，在同一个视图深度平面 unproject 中心和偏移位置，得到局部半径后保存。兼容透视/正交相机。之后仍是固定三维球；不要每帧重新投影成选区或误称与屏幕圆柱完全等价。
7. 最多16个区域；在 GPU 中按 Gaussian.centerLocal 计算 `w=1-smoothstep(r*(1-feather),r,d)`，feather约0.2，进入/退出用约250ms动画。主实现可让同方向多个区域取 max，支持撤销；切整体风格时清空区域并提示，避免正反混合语义混乱。写实底图点击变古风、古风底图点击变写实，定义明确。
8. RGB=`mix(photoRGB,paintingRGB,t_i)`，几何与基础 alpha 原封不动。半径/区域只是少量 uniform；两个颜色纹理加载一次，不逐帧 JS 扫119万核，也不每次点击上传完整颜色表。选择 GPU 可用的 texture layout，按原始点ID访问，支持超过单纹理一行的点数。

## Spark 实施边界

先查看 package-lock/源码，确认真实安装版本和着色器扩展 API。官方 SDF 编辑提供球形空间权重，但常量 `SET_RGB` 本身不能完成两套任意逐核纹理的混合。按本地版本实现能同时取得原始 index 和 center 的 Dyno / SplatGenerator 取数包装，或经核实的 GPU 颜色覆盖路径，采样两个纹理并在同一条着色器路径保留基础 alpha。不臆造 API：v2.4.0 的 objectModifier 输入只有 gsplat，不能假定它自带原始 index；必要时封装 fetchSplat / generator，或加小范围有测试的渲染器适配层。若采用 GPU pass 写 RgbaArray，A 必须取基础解码 alpha，绝不能直接把后端表中占位255写入覆盖接口。

Spark v2.4.0 `maybeInjectSplatRgba` 路径在 LoD 下会跳过覆盖。首版点击穿越**显式关闭 LoD、保留原始索引**，不让相机移动触发自动点集替换。普通深度排序需要继续，但排序必须携带原始点索引，而非改变颜色表对应关系。只有完整验证两外观共享 LoD/index 映射后才能开启 LoD。性能降级可降低渲染分辨率/DPR，不能分别抽样两份 GS 或默默不显示局部效果。纯交换整个 SPZ 可作为只读整体切换 fallback，但不算完成局部穿越。

参考并核对本地版本：
- https://sparkjs.dev/docs/splat-editing/
- https://raw.githubusercontent.com/sparkjsdev/spark/v2.4.0/src/SplatMesh.ts

## 必须完成的验收

- 构建、lint/类型检查、相关单测通过；不泄漏 API key。
- 一次提交只调用一次 realistic、一次 generate、一次 stylize；不再默认直接重建古风原图。
- γ 默认.75，调整只新增派生风格任务，不重新收费写实化/重建；失败时旧结果仍可查看。
- 新旧状态兼容，断线恢复同一 job，下载确实收到完整文件，错误按阶段显示。
- t=0/1 与相应独立 SPZ 端点渲染视觉核对（允许颜色8bit/打包量化小误差），核数/几何一致，相机不跳。
- 同一三维区域在旋转90°、前后缩放、窗口resize和不同DPR后仍固定；短点有效、拖动无误触、空白无命中、撤销清空有效、16区域上限可控。
- 点击后只变颜色，无闪烁/重复几何/透明度变化。能显示半径；屏幕半径模式与三维半径模式标注明确。
- 用真实约119万核场景在本笔记本记录 FPS、拾取延迟、加载耗时、内存。若未接到真实资产，清楚列出待外机验收项，不能把 mock 截图宣称完成真实性能验证。

最后报告修改文件、实际运行的测试、前端启动命令和仍存在的限制。执行实现，不要只返回方案。
