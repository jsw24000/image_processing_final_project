# 共享几何双外观 API 验证（2026-12-16）

已将 StyleID 关键帧→固定几何 RGB 拟合接入真实独占 GPU 队列。前端新默认流程为：
原画→已有写实化接口→写实图单图重建→派生古风外观。旧原画直接重建与多图入口仍
可独立使用。本次不重跑 DMD/DA3，不调用收费提供商，不新增下载或修改模型环境。

## 实现边界

- 认证 GET `/api/style/options` 和 POST `/api/jobs/{photoJobId}/stylize`，multipart
  painting/gamma。默认 balanced=.75，gamma限制.3–.95；NaN/Inf、内部路径等字段拒绝。
- 源必须是保留完毕的已完成单图 Lyra 任务，含 video、scene_cameras、PLY/SPZ及元数据，
  支持704×480、512×512。复制源文件与任务清理共用锁，独立快照不修改源。
- mode=appearance、source_job_id、gamma持久化。沿用真实阶段、排队、超时、重启失败
  恢复、认证先于解析和原有资产保留。复用唯一GPU worker的独占进程组；四个模型阶段
  串行子进程，之前模型先卸载，子进程不另建进程组。父进程终止后子树一起回收。
- 不在 API worker 中调用离线 CLI 的入口锁；只调用现有实测 run/execute 函数。
  本地固定权重按锁文件校验，运行禁止外网连接。CPU [127]、线程1、nice10。
- 选帧每4个原视频帧审计一次、清晰度与可靠前景过滤、分时间段、最多14训练帧并
  自动检查清晰首帧锚点，独立保留视角。监督内容是原视频 PNG，不是模糊GS渲染。
- StyleID原版固定源码 d4ea655dc1f7b19e0eac9553ad087132d18bb96f，SD1.5固定
  451f4fe16113bff5a5d2269ed5ad43b0592e9a14，20 DDIM步、tau1.5、空文本/CFG0、
  原生分辨率、layers7–11。固定VGG checkpoint，RGBCharbonnier1 + 空间VGG .5 +
  内容.05 + 统计.1 + TV .0005，1500步、学习率.005。只优化f_dc，预览41个已有相机。

完整协议：[API](API.md)。前端迁移和点击交互实施：
[前端Codex Prompt](FRONTEND_DUAL_APPEARANCE_CODEX_PROMPT.md)。

## 真实执行

```bash
source scripts/runtime_env.sh
python scripts/test_appearance_api.py \
  --root "$FLASHWORLD_DATA_ROOT" \
  --source "$FLASHWORLD_DATA_ROOT/jobs/e8862bba85cc4e23b4c43763c0476627" \
  --painting test_data/test1.png \
  --output "$FLASHWORLD_DATA_ROOT/assets/style-api-balanced-v3-20261216"
```

同源自定义档加 `--gamma 0.65`，输出 `assets/style-api-custom-v2-20261216`。
三次都经ASGI HTTP真实入队、独立模型子进程、轮询、全部资产读取器/完整下载SHA验证，
不是协议mock。CPU回归mock只验证协议，与这里的真实推理区分。

| 原生尺寸 / γ | 派生job | 队列至全部下载完成 | GS数 |
|---|---|---|---|
| 704×480 / .75 | 9f30725ada3648248df0ec19819c8a90 | 148.463 s | 1193280 |
| 704×480 / .65 | ff9d1db949b147b7935a9950fdb341c5 | 149.597 s | 1193280 |
| 512×512 / .75 | b26a7e98f0db4393ac0fa6ae999b5790 | 128.606 s | 1843200 |

方图复用历史lookback任务949fb103bb9f4c4aa474136acac70648的481帧512×512视频，
输出 `assets/style-api-square-20261216`，只验证尺寸/坐标与接口兼容；以同一test1风格
参考作技术测试，不将不同内容场景作为γ画质对照。输入、目标、训练分辨率均保持
512×512，StyleID60.273 s、GS训练13.778 s；geometry/point-order验证通过。

计时含快照、选帧、StyleID、拟合、证据视频、打包、ASGI下载/校验，不含原写实化、
DMD/DA3、外机网络或浏览器渲染，不是所有场景的耗时承诺。

balanced选帧训练 `[0,80,104,140,160,168,176,196,204,224,244,268,284,300,320]`，
保留 `[96,188,252]`。StyleID阶段73.652 s，GS训练18.533 s，优化及证据导出43.504 s。
StyleID PyTorch峰值allocated 4673347584 / reserved 5198839808 bytes；GS优化allocated
2809259008 bytes。这是框架分配器计数，不是整机内存或NVML峰值；本次未采样RSS峰值。
脚本记录CPU限制，实际后代进程组、核心与nice也核对过。

默认基础SPZ SHA256保持
`bdd00c46461d1a2920e61db067b0f9a9ccace53aa0fc4a676ba2266be2d7d270`，19566928 bytes；
古风SPZ 19243853 bytes，SHA256
`c1bb7205248affa5b68499f5e875de770f39c57ba77a88139764678ffaf1010a`。
两个RGBA8颜色表各4773120 bytes，严格等于4*N。全部非颜色PLY字段哈希一致，
两个SPZ解码后positions/scales/rotations/alphas逐核完全相等；PLY→SPZ位置量化最大差
0.0001220703125名义单位。manifest不包含模型路径、报告内部路径或密钥。

三档完成后又分别用临时 **127.0.0.1真实TCP Uvicorn单worker**启动对应结果数据根，
各自通过实际HTTP流式下载全部10项资产并校验字节数/SHA；未鉴权401、Range206/4096字节、
style/options默认.75通过。未经过公网入口；未宣称笔记本浏览器验证。测试服务器随后
关闭。此项证据在对应目录 `tcp-verification.json`。脚本后续运行会自动补做TCP校验；
前述三次首次ASGI执行时尚未加入该函数，因此单独对三个已完成任务调用verify_tcp，
没有重复模型生成。

早期一次worker-spec遗漏内部_model字段在模型调用前失败，修正后默认档通过；另一次
自定义档在拟合阶段父命令收到SIGTERM（根因未定），GPU子树已退出、原行保留并通过
正常启动恢复标记failed/interrupted。独立会话重新执行后通过，不把中断算成功，也
没有改写生产任务。保留旧测试目录，不覆盖失败证据。

## 交互资产与已知限制

共享scene.spz + photo-colors.bin / painting-colors.bin只改变RGB，A占位不用。颜色
索引是基础SPZ原始解码顺序；前端排序与LoD必须保留映射。推荐点击命中点的局部软球，
默认半径为p1–p99稳健场景包围盒对角线5%，旋转缩放后保留原场景坐标。球内外柔和
混色，不做语义分割，可能包含相邻物体。可选屏幕半径只在点击时换算。

Spark v2.4.0原生raycast可拾取位置，objectModifier本身不提供原始index，不能直接
假定能查任意逐核颜色纹理；前端须验证generator/取数包装或GPU颜色覆盖实现。原生
splatRgba覆盖在LoD模式跳过，首版需关闭LoD。资料：[SDF编辑](https://sparkjs.dev/docs/splat-editing/)、
[固定版本源码](https://raw.githubusercontent.com/sparkjsdev/spark/v2.4.0/src/SplatMesh.ts)。
这些是实现依据，不是本笔记本交互性能实测。

查看本次默认档导出GS前视图，纸色、墨线/部分笔触已存在，依然比二维目标柔软，
底部旧几何拉条仍在。固定几何不能补洞或修复原始布局，少量视图不一致仍可能发生。
本次验证服务功能与冻结不变量，未证明新画质优于此前离线方案或具有跨图鲁棒性。
收费写实化→DMD/DA3完整新图流水线没有重复执行，复用其此前真实完成的输出。

## 回归与服务状态

`source scripts/runtime_env.sh; python -m pytest -q`：110项CPU回归通过；Ruff和
`git diff --check`通过。新增测试覆盖鉴权、gamma边界/非法字段、源状态/过期/模式/
尺寸/符号链接、队列容量、快照独立性、派生任务状态和颜色资产Range/allowlist。
CPU测试没有调用生产模型或提供可选mock。

全部临时ASGI/TCP服务和测试GPU子进程已关闭，生产API此前就是关闭状态，本次保持。
需要测试时运行 `bash scripts/services.sh start api`，既有公网入口的外机验收未重做。
前端位于另一台电脑，未修改其代码，也未声称已验证局部交互或笔记本FPS。
