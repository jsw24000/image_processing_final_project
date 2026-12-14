# 古风单图视频与三图直接重建实测

日期：2026-12-14（Asia/Shanghai）。本轮仅离线测试，API/隧道保持关闭，未调用
GPT Image 或其他收费服务。全部模型、导出及渲染串行运行：逻辑 CPU [127]、库线程 1、
nice 10，GPU 为 RTX PRO 6000 Blackwell。原始 test_data 文件未修改、未提交 Git。

## 结论范围

1. 已真实完成原图 → MoGe 深度 → 321 帧 DMD 视频 → ViPE/DA3 → GS → PLY/SPZ。
   该视频后段已出现类似画墙/折页的内容；最终 GS 延续该解释，不是只有 GS 阶段压平。
2. 发布的 DA3 重建权重可以直接接受图像列表；已用用户提供的三张图真实重建。
   Lyra 单图视频生成入口和官方以视频为参数的重建 CLI，并不因此变成原生三图条件生成。
   本项目新增的是离线适配入口，直接调用相同 DA3 权重，跳过 DMD 和 ViPE。
3. 本组三图在输入相机附近尚可辨山水轮廓，但侧后方仍有薄片、飘散和缺失，未得到
   期望的可绕转立体山水。提高密度改善部分清晰度，没有建立可靠几何收益。
4. 只测试了这组图、一个 DMD 提示词及 seed 42；没有真实三维或相机标定真值，
   不能据此宣称所有 GPT Image 多视图、所有古风图或非 DMD Lyra 均不可行。

本轮资产均在专用数据盘：
`/data/3dsm/image_processing_final_project/assets/lyra2_validation/painting-multiview-20261214/`。
下文相对路径以此为根，不是 Git 仓库中的生成资产。

## 输入与实现边界

| 来源 | 文件 | 原始尺寸 W×H | SHA256 |
|---|---|---|---|
| 用户原图 | 7e47499728eb8fb5a808376cac1d0ebf.png | 1024×649 | 31ca26334e381fcf14c8c01b85f5f869811f5bdce3d17b65fe0f80113b638887 |
| 用户提供的 GPT 视图 A | ced3391d5bd1892b01685fc4de73e60f.png | 1575×999 | baeffc385f028b1a7f21eb46690af1a33d3586e8759805d2658e60d76189885d |
| 用户提供的 GPT 视图 B | fed9cddfd16f4735b6c9c59ac3499e2b.png | 1575×998 | fe5c15172c79381f038ff81861cc68f96ea3ceaf3c883f418c3cc1ae7cc8d793 |

用户未提供生成这两张视图的具体模型版本、prompt、相机内外参。三图统一等比缩放、
边缘填充到 704×480，保留构图；原图上下各填充 17 px。直接三图实验不向重建器
提供假定 70° FOV 或 ±45° 相机，使用 DA3 自行估计。预处理元数据中的 assumed FOV
没有作为已标定内参传入模型。两张生成图有相近的左右镜像式构图，但不能仅凭外观
断定具体相机或极线一致性；简单翻转相似度也不是三维准确率。

源码/权重维持现有锁：Lyra source 9fffc9adc37004091ecf26ef03abfb3abdf4d59a，
NVIDIA Lyra 权重 revision c178c3fcf12b63cf98f6749999e6ecb63901669f。官方 checkout
保持干净。运行记录确认 PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、
gsplat 1.5.2、SPZ 1.1.0；各测试目录保留 deployment-locks 和真实阶段日志/指标。

直接多图使用与官方 --no_vipe 相同的两次推理：先从图像预测相机，再以该预测为
条件运行 GS 分支，use_aligned_pred_cam=True。源图仍只有三张，没有插帧或视频生成。
61 帧 gs_trajectory.mp4 是最终 PLY 沿三组估计相机插值的诊断渲染，不是新增的观测。
相机以 OpenCV W2C 存储，真实相机、物理尺度和重力方向保持未知，不伪造标定。

## 实际测试与参数

| 目录/测试 | 重建输入 | 相机来源 | GS 下采样 | GS 数 | 编排耗时 |
|---|---|---|---|---|---|
| single-pipeline | 321 帧 DMD；DA3 均匀取 64 帧 | ViPE + DA3 对齐 | 4 | 1193280 | 451.680 s |
| three-provided | 用户三图 | DA3 自估计 | 4 | 55935 | 34.681 s |
| three-dmd | DMD 的 0/160/320 三帧 | DA3 自估计 | 4 | 55935 | 34.236 s |
| three-provided-ds2 | 同一用户三图 | DA3 自估计 | 2 | 221760 | 39.653 s |
| three-dmd-ds2 | 同一 DMD 三帧 | DA3 自估计 | 2 | 221760 | 34.367 s |

完整单图条件：seed 42、321×480×704、orbit 90°、pose_scale=1、DMD 每段四步，
实际观察到 4 次 DMD 调用、各 4 次 denoiser 调用。提示词实际为：

```text
A static Chinese ink and watercolor landscape. Layered blue mountains behind a calm lake, mist, a small boat and distant birds. The terrain, shoreline, boat and lighting remain consistent across viewpoints.
```

该提示词可能影响“绘画内容/画面承载面”的解释，本轮没有只换提示词或非 DMD
对照，不把单样本现象全部归因于一个模块。官方也说明 DMD 可能削弱提示词遵循并
产生重复图案；本轮不等同于非 DMD 的质量上限。[固定版官方说明](https://raw.githubusercontent.com/nv-tlabs/lyra/9fffc9adc37004091ecf26ef03abfb3abdf4d59a/Lyra-2/README.md)

单图编排耗时不含此前独立的 MoGe 加载 4.718 s、推理 1.714 s；视频阶段 352.635 s、
重建 95.415 s、导出验证 2.850 s。其他三图编排包含各自重建/渲染/导出，未包含
初始解释器导入及预处理。各方法观察数、点数和相机估计方式不同，不是严格相同
任务的性能基准，不能把跳过视频生成说成等质量加速。

所有 DA3 处理网格实测为 476×700，process_res=704。两组密度对照的第一遍预测
相机和内参逐元素完全相同（最大绝对差均为 0），只改变 GS 分支下采样倍率。
三帧 DMD 控制保持观察数与三图一致，但视角分布及输入内容不同，不是纯相机算法消融。

## 分阶段观察

首帧 MoGe 的 P5/P25/P50/P75/P95 深度为：
1.258728 / 1.282810 / 1.303549 / 1.324886 / 1.373524。P95/P5−1 约 9.1%，
有效像素的深度范围很窄，支持初始估计压平的诊断。它不是米制真值，也没有证明
原画存在唯一物理深度。first-frame-depth.png 用 P5–P95 拉伸显示，颜色变化明显
不代表绝对深度跨度大。

single-dmd-observations.png 和真实视频显示：早期保持层叠山水外观，后段出现灰色
承载面、画墙/折页般的侧方结构。最终 PLY 渲染再次出现这些结构。因此生成模型
可能将输入作为平面绘画来解释；不能只靠在末端重建器里增加点数解决。

相机数值仅为估计：完整流程端点相对旋转约 95.56°，原始 ViPE 约 95.30°；
直接用户三图相对首图约为 0°/53.07°/11.60°，三帧 DMD 约为 0°/50.69°/94.38°。
没有三图真值角度，不能把这些数值写成相机准确率。绕转角较大也不意味着山体
已经获得体积，完整流程中相机旋转与画墙现象可同时出现。

输入视角接触图 observations-and-gs.png、密度对照 density-input-renders.png 均来自
实际视频和最终 PLY。原生诊断视频采用黑色背景，稀疏/低 alpha 区域因此偏暗，不能
把所有暗色归因于颜色预测。另使用统一白背景、704×480、水平 FOV 70°，以每个
场景自身初始渲染中位深度 D 构造小横移、前进及侧/后方探针。
free-evidence/gaussian-free-views.png 和 density-free-evidence/gaussian-free-views.png
仍可见薄片、飘点和缺失；提高密度主要改善输入附近的清晰度。宽 FOV 会展示原生
视野外空白，探针不做场景间米制对齐，不能把 alpha 覆盖率当几何准确率。

## 可查看的真实资产

| 内容 | 相对路径 |
|---|---|
| 本次原图的真实 DMD 视频 | single-pipeline/generated/first_frame.mp4 |
| 完整流程最终 GS 渲染 | single-pipeline/reconstruction/gs_trajectory.mp4 |
| 用户三图较密 GS 渲染 | three-provided-ds2/reconstruction/gs_trajectory.mp4 |
| 三帧 DMD 较密 GS 渲染 | three-dmd-ds2/reconstruction/gs_trajectory.mp4 |
| 各场景标准 PLY / SPZ | 对应目录的 scene.ply / scene.spz |
| 各文件字节数、SHA256 与资源记录 | result-summary.json、对应 evaluation.json |

完整流程 PLY 81143457 bytes、SPZ 17127386 bytes；较密三图 PLY 15080096 bytes、
SPZ 3410291 bytes。完整场景 SPZ SHA256：
c4c365ae37f29c2620aaa143e45a303caf9440381e979e0f5a3a6ad7b67c3674；较密三图 SPZ：
f5cad704c2ccfe2f7143a61318dcc05990721727faf8bd3f7692dc445765439a。
全部 5 组 PLY/SPZ 已通过真实 reader/CRC、有限值、数量与校验和验证；格式通过
不意味着质量达标。全部预览均来自真实生成视频或最终 GS，并在文件名/指标中区分。

## 资源和复现入口

视频子进程树采样峰值：GPU 78639005696 bytes、RSS 18844082176 bytes；完整流程
重建：GPU 34024194048 bytes、RSS 21101543424 bytes；直接三图：GPU 约
14138998784–14141095936 bytes、RSS 约 21102 MB。它们是阶段子进程树采样值，
不是整机内存或不同硬件的速度承诺。所有 GPU 模型运行串行，数据锁协调，未启动 API。

离线多图入口为 scripts/run_lyra2_multiview.py，经 scripts/lyra2_stage.py 的 multiview
分支做离线封锁、阶段计时，再调用固定版本 DA3。官方源码未修改，生产 HTTP/Worker
没有新增多图入口。实际使用的核心命令（外层以 flock 协调 api.lock）：

```bash
source scripts/lyra2_env.sh
umask 077
python scripts/run_lyra2_multiview.py --images \
  test_data/7e47499728eb8fb5a808376cac1d0ebf.png \
  test_data/ced3391d5bd1892b01685fc4de73e60f.png \
  test_data/fed9cddfd16f4735b6c9c59ac3499e2b.png \
  --resolution 480,704 --gs-down-ratio 2 --output "$NEW_EVALUATION_OUTPUT"
```

NEW_EVALUATION_OUTPUT 必须是专用数据盘 assets/lyra2_validation 下尚不存在的新目录。
不应在其他 GPU 任务运行时独立执行。90 项 CPU 回归及 Ruff 通过；新 CPU 测试只
验证输入、构图保存、未知标定与覆盖保护，不作为模型推理证据。真实模型证据来自
本报告的 CUDA 实验。按用户要求没有开启 API 或运行公网/HTTP E2E。

## 对下一阶段的含义

逐帧/关键帧风格化可以产生监督，但跨帧风格相同不保证共同几何。优先从写实 GS
的已知重建相机渲染，保持深度/结构和遮挡一致，将风格图用于固定几何的外观优化。
再次自由重建会重新引入相机与几何变化，无法保证与写实 GS 可直接局部替换。

OpenAI 图像指南也列出跨生成一致性与精确构图控制的限制；多模态能力和生成三张
看似合理的图，不构成相机标定或三维一致性保证。这里评估的是用户给定图片，
没有比较所有 GPT Image 版本。[官方图像指南](https://developers.openai.com/api/docs/guides/image-generation#limitations)

局部替换不总要求每个高斯一一对应：两套场景通过门/遮罩替换需要世界坐标、表面
和遮挡足够对齐；按核插值颜色则需要同一高斯编号及共享几何。后一种场景下，
复用写实 GS 的位置/尺度/旋转/透明度，只学习绘画外观，仍是更直接的验证路线。
