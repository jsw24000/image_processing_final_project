# balanced StyleID 关键帧监督的固定几何 GS 优化

2026-12-16，按用户要求实际测试三维 GS 外观优化，默认 StyleID balanced（gamma=0.75）。
本轮不是把二维风格图或视频当作 GS 结果：实际优化原场景的高斯 RGB，导出 PLY/SPZ，
从最终导出文件重新加载颜色进行多视角渲染，并独立重载两种格式核对几何。

结果根目录：`/data/3dsm/image_processing_final_project/assets/lyra2_validation/styleid-gs-20261216`。
保留 7 帧、14 帧、15 帧含清晰首帧锚点三组完整对照；主查看样例为最后一组，
它改善了默认前视角的外观，但不是在所有保留指标上都更好的已确定最优配置。

## 输入、相机和清晰度

- 底座仍为写实任务 e8862bba85cc4e23b4c43763c0476627，1193280 个 SH0 高斯。
  源 PLY SHA256：a71d106cdf21921c151ab16db95173f571c3c16ac6da504e7d7568e19faca8cb。
- 原写实 DMD 视频为该任务 lyra/generated/first_frame.mp4，名字含 first_frame，但
  实际有 321 帧、704×480、16 fps；完整解码，并独立归档未转码的 source-video.mp4。
  SHA256：7b93a8b50fdf0457670d680a4f5c3e4aee4e1b3f7b3070689e14cca61f6b2e92。
- 使用与原 GS 同一导出坐标系的 w2c_render / intrinsics_vipe，均有 321 项；检查
  indices_vipe 与 0..320 对应。不是 DMD 条件相机，不新增绕背相机或外推轨迹。
  相机文件 SHA256：dee1488ce324cfeb42f15d391ab61190092848c9ca8b6f288ea85c9c64c423be。
  这些是重建估计相机，不是姿态真值，原视频与 GS 的投影仍可能有偏差。

每四帧审计一次，共 81 个候选。原视频与同相机 GS 均在 352×240 计算前景区域
Laplacian 平方能量，区域由源 GS alpha>0.95、有限正深度、中心 80% 及近侧深度
分位数确定，以减少天空/水面/边缘条纹的干扰。该区域只用于清晰度打分，不是人工
标注，也不裁掉最终监督图。初始相对门槛为视频 p25=2647.0901、GS p35=118.4400。
53/81 个候选通过相对门槛，按八个时间段择优，并给保留视角留出至少 8 帧间隔。
没有为填满时间段而强行加入低分帧。

**门槛是启发式，不是模糊真值或跨场景鲁棒性的证明。** 分数也受画面纹理和构图
影响。审计发现早期原视频清楚，但 GS 渲染较软，初始规则把前视时段过度排除了。
因此追加自动清晰首帧规则：视频能量达到原 p25 一半、相对 sigma=1.5 人工高斯
模糊图的细节能量比≥5，且可靠区域比例≥0.05 才能保留首帧。该片首帧实测能量
2080.61、比值 88.84、区域比例 0.4152，通过检查；没有强行把模糊首帧当锚点。
首帧仍低于初始普通门槛，在 selection.json 中明确保留 eligible=false 和单独的
first_anchor.accepted=true，避免把例外伪装成原规则筛选通过。

源 GS 渲染确实比原视频柔软，因此 **StyleID 内容输入来自选中的清晰原视频 PNG，
不是 GS 模糊渲染图**。保留原视频与 GS 对照供核查；不能用清晰输入保证固定 GS
具有同样的高频表达能力，也不能保证估计相机下逐像素严格对齐。

## 监督帧与控制实验

三个完整实验的保留相机均为 **96、188、252**，不参与优化或初始化统计。

| 实验 | 训练帧 | 原视频中的监督跨度 |
|---|---|---|
| fit-1500 | 80,104,160,196,204,244,284 | 80–284 |
| fit-dense-1500 | 80,104,140,160,168,176,196,204,224,244,268,284,300,320 | 80–320 |
| fit-anchor-1500 | 上述 14 帧加 0 | 0–320 |

加密的是关键帧采样，**没有增删、分裂或重排高斯**。新增帧从同一合格候选池按
时间间隔补充，保留集不变；加入末端视角也扩大了监督覆盖，所以不能把变化只归于
纯帧数量。所有主实验固定 1500 个优化步，数据集增大后每帧平均被采样次数会下降。

StyleID 仍为[上一轮固定官方实现与 SD1.5](STYLEID_VALIDATION_20261216.md)，
balanced、gamma=0.75、temperature=1.5、50 DDIM 步、704×480、空提示词、CFG=0。
三个目标生成 CLI 分别生成 10、7、1 张，共 18 个不同原视频帧；已有目标通过
内容 PNG、参考图、固定模型/配置及目标 SHA 核验后复用。合并报告记录父报告摘要，
不重复生成已完成的帧，不混用上一轮以 GS 渲染为内容的目标。没有新权重下载、
重新生成 DMD 视频、DA3 重建或收费图像调用。

## 优化实现与参数

scripts/optimize_gaussian_appearance.py 新增可选关键帧监督模式，旧 NNFM 模式仍保留。
只优化 RGB，转换为原顺序 f_dc_0/1/2；位置、尺度、旋转、法线、透明度、数量、
点序、相机均不进入优化器。训练目标包括：

- 源 GS alpha>0.95 区域内的 Charbonnier RGB 距离，权重 1。
- 同位置 VGG relu2_2 / relu3_1 余弦特征距离平均，权重 0.5；按缩小的 alpha 权重
  计算，不作全图任意最近邻匹配。卷积仍有邻域感受野，掩码不是语义正确性保证。
- 相对源写实渲染的深层内容约束 0.05，目标图颜色统计 0.1，TV 0.0005，颜色正则
  0.0001；本模式关闭原图 NNFM 和额外浅层 NNFM。

冻结 torchvision VGG16 IMAGENET1K_V1，沿用已校验的本地权重，不训练特征网络。
Adam 学习率 0.005，RGB 投影到 [0,1]，每步一帧，seed=42。初始颜色为原照片颜色
到七帧训练目标的整体统计映射；14/15 帧实验显式读取同几何的这份初始 palette PLY，
避免初始化随样本数一起变化。导出后重新读回 f_dc，核对与优化颜色的误差≤1e-6。

100 步 / 528×360 的 pilot 先检查梯度、导出和九帧预览，再进行三个完整原生尺寸
实验。source/ 独立保存原 PLY、SPZ 和元数据；各组保留基础 SPZ、完整相机、原画、
目标生成报告和选帧报告，避免原 API 任务清理后失去依据。

## 实测结果

| 配置 | 训练计时 | CLI 总耗时 | 采样 GPU / 进程树 RSS 峰值（bytes） |
|---|---|---|---|
| pilot-100（528×360） | 1.456 s | 26.142 s | 2065694720 / 2442932224 |
| 7 帧 × 1500 步（704×480） | 20.503 s | 50.655 s | 2933915648 / 2500993024 |
| 14 帧 × 1500 步（704×480） | 19.815 s | 53.814 s | 3625975808 / 2735280128 |
| 15 帧 × 1500 步（704×480） | 19.031 s | 50.209 s | 3655335936 / 2737037312 |

CLI 包括模型/数据准备、优化、导出与预览；选帧、StyleID 目标生成、独立验证和
最终对照合成另计。目标生成阶段 GPU 采样峰值为 8120172544 bytes。
所有阶段串行，单逻辑 CPU [127]、库线程 1、nice 10；没有把时间差解释为性能改进。
使用既有 RTX PRO 6000 Blackwell、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、
gsplat 1.5.2、SPZ 1.1.0；不升级环境，不启动 API 或其他项目进程。

相同三个保留相机、原生分辨率的目标距离：

| 结果 | RGB Charbonnier↓ | 空间 VGG 距离↓ |
|---|---|---|
| 共同初始化（只做整体调色） | 0.117012 | 0.645156 |
| 7 帧拟合 | 0.083397 | 0.560317 |
| 14 帧拟合 | 0.084104 | 0.557536 |
| 15 帧含首帧拟合 | 0.084860 | 0.560214 |

这些是方法的目标函数，不是真实三维精度、古风质量百分比或独立画质真值。
保留视角也属于同一段相关视频，不能视为独立场景泛化。可得出的结论是：

1. **二维 balanced StyleID 可以用于真实 GS 外观优化**。实际高斯颜色已改变，
   渲染获得纸色、墨色和部分纹理，主要三维结构、遮挡与写实底座一致。
2. 在固定总步数下，7→14 帧没有带来明显的保留指标收益；不能把目前不足简单归因于
   清晰关键帧数量太少。加首帧改善了默认前视角的远山/红树外观和部分彩色重影，
   但没有让三个保留目标距离同时更低；主查看样例的选择不是全指标最优声明。
3. **GS 仍明显软于清晰二维目标**，未充分恢复细皴法、叶片与建筑线条。固定高斯
   尺度/覆盖、源重建本身模糊、估计投影误差，以及独立风格图的跨视角纹理差异均
   是待区分的可能原因，本轮没有单独证明哪个是主因。
4. 源场景的底部拉丝、顶部条纹、孔洞与路径外缺失继承；本轮没有补全背面，也没有
   宣称任意 360° 可用。7 帧版本在 0–79/285–320 没有直接监督，14 帧仍未监督 0–79；
   这些部分的初始表现提醒我们不能只看筛后训练视角。

## 独立验证与查看

三个完整配置分别用 scripts/verify_gaussian_appearance.py 重新加载最终 PLY/SPZ：

- 1193280 点；PLY 除三个 f_dc 外逐字段、逐元素相同，点序和几何摘要相同。
- 源/结果 SPZ 解码后的 positions/scales/rotations/alphas 完全相同。
- 各配置原始路径 81 个相机的 alpha/expected-depth 最大差为 0；独立三相机的
  PLY/SPZ 重载渲染差也为 0。格式之间仍有原有有损量化，未声称 PLY 与 SPZ 完全相同。
- painting_rgb.npy 为与源 PLY 点序一致的 RGB float32；前端、LoD 映射和局部穿越
  尚未接入，不把颜色表存在视为浏览器功能已完成。

主查看样例 fit-anchor-1500/optimized/scene.spz 为 19241222 bytes，SHA256
8969b9117a509e12482188ae85271e3481b3b85a2ed349618e44273c89ae9f0e；PLY 为
81143457 bytes，SHA256 835376b2785a2789d5392272c7d85833e6df9391fc81e9a8c4f17ea1d103f054。
全局 verification.json 汇总源视频/相机/各场景 SHA、独立检查和实际资源。

| 文件 | 内容 |
|---|---|
| fit-anchor-1500/painting.mp4 | 最终导出 GS 的实际连续视角渲染，81 帧/8 fps |
| old-vs-styleid-gs.mp4 | 旧 VGG GS 与新 GS 同步对照，相机 SHA 与 81 个索引逐项相同 |
| front-comparison.png | 默认前视角的二维目标及旧/7/14/15 帧 GS 对照 |
| heldout-comparison.png | 同三个保留视角的目标与三组实际 GS 渲染 |
| selected-video-frames.png / keyframe-quality.png | 实际所用原视频帧与相对清晰度记录、首帧例外 |
| 各组 target-vs-gs.png | 原 GS、清晰视频的 StyleID 目标、最终 PLY 重载颜色的 GS 渲染 |
| 各组 independent-verification.json | 两种格式的独立几何/遮挡检查 |

预览沿原估计相机路径取样，不是额外生成的环绕或背面视频；81 帧/8 fps 的展示节奏
不同于源 321 帧/16 fps。新旧 GS 同步视频重新完整解码 81 帧，通过读者和 SHA 检查。
102 项 CPU 回归和 Ruff 通过，包含筛掉低清晰度候选、保留集隔离、首帧必须有清晰
细节及无可靠像素时拒绝监督的测试。API 保持关闭；未进行 HTTP/笔记本浏览器验收。

## 复现本轮拟合

以下复用已核对的目标与选帧，输出用新目录避免覆盖历史：

```bash
source scripts/lyra2_env.sh
RUN_ROOT="$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/styleid-gs-20261216"
python scripts/optimize_gaussian_appearance.py \
  --scene-dir "$RUN_ROOT/source" --cameras "$RUN_ROOT/inputs-anchor/source-cameras.npz" \
  --style "$RUN_ROOT/inputs-anchor/style-original.png" \
  --feature-checkpoint "$FLASHWORLD_DATA_ROOT/models/scene_stylization/vgg16-397923af.pth" \
  --targets "$RUN_ROOT/targets-anchor" --selection "$RUN_ROOT/inputs-anchor/selection.json" \
  --initial-palette "$RUN_ROOT/fit-1500/palette/scene.ply" \
  --output "$RUN_ROOT/reproduction-new" --steps 1500 --train-width 704 --preview-frames 81 \
  --style-weight 0 --content-weight .05 --statistics-weight .1 \
  --target-feature-weight .5 --tv-weight .0005
python scripts/verify_gaussian_appearance.py --case "$RUN_ROOT/reproduction-new"
```

完整实际选帧、生成、合并和拟合参数另保存在各 .command.json 和 report.json。
生成内容显式使用 --content-prefix video；StyleID CLI 的后续默认 profile 已按用户
要求改为 balanced，其余档位仍可显式选择。
