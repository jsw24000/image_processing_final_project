# test1 古风关键视图二维验证

2026-12-15 开始准备与下载，2026-12-16 执行二维推理（Asia/Shanghai）。

本轮只检验二维监督图的可用性，不重新生成 Lyra 视频、不运行 DA3、不训练 GS、不
启动 API，也不调用收费图像接口。目标是确认相对于固定几何 VGG 颜色基线，生成式
风格参考能否提供更清晰的皴法、树叶笔触和建筑线条，并检查它是否改动内容结构。

## 输入与坐标

继续使用 [固定几何基线](GS_APPEARANCE_BASELINE_20261215.md)的 test1 原画和
e8862bba85cc4e23b4c43763c0476627 写实场景，原画及原 GS 不覆盖写入。

- 原画 SHA256：321a78c8f241f01361d8ff31ec7e26a0d3d4fe6fdebf731cf952dd5635d15214。
- 原写实 PLY SHA256：a71d106cdf21921c151ab16db95173f571c3c16ac6da504e7d7568e19faca8cb。
- 1193280 个 SH0 高斯；使用它的导出重建相机 w2c_render / intrinsics_vipe，
  不是 DMD 条件相机，也不通过 FOV 猜测内参。相机索引取 0、107、213、320。
- 输入 RGB 和 expected-depth 均由原 GS 实际渲染得到，原生 704×480、白背景。
  当前 camera 0 的 RGB 与上一轮 photo-view-000.png 逐像素相同。
- 深度控制来自上述 expected-depth，alpha>0.9 且深度为有限正值才有效；四个视图
  共用逆深度 p1–p99 范围，白近黑远，无效像素为零。控制是相对深度，物理尺度未知。
  深度图包含原 GS 的模糊/空洞，不是独立估计或真值；ControlNet 也是软约束。
- 生成时 RGB 与控制图均放大到 1056×720，比例恰为 1.5，无裁剪、补边或宽高比变化。
- 原画四周裁 11 像素以去除扫描边缘，CLIP 图像编码器之后仍执行自身的中心裁剪；
  保存 actual-clip-style-crop.png，避免把没有被编码器看到的区域视为已提供的参考。

输入、相机、深度、SHA256 及后续结果均位于数据盘：
`assets/lyra2_validation/keyview-stylization-20261215`（相对于项目专用数据根）。
inputs/source-scene.ply、source-cameras.npz、source-metadata.json 另行归档精确原始
写实几何和完整重建相机，并核对 SHA，避免后续 API 终态资产清理影响研究复现。

## 方法与固定权重

使用 SDXL img2img，以原写实渲染作为内容输入；IP-Adapter 的图像参考仅注入
up_blocks.0.attentions.1 风格块，其余 IP-Adapter attention scale 为零，并在实际
加载后检查非零层名称。另用 GS 深度的 ControlNet 保留空间布局。

这是借鉴 [InstantStyle 风格块注入](https://github.com/instantX-research/InstantStyle)
的原生 diffusers 组合；未采用内容特征相减、DDIM inversion、CSD 或其完整训练协议，
因此不称为完整 InstantStyle 或 InstantStyle-Plus 复现，也不继承论文的质量结论。

| 组件 | 固定 Hugging Face revision | 模型卡许可 |
|---|---|---|
| stabilityai/stable-diffusion-xl-base-1.0 | 462165984030d82259a11f4367a4eed129e94a7b | openrail++ |
| h94/IP-Adapter：ViT-H 编码器与 SDXL adapter | 018e402774aeeddd60609b4ecdb7e298259dc729 | apache-2.0 |
| diffusers/controlnet-depth-sdxl-1.0-small | daf3835d036574dff7c158882e8e77b75b024ee5 | openrail++ |
| diffusers/controlnet-canny-sdxl-1.0-small（后续轮廓约束） | edd85f64c5f87dfb6d73762949d9daca16389518 | openrail++ |

权重清单位于 configs/keyview-model-lock.json，最初 23 个文件合计 10488191046 bytes；
发现深度约束不足以保护建筑细节后，补充 320237179 bytes 的 Canny 权重与其配置。
最终 25 个固定文件共 10808429484 bytes，均完成校验。下载前确认 /data 为可写
ext4 数据盘，未使用系统盘回退。
下载器要求显式 LYRA2_DOWNLOAD_PROXY；requests 禁用环境代理继承，分段下载子进程
也清除旧代理后设置指定代理。网络中断保留 partial/aria2 断点，固定 revision、
LFS SHA256 或普通文件 Git blob SHA1 校验通过后才改名。运行时逐个重新核对 SHA256，
只使用本地文件，并设置离线环境和外部 socket 连接拦截。

下载并行仅限三个独立文件的网络传输，推理始终串行；所有所属进程和子进程限制
单逻辑 CPU [127]、库线程 1、nice 10。不升级 Lyra 或 FlashWorld 的依赖环境。

## 实验设置

先在 camera 0 比较 conservative / expressive，再根据真实样例选择多视角配置。

| 配置 | img2img strength | 风格块 scale | depth ControlNet scale |
|---|---|---|---|
| conservative | 0.55 | 0.9 | 0.8 |
| expressive | 0.75 | 1.1 | 0.65 |
| structure_first | 0.65 | 1.1 | 1.0 |
| anchored | 0.30 | 0.55 | 1.2 |
| balanced | 0.40 | 0.65 | 1.2 |
| edge_anchored | 0.35 | 0.6 | 0.8 |
| edge_balanced | 0.50 | 0.7 | 0.7 |
| edge_painterly | 0.65 | 1.0 | 0.7 |
| edge_strong | 0.75 | 1.1 | 0.7 |

edge_anchored / edge_balanced 另加 Canny scale=1.2，后两项为 1.5。Canny 从原 GS
RGB 的 1056×720 输入计算，阈值 40/80、OpenCV 线程 1；不是从生成图反求边缘。
两套 ControlNet 同时使用，不替换源图或重建几何。源图底部的拉丝也可能进入控制，
并没有通过掩盖输入缺陷来宣称重建改进。

调度器采用固定 SDXL 仓库内配置，requested steps=40、CFG=6、每张图 seed=42。
img2img strength 会截短实际去噪步数，records.json 记录实际回调步数与 timestep。
相同 seed 不等于跨视角一致性。提示词针对本幅山水、亭、桥、树的场景，强调宣纸、
矿物色、水墨轮廓和山石皴法；不是通用于任意输入的已验证生产接口。
生成前检查两个 CLIP tokenizer 的正负提示词均不超过 77 tokens。首轮为 57/59，
随后加强相同建筑布局与抑制印章等要求后为 66/67；实际文本存每轮 report.json。
这些是发现失败模式后逐步调整的探索配置，控制方式、提示词和若干参数共同变化，
不是单因素消融，不把效果归因于唯一组件。

## 复现入口

```bash
source scripts/lyra2_env.sh
# 在私有环境中设置用户指定的大流量 LYRA2_DOWNLOAD_PROXY，禁止回退默认代理。
python scripts/download_keyview_models.py
python scripts/prepare_stylization_keyviews.py \
  --scene-dir "$FLASHWORLD_DATA_ROOT/jobs/e8862bba85cc4e23b4c43763c0476627/output" \
  --cameras "$FLASHWORLD_DATA_ROOT/jobs/e8862bba85cc4e23b4c43763c0476627/lyra/scene_cameras.npz" \
  --style test_data/test1.png \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/inputs"
python scripts/stylize_keyviews.py \
  --inputs "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/inputs" \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/pilot" \
  --indices 0 --profiles conservative expressive
```

四视角双约束对照：

```bash
python scripts/stylize_keyviews.py \
  --inputs "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/inputs" \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/four-views" \
  --profiles edge_balanced edge_painterly --edge-control
python scripts/stylize_keyviews.py \
  --inputs "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/inputs" \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/style-only-probe" \
  --profiles edge_balanced --edge-control --indices 107 213 --prompt-mode style_only
```

输出目录必须不存在；已生成的输入可直接复用，不重复渲染或覆盖历史结果。
研究脚本要求显式选择 profile，未将任何配置设为已验收的生产默认。

## 实际结果与判断

六次 CLI 均真实执行成功，共生成 19 张 1056×720 PNG；逐张核对 reader、尺寸、
非退化像素和记录 SHA256。模型与源码环境没有升级。原 PLY 与独立归档的源 PLY
在本轮结束后仍与最初 SHA 一致。未生成新 GS、未修改原场景外观、未启动服务。

| 目录 | 图数 / 实际每图去噪步数 | CLI 总耗时 | 采样 GPU / 进程树 RSS 峰值（bytes） |
|---|---|---|---|
| pilot | 2 / 22,30 | 26.059 s | 16141778944 / 7261536256 |
| structure-pilot | 3 / 12,16,26 | 34.890 s | 16141778944 / 7383068672 |
| edge-pilot | 2 / 14,20 | 34.610 s | 16483614720 / 7870697472 |
| edge-texture-pilot | 2 / 26,30 | 33.590 s | 16483614720 / 6931554304 |
| four-views | 8 / 前四张 20，后四张 26 | 61.156 s | 16483614720 / 7252729856 |
| style-only-probe | 2 / 20,20 | 34.707 s | 16483614720 / 7926108160 |

单张 pipeline 调用实测 1.362–2.882 s，模型加载 3.942–6.614 s；CLI 还包括解释器、
本地权重全量 SHA 校验、导出和证据图等。单张调用不是首次加载或端到端重建耗时。
资源来自外层 run_stage 的 0.25 s 采样，与 report 内 PyTorch allocator 统计分开。
four-views 的启动与同一 CPU 上的回归测试部分重叠，不能横比其加载/CLI 耗时来推导
配置性能；所有阶段均为 CPU [127]、库线程 1、nice 10。没有把整个模型加载到 CPU
进行推理，也没有启动 CPU 压力测试。环境为 RTX PRO 6000 Blackwell、PyTorch
2.8.0+cu128、diffusers 0.35.2、transformers 4.57.1、safetensors 0.5.3。

检查的是实际成图而不是提示词或损失值，结果如下：

1. 只有深度约束时，山石/树丛出现了比 VGG 基线更明确的墨线，但画风偏程式化，
   有重复平行线；桥和亭被大幅改画，新增楼阁、印章和伪文字。因此拒绝直接监督 GS。
2. 降低 img2img/style 强度保住了更多内容，但依然出现伪文字和细节替换。增加 Canny
   后，camera 0 的主要山形、桥和亭的位置保留更好，水面文字/印章消失，笔触也更柔。
3. edge_balanced 与 edge_painterly 均扩展到全部四个视角。较强风格可增强墨线，
   也会增加网格状表面、重复线条和局部偏色；没有充分重现原画细腻皴法和建筑描线。
4. 多视图检查暴露重要失败：camera 107 的红色树丛附近出现楼阁状结构，山上出现
   印章状红块；camera 213 的红色树丛也被改成楼阁。深度和边缘软约束并没有保证
   对象语义及跨视角结构一致。源 GS 自带的底部拉丝仍明显，不算模型新增的绘画笔触。
5. 最后在 107/213 只改正提示词，去掉亭、桥等具体对象名，保留表面风格与原对象
   数量/布局要求；其余 edge_balanced 参数、相机、控制和 seed 相同。楼阁/红印问题
   仍存在，因此这个提示词改动未解决失败。实际 token 数以该轮 report 为准。

camera 0 的 edge_balanced / edge_painterly 在独立 CLI 中重复生成，分别与首次样例
逐像素相同；这只证明同输入同种子的本机重复结果，**不是跨相机一致性验证通过**。

结论：**二维风格增强已验证，但可靠监督固定几何 GS 的质量门槛尚未通过。** 不把
这些独立生成图直接当作全图像素真值投入颜色优化。下一步应优先处理可信区域与
语义/跨视角对应约束，或采用联合视图风格传播，再决定是否拟合 GS；本轮未执行
这些研究步骤。没有通过另建独立古风 GS 回避与写实几何一致的要求。

## 查看产物与验证

以下均相对于上面的结果根目录：

| 文件 | 内容 |
|---|---|
| comparison-with-vgg.png | 同一 camera 0：写实 GS、旧 VGG GS、被拒绝的纯深度样例、中等与较强双约束二维图 |
| details-with-vgg.png | 上述五列的山石、亭、桥局部；只做等比展示缩放，坐标记在 verification.json |
| four-views/comparison.png | 三行：源 GS、edge_balanced、edge_painterly；四列为四个相机 |
| four-views/edge_balanced/view-000.png 等 | 1056×720 原始生成 PNG，不是新 GS 渲染 |
| prompt-comparison.png | 107/213 的原 GS、带场景对象提示词、纯风格提示词对照 |
| verification.json | 19 张图 reader/SHA/非退化检查、源 PLY 不变、重复生成检查和资源汇总 |
| 各目录 report.json / records.json | 完整实际提示词、参数、软件、固定模型、实际去噪步数及时间 |

99 项 CPU 回归与 Ruff 通过；Lyra 环境缺少 API 测试依赖，完整回归使用既有
FlashWorld/API 环境完成，没有为此升级研究环境。GPU 检查确认结束后无 compute
进程，:8000/:8001 无监听。没有把 CPU 协议测试当作图像质量、HTTP 或真实 Lyra
推理证据；本轮实际 CUDA 证据为上述离线 SDXL 二维生成，不是新 Lyra E2E。
