# test1 固定几何的 GS 颜色优化基线

日期：2026-12-15（Asia/Shanghai）。已实现并实际执行离线基线，交付最终 PLY/SPZ、
颜色数组、相机、原始参考图、多视角 PNG 和连续渲染视频。未接入或启动 API，未调用
写实化供应商、GPT 或扩散模型，未重跑 Lyra 视频/重建。用户确认允许冻结 VGG 提取
特征，只训练 GS 颜色。结果有纸色、墨色与纹理变化，但尚未充分恢复原画皴法和线条。

## 数据与方法边界

- 用户原画：test_data/test1.png，1846×1063；SHA256
  321a78c8f241f01361d8ff31ec7e26a0d3d4fe6fdebf731cf952dd5635d15214。
  与古风任务 a317a996df2d41ba8641519505a7edbc / b93e5bcfa4fa45a5badf136db53ba208
  的原始上传字节一致。原文件保持不变、未提交 Git。
- 写实底座：e8862bba85cc4e23b4c43763c0476627。人工核对桥、亭、山峰等构图对应，
  采用它已有的 1193280 个 SH0 高斯，不把写实输入 SHA 与原画相同作为前提，也不
  宣称两张图像已完成精确像素配准。底座来自既有 Lyra DMD→ViPE/DA3 结果。
- 源 PLY SHA256：a71d106cdf21921c151ab16db95173f571c3c16ac6da504e7d7568e19faca8cb。
  源 SPZ SHA256：bdd00c46461d1a2920e61db067b0f9a9ccace53aa0fc4a676ba2266be2d7d270。
- 使用同一导出坐标系的 scene_cameras.npz，读取 w2c_render 与 intrinsics_vipe，
  渲染原生 704×480；不是 DMD 条件相机。沿既有 321 个相机位置取样，不扩大背面覆盖。
  物理尺度和真实三维精度未知；90° 是生成时轨迹预设，不是带真值的角度精度结论。

结果根目录：
`/data/3dsm/image_processing_final_project/assets/lyra2_validation/appearance-baseline-20261215`。

本基线借鉴 [ARF 的最近邻风格特征匹配](https://research.adobe.com/publication/arf/)，
并采用与 [StyleGaussian 固定几何思想](https://arxiv.org/html/2403.07807v1)一致的约束；
不是这两个方法的完整复现，也不继承其论文速度、画质或训练协议的结论。

## 实现

入口 scripts/optimize_gaussian_appearance.py；通用字段保护和特征损失位于
backend/services/scene_stylization。只优化 RGB，导出时换算为 f_dc_0/1/2；
位置、法线、尺度、旋转、透明度、数量、顺序及相机保持原样，不增删/分裂高斯。
写实颜色不改写。第一版明确仅支持 SH0，拒绝带 f_rest 的高阶场景。

VGG16 来自 torchvision 官方 IMAGENET1K_V1，完整权重 SHA256：
397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0；
553433881 bytes。模型/摘要固定在 configs/appearance-feature-lock.json，权重仅在
数据盘 models/scene_stylization，运行时不下载。只使用 relu2_2 / relu3_1 / relu4_1
特征，网络全部冻结、无网络参数梯度，不训练图像生成器。

参考图四周各裁 11 像素，排除已发现的顶边细红线和扫描边框，再等比缩放到训练
高度；最终使用的参考图保存在 style-reference-crop.png。没有对原图做覆盖写入。

比较三种外观：

1. 原有写实 GS，作为固定底座。
2. 纯 RGB 均值/标准差匹配控制：根据 24 个写实渲染和原画参考计算映射，强度 0.8，
   映射增益截在 [0.25,4]。这是图像统计控制，不称为笔触迁移。
3. 从该控制初始化，训练同一组高斯的 RGB。损失包含中层余弦 NNFM、内容余弦距离、
   RGB 统计、轻量 TV 与颜色正则；高分辨率探索再加入浅层纹理 NNFM。

参考特征和内容特征预计算。每步一个训练相机；NNFM 分块匹配，参考库中层最多
2048、浅层最多 4096 个特征，不为每个高斯存 VGG 特征、不建立百万点全距离矩阵。
RGB 使用 Adam 更新后投影到 [0,1]。随机种子 42。

训练相机索引：
0,14,28,42,56,70,83,97,111,125,139,153,167,181,195,209,223,237,250,264,278,292,306,320。
独立保留 8 个中间相机：7,49,90,132,188,230,271,313；无训练索引重合。

## 实际实验

环境：RTX PRO 6000 Blackwell，PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、
gsplat 1.5.2、SPZ 1.1.0、numpy 1.26.4、plyfile 1.1.2、Python 3.10。
所有实验串行，模型/导出/渲染单逻辑 CPU [127]、库线程 1、nice 10，取得 api.lock，
并在开始前确认没有其他 GPU compute。未更改任何基础环境、驱动或系统设置。

| 目录 | 训练尺寸 W×H | 步数 | 颜色优化计时 | CLI 进程树总耗时 | 采样峰值 GPU / RSS |
|---|---|---|---|---|---|
| pilot-20 | 352×240 | 20 | 0.570 s | 25.388 s | 1369440256 / 2490363904 bytes |
| nnfm-600 | 352×240 | 600 | 7.161 s | 34.038 s | 1369440256 / 2522550272 bytes |
| nnfm-1000-hires | 528×360 | 1000 | 14.709 s | 40.264 s | 1786773504 / 2560393216 bytes |

CLI 总耗时包括解释器/模型准备、缓存、训练、导出与预览，比仅颜色优化计时更完整；
随后独立重载验证、补充归档和交付检查另行执行，没有回填进上述计时。
这些测量仅适用于本机、本场景和该训练网格，不是端到端重建耗时或笔记本速度承诺。
采样资源来自外层 run_stage，0.25 s 一次；report 另有 torch 分配峰值，不能混用。

600 步：学习率 0.005，中层风格权重 1，内容 0.2，统计 0.5，TV 0.002，颜色正则
0.0001；1000 步：学习率 0.003，内容 0.3，新增浅层纹理权重 0.15，其余相同。
两组同时改变了训练分辨率、步数和损失设置，属于探索配置，不是单因素消融。

8 个保留相机的目标函数均值：

| 配置与指标 | 原写实 | 纯调色 | 优化后 |
|---|---|---|---|
| 600 步，中层 NNFM ↓ | 0.406467 | 0.362613 | 0.247370 |
| 600 步，内容距离 ↓ | 约 0 | 0.100845 | 0.210850 |
| 1000 步，中层 NNFM ↓ | 0.399035 | 0.359822 | 0.262607 |
| 1000 步，浅层 NNFM ↓ | 0.278836 | 0.227336 | 0.178397 |
| 1000 步，内容距离 ↓ | 约 0 | 0.103828 | 0.177045 |

不同分辨率的距离不能直接横比。这些是方法自己的特征目标，不是真实三维、原画
还原率或独立画质分数。风格距离下降的同时内容距离增加，存在外观保真权衡。

定性检查了实际导出后的多视角 PNG、保留相机图和 PLY/SPZ 重载对照：纸色、雾气、
墨色和局部纹理有变化，1000 步版本相对 600 步颗粒感较轻，可作为本轮主要查看样例。
这不是经过盲测确立的最优配置。笔触仍偏柔软/颗粒化，未充分迁移原画皴法、树叶和
建筑线条；不能称为已经高质量复原原画。底座自身的模糊、底部条纹和路径外缺失继承。

## 真实导出与独立验证

两组完整配置均输出 1193280 个 SH0 高斯，PLY 各 81143457 bytes。1000 步结果：

- optimized/scene.spz：19571589 bytes，SHA256
  3d5318bce423a96d89407156d2ae7011413f45809a8aeddb787d41e37a02dbf6。
- optimized/scene.ply：SHA256
  55d0bb7db433c545e688fd5db790e552120a99212a167d8bec2a59ede2bde341。
- painting_rgb.npy：按源 PLY 点序保存的 RGB float32 表，供后续共享几何外观使用；
  未实现前端读取或 LoD 混合，不声称已兼容任意浏览器点序映射。

优化脚本和独立 scripts/verify_gaussian_appearance.py 都重新读取实际输出：

- PLY 除三个 f_dc 外的每个字段逐元素相同，包括位置、法线、尺度、旋转、透明度及顺序。
- 源 SPZ 和结果 SPZ 解码后，positions/scales/rotations/alphas 完全相同。
- 完整预览的 81 个相机中，源 PLY 与结果 PLY 的最大 alpha、expected-depth 差均为 0。
  独立验证另从 PLY/SPZ 各自在 0/160/320 相机重载渲染，差也均为 0。
- SPZ/PLY 的原有有损量化差异依然存在；上述结论为各自格式的前后不变，不是 PLY
  与 SPZ 几何完全相同，更不是真实几何准确率。
- 预览颜色先从最终导出 PLY 重新读取，再用字节相同的固定几何渲染，不是二维滤镜
  处理，也不是只展示一张优化目标图。视频均完整解码确认帧数。
- 保留了基底 SPZ、原始参考、原写实输入、metadata 和导出相机，并核对复制 SHA，
  避免原 API 任务过期清理后丢失必要对照。

97 项 CPU 回归通过；新增测试验证颜色导出不变字段/点序、覆盖保护、统计控制，
以及 NNFM 分块等价性和输入梯度。Ruff 通过。本轮没有改变生产模型/Worker/API，
没有用 mock 或未执行的 HTTP 测试作为训练证据。

## 查看与复现

在结果根目录的 nnfm-1000-hires 下：

| 文件 | 内容 |
|---|---|
| comparison.mp4 / comparison.png | 左到右或上到下：写实、纯调色、优化颜色 |
| painting.mp4 | 最终古风颜色 GS 的连续视角渲染 |
| held-out.png | 未训练相机的真实渲染 |
| independent-ply-spz-check.png | 两种格式的源场景与优化场景对照 |
| independent-verification.json | 重新加载实际文件的检查结果 |
| report.json | 完整设置、训练记录、指标、版本、SHA 与保留资产 |

完整视频为 81 帧、8 fps，约 10.125 秒，取样同一原有相机路径；不是新视频模型生成。
configuration-comparison.png 比较两组配置；原始输出与试验日志均保留在数据盘，不提交 Git。

```bash
source scripts/lyra2_env.sh
python scripts/optimize_gaussian_appearance.py \
  --scene-dir "$FLASHWORLD_DATA_ROOT/jobs/e8862bba85cc4e23b4c43763c0476627/output" \
  --cameras "$FLASHWORLD_DATA_ROOT/jobs/e8862bba85cc4e23b4c43763c0476627/lyra/scene_cameras.npz" \
  --style test_data/test1.png \
  --feature-checkpoint "$FLASHWORLD_DATA_ROOT/models/scene_stylization/vgg16-397923af.pth" \
  --output "$NEW_APPEARANCE_OUTPUT" --steps 1000 --preview-frames 81 \
  --train-width 528 --texture-weight .15 --content-weight .3 --learning-rate .003
python scripts/verify_gaussian_appearance.py --case "$NEW_APPEARANCE_OUTPUT"
```

NEW_APPEARANCE_OUTPUT 必须是专用数据盘 assets/lyra2_validation 下尚不存在的新目录；
先协调 GPU，确保本项目服务已停。CPU 限制由入口自动设置。无需安装/重训 Lyra。
原 API 作业被清理后，应使用本轮保留的相机/基底和重新组织的源场景，而不是假定旧
jobs 路径永远存在。后续模型下载仅使用用户指定的项目私有反代，失效时停止，不回退
默认代理。本轮 VGG 初次下载已在该追加指令前完成，未重新下载；私有下载设置已更新。

该交付完成的是固定几何颜色基线及其测试渲染。关键视图生成、受约束透明度变化、
局部交互、API 接入与浏览器性能验收不属于本轮已完成内容。
