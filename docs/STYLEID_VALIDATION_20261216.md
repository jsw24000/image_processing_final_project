# test1 StyleID 二维风格化验证

本轮按用户新要求，不使用人工标注、手工保护区域或手工修补；优先兼顾物体保持与
古风画风。若两者冲突，可接受局部替换，但不能把大范围内容错误当成可用风格收益。
本轮仍是二维验证，不修改 GS，不运行新的 Lyra/DA3，不启动 API 或前端。
随后用户已要求并完成[原视频清晰关键帧监督的三维 GS 优化](STYLEID_GS_VALIDATION_20261216.md)。
下文保留当时二维实验的范围与结果，后续默认 profile 为 balanced（gamma=0.75）。

## 方法与来源

上一轮 [SDXL 参考图重绘](KEYVIEW_STYLIZATION_20261215.md)即使加深度/Canny，仍出现
树丛变楼阁等语义漂移。此次改用 [StyleID 官方 diffusers 实现](https://github.com/jiwoogit/StyleID/tree/d4ea655dc1f7b19e0eac9553ad087132d18bb96f/diffusers_implementation)：
反演内容图与原画，将风格 K/V 与内容 Q 结合，用 gamma 控制内容 Q 的保留比例；
temperature=1.5，采用初始噪声 latent 的 AdaIN。空文本条件、CFG=0，不依靠对象提示词。

固定上游 d4ea655dc1f7b19e0eac9553ad087132d18bb96f，只获取所需四个 Python 文件及
MIT LICENSE，保存于忽略的 third_party/lyra-deps/StyleID。原文件逐字节 SHA256 固定
在 configs/styleid-lock.json，不修改上游文件。不是完整 Git checkout。
scripts/stylize_styleid.py 导入其官方 class/函数，配置官方 CLI 同样使用的模块全局
引用；本地加载取代其联网 loader，避免旧环境安装与包升级。

底模为官方 diffusers 实现支持的 SD 1.5：
stable-diffusion-v1-5/stable-diffusion-v1-5，revision
451f4fe16113bff5a5d2269ed5ad43b0592e9a14；模型卡标注 CreativeML OpenRAIL-M。
不将这次 SD1.5 组合称为原论文 SD1.4 的严格复现，也不继承论文定量结论。
源码与模型共 17 个选择文件、2134231967 bytes，下载需显式 LYRA2_DOWNLOAD_PROXY；
沿用已验证下载器的断点续传与大小/SHA 校验，禁止继承默认代理。运行时重新核验
全部选定文件、仅从本地加载，并设置离线环境及外部 socket 连接拦截。

源数据复用上一轮 inputs，包含原写实 GS 的实际 RGB、原画自动去扫描边框后的
参考，以及独立归档的原始 PLY/重建相机/元数据。源 PLY、原画和 input manifest
均核对 SHA。StyleID 不使用手工语义掩码，也不使用上一轮的深度或 Canny 控制。

## 配置与验证边界

| 配置 | gamma（内容 query 保留） | temperature |
|---|---|---|
| faithful | 0.9 | 1.5 |
| balanced | 0.75 | 1.5 |
| painterly | 0.5 | 1.5 |
| strong | 0.3 | 1.5 |

先以原 GS 相机 0/107/213 测试四档。pilot 内容尺寸 528×360，是原生 704×480 的
精确 0.75 倍，不裁剪或补边；参考图保留全幅，等比近似缩放至宽 528、高度取最接近
的 8 倍数。style-reference.png 归档实际输入尺寸和内容。后续执行更高分辨率或
更多视角时，具体配置以对应 report.json 为准，不把候选设置写成已执行结果。

每张内容图先做无风格注入的反演→还原对照，保存 roundtrip-xxx.png，区分反演本身
丢失的细节与风格注入造成的变化。保留官方每步 attention/inversion 行为；没有用
二维滤镜图冒充 StyleID 推理，也不把成图当作新 GS 渲染或跨视角一致性的证明。

全程单逻辑 CPU [127]、库线程 1、nice 10；GPU 实验串行、取得项目 api.lock 并确认
无其他 GPU compute。权重、缓存、输出均在专用数据盘，源码与文档留在仓库。
未改变其他用户进程、主机代理、驱动或模型环境。

## 运行入口

```bash
source scripts/lyra2_env.sh
# 在私有环境配置用户指定的大流量 LYRA2_DOWNLOAD_PROXY。
python scripts/download_styleid_models.py
python scripts/stylize_styleid.py \
  --inputs "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/inputs" \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/styleid-20261216/pilot" \
  --indices 0 107 213 --profiles faithful balanced painterly strong
```

输出目录必须不存在，失败结果与历史对照不覆盖。资源采样由既有 run_stage 外层
记录，模型内部报告另存推理阶段计时和 PyTorch allocator 峰值。

实际追加了原生尺寸四视角验证：

```bash
python scripts/stylize_styleid.py \
  --inputs "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/keyview-stylization-20261215/inputs" \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/styleid-20261216/native-50" \
  --indices 0 107 213 320 --profiles balanced painterly strong --width 704 --steps 50
```

## 实际执行与判断

两次真实 CLI 成功，生成 24 张风格化 PNG，全部重新读图核验尺寸、非退化像素及
记录 SHA256；另保留七张无风格反演还原图。源 PLY 与独立归档的原始 SHA 一致，
没有执行 GS 拟合或修改其几何、透明度、颜色。API 保持关闭。

| 目录 | 内容尺寸 / DDIM 步数 | 配置与视角 | CLI 耗时 | 采样 GPU / RSS 峰值（bytes） |
|---|---|---|---|---|
| pilot | 528×360 / 20 | 四档 × 0/107/213 | 33.831 s | 4640997376 / 2178600960 |
| native-50 | 704×480 / 50 | balanced/painterly/strong × 0/107/213/320 | 81.306 s | 8120172544 / 2331729920 |

单张风格化 reverse 调用（包括最终像素转出）在 pilot 为 0.820–1.126 s，在 native-50
为 3.071–3.101 s。它不包含该图的内容反演、参考图反演、模型加载及全量文件校验，
不能替代 CLI 耗时。两组同时改变尺寸和步数，不是单因素性能对照。峰值由外层
0.25 s 采样，内部报告另有 PyTorch allocator 统计。GPU RTX PRO 6000 Blackwell，
PyTorch 2.8.0+cu128、diffusers 0.35.2、transformers 4.57.1；CPU [127]/线程 1/nice 10。

人工查看真实成图用于质量判断，没有人工标注参与生成：

- **在这一幅画的四个源视图上，比上一轮 SDXL 参考重绘取得更好的风格/内容折中。**
  古风纸色、山石皴纹与叶片墨点更明显，亭、桥、主山体和红色树丛的大体位置仍可辨。
  在重点检查的 107/213，没有明显重现上一轮红色树丛大范围变楼阁的情况。
- balanced（gamma=0.75）作为优先兼顾的候选；painterly（0.5）增强墨色和局部纹理；
  strong（0.3）更浓重，局部桥栏、人物、岸边与远山细节变化也更明显。当前观察没有
  出现前一轮那样明显的大范围对象替换，但不承诺每个局部严格忠实。
- 用户已允许少量局部替换。按此标准，这组二维目标值得进入后续固定几何外观拟合
  的小规模验证；这不是已经得到改善后的 GS，更没有证明跨相机纹理对应一致。
- 保真仍有限：细小建筑线条、人物和水边细节可能改画；底座本身的底部拉丝、顶部
  条纹与几何缺陷继承并可能被笔触强化。没有补全背面或扩大可用相机范围。
- **纯空文本反演→还原仍有局部明显伪影。** 20 步 107 出现灰色管状区域，50 步的
  107/320 也未完全消除局部结构/条纹异常。原生四图整体 RGB MAE 为 7.071、10.904、
  4.548、7.455（像素 0–255），平均数会掩盖局部错误，不能用它宣称像素保真。
  StyleID 分支额外注入内容 query 和风格 K/V，与无注入 roundtrip 的条件不同；
  不能把二者差值简单解释为风格注入的单独效应，或据此保证物体身份完全锁定。

这只是单幅原画、同一个 GS 的四个相关视角，尚未用多幅不同画作检验通用鲁棒性。
推荐优先采用 balanced/painterly 候选；后续在同一组高斯上拟合颜色，并用未监督
视角与连续相机检查一致性。当前没有执行新的 GS 优化或前端接入。

## 查看产物

根目录：`/data/3dsm/image_processing_final_project/assets/lyra2_validation/styleid-20261216`。

| 文件 | 内容 |
|---|---|
| baseline-comparison.png | 同 camera 0：写实 GS、旧 VGG GS、旧 SDXL 二维、StyleID 三档；等比展示到共同尺寸 |
| four-view-comparison.png | 五行：原 GS、旧 SDXL、StyleID balanced/painterly/strong；四个相机 |
| object-preservation.png | 重点展示 107/213 树丛与建筑的前后差异，不是生成使用的人工区域标注 |
| native-50/balanced/view-000.png 等 | 原生 704×480 PNG，可直接放大查看 |
| native-50/comparison.png | 含有问题的无风格 roundtrip 对照，不隐去负面结果 |
| verification.json | 24 图 reader/SHA、源 PLY 不变、反演还原误差及资源汇总 |
| 各目录 report.json / records.json | 实际源码/权重锁、相机索引、参数、软件及每图计时 |

99 项 CPU 回归与 Ruff 通过。完整回归使用已有 API/FlashWorld 环境，模型推理使用
既有 Lyra 环境；没有通过安装旧依赖来替换它们。CPU 测试没有与 GPU 实验并行。
下载曾遇到 GitHub 元数据 API 403 限流，改用固定提交的原始文件并锁定各文件 SHA，
未更改主机代理或回退到默认小流量代理。上述推理为真实离线 StyleID CUDA 执行，
不是新 Lyra、HTTP E2E 或人工修图。
