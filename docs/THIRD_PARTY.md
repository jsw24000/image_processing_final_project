# 第三方来源与许可

## Stage 1 小图超分

使用 [Real-ESRGAN v0.2.1](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1)
提供的 `RealESRGAN_x2plus.pth`，SHA-256 为
`49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb`。
项目内只实现兼容该权重的推理网络，结构参考
[BasicSR RRDBNet](https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py)。
上游 [BasicSR 源码许可](https://github.com/XPixelGroup/BasicSR/blob/master/LICENSE.txt)
为 Apache-2.0，[Real-ESRGAN 源码许可](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE)
为 BSD-3-Clause。仓库不分发权重，权重使用范围请另行核对上游发布说明。

## Lyra 2.0 实验部署

Lyra 已完成真实本地及 HTTP 验证。用户明确要求接入，并确认许可允许经原入口进行
团队内部科研远程测试；本机现按该范围试用，未将其视为一般公开生产服务授权。
源码、权重及扩展分别锁在
`configs/lyra2-model-lock.json`、`lyra2-aux-model-lock.json` 和
`lyra2-extensions-lock.json`，不能将下列组件统一按源码 Apache-2.0 处理：

| 组件 | 来源 | 许可 / 核对依据 |
|---|---|---|
| Lyra 2.0 源码 | [官方仓库](https://github.com/nv-tlabs/lyra) | Apache-2.0 |
| Lyra 权重及 DMD LoRA | [模型卡](https://huggingface.co/nvidia/Lyra-2.0) | NVIDIA Internal Scientific Research and Development Model License |
| DA3 nested 权重 | [模型卡](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) | CC-BY-NC-4.0 |
| MoGe 源码 / 所选模型 | [源码](https://github.com/microsoft/MoGe)、[模型](https://huggingface.co/Ruicheng/moge-vitl) | 代码 MIT；HF 模型元数据标 MIT，而当前上游声明权重 CC-BY-NC-SA-4.0，需区分核实；此次仅内部非商业研究 |
| UniDepth V2 | [模型](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14) | vendored 实现声明 CC-BY-NC-4.0；HF 元数据未给独立 license 字段 |
| UMT5 tokenizer | [模型卡](https://huggingface.co/google/umt5-xxl) | Apache-2.0；只下载 tokenizer，文本编码权重来自 Lyra checkpoints |
| CLIP 的 XLM-R tokenizer | [官方模型卡](https://huggingface.co/FacebookAI/xlm-roberta-large) | MIT；只下载 tokenizer/config，按官方代码旧名称缓存，revision 固定 |
| ViPE | [源码](https://github.com/nv-tlabs/vipe) | 主代码 Apache-2.0，嵌入组件分别见其 THIRD_PARTY_LICENSES.md |
| GeoCalib | [源码/权重](https://github.com/cvg/GeoCalib) | 代码 Apache-2.0，权重另为 CC-BY-4.0 |
| DROID-SLAM | [官方源码及下载链接](https://github.com/princeton-vl/DROID-SLAM) | 项目代码 BSD-3-Clause；未将其自动宣称为单独确认的权重许可 |
| FlashAttention / Transformer Engine / Eigen | 官方发行包，见扩展锁 | BSD-3-Clause / Apache-2.0 / MPL-2.0 |

[NVIDIA 许可](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-internal-scientific-research-and-development-model-license/)
授权限定在内部科研、非生产环境，并对部署、分发及公开展示另有限制。用户已确认
本次团队内部科研远程测试的许可，故复用现有入口；不扩展用途，也不由源码许可
推断权重的一般分发或生产服务权限。
原版权及各组件许可保留在忽略的官方 checkout / 数据盘下载中，不向项目提交权重。

## 已有 FlashWorld 系统

| 组件 | 固定版本 / 来源 | 许可 |
|---|---|---|
| FlashWorld 源码 | [官方仓库](https://github.com/imlixinyang/FlashWorld), `424db4487de308a39e5137afbe85e7568a96193f` | Apache-2.0，原 LICENSE 保留在独立 checkout |
| FlashWorld 权重 | [模型卡](https://huggingface.co/imlixinyang/FlashWorld), `6a8e88c6f88678ac098e4c82675f0aee555d6e5d` | 模型卡标注 CC-BY-NC-SA-4.0；不能把源码许可当作权重许可 |
| Wan2.2-TI2V-5B-Diffusers | [模型卡](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), `b8fff7315c768468a5333511427288870b2e9635` | Apache-2.0 |
| gsplat 1.5.2 | [官方仓库](https://github.com/nerfstudio-project/gsplat), `32f2a54d21c7ecb135320bb02b136b7407ae5712` | Apache-2.0 |
| diffusers 开发分支 | [官方仓库](https://github.com/huggingface/diffusers), `447e8322f76efea55d4769cd67c372edbf0715b8` | Apache-2.0 |
| SPZ | [官方仓库](https://github.com/nianticlabs/spz), `a4fc69e7948c7152e807e6501d73ddc9c149ce37` | MIT，已核对该 commit 的 LICENSE |
| cloudflared | [官方发行版](https://github.com/cloudflare/cloudflared/releases/tag/2026.12.0) | Apache-2.0 |

本项目不将上述仓库整份复制进 Git 历史，不分发权重；安装脚本获取固定版本，
依赖中原有版权与许可文件保持不变。FlashWorld 权重用于本次非商业课程实验。
本项目没有为第三方资产重新指定许可，也没有为项目自动添加未经用户选择的整体许可证。

论文：Xinyang Li et al., *FlashWorld: High-quality 3D Scene Generation within Seconds*,
ICLR 2026. [论文页](https://openreview.net/forum?id=2IftRjRB07)。

## 测试图像

- 官方示例：固定源码中的 `examples/1.json`，含嵌入的 704×480 湖岸图及相机轨迹；
  来源为上述 FlashWorld 仓库，仅保留在忽略的第三方 checkout 中，不另行发布图像。
- 自然风景：Hannes Röst，*Fronalpstock big.jpg*，
  [原始来源及署名](https://commons.wikimedia.org/wiki/File:Fronalpstock_big.jpg)，
  选择 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 使用。
  测试下载 Wikimedia 的 1280 像素缩略图，推理再中心裁剪/缩放至 704×480。
  图像是多帧拼接的真实摄影全景，不是单次曝光。测试资产仅存数据盘，不提交公开仓库。

## 兼容层

2026-12-16 StyleID 二维实验使用
[官方源码](https://github.com/jiwoogit/StyleID/tree/d4ea655dc1f7b19e0eac9553ad087132d18bb96f)
的固定 diffusers 文件子集及 MIT LICENSE，逐文件 SHA256 固定在 configs/styleid-lock.json，
原字节及许可保留于忽略的依赖目录，未修改或随本项目重新分发该子集。底模采用其
diffusers 实现支持的 SD1.5，
[固定模型卡](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/README.md)
声明 CreativeML OpenRAIL-M；不分发权重，不将这次组合称为论文 SD1.4 定量复现。

2026-12-15–16 二维古风关键视图实验另使用 SDXL base 1.0、IP-Adapter SDXL ViT-H、
small depth/Canny ControlNet，固定 revision/文件见 configs/keyview-model-lock.json。
[SDXL 模型卡](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/462165984030d82259a11f4367a4eed129e94a7b/README.md)
与 [ControlNet 模型卡](https://huggingface.co/diffusers/controlnet-depth-sdxl-1.0-small/blob/daf3835d036574dff7c158882e8e77b75b024ee5/README.md)
与 [Canny 模型卡](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0-small/blob/edd85f64c5f87dfb6d73762949d9daca16389518/README.md)
标注 openrail++，
[IP-Adapter 仓库模型卡](https://huggingface.co/h94/IP-Adapter/blob/018e402774aeeddd60609b4ecdb7e298259dc729/README.md)
标注 apache-2.0；此处记录仓库声明，不为内含的预训练图像编码器或底模重新指定许可。
只在专用数据盘保存权重和下载元数据，不随项目 Git 分发。
风格块选择参考 [InstantStyle](https://github.com/instantX-research/InstantStyle)，
使用已安装 diffusers 的原生实现，没有复制或修改上游源树；不是完整 Plus 方法复现。

2026-12-15 离线 GS 颜色基线使用 torchvision 官方 VGG16 IMAGENET1K_V1 预训练特征，
只加载 features，所有网络参数冻结。公开下载 URL 与完整 SHA256 固定在
configs/appearance-feature-lock.json，权重保留数据盘，不随源码分发；依赖沿用既有
torchvision 0.23.0+cu128 及其自带声明。损失设计参考
[ARF](https://research.adobe.com/publication/arf/) 与
[StyleGaussian](https://github.com/Kunhao-Liu/StyleGaussian)，新模块为本项目独立实现，
不是它们的完整复现，不复制其训练数据、完整训练协议或性能结论。

2026-12-08 接收队友 handoff_backend v1.1。其 processing.py 小波/边缘参考算法以
源码集成到 backend/services/image_translation/processing.py，来源和原包 SHA256
见 IMAGE_SERVICES.md；仅整理导入与模块说明。其 service/provider/HTTP 边界按本后端
Settings、资源限制及鉴权进行适配。交接包未提供独立许可证，不为其另行指定许可。
新增 PyWavelets 1.8.0（MIT），继续使用已有 opencv-python 4.12.0.88；保留依赖自带许可。
生图模型通过用户配置的外部服务调用，不在仓库分发其权重或替其声明许可。

- PyTorch 采用 2.8.0+cu128，而非上游 requirements 的 2.6.0，以运行 sm_120。
- 不安装可选 SageAttention，使用上游提供的 PyTorch SDPA 路径。
- Adapter 直接复用官方 `GenerationSystem.generate` 和相机归一化，
  源码保持干净。离线缓存 `refs/main` 指向固定 Wan revision，避免运行时漂移。
- 固定 diffusers 的分片 Hub loader 在 offline 模式下仍尝试 model_info 请求，
  已实际复现 OfflineModeIsEnabled。Adapter 在初始化期间将五个官方组件的
  from_pretrained 路径重定向为固定本地 snapshot，初始化后恢复原方法；
  不改模型类、权重或网络结构，不需要运行时 Hub 网络。
- PLY exporter 修正上游将全部 SH 字段命名为 `f_dc_*` 的格式：保留三个 DC、
  其余 SH 以标准 `f_rest_*` 按颜色通道优先排列，并写入零法线、opacity logit、
  log scale 和 wxyz rotation。不修改生成网络或 Gaussian 参数。
- 实测发现官方 SPZ exporter 的 quaternion 下标排列不符合 SPZ 的 xyzw 约定。
  使用非对称 quaternion 的独立小场景验证：标准 PLY reader 返回正确 xyzw，
  官方 exporter 的 SPZ reader 返回另一排列。当前用 SPZ 官方库读取标准 PLY 再压缩，
  保持 Gaussian 方向和 SH 通道，并以完整 reader 的 round-trip 测试验证。
  当前固定 SPZ 1.1.0 默认写出 SPZ v3；Web viewer 应选择支持该版本的读取器。
