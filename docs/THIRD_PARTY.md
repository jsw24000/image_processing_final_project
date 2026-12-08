# 第三方来源与许可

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
