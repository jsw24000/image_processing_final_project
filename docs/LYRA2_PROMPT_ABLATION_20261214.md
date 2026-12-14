# 古风场景视频的提示词单因素对照

日期：2026-12-14（Asia/Shanghai）。按用户要求，只替换 prompt，检验 DMD 视频把
古风图解释为墙面绘画的现象是否改善。本轮不启动 API、不调用收费服务、不重新估计
用于准备轨迹的 MoGe 报告，也不预先追加 GS 重建或修改服务默认提示词。

## 固定输入与实际命令

基线为本日已完成的原图完整流程：
`assets/lyra2_validation/painting-multiview-20261214/single-pipeline`。
输入为用户的 7e47499728eb8fb5a808376cac1d0ebf.png，原始 SHA256
31ca26334e381fcf14c8c01b85f5f869811f5bdce3d17b65fe0f80113b638887。
基线已有挂画/折面现象，直接复用其真实视频，不重复生成基线。

新目录为专用数据盘：
`/data/3dsm/image_processing_final_project/assets/lyra2_validation/painting-prompt-ablation-20261214`。
复制原 single-inputs 的 source_image.png、first_frame.png、trajectory.npz、preparation.json，
逐文件 SHA256 确认相同，只改 captions.json 的四个条目 0/81/161/241。
实验计划及原始文件摘要保存在 experiment-plan.json。

固定 seed 42、321 帧、704×480、90° orbit、pose_scale=1、不开 offload、四步 DMD；
名义深度及相机内参继续来自同一首帧 MoGe 报告，未重新选择轨迹。DMD 内部的深度
更新属于正常视频生成过程；不能把随后新帧的深度也视作固定的外部监督。
Lyra source 9fffc9adc37004091ecf26ef03abfb3abdf4d59a、NVIDIA 权重 revision
c178c3fcf12b63cf98f6749999e6ecb63901669f，继续离线加载，官方源码不修改。

实际模型运行串行，逻辑 CPU [127]、库线程 1、nice 10，取得原 api.lock 后执行：

```bash
source scripts/lyra2_env.sh
trial_root="$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/painting-prompt-ablation-20261214"
flock -n "$FLASHWORLD_DATA_ROOT/api.lock" taskset -c 127 nice -n 10 \
  python scripts/run_lyra2.py --inputs "$trial_root/inputs" \
  --output "$trial_root/prompt-only" --stage video \
  --frames 321 --seed 42 --gs-down-ratio 4 --da3-max-frames 64
```

上述输出目录必须尚不存在。最后两个参数为包装器保留的重建配置，本轮 stage=video
不运行该重建分支；视频成功不能标记为完整 pipeline_completed。

## 唯一主动变化：提示词

基线四个分段均为：

```text
A static Chinese ink and watercolor landscape. Layered blue mountains behind a calm lake, mist, a small boat and distant birds. The terrain, shoreline, boat and lighting remain consistent across viewpoints.
```

新四个分段均为：

```text
A fully three-dimensional outdoor mountain-and-lake environment. The camera is situated inside this expansive landscape. The nearby shoreline, boat, lake and distant mountain ranges occupy distinct depths. Camera movement reveals the sides of landforms, with consistent parallax and occlusion between near and distant objects. The terrain and objects remain stationary. All surfaces retain blue ink-wash colors and soft brush-like textures. The outdoor landscape extends continuously beyond the initial field of view.
```

新词强调相机位于环境内、不同深度和遮挡，把水墨限定为表面外观；没有改变 DMD
模式、CFG、深度条件或轨迹。它是整段提示词的替换，不能单独归因于其中某个词。

## 结果

真实视频生成已完成。两段原始视频均逐帧解码通过：321 帧、16 fps、480×704，
即约 20.06 秒。新视频 CLI 295.299 s，内部观察阶段 290.824 s；进程树采样峰值
GPU 79207333888 bytes、RSS 18874703872 bytes。实际 CPU affinity [127]、库线程
1、nice 10。基线视频 CLI 为 352.635 s；跨运行的计时差异不归因为 prompt 加速。

不只检查输入 NPZ：阶段观察器捕获的 generation_conditions.npz 中，实际 321 组
W2C、321 组内参、480×704 首帧深度均与基线逐元素完全相同。移除 captions.json
摘要后，两次 request.json 完全相同；四份部署锁、runtime 软件/资源记录、加载的
LoRA 名称、四次 DMD 调用及各四个去噪时间步均一致。conditions-audit.json 和
comparison-audit.json 保留核对结果。后续深度更新仍随新生成帧正常变化。

在 0/40/80/120/160/200/240/280/320 帧的同步观察中：

- 原提示词约后半程出现的明显灰色顶面、室内墙角，在新提示词对应帧中没有出现；
  画面更像相机位于户外水面与山体之间，说明提示词替换对可见场景解释有改善。
- 新视频的大角度山体仍偏层叠薄片/侧向铺展，没有足够证据确认生成了可靠的山体
  侧面和体积。观察到的视觉改善不能替代深度、GS 或真实三维的验证。
- 因此本轮结论为“视频外观的部分改善”，不能写成“古风几何已修复”。本轮没有
  GS 重建、共享写实几何对齐验证，也没有改变线上默认提示词。

两次使用的整段 prompt 不同，不能确定具体是哪一个词起效。结论仅限此图、seed 42、
此 90° DMD 轨迹，不推广为其他古风输入、其他 seed 或非 DMD 的通用修复。

## 查看资产

以下路径相对本轮实验根目录：

| 内容 | 文件 |
|---|---|
| 新提示词的原生 DMD 视频 | prompt-only/generated/first_frame.mp4 |
| 同步并排视频，左基线、右新提示词 | prompt-comparison.mp4 |
| 0/5/10/15/20 秒对照图 | prompt-comparison.png |
| 2.5/7.5/12.5/17.5 秒对照图 | prompt-comparison-middle.png |
| 无合成标签的原始解码帧 | frames-baseline / frames-new |
| 固定条件、参数与文件验证 | conditions-audit.json / comparison-audit.json |

新原生视频 445801 bytes，SHA256：
6ac96a30770e1bf5d2ab104bdd48204418e37d0ce34bcd99b771cb98d3d17990。
原基线 463513 bytes，SHA256：
be076d06d164d84cb83ec8559d3f89d4bf3e3faf7c57445f6cd64076ba855dd7。
并排视频使用 ffmpeg 单线程、单逻辑 CPU、nice 10，仅添加上方英文标签并同步横排；
原始视频不修改。命令保存在 comparison-video-command.json。

本轮未修改模型或业务代码，不重跑无关的 CPU/HTTP 回归。实际检查包括生成指标、
执行参数、权重锁、软件版本、模型输入数组、完整视频解码和文件 SHA256；只确认
视频阶段成功，evaluation.pipeline_completed=false 符合未重建的实验范围。
结束后 GPU 无计算进程、约 15 MiB 空闲，API :8000/:8001 保持无监听。

## 下一步的边界

新提示词可作为后续单图视频实验的候选，不能凭这一轮直接替换服务默认并宣称质量
修复。若要检验其几何收益，需要另做相同设置的 GS 重建及侧视检查。
用户最终要与写实结果局部对应，单独生成更好看的古风视频仍不提供共享几何保证；
写实 GS 固定几何、仅学习第二套古风外观的路线仍有必要性。本轮没有开展该训练。
