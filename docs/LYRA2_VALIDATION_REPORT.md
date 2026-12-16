# Lyra 2.0 DMD 部署与验证记录

记录日期：2026-12-11。**独立部署与官方/项目 81、161 帧真实 DMD→ViPE→DA3→GS
评估已完成；自由视角收益不足。初始决策是保留独立实验，用户随后明确追加接入及
团队内部科研远程试用，并确认许可；兼容集成和真实 Lyra HTTP E2E 已通过。**
当前试用选择 Lyra、保留 FlashWorld 回退；新增验收见末尾“追加内部科研服务接入”。
中间的未迁移描述是初始阶段记录，不代表追加集成后的状态。以下成功均有实际模型、读取器及渲染证据；安装、
下载和 CPU 协议测试本身不作为模型推理证据。

## 起始状态

独立仓库 `main`，起始 HEAD 与 HTTPS 查询到的 `origin/main` 均为
`a613e4ef8117a1e8f44102edff6cf6f4bfb94bf5`，工作区干净。
SSH 22 端口查询超时；未修改 remote，改用公开 HTTPS 只读核实。

后续检查确认直连 SSH 443 同样超时；采用进程级 HTTP CONNECT 代理及 GitHub 官方
SSH 443 入口后，已成功认证为 `jsw24000`，只读 `ls-remote` 再次核实远端 main 与
上述 HEAD 相同。使用已有主机密钥严格核验并禁用 known_hosts 自动更新，未修改
全局 SSH 配置、仓库 remote 或父仓库。上面记录的是起始审计；本次源码及文档交付
位于独立仓库 main，最终提交 SHA 以 Git 历史和交付消息为准。

默认沙箱看不到 GPU，并把数据盘显示为只读；真实主机的只读检查确认：

| 项目 | 本次初查 |
|---|---|
| GPU | RTX PRO 6000 Blackwell，97887 MiB，驱动 570.211.01 |
| 既有 GPU 进程 | 本项目 FlashWorld Worker 约 28296 MiB，Xorg 约 4 MiB |
| Toolkit | nvcc 12.8.93；未修改驱动或系统 CUDA |
| CPU 内存 | 188 GiB，总 available 约 176 GiB |
| 数据盘 | `/data`，ext4，真实挂载 rw，约 6.4 TiB 可用，专属目录可写 |
| API/队列 | 在线，model_ready=true，Worker idle，queued=0/running=0 |
| 服务会话 | 本项目 API 与 ngrok 正在运行；未切换模型或公网入口 |

后续 GPU 实验前仍需复查资源和队列，不能依赖此快照。

## 版本与路径

| 组件 | 固定版本 / 当前状态 |
|---|---|
| Lyra 源码 | `9fffc9adc37004091ecf26ef03abfb3abdf4d59a`，稀疏检出推理/示例/脚本 |
| ViPE 子模块 | `b7cac64616763bc755009db79a1815c7cdc9b130` |
| DA3 子模块 | `1ed6cb8eee386a3c94077d907b09c7aa1c312cd8` |
| NVIDIA 权重 revision | `c178c3fcf12b63cf98f6749999e6ecb63901669f` |
| 主 checkpoints 清单 | 75 文件，97010390452 bytes；含零字节 DCP shard，全部大小/SHA256 校验通过 |
| 辅助模型清单 | DA3/MoGe/UniDepth/UMT5 与 XLM-R tokenizer，共 9467354110 bytes，全部 SHA256 校验通过 |
| 独立 Python | 数据盘 Conda prefix，Python 3.10.22；运行依赖/扩展已安装，pip check 与全锁离线解析通过 |
| CUDA 组件 | PyTorch 2.8.0+cu128 / torchvision 0.23.0+cu128；sm_120 矩阵、rotary、TE/cuDNN、ViPE Lie、gsplat 真实组件检查通过，非完整模型推理 |

源码 `third_party/lyra/` 已忽略。数据目录：

```text
/data/3dsm/image_processing_final_project/
  envs/lyra2/
  models/lyra2/nvidia-lyra2/checkpoints/
  cache/lyra2/{huggingface,torch,extensions,tmp,wheels}/
  cache/pip/                    # 兼容 wheel 的共享下载缓存
  assets/lyra2_validation/
  logs/lyra2-*.log
```

主/辅助权重锁保存 revision、大小和 SHA256，扩展来源另存于
`configs/lyra2-extensions-lock.json`。完整权重下载及校验已完成，完整模型推理证据见
下文各实验记录。环境版本清单单独保存，不冒充模型验收证据。

## 官方源码核对

`lyra2_custom_traj_inference --use_dmd` 加载官方 `dmd_distillation.safetensors`，
权重系数 1.0，使用固定 4 步 DMD scheduler。已实际观察一次 DMD 调用、4 次去噪，
执行 timestep 为 `[1000, 937.5, 833.3333, 625]`，与运行时 scheduler 一致。
默认输入 H×W=480×832；NPZ 使用 W2C、像素内参和原始尺寸，CLI 会缩放内参，默认
pose_scale=1.1。生成阶段默认使用 DA3 深度及 MoGe 尺度对齐，不能将此尺度宣称为
已标定米制尺度。captions.json 以整数帧索引为键，按 chunk 起点选择最近的前序描述；
81 帧可使用一条稳定描述，无需视觉语言模型或收费 API。

重建入口默认使用 ViPE 和 Lyra 微调 DA3，保存 `vipe_predictions.npz`、`cameras.npz`、
`reconstructed_scene.ply`，再读取真实 PLY 渲染 `gs_trajectory.mp4`。默认 ViPE 还依赖
UniDepth、GeoCalib、DROID。GeoCalib 与 DROID 现已完整下载、校验大小/SHA256，并以
真实 PyTorch CPU 读取器验证有限张量：分别 889/102 个 tensor，28951604/4004871
个元素。随后完整 ViPE GPU 相机估计已在官方及项目视频中执行。清单在
`configs/lyra2-torchhub-lock.json`；这两项 SHA256
为完整官方文件的实测值，不冒充发布者提供的摘要。

DA3 exporter 写出 log scales、默认 opacity logit、channel-major SH rest，直接导出
rotations。实际 SH0 PLY 已用真实读取器和独立 GPU 渲染器核对；扩大视场后的
SPZ 比较发现了位置范围溢出，已增加完整场景/相机一致缩放和逐点误差检查，见下文。

## 部署排查

用户已修正大流量代理地址；具体值只用于私密进程环境。主机同时存在大小写代理变量，
requests/pip 优先小写；首次仅覆盖大写变量仍走旧路由。已停止该下载器并同步覆盖
全部相关变量后续传，未改全局代理。

反向代理可访问 GitHub/HF/PyPI，但多 GB 响应出现 IncompleteRead：DA3 的
6759558100-byte 文件在 80486128 bytes 时断开。普通 snapshot_download 未在该错误中
完成自动恢复。现采用严格检查 Content-Range 的 32 MiB 分段，保留已收字节并在最终
核对 SHA256 后生成完整 manifest。

为缩短大文件尾部等待，后续使用数据盘独立工具环境中的固定 aria2 1.37.0，保留
`.aria2` 分段控制文件并强制完整 SHA256。提高到 8 文件×8 连接后，实查发现重建
checkpoint 和一个分片因 `SSL/TLS handshake failure: protocol error` 终止；父进程仍在
等待其他 future，不能据其存活推断所有传输正常。现按活跃子任务与错误码检查，
将并发降低为 4 文件×4 连接；仅对已确认失败的瞬断传输作有界续传重试，控制状态
每 5 秒保存，单任务失败立即打印无 URL 的诊断并取消尚未开始的下载。未取消证书
验证，未更换代理地址或重下已完成文件。随后全部下载与最终完整校验已通过。

本机 Conda 拒绝将现有 FlashWorld prefix 作为 clone 源，未改动原环境。新 Lyra prefix
已还原，继续在独立 prefix 安装并复用 wheel 缓存。PyTorch 索引的 NVIDIA 依赖下载
较慢，改从 PyPI 安装同版本 CUDA 依赖，再安装 cu128 Torch wheel。

Decord 0.6.0 公开 wheel 的文件名声明 py3-none，内部 WHEEL 却标为 cp36-cp36m，且
RECORD 有过期的元数据摘要。先在 Python 3.10 实际解码已有 346 帧预览，首帧与 OpenCV
平均 RGB 误差为 0，再用可复现脚本重建 WHEEL/RECORD。逐文件验证所有 Python/C++/
二进制载荷与官方文件完全相同，不改模型代码；重装后的真实解码再次通过。
在数据盘中立目录、清空 PYTHONPATH 后，独立环境 `pip check` 通过。直接在项目根执行
会扫描 FlashWorld editable egg-info，并错误地把 API 包依赖也算到 Lyra 模型环境。
修复脚本及新旧包摘要保留在本项目脚本与数据盘 cache，不修改原 FlashWorld 环境。

实际 CUDA 组件检查发现 TE 2.6.0 的 cu12 wheel 依赖 `libcublas.so.13` /
`libcudart.so.13`，导入失败。NVIDIA 在
[官方问题记录 #2040](https://github.com/NVIDIA/TransformerEngine/issues/2040) 确认打包问题，
发布 `2.6.0.post1` 修订。core/PyTorch binding 统一锁到 post1，重新构建后真实复测通过；
不安装系统 CUDA 13，也不替换现有 FlashWorld 依赖。

## 已执行与待执行验证

| 项目 | 结果 |
|---|---|
| 新增部署保护 CPU 测试 | 11 passed：独立解释器拒绝/接受、存储/校验/符号链接/Range 续传 |
| 新增输入及轨迹 CPU 测试 | 11 passed：四轨迹真实位移、30° 环绕、W2C 首帧、帧数约束、两种输入比例及内参 |
| 真实 CPU 进程组测试 | 2 passed：超时与 SIGTERM 均清除自有父/子进程，独立哨兵继续运行；不模拟模型推理 |
| 全部现有及新增 CPU 回归 | 最终 59 passed，单核/低优先级执行；1 条已有 Starlette 弃用警告 |
| SPZ 范围与相机一致性 CPU 测试 | 2 passed：实际复现溢出、真实序列化及投影不变、保留既有文件；非模型推理 |
| CPU 资源限制 | 4 passed：真实子进程单核/低优先级、后代继承、父进程保持原设置、拒绝超出范围配置；无压力计算 |
| 新增 Python Ruff / shell 语法 | 通过 |
| 运行依赖解析及安装 | 精确 pip 计划 206 文件全部下载成功；DA3 声明依赖已补齐；最终中立目录 `pip check` 无依赖冲突 |
| 官方 FlashAttention 2.8.3.post2 wheel | 官方 SHA256 通过；FP32 rotary 真实 CUDA 运算与显式参考值对照通过 |
| GeoCalib / DROID checkpoint | 完整大小、SHA256、CPU 张量读取通过；后续完整 ViPE GPU 相机估计通过 |
| 独立环境 CUDA 基础矩阵运算 | 通过，128×128，finite=true，Torch allocator 峰值 8765440 bytes；不是模型推理 |
| ViPE、DA3、TE/gsplat 组件验证 | TE post1 BF16 cuDNN 注意力与 PyTorch SDPA 对照通过；ViPE SE3.exp CUDA、gsplat 单合成 Gaussian 渲染通过；DA3/MoGe 导入通过；仅组件检查，非模型推理 |
| 官方视频 / 重建 CLI 导入及 `--help` | 离线通过；非真实推理 |
| 辅助 HF 权重 | DA3、MoGe、UniDepth、UMT5 与 XLM-R tokenizer 全部完成固定 revision、大小和 SHA256 校验，完整 manifest 已生成 |
| UMT5 tokenizer | 离线 T5TokenizerFast 通过，单条山水提示词 22 个有效 token，padding 到 1×512；非文本编码器推理 |
| GeoCalib / UniDepth | 使用真实 checkpoint 离线 CPU 单帧推理通过，输出有限；非 ViPE SLAM、非模型重建 |
| DA3 单图深度 helper | 官方 `_da3_infer_depth_intrinsics_single` 离线 CPU 通过：加载 13.832 s、推理 17.534 s、输出 480×832；隐藏 GPU，官方 CPU autocast 为 FP16；未运行微调 recon checkpoint / GS 分支 |
| 官方示例 DMD→GS | 已通过，81 帧视频和 81 帧真实 PLY 渲染均完整解码；7058016 GS / SH0 / SPZ v3 |
| 项目山水图 DMD→GS | 写实三轨迹及原画 81 帧完整通过；704×480 单核 81/161 帧完整通过 |
| SPZ/自由视角/FlashWorld 对照 | 官方、三种写实及原画已真实渲染；SPZ 范围修复后渲染一致性通过 |
| Lyra HTTP E2E | 质量条件未满足，未接入后端，因此未执行；不以原 FlashWorld 检查冒充 Lyra E2E |
| 原服务恢复检查 | 本地及经明确授权的原 ngrok 历史任务/元数据/SPZ 分段读取通过，未新增生成或付费调用 |

组件检查实际使用 Torch 2.8.0+cu128、torchvision 0.23.0+cu128、FA 2.8.3.post2、
TE 2.6.0.post1、gsplat 1.5.2（固定 Git commit）、ViPE 0.1.1+pt28cu128。
五个 CUDA 组件合计 Torch allocator 峰值 46170624 bytes，reserved 65011712 bytes；
这不是 Lyra 生成显存。逐项结果保存在数据盘 `assets/lyra2_validation/cuda-components.json`。
版本清单 `configs/lyra2-environment-inventory.txt` 记录实际安装环境；原生扩展及
cu128 wheel 仍须按 setup 脚本和锁文件部署，不能把该清单当作普通 PyPI 安装列表。
`constraints-lyra2.txt` 将该清单作为版本约束引用，固定已验证的传递依赖；constraints
不负责安装其中的原生包，不会用 PyPI 同名版本替代固定来源的源码构建。
完整锁约束的 `pip install --dry-run --no-index` 已通过。补齐 DA3 声明依赖后实际环境
使用 platformdirs 4.12.4、typing-extensions 4.16.0、filelock 4.1.0；已把 requirements
中的三处旧值对齐，解决首次全锁解析发现的冲突，没有重新安装或修改已实测环境。

额外在 TE 默认后端选择策略下运行 40 heads×128 dims、257→257 自注意力及
257→512 交叉注意力，均与 PyTorch SDPA 参考值一致。DEBUG 日志确认两次均实际选择
`FusedAttention (sub-backend 1)`；TE 2.6.0.post1 不将 FA 2.8.3.post2 作为受支持的注意力
后端，但该 FA 版本的 rotary 入口已单独实测。未通过强制切换算法掩盖默认策略失败，
完整 81 帧和 161 帧模型随后均已实测通过。

MoGe 已用完整本地 checkpoint 在 CPU 执行真实单帧估计（未占用服务 GPU）：

| 输入 | 加载 / 推理时间 | 有效内容像素 | 非米制深度中位数 D |
|---|---|---|---|
| 官方 example_1 | 6.191 / 14.406 s | 261736 | 1.137891 |
| 项目写实山水 | 5.704 / 14.191 s | 180131 | 1.959935 |
| 项目水墨原画 | 6.212 / 15.798 s | 330770 | 1.535597 |

相同的完整上传图等比缩放并复制边缘 padding 到 832×480，未裁掉主体。写实图左右各
59 px，原画左右各 56 px padding。内参使用 MoGe 对实际模型输入的估计，不宣称真实
相机标定。深度统计排除 padding、无效 mask 及非正/非有限深度；保存深度 NPZ、估计
内参、完整 source/input 哈希和耗时。四种写实图轨迹及原画 landscape 输入均在推理前
准备，后续实际执行情况见各实验。横移幅度为 0.25D，前进 0.30D，组合含真实平移及受限
12° yaw，orbit 为 15°、半径 D 的小弧线；首帧 OpenCV W2C 单位阵，pose_scale=1。
生成条件轨迹与将来的重建估计轨迹分别保留，二者未知变换仍为 null。

已有 FlashWorld 场景的独立标准 PLY/SPZ CPU 读取通过，实际点数 4055040、SH 2、SPZ v3。
位置量化最大误差 0.0001220703125（场景坐标单位），activated opacity 最大误差
0.001960814，四元数等价旋转的最大角误差约 0.247°。读取及参数核对 13.132 s，
本进程 CUDA allocator 为 0。此处仅验证格式和压缩参数，不证明自由视角质量或
PLY/SPZ 实际渲染一致；后续 GPU 实查另见下文。详情存于数据盘
`assets/lyra2_validation/flashworld-asset-readers.json`。

已有 `assets/handoff-e2e-20261208-1/{original,realistic}/`，及数据库任务的
`jobs/<id>/upload.png` 可以复用。较新两份 FlashWorld 保存结果：

| job_id | 上传尺寸 | Gaussian / SH / SPZ | 保存的推理 / 总生成时间 |
|---|---|---|---|
| `43f817dab3f54a65b02f6a48737445f4` | 1024×688 | 4055040 / 2 / v3 | 10.671 / 31.973 s |
| `b34baaaa38934d6aa88954211ee93062` | 1024×683 | 4055040 / 2 / v3 | 11.212 / 31.401 s |

上表来自已有 metadata，属于历史记录，非本次新推理或 Lyra 对比。已人工查看完整上传图确认：43f817… 为写实山水，b34baa… 为对应水墨原画，均有前景
山石/树木、中景湖岸/船只、远景群山。不能将已中心裁剪的 input.png 冒充完整原始输入。本次没有重新
调用写实化供应商。

## 官方完整启动尝试

首轮 `official-example-1-81` 在 VAE/CLIP 初始化后失败，未执行 DMD 去噪，未生成视频
或 GS。原因是官方 `CLIPModel` 额外构造 `xlm-roberta-large` tokenizer；原辅助清单
漏掉该依赖。离线限制正确阻止网络回退，未通过临时联网掩盖缺项。

失败阶段 wall 19.420 s，采样 CPU 进程树峰值 18321969152 bytes、NVML GPU 峰值
6383730688 bytes、Torch allocator 峰值 5095068672 bytes；这些仅是失败初始化数据，
不是完整模型性能。日志、命令、资源及 failed evaluation 保留在该实验目录。
退出恢复钩子已恢复 API，健康检查通过且队列为空；model_ready=false 表示原服务
恢复后尚未再次加载模型，不能宣称保持热驻留。

已将 XLM-R tokenizer/config 4 文件（14166410 bytes）补充到辅助锁，固定 canonical
revision `c23d21b0620b635a76227c604d44e43a9f0ee389`。按官方实际请求的旧仓库名
`xlm-roberta-large` 建立标准私有 HF 缓存，下载 URL 指向固定的 FacebookAI 官方仓库，
未改官方源码或使用假的 tokenizer。新增项大小/SHA256 已校验；使用官方
`HuggingfaceTokenizer` 类、精确旧名称离线通过，XLMRobertaTokenizerFast、vocab 250002、
输出 1×512。只下载 tokenizer/config，未下载额外语言模型。

## 官方示例成功实测

`official-example-1-81-r2` 已完整通过：seed 42，pose_scale 1.1，480×832、16 fps、81 帧，
未启用 offload。运行时观察到 DMD LoRA 和四次去噪，timestep 与 scheduler 一致。
ViPE 与 Lyra 微调 DA3 实际执行，日志确认从 custom recon checkpoint 加载 1383 项参数，
没有退回 base DA3 的提示。最终 PLY 重新加载并渲染成 81 帧 GS 视频，两个视频均完整
解码通过；PLY/SPZ 真实读取器检查有限值、点数和 SHA256 通过。

| 阶段 | 实测秒数 | 范围 |
|---|---:|---|
| 主模型加载 | 41.494 | 含 VAE/CLIP/net 初始化与 DCP 载入，不含后续 LoRA |
| DMD LoRA 加载 | 3.232 | 官方蒸馏权重 |
| 生成阶段 DA3 / MoGe 加载 | 10.419 / 3.335 | 首帧深度辅助模型 |
| T5 文本编码 | 16.733 | 含该调用的编码器加载 |
| 视频生成部分 | 59.116 | 含条件构造、DMD、VAE 与深度更新；其中 DMD 采样 36.334 |
| 完整视频子进程 wall | 149.029 | 包含 Python/Torch 启动及模型加载 |
| 重建 DA3 加载 | 29.960 | Lyra custom checkpoint |
| ViPE 加载 / 相机估计 | 4.829 / 12.063 | 真实 81 帧输入 |
| DA3 Gaussian 推理 | 14.508 | 真实 GS 分支 |
| 完整重建子进程 wall | 85.178 | 含 PLY 导出、独立 PLY 渲染与视频保存 |
| 标准 PLY→SPZ 与读取校验 | 15.446 | 含复制、压缩、真实读取及摘要 |
| 本次完整任务 wall | 250.082 | 约 4 分 10 秒，GPU 中无预先驻留 Lyra；文件缓存已预取 |

峰值 NVML 进程显存 79897296896 bytes（约 74.41 GiB），CPU 进程树 RSS
31416795136 bytes（约 29.26 GiB），均以 0.25 s 采样；Torch allocator 峰值
70423498240 bytes，reserved 峰值 79110864896 bytes。不同口径不混用。
重建阶段单独 GPU 峰值 43339743232 bytes，CPU 树峰值 21103579136 bytes。

最终 7058016 个 Gaussian，SH0（DC-only），SPZ v3。PLY 479945505 bytes，SHA256
`bf0cde2c26b4c0234864171f039d6c197a3c661c08c7ea5f98d6278ce87fc6f6`；SPZ
113004343 bytes，SHA256 `3c37faa1404a4b9fe563693e5edc10d01483c9c41b38e93db8913d490c4118ef`。
字段为 xyz、normals、f_dc_0..2、opacity、scale_0..2、rot_0..3；使用标准读取器激活，
未重复作 FlashWorld normalization 或 logit/log-scale 写入变换。

首个成功进程曾报告 Torch JIT 缓存父目录缺项，后续已在数据盘补齐，不为该警告
重跑生成。首个成功重建的 export/render 细分观察点被 DA3 模块重载清掉，因此没有
单独这两项计时；完整重建 wall 与真实资产证据保留。后续项目任务已将观察点移到
模块重载后，避免把缺失计时填为 0。实际解码对照图为实验目录 `observation-vs-gs.png`，
可见车体/轨道主体随视角变化，边缘仍有缺口与模糊；自由邻近视角及 SPZ 渲染一致性
还需后续独立测试。

## 项目写实图横移实测

`project-realistic-lateral-81` 完整通过。原始 1024×688 图像等比缩至 714×480，左右
各复制边缘 59 像素，得到 832×480；不裁掉原始构图，但边缘带会引入重复纹理。
使用实际 MoGe 首帧深度有效内容中位数 D=1.959935，横移 0.25D；pose_scale=1，
seed=42，81 帧、16 fps、DMD 四步，无 offload。深度和内参均为模型估计，不是标定
或米制信息。实际生成条件已保存为 `generation_conditions.npz`。

| 阶段 | 实测秒数 |
|---|---:|
| 主模型加载 / LoRA | 63.391 / 3.227 |
| DA3 / MoGe 加载 | 10.979 / 3.401 |
| T5 编码（含加载） | 17.616 |
| 视频生成（含深度更新；DMD 子集） | 59.811（36.760） |
| 视频子进程 wall | 173.619 |
| 重建 DA3 加载 | 25.694 |
| ViPE 加载 / 相机估计 | 4.645 / 11.320 |
| DA3 GS 推理 | 13.884 |
| PLY 导出 / 最终 PLY 渲染 | 19.903 / 0.749 |
| 重建子进程 wall | 83.109 |
| 标准 SPZ 转换与资产校验 | 13.857 |
| 端到端 wall | 271.007 |

NVML 采样峰值 80021028864 bytes（约 74.53 GiB）；CPU 树 RSS 31352434688 bytes
（约 29.20 GiB）。重建 GPU 峰值 43339743232 bytes，CPU 树峰值 21103505408 bytes。
最终 7058016 GS、SH0、SPZ v3；PLY 479945505 bytes，SPZ 118966046 bytes。完整 SHA256
及各阶段记录位于实验目录 `evaluation.json`，未重新执行付费写实化或 FlashWorld 推理。

实际解码的 `observation-vs-gs.png` 展示 DMD 视频及最终 PLY 渲染的首/中/末帧。
初步观察保留树木、山石、湖面主体，存在边缘条纹、GS 模糊和局部拉伸；画面横移
幅度有限，不能据此宣称几何优于 FlashWorld。实际条件相机 C2W 横移约 0.489984，
首帧经官方对齐的 DA3 深度中位数约 3.736567，相对该深度约 0.131D，而非输入
MoGe 深度定义的 0.25D。ViPE 重建处于另一未知尺度，不能直接比较两组世界坐标
平移数值；生成到重建的可靠变换仍为 null。

首次 forward 任务在视频阶段受到 SIGTERM，中断原因尚未查明，没有完成视频或
重建，不计为成功。保留原目录；新增 SIGTERM 资源落盘与明确拥有的进程组清理，
真实 CPU 子进程测试验证会清理忽略 TERM 的后代，且不影响独立哨兵进程。
完整 CPU 回归 49 项通过（一个已有 Starlette 弃用警告）。forward 重试使用系统信号
跟踪辅助诊断，其时间受跟踪开销影响，需与普通推理性能分开解释。

## 项目写实图前进实测及主机重启

`project-realistic-forward-81-r2` 的真实 81 帧 DMD 视频已完成；LoRA 与四次去噪均有
运行记录。随后重建进程中断，没有完整结果。20:05 检查发现主机启动时间为
20:02:19，原进程和 tmux 均已消失；此轮跨主机重启，不能作为连续端到端计时。
重启前信号跟踪文件为空，不能据此证明首次 forward 中断的原因。

已保留 `interrupted-reconstruction-before-reboot/` 中的命令、日志及事件记录，从
已有视频续跑 ViPE+DA3，避免重复生成。续跑重建 wall 83.503 s，SPZ 转换与校验
15.556 s，本次续跑 wall 99.579 s。DA3 加载 27.056 s、ViPE 加载/估计
5.426/11.618 s、DA3 GS 13.844 s、PLY 导出 16.796 s、最终 PLY 渲染 0.697 s。
重建采样 GPU 峰值 43339743232 bytes，CPU 树峰值 21095411712 bytes。

保留视频子进程 wall 377.500 s，主模型加载 212.822 s，DMD 40.000 s；这一轮使用
strace 系统调用/信号跟踪，不能与普通 149–174 s 视频阶段直接比较。视频 GPU 峰值
80018931712 bytes，CPU 树峰值 31390191616 bytes。

最终 7058016 GS、SH0、SPZ v3；PLY 479945505 bytes，SPZ 118187358 bytes；两个视频
均实际解码为 81 帧。完整 SHA256 见该目录 `evaluation.json`。实际对照图位于
`evidence-forward-r2/observation-vs-gs-0.png`：DMD 视频表现出前景山石/树木放大及远山
相对较小的变化，但最终 GS 渲染比视频明显模糊，山石、树冠出现重影和拉伸。
视频效果不能替代最终 3DGS 质量结论，需要继续独立自由视角对照。

重启后只读核对 SQLite 仍为 completed 32 / failed 3，原 `.env` SHA256 一致、mode 600。
已恢复原 FlashWorld API 与原 ngrok 会话；不将 tmux 启动成功当作公网验证通过。
后续 standalone GPU 测试仍按空闲队列/明确所有权检查协调自身 Worker。

## SPZ 坐标范围修复及独立渲染

扩大视场后，实际 PLY/SPZ 渲染出现差异。逐点核查发现：写实 lateral 的 23712 个点、
forward 的 52 个点、landscape 的 12298 个点超出 ±2048；位置误差恰为 4096。
初次有限值/点数/摘要检查没有识别这一溢出，因此不能把初次 SPZ 格式检查当作
参数完整保真的证据。相关初次资产与 evaluation 已保留在各目录
`exports-before-range-fix/`，本报告前述初次导出大小/摘要应结合本节读取。

固定版本的 [libspz 写入源码](https://github.com/nianticlabs/spz/blob/a4fc69e7948c7152e807e6501d73ddc9c149ce37/src/cc/load-spz.cc#L238)
使用 24-bit 有符号定点位置及 12-bit 小数，不自动防止超范围回绕。
`export_lyra2_scene.py` 现按实际最大位置选择安全的 2 的幂缩放，统一作用于 Gaussian
位置、物理尺寸及所有相机平移；log-scale 加上 log(缩放因子)，SH、opacity、四元数
保持原编码。官方原始 PLY 与相机保留在 `reconstruction/`。导出场景必须配合
`scene_cameras.npz`，变换矩阵保存在 `coordinate_system.json`；生成到重建的未知
变换和米制尺度仍为 null。渲染工具拒绝混用原始相机与已缩放的场景。

| 场景 | 原始→导出世界缩放 | 最终 SPZ bytes | 六个共同视场视角的 PLY/SPZ 最低 PSNR |
|---|---:|---:|---:|
| 官方 example_1 | 1 | 113004343 | 原生视角组最低 60.37 dB |
| 写实 lateral | 0.25 | 114975105 | 61.69 dB |
| 写实 forward | 0.5 | 116476596 | 56.63 dB |
| 写实 landscape | 0.25 | 114412987 | 54.86 dB |
| 原画 landscape | 0.5 | 111326593 | 56.68 dB |

各场景仍为 7058016 GS、SH0、PLY 479945505 bytes、SPZ v3。逐点位置最大误差均为
0.0001220703125（导出坐标单位），小于一个定点量化单位；完整最终 SHA256 在各
evaluation.json。既有写实结果的单独修复/校验耗时依次为 17.357、17.331、17.032 s，
不冒充重新测得的完整端到端耗时。标准 SPZ 的尺寸、颜色、opacity 和旋转仍为有损
量化；约数百万个极薄 Gaussian 轴低于 SPZ 可表达的 log-scale 下界，已记录字段计数。
最终以实际渲染差异检查其可见影响，不用位置误差单独代替整体一致性。

原生相机渲染还与原模型保存的 GS 图像核对：官方约 39.94 dB、写实 Lyra lateral
41.40 dB、水墨 Lyra 41.84 dB；FlashWorld 写实/水墨均约 52.90 dB。Lyra 的参考是
有损 MP4，FlashWorld 是 PNG，数值不能跨模型排序。统一缩放前后 lateral 的参考
一致性保持到约 1e-6 dB，证明场景/相机投影保持。以上 PSNR 只核对同一场景的
导出/渲染链路，不是几何真值或跨模型质量分。

## 其余项目 81 帧结果及自由视角观察

写实 `project-realistic-landscape-81` 完整 wall 309.520 s（首次导出）。视频 wall
207.477 s，主模型加载 91.776 s、LoRA 3.511 s、T5 编码含加载 18.347 s、视频生成
62.705 s，其中 DMD 36.818 s。重建 wall 86.942 s：DA3 加载 24.634 s、ViPE 加载
7.325 s/估计 14.439 s、DA3 GS 14.716 s、PLY 导出 17.639 s、渲染 0.739 s。
首次转换/校验 14.692 s，后续范围修复另记。NVML 峰值 80021028864 bytes，CPU 树峰值
31234981888 bytes；这是资源限制前、重启后首次生成视频的结果。

水墨 `project-ink-landscape-81` 的真实视频 wall 153.707 s，随后独立重建调用 wall
106.641 s，其中重建 86.032 s，修正后的完整导出/校验 20.101 s。视频模型加载
45.474 s、LoRA 3.445 s、T5 含加载 13.904 s，DMD 36.846 s。ViPE 加载/估计
5.124/12.985 s，DA3 GS 13.852 s、PLY 导出 18.749 s、渲染 0.756 s。视频 GPU 峰值
79897296896 bytes、CPU 树峰值 31291490304 bytes；重建 GPU 峰值 43339743232 bytes。
两次调用有间隔，且重建期间在 CPU 修复其他已有资产，不能把阶段之和说成连续
端到端 benchmark。原画没有调用写实化供应商，风格与主体构图基本保留。

实际检查的接触表（均位于数据盘 assets/lyra2_validation）：

- `evidence-photo-free-views-range-fixed/gaussian-free-views.png`：FlashWorld 与三个写实 Lyra GS。
- `evidence-ink-free-views/gaussian-free-views.png`：FlashWorld 与 Lyra 原画 GS。
- `evidence-forward-r2/observation-vs-gs-0.png`、`evidence-landscape-81/observation-vs-gs-0.png`、
  `evidence-ink-landscape-81/observation-vs-gs-0.png`：DMD 观测与最终 PLY 渲染的实际解码帧。

原生参考视角中，Lyra 可以保持山体、树木、湖面的主体；forward 的最终 GS 明显
比 DMD 视频模糊，树冠、山石出现重影/拉伸；lateral/landscape 和原画的边缘复制带
形成条纹，侧移与后退仍显露缺失。既有 FlashWorld 在本轮中等幅度轨迹内保留较好的
主体，边缘也会拉伸。当前结果尚未证明 Lyra 明显扩大了可用的几何观察范围。

共同 FOV 70° 下 Lyra 写实场景的留白较多，但 ViPE 估计的原生水平 FOV 约 41–44°，
FlashWorld 约 64°，原画 Lyra 约 58°。单目相机估计及初始构图存在差异，不能把共同
视场下的 alpha 缺口直接作为几何质量总分。还需结合各自原生相机及更接近输入比例
的结果判断，不把 DMD 视频的视觉连续性当作最终 GS 的自由观察能力。

## 主机稳定性与后续单核限制

161 帧、30° orbit 的两次尝试均未形成完整结果。首次外层会话退出码 143；第二次
独立 tmux 尝试仅留下部分视频阶段日志，随后检查到主机启动时间变为 20:46:47，
原进程和会话均消失。没有完整视频/资源终态记录，不能计为 161 帧成功或用初始
evaluation 中的 wall 字段当完整耗时；也没有足够证据把中断归因于显存不足。

用户明确要求避免高 CPU 后，停止 CPU MoGe 路径，不启动 CPU 压力测试。新增
`lyra2_resources.py`：模型推理、导出与渲染入口默认仅绑定一个逻辑 CPU，已有线程
及后代继承，库线程为 1，nice=10；只影响自身进程，不改系统或其他任务。
实际子进程测试验证继承及父进程不受改动。`lyra2_env.sh` 的构建并发也改为 1。
早期数值属于限制前的测量，不与限制后的结果混用。

704×480 输入保持整幅 1024×688 构图，缩至 704×473，仅上下 padding 3/4 像素，
避免原 832×480 的左右复制带。对应 MoGe 首帧深度已改用 GPU：加载 6.480 s、推理
1.782 s、峰值 allocated 2872008192 bytes，实测 D=1.826250，CPU affinity=[127]、
library_threads=1、nice=10。未重用不匹配的旧深度/内参。
704×480 landscape 81 帧完整链路随后已成功；现场核查推理所有线程均仅允许 CPU127，
nice=10，短时采样约占用该逻辑核的 52–92%，不是全机 52–92%。没有更改其他任务。

## 704×480 单核完整链路与较大位移

`project-realistic-landscape-704-81`：seed 42，81 帧、16 fps、DMD 四步，未启用 offload。
从独立模型进程冷启动到最终 PLY/SPZ 完整校验，实际 wall **319.301 s**；视频子进程
218.734 s，重建子进程 86.799 s，标准导出及校验 13.401 s。视频主模型加载
100.441 s、LoRA 3.970 s、DA3/MoGe 加载 16.941/4.262 s、T5 含加载 23.815 s，
视频生成 52.706 s，其中 DMD 29.671 s。重建 DA3 加载 30.700 s、ViPE 加载/估计
5.143/14.724 s、DA3 GS 11.981 s、PLY 导出 15.565 s、PLY 渲染 0.661 s。

视频 GPU 峰值 76724305920 bytes（约 71.46 GiB），CPU 树峰值 18748354560 bytes；
重建 GPU 峰值 37895536640 bytes，CPU 树峰值 21101117440 bytes。整条链路最大
CPU 树 RSS 约 19.65 GiB。CPU affinity=[127]、库线程 1、nice=10 已随运行记录保存；
本轮在该限制下完成，没有发生中断。不能据此认定已解决整机死机的根本原因。

最终 5987520 GS、SH0、SPZ v3。PLY 407151777 bytes，SHA256
`fffc91b82a6a66255e17e61117352e87721015000df6b38fbc1395c7c25e995e`；SPZ
97103052 bytes，SHA256 `8f44177ccb0e6287c9bef8eb1840bb3a4d4fa9bdd44a07c933b5f3634b52c647`。
世界缩放 0.25，逐点位置最大误差 0.0001220703125；完整相机、变换、源图和条件均保留。
独立原生渲染与官方 GS MP4 的不透明区域一致性约 41.40 dB。

在原生参考相机下，除原六个视角，还实际检查了 ±0.30D 横移、0.50D 前进，以及
±0.35D 横移/0.10D 前进/±25° 转向的两侧视角。D 仍为各自最终 GS 的有效中位深度，
不是相同数值的世界坐标。共 11 视角的 PLY/SPZ 最低一致性约 58.11 dB。
FlashWorld 复用了相同原图既有资产，并以其自身 D 与原生相机运行同组检查。
原生 FOV 仍分别约 42.39° / 64°，不能假定单目相机已经真实标定。

实际接触表为 `evidence-photo-landscape-704/observation-vs-gs-0.png` 和
`evidence-photo-native-extended/gaussian-free-views.png`。去除横向复制带后，DMD 及
路径内的 GS 主体更干净；生成路径之外，Lyra 仍出现明显重影、薄片与空洞，当前
大位移画面没有显示优于 FlashWorld 的连续几何。为判断是否观测覆盖不足，正在以
同样单核限制继续运行 704×480、161 帧、30° orbit，完整结果如下。

## 161 帧、30° 单核完整结果与最终决定

`project-realistic-orbit30-704-161` 完整成功：704×480、16 fps、seed 42、无 offload。
真实加载 `dmd_distillation.safetensors`，两次 DMD 调用各执行 4 次去噪，scheduler
均为 `[1000, 937.5, 833.3333, 625]`。两个视频均完整解码为 161 帧；ViPE 估计全部
161 帧，DA3 按官方默认上限均匀选取 128 帧，实际索引保存在 cameras.npz。

| 阶段 | 秒数 |
|---|---:|
| 主模型 / LoRA 加载 | 46.352 / 3.862 |
| 生成 DA3 / MoGe 加载 | 13.359 / 4.895 |
| T5 两段编码调用 | 19.412 / 0.036（同一提示词缓存） |
| 视频生成含深度更新 | 101.039 |
| 两段 DMD 采样 | 29.523 / 28.722 |
| 视频子进程 wall | 208.163 |
| 重建 DA3 / ViPE 加载 | 24.090 / 4.879 |
| ViPE 相机估计 | 17.794 |
| DA3 GS 推理 | 23.116 |
| PLY 导出 / PLY 渲染 | 23.897 / 2.096 |
| 重建子进程 wall | 108.319 |
| 标准导出、SPZ 转换及读取校验 | 22.596 |
| 连续端到端 wall | **339.822** |

视频 NVML 峰值 78175535104 bytes（约 72.81 GiB），CPU 树峰值 18883112960 bytes；
重建 GPU 峰值 49689919488 bytes，CPU 树峰值 21100703744 bytes（约 19.65 GiB）。
全程 CPU affinity=[127]、库线程 1、nice=10。81/161 帧模型加载及文件缓存状态不同，
不能用两次总 wall 相除声称长序列加速；分段采样和重建成本已分别记录。

最终 9461760 GS、SH0、SPZ v3，世界统一缩放 0.5。PLY 643400097 bytes，SHA256
`4dbdb1ac7ed4b7244145f66c8682b6e800f9daa880cca747762c2c52bf354c38`；SPZ
153921937 bytes，SHA256 `971abbad97155250a0d1ef65944763a5bd2e9b2721f773e0cca1a60cedcb7ffd`。
11 个原生视角的 PLY/SPZ 最低一致性 57.19 dB，共同 70° 视场六视角最低 59.56 dB；
原生渲染与官方 GS MP4 的不透明区域一致性 41.52 dB。均非几何真值分数。

以最终 GS 参考深度 D 归一化重建估计相机：81 帧 landscape 的最大平移约 0.091D、
端点相对旋转约 10.47°；161 帧 orbit 的最大平移约 0.405D、横向跨度约 0.384D、
端点相对旋转约 36.51°。这属于重建估计，不是米制真值，也没有伪造生成→重建变换。
因此本轮已检查具有实际平移和较大转向的场景，不是仅靠原地旋转或极小位移评估。

实际检查：`evidence-photo-orbit30-704-161/observation-vs-gs-0.png`、
`evidence-photo-native-standard-with-161/gaussian-free-views.png`、
`evidence-photo-native-extended-with-161/gaussian-free-views.png`。161 帧在部分方向改善了
81 帧的表现，DMD 观测沿路径具有较好的视觉连续性；最终 GS 的侧移、后退和推进仍有
重影、薄片、拉伸及遮挡缺口。相同输入的既有 FlashWorld 在这组中等/较大位移下仍
有更好的主体连续性。结合原生及共同 FOV 检查，**没有证据证明本次 Lyra 方案能给
项目带来明显更大的可用自由观察范围**。该结论仅针对本图、所测轨迹及固定实现，
不是对所有场景或其他重建配置的普遍判断。

分钟级运行和真实 GS 资产的 A 阶段部署要求已满足；应用收益评估结果为不足。
根据 Goal 的条件分支，本轮保留独立环境、评测工具及资产，不实现生产 Lyra2Adapter、
Factory、服务端模型选择或 SQLite 模型迁移，也不进行 Lyra HTTP E2E/默认切换。
原 Stage 1、FlashWorld Adapter、Worker、API 路径、Key、CORS 和数据均保持。

## 交付、服务恢复及复现

最终完整 CPU 回归 59 项通过，Ruff、shell 语法和 diff 检查通过；独立 Lyra 环境在
中立目录清空 PYTHONPATH 后 `pip check` 通过。安装器额外拒绝在缺少 Lyra prefix 时
执行 runtime/extensions，所有 pip 安装使用明确的独立解释器，防止落到 base/FlashWorld。
这些保护有 CPU 测试；没有为了验证安装脚本而删除重建整套环境。

最终三个权重锁及 manifest 已在单核模式重新完整校验匹配；这是文件校验，模型成功
证据仍是上述实际生成。源码/权重/环境及大资产均留在各自专用位置。公开 Git 只交付
代码、配置、锁文件和文字报告，没有图片、视频、模型、数据库、密钥或临时入口。

恢复后本地 health 200、无 Key 401，原 FlashWorld 历史任务与元数据 200，元数据逐字节
一致，SPZ 0–4095 字节返回 206 且与本地相同。原 35 条任务的 ID/状态全部保留，
`.env` SHA256 一致、mode 600，无遗留 Lyra 推理进程。API idle、model_ready=false：
服务已恢复，模型按原逻辑在下一次任务冷加载，不宣称恢复为热驻留。

主机重启后首次 ngrok 启动曾因 API 尚未就绪而退出；没有改隧道配置，等待原 API
就绪后重新按原脚本启动。已验证匿名公网 health 200、无 Key 401，入口与前一启动记录
相同。带 Key 的公网资产检查最初被自动审批拒绝；用户随后明确授权只读检查，最终
历史任务/元数据 200、4096 字节 SPZ 分段 206 且内容匹配。未发起新生成或付费写实化，
未把 Lyra 暴露至公网。私密证据在 `service-after-validation-*.json`，不提交 Git。

数据根目录为 `/data/3dsm/image_processing_final_project`；模型与环境分别为
`models/lyra2`、`envs/lyra2`，生成资产为 `assets/lyra2_validation/<case>`。每个成功 case
中 `source_image.png` 是原始字节，`input.png` 是实际模型输入，
`generated/first_frame.mp4` 是 DMD 观测，`reconstruction/gs_trajectory.mp4` 是最终 PLY 渲染；
`scene.ply`/`scene.spz`、`scene_cameras.npz`、`coordinate_system.json` 和 `evaluation.json`
保存最终标准资产、相机、变换、摘要及测量。生成条件与重建相机分别保存，未知米制
尺度/物理朝向/二者的可靠变换保持 null。路径与参数复现命令见 DEPLOYMENT.md。

当前后端本来就是 FlashWorld，不存在已实现的 `WORLD_GENERATION_MODEL` 切换开关。
Lyra 通过独立 CLI 使用，`lyra2_evaluate.sh` 在确认空闲及所有权后协调本项目 API，退出
恢复原服务；不要把它当作可供前端选择的模型 API。启动、停止及恢复命令见部署文档。
外部独立机器的最终前端联调仍由用户手动完成，本轮不修改前端或开展后续风格化训练。

## 后续质量检查协议

先运行官方 example_1 的 81 帧 DMD→ViPE→DA3 GS 完整链路，再依次运行项目写实图的
lateral、forward、landscape，以及原画直出的 landscape。前两种轨迹稳定后再评估
小弧线；81 帧的效果、耗时和显存合理时继续 161 帧，不以压短视频换取表面速度。

对照复用上述相同上传图的 FlashWorld 资产。每个模型先按原生内参/分辨率检查输入
视角和 PLY/SPZ 渲染一致性，再统一以 832×480、水平渲染 FOV 70° 检查自由视角。
FOV 统一仅是观察控制，不宣称改变或恢复输入相机标定。各自从该参考渲染的有效
Gaussian 预期深度取中位数 D，使用匹配的相对位移：左右各 0.15D、前进 0.25D、
后退 0.10D，以及横移 0.15D / 前进 0.20D / yaw -10° 的组合。记录实际 C2W/W2C，
不直接比较两个场景相同数值的坐标平移。左移和后退等邻近视角用于检查生成轨迹外
的观察能力。

保存并明确标注三类画面：实际输入图、DMD 视频观测、最终 PLY/SPZ 独立渲染。人工
检查前景遮挡与新显露区域、中景树石/亭台结构、远山层次、前进视差，以及漂浮、
薄片、空洞和拉伸。alpha 覆盖仅辅助定位缺口，不作为几何真值或质量总分；跨模型
不以未对齐图像的 PSNR 冒充重建精度。原始构图/输入分辨率差异、实测成本及自由
视角改善需一并报告，据此作接入判断。832×480 的实际自由视角渲染与格式核对已执行，
704×480、161 帧及较大位移对照均已执行；本协议本身不能作为质量
验收成功证据。

## 初始阶段许可边界与结论

Lyra 代码 Apache-2.0，权重另适用 [NVIDIA 内部科研许可](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-internal-scientific-research-and-development-model-license/)。
仅进行内部、非生产的本地研究准备，不将 Lyra 接入现有公网隧道。DA3 权重为
CC-BY-NC-4.0；vendored UniDepth 也有 CC-BY-NC-4.0 声明。各组件必须分别保留许可，
团队远程/公开服务权限仍待确认。

MoGe 当前主分支已升级到 3.0，并在 2026-12-11 的 README 更新中说明权重适用
CC-BY-NC-SA-4.0；这与所选历史 HF snapshot 的 MIT 元数据有差异，不将其当作已确认
的 MIT 权重。源码锁定为保留 `moge.model.v1` 的 `07444410f1e33f402353b99d6ccd26bd31e469e8`，
只导入所需 v1 模型及固定 utils3d，不安装新版本 UI/训练栈。权重使用继续限于内部
非商业研究，分发/服务权限不得由源码许可推断。

**初始结论：独立部署与实际完整推理成功，自由视角收益不足，继续使用 FlashWorld。**
后端迁移的质量条件未触发；以后若有新的应用收益证据，再重新开展 B 阶段。

## 追加内部科研服务接入（用户明确要求）

用户随后要求对中断任务收尾、比较实际收益、接入 Lyra 并启动服务，且明确确认
“经现有入口进行团队内部科研远程测试；我确认已核实许可允许此用途”。据此追加
可回退的科研试用集成。该授权不等于质量门槛通过，也不推导普遍公开生产服务权限。

新增服务端 WORLD_GENERATION_MODEL 选择、惰性 Factory 和 Lyra2Adapter，前端不添加
模型参数。模型入队时写入 SQLite 请求 JSON，旧请求缺失字段时仍解释为 FlashWorld。
保持 Stage 1、Key、队列/时限、状态机、下载允许清单和历史任务；API 不导入 CUDA。
Lyra 在独立解释器依次执行 GPU MoGe、DMD 视频、ViPE/DA3、标准 PLY/SPZ 导出。
Worker 建立专属进程组，所有 CLI 后代继承；超时、关闭和 API 意外退出均回收所属组，
不修改其他进程。模型切换更换 Worker，避免 FlashWorld CUDA 上下文与 Lyra 同时存在。

### 真实 Lyra HTTP E2E

命令为 `bash scripts/test_lyra2_http.sh <已有项目写实图> <新测试目录>`，使用独立
8001 API 和测试数据库，复用原数据盘权重；测试时协调停止本项目主 API，退出恢复。
不调用收费 Stage 1。测试目录为数据盘 `assets/lyra2-http-integration-20261211`，
真实任务 ID 为 `8004647e5c4740a38dd12929a09334f8`。

| 项目 | 实测结果 |
|---|---|
| HTTP 流程 | 真实上传→入队→实际阶段→completed→8 个资产完整下载 |
| 模型/参数 | lyra2_dmd，seed 42，orbit 30°，161×480×704，DMD 每次 4 步 |
| CPU 限制 | affinity [127]，库线程 1，nice 10；全部模型后代同属 Worker 进程组 |
| 生成编排耗时 | 360.801 s，含深度/准备/视频/重建/导出/结果封装 |
| 视频 / 重建 / 导出验证 | 211.288 / 108.742 / 22.582 s（编排总耗时的子项） |
| 客户端总耗时 | 376.147 s，含轮询、完整下载与读取校验 |
| 采样 GPU 峰值 | 78175535104 bytes，约 72.81 GiB；重建 49689919488 bytes |
| 采样进程树 RSS 峰值 | 21100650496 bytes，约 19.65 GiB |
| 最终场景 | 9461760 GS，SH0；PLY 643400097 bytes，SPZ v3 153922417 bytes |
| 格式与传输 | PLY reader、完整 SPZ reader/CRC、全部字节数与 SHA256 均通过 |
| HTTP 健康响应 | 生成期间采样最大 0.00925 s，不是外部网络延迟 |

标准下载 preview.mp4 和 view_*.png 来自最终 PLY Gaussian 渲染，绝不使用 DMD 观测
代替 GS 质量。原始上传、DMD 视频、条件相机、重建相机及运行记录保存在私有任务目录。
兼容 camera.generation_input_c2w_exported 字段使用导出 GS 首个重建相机（OpenGL C2W），
不是 DMD 条件相机；metadata 标注来源和已知导出变换，未知米制尺度、物理朝向、
真实照片标定与生成→重建变换保持 null。

### FlashWorld 回退回归

新增 Worker 生命周期后另执行一次真实 FlashWorld HTTP 回归，复用同一已有写实图，
没有调用图片供应商。正式数据目录真实新任务 `cfc070f864ba4e469a7da8bd1d146936`
已 completed，模型归属 flashworld，4055040 GS；客户端完整校验约 148.226 s（冷启动、
单逻辑 CPU，不能与早期无限核 warm 耗时直接作模型速度比）。PLY 665027567 bytes、
SPZ 67915045 bytes，全部 8 个资产下载、PLY/SPZ reader、CRC、大小/SHA256 验证通过；
生成期间 health 采样最大 0.03325 s。结果在 assets/lyra2-flash-rollback-http。
其中模型冷加载 89.734 s，实际生成/预览/导出验证 36.647 s，推理及视频子项 18.193 s。
FlashWorld 可以在同一 Worker 复用热模型，Lyra 当前按任务冷启动，二者成本应分别报告。

新增 CPU 覆盖模型枚举/工厂、入队模型持久化、旧任务模型、原始字节留存、可信任务
路径/独立环境、CLI 参数边界，以及真实后代进程在超时、关闭、API SIGKILL 后回收，
同时保持无关哨兵进程存活。全套 66 项通过；这些 CPU 测试不能替代上述真实生成。
切换前还实际检查了 `.env` 字符串配置：Pydantic 的整数 Literal 不自动将 "161" 转为
整数，因此增加严格的 81/161 环境值转换并覆盖两种值；再次全套 66 项通过。

最终质量判断沿用实测：Lyra 提供 DMD 观测视频、更长的多视角轨迹及完整重建证据，
161 帧改善部分方向；最终 GS 仍有重影、薄片、空洞与拉伸。点数更多、文件更大并不
证明几何更准。本次启用是为让团队直接比较体验，不宣称优于 FlashWorld。

### 服务切换与最终核对

在队列为空时，仅更新私有 `.env` 的模型、帧数、分辨率并重启本项目 API；旧配置
备份留在数据盘 config 下。其余配置值逐项核对不变，mode 600，原 ngrok 未重启且
入口摘要与原记录相同。原 35 条 SQLite 任务 ID/状态/过期标记全部保留，另有上述
真实 FlashWorld 回归任务，共 36 条；隔离 Lyra 测试数据库没有导入正式历史。

2026-12-11 23:44（Asia/Shanghai）本地及经原 ngrok 的实际只读检查：health 200、
model=lyra2_dmd、supervisor_alive=true、worker idle、queued/running=0；错误 Key 401。
原 FlashWorld 任务及元数据 200、元数据逐字节一致，SPZ bytes 0–4095 返回 206 且
内容匹配；新回归任务的 FlashWorld 归属也保持。没有为公网检查再生成或调用收费
写实化。API/ngrok 两个所属会话运行，GPU 无遗留模型推理进程、仅约 15 MiB。
私密核对文件为 `assets/lyra2_validation/service-after-lyra-trial-activation.json`，不提交 Git。

此处的 Lyra 真实全链路是本机 8001 隔离 HTTP 测试；切换后的原公网入口完成健康、
鉴权和历史资产只读检查，未额外重复完整生成。外部独立机器的上传及 viewer 验收
由用户接续测试。空闲 model_ready=false 是按任务释放 CUDA 的预期状态。
后续若要回退，修改 WORLD_GENERATION_MODEL=flashworld，空闲时重启 API；不要同时
启动独立评测和服务任务。启动/停止/日志命令及受限下载复现见 DEPLOYMENT.md。

## 2026-12-12：覆盖范围及网页负载优先的追加试用

用户在笔记本已经看到原画 GS，但渲染较慢，明确提出减少 Gaussian、扩大视频视角，
允许牺牲细节精度来优先考虑全景覆盖。因此增加受限的服务端参数，而非修改官方源码、
重训或换模型。前端改动尚未应用到笔记本；本地 Codex 的执行 prompt 已提供于
FRONTEND_CODEX_PROMPT.md，数据盘上的早期前端恢复草稿不作为已交付、已验证的补丁。

### 实际 HTTP 测试与资产

复用现有写实任务 2dca8d913b214026bfceb42a13595b8e 的 upload.png，不重新调用
收费写实化。通过主 API 的真实队列提交 orbit 请求，测试客户端为 test_api.py，
输出 assets/lyra2-wide-light-http-20261212，真实任务
`2541fc904ced4ea8b659f9e9191d41d5`。源码、权重、独立环境和现有 manifest 均保持固定。

| 项目 | 实测 |
|---|---|
| 生成条件 | DMD 4 步，seed 42，321×480×704，90° 绕名义深度中心的连续弧线 |
| 重建 | 全部视频用于 ViPE，DA3 在整段均匀选 64 帧，gs_down_ratio=4，保留默认 feature downsampling |
| Gaussian 数 | 1193280，SH0；同输入的原网页写实任务为 9461760，减少约 87.4% |
| PLY | 81143457 bytes，SHA256 89c04a490db35049d7b0664205005cbc30c3cbae23e41df4f6d3ff3ce455f46e |
| SPZ | v3，19560493 bytes，SHA256 21b0e6a042353172e680813492a255d7f0a4f423da81e62527890c62fc75245e |
| 文件体积对照 | 原网页写实任务 SPZ 153719072 bytes，本次约小 7.86 倍；未覆盖旧文件 |
| 实际生成编排 | 419.003 s，视频 310.484 s、重建 88.252 s、导出验证 2.490 s |
| 客户端完整 HTTP | 422.442 s，含上传、轮询、全部资产下载、reader/CRC/大小/SHA256 检查，全部通过 |
| 生成期间 health | 采样最大 0.00986 s，本地 API 保持响应 |
| GPU 采样峰值 | 视频 78775320576 bytes，约 73.37 GiB；重建 34024194048 bytes，约 31.69 GiB |
| CPU 进程树 RSS 峰值 | 21100494848 bytes，约 19.65 GiB |
| 资源限制 | affinity [127]、库线程 1、nice 10；所有模型后代同属专属 Worker 进程组 |

原网页写实任务的模型编排为 337.423 秒，本次为 419.003 秒，不能说减点后整条推理
更快：视频长度从 161 增至 321，DMD 多生成了观测。旧任务从入队到完成另有排队，
不能把其约 644 秒与本次无队列耗时混作模型速度比较。这不是严格受控性能基准。
减点主要降低输出、传输、解码和绘制负担，没有明显降低视频生成模型的显存峰值。
本轮未测笔记本 FPS，不能承诺具体帧率提升倍数。

### 覆盖与画质检查

生成条件是 90°，最终 321 个重建估计相机的端点相对旋转约 92.72°。这是估计轨迹，
不能声称与条件精确一致或具有米制标定。检查实际 DMD 与最终 PLY 渲染的首帧、中间帧、
末帧接触图：assets/lyra2_validation/evidence-wide-light-90-321/observation-vs-gs-0.png。
可以看到绕到较大的侧方视角；最终 GS 保留了路径上的主要山体/水面构图，但屋檐、
桥及植被细节明显变软，部分边缘仍有拉伸、黑边和缺失。视频画质仍明显好于最终 GS。
不将该结果描述为完整 360°、无缝全景、准确背面或路径外自由移动全部通过。
180° 仅有参数及 CPU 轨迹测试，本轮没有真实 180° DMD→GS 结果。

### 配置及服务

新增 LYRA2_FRAMES=81/161/321、LYRA2_ORBIT_DEGREES=15/30/60/90/180、
LYRA2_GS_DOWN_RATIO=2/4、LYRA2_DA3_MAX_FRAMES=32/64/128；设置通过独立解释器
传给已固定的官方参数，并将实际值写入任务 metadata。没有开放任意上游参数或路径。
LYRA2_DEFAULT_TRAJECTORY 只在 Lyra 请求省略 trajectory 时生效，显式值仍优先；
FlashWorld 省略参数时保持 landscape。新增 CPU 覆盖及完整回归共 74 项通过。

本机将已经实测的 321/90°/4/64/orbit 组合作为新的内部科研试用默认值；空闲时加载
配置，原 ngrok 不重启，Key、Stage 1 及历史任务资产保持。默认值调整不重算旧任务，
因此笔记本应按上述轻量任务 ID 恢复读取，才能比较较少 GS 的场景。回到旧模式可设置
161/30°/2/128/landscape 后空闲重启 API；FlashWorld 配置回退方式保持。

## 2026-12-12 下午：方图条带及角度失配排查

用户确认异常组为原画 2a15aefe02224331a9f48dcea8609f42、写实图
8b5826c335844b5da47be9e7cb98cd0c；较好的写实对照为
2e7396875d1745049dc7d554f5cc0b5b，原画 61654fea0af94b57ac5400de695eed8c 仍有长条。
四个任务的实际配置均为 321×480×704、90° 单向环绕、DMD 4 步、64 个重建视图及
GS 下采样 4；相机条件不是几何质量验收，也没有闭环、回看或完整背面覆盖要求。

确定的预处理问题：800×800 / 816×816 方图等比放入 704×480 后，两侧各有 112
像素复制边缘，共约 31.8% 的画布宽度是人工延展。DMD 首帧已能看到长条，后续视频
继续生成和保留，最终 GS 再呈现条带及折页。因此这不是仅发生于浏览器显示的问题。
旧策略在接近横幅的输入上填充较小，但不适合直接用于这些方图；此前选择复制边缘
来保留构图，没有覆盖该输入比例的真实验收。

条件 90° 与重建估计角度也不一致：2a15 端点约 92.15°，8b58 仅约 23.27°；
61654 约 89.35°、2e739 约 91.90°。这些都是重建估计，不是实际相机真值，不能用
它们宣称达到相应的真实几何覆盖。原画 2a15 的估计相机最大单帧平移约为中位步长
7.95 倍，视频/重建稳定性还需检查；输入相机条件本身是连续光滑的弧线，没有硬编码
一次 90° 折转。单个中位深度点也不等于自动识别的建筑或山体中心。

证据位于 assets/lyra2_validation/scene-diagnostics-20261212：四输入图、DMD/实际
PLY 渲染接触图、numeric-diagnostics.json。Gaussian 极薄的一个尺度使轴比很高，
这是此模型表面表示的常见输出，不能仅凭轴比就全部剪除。未知尺度下也不直接比较
不同场景的坐标包围盒。此次不通过重居中、盲目裁远景或伪造背面来掩盖问题。

后续验证先保持角度/帧数/重建密度不变，用完整 512×512 方图消除复制边缘，再评估
更大的背面路径及更密的重建观察。新增 auto 策略仅在 512×512 与既有 704×480
候选中按填充面积选择，横幅保持既有配置；它不是任意输入比例都无填充的承诺。
真实生成结果须另列，不能将参数与 CPU 测试视为该模式成功。

### 方图修正的真实生成与重建恢复

复用 8b58 写实输入，seed 42、orbit 90°、321 帧、64 个重建视图、GS 下采样 4 保持。
新分辨率为 512×512，源 816×816 完整缩放，无裁剪、无复制边缘。源图 SHA256 为
423d950307d55b25dc88db8e1906087df66831cd023ff29802d1392507a34b50。
深度与内参基于新的模型输入重新估计，因此不是固定标定下只改输出比例的对照。

真实 HTTP 任务 `f8758b656f9e444b8acc82c907eead1c` 的 DMD 视频生成成功，但首次重建
失败：DA3 默认方图网格为 518×518，下采样 4 的深度步进为 130，特征池化为 129。
保留 failed 状态、日志及失败的重建目录，不将其手动改为 completed。
项目包装器使用上游已有 --da3_process_res=504，兼容 14 像素 patch 与四倍下采样；
官方 checkout 没有修改。随后协调停止空闲 API，仅从保留视频恢复一次真实重建，
完成后自动恢复 API。没有重复 DMD，也没有调用 Stage 1。

| 项目 | 实测 |
|---|---|
| 视频 | 321×512×512，253.507 s，16 fps |
| 恢复重建 | 89.162 s；本次恢复调用总耗时 92.668 s，不含保留的视频耗时及首次失败开销 |
| 导出 | 1.833 s，921600 GS，SH0、SPZ v3 |
| PLY | 62669216 bytes，SHA256 babb8099ef1733285c15d773d7c710a512cba7446211a465b8cf4702dbd858c2 |
| SPZ | 15191272 bytes，SHA256 a3778c376d7e602aeae65847581e83e7176f8a1e4377e23ae0d4f97b3ef67b99 |
| 视频 GPU / RSS 采样峰值 | 75149344768 / 18753413120 bytes |
| 恢复重建 GPU / RSS 采样峰值 | 28519170048 / 21100544000 bytes |
| CPU 限制 | affinity [127]、库线程 1、nice 10，实测记录在 evaluation.json |
| 重建估计端点转角 | DA3 对齐渲染相机 72.231°，原始 ViPE 72.209°；原 8b58 约 23.27° |

观察接触图 evidence-square90-fixed-20261212/observation-vs-gs-0.png：输入及视频中
原有的两侧复制条带消失，能够生成更多侧方画面；最终 GS 仍明显偏软，不能认定
真实背面或路径外空洞已修复。原 HTTP 记录仍为 failed，恢复产物只在该任务私有
lyra 目录，是独立恢复成功证据，**不是此次 HTTP 全链路通过**。

### 方图回望的完整 HTTP 验证

同一 8b58 写实输入经主 API 入队，任务 `3bc41d51b18d430a937be1c347d1a32d` 已 completed。
客户端资产目录 assets/lyra2-square-lookback-http-20261212，完整下载 8 项资产并通过
PLY reader、SPZ 全读取/CRC、字节数和 SHA256 检查。没有调用收费图片服务。
这条任务同时验证了 auto 方图、DA3 504 网格兼容、实验轨迹和正式 Worker/HTTP 封装。

| 项目 | 实测 |
|---|---|
| 视频条件 | seed 42，481×512×512，DMD 每段 4 步，前进 0.6D 并平滑回转 180° |
| 重建 | 全部 481 帧用于 ViPE，DA3 均匀选 128 帧，process_res=504，GS 下采样 4 |
| 输入及描述 | 816×816 写实原图完整缩放、padding=[0,0,0,0]；使用按图人工填写的静态夜间水岸庭院描述 |
| GS | 1843200，SH0；比方图 64 视图测试多一倍，不能宣称进一步减点 |
| PLY | 125338017 bytes，SHA256 818f7c3909c735e1895c1f7a55fa27bd1f28df7617d714bbe1e13efeba500879 |
| SPZ | 29303567 bytes，SHA256 cdc20d8dec36124faef2ce5e196567cd4e5a6b70ad8a2b0ec394f80a216f73c5 |
| 生成编排 | 479.560 s；视频 340.696 s、重建 116.915 s、导出验证 3.965 s |
| 客户端完整 HTTP | 483.660 s；期间 health 采样最大 0.00893 s |
| 视频 GPU / RSS 采样峰值 | 75149344768 / 18855890944 bytes |
| 重建 GPU / RSS 采样峰值 | 41764782080 / 21099941888 bytes |
| 资源限制 | affinity [127]、库线程 1、nice 10；运行中核对 GPU 模型 PID 的实际 affinity/nice/环境 |
| 重建估计端点转角 | DA3 对齐 141.816°，原始 ViPE 141.961°；均未达到条件 180°，不是相机真值 |

轨迹、帧数、重建视图数、输入尺寸及提示描述均有变化，不能视作单变量实验，也不能
将更大估计转角直接当作几何精度或物体背面恢复率。DMD 与最终 PLY 首/中/末帧见
evidence-square-lookback-20261212/observation-vs-gs-0.png：确实出现更多侧后方向的
建筑画面，但重建仍偏软。180° orbit 及完整 360° 此次仍没有真实验收结果。

### 独立侧后方检查与保留配置

完整 HTTP 验证后，协调停止空闲项目 API，依次对原 8b58、方图 90° 恢复结果、
方图回望结果做真实 PLY 和 SPZ 渲染；没有再运行生成模型。使用公共 512×512、
水平 FOV 70°，以各场景初始渲染的中位深度 D 构造侧方 (D,0,D)/-90°、后方
(0,0,2D)/180° 与回望 (0,0,0.6D)/180° 相机。D 与初始相机都来自该场景自己的
重建估计，场景间不做米制对齐，也没有语义中心或碰撞保证。这是路径外诊断，
不是实际输入标定、统一世界坐标下的受控覆盖率基准或几何真值。

对照图 evidence-coverage-20261212/gaussian-free-views.png 仍显示薄片、拉伸及大片
空缺；回望增加了生成观察，未建立“可自由绕行的完整全景”收益。宽 FOV 会显示原生
相机视野外的空白，不能把这些图当成普通前端初始画面的裁剪或覆盖率真值。
三个场景各 9 个相同相机的 PLY/SPZ 对照，RGB 平均绝对差均不超过 0.00176
（RGB 范围 0–1）；主要缺失与拉伸在未打包的 PLY 中已经可见。
本次不声称古风输入 61654 的条带全部修复，也未重新生成该原画。

主机保留普通新任务 321 帧、orbit 90°、GS 下采样 4、64 重建视图；分辨率设为
auto，方图 512×512，横幅候选 704×480。lookback 为显式可选请求，固定 481/128/4，
没有提升为默认。API 已恢复，历史资产、Key、Stage 1 配置及原 ngrok 保留。
本轮唯一私有配置差异为 LYRA2_RESOLUTION，.env 仍为 mode 600。

用户授权取消的 4cd5852052784a18bb7f60d84d1f69af、aee5fedc747243ba8a8a89e7c3c8f0ca
在答复抵达前已经 completed，故保留结果，没有伪报取消或重新生成它们。
最新全套 77 项 CPU 协议/队列/失败恢复及参数回归通过，Ruff 通过；另有原有 AnyIO
弃用警告。新增渲染检查均为单逻辑 CPU、nice 10，无并行 CPU 模型推理。

2026-12-12 14:58（Asia/Shanghai）恢复后本机和原 ngrok 的只读检查均通过：health
200、队列空闲，新任务/metadata 200、metadata 字节一致，SPZ bytes 0–4095 返回 206
且内容一致；错误 Key 401。入口摘要与既有记录相同，没有再次提交生成或收费请求。
完整下载校验仅在本机完成，公网本轮只验证小范围读取，不宣称重新传输了整个文件。
私密证据：assets/lyra2_validation/service-after-square-lookback-20261212.json。

## 2026-12-12：横幅回望失败与重建恢复

用户的原画任务 118ebea4601f456285f39645de65fe7b、写实任务
402021aefdac4d20a5c4b1e88392db2e 均在 DMD 视频成功后、DA3 GS 重建时报错。
两者输入分别为 1846×1063、1072×624，auto 均选 481×480×704、128 视图、GS 下采样 4。
这次是确定的服务端尺寸回归，不是网络断连或供应商故障：上一版包装器将横幅的
process_res 错误指定为 518，实际网格为 350×518，深度采样 130、特征池化 129，
在 gs_adapter.py 相加时失败。视频分别耗时 383.228 / 390.588 s，失败重建分别
97.450 / 97.225 s。原始失败记录和私有日志保留。

根因核对：固定版本 vipe_da3_gs_recon.py 的 --da3_process_res 默认是 None，
随后按输入视频长边推导，704 横幅实际应为 704，不是底层 API 的某个默认值 518。
上一轮真实 HTTP 只覆盖 512 方图，CPU 测试也错误地把 518 固化为横幅预期，未发现
这个回归。已修正部署说明和参数测试，不改写之前方图真实通过的记录。

修复后的三个受限尺寸与两种下采样组合，均实际调用固定源码的 InputProcessor，
单逻辑 CPU、库线程 1、nice 10；这只是预处理验证，不是新模型推理：

| 视频 H×W | GS 下采样 | process_res | 官方处理器实际 H×W |
|---|---|---|---|
| 480×704 | 2 / 4 | 704 | 476×700 |
| 480×832 | 2 | 832 | 476×826 |
| 480×832 | 4 | 784 | 448×784 |
| 512×512 | 2 / 4 | 504 | 504×504 |

另在 DMD 前增加实际处理器网格检查：若任一维不能被 GS 下采样倍率整除，立即失败，
不先耗时生成视频。实际网格写入 metadata.parameters.da3_processed_resolution_hw。
832/4 本轮只做了这项预处理验证，没有为它重新运行昂贵的视频或重建。

新增本机维护工具 recover_lyra2_reconstruction.py：取得已停止 API 的独占数据锁，
仅为保留完整真实 DMD 视频的失败 Lyra 任务创建新 queued 记录。输入、视频及原参数
复制到新目录，原失败记录不变。恢复标志不来自 HTTP；原队列/独占 GPU Worker
完成实际重建、导出和终态更新。元数据标注来源、保留视频及恢复耗时边界，跳过
GPU 深度估计、准备和 DMD。没有重新调用收费写实化。

### 实际恢复与 HTTP 下载结果

| 项目 | 原画 | 写实 |
|---|---|---|
| 保留的失败 ID | 118ebea4601f456285f39645de65fe7b | 402021aefdac4d20a5c4b1e88392db2e |
| 新 completed ID | c3f96e6aeead4a779478b9c3fd3ad47c | 0fa71a426b1b4eadb3fb612bfb8ac46f |
| 恢复编排（不含保留视频/排队） | 153.186 s | 151.063 s |
| 实际 CUDA 重建 | 140.974 s | 138.445 s |
| 导出验证 | 5.785 s | 5.099 s |
| GS 数 / SH | 2386560 / SH0 | 2386560 / SH0 |
| PLY 字节数 | 162286497 | 162286497 |
| PLY SHA256 | e25a297592c328312d8835440ce3e523517680b7d24f853b3636586bc7ad361f | 3fdd29828e312c5b9faf679f9ebfbefd50c93b7838e371969d67f73bc13b0017 |
| SPZ 字节数 | 34170497 | 37727736 |
| SPZ SHA256 | a15f73e94f9439183bdfe1e3e0f8e6533763ea09f34aeaa674be16be51a4585a | 5bb6d89f936850b5685d74f39bef86c35ed32207576e9be7972e977b5be340d4 |
| 重建 GPU 采样峰值 | 49698308096 bytes | 49698308096 bytes |
| 重建进程树 RSS 采样峰值 | 21100810240 bytes | 21099962368 bytes |

两项均由正式主 API 的队列/Worker 完成，实际 DA3 网格 128×3×476×700，倍率 4。
新目录中的视频 SHA256 与各自失败任务视频一致，原视频未重生成；恢复 metadata
明确标注来源。两项各 8 个资产的 HTTP 完整下载、PLY reader、SPZ 全读取/CRC、
字节数与 SHA256 均通过。客户端从启动读取到校验完成为 122.225 / 151.096 s；
原画客户端启动较晚，不将这两个值当作完整模型恢复耗时比较。

证据：assets/lyra2-recovered-original-http-20261212、
assets/lyra2-recovered-realistic-http-20261212；网格和恢复对应关系在
assets/lyra2_validation/grid-recovery-20261212。全套 88 项 CPU 回归及 Ruff 通过，
覆盖复制后批次失败回滚、活动 API 锁、非法/缺失/符号链接资产、保留原失败行、
原参数冻结、HTTP 不接受维护恢复标志。CPU 协议测试不作为真实推理证据。

本轮实际模型操作仅为保留真实视频的 CUDA 重建和导出，全部 affinity [127]、库线程
1、nice 10；没有重复新图→DMD 的完整生成，也没有增加收费图片调用。模型固定
revision/权重锁不变，官方源码仍干净，质量结论保持先前限制。

2026-12-12 15:54（Asia/Shanghai）本机及原 ngrok 只读复查：health 200、队列空闲；
两项状态/metadata 均 200，metadata 逐字节一致；各 4 KB SPZ Range 206 且内容一致；
错误 Key 401。原入口摘要不变，完整资产下载只在本机验证，公网本轮只做小范围读取。
API/ngrok 保持运行，GPU 无遗留计算进程，空闲约 15 MiB。旧 ID 保持 failed，前端
需要按上述新 ID 恢复结果，不能靠继续轮询原失败 ID 得到新结果。

## 2026-12-14：古风原图视频与直接三图重建

按用户要求关闭服务、仅做本地测试。对 test_data 的水墨山水原图完成 321 帧 DMD、
ViPE/DA3、GS 和 PLY/SPZ 全流程；直接用原图及两张用户提供的 GPT 视图完成
DA3 自估计相机的多图重建，并追加三帧 DMD 控制和 GS 下采样 2/4 的密度对照。
所有模型串行运行、单逻辑 CPU/nice 10，无新增收费调用。

全部 5 组实际推理及导出/读取校验通过，但未建立期望的立体山水质量：完整流程
在 DMD 视频阶段已呈画墙/折页；直接三图侧后方仍不稳定，增点改善清晰度而未解决
几何目标。多图接收属于重建组件，不是三图条件视频生成或相机真值保证。
90 项 CPU 回归和 Ruff 通过，API 按要求保持关闭。输入 SHA、模型版本、参数、
耗时、资源、视频和对照证据见[完整多视图实测](LYRA2_MULTIVIEW_TEST_20261214.md)。

## 2026-12-14：多图重建 HTTP 接入

按用户要求将直接 DA3 分支接入 POST /api/generate/multiview，重复 images 字段，
默认 2–8 张、共享已有 10 MiB 上传总预算。逐图校验、保存原字节与顺序，第一张为
参考图；不接受 prompt/seed/trajectory/路径/恢复标志。通过现有 JobManager、SQLite、
独占 GPU Worker 和隔离 Lyra CLI 运行，两次 DA3 推理，不调用 DMD、ViPE 或付费供应商。
入队持久化 mode=multiview、_model=lyra2_dmd；旧任务缺省 single_image/FlashWorld 的
解释分别保留。多图密度独立默认 2，分辨率沿用服务器策略；全部既有资产名和兼容
相机字段保留。大视角选项仅修改显示名称，trajectory=lookback 与参数保持兼容。

真实测试使用临时 loopback :8001，独立数据库在
`/data/3dsm/image_processing_final_project/assets/lyra2_validation/multiview-http-20261214/service/`，
模型存储和固定 revision 同前；生产数据库未迁移、未入队测试任务，未启隧道。
输入为前述 test_data 三张用户 PNG，核心客户端命令：

```bash
source scripts/runtime_env.sh
python scripts/test_api.py --base-url http://127.0.0.1:8001 \
  --images test_data/7e47499728eb8fb5a808376cac1d0ebf.png \
  test_data/ced3391d5bd1892b01685fc4de73e60f.png \
  test_data/fed9cddfd16f4735b6c9c59ac3499e2b.png \
  --expected-model lyra2_dmd --poll-seconds 1 --timeout 1800 --max-health-seconds 2 \
  --output "$FLASHWORLD_DATA_ROOT/assets/lyra2_validation/multiview-http-20261214/client"
```

该命令需要已协调 GPU、启动同目录 launch_test.py 的隔离临时服务；不能直接套用
旧的 test_lyra2_http.sh，它会恢复启动生产服务。临时启动配置、日志、指标和原始
资产均私有保留在上述测试根目录。实际 API/客户端均 taskset CPU 127、nice 10，
库线程 1，推理串行。独立服务只执行本轮新三图任务，没有额外单图 DMD 验证理由。

任务 2f19baf293c349aa8587b24487aa7521 达到 completed/multiview，实际 3 个输入、
网格 476×700、GS ratio 2、221760 GS、SH0、SPZ v3。61 帧预览仅为最终 GS 相机插值。
客户端端到端 53.221 s，后台编排 47.857 s，重建 CLI 41.959 s（CUDA 阶段记录
38.777 s），导出验证 0.467 s；健康查询最大 0.01666 s。阶段采样峰值 GPU
14141095936 bytes、进程树 RSS 21101969408 bytes，CPU affinity [127]、线程 1、nice 10。

全部 8 项资产真实 HTTP 下载通过；PLY reader、SPZ full reader/CRC、数量、有限值、
SHA256、4 KiB Range 206、未鉴权拒绝均通过。SPZ 为 3410291 bytes，SHA256
f5cad704c2ccfe2f7143a61318dcc05990721727faf8bd3f7692dc445765439a，
与同图离线 three-provided-ds2 逐字节一致。相机兼容字段与实际导出 cameras 的首帧
OpenCV→OpenGL 变换及内参逐项核对通过。metadata.dmd_executions=[]，未运行视频生成。
该结果验证接入正确，不改变前述三图质量不足的结论，也未证明与独立写实 GS 对齐。

94 项 CPU 回归与 Ruff 通过，新增测试覆盖认证先于解析、数量/非法内容/合计体积、
额外字段拒绝、输入顺序/原字节、队列/磁盘、重启/历史模式、资产隔离及受限 CLI spec。
临时 API 测试结束正常关闭，:8000/:8001 均无监听；GPU 无计算进程、约 15 MiB 空闲。
本轮未做公网或笔记本浏览器验收；前端实施见
[完整 Codex Prompt](FRONTEND_MULTIVIEW_CODEX_PROMPT.md)，不是已应用的前端补丁。

## 2026-12-14：只替换古风视频提示词

按用户要求，复用前述古风图、321 帧 90° 轨迹、seed 42 和首帧条件，只替换四段
prompt，强调相机位于三维山水环境内部、水墨作为表面外观。本轮 stage=video，
没有重复基线、GS 重建、收费调用或服务默认修改；API 继续关闭。

真实新视频已完成，321 帧/16 fps/704×480；CLI 295.299 s，GPU 采样峰值
79207333888 bytes、进程树 RSS 18874703872 bytes，CPU [127]/线程 1/nice 10。
观察器捕获的实际 W2C、内参和首帧深度逐元素相同，非 prompt 请求、部署锁、软件及
四次四步 DMD 执行一致。新视频及同步并排视频均完整解码通过。

对照帧中原视频后段的灰色顶面和室内墙角消失，户外场景解释有改善；新山体仍偏
薄片/侧向铺展，未验证可靠山体体积或 GS 收益。结论是单样本的视频外观部分改善，
不是古风重建质量门槛通过。视频、SHA、完整提示词和限度见
[提示词单因素对照](LYRA2_PROMPT_ABLATION_20261214.md)。

## 2026-12-15：test1 固定几何颜色优化基线

按用户要求不部署服务、不用生成式专家模型；获确认后使用冻结 VGG16 特征监督，
在 test_data/test1.png 的构图对应写实 GS e8862bba… 上只优化 RGB/f_dc。
实际完成 20 步检查、600 步和 1000 步两组完整优化；24 训练相机、8 保留相机。
最终 1193280 个 SH0 高斯的位置/尺度/旋转/透明度/顺序与源场景完全相同，PLY 与
SPZ 均重载核对。81 帧实际 GS 预览，最大 alpha/expected-depth 差 0；独立三个
相机的两种格式重载渲染也通过。相机来自原 GS 的导出重建结果，不是 DMD 条件轨迹。

600 / 1000 步颜色优化为 7.161 / 14.709 s，CLI 进程树为 34.038 / 40.264 s；
采样 GPU 峰值 1369440256 / 1786773504 bytes，RSS 峰值 2522550272 / 2560393216 bytes。
均为单 CPU [127]、线程 1、nice 10，未升级任何研究环境。97 项 CPU 回归和 Ruff 通过。
结果有纸色与墨色倾向，但笔触和语义画法仍有限；不能以特征损失下降宣称高质量复原。
原画及原写实场景未改写，未重跑 Lyra、未调用收费接口，API 保持关闭。完整数据 SHA、
命令、权重、目标函数、渲染和局限见[基线实测](GS_APPEARANCE_BASELINE_20261215.md)。

## 2026-12-16：原画参考的二维风格关键视图验证

复用同一 e8862bba… 写实 GS 及其重建相机，实际渲染四个 RGB/深度视图，使用
本地 SDXL img2img、风格块 IP-Adapter、深度与后续增加的 Canny ControlNet。
新增权重固定 revision、25 个文件共 10808429484 bytes，全部经用户指定的大流量
代理完成校验；离线推理不联网，不发送参考图到外部 API。未升级既有模型环境。

六次 CLI 共生成并逐张 reader/SHA 核对 19 张 1056×720 PNG。实际单图调用
1.362–2.882 s，CLI 26.059–61.156 s，采样峰值 GPU 16483614720 bytes、RSS
7926108160 bytes，CPU [127]/线程 1/nice 10。99 项 CPU 回归和 Ruff 通过。
源 PLY 哈希不变，服务未启动。计时范围及 CPU 回归与四视角启动重叠的说明见实测报告。

墨线和表面绘画感比旧 VGG 颜色基线更明显，深度+Canny 改善主要轮廓保持；但仍有
树丛改成楼阁、印章状红块、重复线条和视图间语义变化。去掉提示词对象名仍未消除。
因此只验证了二维风格增强，**没有通过直接监督固定几何 GS 的质量门槛**，未进行
新的 GS 优化/DA3/Lyra 视频或 HTTP E2E。原始成图、失败样例、参数和后续约束方向见
[二维验证报告](KEYVIEW_STYLIZATION_20261215.md)。

## 2026-12-16：无人工标注的 StyleID 二维验证

用户允许局部替换但要求优先兼顾主要景物与古风效果，改用固定官方 StyleID diffusers
实现及其支持的 SD1.5。新增源码/权重 17 个文件、2134231967 bytes，经指定大流量
代理获取并校验；不升级环境，不手工标注、分区修补或依赖对象提示词。
先在 528×360/20 DDIM 步、三个相机比较四档，再在 704×480/50 步、四相机比较三档，
真实生成并读图/SHA 核对 24 张古风二维图。两 CLI 为 33.831 / 81.306 s，采样峰值
GPU 8120172544 bytes、RSS 2331729920 bytes，单 CPU [127]/线程 1/nice 10。

本幅图主要山形、亭桥、红树大体保留，皴纹和叶片笔触较上一轮 SDXL 更明确；重点
107/213 未明显重现原先大范围树丛变楼阁的问题。balanced/painterly 可作为后续
固定几何拟合的候选，但细节仍可能改画，尚未证明多图通用鲁棒性或跨视角纹理一致。
无风格反演还原仍有局部伪影，完整保留对照；不以平均误差或单幅好图声称精确保真。
99 项 CPU 回归及 Ruff 通过，原 PLY 哈希不变，未重新拟合 GS、未运行 Lyra/DA3 或
启动服务。方法、固定 revision、成图和负面结果见[StyleID 实测](STYLEID_VALIDATION_20261216.md)。

## 2026-12-16：balanced 清晰视频关键帧拟合三维 GS

复用原写实视频的 321 个对应重建相机，审计 81 个原帧候选，从清晰原视频 PNG
生成 balanced StyleID 监督；不使用模糊的 GS 渲染作为风格化内容。先做 100 步检查，
再固定 1500 步/704×480、相同初始化与保留相机 96/188/252，比较 7 帧、14 帧与
15 帧含清晰原视频首帧锚点。只更新 RGB/f_dc，1193280 个高斯的几何、透明度和
点序不动。没有新增视角轨迹、DMD、DA3、权重下载或收费接口调用。

三个完整优化训练为 20.503/19.815/19.031 s，CLI 为 50.655/53.814/50.209 s；
训练 GPU 采样峰值 3655335936 bytes，RSS 2737037312 bytes，CPU [127]/线程 1/nice 10。
PLY/SPZ 均真实导出并独立重载，点数/冻结字段保持，81 相机预览及独立格式检查的
alpha/expected-depth 最大差 0。102 项 CPU 回归和 Ruff 通过，API 保持关闭。

实际 GS 渲染有纸色、墨色与部分纹理，仍明显软于二维 StyleID 目标。7→14 帧的
保留目标距离没有明显优势；清晰度相对分数还会受构图影响，追加首帧自动细节检查
改善了前视外观，但未同时改善三个保留指标。不能将不足简单归因于关键帧数量，
也未单独证明固定高斯尺度、投影误差或跨视角目标差异中哪项是主因。场景文件、
同路径真实 GS 视频、选帧记录与负面结果见[三维拟合实测](STYLEID_GS_VALIDATION_20261216.md)。

## 2026-12-16：双外观队列及γ控制接入

StyleID清晰原视频帧→固定几何GS颜色拟合现已接入独占worker；认证接口
`POST /api/jobs/{photoJobId}/stylize`，默认balanced=.75，范围.3–.95。
真实默认704×480、自定义γ=.65、方图512×512分别完成真实模型队列与全部资产校验，
再经loopback TCP服务器验证完整下载/401/206。只复用已有写实GS/video/cameras，未
重跑视频、DA3或收费写实化。110项CPU回归通过。前端代码在另一台电脑，尚未实施，
生产API保持关闭。见[双外观验收](DUAL_APPEARANCE_API_VALIDATION_20261216.md)。
