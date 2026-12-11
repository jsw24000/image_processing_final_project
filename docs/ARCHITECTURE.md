# 后端架构

Lyra 2.0 独立部署、真实完整推理和对照评估已完成，未改变下述生产架构或实现模型切换。
源码/权重/环境隔离、顺序官方 CLI、真实 GS 资产和进程组生命周期的评测工具见
[迁移任务](LYRA2_MIGRATION.md)。本轮未证明自由视角的明显收益，因此按 Goal 保留独立
实验，不实施 Adapter/Factory、任务模型持久化及 Worker 改造。以后若有新的质量证据，
再重新开启迁移验收。

直接 /api/generate 接收单张图像，仍不依赖 Stage 1。另有 /api/preprocess 提供校验透传，
/api/realistic 集成队友的 CPU 参考处理算法和外部图片供应商。

```text
Caller ── JPEG/PNG + X-API-Key ──> FastAPI (127.0.0.1:8000, 1 worker)
                                      │
                            auth + body/image validation
                                      │
                              SQLite persistent jobs
                                      │
                              supervisor thread
                                      │ pipe / timeout / lifecycle
                              one GPU subprocess
                                      │
                        ImageTo3DPipeline → FlashWorldAdapter
                                      │
                        clean, pinned official GenerationSystem
                                      │
                     SPZ + standard Gaussian PLY + metadata + previews
                                      │
                         allowlisted streaming asset API
```

## 任务与模型生命周期

HTTP 接收请求后校验并将输入规范化为 RGB PNG，分配随机 job_id 和独立目录。
成功响应是 202；GPU 工作由独立进程完成。SQLite 保存原始请求配置、状态、阶段、
结果和错误码，业务 API 不暴露内部文件路径。Supervisor 线程只负责调度和进程通信，
模型加载、CUDA 推理、导出、完整读取验证全部在子进程进行。

状态：`queued → running → completed|failed`。不提供估算百分比。
队列上限默认 3 个等待任务，加上 1 个正在执行的任务；提交时在锁内检查容量。
同一数据目录使用 flock 独占 API 实例；启动多个 Uvicorn worker 会失败。
这不能限制其他项目或使用不同数据目录的进程，应遵守 GPU 协调约定。

模型首次接到任务时懒加载，成功后常驻子进程供后续任务复用。
`model_ready=false` 不等于 HTTP 离线。任务时限包括模型加载、推理、导出和验证。
OOM、异常、超时或进程退出时，任务进入 failed，子进程被回收，下一任务使用新进程。
因此无需依赖损坏 CUDA 上下文中的 `empty_cache` 恢复。
Linux parent-death signal 防止 API 异常退出后留下孤立 GPU 进程。

正常停止会中断当前任务，保留排队任务；重新启动将遗留 running 标记为
`failed/interrupted`，恢复 queued。completed 及其资产继续可读，直到保留期到期。

## 模型与资产

源码通过固定 commit 下载脚本管理，模型缓存固定 revision，服务运行时离线加载。
Adapter 复用官方 Python 对象并提供 load/generate/export/unload。
HTTP 的 seed 控制 PyTorch 与 NumPy；prompt 作为官方 text 参数，官方会加 `[Static]` 前缀。

预设按官方格式提供 24 个相机：`quaternion[w,x,y,z]`、`position[x,y,z]` 和像素
`fx/fy/cx/cy`；生成分辨率 `[24,480,704]`。不向公网开放任意 JSON 或模型路径。
内置 landscape（横移+前进+小角度旋转）、lateral、forward、orbit。后者仅适度环绕，
不是 360° 轨迹。模型对未观察区域的生成不保证准确。

PLY 使用标准 DC/f_rest 布局；SPZ 采用 SPZ 库的标准 PLY converter，修正上游
Python exporter 的 quaternion 排列问题，详见第三方兼容说明。
metadata 记录 seed、完整实际参数、SH/点数、文件大小和 SHA256、耗时、PyTorch 峰值显存、
相机归一化和裁剪参数。坐标约定是 OpenGL 相机坐标，单位没有经过米制标定。
物理朝上方向、真实尺度等未知字段为 null。
普通图片的内参与位姿来自选择的生成轨迹预设，不是从该照片恢复的真实标定；
metadata 显式记录这一来源，原照片标定及物理位姿为 null。

每个任务：`jobs/<job_id>/upload.png`、`jobs/<job_id>/output/*`。
只下载 completed 结果清单中的允许文件，拒绝符号链接和目录逃逸；FileResponse 支持流式
传输与 Range。上传源文件和数据库不属于下载资产。

## 存储及运行限制

默认每 5 分钟清理终态任务目录：超过 7 天或 jobs 目录超过 100GiB 时，从最旧终态
任务开始删除。运行/排队任务从不自动删除，SQLite 历史保留并标记 expired；下载返回 410。
启动时也执行清理。磁盘可用容量少于 10GiB 时新提交返回 507；上传上限 10MiB，
外层请求体上限再加 64KiB multipart 开销，包含 chunked 上传。
API 和 worker 应用日志按 10MiB×4 轮转；tmux console 日志需人工维护。

## 扩展边界

ImageTranslationService 在 API 进程中协调线程内 CPU 处理和异步供应商请求，
与唯一 CUDA 子进程隔离。Settings 管理配置；写实化有总超时、单请求并发限制和
输出验证，不重试可能计费的请求。前端把返回 PNG 再提交到既有 preprocess/generate。

- 独立 Stage 1：前端/应用服务先获取写实图，再使用现有 Image-to-3D API。
- 集成 Stage 1：新增 ImageTranslationService 和 painting-to-world Pipeline，组合
  ImageTo3DPipeline；保留原 API 的直接真实图输入语义。

暂不引入 Redis、Celery、训练或复杂分布式设施。前端在独立仓库。单 key 面向课程组员联调，
不提供多租户隔离；任一合法 key 持有者可读取此服务的所有任务。
