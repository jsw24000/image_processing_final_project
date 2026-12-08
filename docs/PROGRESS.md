# Execution record

Acceptance authority: root `TASK.md`. Date: 2026-12-06 (Asia/Shanghai).
External-machine final network verification is manual and does not block this Goal.

## Completed

1. Inspected parent/project Git boundaries, GPU processes, driver/nvcc, CPU/RAM,
   data mount/space/permissions, upstream source, required networks and licenses.
2. Initialized this independent repository; left the parent JSWprobe repository
   untouched. The target remote was empty; no history was overwritten.
3. User created only the dedicated writable data directory. All model weights,
   environments, substantial caches, jobs and generated assets use that data disk.
4. Installed the pinned local environment. Real BF16, FP8 and sm_120 gsplat CUDA
   rasterization passed; all ten required large weight files passed SHA256.
5. Implemented modular Stage 2 adapter/pipeline, authenticated FastAPI, persistent
   SQLite queue, single reusable GPU subprocess, timeouts, exception recovery,
   constrained uploads/downloads, CORS, logging and terminal-asset retention.
6. Passed nine CPU/protocol/format tests, Ruff, real TCP negative HTTP tests,
   completed-job restart recovery, and six real FlashWorld generations.
7. Passed full local and public HTTPS submit/poll/download/read/checksum tests.
   Actual queue test observed two waiting tasks, one running task, one GPU PID,
   and two subsequent generations reusing resident weights with zero reload time.
8. Inspected official/natural-scene novel views, PLY/SPZ renders and MP4 metadata;
   documented visible boundary artifacts and bounded exploration limits.
9. Prepared AGENTS, README, architecture/deployment/API/license documentation,
   reproducible scripts, version snapshot and the measured validation report.

## Important decisions and resolved failures

- Source stays clean at FlashWorld `424db4487de308a39e5137afbe85e7568a96193f`.
  A pinned fetch script manages it; no vendor copy or submodule is committed.
- PyTorch 2.8.0+cu128 is tested on sm_120. No optional SageAttention/spaces or
  system CUDA/driver/firewall/proxy changes were needed.
- The pinned diffusers Hub shard loader attempted model_info in offline mode.
  During initialization the adapter redirects five original loaders to the
  pinned local snapshot, then restores their methods. This uses real weights.
- Conventional PLY DC/f_rest ordering and SPZ quaternion conversion were verified
  with readers and nonsymmetric known quaternions; SPZ uses its official PLY
  converter. No model architecture/training changes were made.
- Streamed oversized multipart requests now return 413 rather than parser 400.
- Downloads resumed existing prefixes; official CDN ranges improved transfer.
  Private temporary helpers are not needed by a fresh clone: standard pinned
  download/setup scripts remain the reproducible path.
- FlashWorld source license Apache-2.0 and weight license CC-BY-NC-SA-4.0 are
  distinguished. SPZ is MIT. Input provenance is documented, with no fake GT.

## Live deployment and private evidence

Owned tmux services: `painting-world-api`, `painting-world-tunnel`.
API binds only 127.0.0.1:8000. The GPU model is resident and ready, queue empty.
Tunnel is connected using HTTP/2 with no HTTP(S)/ALL_PROXY variables and no SSH
reverse proxy. Temporary public URL and actual API key are never committed.

Data root: `/data/3dsm/image_processing_final_project`.
Detailed measured results and evidence filenames: `docs/VALIDATION_REPORT.md`.
Public URL: private `logs/tunnel-console.log` / `logs/public-url.txt` and delivery
conversation. Credential: ignored project `.env` (mode 600).

## Verified Git delivery

Functional deployment and validation are complete. All 57 tracked text files
(about 170 KB) passed the staged secret/large-file/temporary-URL audit.
Implementation commit `863412a7930bf44e99e6537c84336962a3d836e0` was pushed normally
to `origin/main`, and the remote SHA was verified equal. No force push was used.
Only this repository received the verified account's noreply Git identity.

The following documentation-only handoff commit records these verified results;
the final SHA is repository `HEAD` / remote `main` and is reported in the delivery
conversation. Deployment services remain running. No privileged action is pending;
only the user's explicitly manual external-machine check remains.

## 2026-12-08 交接模块集成

队友 v1.1 预处理透传与写实化服务已接入既有认证路由，业务代码位于
backend/services/image_translation，运行时不依赖原始交接目录。原 ZIP 与解压目录
已加入忽略规则，供应商配置仅保存在私密 .env。Stage 2 任务协议和唯一 GPU Worker 保留。

已完成 22 项隔离 CPU/格式测试、Ruff、pip check、原画和新写实图的真实 GPU E2E，
两份 PLY/SPZ 均完整读取、点数和 SHA256 验证通过；公网透传、任务查询与 Range 验证通过。
真实写实化得到 1184×560 PNG，约 43.406 秒。具体数据和测试隔离事件见验证报告。
前端请求协议无需修改，使用当前私下提供的 Base URL 和既有后端 Key 即可联调。
浏览器相机与页面部署仍由独立前端项目验收，不冒充本次已经执行的浏览器测试。
