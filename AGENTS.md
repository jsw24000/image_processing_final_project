# Project guide

## Scope

「穿越画境」has two stages: Chinese painting → photorealistic landscape (Stage 1),
then image → Gaussian scene (Stage 2). Stage 2 runs locally; the team's Stage 1
CPU reference algorithm and external image-provider adapter are now integrated.
`/api/preprocess` validates and preserves original bytes. Wavelets and edges are
used only inside `/api/realistic`. Preserve direct Stage 2 access.
`TASK.md` records the historical FlashWorld delivery. The current Lyra Goal and
`docs/LYRA2_MIGRATION.md` define separate acceptance gates. Real Lyra inference and
HTTP E2E passed, but quality benefit was not established. The user subsequently
requested an internal research trial and confirmed remote-use permission. Keep
FlashWorld available for rollback and do not describe the trial as a quality win.
Never describe mock outputs,
imports, downloaded weights or an unexecuted command as successful real inference.
Use Chinese for collaborator reports and documentation; use English code/filenames.

## Repository and module boundaries

This is an independent repository nested under a different `JSWprobe` repository.
Run Git commands from this root. Do not change the parent's files/config/history.
Target: `jsw24000/image_processing_final_project`, branch `main`; no force pushes.

- `backend/app.py`: app factory/lifecycle; no model import at module load.
- `backend/api/`: multipart contract, authentication/body guard, status/downloads.
- `backend/core/`: validated environment settings and rotating logs.
- `backend/services/job_manager.py`: SQLite state, bounded queue, one subprocess,
  timeout/error recovery, terminal-asset retention and exclusive instance lock.
- `backend/services/gpu_worker.py`: the only production CUDA subprocess entry point.
- `backend/services/world_generation/`: reusable adapter, bounded camera presets,
  local-only weight resolution and conventional Gaussian PLY/SPZ export.
  Do not put HTTP behavior here.
- `backend/pipelines/image_to_3d.py`: Stage 2 orchestration boundary.
- `backend/services/image_translation/`: CPU references, external image provider,
  validation and Stage 1 orchestration; no CUDA lifecycle here.
- `backend/services/scene_stylization/`: shared-geometry SH0 appearance helpers.
  Freeze positions, scales, rotations, opacity, count/order and cameras. The user
  authorized pinned local StyleID keyframe generation followed by frozen-VGG RGB
  fitting. POST `/api/jobs/{photo_job_id}/stylize` queues an appearance job from a
  retained completed single-image Lyra photo job; gamma defaults to balanced 0.75.
  Reuse the exclusive GPU worker/process group; run each model stage in a serial
  isolated child. Never invoke standalone evaluation locks inside the API worker.
  Verify PLY/SPZ frozen fields and decoded point-order color tables before export.
  Frontend local crossing uses one geometry and two color tables; preserve base
  opacity and disable LoD until a shared point-index mapping is verified.
- `scripts/`: installation, real inference, HTTP test and service lifecycle commands.
- `tests/`: CPU protocol/failure tests; never production-selectable mock inference.
- `configs/model-lock.json`: source/dependency/weight revisions and license metadata.
- `third_party/FlashWorld/`: ignored, clean official checkout, created by fetch script.
- `third_party/lyra/`: ignored, pinned official Lyra checkout. Real inference passed;
  the measured quality gain was insufficient. The current host selects Lyra only
  for the user-authorized internal research trial; fresh configs default to FlashWorld.
- `scripts/lyra2_env.sh`: isolated Lyra interpreter/cache paths; never upgrade
  packages inside the FlashWorld environment for Lyra compatibility.

## Storage and environment

Before large downloads, use `findmnt -T`, `df -hT` and `test -w` to confirm the
configured data root is on a writable data filesystem. Never silently fall back
to the system disk or change `/data` permissions. Default dedicated root:
`/data/3dsm/image_processing_final_project` (override `FLASHWORLD_DATA_ROOT`).
Weights, caches, environments, uploads, job outputs, downloads and logs belong
there. Source/config/docs stay here. Do not change base or other research environments.

`source scripts/runtime_env.sh` loads ignored `.env` and configures cache paths,
CUDA 12.8, sm_120 and the dedicated environment. Install with
`bash scripts/setup_env.sh`; download with `bash scripts/download_models.sh`.
Use PyTorch 2.8.0+cu128 / torchvision 0.23.0 for Blackwell rather than upstream's
older wheel. Keep the three Git dependency commits from the upstream README.
Do not install optional SageAttention as a prerequisite for basic operation.

Keep the upstream checkout clean at the pinned commit. `fetch_upstream.sh` refuses
dirty checkouts. Compatibility changes belong in the adapter or a documented patch,
not an untracked upstream edit. Weights load offline after the downloader writes
the project's private cache reference; source does not fetch new revisions at runtime.
See `docs/THIRD_PARTY.md` for the distinct code and weight licenses.

## Run and verify

```bash
source scripts/runtime_env.sh
python scripts/check_cuda.py
python scripts/smoke_test.py --official-json third_party/FlashWorld/examples/1.json \
  --output "$FLASHWORLD_DATA_ROOT/assets/official-example"
python scripts/smoke_test.py --image /path/to/landscape.jpg \
  --output "$FLASHWORLD_DATA_ROOT/assets/landscape" --trajectory landscape
bash scripts/services.sh start api
python scripts/test_api.py --base-url http://127.0.0.1:8000 --image /path/to/landscape.jpg \
  --output "$FLASHWORLD_DATA_ROOT/assets/http-test"
python -m pytest
bash scripts/services.sh start tunnel
```

Create `.env` from `.env.example` and set a random API key (32+ characters), with
mode 600, before serving. Never print the key in logs or commit it. Client test
reads `FLASHWORLD_API_KEY` or `--key-file`. `/api/health` is public; generate/status/
assets require `X-API-Key`. `/docs` and `/openapi.json` are available publicly.
Use `services.sh stop|restart|status|logs api|tunnel|ngrok` for owned sessions only.
Server-side ngrok uses `scripts/manage_ngrok.py install|configure|diagnose` and a private
data-root `config/ngrok.yml`; configure tokens with hidden terminal input, never chat or argv.
Its optional proxy is process-local, and its management UI/request inspection are disabled.
Keep the API loopback-only. A downloaded agent or a tmux session is not a verified public endpoint.

## GPU/process rules

Inspect `nvidia-smi` before starting experiments. Do not terminate other users'
jobs, research processes, Xorg, ToDesk, desktop services or unrelated tmux sessions.
Use one API/Uvicorn worker. The data-root lock prevents duplicate instances sharing
that root; it cannot stop another project from using this GPU. Coordinate any
additional standalone smoke test with the service and stop this project's worker
first. Do not modify the driver, system CUDA, proxy, firewall or permissions.
Provide precise manual administrator commands if a privileged action is essential.

## Implementation and security conventions

Python with type-oriented interfaces, small modules and explicit names. Settings
come from `Settings` and `.env`, not machine-specific business-code literals.
Keep secrets out of error responses; log detailed failures on the server.
Use actual stages, never invented percentages. Preserve `queued/running/completed/failed`.
Keep authentication before multipart parsing; retain streaming body/image limits,
queue limit, one GPU subprocess, timeout recycling and download allowlists.
Do not expose arbitrary upstream parameters or paths. Verify files with readers,
counts and checksums, not suffixes. SPZ is the preferred Web format; PLY preserves
the conventional 3DGS field layout. Store camera conventions and mark unknown
metric scale/physical orientation as null rather than inventing them.

Long-lived API keys belong in a trusted application server, never public browser
JavaScript. CORS is explicit and empty by default; it is not authentication.
Only completed/failed assets are pruned; SQLite history remains. Download retained
results before expiry. Keep logs/temporary tunnel URL private and off GitHub.

## Stage 1 extension

The frontend calls `/api/realistic` (PNG), `/api/preprocess` (exact passthrough),
then `/api/generate` (queued job). Direct `/api/generate` remains independent.
`IMAGE_API_BASE_URL`, `IMAGE_API_KEY`, `IMAGE_MODEL` are private server settings,
distinct from FLASHWORLD_API_KEY. One paid request at a time, no automatic retry.
Real paid tests require explicit user approval for the external destination and
possible fees. Mock-provider tests prove protocols only. Runtime code must not
import from the ignored handoff ZIP/folder; deployable service code is tracked.

## Tests and delivery

Run CPU API/queue/failure/restart tests after relevant code changes. Run real CUDA
and HTTP E2E tests when changing adapter/model/worker integration. Document actual
commands, model versions, parameters, timings, peak memory and quality limitations
in `docs/VALIDATION_REPORT.md`; distinguish measured results from upstream claims.
Do not rerun expensive generation without a verification reason.

Before committing inspect `git status`, diff, every new file, tracked file sizes,
ignore rules and potential credentials/temporary URLs. Never commit `.env`, keys,
SSH/proxy credentials, weights, environments, caches, SQLite, generated PLY/SPZ/video
or large downloaded inputs. Preserve third-party license notices. Commit meaningful
stages, push normally and verify the remote `main` SHA.

## Known model/service limits

Single-view generative geometry may hallucinate, float or expose holes outside a
bounded camera path; it is not metric reconstruction or a guaranteed 360° world.
FlashWorld inputs are center-cropped to 704×480. Its presets use 24 anchor views and four
official denoising timesteps. Initial model load is slower than a warm task.
Quick Tunnel hostnames change, have no uptime guarantee and require outbound
Cloudflare connectivity. External-machine final verification is manual.
See the validation report for current measured results and unresolved blockers.

## Lyra migration boundaries

Read `docs/LYRA2_MIGRATION.md` and `docs/LYRA2_VALIDATION_REPORT.md` before continuing.
Lyra weights use the NVIDIA Internal Scientific Research and Development Model
License, separately from Apache-2.0 code. Keep experiments local and non-production;
do not expose Lyra through existing public tunnels without confirmed permission.
The user confirmed permission for team-internal remote research via the existing
entrance on 2026-12-11. This does not authorize general public production use.
WORLD_GENERATION_MODEL selects flashworld or lyra2_dmd on the server; persist it
at enqueue and interpret legacy requests as FlashWorld. CLI descendants stay in
the exclusive worker process group and must be cleaned on failure or parent death.
For the user's coverage and browser-performance experiments, bounded Lyra controls
include 81/161/321/481 frames, 15/30/60/90/180 degree orbits, GS down-ratio 2/4 and
32/64/128 uniformly sampled reconstruction views. Read the current validation report
before claiming a preset was executed. Reduced point count does not prove better
geometry or a measured laptop FPS gain. Keep per-job actual settings in metadata.
An omitted trajectory may use LYRA2_DEFAULT_TRAJECTORY; an explicit trajectory
always wins and the FlashWorld omitted default remains landscape.
The auto resolution policy chooses only 512x512 or 704x480 after EXIF orientation.
Single-image Lyra preprocessing uses full-image affine resizing without cropping or
padding. Preserve scale_xy/source_to_model_pixels and report aspect distortion;
this avoids artificial replicated bands but can change object proportions.
Direct multi-image reconstruction uses POST /api/generate/multiview with repeated
images fields (default 2-8, combined existing upload budget); it skips DMD/ViPE and
uses the same released DA3 checkpoint. Persist mode=multiview with the Lyra model,
reuse the exclusive worker, and retain the existing asset/camera contract. Legacy
jobs without mode remain single_image. Never expose internal paths or recovery
fields through this route. The frontend display name for lookback is now
“大视角重建（实验）”; keep trajectory=lookback for compatibility.
The Lyra-only lookback preset moves forward 0.6 nominal depths while turning 180
degrees, with fixed 481 frames, 128 reconstruction views and GS down-ratio 4.
It is an experimental camera condition, not collision-checked navigation
or proof of complete rear geometry. Preserve generation and estimated cameras as
separate artifacts and report their discrepancies rather than forcing agreement.
The reconstruction CLI defaults to the video's longest side, not a fixed 518.
Preflight the pinned official InputProcessor grid before video generation. Recovery
is local maintenance only: preserve the failed row, clone retained video/inputs into
a new queued job, and run reconstruction through the normal exclusive GPU worker.
Do not expose resume_from_job_id as an HTTP field or silently regenerate its video.
Use fixed-revision weights and offline inference. The condition trajectory (OpenCV
W2C) and the reconstructed scene's estimated cameras are distinct artifacts.
Do not reuse FlashWorld OpenGL camera arrays or its tensor exporter for Lyra.
Large transfers may need a separate process-local proxy. `LYRA2_DOWNLOAD_PROXY`
sets lowercase and uppercase HTTP(S)/ALL variables together, because requests/pip
otherwise prefer an inherited lowercase proxy. Never alter host proxy configuration
or publish private proxy endpoints in tracked files.

The user reports that this host is prone to freezes. Keep Lyra model evaluation,
export and rendering on one logical CPU by default, library threads set to one,
and nice priority 10 via `scripts/lyra2_resources.py`. Limits affect only owned
processes and their children. Do not launch parallel CPU model inference or CPU
stress tests. Prefer GPU first-frame depth estimation after coordinating this
project's idle Worker. Record the limits with timings; earlier unrestricted
measurements must remain distinguishable. Do not change other processes' affinity,
priority, system power settings or drivers.
