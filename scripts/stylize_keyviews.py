"""Offline reference-guided SDXL key-view test; no GS optimization or HTTP service."""
import argparse
import fcntl
import json
import os
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.services.asset_manager import sha256_file
from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.run_lyra2 import require_lyra2_environment

PROFILES = {
    'conservative': {'strength': .55, 'style_scale': .9, 'control_scale': .8},
    'expressive': {'strength': .75, 'style_scale': 1.1, 'control_scale': .65},
    'structure_first': {'strength': .65, 'style_scale': 1.1, 'control_scale': 1.0},
    'anchored': {'strength': .30, 'style_scale': .55, 'control_scale': 1.2},
    'balanced': {'strength': .40, 'style_scale': .65, 'control_scale': 1.2},
    'edge_anchored': {'strength': .35, 'style_scale': .6, 'control_scale': .8, 'edge_scale': 1.2},
    'edge_balanced': {'strength': .50, 'style_scale': .7, 'control_scale': .7, 'edge_scale': 1.2},
    'edge_painterly': {'strength': .65, 'style_scale': 1.0, 'control_scale': .7, 'edge_scale': 1.5},
    'edge_strong': {'strength': .75, 'style_scale': 1.1, 'control_scale': .7, 'edge_scale': 1.5},
}
PROMPT = (
    'Chinese shanshui ink painting, warm xuan paper, muted green and ochre mineral pigments. '
    'Fine ink outlines, textured cunfa rock strokes, dotted foliage, drawn architectural lines. '
    'Mountain lake, pavilion, footbridge and mist. Preserve the input layout and silhouettes, '
    'the same buildings, bridge and tree placement.'
)
NEGATIVE = (
    'photograph, photorealistic, photographic texture, glossy surfaces, 3d render, plastic, '
    'western oil painting, thick impasto, picture frame, gallery, mural on an indoor wall, '
    'text, watermark, duplicate buildings, duplicate bridge, deformed architecture, noisy, blurry, '
    'calligraphy, signatures, stamps, pagoda'
)
STYLE_ONLY_PROMPT = (
    'Chinese shanshui ink painting on warm xuan paper, muted green and ochre mineral pigments. '
    'Fine ink outlines, textured cunfa brush strokes, dotted foliage, delicate linework. '
    'Only restyle existing surfaces. Preserve the exact input objects, their number, layout and silhouettes.'
)


def offline_network():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_ENABLE_PARALLEL_LOADING='false',
                      HF_HUB_DISABLE_TELEMETRY='1')
    for key in list(os.environ):
        if key.lower() in {'http_proxy', 'https_proxy', 'all_proxy'}:
            os.environ.pop(key)
    for key in ('FLASHWORLD_API_KEY', 'IMAGE_API_KEY', 'IMAGE_API_BASE_URL', 'IMAGE_MODEL', 'HF_TOKEN'):
        os.environ.pop(key, None)
    os.environ.update(NO_PROXY='*', no_proxy='*')
    original = socket.socket.connect

    def connect(sock, address):
        if sock.family in {socket.AF_INET, socket.AF_INET6} and address[0] not in {'127.0.0.1', '::1', 'localhost'}:
            raise RuntimeError('Offline key-view inference attempted an external connection')
        return original(sock, address)

    socket.socket.connect = connect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profiles', choices=list(PROFILES), nargs='+', required=True)
    parser.add_argument('--indices', type=int, nargs='+', help='Subset of the prepared camera indices')
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--edge-control', action='store_true', help='Also constrain original GS RGB edges')
    parser.add_argument('--prompt-mode', choices=['scene', 'style_only'], default='scene')
    args = parser.parse_args()
    if any(name.startswith('edge_') for name in args.profiles) and not args.edge_control:
        parser.error('Edge profiles require --edge-control')
    require_lyra2_environment()
    resources = limit_lyra2_cpu()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    if not args.output.resolve().is_relative_to(root / 'assets/lyra2_validation') or not 10 <= args.steps <= 80:
        parser.error('Use the data-disk evaluation root and a bounded step count')
    with (root / 'api.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip():
            raise RuntimeError('Coordinate other GPU compute processes before the key-view test')
        offline_network()
        run(args, root, resources)


def run(args, root: Path, resources: dict):
    import importlib.metadata

    import numpy as np
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetImg2ImgPipeline
    from diffusers.models.controlnets.multicontrolnet import MultiControlNetModel
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    from scripts.compose_lyra2_evidence import sheet

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    positive_prompt = STYLE_ONLY_PROMPT if args.prompt_mode == 'style_only' else PROMPT
    started_at = datetime.now(timezone.utc).isoformat()
    model_root = root / 'models/keyview_stylization'
    lock_path = Path(__file__).resolve().parents[1] / 'configs/keyview-model-lock.json'
    manifest = json.loads((model_root / 'manifest.json').read_text())
    if not manifest['completed'] or manifest['model_lock_sha256'] != sha256_file(lock_path):
        raise ValueError('Complete and verify the pinned key-view model download first')
    for file in manifest['files']:
        if sha256_file(model_root / file['alias'] / file['path']) != file['sha256']:
            raise ValueError('A pinned local model file changed')
    prepared = json.loads((args.inputs / 'manifest.json').read_text())
    for name, checksum in prepared['files'].items():
        if sha256_file(args.inputs / name) != checksum:
            raise ValueError('Prepared key-view input changed: ' + name)
    indices = prepared['indices'] if args.indices is None else args.indices
    if not indices or not set(indices).issubset(prepared['indices']):
        raise ValueError('Choose existing prepared camera indices')
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    started = time.monotonic()
    # This test uses native diffusers style-block injection, not the full Plus inversion/CSD pipeline.
    control = ControlNetModel.from_pretrained(model_root / 'depth_controlnet', torch_dtype=torch.float16,
                                               variant='fp16', use_safetensors=True, local_files_only=True)
    if args.edge_control:
        edge_model = ControlNetModel.from_pretrained(model_root / 'edge_controlnet', torch_dtype=torch.float16,
                                                     variant='fp16', use_safetensors=True, local_files_only=True)
        control = MultiControlNetModel([control, edge_model])
    encoder = CLIPVisionModelWithProjection.from_pretrained(model_root / 'ip_adapter/models/image_encoder',
                                                           torch_dtype=torch.float16, local_files_only=True)
    pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
        model_root / 'sdxl', controlnet=control, image_encoder=encoder,
        torch_dtype=torch.float16, variant='fp16', use_safetensors=True,
        local_files_only=True, add_watermarker=False)
    pipe.load_ip_adapter(model_root / 'ip_adapter', subfolder='sdxl_models',
                         weight_name='ip-adapter_sdxl_vit-h.safetensors', image_encoder_folder=None,
                         local_files_only=True)
    pipe.to('cuda')
    pipe.set_progress_bar_config(disable=True)
    prompt_token_counts = {}
    for name in ('tokenizer', 'tokenizer_2'):
        tokenizer = getattr(pipe, name)
        counts = {key: len(tokenizer(value, truncation=False).input_ids)
                  for key, value in {'positive': positive_prompt, 'negative': NEGATIVE}.items()}
        if max(counts.values()) > tokenizer.model_max_length:
            raise ValueError('The experiment prompt would be truncated by ' + name)
        prompt_token_counts[name] = {**counts, 'maximum': tokenizer.model_max_length}
    model_load_seconds = time.monotonic() - started
    style = Image.open(args.inputs / 'style.png').convert('RGB')
    # The encoder uses its normal center crop; preserve that exact visible reference for review.
    processor = pipe.feature_extractor
    if processor is None:
        processor = CLIPImageProcessor()
    pixels = processor(images=style, return_tensors='pt').pixel_values[0]
    mean = torch.tensor(processor.image_mean)[:, None, None]
    std = torch.tensor(processor.image_std)[:, None, None]
    visible_style = ((pixels * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    Image.fromarray(visible_style).save(args.output / 'actual-clip-style-crop.png')
    width, height = 1056, 720
    rows = []
    source_images = []
    edge_images = {}
    for index in indices:
        image = Image.open(args.inputs / f'view-{index:03d}.png').convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
        image.save(args.output / f'content-{index:03d}.png')
        source_images.append(image)
        if args.edge_control:
            import cv2

            cv2.setNumThreads(1)
            edges = cv2.Canny(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY), 40, 80)
            edge_images[index] = Image.fromarray(edges).convert('RGB')
            edge_images[index].save(args.output / f'edge-{index:03d}.png')
    rows.append(('Source GS', source_images))
    records = []
    for profile_name in args.profiles:
        profile = PROFILES[profile_name]
        folder = args.output / profile_name
        folder.mkdir()
        pipe.set_ip_adapter_scale({'up': {'block_0': [0., profile['style_scale'], 0.]}})
        active = {name: [float(scale) for scale in processor.scale]
                  for name, processor in pipe.unet.attn_processors.items()
                  if hasattr(processor, 'scale') and any(float(scale) != 0 for scale in processor.scale)}
        if not active or any(not name.startswith('up_blocks.0.attentions.1.') for name in active):
            raise ValueError('The required style-only IP-Adapter attention routing was not installed')
        images = []
        for index, content in zip(indices, source_images, strict=True):
            depth = Image.open(args.inputs / f'control-{index:03d}.png').convert('RGB').resize((width, height), Image.Resampling.BILINEAR)
            depth.save(args.output / f'control-{index:03d}.png')
            observed_steps = []

            def callback(pipeline, step, timestep, kwargs):
                observed_steps.append(float(timestep))
                if step % 8 == 0:
                    progress = {'profile': profile_name, 'camera_index': index, 'denoising_calls': len(observed_steps)}
                    print(json.dumps(progress), flush=True)
                    (args.output / 'progress.json').write_text(json.dumps(progress) + '\n')
                return kwargs

            start = time.monotonic()
            generator = torch.Generator(device='cuda').manual_seed(42)
            controls = [depth, edge_images[index]] if args.edge_control else depth
            scales = ([profile['control_scale'], profile.get('edge_scale', 1.2)] if args.edge_control
                      else profile['control_scale'])
            result = pipe(prompt=positive_prompt, negative_prompt=NEGATIVE, image=content, control_image=controls,
                          ip_adapter_image=style, height=height, width=width, strength=profile['strength'],
                          num_inference_steps=args.steps, guidance_scale=6., generator=generator,
                          controlnet_conditioning_scale=scales,
                          original_size=(height, width), target_size=(height, width),
                          callback_on_step_end=callback).images[0]
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
            pixels = np.asarray(result)
            if result.size != (width, height) or not np.isfinite(pixels).all() or pixels.std() < 2:
                raise ValueError('Degenerate or incorrectly sized generated key view')
            path = folder / f'view-{index:03d}.png'
            result.save(path)
            images.append(result)
            records.append({'profile': profile_name, 'parameters': profile, 'camera_index': index,
                            'actual_controlnet_scales': scales,
                            'seconds': seconds, 'actual_denoising_steps': len(observed_steps),
                            'timesteps': observed_steps, 'file': str(path.relative_to(args.output)),
                            'sha256': sha256_file(path), 'active_ip_adapter_processors': active})
            (args.output / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
        rows.append((profile_name, images))
    sheet(rows, [f'camera {index}' for index in indices], args.output / 'comparison.png')
    report = {'completed': True, 'scope': '2D target feasibility only; no GS optimization or multiview-consistency guarantee',
              'started_at_utc': started_at, 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'method': 'SDXL img2img + GS relative-depth ControlNet + InstantStyle-style IP-Adapter blocks',
              'edge_control': {'enabled': args.edge_control, 'algorithm': 'Canny', 'thresholds': [40, 80],
                               'source': 'original verified GS RGB, not generated image'},
              'active_models': ['sdxl', 'ip_adapter', 'depth_controlnet'] + (['edge_controlnet'] if args.edge_control else []),
              'model_lock': json.loads(lock_path.read_text()), 'model_load_seconds': model_load_seconds,
              'inputs_manifest_sha256': sha256_file(args.inputs / 'manifest.json'), 'indices': indices,
              'prompt': positive_prompt, 'prompt_mode': args.prompt_mode, 'negative_prompt': NEGATIVE,
              'seed': 42, 'requested_steps': args.steps,
              'prompt_token_counts': prompt_token_counts,
              'scheduler': {'class': type(pipe.scheduler).__name__, 'config': dict(pipe.scheduler.config)},
              'generation_resolution_hw': [height, width], 'source_to_generation_pixel_scale': 1.5,
              'crop_or_padding_applied_to_content': False, 'records': records, 'cpu_resources': resources,
              'software': {name: importlib.metadata.version(name) for name in ('torch','diffusers','transformers','safetensors')},
              'total_seconds': time.monotonic() - started,
              'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved()}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'completed': True, 'images': len(records), 'seconds': report['total_seconds']}, indent=2))


if __name__ == '__main__':
    main()
