"""Offline StyleID evaluation with untouched pinned upstream attention/inversion code."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from backend.services.asset_manager import sha256_file
from scripts.download_styleid_models import LOCK, SOURCE
from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.run_lyra2 import require_lyra2_environment
from scripts.stylize_keyviews import offline_network

GAMMAS = {'faithful': .9, 'balanced': .75, 'painterly': .5, 'strong': .3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--indices', type=int, nargs='+', default=[0, 107, 213])
    parser.add_argument('--profiles', choices=list(GAMMAS), nargs='+', default=['balanced'])
    parser.add_argument('--width', type=int, choices=[512, 528, 704], default=528)
    parser.add_argument('--gamma', type=float, help='Custom Q preservation, bounded 0.3 to 0.95')
    parser.add_argument('--steps', type=int, choices=[20, 50], default=20)
    parser.add_argument('--content-prefix', choices=['view', 'video'], default='view')
    args = parser.parse_args()
    require_lyra2_environment()
    resources = limit_lyra2_cpu()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    if not args.output.resolve().is_relative_to(root / 'assets/lyra2_validation'):
        parser.error('Use the data-disk evaluation root')
    with (root / 'api.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
            raise RuntimeError('Coordinate other GPU compute before evaluation')
        offline_network()
        run(args, root, resources)


def run(args, root, resources):
    import importlib.metadata

    import numpy as np
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from PIL import Image
    from transformers import CLIPTextModel, CLIPTokenizer

    from scripts.compose_lyra2_evidence import sheet

    gammas = dict(GAMMAS)
    if getattr(args, 'gamma', None) is not None:
        if not .3 <= args.gamma <= .95:
            raise ValueError('Gamma must be between 0.3 and 0.95')
        name = 'balanced' if args.gamma == .75 else 'custom'
        gammas[name] = args.gamma
        args.profiles = [name]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    model_root = root / 'models/styleid'
    manifest = json.loads((model_root / 'manifest.json').read_text())
    if not manifest['completed'] or manifest['lock_sha256'] != sha256_file(LOCK):
        raise ValueError('Complete the pinned StyleID download first')
    for item in manifest['files']:
        file = (SOURCE if item['kind'] == 'source' else model_root) / item['path']
        if sha256_file(file) != item['sha256']:
            raise ValueError('Pinned component changed: ' + item['path'])
    prepared = json.loads((args.inputs / 'manifest.json').read_text())
    if not set(args.indices).issubset(prepared['indices']):
        raise ValueError('Choose existing prepared camera indices')
    for name, checksum in prepared['files'].items():
        if sha256_file(args.inputs / name) != checksum:
            raise ValueError('Prepared input changed: ' + name)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    started = time.monotonic()
    # Import only the verified official subset, preserving its MIT notice and bytes.
    upstream = SOURCE / 'diffusers_implementation'
    sys.path.insert(0, str(upstream))
    spec = importlib.util.spec_from_file_location('styleid_official', upstream / 'run_styleid_diffusers.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kwargs = {'torch_dtype': torch.float16, 'variant': 'fp16', 'local_files_only': True, 'use_safetensors': True}
    vae = AutoencoderKL.from_pretrained(model_root / 'vae', **kwargs).to('cuda')
    unet = UNet2DConditionModel.from_pretrained(model_root / 'unet', **kwargs).to('cuda')
    encoder = CLIPTextModel.from_pretrained(model_root / 'text_encoder', **kwargs).to('cuda')
    tokenizer = CLIPTokenizer.from_pretrained(model_root / 'tokenizer', local_files_only=True)
    scheduler = DDIMScheduler.from_pretrained(model_root / 'scheduler', local_files_only=True)
    scheduler.set_timesteps(args.steps)
    cfg = argparse.Namespace(sd_version='1.5')
    wrapper = module.style_transfer_module(unet, vae, encoder, tokenizer, scheduler, cfg,
                                           {'gamma': .75, 'tau': 1.5, 'injection_layers': [7, 8, 9, 10, 11]})
    # The official class references these globals, as assigned in its own CLI main.
    module.unet_wrapper, module.vae, module.scheduler = wrapper, vae, scheduler
    module.tokenizer, module.text_encoder, module.device = tokenizer, encoder, 'cuda'
    module.guidance_scale = 0.
    condition = wrapper.get_text_condition(None)
    native_h, native_w = prepared.get('native_resolution_hw', [480, 704])
    width, height = args.width, max(8, round(args.width * native_h / native_w / 8) * 8)
    reference = Image.open(args.inputs / 'style.png').convert('RGB')
    style_height = max(8, round(width * reference.height / reference.width / 8) * 8)
    style = reference.resize((width, style_height), Image.Resampling.LANCZOS)
    style.save(args.output / 'style-reference.png')

    def encode(image):
        array = np.asarray(image).astype(np.float32) / 127.5 - 1
        tensor = torch.from_numpy(array.copy()).permute(2, 0, 1)[None].to(device='cuda', dtype=torch.float16)
        return module.encode_latent(tensor, vae)

    def pixels(tensor):
        return Image.fromarray(module.denormalize(tensor)[0])

    records = []
    timings = {}
    with torch.inference_mode():
        wrapper.trigger_get_qkv = True
        print('Inverting full style reference', flush=True)
        begin = time.monotonic()
        images, latents = wrapper.invert_process(encode(style), condition)
        style_latent = latents[-1].clone()
        style_features = wrapper.attn_features
        del images, latents
        timings['style_inversion_seconds'] = time.monotonic() - begin
        rows = {'source': [], 'roundtrip': [], **{name: [] for name in args.profiles}}
        for index in args.indices:
            content = Image.open(args.inputs / f'{args.content_prefix}-{index:03d}.png').convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
            content.save(args.output / f'content-{index:03d}.png')
            rows['source'].append(content)
            wrapper.attn_features = {key: {} for key in style_features}
            wrapper.trigger_get_qkv, wrapper.trigger_modify_qkv = True, False
            begin = time.monotonic()
            print('Inverting content camera', index, flush=True)
            images, latents = wrapper.invert_process(encode(content), condition)
            content_latent = latents[-1].clone()
            content_features = wrapper.attn_features
            del images, latents
            timings[f'content_inversion_{index}'] = time.monotonic() - begin
            wrapper.trigger_get_qkv = False
            images, latents = wrapper.reverse_process(content_latent.clone(), condition)
            reconstructed = pixels(images[-1])
            reconstructed.save(args.output / f'roundtrip-{index:03d}.png')
            rows['roundtrip'].append(reconstructed)
            del images, latents
            wrapper.attn_features_modify = {
                name: {int(t): (content_features[name][int(t)][0], style_features[name][int(t)][1],
                                style_features[name][int(t)][2]) for t in scheduler.timesteps}
                for name in style_features}
            for name in args.profiles:
                print('StyleID', name, index, flush=True)
                wrapper.style_transfer_params['gamma'] = gammas[name]
                wrapper.trigger_modify_qkv = True
                initial = ((content_latent - content_latent.mean(dim=(2, 3), keepdim=True))
                           / (content_latent.std(dim=(2, 3), keepdim=True) + 1e-4)
                           * style_latent.std(dim=(2, 3), keepdim=True) + style_latent.mean(dim=(2, 3), keepdim=True))
                begin = time.monotonic()
                images, latents = wrapper.reverse_process(initial, condition)
                torch.cuda.synchronize()
                result = pixels(images[-1])
                seconds = time.monotonic() - begin
                del images, latents
                array = np.asarray(result)
                if result.size != (width, height) or not np.isfinite(array).all() or array.std() < 2:
                    raise ValueError('Degenerate StyleID result')
                folder = args.output / name
                folder.mkdir(exist_ok=True)
                file = folder / f'view-{index:03d}.png'
                result.save(file)
                rows[name].append(result)
                records.append({'profile': name, 'gamma': gammas[name], 'tau': 1.5, 'camera_index': index,
                                'seconds': seconds, 'file': str(file.relative_to(args.output)), 'sha256': sha256_file(file)})
                (args.output / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
            wrapper.trigger_modify_qkv = False
            wrapper.attn_features_modify = {}
            wrapper.attn_features = {key: {} for key in style_features}
            del content_features, content_latent
    sheet(list(rows.items()), [f'camera {i}' for i in args.indices], args.output / 'comparison.png')
    report = {'completed': True, 'method': 'official StyleID diffusers implementation, supported SD1.5 backbone',
              'scope': '2D evaluation only; no manual masks, annotations, GS fitting or service',
              'lock': json.loads(LOCK.read_text()), 'inputs_manifest_sha256': sha256_file(args.inputs / 'manifest.json'),
              'indices': args.indices, 'resolution_wh': [width, height], 'style_resolution_wh': list(style.size),
              'content_prefix': args.content_prefix,
              'steps': args.steps, 'text_prompt': None, 'guidance_scale': 0, 'seed': 42,
              'initial_latent_adain': True, 'injection_layers': [7, 8, 9, 10, 11], 'records': records,
              'timings': timings, 'cpu_resources': resources, 'total_seconds': time.monotonic() - started,
              'scheduler': dict(scheduler.config), 'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(),
              'software': {k: importlib.metadata.version(k) for k in ('torch', 'diffusers', 'transformers')}}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'completed': True, 'images': len(records), 'seconds': report['total_seconds']}), flush=True)


if __name__ == '__main__':
    main()
