"""Real Gaussian renders for offline appearance experiments."""
import json
import subprocess
from pathlib import Path

import numpy as np

from backend.services.asset_manager import sha256_file


def export_evidence(render, original, palette, optimized, output: Path,
                    frame_count: int, camera_count: int, held_out: list[int]) -> dict:
    import cv2
    import torch
    from PIL import Image, ImageDraw, ImageFont

    from scripts.compose_lyra2_evidence import sheet

    indices = np.linspace(0, camera_count - 1, frame_count).round().astype(int).tolist()
    font = ImageFont.truetype('DejaVuSans.ttf', 18)
    labels = ['Photorealistic GS', 'RGB statistics control', 'Optimized GS colors']
    colors = [original, palette, optimized]
    with torch.no_grad():
        example, _ = render(original, 0, native=True)
    height, width = example.shape[1:3]
    processes, paths, commands = [], [], []
    sizes = [(width * 3, height + 32), (width, height)]
    try:
        for name, (w, h) in zip(('comparison.mp4', 'painting.mp4'), sizes, strict=True):
            path = output / name
            command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                       '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '8',
                       '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast',
                       '-crf', '20', '-threads', '1', '-pix_fmt', 'yuv420p', str(path)]
            processes.append(subprocess.Popen(command, stdin=subprocess.PIPE))
            paths.append(path)
            commands.append(command)
        selected = {indices[i] for i in np.linspace(0, len(indices) - 1, 5).round().astype(int)}
        captures = {name: [] for name in labels}
        invariance = {'max_alpha_difference': 0., 'max_expected_depth_difference': 0.}
        for index in indices:
            images = []
            reference_alpha, reference_depth = None, None
            for label, values in zip(labels, colors, strict=True):
                with torch.no_grad():
                    image, alpha = render(values, index, native=True, depth=True)
                if reference_alpha is None:
                    reference_alpha, reference_depth = alpha.clone(), image[..., 3].clone()
                else:
                    invariance['max_alpha_difference'] = max(invariance['max_alpha_difference'],
                        float((alpha - reference_alpha).abs().max()))
                    invariance['max_expected_depth_difference'] = max(invariance['max_expected_depth_difference'],
                        float((image[..., 3] - reference_depth).abs().max()))
                pixels = image[0, ..., :3].clamp(0, 1).mul(255).round().byte().cpu().numpy()
                frame = Image.fromarray(pixels)
                images.append(frame)
                if index in selected:
                    captures[label].append(frame)
                    short = {'Photorealistic GS': 'photo', 'RGB statistics control': 'palette',
                             'Optimized GS colors': 'optimized'}[label]
                    frame.save(output / f'{short}-view-{index:03d}.png')
            comparison = Image.new('RGB', sizes[0], 'white')
            draw = ImageDraw.Draw(comparison)
            for column, (label, frame) in enumerate(zip(labels, images, strict=True)):
                draw.text((column * width + 8, 5), label, font=font, fill='black')
                comparison.paste(frame, (column * width, 32))
            processes[0].stdin.write(np.asarray(comparison).tobytes())
            processes[1].stdin.write(np.asarray(images[-1]).tobytes())
        for process in processes:
            process.stdin.close()
            if process.wait(timeout=120) != 0:
                raise RuntimeError('Actual GS preview encoding failed')
        processes.clear()
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    sheet([(label, images) for label, images in captures.items()],
          [f'camera {i}' for i in indices if i in selected], output / 'comparison.png')
    held_out_rows = []
    for label, values in zip(labels, colors, strict=True):
        images = []
        for index in held_out[:4]:
            with torch.no_grad():
                image, _ = render(values, index, native=True)
            images.append(Image.fromarray(image[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()))
        held_out_rows.append((label, images))
    sheet(held_out_rows, [f'held-out {i}' for i in held_out[:4]], output / 'held-out.png')
    videos = {}
    cv2.setNumThreads(1)
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        count = 0
        try:
            while True:
                ok, _ = capture.read()
                if not ok:
                    break
                count += 1
        finally:
            capture.release()
        if count != frame_count:
            raise ValueError('Decoded preview frame count mismatch')
        videos[path.name] = {'frames': count, 'fps': 8, 'bytes': path.stat().st_size,
                             'sha256': sha256_file(path)}
    if invariance['max_alpha_difference'] != 0 or invariance['max_expected_depth_difference'] != 0:
        raise ValueError('Appearance optimization changed rendered alpha or expected depth')
    (output / 'encoding-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    return {'videos': videos, 'camera_indices': indices, 'invariance': invariance,
            'source': 'colors reloaded from final exported PLY; byte-identical frozen geometry; no 2D style targets',
            'background': 'white', 'native_resolution_hw': [height, width]}
