"""Team handoff v1.1 reference-image algorithm, retained for reproducibility.

Source: handoff_backend/landscape_realistic/processing.py, received 2026-12-08.
Used only inside painting translation; /api/preprocess returns original bytes.
"""
import json
import zipfile
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pywt
from PIL import Image, ImageOps, UnidentifiedImageError


@dataclass(frozen=True)
class Config:
    max_side: int = 1024
    use_wavelet: bool = True
    use_edges: bool = True
    clahe: bool = False
    edge_aware: bool = False
    wavelet: str = 'db4'
    weights: tuple = (0.8, 0.5, 0.2)  # D3, D2, D1

    def __post_init__(self):
        if not 64 <= self.max_side <= 4096:
            raise ValueError('max_side must be between 64 and 4096')
        if len(self.weights) != 3 or any(not 0 <= x <= 1 for x in self.weights):
            raise ValueError('weights must contain three numbers in [0, 1]')
        pywt.Wavelet(self.wavelet)
        if self.edge_aware and not self.use_wavelet:
            raise ValueError('edge_aware requires use_wavelet')


def decode(data: bytes, max_side: int):
    if len(data) > 20 * 1024 * 1024:
        raise ValueError('Input exceeds 20 MiB')
    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > 25_000_000:
                raise ValueError('Input exceeds 25 megapixels')
            im = ImageOps.exif_transpose(source)
            rgba = im.convert('RGBA')
            white = Image.new('RGBA', rgba.size, 'white')
            white.alpha_composite(rgba)
            rgb = np.array(white.convert('RGB'))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or unsupported image') from exc
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        rgb = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return rgb, (w, h)


def png(image):
    stream = BytesIO()
    Image.fromarray(image).save(stream, format='PNG')
    return stream.getvalue()


def multiscale_edges(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = max(gray.shape) / 1024
    fused = np.zeros(gray.shape, np.float32)
    maps = {}
    for name, sigma, weight, thresholds in zip(
        ('fine', 'medium', 'coarse'), (1, 2.5, 5), (.15, .35, .5), ((40, 100), (25, 60), (12, 30))
    ):
        blurred = cv2.GaussianBlur(gray, (0, 0), max(.5, sigma * scale))
        edge = cv2.Canny(blurred, *thresholds, L2gradient=True)
        maps[f'edge_{name}'] = edge
        fused += weight * cv2.dilate(edge, np.ones((3, 3), np.uint8))
    return np.rint(fused).astype(np.uint8), maps


def wavelet_structure(rgb, config, edge=None):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    wavelet = pywt.Wavelet(config.wavelet)
    level = min(3, pywt.dwtn_max_level(luminance.shape, wavelet))
    coeffs = pywt.wavedec2(luminance, wavelet, level=level, mode='symmetric')
    rebuilt = [coeffs[0]]
    # For small images retain the actual scale identity: level 2 uses D2,D1.
    weights = config.weights[3 - level:]
    for detail, weight in zip(coeffs[1:], weights):
        gain = weight
        if edge is not None:
            mask = cv2.GaussianBlur(edge.astype(np.float32) / 255, (0, 0), 2)
            mask = cv2.resize(mask, (detail[0].shape[1], detail[0].shape[0]), interpolation=cv2.INTER_AREA)
            gain = weight + (1 - weight) * mask
        rebuilt.append(tuple(c * gain for c in detail))
    reconstructed = pywt.waverec2(rebuilt, wavelet, mode='symmetric')[:rgb.shape[0], :rgb.shape[1]]
    residual = luminance - reconstructed
    lab[:, :, 0] = np.clip(np.rint(reconstructed), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), residual, level


def build_prompt(names):
    descriptions = {
        'original': 'original painting: semantic content, viewpoint and composition',
        'structure': 'wavelet reconstruction: large-scale brightness and terrain structure',
        'edge_fused': 'white-on-black edge confidence: geometric boundaries only',
    }
    refs = '\n'.join(f'{i}. {descriptions[n]}' for i, n in enumerate(names, 1))
    return ('Convert the first image into one photorealistic natural landscape.\nReferences in order:\n'
            + refs + '\nPreserve mountain silhouettes, river paths, object positions, foreground, middle-ground, '
            'background, viewpoint and aspect ratio. Replace ink, brushwork and paper texture with natural '
            'rock, foliage, water and coherent lighting. Interpret blank space contextually as mist, sky or water. '
            'Additional references are structural guidance only. Do not render edge lines, panels, text or a collage. '
            'Output a single realistic scene suitable for subsequent 3D reconstruction.')


def process(data: bytes, config=Config()):
    """Reproduce the original handoff algorithm without model inference."""
    start = perf_counter()
    original, input_size = decode(data, config.max_side)
    return process_rgb(original, config, input_size, len(data), start)


def process_rgb(original: np.ndarray, config: Config, input_size: tuple[int, int],
                input_bytes: int, start: float, *, sr_applied: bool = False):
    """Derive all references from the same RGB pixels, retaining source metadata."""
    images = {'original': original}
    working = original.copy()
    if config.clahe:
        lab = cv2.cvtColor(working, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        working = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        images['enhanced'] = working
        images['original'] = working
        images['before_clahe'] = original
    names = ['original']
    edge = None
    if config.use_edges or config.edge_aware:
        edge, maps = multiscale_edges(working)
        images.update(maps)
        images['edge_fused'] = edge
    level = None
    residual = None
    if config.use_wavelet:
        structure, residual, level = wavelet_structure(working, config, edge if config.edge_aware else None)
        images['structure'] = structure
        # Fixed display gain. Exact signed luminance residual is exported separately.
        images['texture_residual'] = np.clip(128 + 4 * residual, 0, 255).astype(np.uint8)
        names.append('structure')
    if config.use_edges:
        names.append('edge_fused')
    metadata = {'config': asdict(config), 'input_size': input_size,
                'output_size': (working.shape[1], working.shape[0]), 'wavelet_level': level,
                'reference_order': names, 'input_bytes': input_bytes,
                'super_resolution': 'RealESRGAN_x2plus' if sr_applied else None,
                'processing_seconds': perf_counter() - start,
                'residual_luminance_rms': float(np.sqrt(np.mean(residual ** 2))) if residual is not None else None}
    files = {name + '.png': png(im) for name, im in images.items()}
    metadata['reference_png_bytes'] = sum(len(files[n + '.png']) for n in names)
    files['prompt.txt'] = build_prompt(names).encode('utf-8')
    files['metadata.json'] = json.dumps(metadata, ensure_ascii=False, indent=2).encode('utf-8')
    if residual is not None:
        stream = BytesIO()
        np.save(stream, residual, allow_pickle=False)
        files['texture_residual.npy'] = stream.getvalue()
    # Labeled comparison sheet with consistent aspect ratio, no image stretching.
    panels = []
    for name in ['original', 'structure', 'edge_fused', 'texture_residual']:
        if name not in images:
            continue
        im = Image.fromarray(images[name]).convert('RGB')
        im.thumbnail((400, 300))
        panel = Image.new('RGB', (420, 340), '#eeeeee')
        panel.paste(im, ((420-im.width)//2, 30+(300-im.height)//2))
        from PIL import ImageDraw
        ImageDraw.Draw(panel).text((10, 8), name, fill='black')
        panels.append(panel)
    sheet = Image.new('RGB', (420 * len(panels), 340), 'white')
    for i, panel in enumerate(panels):
        sheet.paste(panel, (420*i, 0))
    files['comparison.png'] = png(np.array(sheet))
    return files, metadata


def save(files, output):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (path / name).write_bytes(data)


def archive(files):
    stream = BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return stream.getvalue()
