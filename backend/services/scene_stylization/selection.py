"""Select clear, separated key views from an existing video's camera indices."""
import numpy as np


def select_keyviews(records: list[dict], frame_count: int) -> dict:
    if len(records) < 16 or frame_count < 32:
        raise ValueError('Insufficient original-video candidates')
    if any(not 0 <= r['index'] < frame_count for r in records):
        raise ValueError('Candidate outside original video')
    video = np.array([r['video_sharpness'] for r in records])
    scene = np.array([r['scene_sharpness'] for r in records])
    if not np.isfinite(video).all() or not np.isfinite(scene).all():
        raise ValueError('Nonfinite clarity score')
    floors = [float(np.percentile(video, 25)), float(np.percentile(scene, 35))]
    train, held = [], []
    for record in records:
        record['eligible'] = bool(record['video_sharpness'] >= floors[0]
                                  and record['scene_sharpness'] >= floors[1]
                                  and record['reliable_fraction'] >= .05)
        record['score'] = float(np.sqrt(record['video_sharpness'] / max(float(np.median(video)), 1e-8)
                                       * record['scene_sharpness'] / max(float(np.median(scene)), 1e-8)))
    for number, indices in enumerate(np.array_split(np.arange(frame_count), 8)):
        candidates = [r for r in records if r['eligible'] and indices[0] <= r['index'] <= indices[-1]]
        candidates.sort(key=lambda x: (-x['score'], x['index']))
        if not candidates:
            continue
        chosen = candidates[0]['index']
        train.append(chosen)
        if number % 2 == 0:
            remaining = [r for r in candidates[1:] if abs(r['index'] - chosen) >= 8]
            if remaining:
                held.append(remaining[0]['index'])
    if len(train) < 4 or len(held) < 2:
        raise ValueError('Too few clear, separated training/held-out views; inspect the quality audit')
    return {'train_indices': sorted(train), 'held_out_indices': sorted(held),
            'video_sharpness_floor_p25': floors[0], 'scene_sharpness_floor_p35': floors[1],
            'policy': 'time bins; reject low clarity; no synthetic camera or forced low-quality fill',
            'records': records}


def densify_keyviews(selection: dict, maximum: int = 14) -> dict:
    train = list(selection['train_indices'])
    held = list(selection['held_out_indices'])
    while len(train) < maximum:
        remaining = [r for r in selection['records'] if r['eligible'] and r['index'] not in train + held
                     and min(abs(r['index'] - j) for j in train + held) >= 8]
        if not remaining:
            break
        best = max(remaining, key=lambda r: (min(abs(r['index'] - j) for j in train + held) * r['score'], -r['index']))
        train.append(best['index'])
    return {**selection, 'train_indices': sorted(train), 'held_out_indices': held,
            'policy': selection['policy'] + '; densified by clear-view temporal separation; holdouts unchanged'}


def accept_first_anchor(record: dict, video_floor: float) -> bool:
    values = [record['video_sharpness'], record['video_reblur_ratio'], record['reliable_fraction'], video_floor]
    return bool(np.isfinite(values).all() and record['video_sharpness'] >= .5 * video_floor
                and record['video_reblur_ratio'] >= 5 and record['reliable_fraction'] >= .05)
