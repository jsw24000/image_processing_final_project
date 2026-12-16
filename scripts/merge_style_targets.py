"""Reuse verified StyleID frames when extending an original-video key-view set."""
import argparse
import json
import os
import shutil
from pathlib import Path

from backend.services.asset_manager import sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-inputs', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--base-targets', type=Path, required=True)
    p.add_argument('--extra-targets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve() / 'assets/lyra2_validation'
    if not args.output.resolve().is_relative_to(root):
        p.error('Use the data-disk evaluation root')
    base = json.loads((args.base_targets / 'report.json').read_text())
    extra = json.loads((args.extra_targets / 'report.json').read_text())
    inputs = json.loads((args.inputs / 'manifest.json').read_text())
    for key in ('lock', 'resolution_wh', 'style_resolution_wh', 'steps', 'text_prompt',
                'guidance_scale', 'seed', 'initial_latent_adain', 'injection_layers', 'content_prefix', 'software'):
        if base[key] != extra[key]:
            raise ValueError('Reused StyleID configuration mismatch: ' + key)
    if sha256_file(args.base_inputs / 'style.png') != sha256_file(args.inputs / 'style.png'):
        raise ValueError('Reused targets have a different style reference')
    records, origins = [], []
    for directory, prepared, report in ((args.base_targets, args.base_inputs, base),
                                         (args.extra_targets, args.inputs, extra)):
        if not report['completed'] or report['inputs_manifest_sha256'] != sha256_file(prepared / 'manifest.json'):
            raise ValueError('Incomplete targets or modified parent inputs')
        for record in report['records']:
            index = record['camera_index']
            name = f'balanced/view-{index:03d}.png'
            if record['file'] != name or record['gamma'] != .75 or record['profile'] != 'balanced':
                raise ValueError('Reuse only the default balanced profile')
            if sha256_file(directory / name) != record['sha256']:
                raise ValueError('Reused target changed')
            image = f'video-{index:03d}.png'
            if sha256_file(prepared / image) != sha256_file(args.inputs / image):
                raise ValueError('Reused content frame differs from the new frame')
            records.append(record)
        origins.append({'report_sha256': sha256_file(directory / 'report.json'), 'directory': str(directory)})
    if sorted(r['camera_index'] for r in records) != sorted(inputs['indices']):
        raise ValueError('Reused target union does not match the extended selection')
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.output / 'balanced').mkdir()
    for directory, report in ((args.base_targets, base), (args.extra_targets, extra)):
        for record in report['records']:
            shutil.copyfile(directory / record['file'], args.output / record['file'])
    report = {**base, 'indices': sorted(inputs['indices']), 'records': records,
              'inputs_manifest_sha256': sha256_file(args.inputs / 'manifest.json'),
              'reused_parent_reports': origins, 'total_seconds': None,
              'timings': {'scope': 'verified reuse of parent generations; see each parent report'}}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.output / 'records.json').write_text(json.dumps(records, indent=2)+'\n')
    print(json.dumps({'completed': True, 'reused_and_new_targets': len(records)}))


if __name__ == '__main__':
    main()
