"""Fetch fixed StyleID source and SD1.5 components through the explicit download proxy."""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from backend.services.asset_manager import sha256_file
from scripts.download_keyview_models import fetch, proxy_session
from scripts.download_lyra2_models import check_storage
from scripts.lyra2_resources import limit_lyra2_cpu

LOCK = Path(__file__).resolve().parents[1] / 'configs/styleid-lock.json'
SOURCE = LOCK.parents[1] / 'third_party/lyra-deps/StyleID'


def main():
    resources = limit_lyra2_cpu()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    check_storage(root, 8 * 1024**3)
    model_root = root / 'models/styleid'
    model_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = json.loads(LOCK.read_text())
    proxy = os.environ.get('LYRA2_DOWNLOAD_PROXY', '')
    selections = []
    with proxy_session(proxy) as session:
        source = lock['upstream']
        selections.extend(('source', name, SOURCE / name,
                           f"https://raw.githubusercontent.com/{source['repo']}/{source['revision']}/{name}",
                           source['file_checksums'][name]) for name in source['files'])
        model = lock['model']
        response = session.get(f"https://huggingface.co/api/models/{model['repo']}/revision/{model['revision']}",
                               params={'blobs': 'true'}, timeout=(20, 60))
        response.raise_for_status()
        info = response.json()
        if info['sha'] != model['revision']:
            raise ValueError('Unexpected model revision')
        (model_root / 'metadata.json').write_text(json.dumps(info, indent=2) + '\n')
        files = {x['rfilename']: x for x in info['siblings']}
        selections.extend(('model', name, model_root / name,
                           f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{name}", files[name])
                          for name in model['files'])
    print(json.dumps({'files': len(selections), 'bytes': sum(x[4]['size'] for x in selections)}), flush=True)
    manifest = {'completed': False, 'lock_sha256': sha256_file(LOCK), 'resources': resources, 'files': []}

    def transfer(item):
        kind, name, destination, url, metadata = item
        with proxy_session(proxy) as session:
            fetch(session, url, destination, metadata)
        print('Verified', kind, name, flush=True)
        return {'kind': kind, 'path': name, 'bytes': metadata['size'], 'sha256': sha256_file(destination)}

    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(transfer, item) for item in selections]):
            manifest['files'].append(future.result())
            (model_root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    manifest['completed'] = True
    (model_root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('StyleID pinned downloads verified', flush=True)


if __name__ == '__main__':
    main()
