"""Download pinned 2D key-view models only through an explicitly configured proxy."""
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests

from backend.services.asset_manager import sha256_file
from scripts.download_lyra2_models import check_storage
from scripts.lyra2_resources import limit_lyra2_cpu

LOCK = Path(__file__).resolve().parents[1] / 'configs/keyview-model-lock.json'


def proxy_session(proxy: str) -> requests.Session:
    if not proxy or urlparse(proxy).scheme not in {'http', 'https', 'socks5', 'socks5h'}:
        raise ValueError('Set LYRA2_DOWNLOAD_PROXY explicitly; default proxies are never used')
    session = requests.Session()
    session.trust_env = False
    session.proxies = {'http': proxy, 'https': proxy}
    return session


def verified_file(path: Path, metadata: dict) -> bool:
    if not path.is_file() or path.stat().st_size != metadata['size']:
        return False
    lfs = metadata.get('lfs')
    if lfs:
        return sha256_file(path) == lfs['sha256']
    content = path.read_bytes()
    return hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest() == metadata['blobId']


def fetch(session, url: str, destination: Path, metadata: dict):
    if verified_file(destination, metadata):
        return
    if destination.exists():
        raise ValueError('Existing model file failed its pinned checksum; preserve and inspect it')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.partial')
    aria = os.environ.get('LYRA2_ARIA2')
    if aria and metadata.get('lfs') and metadata['size'] >= 64 * 1024**2:
        tool_env = {key: value for key, value in os.environ.items()
                    if key.lower() not in {'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'}}
        tool_env.update(http_proxy=session.proxies['http'], https_proxy=session.proxies['https'],
                        HTTP_PROXY=session.proxies['http'], HTTPS_PROXY=session.proxies['https'],
                        no_proxy='', NO_PROXY='')
        tool_env['LD_LIBRARY_PATH'] = str(Path(aria).resolve().parents[1] / 'lib')
        command = [aria, '--no-conf=true', '--continue=true', '--file-allocation=none',
                   '--auto-file-renaming=false', '--allow-overwrite=true', '--enable-rpc=false',
                   '--max-connection-per-server=8', '--split=8', '--min-split-size=16M',
                   '--check-integrity=true', f"--checksum=sha-256={metadata['lfs']['sha256']}",
                   '--max-tries=5', '--retry-wait=2', '--timeout=60', '--connect-timeout=20',
                   '--summary-interval=15', '--auto-save-interval=5', '--console-log-level=warn',
                   '--download-result=hide', '--dir', str(destination.parent), '--out', temporary.name, url]
        subprocess.run(command, env=tool_env, check=True)
        if not verified_file(temporary, metadata):
            raise ValueError('Segmented download failed its pinned checksum')
        temporary.replace(destination)
        return
    offset = temporary.stat().st_size if temporary.exists() else 0
    if offset == metadata['size'] and verified_file(temporary, metadata):
        temporary.replace(destination)
        return
    if offset > metadata['size']:
        raise ValueError('Partial file exceeds the pinned size')
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    # Redirects use the same explicit session proxies; no ambient credentials/proxies.
    with session.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
        response.raise_for_status()
        if offset and response.status_code == 206:
            prefix = f'bytes {offset}-'
            if not response.headers.get('Content-Range', '').startswith(prefix):
                raise ValueError('Unexpected partial-download range')
        elif response.status_code == 200:
            offset = 0
        else:
            raise ValueError('Unexpected model download status')
        with temporary.open('ab' if offset else 'wb') as stream:
            for block in response.iter_content(1024**2):
                stream.write(block)
    if not verified_file(temporary, metadata):
        raise ValueError('Downloaded model failed fixed revision size/checksum validation')
    temporary.replace(destination)


def main():
    resources = limit_lyra2_cpu()
    storage = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    check_storage(storage, 18 * 1024**3)
    session = proxy_session(os.environ.get('LYRA2_DOWNLOAD_PROXY', ''))
    root = storage / 'models/keyview_stylization'
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = json.loads(LOCK.read_text())
    selections = []
    for alias, model in lock['models'].items():
        url = f"https://huggingface.co/api/models/{model['repo']}/revision/{model['revision']}"
        response = session.get(url, params={'blobs': 'true'}, timeout=(20, 60))
        response.raise_for_status()
        info = response.json()
        if info['sha'] != model['revision']:
            raise ValueError('Model server returned an unexpected revision')
        (root / f'{alias}-metadata.json').write_text(json.dumps(info, indent=2) + '\n')
        siblings = {item['rfilename']: item for item in info['siblings']}
        for name in model['files']:
            if name not in siblings:
                raise ValueError('A pinned model component is missing: ' + name)
            metadata = siblings[name]
            selections.append((alias, model, name, metadata))
    total = sum(item[3]['size'] for item in selections)
    print(json.dumps({'event': 'fixed_download_plan', 'files': len(selections), 'bytes': total,
                      'proxy_policy': 'explicit configured proxy only; trust_env false'}, indent=2), flush=True)
    manifest = {'model_lock_sha256': sha256_file(LOCK), 'cpu_resources': resources,
                'files': [], 'completed': False, 'proxy_policy': 'explicit only; no ambient fallback'}
    def transfer(item):
        alias, model, name, metadata = item
        print('Downloading/verifying', alias, name, metadata['size'], flush=True)
        destination = root / alias / name
        url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{name}"
        with proxy_session(os.environ['LYRA2_DOWNLOAD_PROXY']) as worker_session:
            fetch(worker_session, url, destination, metadata)
        return {'alias': alias, 'path': name, 'bytes': destination.stat().st_size,
                'sha256': sha256_file(destination), 'repo': model['repo'], 'revision': model['revision']}

    # Independent files only; descendants inherit the same single-CPU affinity.
    # A single thread writes the manifest. This is not parallel model inference.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(transfer, item) for item in selections]
        for future in as_completed(futures):
            manifest['files'].append(future.result())
            (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    manifest['completed'] = True
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Pinned key-view model download and checksums complete', flush=True)


if __name__ == '__main__':
    main()
