"""Local real appearance HTTP E2E using retained photo assets; no paid calls or DMD rerun."""
import argparse
import fcntl
import json
import shutil
import time
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.core.config import Settings
from backend.services.asset_manager import sha256_file
from scripts.lyra2_resources import limit_lyra2_cpu


def verify_tcp(settings, job_id):
    """Verify a retained completed result over a real loopback Uvicorn socket."""
    import hashlib
    import os
    import socket
    import subprocess
    import sys

    import httpx

    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    environment = {**os.environ, 'FLASHWORLD_DATA_ROOT': str(settings.data_root),
                   'FLASHWORLD_API_KEY': settings.api_key.get_secret_value(),
                   'WORLD_GENERATION_MODEL': 'lyra2_dmd',
                   'LYRA2_DATA_ROOT': str(settings.lyra_data_root), 'FLASHWORLD_MIN_FREE_BYTES': '0'}
    headers = {'X-API-Key': settings.api_key.get_secret_value()}
    verified = {}
    with (settings.data_root / 'tcp-server.log').open('wb') as log:
        process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'backend.app:create_app', '--factory',
                                    '--host', '127.0.0.1', '--port', str(port), '--workers', '1'],
                                   env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', trust_env=False, timeout=60) as client:
                deadline = time.monotonic()+30
                while True:
                    try:
                        if client.get('/api/health').status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError('Loopback API did not become ready')
                    time.sleep(.1)
                state = client.get('/api/jobs/'+job_id, headers=headers).json()
                assert state['status'] == 'completed'
                for name, url in state['assets'].items():
                    digest, size = hashlib.sha256(), 0
                    with client.stream('GET', url, headers=headers) as response:
                        assert response.status_code == 200
                        for block in response.iter_bytes():
                            digest.update(block)
                            size += len(block)
                    path = settings.jobs_dir / job_id / 'output' / url.split('/')[-1]
                    assert digest.hexdigest() == sha256_file(path) and size == path.stat().st_size
                    verified[name] = {'bytes': size, 'sha256': digest.hexdigest()}
                url = state['assets']['painting_colors']
                assert client.get(url).status_code == 401
                partial = client.get(url, headers={**headers, 'Range': 'bytes=0-4095'})
                assert partial.status_code == 206 and len(partial.content) == 4096
                assert client.get('/api/style/options', headers=headers).json()['gamma']['default'] == .75
            report = {'completed': True, 'transport': 'loopback TCP Uvicorn, one worker',
                      'job_id': job_id, 'assets': verified, 'unauthenticated_status': 401, 'range_status': 206}
            (settings.data_root / 'tcp-verification.json').write_text(json.dumps(report, indent=2)+'\n')
            return report
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--painting', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gamma', type=float, default=.75)
    args = parser.parse_args()
    limit_lyra2_cpu()
    if args.output.exists() or not args.output.resolve().is_relative_to(args.root.resolve() / 'assets'):
        parser.error('Use a fresh data-disk assets directory')
    with (args.root / 'api.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import subprocess
        if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
            raise RuntimeError('Coordinate other GPU compute first')
        args.output.mkdir(mode=0o700)
        settings = Settings(_env_file=None, api_key='isolated-research-test-key-not-a-deployment-secret',
                            data_root=args.output, lyra_data_root=args.root, world_generation_model='lyra2_dmd',
                            min_free_bytes=0, job_timeout_seconds=1800)
        app = create_app(settings)
        headers = {'X-API-Key': settings.api_key.get_secret_value()}
        source_id = uuid.uuid4().hex
        folder = settings.jobs_dir / source_id
        with TestClient(app) as client:
            for name in ['output/scene.ply', 'output/scene.spz', 'output/metadata.json', 'output/preview.mp4',
                         'lyra/generated/first_frame.mp4', 'lyra/scene_cameras.npz']:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(args.source / name, path)
            with app.state.manager.connect() as db:
                now = time.time()
                db.execute('INSERT INTO jobs(id,status,created,updated,request,result) VALUES(?,?,?,?,?,?)',
                           (source_id, 'completed', now, now,
                            json.dumps({'_model': 'lyra2_dmd', 'mode': 'single_image'}),
                            json.dumps({'assets': {'spz': 'scene.spz'}})))
            started = time.monotonic()
            with args.painting.open('rb') as painting:
                response = client.post(f'/api/jobs/{source_id}/stylize', headers=headers,
                                       files={'painting': ('painting.png', painting, 'image/png')},
                                       data={'gamma': args.gamma})
            assert response.status_code == 202, response.text
            job_id = response.json()['job_id']
            previous, stages = None, []
            while True:
                state = client.get('/api/jobs/'+job_id, headers=headers).json()
                if state['stage'] != previous:
                    previous = state['stage']
                    stages.append(previous)
                    print(json.dumps({'job': job_id, 'stage': previous}), flush=True)
                if state['status'] in {'completed', 'failed'}:
                    break
                time.sleep(.5)
            assert state['status'] == 'completed', state
            verified = {}
            for label, url in state['assets'].items():
                response = client.get(url, headers=headers)
                assert response.status_code == 200
                path = settings.jobs_dir / job_id / 'output' / url.split('/')[-1]
                import hashlib
                assert hashlib.sha256(response.content).hexdigest() == sha256_file(path)
                verified[label] = {'bytes': len(response.content), 'sha256': sha256_file(path)}
                assert client.get(url).status_code == 401
            url = state['assets']['painting_colors']
            assert client.get(url, headers={**headers, 'Range': 'bytes=0-4095'}).status_code == 206
            assert client.get(f'/api/assets/{job_id}/appearance.log', headers=headers).status_code == 404
            manifest = client.get(state['assets']['appearance_manifest'], headers=headers).json()
            assert manifest['gamma'] == args.gamma and manifest['gaussian_count']*4 == verified['painting_colors']['bytes']
            report = {'completed': True, 'job_id': job_id, 'source_fixture_id': source_id,
                      'gamma': args.gamma, 'seconds': time.monotonic()-started, 'stages': stages,
                      'assets': verified, 'manifest': manifest, 'paid_calls': 0, 'new_DMD_or_DA3': False}
            (args.output / 'verification.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps({'completed': True, 'job_id': job_id, 'seconds': report['seconds']}), flush=True)
        verify_tcp(settings, job_id)


if __name__ == '__main__':
    main()
