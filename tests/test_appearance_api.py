"""Appearance route/queue/security contracts; no model inference in CPU tests."""
import json
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.services.job_manager import JobManager, QueueFullError
from tests.test_api import HEADERS, image_bytes, make_app, make_settings


def seed_source(manager, mode='single_image', expired=0):
    job_id = uuid.uuid4().hex
    root = manager.settings.jobs_dir / job_id
    for name in ('output/scene.ply', 'output/scene.spz', 'output/metadata.json',
                 'lyra/generated/first_frame.mp4', 'lyra/scene_cameras.npz'):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'protocol fixture, not a real scene')
    (root / 'output/metadata.json').write_text(json.dumps({'parameters': {'resolution': [81, 480, 704]}}))
    with manager.connect() as db:
        db.execute('INSERT INTO jobs(id,status,created,updated,request,result,expired) VALUES(?,?,?,?,?,?,?)',
                   (job_id, 'completed', time.time(), time.time(),
                    json.dumps({'_model': 'lyra2_dmd', 'mode': mode}), json.dumps({'assets': {}}), expired))
    return job_id


def test_style_options_auth_and_form_limits(tmp_path):
    with TestClient(make_app(make_settings(tmp_path, world_generation_model='lyra2_dmd'))) as client:
        assert client.get('/api/style/options').status_code == 401
        options = client.get('/api/style/options', headers=HEADERS).json()
        assert options['gamma']['default'] == .75 and options['enabled']
        path = '/api/jobs/' + 'a'*32 + '/stylize'
        assert client.post(path, content=b'invalid multipart').status_code == 401
        files = {'painting': ('x.png', image_bytes(), 'image/png')}
        for gamma in ['nan', 'inf', '.1', '1']:
            assert client.post(path, files=files, data={'gamma': gamma}, headers=HEADERS).status_code == 422
        assert client.post(path, files=files, data={'output_dir': '/tmp'}, headers=HEADERS).status_code == 422
        assert client.post(path, files=files, headers=HEADERS).status_code == 409


def idle_manager(tmp_path):
    manager = JobManager(make_settings(tmp_path, world_generation_model='lyra2_dmd'))
    manager.start()
    manager.stop()
    manager.stop_event.clear()
    manager.thread = SimpleNamespace(is_alive=lambda: True)
    return manager


def test_snapshot_persists_gamma_and_survives_source_deletion(tmp_path):
    import shutil

    manager = idle_manager(tmp_path)
    source = seed_source(manager)
    painting = tmp_path / 'reference.png'
    painting.write_bytes(image_bytes())
    derived = manager.submit_appearance(source, painting, painting, .6)
    row = manager.get(derived)
    payload = json.loads(row['request'])
    assert row['status'] == 'queued' and payload['gamma'] == .6 and payload['mode'] == 'appearance'
    assert payload['source_job_id'] == source and payload['_model'] == 'lyra2_dmd'
    shutil.rmtree(manager.settings.jobs_dir / source)
    assert (manager.settings.jobs_dir / derived / 'lyra/generated/first_frame.mp4').is_file()
    assert (manager.settings.jobs_dir / derived / 'painting.png').read_bytes() == image_bytes()
    with pytest.raises(QueueFullError):
        manager.settings.queue_capacity = 1
        manager.submit_appearance(seed_source(manager), painting, painting, .75)


@pytest.mark.parametrize('mode,expired', [('multiview', 0), ('appearance', 0), ('single_image', 1)])
def test_reject_ineligible_photo_source(tmp_path, mode, expired):
    manager = idle_manager(tmp_path)
    source = seed_source(manager, mode, expired)
    with pytest.raises(ValueError, match='retained completed'):
        manager.submit_appearance(source, tmp_path / 'unused', tmp_path / 'unused', .75)


def test_reject_symlink_source(tmp_path):
    manager = idle_manager(tmp_path)
    source = seed_source(manager)
    path = manager.settings.jobs_dir / source / 'output/scene.ply'
    path.unlink()
    path.symlink_to(tmp_path / 'arbitrary')
    with pytest.raises(ValueError, match='unavailable'):
        manager.submit_appearance(source, tmp_path / 'unused', tmp_path / 'unused', .75)


def test_appearance_status_and_color_asset_contract(tmp_path):
    app = make_app(make_settings(tmp_path))
    with TestClient(app) as client:
        manager = app.state.manager
        job_id = seed_source(manager)
        output = manager.settings.jobs_dir / job_id / 'output'
        (output / 'painting-colors.bin').write_bytes(bytes(range(256))*20)
        manager.update(job_id, request=json.dumps({'mode': 'appearance', '_model': 'lyra2_dmd',
                       'source_job_id': 'b'*32, 'gamma': .65}),
                       result=json.dumps({'assets': {'painting_colors': 'painting-colors.bin'}}))
        result = client.get('/api/jobs/'+job_id, headers=HEADERS).json()
        assert result['mode'] == 'appearance' and result['gamma'] == .65
        assert result['source_job_id'] == 'b'*32
        assert 'output_dir' not in result
        url = result['assets']['painting_colors']
        assert client.get(url).status_code == 401
        data = client.get(url, headers={**HEADERS, 'Range': 'bytes=0-15'})
        assert data.status_code == 206 and data.content == bytes(range(16))
        assert client.get('/api/assets/'+job_id+'/scene.ply', headers=HEADERS).status_code == 404


def test_reject_unsupported_source_resolution(tmp_path):
    manager = idle_manager(tmp_path)
    source = seed_source(manager)
    (manager.settings.jobs_dir / source / 'output/metadata.json').write_text(
        json.dumps({'parameters': {'resolution': [81, 480, 832]}}))
    with pytest.raises(ValueError, match='704x480 or 512x512'):
        manager.submit_appearance(source, tmp_path / 'unused', tmp_path / 'unused', .75)
