"""Trusted worker bridge to serial, isolated StyleID/GS stages (no model imports)."""
import json
import os
import subprocess
from pathlib import Path

STAGES = ("keyframe_selection", "keyframe_stylization", "appearance_optimization", "appearance_export")


def run_appearance(payload, settings, report):
    project = Path(__file__).resolve().parents[3]
    job = Path(payload['output_dir']).parent.resolve()
    if job.parent != settings.jobs_dir or Path(payload['output_dir']) != job / 'output':
        raise ValueError('Unexpected appearance job directory')
    storage = settings.lyra_data_root or settings.data_root
    if not job.is_relative_to(storage):
        raise ValueError('Appearance assets must stay on the dedicated data root')
    spec = job / 'appearance-request.json'
    spec.write_text(json.dumps({**payload, "_model": "lyra2_dmd"}))
    spec.chmod(0o600)
    env = {**os.environ, 'LYRA2_STORAGE_ROOT': str(storage),
           'LYRA2_RUNTIME_ENV': str(settings.lyra_environment or storage / 'envs/lyra2'),
           'LYRA2_CPU_CORES': '1'}
    # Each child exits before the next stage, releasing models, CUDA and library threads.
    for stage in STAGES:
        report(stage)
        with (job / 'appearance.log').open('ab') as log:
            subprocess.run(['bash', str(project / 'scripts/appearance_api_job.sh'), str(spec), stage],
                           cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((job / 'appearance-result.json').read_text())
