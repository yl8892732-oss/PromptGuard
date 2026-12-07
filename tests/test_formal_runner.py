import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ('mode', 'seed', 'delta'),
    [('promptguard', 43, None), ('promptguard', 47, 0.10), ('dense', 44, None)],
)
def test_t2v_runner_resumes_and_detects_modified_output(tmp_path, mode, seed, delta):
    root = Path(__file__).resolve().parents[1]
    script = root / 'scripts' / 'run_t2v_v2.py'
    groups = ('consistent_attribute_binding', 'dynamic_attribute_binding', 'spatial_relationships',
              'motion_binding', 'action_binding', 'object_interactions', 'numeracy')
    manifest = tmp_path / 'manifest.jsonl'
    rows = [dict(benchmark='t2v_compbench', group=g, prompt_id=f'{i:04d}', prompt='sample',
                 metadata={'_prompt_file': {'index': i - 1}})
            for g in groups for i in range(1, 201)]
    manifest.write_text(''.join(json.dumps(x) + '\n' for x in rows), encoding='utf-8')
    fake = tmp_path / 'fake.py'
    fake.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
        "p = Path(args['--output'])\n"
        "p.write_bytes(b'video')\n"
        "report = dict(finite=True, seed=int(args['--seed']), frames=int(args['--frames']), "
        "mode=args['--mode'], config={'delta': float(args.get('--delta', '0.05'))})\n"
        "p.with_suffix('.json').write_text(json.dumps(report), encoding='utf-8')\n",
        encoding='utf-8',
    )
    model = tmp_path / 'model'
    model.mkdir()
    output = tmp_path / 'output'
    cmd = [sys.executable, str(script), '--manifest', str(manifest), '--model', str(model),
           '--output-dir', str(output), '--generator-script', str(fake), '--limit', '1']
    if (mode, seed) != ('promptguard', 43):
        cmd.extend(['--mode', mode, '--seed', str(seed)])
    if delta is not None:
        cmd.extend(['--delta', str(delta)])
    first = subprocess.run(cmd, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    sidecar = json.loads((output / groups[0] / '0001.json').read_text(encoding='utf-8'))
    assert sidecar['mode'] == mode
    assert sidecar['seed'] == seed
    assert sidecar['config']['delta'] == (0.05 if delta is None else delta)
    second = subprocess.run(cmd, capture_output=True, text=True)
    assert second.returncode == 0 and 'verified' in second.stdout
    (output / groups[0] / '0001.mp4').write_bytes(b'changed')
    third = subprocess.run(cmd, capture_output=True, text=True)
    assert third.returncode != 0 and 'checksum mismatch' in third.stderr
