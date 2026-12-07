"""Sequential, resumable video generation for the frozen T2V V2 manifest.

This generates videos only. It does not score them or measure formal latency/FLOPs.
Do not use for a full run until the cloud smoke test and evaluator are validated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

GROUPS = ('consistent_attribute_binding', 'dynamic_attribute_binding', 'spatial_relationships',
          'motion_binding', 'action_binding', 'object_interactions', 'numeracy')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--model', required=True, help='local model path')
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--mode', choices=('promptguard', 'topk', 'dense'), default='promptguard')
    ap.add_argument('--seed', type=int, default=43)
    ap.add_argument('--delta', type=float, help='override the generator default for PromptGuard')
    ap.add_argument('--limit', type=int, help='small test only; omit for full manifest')
    ap.add_argument('--generator-script', type=Path, default=Path(__file__).with_name('generate.py'))
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        ap.error('--limit must be positive')
    if args.delta is not None and (args.mode != 'promptguard' or not 0 <= args.delta <= 1):
        ap.error('--delta requires PromptGuard mode and a value in [0, 1]')
    raw = args.manifest.read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    keys = [(r.get('group'), r.get('prompt_id')) for r in rows]
    expected = {(g, f'{i:04d}') for g in GROUPS for i in range(1, 201)}
    if len(rows) != 1400 or len(set(keys)) != 1400 or set(keys) != expected:
        raise SystemExit('Expected complete V2 manifest: 200 distinct IDs in each of seven groups')
    for r in rows:
        if r.get('benchmark') != 't2v_compbench' or not isinstance(r.get('prompt'), str) or not r['prompt'].strip():
            raise SystemExit('Invalid benchmark or prompt')
        if not isinstance(r.get('metadata', {}).get('_prompt_file'), dict):
            raise SystemExit('Missing V2 prompt-file provenance')
    script = args.generator_script.resolve()
    model = str(Path(args.model).resolve())
    if not Path(model).is_dir() or not script.is_file():
        raise SystemExit('Model directory or generator script missing')
    selected = rows[:args.limit] if args.limit else rows
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = {'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'generator_sha256': digest(script),
              'model': model, 'seed': args.seed, 'steps': 50, 'frames': 49, 'guidance': 6.0,
              'mode': args.mode, 'limit': args.limit}
    generation_args = ['--mode', args.mode, '--steps', '50', '--frames', '49',
                       '--seed', str(args.seed), '--guidance', '6.0']
    if args.delta is not None:
        config['delta'] = args.delta
        generation_args.extend(['--delta', str(args.delta)])
    config_file = root / 'run_config.json'
    if config_file.exists():
        if json.loads(config_file.read_text(encoding='utf-8')) != config:
            raise SystemExit('Existing run configuration differs; choose a new output directory')
    else:
        atomic_json(config_file, config)
    lock = root / '.runner.lock'
    try:
        lock.mkdir()
    except FileExistsError:
        raise SystemExit('Runner lock exists; check for an active run before removing it manually')
    try:
        for number, row in enumerate(selected, 1):
            group, prompt_id = row['group'], row['prompt_id']
            if group not in GROUPS or not re.fullmatch(r'\d{4}', prompt_id):
                raise SystemExit('Unsafe output name')
            directory = root / group
            directory.mkdir(exist_ok=True)
            video = directory / f'{prompt_id}.mp4'
            sidecar = video.with_suffix('.json')
            marker = directory / f'{prompt_id}.complete.json'
            log = directory / f'{prompt_id}.log'
            if marker.exists():
                saved = json.loads(marker.read_text(encoding='utf-8'))
                if not video.is_file() or not sidecar.is_file() or saved.get('video_sha256') != digest(video) or saved.get('json_sha256') != digest(sidecar):
                    raise SystemExit(f'Completed output checksum mismatch: {group}/{prompt_id}')
                print(f'[{number}/{len(selected)}] verified {group}/{prompt_id}', flush=True)
                continue
            if video.exists() or sidecar.exists() or log.exists():
                raise SystemExit(f'Unfinished output exists for {group}/{prompt_id}; inspect and preserve it before retry')
            cmd = [sys.executable, str(script), '--model', model, '--prompt', row['prompt'],
                   *generation_args, '--output', str(video)]
            print(f'[{number}/{len(selected)}] generating {group}/{prompt_id}', flush=True)
            with log.open('w', encoding='utf-8') as f:
                result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
            if result.returncode or not video.is_file() or not video.stat().st_size or not sidecar.is_file():
                raise SystemExit(f'Generation failed for {group}/{prompt_id}; exit={result.returncode}; see {log}')
            report = json.loads(sidecar.read_text(encoding='utf-8'))
            if (
                report.get('finite') is not True
                or report.get('seed') != args.seed
                or report.get('frames') != 49
                or (args.delta is not None and report.get('config', {}).get('delta') != args.delta)
            ):
                raise SystemExit(f'Invalid sidecar for {group}/{prompt_id}; inspect {sidecar}')
            atomic_json(marker, {'group': group, 'prompt_id': prompt_id, 'video_sha256': digest(video),
                                 'json_sha256': digest(sidecar), 'exit_code': result.returncode})
        atomic_json(root / 'generation_complete.json', {'count': len(selected), 'config': config})
        return 0
    finally:
        lock.rmdir()


if __name__ == '__main__':
    raise SystemExit(main())
