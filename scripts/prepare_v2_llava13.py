"""Create isolated V2 evaluator copies configured for the Vicuna-13B chat template.

This does not install dependencies or run evaluation. Original files remain untouched.
"""
import argparse
import hashlib
import json
from pathlib import Path

NAMES = ('compbench_eval_consistent_attr.py', 'compbench_eval_dynamic_attr.py',
         'compbench_eval_action_binding.py', 'compbench_eval_interaction.py')
OLD = 'conv_mode = "chatml_direct"'
NEW = 'conv_mode = "llava_v1"'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-eval-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    source, output = args.source_eval_dir.resolve(), args.output_dir.resolve()
    if source == output or output.exists():
        raise SystemExit('Output must be a new directory distinct from source')
    prepared = []
    for name in NAMES:
        raw = (source / name).read_bytes()
        text = raw.decode('utf-8')
        count = text.count(OLD)
        if count == 0 or 'liuhaotian/llava-v1.6-34b' not in text:
            raise SystemExit(f'Unexpected upstream evaluator: {name}')
        changed = text.replace(OLD, NEW).replace('liuhaotian/llava-v1.6-34b', 'liuhaotian/llava-v1.6-vicuna-13b')
        prepared.append((name, raw, changed.encode('utf-8'), count))
    output.mkdir(parents=True)
    evidence = {}
    for name, raw, modified, count in prepared:
        (output / name).write_bytes(modified)
        evidence[name] = {'source_sha256': hashlib.sha256(raw).hexdigest(),
                          'output_sha256': hashlib.sha256(modified).hexdigest(),
                          'template_replacements': count}
    (output / 'PATCH_RECORD.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
