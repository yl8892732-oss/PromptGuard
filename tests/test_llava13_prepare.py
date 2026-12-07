import json
import subprocess
import sys
from pathlib import Path


def test_prepare_copies_and_records_13b_template(tmp_path):
    project = Path(__file__).resolve().parents[1]
    script = project / 'scripts' / 'prepare_v2_llava13.py'
    source = tmp_path / 'source'
    source.mkdir()
    names = ['compbench_eval_consistent_attr.py', 'compbench_eval_dynamic_attr.py',
             'compbench_eval_action_binding.py', 'compbench_eval_interaction.py']
    original = 'conv_mode = "chatml_direct"\nmodel = "liuhaotian/llava-v1.6-34b"\n'
    for name in names:
        (source / name).write_text(original, encoding='utf-8')
    output = tmp_path / 'patched'
    cmd = [sys.executable, str(script), '--source-eval-dir', str(source), '--output-dir', str(output)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (source / names[0]).read_text(encoding='utf-8') == original
    result_text = (output / names[0]).read_text(encoding='utf-8')
    assert 'conv_mode = "llava_v1"' in result_text
    assert 'liuhaotian/llava-v1.6-vicuna-13b' in result_text
    assert json.loads((output / 'PATCH_RECORD.json').read_text(encoding='utf-8'))[names[0]]['template_replacements'] == 1
    assert subprocess.run(cmd, capture_output=True).returncode != 0
