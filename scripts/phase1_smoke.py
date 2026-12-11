"""Exercise the existing CLI with synthetic inputs and mock backends only.

Run with the Phase 1 environment. No model weights or network calls are needed.
The output directory must be new; every generated image/score is mocked.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / 'inputs'
    inputs.mkdir()
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               ADAPTVPR_ENABLE_CLOUD_LLM='0', ICLIGHT_AUTO_START='0',
               LIGHTX2V_AUTO_START='0', PYTHONDONTWRITEBYTECODE='1')
    # Distinct filenames exercise the online scheduler. These are drawings, not data.
    for index in range(3):
        image = Image.new('RGB', (320, 240), (130, 170, 210))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 80, 90, 239), fill=(150 + index * 10, 125, 100))
        draw.rectangle((230, 60, 319, 239), fill=(170, 150, 130))
        draw.polygon(((140, 110), (180, 110), (280, 239), (40, 239)), fill=(85, 85, 85))
        draw.line((160, 130, 160, 230), fill=(240, 230, 150), width=3)
        image.save(inputs / f'mock_street_{index}.png')

    def run(label, *command):
        completed = subprocess.run([sys.executable, *map(str, command)], cwd=root,
                                   env=env, text=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
        (output / f'{label}.log').write_text(completed.stdout)
        print(completed.stdout, end='')
        completed.check_returncode()

    run('plan', 'run.py', inputs, '--mock', '--mode', 'plan', '--output', output / 'plan',
        '--reflection', 'on', '--seed', '0', '--fail-fast', '--require-generated')
    entries = []
    for index in range(12):
        route = ('global', 'local', 'dual')[index % 3]
        condition = {'global': 'rain', 'local': 'vehicle', 'dual': 'rain+vehicle'}[route]
        entries.append(dict(sample_id=f'mock_{index:02}', source_id='mock_street_0.png',
                            city='synthetic', route=route, condition=condition,
                            prompt=f'MOCK TEST ONLY: {condition}. Preserve road geometry.'))
    prompts = output / 'prompts.jsonl'
    prompts.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
    run('prompt', 'run.py', prompts, '--mode', 'prompt', '--image-root', inputs,
        '--mock', '--output', output / 'prompt', '--reflection', 'off', '--seed', '0',
        '--fail-fast', '--require-generated')
    report = {'mock_only': True, 'real_model_inference': False, 'runs': {}}
    for mode, expected in (('plan', 3), ('prompt', 12)):
        directory = output / mode
        records = [json.loads(line) for line in (directory / 'records.jsonl').read_text().splitlines()]
        experiment = json.loads((directory / 'experiment.json').read_text())
        summary = json.loads((directory / 'summary.json').read_text())
        assert experiment['mock'] is True and experiment['mode'] == mode
        assert experiment['requested'] == expected and experiment['seed'] == 0
        assert experiment['scheduler_runtime']['worker_count'] == 1
        assert len(records) == expected and summary['errors'] == 0
        assert summary['generated'] == expected
        assert {record['route'] for record in records} == {'global', 'local', 'dual'}
        accepted = 0
        for record in records:
            path = Path(record['output_path'])
            assert path.is_file()
            with Image.open(path) as image:
                assert image.size == (320, 240)
            assert record['generated'] is True
            assert record['eligible_for_training'] == record['passed']
            assert record['status'] == ('passed' if record['passed'] else 'failed')
            expected_parent = directory / record['route'] if record['passed'] else directory / 'rejected' / record['route']
            assert path.parent == expected_parent
            assert path.name.endswith('__final.jpg' if record['passed'] else '__rejected.jpg')
            persisted = json.loads((directory / 'records' / (record['sample_id'] + '.json')).read_text())
            assert persisted == record
            assert record['input_prompt_sha256'] == hashlib.sha256(record['input_prompt'].encode()).hexdigest()
            assert all(Path(attempt['image_path']).is_file() for attempt in record['reflection_rounds'])
            assert len(record['training_candidates']) == int(record['passed'])
            if mode == 'prompt':
                assert record['prompt_unchanged'] and record['rounds_used'] == 1
            accepted += int(record['passed'])
        assert accepted == summary['passed']
        if mode == 'prompt':
            assert 0 < accepted < expected, 'Fixture must cover acceptance and rejection'
        manifest = directory / 'accepted-mock-only.jsonl'
        run(f'{mode}-manifest', 'scripts/build_manifest.py', directory / 'records.jsonl', '--output', manifest)
        exported = [json.loads(line) for line in manifest.read_text().splitlines()]
        assert len(exported) == accepted
        assert exported == [candidate for record in records for candidate in record['training_candidates']]
        # Completed prompt records should survive resume byte-for-byte, including images.
        if mode == 'prompt':
            paths = [directory / 'records' / (record['sample_id'] + '.json') for record in records]
            paths += [Path(record['output_path']) for record in records]
            before = {str(path): sha256(path) for path in paths}
            run('prompt-resume', 'run.py', prompts, '--mode', 'prompt', '--image-root', inputs,
                '--mock', '--output', directory, '--reflection', 'off', '--seed', '0',
                '--fail-fast', '--require-generated', '--resume')
            assert before == {str(path): sha256(path) for path in paths}
        report['runs'][mode] = summary
    report['validation'] = 'passed'
    (output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
