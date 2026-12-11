"""Real Ollama VLM validation; generation and verification are explicitly mocked.

Use the Phase 1 environment/helper. Supply a JSON list of {id, path} entries
pointing to existing real images. No downloads, installs, or model unloading.
Each run needs a new output directory. Raw API bodies contain source filenames
and model responses; treat the output as local research evidence, not training data.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from PIL import Image, ImageDraw
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
WEATHERS = {'rain', 'snow', 'night', 'overcast', 'fog'}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def command(*args):
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=15)
        return {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': str(exc)}


def schema_errors(value, reflection=None):
    """Diagnostic validation only: never repair or alter production responses."""
    if not isinstance(value, dict):
        return ['response is not an object']
    errors = []
    if reflection:
        arrays = ['concrete_visible_failures', 'feedback_repairs' if reflection == 'local' else 'structure_repairs']
        strings = ['occluder_change', 'rewritten_reflection_prompt']
        if reflection == 'dual':
            strings.append('weather_change')
        for field in arrays:
            if not isinstance(value.get(field), list) or not all(isinstance(x, str) for x in value[field]):
                errors.append(f'{field}: expected list[str]')
        for field in strings:
            if not isinstance(value.get(field), str) or not value[field].strip():
                errors.append(f'{field}: expected nonempty string')
        return errors
    for field in ['file_name', 'city', 'position', 'prompt', 'reason', 'skip_reason']:
        if not isinstance(value.get(field), str):
            errors.append(f'{field}: expected string')
    for field in ['weather_score', 'occlusion_score']:
        v = value.get(field)
        if type(v) not in (int, float) or not 0 <= v <= 1:
            errors.append(f'{field}: expected number in [0,1]')
    if type(value.get('bad_image')) is not bool:
        errors.append('bad_image: expected boolean')
    enums = {'weather': WEATHERS | {None}, 'occlusion': {'person', 'vehicle', None},
             'street_scene_quality': {'good', 'partial', 'bad'},
             'occlusion_feasibility': {'high', 'medium', 'low', 'none'},
             'weather_feasibility': {'high', 'medium', 'low', 'none'},
             'road_visibility': {'clear', 'partial', 'none'}, 'sky_visibility': {'clear', 'partial', 'none'},
             'vegetation_level': {'low', 'medium', 'high'}, 'facade_density': {'low', 'medium', 'high'},
             'close_building': {'yes', 'no'}, 'distant_landmarks_readable': {'high', 'medium', 'low'},
             'global_weather_risk': {'low', 'medium', 'high'}}
    for field, choices in enums.items():
        if field not in value or not isinstance(value[field], (str, type(None))) or value[field] not in choices:
            errors.append(f'{field}: unexpected or missing enum {value.get(field)!r}')
    safe = value.get('safe_global_weathers')
    if not isinstance(safe, list) or not all(isinstance(x, str) and x in WEATHERS for x in safe):
        errors.append('safe_global_weathers: expected weather list')
    return errors


class Monitor:
    """System-wide sampled peaks, not model-only or allocator peak measurements."""
    def __init__(self, path):
        self.path, self.samples, self.stop = path, [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        with self.path.open('w') as stream:
            while not self.stop.is_set():
                sample = {'time': time.time()}
                try:
                    mem = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.split()[1].isdigit()}
                    sample['system_used_mib'] = (mem['MemTotal'] - mem['MemAvailable']) / 1024
                    gpu = command('nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits')
                    sample['gpu_query'] = gpu
                    if gpu.get('returncode') == 0:
                        used, total, util = gpu['stdout'].splitlines()[0].split(',')
                        sample.update(gpu_used_mib=int(used), gpu_total_mib=int(total), gpu_util_percent=int(util))
                except Exception as exc:
                    sample['error'] = str(exc)
                self.samples.append(sample)
                stream.write(json.dumps(sample) + '\n'); stream.flush()
                self.stop.wait(0.5)

    def finish(self):
        self.stop.set(); self.thread.join(timeout=20)
        return {key: max((s[key] for s in self.samples if key in s), default=None)
                for key in ['gpu_used_mib', 'system_used_mib', 'gpu_util_percent']}


class RecordingClient:
    def __init__(self, real, output, api):
        self.real, self.output, self.api = real, output, api
        self.calls, self.label = [], 'unlabelled'
        self.current = None
        # Observe the existing SDK's exact response, without replacing request logic.
        real._client._client.event_hooks['response'].append(self.http_response)

    def http_response(self, response):
        response.read()
        if self.current is not None:
            (self.output / f'{self.current:03}-http-response.json').write_bytes(response.content)

    def chat_with_images(self, **kwargs):
        index = len(self.calls); self.current = index
        record = {'index': index, 'label': self.label, 'request': {k: v for k, v in kwargs.items() if k != 'images'},
                  'image_encoding': [], 'real_inference': True}
        for n, encoded in enumerate(kwargs.get('images', [])):
            data = base64.b64decode(encoded, validate=True)
            with Image.open(io.BytesIO(data)) as im:
                assert im.format == 'JPEG' and im.mode == 'RGB' and max(im.size) <= 1024
                record['image_encoding'].append({'format': im.format, 'mode': im.mode, 'size': list(im.size),
                                                 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
            (self.output / f'{index:03}-image-{n}.jpg').write_bytes(data)
        start = time.perf_counter()
        try:
            raw = self.real.chat_with_images(**kwargs)
            record['raw'] = raw
            try:
                record['parsed'] = json.loads(raw)
                record['strict_json'] = isinstance(record['parsed'], dict)
            except (ValueError, TypeError) as exc:
                record['strict_json'] = False; record['json_error'] = str(exc)
            if 'parsed' in record:
                kind = self.label.split('/')[-1] if self.label.startswith('reflection/') else None
                record['schema_errors'] = schema_errors(record['parsed'], kind)
            return raw
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            record['latency_seconds'] = time.perf_counter() - start
            record['ollama_ps'] = command('ollama', 'ps')
            try:
                record['api_ps'] = self.api('/api/ps')
            except Exception as exc:
                record['ps_error'] = str(exc)
            self.calls.append(record); save(self.output / f'{index:03}-call.json', record)
            self.current = None
            print(f"{self.label}: {record['latency_seconds']:.2f}s JSON={record.get('strict_json')} schema={record.get('schema_errors')} error={record.get('error')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True, help='JSON list of {id,path}; relative paths resolve beside manifest')
    parser.add_argument('--output', type=Path, required=True, help='New evidence directory')
    parser.add_argument('--repeat', type=int, default=2, help='Additional identical requests on the repeat-index image')
    parser.add_argument('--mixed-count', type=int, default=4)
    parser.add_argument('--repeat-index', type=int, default=1, help='Input to repeat with fresh scheduler state')
    args = parser.parse_args()
    if args.repeat < 0 or args.mixed_count < 0:
        parser.error('counts must be nonnegative')
    load_dotenv(ROOT / '.env')
    # Strict real client; isolated mock backends are enabled only below.
    os.environ.update(ADAPTVPR_DISABLE_MOCK='1', ADAPTVPR_FORCE_MOCK_LLM='0', ADAPTVPR_ENABLE_CLOUD_LLM='0',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', ICLIGHT_AUTO_START='0', LIGHTX2V_AUTO_START='0')
    base = os.environ.get('ADAPTVPR_PLANNER_API_BASE', '')
    url = urlsplit(base)
    if url.hostname not in {'localhost', '127.0.0.1', '::1'} or url.path.rstrip('/') != '/v1':
        parser.error('This smoke script requires a local Ollama /v1 endpoint')
    native = f'{url.scheme}://{url.netloc}'
    session = requests.Session(); session.trust_env = False
    def api(path, payload=None):
        response = session.get(native + path, timeout=15) if payload is None else session.post(native + path, json=payload, timeout=30)
        response.raise_for_status(); return response.json()
    items = json.loads(args.inputs.read_text())
    if not isinstance(items, list) or not items:
        parser.error('inputs must be a nonempty list')
    if not 0 <= args.repeat_index < len(items):
        parser.error('repeat-index is outside the input list')
    ids = set()
    for item in items:
        if item['id'] in ids:
            parser.error('input IDs must be unique')
        ids.add(item['id'])
        path = Path(item['path'])
        if not path.is_absolute():
            path = args.inputs.resolve().parent / path
        item['path'] = str(path.resolve()); item['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    calls_dir = out / 'calls'; calls_dir.mkdir()
    model = os.environ['ADAPTVPR_PLANNER_MODEL']
    metadata = {'model': model, 'version': api('/api/version'), 'tags_before': api('/api/tags'),
                'ps_before': api('/api/ps'), 'model_details': api('/api/show', {'model': model}),
                'git': command('git', '-C', str(ROOT), 'rev-parse', 'HEAD'), 'inputs': items,
                'config': {k: os.getenv(k) for k in ['ADAPTVPR_PLANNER_API_BASE', 'ADAPTVPR_PLANNER_MODEL', 'OPENAI_TIMEOUT', 'OPENAI_MAX_RETRIES']},
                'generation': 'mock', 'verification': 'mock', 'planner': 'real Ollama',
                'diagnostic_candidates': 'synthetic corruption; fabricated feedback, no verifier inference'}
    save(out / 'metadata.json', metadata)
    sys.path.insert(0, str(ROOT))
    from generation.llm_client import build_llm_client, _RealLLMClient
    from generation.agent import SceneAugmentAgent, scheduler_manifest
    from generation.reflection_controller import ReflectionController
    metadata['scheduler'] = scheduler_manifest()
    metadata['arguments'] = {'repeat': args.repeat, 'repeat_index': args.repeat_index, 'mixed_count': args.mixed_count}
    save(out / 'metadata.json', metadata)
    real = build_llm_client(); assert isinstance(real, _RealLLMClient)
    client = RecordingClient(real, calls_dir, api)
    monitor = Monitor(out / 'resources.jsonl'); monitor.thread.start()
    results = {'plans': [], 'repeats': [], 'reflections': [], 'mixed': [], 'image_dependence': [], 'errors': []}
    try:
        planner = SceneAugmentAgent(llm_client=client, planning_only=True)
        for item in items:
            client.label = 'plan/' + item['id']
            try:
                decision = planner.plan_image(item['path'])
                results['plans'].append({'id': item['id'], 'decision': decision})
                assert decision['route'] != 'router_failed', 'planner returned router_failed'
            except Exception as exc:
                results['errors'].append({'stage': client.label, 'error': str(exc)})
            save(out / 'results.json', results)
        # Repeat both image and metadata, using fresh scheduler state.
        for index in range(args.repeat):
            client.label = f'repeat/{index}'
            repeat = SceneAugmentAgent(llm_client=client, planning_only=True)
            decision = repeat.plan_image(items[args.repeat_index]['path'])
            results['repeats'].append(decision)
            if decision['route'] == 'router_failed':
                results['errors'].append({'stage': client.label, 'error': 'router_failed'})
        # Hold textual metadata constant so differences cannot come from filenames.
        for item in items[:2]:
            client.label = 'image-dependence/' + item['id']
            with Image.open(item['path']) as image:
                value, error = planner._request_capabilities(image.convert('RGB'), file_name='controlled.jpg', city='controlled')
            results['image_dependence'].append({'id': item['id'], 'parsed': value})
            if error is not None:
                results['errors'].append({'stage': client.label, 'error': str(error)})
        source = Image.open(items[min(1, len(items)-1)]['path']).convert('RGB')
        candidate = source.copy()
        draw = ImageDraw.Draw(candidate)
        draw.rectangle((candidate.width//4, candidate.height//4, candidate.width*3//4, candidate.height-1), fill='black')
        candidate.save(out / 'SYNTHETIC-black-mask-candidate.png')
        def no_generation(*a, **k):
            raise AssertionError('reflection rewrite must not generate images')
        reflector = ReflectionController(llm_client=client, llm_model=model, evaluator=None, generate=no_generation)
        for route in ['local', 'dual']:
            client.label = 'reflection/' + route
            decision = {'route': route, 'occlusion': 'vehicle', 'weather': 'rain' if route == 'dual' else None,
                        'position': 'visible traffic lane'}
            previous = 'Add one realistic vehicle in the visible traffic lane; preserve viewpoint and permanent structure.'
            if route == 'dual':
                previous += ' Apply realistic rain.'
            prompt, analysis, raw = getattr(reflector, '_' + route + '_rewrite')(
                source, candidate, previous,
                {'diagnostic_fixture': True, 'passed': False, 'reason': 'This diagnostic candidate is unsuitable. Compare the two images and identify visible defects yourself.'},
                decision, 1)
            results['reflections'].append({'route': route, 'analysis': analysis, 'effective_prompt': prompt,
                                           'synthetic_input': True, 'feedback_is_fabricated': True})
            if analysis.get('parse_error'):
                results['errors'].append({'stage': client.label, 'error': analysis['parse_error']})
        # Explicit injection preserves the real VLM while mock=True selects local
        # image transforms + mock dual-trait scores. No production global mock mode.
        os.environ['ADAPTVPR_DISABLE_MOCK'] = '0'
        try:
            mixed = SceneAugmentAgent(llm_client=client, mock=True, reflection_enabled=False, max_generations=1)
            for item in items[:args.mixed_count]:
                client.label = 'mixed/' + item['id']
                record = mixed.run_path(item['path'], out / 'mixed-MOCK-NOT-TRAINING', sample_id=item['id'])
                assert Path(record['output_path']).is_file()
                if record.get('generated'):
                    assert record['eligible_for_training'] == record['passed']
                    with Image.open(record['output_path']) as im, Image.open(item['path']) as src:
                        assert im.size == src.size
                results['mixed'].append({'planner': 'real', 'generation': 'mock', 'verification': 'mock', 'record': record})
        finally:
            os.environ['ADAPTVPR_DISABLE_MOCK'] = '1'
    except Exception as exc:
        results['errors'].append({'stage': client.label, 'error': f'{type(exc).__name__}: {exc}'})
    finally:
        peak = monitor.finish(); save(out / 'results.json', results)
        after = api('/api/tags'); save(out / 'tags-after.json', after)
        unchanged = {m['name']:m['digest'] for m in metadata['tags_before']['models']} == {m['name']:m['digest'] for m in after['models']}
        calls = client.calls
        warm = [c['latency_seconds'] for c in calls[1:] if c['label'].startswith(('plan/', 'repeat/')) and not c.get('error')]
        summary = {'calls': len(calls), 'strict_json_successes': sum(bool(c.get('strict_json')) for c in calls),
                   'schema_successes': sum(bool(c.get('strict_json')) and not c.get('schema_errors') for c in calls),
                   'inference_errors': [c for c in calls if c.get('error')], 'validation_errors': results['errors'],
                   'first_call_seconds': calls[0]['latency_seconds'] if calls else None,
                   'target_resident_before_first_call': any(m['name'] == model for m in metadata['ps_before']['models']),
                   'warm_planning_median_seconds': statistics.median(warm) if warm else None,
                   'warm_planning_range_seconds': [min(warm), max(warm)] if warm else None,
                   'sampled_peaks': peak, 'resource_sample_count': len(monitor.samples),
                   'resource_baseline': monitor.samples[0] if monitor.samples else None,
                   'model_tags_unchanged': unchanged,
                   'repeat_consistency': {field: [c.get('parsed', {}).get(field) for c in calls if c['label'] == 'plan/' + items[args.repeat_index]['id'] or c['label'].startswith('repeat/')] for field in ['weather_score', 'occlusion_score', 'bad_image', 'weather', 'occlusion', 'position', 'safe_global_weathers']},
                   'routes': [r['decision']['route'] for r in results['plans']],
                   'mock_results_are_not_training_data': True}
        save(out / 'summary.json', summary); print(json.dumps(summary, indent=2), flush=True)
        real._client.close()
    return int(bool(results['errors']) or not unchanged or summary['strict_json_successes'] != summary['calls'] or summary['schema_successes'] != summary['calls'])


if __name__ == '__main__':
    raise SystemExit(main())
