"""Real IC-Light Global diagnostics with sequential GPU residency.

Run in adaptvpr-repro after sourcing configs/reproduction.env.sh. The existing
adapter runs in adaptvpr-iclight. No installations/downloads or dataset edits.
Freeze rule-derived prompts first, verify with Phase 3 models, then run a genuine
Qwen planning decision through the existing Global generator and verifier.
Only Global decisions can reach IC-Light. Reflection remains disabled.
"""
from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import requests
from dotenv import dotenv_values
from phase2_smoke import Monitor, RecordingClient, command

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=['overcast','fog','rain','snow','night']


def save(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def project_path(value):
    path=Path(value).expanduser()
    return (path if path.is_absolute() else ROOT/path).absolute()


class Service:
    def __init__(self,python,out,env,session,timeout):
        self.python,self.out,self.env,self.session,self.timeout=python,out,env,session,timeout
        self.proc=None;self.log=None;self.starts=[]

    def start(self,label):
        if self.proc is not None:raise RuntimeError('Service already owned by this harness')
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',8002))==0:
                raise RuntimeError('Port 8002 is occupied; refusing to replace an existing service')
        self.log=(self.out/f'service-{label}.log').open('w')
        env=dict(self.env,ICLIGHT_PORT='8002',ICLIGHT_OUTPUT_DIR=str(self.out/'service-outputs'))
        start=time.perf_counter()
        self.proc=subprocess.Popen([str(self.python),'-u',str(ROOT/'adapters/iclight_sd15_fc.py')],cwd=ROOT,
                                   env=env,stdout=self.log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+self.timeout
        while time.monotonic()<deadline:
            if self.proc.poll() is not None:raise RuntimeError('IC-Light exited; inspect service log')
            try:
                response=self.session.get('http://127.0.0.1:8002/health',timeout=2);response.raise_for_status();health=response.json()
                if health.get('error'):raise RuntimeError(health['error'])
                if health.get('model_loaded') and health.get('generator_ready'):
                    assert health['source_commit']==health['expected_commit']
                    row={'label':label,'pid':self.proc.pid,'load_seconds':time.perf_counter()-start,'health':health}
                    self.starts.append(row);save(self.out/'service-starts.json',self.starts)
                    print('Service ready',label,round(row['load_seconds'],2),'seconds',flush=True)
                    return health
            except requests.RequestException:pass
            time.sleep(.5)
        raise TimeoutError(f'IC-Light readiness exceeded {self.timeout}s')

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait(timeout=10)
            self.proc=None
        if self.log is not None:self.log.close();self.log=None


class HTTPRecorder:
    """Observe the unmodified ICLightGenerator's requests and shared-path exchange."""
    def __init__(self,client,out):
        self.client,self.out=client,out;self.calls=[];self.label='unlabelled'
        self.original=client._session.post;client._session.post=self.post

    def post(self,url,**kwargs):
        payload=kwargs['json'];path=Path(payload['image_path'])
        row={'label':self.label,'request':payload.copy(),'input_file_sha256':sha(path),'input_exists_during_request':path.is_file()}
        with Image.open(path) as im:row['input_encoding']={'format':im.format,'size':list(im.size),'mode':im.mode}
        start=time.perf_counter()
        try:
            response=self.original(url,**kwargs);row.update(status=response.status_code,response=response.json())
            return response
        finally:
            row['seconds']=time.perf_counter()-start;self.calls.append(row)
            save(self.out/f'{len(self.calls):03}-http.json',row)


def load_evaluator():
    import torch
    from verification.evaluator import DualTraitEvaluator
    from vismatch import get_matcher
    start=time.perf_counter();evaluator=DualTraitEvaluator()
    # Direct reference construction rejects errors instead of invoking SIFT fallback.
    evaluator.matcher=get_matcher('superpoint-lightglue',device=evaluator.device,max_num_keypoints=evaluator.n_kpts)
    assert type(evaluator.matcher).__name__=='SuperpointLightGlue'
    torch.cuda.synchronize()
    return evaluator,time.perf_counter()-start


def clear_gpu():
    import torch
    gc.collect();torch.cuda.empty_cache()


def panels(out,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for start in range(0,len(records),5):
        group=records[start:start+5];fig,axes=plt.subplots(len(group),2,figsize=(12,3.8*len(group)),squeeze=False)
        for i,row in enumerate(group):
            for col,path in enumerate([row['source'],row['output_path']]):
                with Image.open(path) as image:axes[i,col].imshow(image)
                axes[i,col].axis('off')
            axes[i,0].set_title(f'{row["id"]}: source',fontsize=10)
            e=row['evaluation'];axes[i,1].set_title(f'{row["weather"]}; seed={row["seed"]}; {"ACCEPT" if e["passed"] else "REJECT"}\ngeo={e["s_geo"]:.4f}, div={e["s_div"]:.4f}',fontsize=10)
        fig.tight_layout();fig.savefig(out/f'comparisons-{start+1:02}.jpg',dpi=115);plt.close(fig)


def main():
    project=Path(os.getenv('ADAPTVPR_PROJECT_ROOT',ROOT.parent)).resolve()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,required=True,help='JSON list of {id,path}; source files are read-only')
    parser.add_argument('--output',type=Path,required=True,help='New evidence directory')
    parser.add_argument('--iclight-python',type=Path,default=project/'environments/adaptvpr-iclight/bin/python')
    parser.add_argument('--models-lock',type=Path,default=ROOT/'configs/reproduction-phase4-models.json')
    parser.add_argument('--readiness-timeout',type=float,default=300)
    parser.add_argument('--skip-live-planner',action='store_true',help='Only frozen diagnostics; explicitly reported')
    args=parser.parse_args()
    if command('git','-C',str(ROOT),'branch','--show-current').get('stdout','').strip()!='reproduction':parser.error('Requires reproduction branch')
    if args.readiness_timeout<=0:parser.error('Readiness timeout must be positive')
    config={k:v for k,v in dotenv_values(ROOT/'.env').items() if v is not None}
    for key in ['ICLIGHT_ROOT','ICLIGHT_BASE_MODEL_PATH','ICLIGHT_MODEL_PATH','VISMATCH_ROOT','ADAPTVPR_CLIP_MODEL_NAME']:
        config[key]=str(project_path(config[key]))
    os.environ.update(config)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',ADAPTVPR_DISABLE_MOCK='1',
                      ADAPTVPR_FORCE_MOCK_LLM='0',ADAPTVPR_ENABLE_CLOUD_LLM='0',ICLIGHT_AUTO_START='0',LIGHTX2V_AUTO_START='0',
                      ICLIGHT_API_URL='http://127.0.0.1:8002/generate',ICLIGHT_API_TIMEOUT='300')
    lock=json.loads(args.models_lock.read_text())
    constants={}
    for node in ast.parse((ROOT/'adapters/iclight_sd15_fc.py').read_text()).body:
        if isinstance(node,ast.Assign):
            try:constants[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError,AttributeError):pass
    assert lock['source_commit']==constants['ICLIGHT_COMMIT']
    assert command('git','-C',config['ICLIGHT_ROOT'],'rev-parse','HEAD')['stdout'].strip()==lock['source_commit']
    assert not command('git','-C',config['ICLIGHT_ROOT'],'diff','HEAD','--name-only')['stdout']
    for model in lock['models']:
        expected=constants['BASE_MODEL_REVISION' if model['key']=='sd15' else 'CHECKPOINT_REVISION'];assert model['revision']==expected
        base=Path(config['ICLIGHT_BASE_MODEL_PATH']) if model['key']=='sd15' else project/'models/ic-light'
        for file in model['files']:assert sha(base/file['path'])==file['sha256'],file['path']
    checkpoint=next(f for m in lock['models'] if m['key']=='iclight' for f in m['files'] if f['path']==constants['CHECKPOINT_FILENAME'])
    assert sha(config['ICLIGHT_MODEL_PATH'])==checkpoint['sha256']
    assert Path(config['ICLIGHT_MODEL_PATH']).resolve().name==constants['CHECKPOINT_FILENAME'],'Use a named real file/hard link, not an HF blob symlink'
    sources=json.loads(args.sources.read_text());ids=set()
    for row in sources:
        if row['id'] in ids or not row['id'].replace('_','').isalnum():parser.error('Source IDs must be unique alphanumeric/underscore names')
        ids.add(row['id']);path=Path(row['path']);row['path']=str((path if path.is_absolute() else args.sources.resolve().parent/path).resolve());row['sha256']=sha(row['path'])
    if not sources:parser.error('No sources')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    for name in ['http','accepted','rejected','planner-calls']: (out/name).mkdir()
    sys.path[:0]=[str(ROOT),config['VISMATCH_ROOT']]
    from generation.iclight import ICLightGenerator
    from prompts.rules import build_structured_prompt,ensure_global_iclight_constraints,global_negative_prompt
    session=requests.Session();session.trust_env=False
    def ollama(path,payload=None):
        url='http://127.0.0.1:11434'+path
        response=session.get(url,timeout=10) if payload is None else session.post(url,json=payload,timeout=60)
        response.raise_for_status();return response.json()
    def unload_ollama():
        before=ollama('/api/ps')
        for model in before['models']:ollama('/api/generate',{'model':model['name'],'keep_alive':0})
        after=ollama('/api/ps');assert not after['models'];return {'before':before,'after':after}
    meta={'baseline':command('git','-C',str(ROOT),'rev-parse','HEAD'),'sources':sources,'model_lock':lock,
          'ollama_initial':unload_ollama(),'execution':'sequential model residency','reflection':False,'real_inference_only':True,
          'generation_parameters':{'dtype':'float16','scheduler':'DDIMScheduler','highres_scale':1.0,'num_inference_steps':25,
                                   'highres_steps':20,'highres_denoise_default':.30,'highres_denoise_rain':.22},'events':[]}
    save(out/'metadata.json',meta)
    service=Service(args.iclight_python,out,dict(os.environ),session,args.readiness_timeout)
    monitor=Monitor(out/'resources.jsonl');monitor.thread.start()
    records=[];errors=[];reproducibility={};live={};eval_loads=[]
    def event(name):
        meta['events'].append({'name':name,'time':time.time()});save(out/'metadata.json',meta)
    def persist():save(out/'results.json',{'candidates':records,'live_pipeline':live,'reproducibility':reproducibility,'errors':errors})
    def generate(source,id,weather,seed,prompt,client,recorder,live_agent=None,decision=None):
        recorder.label=id
        with Image.open(source) as image:
            reference=image.convert('RGB')
        start=time.perf_counter()
        if live_agent is None:
            result=client.generate(reference,prompt,negative_prompt=global_negative_prompt(),seed=seed,
                                   highres_denoise=.22 if weather=='rain' else .30)
        else:
            assert decision['route']=='global'
            result=live_agent._generate(reference,prompt,'global',decision=decision,seed=seed)
        elapsed=time.perf_counter()-start;call=recorder.calls[-1];path=Path(call['response']['result_path'])
        assert path.is_file() and result.size==(max(8,reference.width//8*8),max(8,reference.height//8*8))
        assert not Path(call['request']['image_path']).exists(),'Client temporary JPEG was not cleaned up'
        with Image.open(path) as opened:assert opened.format=='PNG' and opened.mode=='RGB'
        return {'id':id,'source':source,'source_sha256':sha(source),'weather':weather,'seed':seed,'prompt':call['request']['prompt'],
                'prompt_sha256':hashlib.sha256(call['request']['prompt'].encode()).hexdigest(),'request':call['request'],
                'service_output_path':str(path),'output_path':str(path),'output_sha256':sha(path),
                'input_size':list(reference.size),'output_size':list(result.size),'generation_seconds':elapsed,
                'input_encoding':call['input_encoding'],'client_input_file_sha256':call['input_file_sha256'],
                'frozen_prompt':live_agent is None,'evaluation':None}
    def verify(evaluator,row):
        import torch
        with Image.open(row['source']) as a,Image.open(row['service_output_path']) as b:
            start=time.perf_counter();value=evaluator.evaluate(a.convert('RGB'),b.convert('RGB'),entry={'route':'global','weather':row['weather']});torch.cuda.synchronize()
        row['verification_seconds']=time.perf_counter()-start;row['evaluation']=asdict(value)
        row['matcher']=f'{type(evaluator.matcher).__module__}.{type(evaluator.matcher).__name__}'
        dest=out/('accepted' if value.passed else 'rejected')/(row['id']+'.png')
        os.link(row['service_output_path'],dest);row['output_path']=str(dest)
        print(f'VERIFIED {row["id"]}: geo={value.s_geo:.4f} div={value.s_div:.4f} passed={value.passed}',flush=True)
    try:
        event('frozen_generation_start');service.start('frozen')
        client=ICLightGenerator();recorder=HTTPRecorder(client,out/'http')
        frozen=[]
        for source in sources:
            for weather in CONDITIONS:
                frozen.append({'source':source['path'],'id':source['id']+'_'+weather,'weather':weather,'seed':1000+len(frozen),
                               'prompt':ensure_global_iclight_constraints(build_structured_prompt('global',weather,None))})
        save(out/'frozen-prompts.json',frozen)
        for entry in frozen:
            row=generate(**entry,client=client,recorder=recorder);records.append(row);persist()
            print('GENERATED',row['id'],round(row['generation_seconds'],2),'seconds',flush=True)
        first=frozen[0];repeat=generate(**{**first,'id':first['id']+'_repeat'},client=client,recorder=recorder);records.append(repeat)
        with Image.open(records[0]['output_path']) as a,Image.open(repeat['output_path']) as b:
            delta=np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16))
            reproducibility.update(same_hash=records[0]['output_sha256']==repeat['output_sha256'],max_absolute_pixel_difference=int(delta.max()),
                                   mean_absolute_pixel_difference=float(delta.mean()),different_pixel_fraction=float(np.any(delta!=0,axis=2).mean()),seed=first['seed'],
                                   same_serialized_input=records[0]['client_input_file_sha256']==repeat['client_input_file_sha256'])
        service.stop();event('frozen_generation_end');persist()
        event('verification_start');evaluator,seconds=load_evaluator();eval_loads.append(seconds)
        for row in records:verify(evaluator,row);persist()
        del evaluator;clear_gpu();event('verification_end')
        if not args.skip_live_planner:
            event('live_planning_start')
            from generation.agent import SceneAugmentAgent
            from generation.llm_client import build_llm_client,_RealLLMClient
            real=build_llm_client();assert isinstance(real,_RealLLMClient)
            recorded=RecordingClient(real,out/'planner-calls',ollama);recorded.label='plan/global_integration'
            agent=SceneAugmentAgent(llm_client=recorded,planning_only=True,reflection_enabled=False,max_generations=1)
            decision=agent.plan_image(sources[0]['path']);live.update(decision=decision,source=sources[0]['path'],frozen_prompt=False)
            save(out/'live-decision.json',decision);meta['ollama_after_planning']=unload_ollama();event('live_planning_end')
            real._client.close()
            if decision['route']!='global':
                live['status']='blocked_non_global_decision';errors.append({'stage':'live_pipeline','error':f'Planner selected {decision["route"]}; no unsupported generator was called'})
            else:
                event('live_generation_start');service.start('live');agent.iclight=client
                live['record']=generate(sources[0]['path'],'live_global',decision['weather'],4242,decision['prompt'],client,recorder,agent,decision)
                service.stop();event('live_generation_end')
                event('live_verification_start');evaluator,seconds=load_evaluator();eval_loads.append(seconds);verify(evaluator,live['record'])
                del evaluator;clear_gpu();live['status']='completed';event('live_verification_end');persist()
        event('plots_start')
        evaluated=[r for r in records if r['evaluation'] is not None]
        if live.get('record',{}).get('evaluation'):evaluated.append(live['record'])
        panels(out,evaluated)
        fields=['id','weather','seed','frozen_prompt','generation_seconds','verification_seconds','s_geo','s_div','passed','matcher','output_path']
        with (out/'results.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for row in evaluated:writer.writerow({key:(row['evaluation'][key] if key in ['s_geo','s_div','passed'] else row[key]) for key in fields})
        with (out/'results.jsonl').open('w') as stream:
            for row in evaluated:stream.write(json.dumps(row)+'\n')
        event('plots_end')
    except Exception as exc:
        import traceback;traceback.print_exc();errors.append({'stage':meta['events'][-1]['name'] if meta['events'] else 'initialization','error':f'{type(exc).__name__}: {exc}'})
    finally:
        service.stop();peaks=monitor.finish();persist()
        unique=[r for r in records if not r['id'].endswith('_repeat') and r['evaluation'] is not None]
        timings=[r['generation_seconds'] for r in records[1:] if not r['id'].endswith('_repeat')]
        summary={'unique_candidates':len(unique),'accepted':sum(r['evaluation']['passed'] for r in unique),'errors':errors,
                 'service_loads':service.starts,'verifier_loading_seconds':eval_loads,
                 'warm_generation_median_seconds':statistics.median(timings) if timings else None,
                 'generation_range_seconds':[min(r['generation_seconds'] for r in records),max(r['generation_seconds'] for r in records)] if records else None,
                 'verification_median_seconds':statistics.median([r['verification_seconds'] for r in records if 'verification_seconds' in r]) if any('verification_seconds' in r for r in records) else None,
                 'sampled_systemwide_peaks':peaks,'baseline':monitor.samples[0] if monitor.samples else None,
                 'reproducibility':reproducibility,'live_status':live.get('status','not_requested'),'live_accepted':live.get('record',{}).get('evaluation',{}).get('passed'),
                 'model_residency':'sequential: generator, verifier, planner, generator, verifier',
                 'source_hashes_unchanged':all(sha(s['path'])==s['sha256'] for s in sources)}
        save(out/'summary.json',summary);save(out/'metadata.json',meta);print(json.dumps(summary,indent=2),flush=True)
    return int(bool(errors))


if __name__=='__main__':raise SystemExit(main())
