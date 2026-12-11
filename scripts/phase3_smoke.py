"""Validate unchanged AdaptVPR metrics with real local CLIP/SuperPoint-LightGlue.

No installation, downloads, dataset edits, or generator inference. Inputs are a
JSON list of pairs with id/reference and candidate or an artificial transform.
Run from any directory after sourcing configs/reproduction.env.sh. Every output
directory must be new. Source-based VisMatch integration uses VISMATCH_ROOT.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from dotenv import load_dotenv

# Reuse the read-only, system-wide resource sampler from Phase 2.
from phase2_smoke import Monitor, command

ROOT = Path(__file__).resolve().parents[1]
VISMATCH_COMMIT = '91f6f967821fc150750ef1601d37bc9c17645393'
LIGHTGLUE_COMMIT = 'eb42fee2d71449efb0aa5c10549752b5d75384d8'


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve(value, parent=ROOT):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else parent / path).resolve()


def transformed(source, spec):
    """Explicit artificial diagnostics only; never modify a dataset file."""
    name = spec['name']
    if name == 'brightness':
        return ImageEnhance.Brightness(source).enhance(spec['factor'])
    if name == 'contrast':
        return ImageEnhance.Contrast(source).enhance(spec['factor'])
    if name == 'illumination':
        a = np.asarray(source, dtype=np.float32) / 255
        a = np.power(a, spec['gamma']) * np.array(spec['rgb_scale'])
        return Image.fromarray(np.uint8(np.clip(a * 255, 0, 255)))
    if name == 'fog':
        return Image.blend(source, Image.new('RGB', source.size, 'white'), spec['alpha'])
    if name == 'occlusion':
        candidate = source.copy()
        x0, y0, x1, y1 = spec['box']
        ImageDraw.Draw(candidate).rectangle((int(x0*source.width), int(y0*source.height),
                                            int(x1*source.width), int(y1*source.height)), fill=tuple(spec['rgb']))
        return candidate
    raise ValueError(f'Unsupported diagnostic transformation: {name}')


def plot_correspondences(path, inputs, result, title):
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, image in zip(axes, inputs):
        ax.imshow(image); ax.axis('off')
    k0, k1 = result['matched_kpts0'], result['matched_kpts1']
    inliers = {tuple(p) for p in result['inlier_kpts0']}
    # Visualization-only subsampling. Scoring always uses all matches.
    indices = np.linspace(0, len(k0)-1, min(100, len(k0)), dtype=int) if len(k0) else []
    for i in indices:
        color = 'limegreen' if tuple(k0[i]) in inliers else 'crimson'
        fig.add_artist(ConnectionPatch(k0[i], k1[i], coordsA='data', coordsB='data',
                                       axesA=axes[0], axesB=axes[1], color=color, alpha=.55, linewidth=.6))
    fig.suptitle(title + f'\n{len(k0)} tentative, {result["num_inliers"]} inliers; green=inlier, red=outlier; at most 100 shown')
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_summary(out, records, images, thresholds):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    colors = {'identity control':'gray', 'artificial diagnostic':'tab:orange',
              'real seasonal pair':'tab:blue', 'real same-place pair':'tab:green', 'different-place control':'tab:red'}
    for ax, route in zip(axes, ['global', 'local', 'dual']):
        geo, div = thresholds[route]['TAU_GEO'], thresholds[route]['TAU_DIV']
        ax.axvspan(geo, 1, ymin=div, ymax=1, color='green', alpha=.06)
        ax.axvline(geo, color='black', linestyle='--'); ax.axhline(div, color='black', linestyle='--')
        if route == 'dual':
            ax.axhline(.12, color='purple', linestyle=':', label='Rain + vehicle: 0.12')
        for kind, color in colors.items():
            values=[(i,r) for i,r in enumerate(records) if r['kind']==kind]
            ax.scatter([r['s_geo'] for _,r in values],[r['s_div'] for _,r in values],c=color,label=kind,s=35)
            for i,r in values:
                ax.annotate(str(i+1),(r['s_geo'],r['s_div']),xytext=(3,3),textcoords='offset points',fontsize=8)
        ax.set(xlim=(0,1.02),ylim=(0,1),xlabel='Geometry: homography inlier ratio',title=f'{route.title()}: geo >= {geo}, div >= {div}')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Appearance: CLIP cosine distance (clipped)')
    axes[-1].legend(fontsize=7,loc='upper left')
    fig.suptitle('Real verification of diagnostic pairs; numbers map to results.csv. Threshold regions do not prove valid augmentation.')
    fig.tight_layout()
    for ext in ['png','svg','pdf']:
        fig.savefig(out/f'geometry-appearance.{ext}',dpi=160)
    plt.close(fig)
    for start in range(0,len(records),5):
        group=records[start:start+5];fig,axes=plt.subplots(len(group),2,figsize=(12,3.8*len(group)),squeeze=False)
        for row,record in enumerate(group):
            pair=images[record['id']]
            for col,image in enumerate(pair):
                axes[row,col].imshow(image);axes[row,col].axis('off')
            axes[row,0].set_title(f'{start+row+1}. {record["id"]}: source',fontsize=10)
            axes[row,1].set_title(f'{record["kind"]}\ngeo={record["s_geo"]:.4f}, div={record["s_div"]:.4f}',fontsize=10)
        fig.tight_layout();fig.savefig(out/f'pairs-{start+1:02}.jpg',dpi=110);plt.close(fig)


def main():
    load_dotenv(ROOT/'.env')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs',type=Path,required=True)
    parser.add_argument('--models-manifest',type=Path,required=True,help='Phase 3 models.json recording hashes and CLIP revision')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--vismatch-root',default=os.getenv('VISMATCH_ROOT','../external/vismatch'))
    parser.add_argument('--clip-path',default=os.getenv('ADAPTVPR_CLIP_MODEL_NAME','../models/clip-vit-base-patch32'))
    args=parser.parse_args()
    visroot=resolve(args.vismatch_root);clip=resolve(args.clip_path)
    if not clip.is_dir():
        parser.error('clip-path must be a predownloaded local directory')
    for path,commit in [(visroot,VISMATCH_COMMIT),(visroot/'vismatch/third_party/LightGlue',LIGHTGLUE_COMMIT)]:
        actual=command('git','-C',str(path),'rev-parse','HEAD')
        if actual.get('stdout','').strip()!=commit:
            parser.error(f'Unexpected source revision at {path}: {actual}')
        if command('git','-C',str(path),'diff','--name-only','HEAD').get('stdout'):
            parser.error(f'Tracked modifications in external source {path}')
    weights=json.loads(args.models_manifest.read_text())
    for item in weights['clip']['files']:
        if digest(clip/item['name'])!=item['sha256']:
            parser.error('CLIP file hash mismatch: '+item['name'])
    checkpoint_root=resolve(os.environ['TORCH_HOME'])/'hub/checkpoints'
    for item in weights['matcher_weights']:
        if digest(checkpoint_root/Path(item['path']).name)!=item['sha256']:
            parser.error('Matcher checkpoint hash mismatch')
    pairs=json.loads(args.pairs.read_text());seen=set()
    for pair in pairs:
        if pair['id'] in seen or not pair['id'].replace('_','').isalnum():
            parser.error('Pair IDs must be unique alphanumeric/underscore strings')
        seen.add(pair['id'])
        for key in ['reference','candidate']:
            if pair.get(key):
                pair[key]=str(resolve(pair[key],args.pairs.resolve().parent))
        if bool(pair.get('candidate'))==bool(pair.get('transform')):
            parser.error('Each pair needs either candidate or transform')
    if not pairs:
        parser.error('No image pairs provided')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    for name in ['diagnostic-inputs','correspondences','match-arrays']:
        (out/name).mkdir()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLBACKEND='Agg',
                      ADAPTVPR_CLIP_LOCAL_FILES_ONLY='1',ADAPTVPR_CLIP_MODEL_NAME=str(clip),
                      ADAPTVPR_MATCHER_NAME='superpoint-lightglue',VISMATCH_ROOT=str(visroot))
    # Refuse concurrent Ollama residency rather than silently distorting measurements.
    import requests
    session=requests.Session();session.trust_env=False
    try:
        ps=session.get('http://127.0.0.1:11434/api/ps',timeout=5).json()
    except requests.RequestException as exc:
        ps={'unavailable':str(exc)}
    if ps.get('models'):
        parser.error('Ollama models are resident: stop them explicitly before independent verification')
    sys.path[:0]=[str(ROOT),str(visroot)]
    monitor=Monitor(out/'resources.jsonl');monitor.thread.start()
    records=[];errors=[];images={};loading={};meta={'baseline':command('git','-C',str(ROOT),'rev-parse','HEAD'),
        'vismatch_commit':VISMATCH_COMMIT,'lightglue_commit':LIGHTGLUE_COMMIT,'models':weights,'ollama_before':ps,
        'input_manifest':str(args.pairs.resolve()),'real_verification':True,'model_loading_seconds':loading}
    try:
        import torch
        from verification.evaluator import DualTraitEvaluator,ROUTE_THRESHOLDS
        from vismatch import get_matcher
        def sync():
            if torch.cuda.is_available():torch.cuda.synchronize()
        start=time.perf_counter();evaluator=DualTraitEvaluator();sync();loading['clip']=time.perf_counter()-start
        # Same arguments as the production loader, called directly to fail closed:
        # there is no SIFT fallback path in this independent harness.
        start=time.perf_counter()
        matcher=get_matcher(evaluator.matcher_name,device=evaluator.device,max_num_keypoints=evaluator.n_kpts)
        sync();loading['superpoint_lightglue']=time.perf_counter()-start
        assert type(matcher).__name__=='SuperpointLightGlue'
        assert type(matcher.extractor).__name__=='SuperPoint' and type(matcher.matcher).__name__=='LightGlue'
        evaluator.matcher=matcher
        meta.update(device=evaluator.device,matcher_class=f'{type(matcher).__module__}.{type(matcher).__name__}',
                    clip_class=type(evaluator.model).__name__,processor_class=type(evaluator.processor.image_processor).__name__,
                    projection_dim=evaluator.model.config.projection_dim,img_size=evaluator.img_size,n_kpts=evaluator.n_kpts,
                    ransac={'method':'cv2.USAC_MAGSAC','iterations':matcher.ransac_iters,'confidence':matcher.ransac_conf,'reprojection_threshold':matcher.ransac_reproj_thresh},
                    extractor_config=vars(matcher.extractor.conf),extractor_preprocess=matcher.extractor.preprocess_conf,
                    lightglue_config=vars(matcher.matcher.conf),thresholds=ROUTE_THRESHOLDS,
                    parameter_devices={'clip':str(next(evaluator.model.parameters()).device),'superpoint':str(next(matcher.extractor.parameters()).device),'lightglue':str(next(matcher.matcher.parameters()).device)})
        save(out/'metadata.json',meta)
        captured={}
        def observer(module,inputs,result):
            captured['inputs']=[x.detach().cpu().permute(1,2,0).numpy() for x in inputs]
            captured['result']=result
        handle=matcher.register_forward_hook(observer)
        # Establish kernels/allocator before the reported warm timings.
        warm=Image.open(pairs[0]['reference']).convert('RGB')
        start=time.perf_counter();evaluator.evaluate(warm,warm,route='global');sync()
        loading['first_verification']=time.perf_counter()-start
        if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
        policies=[('global',{'route':'global'}),('local',{'route':'local'}),('dual',{'route':'dual'}),
                  ('dual_rain_vehicle',{'route':'dual','weather':'rain','occlusion':'vehicle'})]
        for index,pair in enumerate(pairs):
            try:
                source=Image.open(pair['reference']).convert('RGB')
                if pair.get('transform'):
                    candidate=transformed(source,pair['transform']);path=out/'diagnostic-inputs'/(pair['id']+'.png');candidate.save(path)
                else:
                    path=Path(pair['candidate']);candidate=Image.open(path).convert('RGB')
                images[pair['id']]=(source,candidate)
                start=time.perf_counter();geo=evaluator._compute_s_geo(source,candidate);sync();geo_seconds=time.perf_counter()-start
                result=captured['result'];viz_inputs=captured['inputs']
                start=time.perf_counter();div=evaluator._compute_s_div(source,candidate);sync();div_seconds=time.perf_counter()-start
                stat={key:len(result[key]) for key in ['all_kpts0','all_kpts1','matched_kpts0','inlier_kpts0']}
                assert result['num_inliers']==stat['inlier_kpts0']
                expected=stat['inlier_kpts0']/stat['matched_kpts0'] if stat['matched_kpts0'] else 0
                assert abs(geo-expected)<1e-8
                if pair['kind']=='identity control':
                    assert abs(div)<1e-5 and geo>0.99, f'Identity invariant failed: {geo}, {div}'
                row={'index':index+1,**pair,'reference_sha256':digest(pair['reference']),
                     'evaluated_candidate':str(path),'candidate_sha256':digest(path),
                     's_geo':geo,'s_div':div,'keypoints_reference':stat['all_kpts0'],'keypoints_candidate':stat['all_kpts1'],
                     'tentative_matches':stat['matched_kpts0'],'inliers':stat['inlier_kpts0'],
                     'matcher':meta['matcher_class'],'geometry_seconds':geo_seconds,'appearance_seconds':div_seconds,
                     'policies':{},'warm_verification_seconds':[]}
                # Invoke the unchanged production policy with real inference for every
                # route, including the existing rain+vehicle Dual exception.
                for name,entry in policies:
                    start=time.perf_counter();evaluation=evaluator.evaluate(source,candidate,entry=entry);sync()
                    row['warm_verification_seconds'].append(time.perf_counter()-start)
                    row['policies'][name]=asdict(evaluation)
                    assert abs(evaluation.s_geo-geo)<1e-6 and abs(evaluation.s_div-div)<1e-6, 'Scores changed across repeated route checks'
                row['warm_verification_median_seconds']=statistics.median(row['warm_verification_seconds'])
                records.append(row)
                arrays={k:v for k,v in result.items() if k not in ['all_desc0','all_desc1'] and v is not None}
                np.savez_compressed(out/'match-arrays'/(pair['id']+'.npz'),**arrays)
                plot_correspondences(out/'correspondences'/(pair['id']+'.png'),viz_inputs,result,pair['id'])
                with (out/'results.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
                print(f'{pair["id"]}: geo={geo:.5f} div={div:.5f} inliers={stat["inlier_kpts0"]}/{stat["matched_kpts0"]} accepted={[k for k,v in row["policies"].items() if v["passed"]]}',flush=True)
            except Exception as exc:
                errors.append({'pair':pair['id'],'error':f'{type(exc).__name__}: {exc}'})
                print(errors[-1],flush=True)
        handle.remove()
        if torch.cuda.is_available():
            meta['torch_peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
            meta['torch_peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
        if records:
            fields=['index','id','kind','s_geo','s_div','keypoints_reference','keypoints_candidate','tentative_matches','inliers','matcher','geometry_seconds','appearance_seconds','warm_verification_median_seconds']
            with (out/'results.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields+[f'{p}_{k}' for p,_ in policies for k in ['geo_ok','div_ok','passed']]);writer.writeheader()
                for r in records:
                    flat={k:r[k] for k in fields}
                    flat.update({f'{p}_{k}':r['policies'][p][k] for p,_ in policies for k in ['geo_ok','div_ok','passed']});writer.writerow(flat)
            plot_summary(out,records,images,ROUTE_THRESHOLDS)
    except Exception as exc:
        errors.append({'stage':'initialization_or_plotting','error':f'{type(exc).__name__}: {exc}'})
        import traceback;traceback.print_exc()
    finally:
        peak=monitor.finish();save(out/'metadata.json',meta)
        times=[t for r in records for t in r['warm_verification_seconds']]
        summary={'pairs_requested':len(pairs),'pairs_completed':len(records),'errors':errors,'model_loading_seconds':loading,
                 'warm_pair_median_seconds':statistics.median(times) if times else None,
                 'warm_pair_range_seconds':[min(times),max(times)] if times else None,
                 'sampled_systemwide_peaks':peak,'resource_baseline':monitor.samples[0] if monitor.samples else None,
                 'resource_samples':len(monitor.samples),'no_mock_inference':True}
        save(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    return int(bool(errors) or len(records)!=len(pairs))


if __name__=='__main__':
    raise SystemExit(main())
