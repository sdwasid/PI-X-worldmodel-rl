"""Static zero-shot container localization. No simulator or robot imports."""
import os, json, zipfile, hashlib, traceback, io, math
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageOps, ImageEnhance
import numpy as np
H=Path.home(); B=Path.cwd()/'outputs/b409_mujoco'
O=B/('B422_03_2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); O.mkdir(parents=True)
ZIP=H/'B422_03_2_RESULTS.zip'; MODEL='google/owlv2-base-patch16-ensemble'
S=dict(stage='B422.03.2',status='STARTED',hardware=False,physics_steps=0,training=False,results=[],scope='one frozen rendered image and 2D transformations; approximate manual reference centers for evaluation only')
protected={}
def sha(b):return hashlib.sha256(b).hexdigest()
def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); inter=x*y
    return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
try:
    assert os.environ.get('ACTIVE_SCALE')=='0.0'
    assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
    with zipfile.ZipFile(H/'B421_07_FINAL_EVIDENCE.zip') as z:
        manifest=json.loads(z.read('MANIFEST.json'))
        for r in manifest:
            assert sha(z.read(r['archive']))==r['sha256'],r['archive']
            if r['archive'].startswith('experiments/'):
                p=B/r['archive'].removeprefix('experiments/'); assert sha(p.read_bytes())==r['sha256'],str(p); protected[p]=r['sha256']
        with np.load(io.BytesIO(z.read('experiments/B421_06_2/OBSERVATION.npz')),allow_pickle=False) as a: front=a['front'].copy()
    S['verified_manifest_files']=len(manifest)
    assert front.shape==(480,640,3) and front.dtype==np.uint8
    base=Image.fromarray(front); base.save(O/'original.png')
    refs=[(290,300),(345,210)]
    groups={
        "container_original":["a transparent rectangular plastic container","a clear plastic storage box","an open rectangular tray"],
        "container_simple":["box","plastic container","tray","transparent box","rectangular bin"],
        "robot_control":["a yellow robotic arm","robot arm"],
    }
    S.update(groups=groups,nms_iou=.45,reference_tolerance_px=45,reference_centers_px=refs,
             scope="single frozen image; exploratory threshold sweep, not independent validation")
    import torch
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    from huggingface_hub import hf_hub_download
    revision='cfd3195ba4ea9592eec887ded089f4c08eff231d'
    # Resolve a required cached file, not the entire repository snapshot.
    config_file=Path(hf_hub_download(MODEL,'config.json',revision=revision,local_files_only=True))
    snap=str(config_file.parent)
    assert (Path(snap)/'model.safetensors').is_file() or (Path(snap)/'model.safetensors.index.json').is_file(), 'CACHED_SAFETENSORS_MISSING'
    print('LOCAL_MODEL_SNAPSHOT',snap,flush=True)
    S['model_snapshot']=snap
    proc=Owlv2Processor.from_pretrained(snap,local_files_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'; S['device']=device
    model=Owlv2ForObjectDetection.from_pretrained(snap,local_files_only=True,use_safetensors=True).to(device).eval()
    # Crop selected for workspace coverage, not individual target locations.
    crop=(100,90,485,440)
    crop_img=base.crop(crop)
    crop_refs=[(x-crop[0],y-crop[1]) for x,y in refs]
    cases=[
        ('original',base,refs),
        ('mirror',ImageOps.mirror(base),[(639-x,y) for x,y in refs]),
        ('crop',crop_img,crop_refs),
        ('crop_mirror',ImageOps.mirror(crop_img),[(crop_img.width-1-x,y) for x,y in crop_refs]),
        ('blank',Image.new('RGB',base.size,(127,127,127)),[]),
        ('blank_crop',Image.new('RGB',crop_img.size,(127,127,127)),[]),
    ]
    thresholds=[.10,.05,.02,.01,.005,.001]
    def nms(rows):
        kept=[]
        for r in sorted(rows,key=lambda r:r['score'],reverse=True):
            if all(iou(r['box'],q['box'])<.45 for q in kept):kept.append(r)
        return kept
    def evaluate(rows,truth,t):
        kept=nms([r for r in rows if r['score']>=t])
        selected=None; errors=None
        if len(kept)==2:
            centers=sorted([r['center'] for r in kept])
            if centers[1][0]-centers[0][0]>=20:
                selected=centers
        if truth and selected:
            errors=[math.dist(a,b) for a,b in zip(selected,sorted(truth))]
        return dict(threshold=t,count=len(kept),selected=selected,center_errors_px=errors,
                    pair_correct=bool(errors is not None and max(errors)<=45),
                    blank_rejected=(selected is None) if not truth else None)
    for name,img,truth in cases:
        img.save(O/(name+'.png'))
        for group,queries in groups.items():
            # Run each query independently: retain scores before any thresholding.
            rows=[]; stats=[]
            for query in queries:
                inputs=proc(text=[[query]],images=img,return_tensors='pt').to(device)
                with torch.inference_mode(): output=model(**inputs)
                logits=output.logits.float()
                assert torch.isfinite(logits).all().item(), 'NONFINITE_LOGITS'
                scores=logits.sigmoid()
                result=proc.post_process_grounded_object_detection(
                    output,threshold=0.,target_sizes=torch.tensor([[img.height,img.width]],device=device),text_labels=[[query]])[0]
                candidates=[]
                for box,score in zip(result['boxes'].cpu().tolist(),result['scores'].cpu().tolist()):
                    if not all(math.isfinite(x) for x in box+[score]):continue
                    x1,y1,x2,y2=box
                    box=[max(0,x1),max(0,y1),min(img.width,x2),min(img.height,y2)]
                    if box[2]<=box[0] or box[3]<=box[1]:continue
                    candidates.append(dict(box=box,score=score,query=query,
                        center=[(box[0]+box[2])/2,(box[1]+box[3])/2]))
                candidates.sort(key=lambda r:r['score'],reverse=True)
                rows.extend(candidates)
                stats.append(dict(query=query,logit_shape=list(logits.shape),
                    max_score=float(scores.max()),median_score=float(scores.median()),
                    candidate_count=len(candidates),top30=candidates[:30]))
            row=dict(case=name,group=group,reference_centers=truth,query_stats=stats,
                     max_score=max(r['max_score'] for r in stats),
                     threshold_sweep=[evaluate(rows,truth,t) for t in thresholds] if group!='robot_control' else [])
            S['results'].append(row)
            vis=img.copy(); draw=ImageDraw.Draw(vis)
            for r in nms(rows)[:5]:
                draw.rectangle(r['box'],outline='lime',width=2)
                draw.text(tuple(r['box'][:2]),f"{r['score']:.4f}",fill='yellow')
            vis.save(O/(name+'_'+group+'_top5.png'))
            print(json.dumps(dict(case=name,group=group,max_score=row['max_score'],
                top_scores=[(q['query'],q['max_score']) for q in stats],
                sweep=row['threshold_sweep']),ensure_ascii=False),flush=True)
            (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    S['status']='SCORE_PROBE_COMPLETE'
    S['threshold_summary']=[]
    for group in ('container_original','container_simple'):
        for t in thresholds:
            rr=[r for r in S['results'] if r['group']==group]
            real=[next(a for a in r['threshold_sweep'] if a['threshold']==t) for r in rr if r['reference_centers']]
            blank=[next(a for a in r['threshold_sweep'] if a['threshold']==t) for r in rr if not r['reference_centers']]
            S['threshold_summary'].append(dict(group=group,threshold=t,real_pairs=sum(a['pair_correct'] for a in real),real_total=len(real),blank_rejected=sum(a['blank_rejected'] for a in blank),blank_total=len(blank)))
    print('THRESHOLD_SUMMARY',json.dumps(S['threshold_summary']),flush=True)
except Exception as e:
    S.update(status='BLOCKED',error=repr(e)); (O/'error.txt').write_text(traceback.format_exc()); traceback.print_exc()
finally:
    S['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p.read_bytes())==h for p,h in protected.items())
    (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in O.iterdir():
            if p.is_file():z.write(p,p.name)
        z.write(Path(__file__),'run.py')
    print('FINAL',S['status'],'PAIRS',S.get('pair_pass_count'),'/',S.get('pair_total'),'BLANK_REJECTED',S.get('blank_rejected'),'FROZEN',S['frozen_unchanged'],'UPLOAD',ZIP)
