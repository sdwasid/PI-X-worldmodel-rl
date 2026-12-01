"""Static zero-shot container localization. No simulator or robot imports."""
import os, json, zipfile, hashlib, traceback, io, math
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageOps, ImageEnhance
import numpy as np
H=Path.home(); B=Path.cwd()/'outputs/b409_mujoco'
O=B/('B422_03_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); O.mkdir(parents=True)
ZIP=H/'B422_03_RESULTS.zip'; MODEL='google/owlv2-base-patch16-ensemble'
S=dict(stage='B422.03',status='STARTED',hardware=False,physics_steps=0,training=False,results=[],scope='one frozen rendered image and 2D transformations; approximate manual reference centers for evaluation only')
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
    # Prior hand-marked reference points are evaluation-only, never passed to the detector or selection logic.
    refs=[(290,300),(345,210)]
    queries=['a transparent rectangular plastic container','a clear plastic storage box','an open rectangular tray']
    S.update(queries=queries,threshold=0.10,nms_iou=0.45,reference_tolerance_px=45,reference_centers_px=refs)
    import torch
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    from huggingface_hub import snapshot_download
    snap=snapshot_download(MODEL,allow_patterns=['*.json','*.txt','*.safetensors','*.model'],max_workers=2)
    S['model_snapshot']=snap
    assert list(Path(snap).glob('*.safetensors')),'SAFE_WEIGHTS_MISSING'
    proc=Owlv2Processor.from_pretrained(snap,local_files_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'; S['device']=device
    model=Owlv2ForObjectDetection.from_pretrained(snap,local_files_only=True,use_safetensors=True).to(device).eval()
    # Independent transforms of a single frame, not independent physical layouts.
    cases=[('original',base,refs),('mirror',ImageOps.mirror(base),[(639-x,y) for x,y in refs]),('dim',ImageEnhance.Brightness(base).enhance(.75),refs),('bright',ImageEnhance.Brightness(base).enhance(1.2),refs)]
    for dx,dy in [(-45,25),(45,-25)]:
        img=Image.new('RGB',base.size,(127,127,127)); img.paste(base,(dx,dy)); cases.append((f'shift_{dx}_{dy}',img,[(x+dx,y+dy) for x,y in refs]))
    cases.append(('blank',Image.new('RGB',base.size,(127,127,127)),[]))
    for name,img,truth in cases:
        inputs=proc(text=[queries],images=img,return_tensors='pt').to(device)
        with torch.inference_mode(): output=model(**inputs)
        result=proc.post_process_grounded_object_detection(output,threshold=S['threshold'],target_sizes=torch.tensor([[img.height,img.width]],device=device),text_labels=[queries])[0]
        raw=[]
        for box,score,label in zip(result['boxes'].cpu().tolist(),result['scores'].cpu().tolist(),result['labels'].cpu().tolist()):
            if not all(math.isfinite(x) for x in box+[score]):continue
            x1,y1,x2,y2=box; box=[max(0,x1),max(0,y1),min(img.width,x2),min(img.height,y2)]
            if box[2]<=box[0] or box[3]<=box[1]:continue
            raw.append(dict(box=box,score=score,label=int(label)))
        kept=[]
        for r in sorted(raw,key=lambda r:r['score'],reverse=True):
            if all(iou(r['box'],q['box'])<S['nms_iou'] for q in kept):kept.append(r)
        # Fail closed: exactly two distinct detections and horizontal separation are needed.
        for r in kept:
            x1,y1,x2,y2=r['box']; r['center']=[(x1+x2)/2,(y1+y2)/2]
        selected=None
        if len(kept)==2:
            ordered=sorted(kept,key=lambda r:r['center'][0])
            if ordered[1]['center'][0]-ordered[0]['center'][0]>=20:
                selected={k:r['center'] for k,r in zip(('left','right'),ordered)}
        correct=False; errors=None
        if truth and selected:
            ordered_truth=sorted(truth)
            errors=[math.dist(selected[k],t) for k,t in zip(('left','right'),ordered_truth)]
            correct=max(errors)<=S['reference_tolerance_px']
        row=dict(case=name,raw=raw,kept=kept,selected=selected,reference_centers=truth,center_errors_px=errors,pair_correct=correct,blank_rejected=(selected is None) if not truth else None)
        S['results'].append(row)
        vis=img.copy(); draw=ImageDraw.Draw(vis)
        for r in kept:
            draw.rectangle(r['box'],outline='lime',width=3); draw.text(tuple(r['box'][:2]),f"{r['score']:.2f}",fill='yellow')
        vis.save(O/(name+'_detections.png')); print(json.dumps(row),flush=True)
        (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    real=[r for r in S['results'] if r['case']!='blank']; S['pair_pass_count']=sum(r['pair_correct'] for r in real); S['pair_total']=len(real)
    S['blank_rejected']=S['results'][-1]['blank_rejected']; S['status']='DETECTION_PASS' if S['pair_pass_count']==len(real) and S['blank_rejected'] else 'DETECTION_INCOMPLETE'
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
