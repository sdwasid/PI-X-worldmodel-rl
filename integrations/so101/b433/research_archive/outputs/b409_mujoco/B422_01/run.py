"""Static candidate-marked VLM grounding; no simulator or robot imports."""
import os,sys,json,hashlib,zipfile,traceback,re,time
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
H=Path.home(); B=Path.cwd()/'outputs/b409_mujoco'; O=B/('B422_01_'+datetime.now().strftime('%Y%m%d_%H%M%S')); O.mkdir(parents=True)
ZIP=H/'B422_01_RESULTS.zip'; MODEL='HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
S=dict(stage='B422.01',status='STARTED',scope='marked static image grounding; not autonomous detection or physical placement',results=[],physics_steps=0,hardware=False,training=False)
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protected={}
try:
    assert os.environ.get('ACTIVE_SCALE')=='0.0'
    assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
    archive=H/'B421_07_FINAL_EVIDENCE.zip'
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('MANIFEST.json'))
        for r in manifest:
            assert hashlib.sha256(z.read(r['archive'])).hexdigest()==r['sha256'],r['archive']
        for r in manifest:
            if r['archive'].startswith('experiments/'):
                p=B/r['archive'].removeprefix('experiments/')
                assert sha(p)==r['sha256'],str(p); protected[p]=r['sha256']
        import io
        with np.load(io.BytesIO(z.read('experiments/B421_06_2/OBSERVATION.npz')),allow_pickle=False) as a: front=a['front'].copy()
    S['verified_manifest_files']=len(manifest)
    assert front.shape==(480,640,3) and front.dtype==np.uint8
    base=Image.fromarray(front); base.save(O/'original.png')
    # Manually identified candidate centers on the archived image, not learned detection.
    centers=[(290,300),(345,210)]
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',28)
    prompts={'left':['Which marked container is farther left in the image?','Place the object in the container on the left side of the image. Which label is the destination?'], 'right':['Which marked container is farther right in the image?','Place the object in the container on the right side of the image. Which label is the destination?']}
    cases=[]
    for mirror in (False,True):
        for swap in (False,True):
            img=ImageOps.mirror(base) if mirror else base.copy()
            points=[(639-x,y) if mirror else (x,y) for x,y in centers]
            labels=['B','A'] if swap else ['A','B']
            draw=ImageDraw.Draw(img)
            for (x,y),label in zip(points,labels):
                draw.ellipse((x-21,y-21,x+21,y+21),fill='white',outline='black',width=3)
                draw.text((x,y),label,font=font,anchor='mm',fill='black')
            key=f'mirror{int(mirror)}_swap{int(swap)}'; img.save(O/(key+'.png'))
            ordered=sorted(zip(points,labels),key=lambda t:t[0][0])
            for side,qs in prompts.items():
                expected=ordered[side=='right'][1]
                for i,q in enumerate(qs):
                    for blank in (False,True):
                        cases.append(dict(image=key,mirror=mirror,swap=swap,side=side,paraphrase=i,prompt=q+' Reply with exactly A or B.',expected=expected,blank=blank))
    S['cases']=len(cases); S['candidate_centers_px']=centers
    # Existing independent cache, download full original VLM weights (not ACT/SmolVLA).
    from huggingface_hub import snapshot_download
    cache=Path(os.environ['HF_HUB_CACHE']).resolve(); assert cache.is_relative_to(H.resolve())
    try:
        path=snapshot_download(MODEL,cache_dir=str(cache),local_files_only=True)
        assert list(Path(path).glob('*.safetensors'))
    except Exception:
        path=snapshot_download(MODEL,cache_dir=str(cache),allow_patterns=['*.json','*.txt','*.model','*.jinja','*.tiktoken','*.safetensors'],max_workers=2)
    S['model_snapshot']=str(path)
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    device='cuda' if torch.cuda.is_available() else 'cpu'; dtype=torch.float16 if device=='cuda' else torch.float32
    processor=AutoProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,trust_remote_code=False,dtype=dtype).to(device).eval()
    S['device']=device
    for case in cases:
        img=Image.new('RGB',base.size,(127,127,127)) if case['blank'] else Image.open(O/(case['image']+'.png')).convert('RGB')
        messages=[{'role':'user','content':[{'type':'image','image':img},{'type':'text','text':case['prompt']}]}]
        inputs=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt')
        inputs={k:v.to(device=device,dtype=dtype) if torch.is_floating_point(v) else v.to(device) for k,v in inputs.items()}
        with torch.inference_mode(): ids=model.generate(**inputs,do_sample=False,max_new_tokens=12)
        raw=processor.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
        match=re.fullmatch(r'([AB])[.!]?',raw.upper()); pred=match.group(1) if match else None
        r=dict(case,raw=raw,prediction=pred,correct=pred==case['expected']); S['results'].append(r); print(json.dumps(r),flush=True)
        (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    for key,blank in [('real',False),('blank',True)]:
        rows=[r for r in S['results'] if r['blank']==blank]; S[key]=dict(correct=sum(r['correct'] for r in rows),total=len(rows),invalid=sum(r['prediction'] is None for r in rows))
    S['status']='PROBE_COMPLETE'
except Exception as e:
    S.update(status='BLOCKED',error=repr(e)); (O/'error.txt').write_text(traceback.format_exc()); traceback.print_exc()
finally:
    S['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p)==h for p,h in protected.items())
    (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in O.iterdir():
            if p.is_file(): z.write(p,p.name)
        z.write(Path(__file__),'run.py')
    print('FINAL',S['status'],'REAL',S.get('real'),'BLANK',S.get('blank'),'FROZEN',S['frozen_unchanged'],'UPLOAD',ZIP)
