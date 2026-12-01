"""Static candidate-marked VLM grounding; no simulator or robot imports."""
import os,sys,json,hashlib,zipfile,traceback,re,time
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
H=Path.home(); B=Path.cwd()/'outputs/b409_mujoco'; O=B/('B422_02_'+datetime.now().strftime('%Y%m%d_%H%M%S')); O.mkdir(parents=True)
ZIP=H/'B422_02_RESULTS.zip'; MODEL='HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
S=dict(stage='B422.02',status='STARTED',scope='static marked-image diagnostic; no autonomous detection or physical placement',results=[],physics_steps=0,hardware=False,training=False)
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

    centers=[(290,300),(345,210)]
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',34)
    prompts={
        'left':['Which marked container is farther left in the image?',
                'Place the object in the container on the left side of the image. Which label is the destination?'],
        'right':['Which marked container is farther right in the image?',
                 'Place the object in the container on the right side of the image. Which label is the destination?']}
    cases=[]
    for mode in ('synthetic','crop_mono','crop_color'):
        for mirror in (False,True):
            for swap in (False,True):
                if mode=='synthetic':
                    img=Image.new('RGB',(640,480),(225,225,225))
                    pts=[(170,240),(470,240)]
                    dr=ImageDraw.Draw(img)
                    for x,y in pts:
                        dr.rectangle((x-85,y-65,x+85,y+65),outline='black',width=5)
                    if mirror: img=ImageOps.mirror(img); pts=[(639-x,y) for x,y in pts]
                else:
                    img=ImageOps.mirror(base) if mirror else base.copy()
                    pts=[(639-x,y) if mirror else (x,y) for x,y in centers]
                    # Same crop for both label assignments; retain both candidates.
                    box=(min(x for x,y in pts)-95,105,max(x for x,y in pts)+95,395)
                    img=img.crop(box)
                    pts=[(x-box[0],y-box[1]) for x,y in pts]
                    scale=2
                    img=img.resize((img.width*scale,img.height*scale),Image.Resampling.BICUBIC)
                    pts=[(x*scale,y*scale) for x,y in pts]
                labels=['B','A'] if swap else ['A','B']
                dr=ImageDraw.Draw(img)
                for (x,y),label in zip(pts,labels):
                    fill=('#ffdf32' if label=='A' else '#67e8f9') if mode=='crop_color' else 'white'
                    dr.ellipse((x-25,y-25,x+25,y+25),fill=fill,outline='black',width=3)
                    dr.text((x,y),label,font=font,anchor='mm',fill='black')
                key=f'{mode}_mirror{int(mirror)}_swap{int(swap)}'
                img.save(O/(key+'.png'))
                ordered=sorted(zip(pts,labels),key=lambda t:t[0][0])
                for side,qs in prompts.items():
                    for i,q in enumerate(qs):
                        # Blank is matched in size, prompt and expected label.
                        for blank in (False,True):
                            cases.append(dict(mode=mode,image=key,mirror=mirror,swap=swap,side=side,
                                paraphrase=i,prompt=q+' Reply with exactly A or B.',
                                expected=ordered[side=='right'][1],blank=blank))
    S['cases']=len(cases)
    S['candidate_centers_px']=centers
    S['scope']='candidate-assisted static diagnostic; synthetic and cropped image variants are not independent scenes'
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    path=Path(os.environ['HF_HUB_CACHE'])/'models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/4cde9d208e19519c36917aa170fffc7e381aa0ad'
    assert path.is_dir() and list(path.glob('*.safetensors')),str(path)
    S['model_snapshot']=str(path)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    processor=AutoProcessor.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,dtype=dtype).to(device).eval()
    S['device']=device
    tokenizer=processor.tokenizer
    token_groups={}
    for label in ('A','B'):
        ids=set()
        for form in (label,' '+label,'\n'+label):
            seq=tokenizer.encode(form,add_special_tokens=False)
            if len(seq)==1 and tokenizer.decode(seq).strip()==label: ids.add(seq[0])
        assert ids, label
        token_groups[label]=sorted(ids)
    assert not set(token_groups['A']) & set(token_groups['B'])
    S['label_token_ids']=token_groups
    # Identical blank inputs are evaluated once and reused; no claim of independent trials.
    blank_cache={}
    for case in cases:
        img=Image.open(O/(case['image']+'.png')).convert('RGB')
        if case['blank']: img=Image.new('RGB',img.size,(127,127,127))
        key=(img.size,case['prompt'])
        cached=case['blank'] and key in blank_cache
        if cached:
            result=blank_cache[key]
        else:
            messages=[{'role':'user','content':[{'type':'image','image':img},{'type':'text','text':case['prompt']}]}]
            inputs=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt')
            inputs={k:v.to(device=device,dtype=dtype) if torch.is_floating_point(v) else v.to(device) for k,v in inputs.items()}
            with torch.inference_mode():
                gen=model.generate(**inputs,do_sample=False,max_new_tokens=12,return_dict_in_generate=True,output_scores=True)
            raw=processor.batch_decode(gen.sequences[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
            match=re.fullmatch(r'([AB])[.!]?',raw.upper())
            pred=match.group(1) if match else None
            logits=gen.scores[0][0].float()
            logmass=torch.stack([torch.logsumexp(logits[token_groups[l]],dim=0) for l in ('A','B')])
            assert torch.isfinite(logmass).all(), 'nonfinite candidate token scores'
            probs=torch.softmax(logmass,dim=0).cpu().tolist()
            mass=float(torch.exp(torch.logsumexp(logmass,dim=0)-torch.logsumexp(logits,dim=0)).cpu())
            result=dict(raw=raw,prediction=pred,score_prediction=('A' if probs[0]>probs[1] else 'B' if probs[1]>probs[0] else None),
                        conditional_A=probs[0],conditional_B=probs[1],first_token_AB_mass=mass)
            if case['blank']: blank_cache[key]=result
        r=dict(case,**result,blank_cache_reused=bool(cached))
        r['correct']=r['prediction']==r['expected']; r['score_correct']=r['score_prediction']==r['expected']
        S['results'].append(r)
        print(json.dumps(r),flush=True)
        (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    S['metrics']={}
    for mode in ('synthetic','crop_mono','crop_color'):
        for blank in (False,True):
            rows=[r for r in S['results'] if r['mode']==mode and r['blank']==blank]
            S['metrics'][mode+('_blank' if blank else '_real')]=dict(total=len(rows),
                generation_correct=sum(r['correct'] for r in rows),score_correct=sum(r['score_correct'] for r in rows),
                generation_A=sum(r['prediction']=='A' for r in rows),score_A=sum(r['score_prediction']=='A' for r in rows),
                invalid=sum(r['prediction'] is None for r in rows))
    S['status']='PROBE_COMPLETE'
    print('METRICS',json.dumps(S['metrics'],indent=2))
except Exception as e:
    S.update(status='BLOCKED',error=repr(e)); (O/'error.txt').write_text(traceback.format_exc()); traceback.print_exc()
finally:
    S['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p)==h for p,h in protected.items())
    (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z:
        for p in O.iterdir():
            if p.is_file(): z.write(p,p.name)
        z.write(Path(__file__),'run.py')
    print('FINAL',S['status'],'METRICS',S.get('metrics'),'FROZEN',S['frozen_unchanged'],'UPLOAD',ZIP)
