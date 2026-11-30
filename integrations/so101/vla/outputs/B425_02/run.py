#!/usr/bin/env python3
import os, sys, json, struct, zipfile, subprocess, traceback, time
from pathlib import Path
from collections import Counter
H=Path.home(); ROOT=H/'Projects/SO101-ACT-Residual-PPO'; OUT=ROOT/'outputs/B425_02'; OUT.mkdir(parents=True,exist_ok=True)
CK=ROOT/'outputs/b398_vla/b398_3_finetune/B398_3_6_SMOLVLA_1000/checkpoints/001000/pretrained_model'
DATA=H/'.cache/huggingface/lerobot/local/so101_pick_place_left_to_right_final75'
PI=Path(__import__('os').environ['SO101_PI05_MODEL'])
for k,v in {'ACTIVE_SCALE':'0.0','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false','HF_DATASETS_OFFLINE':'1'}.items(): os.environ[k]=v
for k in list(os.environ):
    if 'APPROVED' in k and ('HARDWARE' in k or 'SO101' in k): os.environ.pop(k)
def save(n,d):
    p=OUT/n; t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)); t.replace(p)
def pi_audit():
    p=PI/'model.safetensors'; r={'path':str(p),'loaded':False,'inference':False,'status':'DEFERRED_RESOURCE_RISK'}
    try:
        with p.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0]; assert 0<n<32*1024**2; header=json.loads(f.read(n))
        entries=[v for k,v in header.items() if k!='__metadata__']; end=max(v['data_offsets'][1] for v in entries)
        spans=sorted(tuple(v['data_offsets']) for v in entries); cursor=0
        for a,b in spans:
            assert a==cursor and b>=a; cursor=b
        r.update(file_bytes=p.stat().st_size,header_size_match=p.stat().st_size==8+n+end,tensors=len(entries),dtype_counts=dict(Counter(v['dtype'] for v in entries)),dtype_bytes={dt:sum(v['data_offsets'][1]-v['data_offsets'][0] for v in entries if v['dtype']==dt) for dt in set(v['dtype'] for v in entries)},config=json.loads((PI/'config.json').read_text()),files=[x.name for x in PI.iterdir()])
    except Exception as e: r['error']=repr(e)
    save('PI05_AUDIT.json',r)
def worker():
    # Refuse inference without an effective cgroup v2 memory ceiling.
    cg=next(x.split(':',2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    cp=Path('/sys/fs/cgroup')/cg.lstrip('/'); lim=(cp/'memory.max').read_text().strip(); sw=(cp/'memory.swap.max').read_text().strip()
    assert lim!='max' and int(lim)<=6*1024**3 and sw!='max' and int(sw)<=512*1024**2, 'RESOURCE_LIMIT_NOT_ACTIVE'
    import torch, numpy as np
    from safetensors.torch import load_file
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    try: from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError: from lerobot.datasets import LeRobotDataset
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available(); free,total=torch.cuda.mem_get_info(); assert free>=5*1024**3,'GPU_MEMORY_LOW'
    cfg=json.loads((CK/'config.json').read_text()); assert cfg['type']=='smolvla' and cfg['chunk_size']==50 and cfg['max_action_dim']==32
    model=SmolVLAPolicy.from_pretrained(str(CK),local_files_only=True).to('cuda').eval()
    pre,post=make_pre_post_processors(model.config,pretrained_path=str(CK))
    ds=LeRobotDataset(repo_id='local/so101_pick_place_left_to_right_final75',root=DATA)
    info=json.loads((DATA/'meta/info.json').read_text()); names=info['features']['action']['names']; assert names==['shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos','wrist_roll.pos','gripper.pos']
    assert info['features']['observation.state']['names']==names
    stats=load_file(str(CK/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')); mean=stats['action.mean'].reshape(6); std=stats['action.std'].reshape(6)
    assert torch.isfinite(mean).all() and torch.isfinite(std).all() and (std>0).all()
    # Observed dataset envelope is diagnostic, not a certified hardware safety limit.
    statfile=DATA/'meta/stats.json'; env=json.loads(statfile.read_text())['action'] if statfile.exists() else None
    prompts={'original':'Move the tissue from the left container to the right container','repeat':'Move the tissue from the left container to the right container','reverse':'Move the tissue from the right container to the left container','pick':'Pick up the tissue','paraphrase':'Transfer the tissue from the left box into the right box'}
    rows=[]; arrays={}; samples=[0,len(ds)//3,2*len(ds)//3];
    for idx in samples:
        s=ds[idx]; state=s['observation.state'].detach().cpu(); assert state.shape==(6,) and torch.isfinite(state).all()
        obs={k:s[k] for k in ('observation.images.front','observation.images.wrist','observation.state')}
        for key in ('observation.images.front','observation.images.wrist'): assert obs[key].ndim==3 and torch.isfinite(obs[key]).all()
        for seed in (17,43):
            noise=torch.randn((1,50,32),generator=torch.Generator().manual_seed(seed))
            group={}; tokens={}
            for label,text in prompts.items():
                torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); model.reset()
                batch=pre({**{k:v.clone() for k,v in obs.items()},'task':text})
                lang={k:v.detach().cpu().tolist() for k,v in batch.items() if 'language' in k and isinstance(v,torch.Tensor)}
                assert lang,'LANGUAGE_TOKENS_NOT_FOUND'
                tokens[label]=lang
                start=time.monotonic()
                with torch.inference_mode(): raw=model.predict_action_chunk(batch,noise=noise.clone()); act=post(raw.clone())
                torch.cuda.synchronize(); elapsed=time.monotonic()-start
                raw=raw.detach().float().cpu(); act=act.detach().float().cpu(); assert raw.shape==act.shape==(1,50,6) and torch.isfinite(act).all() and torch.isfinite(raw).all()
                err=float((act-(raw*std+mean)).abs().max()); group[label]=act.numpy()[0]; arrays[f'{idx}_{seed}_{label}']=group[label]; arrays[f'{idx}_{seed}_{label}_raw']=raw.numpy()[0]
                jump=np.abs(np.diff(group[label],axis=0)); first=np.abs(group[label][0]-state.numpy())
                outside=None if env is None else int(((group[label]<np.asarray(env['min']))|(group[label]>np.asarray(env['max']))).sum())
                rows.append({'index':idx,'seed':seed,'prompt':label,'seconds':elapsed,'postprocessor_formula_max_error':err,'max_adjacent_jump_by_joint':jump.max(axis=0).tolist(),'first_action_gap_by_joint':first.tolist(),'outside_dataset_envelope_components':outside,'min_by_joint':group[label].min(axis=0).tolist(),'max_by_joint':group[label].max(axis=0).tolist()})
                save('PREDICTIONS.json',rows); print(idx,seed,label,flush=True)
            comp={label:{'mae_vs_original':float(np.abs(group[label]-group['original']).mean()),'max_vs_original':float(np.abs(group[label]-group['original']).max()),'tokens_equal_original':tokens[label]==tokens['original']} for label in prompts if label!='original'}
            save(f'COMPARE_{idx}_{seed}.json',{'index':idx,'seed':seed,'comparisons':comp,'tokens':tokens})
            np.savez_compressed(OUT/'ACTION_CHUNKS.npz',**arrays)
    save('SMOLVLA_SUMMARY.json',{'status':'INFERENCE_COMPLETE','predictions':len(rows),'sample_indices':samples,'action_names':names,'max_formula_error':max(x['postprocessor_formula_max_error'] for x in rows),'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'unit_mapping':'dataset_order_verified; physical units and gripper-to-MuJoCo mapping not certified','safety_scope':'diagnostic continuity and observed dataset envelope only; no hardware gate invoked','hardware_connected':False,'simulation_stepped':False})
if __name__=='__main__':
    if '--worker' in sys.argv:
        try: worker()
        except Exception: (OUT/'ERROR.txt').write_text(traceback.format_exc()); raise
    else:
        pi_audit()
        # Only package this invocation's output; no stale success records.
        for p in OUT.iterdir():
            if p.name in ('ERROR.txt','PREDICTIONS.json','ACTION_CHUNKS.npz','SMOLVLA_SUMMARY.json') or p.name.startswith('COMPARE_'): p.unlink()
        mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
        rc=None
        if mem>=8*1024**3:
            cmd=['systemd-run','--user','--scope','--quiet','-p','MemoryMax=6G','-p','MemorySwapMax=512M','-p','CPUQuota=200%','timeout','--kill-after=10s','300s',sys.executable,'-u',str(Path(__file__).resolve()),'--worker']
            try: rc=subprocess.call(cmd)
            except OSError as e: (OUT/'ERROR.txt').write_text(repr(e))
        else: (OUT/'ERROR.txt').write_text('AVAILABLE_MEMORY_BELOW_8G')
        save('SUMMARY.json',{'stage':'B425.02','worker_returncode':rc,'status':'INFERENCE_COMPLETE' if rc==0 and (OUT/'SMOLVLA_SUMMARY.json').exists() else 'INCOMPLETE','pi05_inference':False,'training_started':False,'simulation_started':False,'hardware_access_attempted':False,'active_scale':0.0})
        dest=H/'B425_02_RESULTS.zip'
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for p in OUT.iterdir():
                if p.is_file() and p.suffix in ('.json','.npz','.txt'): z.write(p,p.name)
            z.write(Path(__file__).resolve(),'run.py')
        print((OUT/'SUMMARY.json').read_text()); print('ARCHIVE:',dest)
