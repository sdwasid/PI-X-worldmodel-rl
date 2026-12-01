"""Simulation-only paired symbolic language routing with a shared grasp prefix.
No new grasp synthesis or learned language routing.
"""
import os, ast, json, hashlib, types, time, traceback, zipfile
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares, lsq_linear
assert os.environ.get('ACTIVE_SCALE') == '0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/'B421_06_2'; OUT.mkdir(exist_ok=True)
MAX_SECONDS=180.; MAX_PROBES=45000; MAX_COMMITS=1500
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protected={}
for rel,h in {
'B421_04_10/run.py':'3691a5de2b0bd313d637cf624d3ef20c4ddb588846b5b1b1a7202a5f13442fcf',
'B421_04_7/run.py':'66c076e1dbeef988f268641efdbd33fb716e5b8d6d5c783462b9f850472de4d6',
'B421_04_7/B421_04_7_FINAL.json':'2a006ac68601db8783d0c75b11cc932063e9e8d9de979fff990db1958a852b5c',
'B421_04_7/EP18_right_CONTAINED_LOWER_placement_trace.json':'12c047d6638a419075376508e8959a9ee4bd94191eeeeb762707b505ccf0ed5b'}.items():
    p=B/rel; assert sha(p)==h,rel; protected[p]=h
# Import the same definitions as the preceding placement experiment.
p=B/'B411_02/run.py'; text=p.read_text(); anchor="\nsummary={'stage':'B411.02'"; assert text.count(anchor)==1
old=types.ModuleType('b421_grasp_defs'); exec(compile(text.split(anchor)[0],str(p),'exec'),old.__dict__)
protected.update(old.protected)
for snap,trace in old.CFG.values():
    for rel in (snap,trace): protected[B/rel]=sha(B/rel)

for rel,h in {'B421_05_2/run.py':'bdeaf81b69d08e485fdcdb653d923b7cbd60e4e35eb500d25c63191630ed6dab', 'B421_05_2/B421_05_2_FINAL.json':'a70a766955dace474c4f8bc9fd45143181f5e998dfb77a78921c7d61343c65a1'}.items():
    p=B/rel; assert sha(p)==h,rel; protected[p]=h


import random
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_DATASETS_OFFLINE']='1'
import torch
import torch.nn.functional as F
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import load_pretrained_policy_processors
CKPT=Path.cwd()/'outputs/b398_vla/b398_3_finetune/B398_3_6_SMOLVLA_1000/checkpoints/001000/pretrained_model'
prior=B/'B421_06_1'
for rel in ('run.py','COMMON_STATE.npz','B421_06_1_FINAL.json','EP18_common_left_GLOBAL_VIA_execute_placement_trace.json','EP18_common_right_CONTAINED_LOWER_execute_placement_trace.json'):
    p=prior/rel
    protected[p]=sha(p)
for p in CKPT.iterdir():
    if p.is_file(): protected[p]=sha(p)
summary=dict(stage='B421.06.2',status='STARTED',scope='static learned VLA action probes; no goal selection or physical execution',active_scale=0.,hardware=False,physics_steps=0,results=[])
def save():
    p=OUT/'B421_06_2_FINAL.json'; t=p.with_suffix('.tmp')
    t.write_text(json.dumps(summary,indent=2)); t.replace(p)
def fingerprint(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
renderer=None
try:
    prior_report=json.loads((prior/'B421_06_1_FINAL.json').read_text())
    assert prior_report['status']=='PAIRED_SYMBOLIC_PASS' and prior_report['pass_count']==2
    with np.load(prior/'COMMON_STATE.npz',allow_pickle=False) as archive:
        common=archive['placement_start'].copy()
    assert fingerprint(common)==prior_report['common_state_sha256']=='62de5336c78066d373ebaaa9e48095d1c21fd2c73fdb91f7595c515a70e0bcd0'
    # Case constructor may internally replay the recorded grasp prefix.
    c=old.Case(18); m=c.m; d=mujoco.MjData(m)
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(m,d,common,spec); mujoco.mj_forward(m,d)
    restored=np.empty(mujoco.mj_stateSize(m,spec),dtype=np.float64)
    mujoco.mj_getState(m,d,restored,spec); assert np.array_equal(restored,common)
    state=np.rad2deg(d.qpos[c.q]).astype(np.float32)
    lo,hi=m.actuator_ctrlrange[c.a[5]]
    state[5]=np.clip((d.qpos[c.q[5]]-lo)/(hi-lo)*100,0,100)
    assert state.shape==(6,) and np.isfinite(state).all()
    renderer=mujoco.Renderer(m,height=480,width=640)
    imgs={}
    for name in ('front','wrist'):
        renderer.update_scene(d,camera=name+'_cam')
        imgs[name]=renderer.render().copy()
    np.savez_compressed(OUT/'OBSERVATION.npz',state=state,**imgs)
    summary['observation_hashes']={k:fingerprint(v) for k,v in dict(state=state,**imgs).items()}
    summary['common_state_sha256']=fingerprint(common)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    summary['device']=device
    policy=SmolVLAPolicy.from_pretrained(str(CKPT),local_files_only=True).to(device).eval()
    pre,post=load_pretrained_policy_processors(str(CKPT),preprocessor_overrides={'device_processor':{'device':device}})
    def query(task,seed,blank=False):
        policy.reset()
        batch={'observation.state':torch.as_tensor(state.copy(),dtype=torch.float32).reshape(1,6),'task':task}
        for i,name in enumerate(('front','wrist'),1):
            img=np.zeros_like(imgs[name]) if blank else imgs[name]
            x=torch.from_numpy(np.ascontiguousarray(img.transpose(2,0,1))).float()/255.
            batch[f'observation.images.camera{i}']=F.interpolate(x.unsqueeze(0),size=(256,256),mode='bilinear',align_corners=False).contiguous()
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        with torch.inference_mode(): a=post(policy.select_action(pre(batch)))
        a=torch.as_tensor(a).detach().cpu().numpy().reshape(-1).astype(float)
        assert a.shape==(6,) and np.isfinite(a).all()
        return a
    L='Pick up the object and place it on the left.'
    R='Pick up the object and place it on the right.'
    for seed in (421061,421062,421063):
        vals={k:query(t,seed,b) for k,t,b in [('left',L,False),('right',R,False),('left_repeat',L,False),('right_repeat',R,False),('left_blank',L,True),('right_blank',R,True)]}
        repeat=max(float(np.max(np.abs(vals[k]-vals[k+'_repeat']))) for k in ('left','right'))
        diff=float(np.max(np.abs(vals['left']-vals['right'])))
        visual={k:float(np.max(np.abs(vals[k]-vals[k+'_blank']))) for k in ('left','right')}
        row=dict(seed=seed,actions={k:v.tolist() for k,v in vals.items()},repeat_max_abs=repeat,language_max_abs=diff,visual_max_abs=visual,language_above_repeat=bool(diff>max(1e-5,10*repeat)),repeat_pass=bool(repeat<=1e-5))
        summary['results'].append(row); save()
        print('PROBE',json.dumps(row),flush=True)
    mujoco.mj_getState(m,d,restored,spec)
    summary['probe_state_unchanged']=bool(np.array_equal(restored,common))
    summary['repeat_pass_count']=sum(r['repeat_pass'] for r in summary['results'])
    summary['language_effect_count']=sum(r['language_above_repeat'] for r in summary['results'])
    summary['status']='LANGUAGE_ACTION_EFFECT_PASS' if summary['repeat_pass_count']==3 and summary['language_effect_count']==3 and summary['probe_state_unchanged'] else 'PROBE_INCONCLUSIVE'
except Exception as e:
    summary.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    if renderer is not None: renderer.close()
    summary['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items())
    # No physics steps during the actual static probe; Case setup is separate.
    summary.pop('physics_steps',None)
    summary['probe_physics_steps']=0
    save()
    print('FINAL',summary['status'],'REPEAT',summary.get('repeat_pass_count'),'LANGUAGE',summary.get('language_effect_count'),'FROZEN',summary['frozen_unchanged'],flush=True)
    assert summary['frozen_unchanged']
