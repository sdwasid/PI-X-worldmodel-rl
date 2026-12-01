"""B417.02: offline candidate interface and fail-closed command gate. No actuator I/O."""
import os, json, hashlib, traceback
from pathlib import Path
import numpy as np

B = Path('outputs/b409_mujoco')
O = B / 'B417_02'
O.mkdir(parents=True, exist_ok=True)
R = dict(stage='B417.02', status='STARTED', tests=[], hardware=False,
         physics_steps=0, hardware_deployment_verified=False,
         autonomous_joint_policy_verified=False)

def save():
    (O/'B417_02_FINAL.json').write_text(json.dumps(R, indent=2, ensure_ascii=False))

def test(name, fn):
    try:
        fn()
        R['tests'].append(dict(name=name, passed=True))
        print('PASS', name, flush=True)
    except Exception as e:
        R['tests'].append(dict(name=name, passed=False, error=repr(e)))
        print('FAIL', name, repr(e), flush=True)
    save()

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

# Explicitly candidate-only interface: no dispatch method or hardware backend.
def vector(x, shape):
    a=np.asarray(x,dtype=np.float64)
    if a.shape!=shape or not np.isfinite(a).all(): raise ValueError('INVALID_SHAPE_OR_NONFINITE')
    return a

def preview(reference, act, residual, language, lo, hi):
    if os.environ.get('ACTIVE_SCALE')!='0.0' or os.environ.get('HARDWARE_APPROVED'):
        raise PermissionError('OFFLINE_ONLY')
    ref,act,res,lang,lo,hi=[vector(x,(6,)) for x in (reference,act,residual,language,lo,hi)]
    if np.any(hi<=lo) or np.any(ref<lo) or np.any(ref>hi): raise ValueError('INVALID_REFERENCE_OR_LIMITS')
    if np.any(act<lo) or np.any(act>hi): raise ValueError('ACT_OUT_OF_RANGE')
    a=np.clip(.05*(act-ref),-np.array([.002]*5+[.0002]),np.array([.002]*5+[.0002]))
    p=np.clip(res,-1,1)*np.array([.0002]*5+[.00005])*20
    v=np.clip(lang,-np.array([.0005]*5+[.00005]),np.array([.0005]*5+[.00005]))
    candidate=np.clip(ref+a+p+v,lo,hi)
    return dict(candidate_rad=candidate.tolist(), active_rad=ref.tolist(), active_residual=[0.]*6,
                executable=False, reason='OFFLINE_PREVIEW_ONLY')

def deny(fn):
    try: fn()
    except (ValueError,PermissionError): return
    raise AssertionError('UNSAFE_INPUT_ACCEPTED')

try:
    assert os.environ.get('ACTIVE_SCALE')=='0.0' and not os.environ.get('HARDWARE_APPROVED')
    manifest=json.loads((B/'B417/B417_01_FINAL.json').read_text())
    protected={Path(n):h for n,h in manifest['files'].items()}
    for stage,folder in [('B410_26','FROZEN_EP18'),('B410_30','FROZEN_EP37')]:
        for n,h in json.loads((B/stage/(stage+'_FINAL.json')).read_text())['sha256'].items():
            protected[B/n]=h; protected[B/stage/folder/n]=h
    def verify():
        for p,h in protected.items(): assert sha(p)==h,str(p)
    test('baseline_hashes_before',verify)
    import mujoco
    m=mujoco.MjModel.from_binary_path(str(B/'B410_1/EP18_LIVE_MODEL.mjb'))
    names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
    ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in names]
    assert min(ids)>=0
    aids=[]
    for j in ids:
        a=[i for i in range(m.nu) if int(m.actuator_trntype[i])==int(mujoco.mjtTrn.mjTRN_JOINT) and int(m.actuator_trnid[i,0])==j]
        assert len(a)==1; aids.append(a[0])
    assert np.all(m.jnt_limited[ids]) and np.all(m.actuator_ctrllimited[aids])
    lo=np.maximum(m.jnt_range[ids,0],m.actuator_ctrlrange[aids,0]); hi=np.minimum(m.jnt_range[ids,1],m.actuator_ctrlrange[aids,1]); assert np.all(hi>lo)
    ref=(lo+hi)/2; zero=np.zeros(6)
    def normal():
        r=preview(ref,ref,zero,zero,lo,hi); assert r['active_rad']==ref.tolist() and r['candidate_rad']==ref.tolist() and not r['executable']
    test('zero_active_identity',normal)
    def bounded():
        r=preview(ref,hi,np.ones(6)*100,np.ones(6)*100,lo,hi); q=np.array(r['candidate_rad']); assert np.all(q>=lo) and np.all(q<=hi); assert np.any(q!=ref) and r['active_rad']==ref.tolist() and not r['executable']
    test('candidate_limits_and_zero_active',bounded)
    for label,bad in [('nan',np.full(6,np.nan)),('inf',np.full(6,np.inf)),('wrong_shape',np.zeros(5))]:
        test('reject_'+label,lambda bad=bad:deny(lambda:preview(ref,ref,bad,zero,lo,hi)))
    test('reject_reference_outside_limits',lambda:deny(lambda:preview(hi+1,ref,zero,zero,lo,hi)))
    test('reject_act_outside_limits',lambda:deny(lambda:preview(ref,hi+1,zero,zero,lo,hi)))
    test('reject_inverted_limits',lambda:deny(lambda:preview(ref,ref,zero,zero,hi,lo)))
    def env_reject(key,value):
        old=os.environ.get(key); os.environ[key]=value
        try: deny(lambda:preview(ref,ref,zero,zero,lo,hi))
        finally:
            if old is None: os.environ.pop(key,None)
            else: os.environ[key]=old
    test('reject_nonzero_active_scale',lambda:env_reject('ACTIVE_SCALE','1'))
    test('reject_hardware_authorization',lambda:env_reject('HARDWARE_APPROVED','1'))
    def pi05():
        rows=[]
        for i in (1,2):
            with np.load(B/'B415_04'/f'adapter_{i}.npz',allow_pickle=False) as z:
                x=vector(z['sim_target_bounded'],(50,6)); assert np.all(x>=lo-1e-8) and np.all(x<=hi+1e-8)
                rows.append(dict(shape=list(x.shape),executable=False,reason='PI05_EMBODIMENT_ALIGNMENT_UNVERIFIED'))
        R['pi05_candidates']=rows
    test('pi05_saved_candidates_quarantined',pi05)
    def vla():
        cap=np.array([.0005]*5+[.00005]); rows=[]
        for ep in (18,37):
            for direction in ('left','right'):
                x=np.load(B/'B412_04'/f'EP{ep:02d}_{direction}_applied_vla.npy',allow_pickle=False)
                assert x.ndim==2 and x.shape[1]==6 and len(x)>0 and np.isfinite(x).all(); assert np.all(np.abs(x)<=cap+1e-8)
                rows.append(dict(ep=ep,direction=direction,steps=len(x)))
        R['vla_saved_actions']=rows
    test('vla_saved_action_caps',vla)
    def ppo():
        from stable_baselines3 import PPO
        model=PPO.load(str(B/'B411_06/joint_ppo.zip'),device='cpu')
        assert model.observation_space.shape==(2054,) and model.action_space.shape==(6,)
        a=vector(model.predict(np.zeros(2054,dtype=np.float32),deterministic=True)[0],(6,)); assert np.all(np.abs(a)<=1+1e-7)
        R['ppo_probe']='synthetic zero observation, shape and finite output only'
    test('ppo_checkpoint_interface',ppo)
    test('baseline_hashes_after',verify)
    R['status']='OFFLINE_CONTRACT_PASS' if all(t['passed'] for t in R['tests']) else 'OFFLINE_CONTRACT_FAIL'
except Exception as e:
    R.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    R['passed']=sum(t['passed'] for t in R['tests']); R['total']=len(R['tests']); save(); print(R['status'],R['passed'],'/',R['total'],flush=True)
