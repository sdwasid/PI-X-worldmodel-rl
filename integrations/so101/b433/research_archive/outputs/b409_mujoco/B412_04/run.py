"""Simulation only: language-conditioned VLA correction on frozen ACT/PPO lift baseline."""
import os,json,types,traceback,hashlib,time
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_DATASETS_OFFLINE']='1'
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B412_04'; O.mkdir(parents=True,exist_ok=True)
source=B/'B411_06/run.py'; s=source.read_text(); anchor='\n# Balanced continuation;'
assert s.count(anchor)==1
exec(compile(s.split(anchor)[0],str(source),'exec'),globals())
O=B/'B412_04'; O.mkdir(exist_ok=True)
import torch
import torch.nn.functional as F
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import load_pretrained_policy_processors
CKPT=Path.cwd()/'outputs/b398_vla/b398_3_finetune/B398_3_6_SMOLVLA_1000/checkpoints/001000/pretrained_model'
MODEL=B/'B411_06/joint_ppo.zip'
TASK='Pick up the object and place it on the right.'
summary=dict(stage='B412.04',status='STARTED',active_scale=0.,hardware=False,scope='lift only from replayed grasp; frozen reference + ACT + PPO + bounded VLA',task=TASK,results=[],language_probes=[],vla_interval=10,vla_cap_rad=[.0005]*5+[.00005])
def save():
    p=O/'B412_04_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(summary,indent=2)); t.replace(p)
save()
class Vision(h.Vision):
    def __init__(self):
        super().__init__(); self.vla=None; self.cached=None; self.calls=0; self.cached_frame=None; self.probes=[]
    def load_vla(self):
        assert CKPT.is_dir(),str(CKPT)
        self.vla=SmolVLAPolicy.from_pretrained(str(CKPT),local_files_only=True).to(self.device).eval()
        self.pre,self.post=load_pretrained_policy_processors(str(CKPT),preprocessor_overrides={'device_processor':{'device':self.device}})
    def query(self,state,imgs,task):
        self.vla.reset()
        batch={'observation.state':torch.as_tensor(state,dtype=torch.float32).reshape(1,6),'task':task}
        for i,name in enumerate(('front','wrist'),1):
            x=torch.from_numpy(np.ascontiguousarray(imgs[name].transpose(2,0,1))).float()/255.
            batch[f'observation.images.camera{i}']=F.interpolate(x.unsqueeze(0),size=(256,256),mode='bilinear',align_corners=False).contiguous()
        with torch.inference_mode():
            a=self.post(self.vla.select_action(self.pre(batch)))
        a=torch.as_tensor(a).detach().cpu().numpy().reshape(-1).astype(float)
        assert a.shape==(6,) and np.isfinite(a).all()
        return a
    def vla_target(self,c,state,imgs,frame):
        if self.cached is None or (frame%10==0 and self.cached_frame!=frame):
            targets={}
            raw={}
            for direction in ('right','left'):
                task=f'Pick up the object and place it on the {direction}.'
                action=self.query(state,imgs,task)
                raw[direction]=action
                targets[direction]=h.act_to_mujoco(action,c.m)[c.a]
            right,left=targets['right'],targets['left']
            assert np.isfinite(right).all() and np.isfinite(left).all()
            # Contrast at identical state; shared language-independent component removed.
            contrast=(right-left)*0.5
            caps=np.array([.0005]*5+[.00005])
            scaled=.01*contrast
            ratio=max(1.,float(np.max(np.abs(scaled)/caps))/.8)
            right_delta=scaled/ratio
            self.cached=right_delta if TASK.endswith('right.') else -right_delta
            self.cached_frame=frame
            self.calls+=2
            self.probes.append(dict(frame=int(frame),raw_difference=float(np.max(np.abs(raw['right']-raw['left']))),contrast_rad=contrast.tolist(),applied_candidate_rad=right_delta.tolist(),normalizer=ratio))
        return self.cached

# Preserve the exact prior guard/reward and add a separately measured bounded VLA correction.
new=defs.split('\nclass Progress',1)[0]
new=new.replace('class Hybrid(h.Env):','class Joint(Hybrid):',1)
new=new.replace('super().__init__(cases,v,"hybrid",scale); self.alpha=alpha','super().__init__(cases,v,alpha,scale); self.alpha=alpha',1)
new=new.replace('self.used=0; self.fallback=0;', 'self.applied_vla=[]; self.vla_used=0; self.max_vla_delta=0.; self.vision.cached=None; self.vision.cached_frame=None; self.vision.probes=[]; self.vision.calls=0; self.used=0; self.fallback=0;',1)
new=new.replace('delta=np.clip(a,-1,1)*self.limits*self.scale','vla=self.vision.vla_target(c,self.state,self.images,self.frame)\n        delta=np.clip(a,-1,1)*self.limits*self.scale',1)
new=new.replace('full=np.clip(hybrid+delta,c.lo,c.hi)','plain=np.clip(hybrid+delta,c.lo,c.hi)\n            vd=np.clip(vla,-np.array([.0005]*5+[.00005]),np.array([.0005]*5+[.00005]))\n            full=np.clip(plain+vd,c.lo,c.hi)',1)
new=new.replace('dp=float(np.max(np.abs(full-hybrid))) if j==0 else 0.','dp=float(np.max(np.abs(plain-hybrid))) if j==0 else 0.\n                dv=float(np.max(np.abs(full-plain))) if j==0 else 0.\n                self.applied_vla.append((full-plain).tolist() if j==0 else [0.]*6); self.vla_used+=int(dv>1e-10); self.max_vla_delta=max(self.max_vla_delta,dv)',1)
new=new.replace('self.used+=int(da>1e-10);','self.used+=int(da>1e-10);',1)
new=new.replace('return self.obs(),float(reward),bool(done or self.failed),False,info','info.update(vla_applied_steps=self.vla_used,max_vla_delta_rad=self.max_vla_delta,vla_queries=self.vision.calls)\n        return self.obs(),float(reward),bool(done or self.failed),False,info',1)
# Joint.reset calls Hybrid.reset then h.Env.reset; counters are reset by both as appropriate.
assert 'vla_applied_steps' in new and 'full-plain' in new
exec(compile(new.split('\ndef evaluate(',1)[0],'<joint_defs>','exec'),globals())
def run(c,v,model,joint):
    env=(Joint if joint else Hybrid)([c],v,.05,20.)
    obs,_=env.reset(); total=0.
    for i in range(len(c.rows)+1):
        a=model.predict(obs,deterministic=True)[0]
        obs,r,done,trunc,info=env.step(a); total+=r
        if i%25==0: print('PROGRESS',c.ep,joint,i,flush=True)
        if done or trunc: break
    info['reward']=total; info['language_probes']=list(v.probes); info['applied_vla']=env.applied_vla if joint else []; print('EVAL',json.dumps({k:v for k,v in info.items() if k!='applied_vla'}),flush=True); return info
v=None
try:
    old.protected[MODEL]=old.sha(MODEL)
    p=B/'B411_06/B411_06_FINAL.json'; old.protected[p]=old.sha(p)
    assert json.loads(p.read_text())['improvement_count']==6
    model=h.PPO.load(str(MODEL),device='cpu'); cases=[old.Case(ep) for ep in (18,37)]
    v=Vision()
    prior=B/'B412_02/B412_02_FINAL.json'
    old.protected[prior]=old.sha(prior)
    previous=json.loads(prior.read_text())
    assert previous['status']=='JOINT_LIFT_PASS' and previous['frozen_unchanged']
    p3=B/'B412_03/B412_03_FINAL.json'; old.protected[p3]=old.sha(p3)
    assert json.loads(p3.read_text())['success_count']==4
    v.load_vla(); print('SMOLVLA_LOAD_PASS',flush=True)
    summary['scope']='paired language intervention during lift only, not placement'
    summary['results']=[]
    for c in cases:
        row=dict(episode_id=c.ep); summary['results'].append(row)
        for direction in ('right','left'):
            TASK=f'Pick up the object and place it on the {direction}.'
            torch.manual_seed(41204); np.random.seed(41204)
            info=run(c,v,model,True)
            actions=np.asarray(info.pop('applied_vla'),dtype=float).reshape(-1,6)
            np.save(O/f'EP{c.ep:02d}_{direction}_applied_vla.npy',actions)
            row[direction]=info
            save()
        a=np.load(O/f'EP{c.ep:02d}_right_applied_vla.npy'); b=np.load(O/f'EP{c.ep:02d}_left_applied_vla.npy')
        n=min(len(a),len(b)); assert n>0
        diff=np.abs(a[:n]-b[:n]); caps=np.asarray(summary['vla_cap_rad'])
        row['paired_steps']=n
        row['max_applied_language_delta_rad']=float(diff.max())
        row['different_steps']=int(np.sum(np.max(diff,axis=1)>1e-8))
        row['right_saturated_fraction']=float(np.mean(np.abs(a)>=caps-1e-10))
        row['left_saturated_fraction']=float(np.mean(np.abs(b)>=caps-1e-10))
        save()
    summary['success_count']=sum(bool(r[d]['success']) for r in summary['results'] for d in ('right','left'))
    summary['language_effect_count']=sum(r['different_steps']>0 for r in summary['results'])
    summary['status']='LANGUAGE_CONTRAST_PASS' if summary['success_count']==4 and summary['language_effect_count']==2 else 'LANGUAGE_CONTRAST_FAIL'
    summary['placement_verified']=False
except Exception as e:
    summary.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    if v:
        for r in v.renderers.values(): r.close()
    summary['frozen_unchanged']=all(old.sha(p)==digest for p,digest in old.protected.items()); save(); print(json.dumps(summary,indent=2),flush=True)
    assert summary['frozen_unchanged']
