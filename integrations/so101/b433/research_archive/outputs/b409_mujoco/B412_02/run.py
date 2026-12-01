"""Simulation only: language-conditioned VLA correction on frozen ACT/PPO lift baseline."""
import os,json,types,traceback,hashlib,time
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_DATASETS_OFFLINE']='1'
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B412_02'; O.mkdir(parents=True,exist_ok=True)
source=B/'B411_06/run.py'; s=source.read_text(); anchor='\n# Balanced continuation;'
assert s.count(anchor)==1
exec(compile(s.split(anchor)[0],str(source),'exec'),globals())
O=B/'B412_02'; O.mkdir(exist_ok=True)
import torch
import torch.nn.functional as F
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import load_pretrained_policy_processors
CKPT=Path.cwd()/'outputs/b398_vla/b398_3_finetune/B398_3_6_SMOLVLA_1000/checkpoints/001000/pretrained_model'
MODEL=B/'B411_06/joint_ppo.zip'
TASK='Pick up the object and place it on the right.'
summary=dict(stage='B412.02',status='STARTED',active_scale=0.,hardware=False,scope='lift only from replayed grasp; frozen reference + ACT + PPO + bounded VLA',task=TASK,results=[],language_probes=[],vla_interval=10,vla_cap_rad=[.0005]*5+[.00005])
def save():
    p=O/'B412_02_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(summary,indent=2)); t.replace(p)
save()
class Vision(h.Vision):
    def __init__(self):
        super().__init__(); self.vla=None; self.cached=None; self.calls=0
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
        if self.cached is None or frame%10==0:
            a=self.query(state,imgs,TASK)
            self.cached=np.clip(h.act_to_mujoco(a,c.m)[c.a],c.lo,c.hi)
            assert np.isfinite(self.cached).all(); self.calls+=1
        return self.cached
# Preserve the exact prior guard/reward and add a separately measured bounded VLA correction.
new=defs.split('\nclass Progress',1)[0]
new=new.replace('class Hybrid(h.Env):','class Joint(Hybrid):',1)
new=new.replace('super().__init__(cases,v,"hybrid",scale); self.alpha=alpha','super().__init__(cases,v,alpha,scale); self.alpha=alpha',1)
new=new.replace('self.used=0; self.fallback=0;', 'self.vla_used=0; self.max_vla_delta=0.; self.vision.cached=None; self.vision.calls=0; self.used=0; self.fallback=0;',1)
new=new.replace('delta=np.clip(a,-1,1)*self.limits*self.scale','vla=self.vision.vla_target(c,self.state,self.images,self.frame)\n        delta=np.clip(a,-1,1)*self.limits*self.scale',1)
new=new.replace('full=np.clip(hybrid+delta,c.lo,c.hi)','plain=np.clip(hybrid+delta,c.lo,c.hi)\n            vd=np.clip(.01*(vla-hybrid),-np.array([.0005]*5+[.00005]),np.array([.0005]*5+[.00005]))\n            full=np.clip(plain+vd,c.lo,c.hi)',1)
new=new.replace('dp=float(np.max(np.abs(full-hybrid))) if j==0 else 0.','dp=float(np.max(np.abs(plain-hybrid))) if j==0 else 0.\n                dv=float(np.max(np.abs(full-plain))) if j==0 else 0.\n                self.vla_used+=int(dv>1e-10); self.max_vla_delta=max(self.max_vla_delta,dv)',1)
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
    info['reward']=total; print('EVAL',json.dumps(info),flush=True); return info
v=None
try:
    old.protected[MODEL]=old.sha(MODEL)
    p=B/'B411_06/B411_06_FINAL.json'; old.protected[p]=old.sha(p)
    assert json.loads(p.read_text())['improvement_count']==6
    model=h.PPO.load(str(MODEL),device='cpu'); cases=[old.Case(ep) for ep in (18,37)]
    v=Vision()
    prior=B/'B412_01/B412_01_FINAL.json'
    old.protected[prior]=old.sha(prior)
    previous=json.loads(prior.read_text())
    assert previous['frozen_unchanged'] and previous['active_scale']==0.0 and not previous['hardware']
    summary['results']=[dict(episode_id=r['episode_id'],baseline=r['baseline']) for r in previous['results']]
    assert [r['episode_id'] for r in summary['results']]==[18,37]
    assert all(r['baseline']['success'] for r in summary['results']),'BASELINE_REGRESSION'
    summary['baseline_source']='B412.01 previously recorded; not rerun'
    summary['offline_mode']=True
    save()
    print('BASELINE_REUSED: 2/2',flush=True)
    v.load_vla(); print('SMOLVLA_LOAD_PASS',flush=True)
    for c,row in zip(cases,summary['results']):
        old.prev.v.clone_state(c.m,c.reset_state,c.d); _,state,imgs=v.read(c)
        # Same random seed for both instructions, only a sensitivity check, not semantic success.
        actions=[]
        for task in (TASK,'Pick up the object and place it on the left.'):
            torch.manual_seed(412); actions.append(v.query(state,imgs,task))
        summary['language_probes'].append(dict(episode_id=c.ep,right=actions[0].tolist(),left=actions[1].tolist(),max_abs_difference=float(np.max(np.abs(actions[0]-actions[1]))))); save()
        row['joint']=run(c,v,model,True); row['reward_delta']=row['joint']['reward']-row['baseline']['reward']; save()
    summary['success_count']=sum(r['joint']['success'] and r['joint']['vla_applied_steps']>0 and r['joint']['act_applied_steps']>0 and r['joint']['ppo_applied_steps']>0 for r in summary['results'])
    summary['status']='JOINT_LIFT_PASS' if summary['success_count']==2 else 'JOINT_LIFT_NOT_PASSED'
except Exception as e:
    summary.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    if v:
        for r in v.renderers.values(): r.close()
    summary['frozen_unchanged']=all(old.sha(p)==digest for p,digest in old.protected.items()); save(); print(json.dumps(summary,indent=2),flush=True)
    assert summary['frozen_unchanged']
