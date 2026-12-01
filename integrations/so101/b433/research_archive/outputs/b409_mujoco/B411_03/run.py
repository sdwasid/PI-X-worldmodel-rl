"""Simulation only: ACT-75 / visual residual PPO integration, fail-closed."""
import os, sys, json, traceback, types
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
assert os.environ.get('ACTIVE_SCALE')=='0.0' and not os.environ.get('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B411_03'; O.mkdir(parents=True,exist_ok=True)
p=B/'B411_02/run.py'; s=p.read_text(); anchor="\nsummary={'stage':'B411.02'"; assert s.count(anchor)==1
old=types.ModuleType('b41102'); exec(compile(s.split(anchor)[0],str(p),'exec'),old.__dict__)
import numpy as np
import torch, mujoco, gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
L=Path.home()/'Downloads/lerobot061-src'; sys.path.insert(0,str(L/'src')); sys.path.insert(0,str(Path.cwd()/'outputs/b379_mujoco'))
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.rollout.residual_observation import build_residual_observation, JOINT_KEYS
from b379_act_sim_adapter import act_to_mujoco
from safetensors.torch import load_file
P=L/'outputs/act_so101_left_to_right_75_20k/checkpoints/020000/pretrained_model'
CAL=Path.cwd()/'outputs/b407_mujoco/b407_12/b407_12_53_7_18_41/ACT_VELOCITY_CALIBRATION.json'
summary={'stage':'B411.03','active_scale':0.0,'hardware':False,'observation_dim':2054,'action_dim':6,'status':'STARTED','held_out_eval':False}
def save():
    p=O/'B411_03_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(summary,indent=2)); t.replace(p)
save()
class Vision:
    def __init__(self):
        torch.set_num_threads(1); self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.act=ACTPolicy.from_pretrained(str(P)).to(self.device).eval()
        self.stats=load_file(str(P/'policy_preprocessor_step_3_normalizer_processor.safetensors'),device='cpu')
        self.cal=json.loads(CAL.read_text()); assert self.cal['deployment_candidate'] is True
        self.renderers={}
    def stat(self,k,n):
        key=f'{k}.{n}'; a=[v for x,v in self.stats.items() if x==key or x.endswith('.'+key)]; assert len(a)==1,key
        return a[0].to(self.device,dtype=torch.float32)
    def norm(self,x,k): return (x-self.stat(k,'mean'))/self.stat(k,'std').clamp(min=1e-8)
    def read(self,c):
        m,d=c.m,c.d
        if c.ep not in self.renderers:
            for name in ('front_cam','wrist_cam'): assert mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,name)>=0, name
            self.renderers[c.ep]=mujoco.Renderer(m,height=480,width=640)
        r=self.renderers[c.ep]; state=np.rad2deg(d.qpos[c.q]).astype(np.float32); lo,hi=m.actuator_ctrlrange[c.a[5]]; state[5]=np.clip((d.qpos[c.q[5]]-lo)/(hi-lo)*100,0,100)
        imgs={}
        for name in ('front','wrist'):
            r.update_scene(d,camera=name+'_cam'); imgs[name]=r.render().copy()
        obs=build_residual_observation(dict(zip(JOINT_KEYS,map(float,state)))|imgs); assert obs.shape==(2054,) and np.isfinite(obs).all()
        return obs,state,imgs
    def action(self,c,state,imgs,previous):
        x={'observation.state':self.norm(torch.from_numpy(state).to(self.device),'observation.state').unsqueeze(0)}
        for name,img in imgs.items():
            k='observation.images.'+name; x[k]=self.norm(torch.from_numpy(img).permute(2,0,1).float().to(self.device)/255,k).unsqueeze(0)
        with torch.inference_mode(): a=(self.act.select_action(x)*self.stat('action','std')+self.stat('action','mean')).cpu().numpy().reshape(-1).astype(float)
        assert a.shape==(6,) and np.isfinite(a).all()
        vel=np.abs(a-(a if previous is None else previous)); calibrated=np.zeros(6)
        for j,k in enumerate(JOINT_KEYS):
            cfg=self.cal['joints'][k.removesuffix('.pos')]; idx=int(np.digitize(vel[j],[cfg['velocity_q1'],cfg['velocity_q2']])); z=cfg['bins'][idx]; calibrated[j]=a[j]*z['scale']+z['bias']
        target=act_to_mujoco(calibrated,c.m)[c.a]; assert np.isfinite(target).all()
        return a,np.clip(target,c.lo,c.hi)
class Env(old.Env):
    def __init__(self,cases,vision,mode,scale):
        super().__init__(cases,scale); self.vision=vision; self.mode=mode; self.observation_space=gym.spaces.Box(-np.inf,np.inf,(2054,),np.float32)
    def reset(self,seed=None,options=None):
        self.vision.act.reset(); self.previous=None; self.frame=0; self.rejected=0
        return super().reset(seed=seed,options=options)
    def obs(self):
        self.visual,self.state,self.images=self.vision.read(self.c); return self.visual
    def step(self,action):
        if self.mode=='reference': return super().step(action)
        c=self.c; a=np.asarray(action,float); assert a.shape==(6,) and np.isfinite(a).all()
        self.previous,base=self.vision.action(c,self.state,self.images,self.previous)
        target=np.clip(base+np.clip(a,-1,1)*self.limits*self.scale,c.lo,c.hi); reward=0.; self.steps+=1
        for _ in range((6,7,7)[self.frame%3]):
            if self.i>=len(c.rows): break
            oldz=float(c.d.geom_xpos[c.obj,2]); old.prev.v.clone_state(c.m,c.d,c.trial); c.advance(c.trial,target); ok,f,slip,support=c.check(c.trial,self.i)
            if not ok:
                self.failed=True; self.rejected+=1; reward-=10; break
            old.prev.v.clone_state(c.m,c.trial,c.d); self.maxslip=max(self.maxslip,slip); self.i+=1; reward+=1000*(float(c.d.geom_xpos[c.obj,2])-oldz)-.01*slip-.001*sum(abs(np.array(f)-1.4))
        self.frame+=1; done=self.i>=len(c.rows); rise=float((c.d.geom_xpos[c.obj,2]-c.z0)*1000); f,opp,support,bad=c.metrics(c.d); success=done and not self.failed and rise>=50 and self.maxslip<=5 and not support and opp and min(f)>=.8 and max(f)<=12 and not bad
        if done: reward+=10 if success else -10
        info=dict(episode_id=c.ep,success=bool(success),rise_mm=rise,max_slip_mm=self.maxslip,physics_steps=self.i-c.start,expected_steps=len(c.rows)-c.start,failed=self.failed,final_force_N=f,rejected=self.rejected)
        if self.failed: info['rejected_trial']={'force_N':list(map(float,c.metrics(c.trial)[0])),'slip_mm':float(slip),'support':bool(support),'contacts':c.metrics(c.trial)[3],'clearance_mm':float(c.w.clearance(c.trial)[0]*1000)}
        return self.obs(),float(reward),bool(done or self.failed),False,info

def evaluate(cases,v,mode,scale,model=None):
    env=Env(cases,v,mode,scale); results=[]
    for _ in cases:
        obs,_=env.reset(); total=0.
        for step in range(len(env.c.rows)+1):
            a=np.zeros(6,np.float32) if model is None else model.predict(obs,deterministic=True)[0]
            obs,r,done,trunc,info=env.step(a); total+=r
            if done or trunc: break
        info['reward']=total; results.append(info); print('EVAL',mode,json.dumps(info),flush=True)
    return results
class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps%32==0: print('PPO_PROGRESS',self.num_timesteps,'/256',flush=True)
        return True
v=None
try:
    cases=[old.Case(ep) for ep in (18,37)]; v=Vision()
    summary['reference_visual_baseline']=evaluate(cases,v,'reference',0.0); save()
    assert all(r['success'] for r in summary['reference_visual_baseline']),'VISUAL_REFERENCE_BASELINE_FAILED'
    summary['act_zero_residual']=evaluate(cases,v,'act',0.0); save()
    mode='act' if all(r['success'] for r in summary['act_zero_residual']) else 'reference'
    summary['training_base']=mode; summary['act_integrated']=True; summary['act_baseline_pass']=mode=='act'; save()
    env=Env(cases,v,mode,1.0); model=PPO('MlpPolicy',env,n_steps=64,batch_size=32,n_epochs=2,learning_rate=1e-4,seed=411,device='cpu',verbose=1,policy_kwargs={'net_arch':[32,32]})
    summary['untrained_eval']=evaluate(cases,v,mode,1.0,model); save()
    model.learn(total_timesteps=256,callback=Progress()); model.save(str(O/(mode+'_visual_residual_ppo'))); summary['training_steps']=model.num_timesteps; save()
    summary['trained_eval']=evaluate(cases,v,mode,1.0,model); summary['status']='ACT_VISUAL_PPO_COMPLETE' if mode=='act' else 'REFERENCE_VISUAL_PPO_COMPLETE_ACT_BLOCKED'
except Exception as exc:
    summary['status']='BLOCKED'; summary['error']=repr(exc); summary['traceback']=traceback.format_exc(); traceback.print_exc()
finally:
    if v:
        for r in v.renderers.values(): r.close()
    summary['frozen_unchanged']=all(old.sha(p)==h for p,h in old.protected.items()); save(); print(json.dumps(summary,indent=2),flush=True); assert summary['frozen_unchanged']
