"""Simulation-only residual PPO smoke test on frozen controller traces, not ACT."""
import os, json, hashlib, types, time, traceback
from pathlib import Path
import numpy as np
import mujoco
import gymnasium as gym
from stable_baselines3 import PPO
assert os.environ.get('ACTIVE_SCALE') == '0.0'
assert not os.environ.get('HARDWARE_APPROVED')
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B411_02'; O.mkdir(parents=True,exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):
    p=O/name; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(p)
protected={}
for stage,ep in ((26,18),(30,37)):
    folder=B/f'B410_{stage}'; manifest=folder/f'B410_{stage}_FINAL.json'
    protected[manifest]=sha(manifest)
    for name,digest in json.loads(manifest.read_text())['sha256'].items():
        for p in (B/name,folder/f'FROZEN_EP{ep}'/name):
            assert sha(p)==digest, f'FROZEN_HASH_MISMATCH: {p}'
            protected[p]=digest
p=B/'B410_23/run.py'; source=p.read_text(); anchor='\npaths=list(v.FROZEN)'; assert source.count(anchor)==1
prev=types.ModuleType('b411_frozen_helper'); exec(compile(source.split(anchor)[0],str(p),'exec'),prev.__dict__)
CFG={18:('B410_23/EP18_PRECONTACT_STATE.npz','B410_25/TRACE_0.0005_1.2.json'),37:('B410_27/EP37/H15/EP37_PRECONTACT_STATE.npz','B410_29/P04/TRACE_0.0005_1.4.json')}
class Case:
    def __init__(self,ep):
        self.ep=ep; snap,trace=CFG[ep]; self.w=w=prev.world(ep,B/snap); self.m=m=w.m; self.d=mujoco.MjData(m); self.trial=mujoco.MjData(m)
        self.q=np.array(w.qids); self.a=np.array(w.aids); self.vel=np.array([m.jnt_dofadr[j] for j in w.jids]); self.obj=w.object_id
        self.fixed={prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'fixed_jaw_sph_tip{i}') for i in (1,2,3)}
        self.moving={prev.v.planner.name_id(m,mujoco.mjtObj.mjOBJ_GEOM,f'moving_jaw_sph_tip{i}') for i in (1,2,3)}
        w.pairs=[(a,b) for a,b in w.pairs if not ((a==self.obj and b in self.fixed|self.moving) or (b==self.obj and a in self.fixed|self.moving))]
        self.rows=json.loads((B/trace).read_text()); self.start=next(i for i,r in enumerate(self.rows) if r['stage']=='LIFT'); self.targets=np.array([r['target'] for r in self.rows],dtype=float)
        assert self.targets.shape==(len(self.rows),6) and np.isfinite(self.targets).all()
        self.lo=np.array([m.jnt_range[j,0] for j in w.jids]); self.hi=np.array([m.jnt_range[j,1] for j in w.jids]); assert all(m.jnt_limited[j] for j in w.jids)
        for i,a in enumerate(self.a):
            if m.actuator_ctrllimited[a]: self.lo[i]=max(self.lo[i],m.actuator_ctrlrange[a,0]); self.hi[i]=min(self.hi[i],m.actuator_ctrlrange[a,1])
        assert np.all(self.lo<self.hi)
        self.reset_state=mujoco.MjData(m); prev.v.clone_state(m,w.d,self.d)
        # Exact reference replay to reconstruct lift-start state without repeating IK.
        for i in range(self.start):
            self.advance(self.d,self.targets[i]); f,opp,support,bad=self.metrics(self.d)
            assert not bad and max(f)<=12 and w.clearance(self.d)[0]>0, f'PREFIX_UNSAFE_EP{ep}_{i}'
            assert np.max(np.abs(self.d.qpos[self.q]-self.rows[i]['q']))<1e-5, f'PREFIX_REPLAY_MISMATCH_EP{ep}_{i}'
        f,opp,_,bad=self.metrics(self.d); assert min(f)>=.8 and opp and not bad
        prev.v.clone_state(m,self.d,self.reset_state); self.ref=self.d.geom_xpos[self.obj]-self.d.geom_xpos[w.fid]; self.z0=float(self.d.geom_xpos[self.obj,2]); print('PREFIX_PASS',ep,self.start,flush=True)
    def advance(self,d,t):
        assert np.isfinite(t).all() and np.all(t>=self.lo-1e-8) and np.all(t<=self.hi+1e-8)
        d.ctrl[self.a]=t; mujoco.mj_step(self.m,d); mujoco.mj_forward(self.m,d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
    def metrics(self,d):
        f=[0.,0.]; normals=[[],[]]; bad=[]; support=False; m=self.m; w=self.w
        for i in range(d.ncon):
            c=d.contact[i]; a,b=int(c.geom1),int(c.geom2); x,y=int(m.geom_bodyid[a]),int(m.geom_bodyid[b]); cf=np.zeros(6); mujoco.mj_contactForce(m,d,i,cf)
            if w.object_body in (x,y):
                other=b if x==w.object_body else a; body=int(m.geom_bodyid[other])
                if body==0: support=True; continue
                if body==w.object_body: continue
                k=0 if other in self.fixed else 1 if other in self.moving else -1
                if k<0: bad.append([w.name(a),w.name(b)]); continue
                f[k]+=max(0.,float(cf[0])); normals[k].append(np.asarray(c.frame[:3]).copy()*(1 if x==w.object_body else -1))
            elif x!=y: bad.append([w.name(a),w.name(b)])
        return f,any(a@b<=-.8 for a in normals[0] for b in normals[1]),support,bad
    def check(self,d,i):
        f,opp,support,bad=self.metrics(d); gap=self.w.clearance(d)[0]; slip=float(np.linalg.norm(d.geom_xpos[self.obj]-d.geom_xpos[self.w.fid]-self.ref)*1000)
        ok=not bad and gap>0 and min(f)>=.8 and max(f)<=12 and opp and slip<=5 and (i<len(self.rows)-40 or not support)
        return bool(ok),f,slip,support
class Env(gym.Env):
    def __init__(self,cases,scale):
        self.cases=cases; self.scale=scale; self.action_space=gym.spaces.Box(-1,1,(6,),np.float32); self.observation_space=gym.spaces.Box(-np.inf,np.inf,(24,),np.float32); self.cursor=0
        self.limits=np.array([.0002]*5+[.00005]) # radians, new simulation-only experimental bounds
    def reset(self,seed=None,options=None):
        super().reset(seed=seed); self.c= self.cases[self.cursor%len(self.cases)]; self.cursor+=1; c=self.c; prev.v.clone_state(c.m,c.reset_state,c.d); self.i=c.start; self.maxslip=0.; self.interventions=0; self.steps=0; self.failed=False; self.max_error=0.; return self.obs(),{}
    def obs(self):
        c=self.c; d=c.d; f,*_=c.metrics(d); target=c.targets[min(self.i,len(c.rows)-1)]; rel=d.geom_xpos[c.obj]-d.geom_xpos[c.w.fid]-c.ref
        x=np.r_[d.qpos[c.q],d.qvel[c.vel],target,rel*100,f,(self.i-c.start)/(len(c.rows)-c.start)].astype(np.float32); assert x.shape==(24,) and np.isfinite(x).all(); return x
    def step(self,action):
        c=self.c; a=np.asarray(action,dtype=float); assert a.shape==(6,) and np.isfinite(a).all(); delta=np.clip(a,-1,1)*self.limits*self.scale; reward=0.; terminated=False; self.steps+=1
        for _ in range(5):
            if self.i>=len(c.rows): break
            base=c.targets[self.i]; oldz=float(c.d.geom_xpos[c.obj,2]); accepted=False
            # Trial each step in independent state; fallback to exact reference target.
            for j,t in enumerate([np.clip(base+delta,c.lo,c.hi),base] if np.any(delta) else [base]):
                prev.v.clone_state(c.m,c.d,c.trial); c.advance(c.trial,t); ok,f,slip,support=c.check(c.trial,self.i)
                if ok:
                    prev.v.clone_state(c.m,c.trial,c.d); self.interventions+=int(j>0); self.maxslip=max(self.maxslip,slip); self.max_error=max(self.max_error,float(np.max(np.abs(c.d.qpos[c.q]-c.rows[self.i]['q'])))); self.i+=1; accepted=True
                    reward+=1000*(float(c.d.geom_xpos[c.obj,2])-oldz)-.01*slip-.001*sum(abs(np.array(f)-1.4))-.02*int(j>0); break
            if not accepted: self.failed=True; terminated=True; reward-=10; break
        done=self.i>=len(c.rows); terminated=terminated or done; rise=float((c.d.geom_xpos[c.obj,2]-c.z0)*1000); f,opp,support,bad=c.metrics(c.d); success=done and not self.failed and rise>=50 and self.maxslip<=5 and not support and opp and min(f)>=.8 and max(f)<=12 and not bad
        if done: reward+=10 if success else -10
        info=dict(episode_id=c.ep,success=bool(success),rise_mm=rise,max_slip_mm=self.maxslip,interventions=self.interventions,physics_steps=self.i-c.start,expected_steps=len(c.rows)-c.start,max_reference_joint_error_rad=self.max_error,failed=self.failed,final_force_N=f)
        return self.obs(),float(reward),bool(terminated),False,info

def evaluate(cases,scale,model=None):
    env=Env(cases,scale); results=[]
    for _ in cases:
        obs,_=env.reset(); total=0.
        for i in range(1+len(env.c.rows)):
            action=np.zeros(6,np.float32) if model is None else model.predict(obs,deterministic=True)[0]
            obs,r,done,_,info=env.step(action); total+=r
            if done: break
        info['reward']=total; results.append(info); print('EVAL',json.dumps(info),flush=True)
    return results
summary={'stage':'B411.02','base_policy':'frozen controller trace replay (NOT ACT)','observation_dim':24,'action_dim':6,'active_scale':0.0,'simulation_residual_scale':1.0,'hardware':False,'status':'STARTED'}; save('B411_02_FINAL.json',summary)
try:
    cases=[]
    for ep in (18,37):
        try: cases.append(Case(ep))
        except Exception as exc: print('CASE_BLOCKED',ep,repr(exc),flush=True); summary.setdefault('blocked',{})[str(ep)]=repr(exc)
    assert cases,'NO_REPLAYABLE_CASES'
    baseline=evaluate(cases,0.0); summary['zero_residual']=baseline; save('B411_02_FINAL.json',summary)
    good={r['episode_id'] for r in baseline if r['success'] and r['max_reference_joint_error_rad']<1e-5}; cases=[c for c in cases if c.ep in good]; assert cases,'ZERO_RESIDUAL_REPLAY_FAILED'
    # Fixed budget, no pretrained PPO reuse: observation contract differs (24 vs 2054).
    env=Env(cases,1.0); model=PPO('MlpPolicy',env,n_steps=128,batch_size=64,n_epochs=2,learning_rate=1e-4,seed=411,device='cpu',verbose=1,policy_kwargs={'net_arch':[32,32]})
    from stable_baselines3.common.callbacks import BaseCallback
    class Progress(BaseCallback):
        def _on_step(self):
            if self.num_timesteps%32==0: print('PPO_PROGRESS',self.num_timesteps,'/512',flush=True)
            return True
    model.learn(total_timesteps=512,callback=Progress()); model.save(str(O/'reference_residual_ppo'))
    summary['training_steps']=model.num_timesteps; save('B411_02_FINAL.json',summary); summary['trained_eval']=evaluate(cases,1.,model); summary['status']='PPO_SMOKE_COMPLETE'; summary['act_integrated']=False; summary['held_out_eval']=False
except Exception as exc:
    summary['status']='BLOCKED'; summary['error']=repr(exc); summary['traceback']=traceback.format_exc(); traceback.print_exc(); print('BLOCKED',repr(exc),flush=True)
finally:
    summary['frozen_unchanged']=all(sha(p)==v for p,v in protected.items()); save('B411_02_FINAL.json',summary); print(json.dumps(summary,indent=2),flush=True)
    assert summary['frozen_unchanged']
