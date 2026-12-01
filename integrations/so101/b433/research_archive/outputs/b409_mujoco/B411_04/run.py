"""Simulation-only guarded ACT/reference hybrid; not autonomous ACT."""
import os,json,types,traceback
from pathlib import Path
assert os.getenv("ACTIVE_SCALE")=="0.0" and not os.getenv("HARDWARE_APPROVED")
B=Path.cwd()/"outputs/b409_mujoco"; O=B/"B411_04"; O.mkdir(parents=True,exist_ok=True)
src=B/"B411_03/run.py"; s=src.read_text(); anchor="\nv=None\n"
assert s.count(anchor)==1
h=types.ModuleType("b41103"); exec(compile(s.split(anchor)[0],str(src),"exec"),h.__dict__)
np=h.np; old=h.old
summary=dict(stage="B411.04",status="STARTED",active_scale=0.0,hardware=False,held_out_eval=False,base_policy="reference plus bounded ACT correction",observation_dim=2054,action_dim=6)
def save():
    p=O/"B411_04_FINAL.json"; t=p.with_suffix(".tmp"); t.write_text(json.dumps(summary,indent=2)); t.replace(p)
save()
class Hybrid(h.Env):
    def __init__(self,cases,v,alpha,scale):
        super().__init__(cases,v,"hybrid",scale); self.alpha=alpha
        self.cap=np.array([.002]*5+[.0002]); self.counts={}
    def reset(self,seed=None,options=None):
        self.used=0; self.fallback=0; self.residual_used=0; self.max_act_delta=0.; self.max_ppo_delta=0.
        return super().reset(seed=seed,options=options)
    def step(self,action):
        c=self.c; a=np.asarray(action,float); assert a.shape==(6,) and np.isfinite(a).all()
        self.previous,act=self.vision.action(c,self.state,self.images,self.previous)
        delta=np.clip(a,-1,1)*self.limits*self.scale
        reward=0.; self.steps+=1
        for _ in range((6,7,7)[self.frame%3]):
            if self.i>=len(c.rows): break
            ref=c.targets[self.i]; correction=np.clip(self.alpha*(act-ref),-self.cap,self.cap)
            hybrid=np.clip(ref+correction,c.lo,c.hi)
            full=np.clip(hybrid+delta,c.lo,c.hi)
            oldz=float(c.d.geom_xpos[c.obj,2]); accepted=False
            for j,t in enumerate((full,hybrid,ref)):
                old.prev.v.clone_state(c.m,c.d,c.trial); c.advance(c.trial,t); ok,f,slip,support=c.check(c.trial,self.i)
                if not ok: continue
                old.prev.v.clone_state(c.m,c.trial,c.d)
                da=float(np.max(np.abs(hybrid-ref))) if j<2 else 0.
                dp=float(np.max(np.abs(full-hybrid))) if j==0 else 0.
                self.used+=int(da>1e-10); self.residual_used+=int(dp>1e-10); self.fallback+=int(j==2)
                self.max_act_delta=max(self.max_act_delta,da); self.max_ppo_delta=max(self.max_ppo_delta,dp)
                self.maxslip=max(self.maxslip,slip); self.i+=1; accepted=True
                self.counts[c.ep]=self.counts.get(c.ep,0)+1
                reward+=1000*(float(c.d.geom_xpos[c.obj,2])-oldz)-.01*slip-.001*sum(abs(np.array(f)-1.4))-.02*j
                break
            if not accepted: self.failed=True; reward-=10; break
        self.frame+=1
        done=self.i>=len(c.rows); rise=float((c.d.geom_xpos[c.obj,2]-c.z0)*1000); f,opp,support,bad=c.metrics(c.d)
        success=done and not self.failed and rise>=50 and self.maxslip<=5 and not support and opp and min(f)>=.8 and max(f)<=12 and not bad
        if done: reward+=10 if success else -10
        info=dict(episode_id=c.ep,success=bool(success),rise_mm=rise,max_slip_mm=self.maxslip,physics_steps=self.i-c.start,expected_steps=len(c.rows)-c.start,failed=self.failed,final_force_N=f,act_applied_steps=self.used,reference_fallback_steps=self.fallback,ppo_applied_steps=self.residual_used,max_act_delta_rad=self.max_act_delta,max_ppo_delta_rad=self.max_ppo_delta)
        return self.obs(),float(reward),bool(done or self.failed),False,info
def evaluate(cases,v,alpha,scale,model=None):
    env=Hybrid(cases,v,alpha,scale); results=[]
    for _ in cases:
        obs,_=env.reset(); total=0.
        for step in range(len(env.c.rows)+1):
            a=np.zeros(6,np.float32) if model is None else model.predict(obs,deterministic=True)[0]
            obs,r,done,trunc,info=env.step(a); total+=r
            if done or trunc: break
        info["reward"]=total; results.append(info); print("EVAL",alpha,json.dumps(info),flush=True)
    return results
class Progress(h.BaseCallback):
    def _on_step(self):
        if self.num_timesteps%64==0: print("PPO_PROGRESS",self.num_timesteps,"/1024",flush=True)
        return True
v=None
try:
    cases=[old.Case(ep) for ep in (18,37)]; v=h.Vision()
    summary["alpha_trials"]=[]; chosen=None
    for alpha in (.05,.01,.002):
        rows=evaluate(cases,v,alpha,0.)
        summary["alpha_trials"].append(dict(alpha=alpha,results=rows)); save()
        if all(r["success"] and r["act_applied_steps"]>0 for r in rows):
            chosen=alpha; break
    assert chosen is not None,"NO_GUARDED_HYBRID_BASELINE"
    summary["alpha"]=chosen; save()
    env=Hybrid(cases,v,chosen,1.)
    model=h.PPO("MlpPolicy",env,n_steps=128,batch_size=64,n_epochs=2,learning_rate=1e-4,seed=411,device="cpu",verbose=1,policy_kwargs={"net_arch":[32,32]})
    summary["untrained_eval"]=evaluate(cases,v,chosen,1.,model); save()
    model.learn(total_timesteps=1024,callback=Progress()); model.save(str(O/"guarded_hybrid_ppo"))
    summary["training_steps"]=model.num_timesteps; summary["training_physics_steps_by_episode"]=env.counts; save()
    summary["trained_eval"]=evaluate(cases,v,chosen,1.,model)
    summary["status"]="GUARDED_HYBRID_PPO_COMPLETE" if all(r["success"] and r["act_applied_steps"]>0 and r["ppo_applied_steps"]>0 for r in summary["trained_eval"]) else "TRAINED_EVAL_FAILED"
except Exception as exc:
    summary["status"]="BLOCKED"; summary["error"]=repr(exc); summary["traceback"]=traceback.format_exc(); traceback.print_exc()
finally:
    if v:
        for r in v.renderers.values(): r.close()
    summary["frozen_unchanged"]=all(old.sha(p)==digest for p,digest in old.protected.items()); save(); print(json.dumps(summary,indent=2),flush=True); assert summary["frozen_unchanged"]
