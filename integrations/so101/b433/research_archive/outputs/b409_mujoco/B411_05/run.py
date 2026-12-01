"""B411.05: bounded residual scale comparison, simulation only."""
import os,json,types,traceback,hashlib
from pathlib import Path
assert os.getenv("ACTIVE_SCALE")=="0.0" and not os.getenv("HARDWARE_APPROVED")
B=Path.cwd()/"outputs/b409_mujoco"; O=B/"B411_05"; O.mkdir(parents=True,exist_ok=True)
# Reuse definitions without writing earlier stage summaries or running prior experiments.
src=B/"B411_03/run.py"; s=src.read_text(); anchor="\nv=None\n"
assert s.count(anchor)==1
prefix=s.split(anchor)[0]
assert prefix.count("\nsave()\n")==1
prefix=prefix.replace("\nsave()\n","\n",1)
h=types.ModuleType("b41103_defs"); exec(compile(prefix,str(src),"exec"),h.__dict__)
np=h.np; old=h.old
src4=B/"B411_04/run.py"; s4=src4.read_text()
assert s4.count("class Hybrid(h.Env):")==1 and s4.count(anchor)==1
defs="class Hybrid(h.Env):"+s4.split("class Hybrid(h.Env):",1)[1].split(anchor)[0]
exec(compile(defs,str(src4),"exec"),globals())

summary=dict(stage="B411.05",status="STARTED",active_scale=0.0,hardware=False,
             train_episode=18,validation_episode=37,globally_unseen=False,
             base_policy="frozen reference plus bounded ACT correction",alpha=.05,
             trials=[],simulation_scales=[5.,20.])
def save():
    p=O/"B411_05_FINAL.json"; t=p.with_suffix(".tmp")
    t.write_text(json.dumps(summary,indent=2)); t.replace(p)
save()
class Probe:
    def predict(self,obs,deterministic=True):
        return np.array([.5,-.5,.5,-.5,.5,.5],np.float32),None
class BudgetProgress(h.BaseCallback):
    def __init__(self,label,budget):
        super().__init__(); self.label=label; self.budget=budget
    def _on_step(self):
        if self.num_timesteps%64==0:
            print("PPO_PROGRESS",self.label,self.num_timesteps,"/",self.budget,flush=True)
        return True
def one(c,v,scale,model=None):
    return evaluate([c],v,.05,scale,model)[0]
def score(r):
    return (int(r["success"]),r["reward"])
v=None
try:
    train=old.Case(18); valid=old.Case(37); v=h.Vision()
    summary["zero_residual_train"]=one(train,v,0.)
    summary["zero_residual_validation"]=one(valid,v,0.)
    assert summary["zero_residual_train"]["success"] and summary["zero_residual_validation"]["success"]
    save()
    models={}
    for scale in summary["simulation_scales"]:
        label=f"S{int(scale):02d}"
        entry=dict(label=label,scale=scale,limits_rad=(np.array([.0002]*5+[.00005])*scale).tolist())
        summary["trials"].append(entry); save()
        print("SCALE_PROBE",label,flush=True)
        entry["probe"]=one(train,v,scale,Probe()); save()
        # Probe is diagnostic, not a claim of learning. Train even if probe fails;
        # all accepted steps still use the unchanged guard.
        env=Hybrid([train],v,.05,scale)
        model=h.PPO("MlpPolicy",env,n_steps=128,batch_size=64,n_epochs=4,
                    learning_rate=3e-4,seed=411,device="cpu",verbose=1,
                    policy_kwargs={"net_arch":[32,32]})
        entry["untrained"]=one(train,v,scale,model); save()
        model.learn(total_timesteps=1024,callback=BudgetProgress(label,1024))
        model.save(str(O/(label+"_ppo")))
        entry["training_steps"]=model.num_timesteps
        entry["trained"]=one(train,v,scale,model)
        entry["reward_delta_vs_untrained"]=entry["trained"]["reward"]-entry["untrained"]["reward"]
        entry["reward_delta_vs_zero"]=entry["trained"]["reward"]-summary["zero_residual_train"]["reward"]
        models[label]=model; save()
    candidates=[r for r in summary["trials"] if r["trained"]["success"]]
    if not candidates:
        summary["status"]="NO_SUCCESSFUL_TRAINED_SCALE"
    else:
        best=max(candidates,key=lambda r:score(r["trained"]))
        summary["selected"]=best["label"]
        summary["validation"]=one(valid,v,best["scale"],models[best["label"]])
        summary["validation_reward_delta_vs_zero"]=summary["validation"]["reward"]-summary["zero_residual_validation"]["reward"]
        summary["status"]="SCALE_COMPARISON_COMPLETE"
        summary["improvement_on_both_cases"]=bool(best["reward_delta_vs_zero"]>0 and summary["validation"]["success"] and summary["validation_reward_delta_vs_zero"]>0)
except Exception as exc:
    summary["status"]="BLOCKED"; summary["error"]=repr(exc); summary["traceback"]=traceback.format_exc(); traceback.print_exc()
finally:
    if v:
        for r in v.renderers.values(): r.close()
    summary["frozen_unchanged"]=all(old.sha(p)==digest for p,digest in old.protected.items())
    save(); print(json.dumps(summary,indent=2),flush=True)
    assert summary["frozen_unchanged"]
