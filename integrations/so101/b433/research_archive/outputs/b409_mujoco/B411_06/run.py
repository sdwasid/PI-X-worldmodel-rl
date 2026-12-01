"""B411.05: bounded residual scale comparison, simulation only."""
import os,json,types,traceback,hashlib
from pathlib import Path
assert os.getenv("ACTIVE_SCALE")=="0.0" and not os.getenv("HARDWARE_APPROVED")
B=Path.cwd()/"outputs/b409_mujoco"; O=B/"B411_06"; O.mkdir(parents=True,exist_ok=True)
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

# Balanced continuation; evaluation-only brightness perturbations.
summary=dict(stage="B411.06",status="STARTED",active_scale=0.0,hardware=False,alpha=.05,scale=20.,globally_unseen=False,training_budget=2048,base_policy="frozen reference plus bounded ACT correction",blocks=[],eval=[])
def save():
    p=O/"B411_06_FINAL.json"; t=p.with_suffix(".tmp"); t.write_text(json.dumps(summary,indent=2)); t.replace(p)
class Vision(h.Vision):
    brightness=1.0
    def read(self,c):
        obs,state,imgs=super().read(c)
        if self.brightness!=1.0:
            imgs={k:np.clip(im.astype(np.float32)*self.brightness,0,255).astype(np.uint8) for k,im in imgs.items()}
            obs=h.build_residual_observation(dict(zip(h.JOINT_KEYS,map(float,state)))|imgs)
            assert obs.shape==(2054,) and np.isfinite(obs).all()
        return obs,state,imgs
class Progress(h.BaseCallback):
    def _on_step(self):
        if self.num_timesteps%64==0: print("PPO_PROGRESS",self.num_timesteps,flush=True)
        return True
v=None
save()
try:
    cases={ep:old.Case(ep) for ep in (18,37)}; v=Vision()
    path=B/"B411_05/S20_ppo.zip"
    warm=h.PPO.load(str(path),device="cpu")
    model=h.PPO.load(str(path),device="cpu")
    start=model.num_timesteps
    for ep in (18,37,18,37):
        env=Hybrid([cases[ep]],v,.05,20.)
        model.set_env(env)
        print("TRAIN_BLOCK",ep,512,flush=True)
        model.learn(total_timesteps=512,reset_num_timesteps=False,callback=Progress())
        summary["blocks"].append(dict(episode_id=ep,physics_steps=env.counts,additional_steps=model.num_timesteps-start)); save()
        model.save(str(O/"joint_ppo"))
    summary["additional_training_steps"]=model.num_timesteps-start
    assert summary["additional_training_steps"]==2048
    for brightness in (1.,.85,1.15):
        v.brightness=brightness
        for ep,c in cases.items():
            row=dict(episode_id=ep,brightness=brightness)
            for label,policy,scale in (("zero",None,0.),("warm",warm,20.),("trained",model,20.)):
                row[label]=evaluate([c],v,.05,scale,policy)[0]
            row["delta_vs_zero"]=row["trained"]["reward"]-row["zero"]["reward"]
            row["delta_vs_warm"]=row["trained"]["reward"]-row["warm"]["reward"]
            summary["eval"].append(row); save()
    rows=summary["eval"]
    summary["success_count"]=sum(r["trained"]["success"] for r in rows)
    summary["improvement_count"]=sum(r["trained"]["success"] and r["delta_vs_zero"]>0 and r["delta_vs_warm"]>0 for r in rows)
    summary["status"]="JOINT_COMPARISON_COMPLETE"
except Exception as exc:
    summary.update(status="BLOCKED",error=repr(exc),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    if v:
        for r in v.renderers.values(): r.close()
    summary["frozen_unchanged"]=all(old.sha(p)==digest for p,digest in old.protected.items()); save(); print(json.dumps(summary,indent=2),flush=True)
    assert summary["frozen_unchanged"]
