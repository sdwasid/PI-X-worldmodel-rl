"""B423.05.1: frozen ACT/PPO candidate-only inference on rebuilt lift states.
No mj_step, no action dispatch, no training.
"""
import os, sys, json, hashlib, zipfile, io, traceback, tempfile
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault("MUJOCO_GL","egl")
assert os.getenv("ACTIVE_SCALE")=="0.0"
assert not any(k in os.environ for k in ("SO101_HARDWARE_CONNECT_APPROVED","SO101_HARDWARE_SETUP_APPROVED","SO101_HARDWARE_TORQUE_APPROVED","SO101_HARDWARE_APPROVED","HARDWARE_APPROVED"))
import numpy as np
import torch, mujoco
from stable_baselines3 import PPO
from safetensors.torch import load_file
B=Path.cwd()/"outputs/b409_mujoco"
ROOT=Path(tempfile.mkdtemp(prefix="B423_05_1_",dir=B))
L=Path.home()/"Downloads/lerobot061-src"
sys.path.insert(0,str(L/"src")); sys.path.insert(0,str(Path.cwd()/"outputs/b379_mujoco"))
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.rollout.residual_observation import build_residual_observation, JOINT_KEYS
from b379_act_sim_adapter import act_to_mujoco
P=L/"outputs/act_so101_left_to_right_75_20k/checkpoints/020000/pretrained_model"
CAL=Path.cwd()/"outputs/b407_mujoco/b407_12/b407_12_53_7_18_41/ACT_VELOCITY_CALIBRATION.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
protected={}
def archive(stem,digest):
    for folder in (Path.home(),Path.home()/"Downloads",B/"B422_09"):
        for p in folder.glob(stem+"*.zip"):
            if sha(p)==digest:
                protected[p]=digest
                return p
    raise RuntimeError("MISSING_OR_HASH_MISMATCH: "+stem)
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

summary=dict(stage="B423.05.1",status="BLOCKED",hardware=False,active_scale=0.0,physics_steps=0,training=False,action_dispatched=False,results=[])
v=None
try:
    ap=archive("B421_07_FINAL_EVIDENCE","1e991d17ae5e549c39833188c72ddec745c8f784a92e3ec54eb288d65741574f")
    with zipfile.ZipFile(ap) as z:
        assert z.testzip() is None
        rows=json.loads(z.read("MANIFEST.json"))
        assert len(rows)==56
        for r in rows:
            b=z.read(r["archive"])
            assert len(b)==r["bytes"] and hashlib.sha256(b).hexdigest()==r["sha256"]
    summary["verified_b421_archive_files"]=56
    archive("B422_09_FINAL_EVIDENCE","99e2af1a07fddd1e302ff5526239d599240fd7b20a7c99480807456b29893892")
    archive("B423_02_4_3_RESULTS","63125cf92dad07d3dd5068d6316e989b6cf8456d931d6007151d9e5d6be135ae")
    archive("B423_04_1_RESULTS","91f6c01afed7baf002815d03dbe87e1e3927a031a9830cb7e0925e87583da033")
    archive("B423_04_2_RESULTS","8c217fd757ce3d702e4b014f70ff75d1ced321c2780c0dad8e930b35b6ca3b03")
    lift=archive("B423_03_3_4_RESULTS","2ba5c4415fb7fe0545c5cf3b4084b82680f4aace3cc7a30c1147b6773a208902")
    pp=B/"B411_06/joint_ppo.zip"
    for p in [pp,CAL,*[p for p in P.rglob("*") if p.is_file()]]:
        protected[p]=sha(p)
    v=Vision(); policy=PPO.load(str(pp),device="cpu")
    assert policy.observation_space.shape==(2054,) and policy.action_space.shape==(6,)
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    with zipfile.ZipFile(lift) as z:
        assert z.testzip() is None
        for ep in (18,37,56,74):
            row=dict(ep=ep,pass_=False); summary["results"].append(row)
            try:
                with np.load(io.BytesIO(z.read(f"EP{ep}_C1_V0_LIFT_STATE.npz")),allow_pickle=False) as n:
                    model=B/"B410_1"/f"EP{ep:02d}_LIVE_MODEL.mjb"
                    h=str(n["model_sha256"].item()); assert sha(model)==h
                    protected[model]=h
                    m=mujoco.MjModel.from_binary_path(str(model)); d=mujoco.MjData(m)
                    before=n["integration_state"].copy()
                    assert before.shape==(mujoco.mj_stateSize(m,spec),) and np.isfinite(before).all()
                    mujoco.mj_setState(m,d,before,spec); mujoco.mj_forward(m,d)
                    assert np.array_equal(d.qpos,n["qpos"]) and np.array_equal(d.ctrl,n["ctrl"])
                # Resolve each joint by the same named LeRobot state key, then find its joint actuator.
                names=[k.removesuffix(".pos") for k in JOINT_KEYS]
                assert len(names)==6 and names[-1]=="gripper"
                j=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,k) for k in names])
                assert np.all(j>=0) and len(set(j))==6
                ids=[]
                for k in j:
                    cand=[i for i in range(m.nu) if int(m.actuator_trntype[i])==int(mujoco.mjtTrn.mjTRN_JOINT) and int(m.actuator_trnid[i,0])==k]
                    assert len(cand)==1
                    ids.append(cand[0])
                ids=np.asarray(ids); q=m.jnt_qposadr[j]
                assert all(m.jnt_limited[k] for k in j)
                lo=m.jnt_range[j,0].copy(); hi=m.jnt_range[j,1].copy()
                for k,i in enumerate(ids):
                    if m.actuator_ctrllimited[i]:
                        lo[k]=max(lo[k],m.actuator_ctrlrange[i,0]); hi[k]=min(hi[k],m.actuator_ctrlrange[i,1])
                assert np.all(lo<hi)
                c=SimpleNamespace(ep=ep,m=m,d=d,q=q,a=ids,lo=lo,hi=hi)
                obs,st,imgs=v.read(c)
                records=[]
                for label,factor in (("RGB",1.),("DIM",.85),("BRIGHT",1.15),("BLANK",0.)):
                    images={k:np.clip(im.astype(float)*factor,0,255).astype(np.uint8) for k,im in imgs.items()}
                    o=build_residual_observation(dict(zip(JOINT_KEYS,map(float,st)))|images)
                    assert o.shape==(2054,) and np.isfinite(o).all()
                    v.act.reset()
                    raw,act=v.action(c,st,images,None)
                    res=np.asarray(policy.predict(o,deterministic=True)[0],float)
                    assert res.shape==(6,) and np.isfinite(res).all()
                    hold=d.ctrl[ids].copy()
                    # B411.04 reference-relative correction limits; reference is current held target.
                    delta=np.clip(.05*(act-hold),-np.array([.002]*5+[.0002]),np.array([.002]*5+[.0002]))
                    hybrid=np.clip(hold+delta,lo,hi)
                    candidate=np.clip(res,-1,1)*np.array([.004]*5+[.001])
                    # Candidate-only; explicitly zero all learned contributions for actual output.
                    output=hold.copy()
                    assert np.array_equal(output,hold)
                    records.append(dict(condition=label,act_raw=raw.tolist(),act_target_rad=act.tolist(),act_candidate_delta_rad=delta.tolist(),ppo_raw=res.tolist(),ppo_candidate_delta_rad=candidate.tolist(),hypothetical_fused_rad=np.clip(hybrid+candidate,lo,hi).tolist(),zero_active_output_rad=output.tolist()))
                after=np.empty_like(before); mujoco.mj_getState(m,d,after,spec)
                assert np.array_equal(before,after),"STATE_CHANGED"
                row.update(pass_=True,conditions=records,state_unchanged=True,model_sha256=h)
                np.savez_compressed(ROOT/f"EP{ep}_INPUT.npz",observation=obs,state=st,front=imgs["front"],wrist=imgs["wrist"])
            except Exception as e:
                row["error"]=repr(e); traceback.print_exc()
            print("CASE",ep,row["pass_"],flush=True)
    summary["pass_count"]=sum(r["pass_"] for r in summary["results"])
    summary["status"]="CANDIDATE_INTERFACE_PASS" if summary["pass_count"]==4 else "CANDIDATE_INTERFACE_INCOMPLETE"
except Exception as e:
    summary["error"]=repr(e); traceback.print_exc()
finally:
    if v:
        for r in v.renderers.values(): r.close()
    summary["frozen_unchanged"]=bool(protected) and all(p.is_file() and sha(p)==h for p,h in protected.items())
    if not summary["frozen_unchanged"]: summary["status"]="FROZEN_INTEGRITY_FAIL"
    (ROOT/"SUMMARY.json").write_text(json.dumps(summary,indent=2))
    out=Path.home()/"B423_05_1_RESULTS.zip"
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
        for p in ROOT.iterdir(): z.write(p,p.name)
        z.write(__file__,"run.py")
    print("FINAL",summary["status"],summary.get("pass_count",0),"/4",out,flush=True)
