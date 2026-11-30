#!/usr/bin/env python3
"""B425.03 preflight: read-only source audit and static MuJoCo observations.
No model inference, no mj_step, no hardware calls. Mapping certification is a separate gate.
"""
import os, sys, json, zipfile, hashlib, time, subprocess, traceback, io, shutil
from pathlib import Path
H=Path.home(); R=H/'Projects/SO101-ACT-Residual-PPO'; B=R/'outputs/b409_mujoco'; L=H/'Downloads/lerobot061-src'
O=R/'outputs/B425_03'/time.strftime('%Y%m%d_%H%M%S'); O.mkdir(parents=True,exist_ok=True) if '--worker' not in sys.argv else None

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def save(p,d):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)); t.replace(p)
def find_archive(name, digest):
    for base in (H,H/'Downloads'):
        for p in sorted(base.glob(name+'*.zip')):
            if sha(p)==digest: return p
    raise RuntimeError('MISSING_OR_CHANGED_ARCHIVE '+name)
def gate():
    assert os.environ.get('ACTIVE_SCALE')=='0.0','ACTIVE_SCALE'
    assert not any('APPROVED' in k and ('HARDWARE' in k or 'SO101' in k) for k in os.environ),'HARDWARE_AUTH_ENV'

def worker(out):
    gate()
    cg=next(x.split(':',2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    cp=Path('/sys/fs/cgroup')/cg.lstrip('/')
    for name,cap in [('memory.max',6*1024**3),('memory.swap.max',512*1024**2)]:
        v=(cp/name).read_text().strip(); assert v.isdigit() and int(v)<=cap,'RESOURCE_LIMIT_NOT_ACTIVE '+name
    import numpy as np, mujoco
    from PIL import Image
    archive=find_archive('B423_02_3_4_RESULTS','4459d6c64ca26a7edfbc43b0c47c2c971ca274c7560352a8b52f46a433884faa')
    with zipfile.ZipFile(archive) as z:
        with np.load(io.BytesIO(z.read('EP18_C1_V0_LIFT_STATE.npz')),allow_pickle=False) as n:
            common=n['integration_state'].copy(); expected_q=n['qpos'].copy(); expected_ctrl=n['ctrl'].copy(); model_hash=str(n['model_sha256'].item()); expected_obj=n['object_xyz'].copy()
    p=B/'B410_1/EP18_LIVE_MODEL.mjb'; assert sha(p)==model_hash,'MODEL_HASH'
    m=mujoco.MjModel.from_binary_path(str(p)); d=mujoco.MjData(m); spec=mujoco.mjtState.mjSTATE_INTEGRATION
    assert common.shape==(mujoco.mj_stateSize(m,spec),) and np.isfinite(common).all()
    mujoco.mj_setState(m,d,common,spec); mujoco.mj_forward(m,d)
    actual=np.empty_like(common); mujoco.mj_getState(m,d,actual,spec)
    assert np.array_equal(actual,common) and np.array_equal(d.qpos,expected_q) and np.array_equal(d.ctrl,expected_ctrl),'STATE_RESTORE'
    def name(typ,i): return mujoco.mj_id2name(m,typ,i)
    joints=[dict(id=i,name=name(mujoco.mjtObj.mjOBJ_JOINT,i),type=int(m.jnt_type[i]),qposadr=int(m.jnt_qposadr[i]),dofadr=int(m.jnt_dofadr[i]),limited=bool(m.jnt_limited[i]),range=m.jnt_range[i].tolist()) for i in range(m.njnt)]
    actuators=[dict(id=i,name=name(mujoco.mjtObj.mjOBJ_ACTUATOR,i),trntype=int(m.actuator_trntype[i]),trnid=m.actuator_trnid[i].tolist(),gear=m.actuator_gear[i].tolist(),ctrlrange=m.actuator_ctrlrange[i].tolist(),ctrllimited=bool(m.actuator_ctrllimited[i]),biastype=int(m.actuator_biastype[i]),gainprm=m.actuator_gainprm[i].tolist(),biasprm=m.actuator_biasprm[i].tolist()) for i in range(m.nu)]
    cams=[name(mujoco.mjtObj.mjOBJ_CAMERA,i) for i in range(m.ncam)]
    save(out/'SIM_CONTRACT.json',dict(model=str(p),model_sha256=model_hash,initial_archive=str(archive),joints=joints,actuators=actuators,cameras=cams,qpos=d.qpos.tolist(),ctrl=d.ctrl.tolist(),timestep=float(m.opt.timestep),time=float(d.time),expected_object_xyz=expected_obj.tolist()))
    images=[]; renderer=None
    try:
        renderer=mujoco.Renderer(m,height=480,width=640)
        for label in ('front','wrist'):
            choices=[x for x in cams if x and label in x.lower()]; assert len(choices)==1,(label,choices)
            renderer.update_scene(d,camera=choices[0]); rgb=renderer.render().copy(); assert rgb.shape==(480,640,3) and rgb.dtype==np.uint8
            Image.fromarray(rgb).save(out/(label+'.png')); images.append(dict(label=label,camera=choices[0],shape=list(rgb.shape),std=float(rgb.std())))
    finally:
        if renderer is not None: renderer.close()
        after=np.empty_like(common); mujoco.mj_getState(m,d,after,spec); assert np.array_equal(after,common),'STATIC_STATE_CHANGED'
        save(out/'STATIC_RENDER.json',dict(images=images,state_unchanged=True,simulation_stepped=False,model_sha256_after=sha(p),archive_sha256_after=sha(archive)))
    assert all(x['std']>0 for x in images) and len(images)==2

def main():
    gate(); assert Path.cwd()==R,'RUN_FROM_PROJECT_ROOT'
    out=O
    # Search only relevant source and small metadata, not model weights or video files.
    roots=[R/'src',R/'scripts',R/'outputs',L/'src/lerobot/robots',L/'src/lerobot/motors',L/'outputs']
    keys=('ACT_TO_MUJOCO','MUJOCO_TO_ACT','act_to_mujoco','mujoco_to_act','B379','gripper_mapping','gripper_to_mujoco','joint_mapping','action_units','MotorNormMode','RANGE_M100_100','RANGE_0_100')
    matches=[]; selected=[]; seen=set(); cap=24*1024**2; total=0
    for root in roots:
        if not root.is_dir(): continue
        for folder,dirs,files in os.walk(root):
            dirs[:]=[x for x in dirs if x not in ('.git','__pycache__','wandb','checkpoints','videos','data','tokenizer','site-packages') and not x.startswith('B425_03')]
            for fn in files:
                p=Path(folder)/fn
                if p.suffix not in ('.py','.json','.md','.yaml','.yml','.xml') or p.is_symlink(): continue
                try:
                    if p.stat().st_size>2*1024**2 or p.resolve() in seen: continue
                    seen.add(p.resolve()); text=p.read_text(errors='replace')
                except OSError: continue
                hits=[k for k in keys if k.lower() in text.lower() or k.lower() in str(p).lower()]
                # Avoid giant generated placement workers unless they contain a direct mapping.
                if not hits: continue
                rank=0 if ('b379' in str(p).lower() or any(k in text.lower() for k in ('act_to_mujoco','mujoco_to_act'))) else 1 if p.suffix=='.py' else 2
                matches.append(dict(path=str(p),hits=hits,sha256=sha(p),size=p.stat().st_size,rank=rank))
    matches.sort(key=lambda x:(x['rank'],x['size'],x['path']))
    for i,row in enumerate(matches):
        if total+row['size']>cap or len(selected)>=200: continue
        p=Path(row['path']); dest=out/'source'/f'{i:04d}_{p.name}'; dest.parent.mkdir(exist_ok=True); shutil.copyfile(p,dest); row['member']=str(dest.relative_to(out)); selected.append(row); total+=row['size']
    save(out/'MAPPING_INVENTORY.json',dict(matches=matches,selected=len(selected),truncated=len(selected)<len(matches),bytes=total))
    # Read dataset metadata without loading videos or weights.
    data=H/'.cache/huggingface/lerobot/local/so101_pick_place_left_to_right_final75/meta'
    for fn in ('info.json','stats.json'):
        p=data/fn
        if p.is_file() and p.stat().st_size<4*1024**2: shutil.copyfile(p,out/('DATA_'+fn))
    frozen={}; errors=[]; rc=None
    try:
        f=H/'B421_07_FINAL_EVIDENCE.zip'
        with zipfile.ZipFile(f) as z:
            manifest=json.loads(z.read('MANIFEST.json')); assert len(manifest)==56
            for r in manifest:
                assert hashlib.sha256(z.read(r['archive'])).hexdigest()==r['sha256']
                if r['archive'].startswith('experiments/'):
                    p=B/r['archive'].removeprefix('experiments/'); assert sha(p)==r['sha256'],str(p); frozen[p]=r['sha256']
        frozen[f]=sha(f)
        mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
        assert mem>=8*1024**3,'AVAILABLE_MEMORY_BELOW_8G'
        assert shutil.disk_usage(R).free>=4*1024**3,'DISK_FREE_BELOW_4G'
        env=dict(os.environ,MUJOCO_GL='egl',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
        cmd=['systemd-run','--user','--scope','--quiet','-p','MemoryMax=6G','-p','MemorySwapMax=512M','-p','CPUQuota=200%','timeout','--kill-after=5s','90s',sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(out)]
        rc=subprocess.call(cmd,env=env)
    except Exception: errors.append(traceback.format_exc())
    unchanged=bool(frozen) and all(p.is_file() and sha(p)==h for p,h in frozen.items())
    render= json.loads((out/'STATIC_RENDER.json').read_text()) if (out/'STATIC_RENDER.json').is_file() else {}
    summary=dict(stage='B425.03',status='MAPPING_REVIEW_REQUIRED' if rc==0 and unchanged else 'PREFLIGHT_INCOMPLETE',mapping_matches=len(matches),source_files=len(selected),render_returncode=rc,static_images=len(render.get('images',[])),frozen_manifest_entries=56 if frozen else 0,frozen_unchanged=unchanged,mapping_certified=False,model_inference=False,simulation_stepped=False,hardware_access_attempted=False,training_started=False,active_scale=0.0,errors=errors)
    save(out/'SUMMARY.json',summary)
    dest=H/'B425_03_RESULTS.zip'; tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(out))
        z.write(Path(__file__).resolve(),'run.py')
    with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
    tmp.replace(dest); print(json.dumps(summary,indent=2)); print('ARCHIVE:',dest)
if __name__=='__main__':
    if '--worker' in sys.argv:
        out=Path(sys.argv[-1])
        try: worker(out)
        except Exception: (out/'WORKER_ERROR.txt').write_text(traceback.format_exc()); raise
    else: main()
