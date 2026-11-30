"""B422.08.2 perception: static synthetic dataset pilot, no robot or physics stepping."""
import os, json, hashlib, zipfile, traceback, io
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw
H=Path.home()
B=Path.cwd()/'outputs/b409_mujoco'
O=B/('B424_04_4_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
O.mkdir(parents=True)
Z=H/'B424_04_4_RESULTS.zip'
S=dict(stage='B422.08.2 perception',status='STARTED',physics_steps=0,hardware=False,training=False,records=[],rejected=[])
sha=lambda x: hashlib.sha256(x).hexdigest()
protected={}
renderer=None
try:
    assert os.environ.get('ACTIVE_SCALE')=='0.0'
    assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
    import mujoco
    with zipfile.ZipFile(H/'B421_07_FINAL_EVIDENCE.zip') as archive:
        manifest=json.loads(archive.read('MANIFEST.json'))
        for r in manifest:
            assert sha(archive.read(r['archive']))==r['sha256'],r['archive']
            if r['archive'].startswith('experiments/'):
                p=B/r['archive'].removeprefix('experiments/')
                assert sha(p.read_bytes())==r['sha256'],str(p)
                protected[p]=r['sha256']
        with np.load(io.BytesIO(archive.read('experiments/B421_06_1/COMMON_STATE.npz')),allow_pickle=False) as f:
            state=f['placement_start'].copy()
    S['verified_manifest_files']=len(manifest)
    assert sha(np.ascontiguousarray(state).tobytes())=='62de5336c78066d373ebaaa9e48095d1c21fd2c73fdb91f7595c515a70e0bcd0'
    model_path=B/'B410_1/EP18_LIVE_MODEL.mjb'
    protected[model_path]=sha(model_path.read_bytes())
    m=mujoco.MjModel.from_binary_path(str(model_path))
    d=mujoco.MjData(m)
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    assert state.size==mujoco.mj_stateSize(m,spec)
    groups={}
    for i in (1,2):
        names=[f'b386_visual_bin{i}_{side}' for side in ('left','right','near','far')]
        names += ['b409_bin1_physical_floor' if i==1 else 'b386_visual_bin2_floor']
        ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n) for n in names]
        assert all(j>=0 for j in ids),names
        assert all(m.geom_bodyid[j]==0 for j in ids)
        groups[i]=np.asarray(ids,dtype=int)
    cam=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'front_cam')
    assert cam>=0 and m.cam_bodyid[cam]==0
    S['geom_groups']={str(k):v.tolist() for k,v in groups.items()}
    pos=m.geom_pos.copy(); rgba=m.geom_rgba.copy(); mat=m.geom_matid.copy()
    cp=m.cam_pos.copy(); cq=m.cam_quat.copy()
    # Actual scene variation, not 2D translation/mirroring. No dynamic feasibility implied.
    renderer=mujoco.Renderer(m,height=480,width=640)
    import torch
    from torch import nn
    import torch.nn.functional as F
    from scipy.ndimage import label
    class Net(nn.Module):
     def __init__(self):
      super().__init__()
      def block(a,b): return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU())
      self.a=block(3,16); self.b=block(16,32); self.c=block(32,64); self.d=block(96,32); self.e=block(48,16); self.out=nn.Conv2d(16,3,1)
     def forward(self,x):
      a=self.a(x); b=self.b(F.max_pool2d(a,2)); c=self.c(F.max_pool2d(b,2)); d=self.d(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1)); return self.out(self.e(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1)))

    weights_path=H/'B422_05_RESULTS.zip'
    protected[weights_path]=sha(weights_path.read_bytes())
    with zipfile.ZipFile(weights_path) as trained:
        weights=trained.read('model.pt')
        assert sha(weights)=='af42987f373618334d6ac378fafefe6bc8a3d9ea989672db8ac057581af3b492', 'WEIGHT_HASH_MISMATCH'
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=Net().to(device)
    model.load_state_dict(torch.load(io.BytesIO(weights),map_location=device,weights_only=True))
    model.eval()
    S['weight_sha256']=sha(weights)
    S['device']=str(device)
    S['evaluation']=[]
    def clean(a):
        b=np.zeros_like(a)
        for i in (1,2):
            l,n=label(a==i,structure=np.ones((3,3)))
            if n:
                c=np.bincount(l.ravel()); c[0]=0; b[l==c.argmax()]=i
        return b
    def predict(im):
        x=np.array(im.resize((320,240),Image.Resampling.BILINEAR),dtype=np.float32)/255.
        with torch.inference_mode():
            return model(torch.tensor(x.transpose(2,0,1)[None],device=device)).argmax(1)[0].cpu().numpy()
    # Known camera calibration and nominal geometry, not true displaced bin coordinates.
    nominal_centers={i:pos[ids[-1]].copy() for i,ids in groups.items()}
    S['nominal_centers_m']={str(i):v.tolist() for i,v in nominal_centers.items()}
    S['gate_thresholds']=dict(min_rgb_std=5.,min_mask_pixels=500,min_template_iou=.65,max_shift_m=.036)
    def render_template(shifts, camera_delta):
        m.geom_pos[:]=pos
        m.cam_pos[:]=cp
        m.cam_quat[:]=cq
        m.cam_pos[cam]+=camera_delta
        for i,ids in groups.items():
            m.geom_pos[ids]+=np.r_[shifts[i],0.]
        mujoco.mj_setState(m,d,state,spec)
        mujoco.mj_forward(m,d)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(d,camera='front_cam')
        seg=renderer.render().copy()
        renderer.disable_segmentation_rendering()
        raw=np.zeros((480,640),np.uint8)
        for i,ids in groups.items():
            raw[(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:,:,0],ids)]=i
        return np.array(Image.fromarray(clean(raw)).resize((320,240),Image.Resampling.NEAREST))
    def ious(a,b):
        return [float(((a==i)&(b==i)).sum()/max(1,((a==i)|(b==i)).sum())) for i in (1,2)]
    def estimate(im,camera_delta,pred_override=None):
        arr=np.array(im,dtype=np.float32)
        pred=clean(predict(im)) if pred_override is None else pred_override.copy()
        areas=[int((pred==i).sum()) for i in (1,2)]
        row=dict(rgb_std=float(arr.std(axis=(0,1)).mean()),pred_pixels=areas,accepted=False)
        if row['rgb_std']<5. or min(areas)<500:
            row['reason']='INPUT_OR_AREA_GATE'; return row
        # Original seed and a small deterministic multistart grid.
        # Rank feasible fits first; retain the original thresholds.
        count=0
        cache={}
        def score(candidate):
            nonlocal count
            key=tuple(np.round(np.r_[candidate[1],candidate[2]],8))
            if key not in cache:
                ds=ious(pred,render_template(candidate,camera_delta))
                cache[key]=(float(np.mean(ds)),ds)
                count+=1
            return cache[key]
        def rank(result):
            avg,ds=result
            return (min(ds)>=.65, .65*avg+.35*min(ds))
        def refine(start,steps):
            shifts={i:v.copy() for i,v in start.items()}
            result=score(shifts)
            for step in steps:
                for sweep in range(2):
                    for i in (1,2):
                        for axis in (0,1):
                            base={j:v.copy() for j,v in shifts.items()}
                            for sign in (-1,1):
                                trial={j:v.copy() for j,v in base.items()}
                                trial[i][axis]+=sign*step
                                if np.max(np.abs(trial[i]))>.036: continue
                                val=score(trial)
                                if rank(val)>rank(result):
                                    shifts,result=trial,val
            return shifts,result
        zero={1:np.zeros(2),2:np.zeros(2)}
        shifts,result=refine(zero,(.018,.009,.0045,.00225,.001125))
        if min(result[1])<.65:
            starts=[]
            for i in (1,2):
                for x in (-.024,0.,.024):
                    for y in (-.012,0.,.012):
                        trial={j:v.copy() for j,v in shifts.items()}
                        trial[i]=np.array([x,y])
                        starts.append((trial,score(trial)))
            starts.sort(key=lambda item:rank(item[1]),reverse=True)
            for trial,_ in starts[:4]:
                candidate,val=refine(trial,(.009,.0045,.00225,.001125))
                if rank(val)>rank(result): shifts,result=candidate,val
        best,detail=result
        row.update(template_ious=detail,template_evals=count,estimated_shifts_m={str(i):shifts[i].tolist() for i in (1,2)},estimated_centers_m={str(i):(nominal_centers[i]+np.r_[shifts[i],0.]).tolist() for i in (1,2)})
        row['accepted']=min(detail)>=.65
        row['reason']='PASS' if row['accepted'] else 'TEMPLATE_MISMATCH'
        return row

    S.update(stage="B424.04.4", cases=[], action_dispatched=False, active_scale=0.0)
    mujoco.mj_forward(m, d)
    axis = d.cam_xmat[cam].reshape(3, 3)[:, 0].copy()
    for moved in (1, 2):
        for dim, axis_name in enumerate(("x", "y")):
            for mm in (-20, 20):
                name = f"bin{moved}_{axis_name}{mm:+d}mm"
                m.geom_pos[:] = pos
                m.geom_pos[groups[moved], dim] += mm / 1000
                truth = np.stack([m.geom_pos[groups[i][-1]].copy() for i in (1, 2)])
                mujoco.mj_setState(m, d, state, spec)
                mujoco.mj_forward(m, d)
                renderer.disable_segmentation_rendering()
                renderer.update_scene(d, camera="front_cam")
                image = Image.fromarray(renderer.render().copy())
                image.save(O / (name + ".png"))

                row = estimate(image, np.zeros(3))
                row.update(case=name, truth_m=truth.tolist(), passed=False)
                if row["accepted"]:
                    centers = np.array([row["estimated_centers_m"][str(i)] for i in (1, 2)])
                    errors = np.linalg.norm(centers - truth, axis=1) * 1000
                    projected = centers @ axis
                    expected = np.argsort(truth @ axis)
                    observed = np.argsort(projected)
                    row.update(errors_mm=errors.tolist(),
                               expected_left_right=(expected + 1).tolist(),
                               estimated_left_right=(observed + 1).tolist(),
                               separation_m=float(abs(projected[1] - projected[0])))
                    row["passed"] = bool(np.max(errors) <= 10
                                         and row["separation_m"] > .03
                                         and np.array_equal(observed, expected))
                true_shift = {i: truth[i-1, :2] - nominal_centers[i][:2] for i in (1, 2)}
                true_mask = render_template(true_shift, np.zeros(3))
                pred_mask = clean(predict(image))
                true_fit = ious(pred_mask, true_mask)
                row["rgb_ious_at_truth"] = true_fit

                def fit_rank(values):
                    return (min(values) >= .65, .65 * float(np.mean(values)) + .35 * min(values))

                if "template_ious" in row:
                    row["truth_scores_higher"] = fit_rank(true_fit) > fit_rank(row["template_ious"])

                oracle = estimate(image, np.zeros(3), pred_override=true_mask)
                row["oracle_fit"] = oracle
                oracle_errors = None
                if oracle["accepted"]:
                    oracle_centers = np.array([oracle["estimated_centers_m"][str(i)] for i in (1, 2)])
                    oracle_errors = (1000 * np.linalg.norm(oracle_centers - truth, axis=1)).tolist()
                row["oracle_errors_mm"] = oracle_errors
                print("DIAG", name, "RGB_mm", row.get("errors_mm"), "ORACLE_mm", oracle_errors,
                      "TRUTH_SCORES_HIGHER", row.get("truth_scores_higher"), flush=True)
                S["cases"].append(row)
                print(name, "PASS" if row["passed"] else "FAIL",
                      "errors_mm", row.get("errors_mm"), "IoU", row.get("template_ious"),
                      "fit", row["reason"], flush=True)
    S["passed"] = sum(row["passed"] for row in S["cases"])
    S["status"] = "DIAGNOSTIC_COMPLETE" if len(S["cases"]) == 8 else "BLOCKED"

except Exception as e:
    S.update(status='BLOCKED',error=repr(e))
    (O/'error.txt').write_text(traceback.format_exc())
    traceback.print_exc()
finally:
    if renderer is not None: renderer.close()
    S['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p.read_bytes())==v for p,v in protected.items())
    if not S["frozen_unchanged"]:
        S["status"] = "FROZEN_INTEGRITY_FAIL"
    (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    with zipfile.ZipFile(Z,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(O.rglob('*')):
            if p.is_file(): archive.write(p,p.relative_to(O))
        archive.write(Path(__file__),'run.py')
    print('FINAL',S['status'],'COUNTS',S.get('split_counts'),'FROZEN',S['frozen_unchanged'],'UPLOAD',Z,flush=True)

raise SystemExit(0 if S["status"] == "DIAGNOSTIC_COMPLETE" else 1)
