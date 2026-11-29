"""B422.08.2 perception: static synthetic dataset pilot, no robot or physics stepping."""
import os, json, hashlib, zipfile, traceback, io
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw
H=Path.home()
B=Path.cwd()/'outputs/b409_mujoco'
O=B/('B424_04_12_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
O.mkdir(parents=True)
Z=H/'B424_04_12_RESULTS.zip'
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
    def estimate_original(im,camera_delta,pred_override=None):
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
        starts = {}
        for i in (1, 2):
            for x in (-.024, -.012, 0., .012, .024):
                for y in (-.024, -.012, 0., .012, .024):
                    trial = {j: v.copy() for j, v in shifts.items()}
                    trial[i] = np.array([x, y])
                    key = tuple(np.round(np.r_[trial[1], trial[2]], 8))
                    starts[key] = (trial, score(trial))

        ranked = sorted(starts.values(), key=lambda item: rank(item[1]), reverse=True)
        for trial, _ in ranked[:6]:
            candidate, value = refine(trial, (.006, .003, .0015, .00075))
            if rank(value) > rank(result):
                shifts, result = candidate, value
        best,detail=result
        row.update(template_ious=detail,template_evals=count,estimated_shifts_m={str(i):shifts[i].tolist() for i in (1,2)},estimated_centers_m={str(i):(nominal_centers[i]+np.r_[shifts[i],0.]).tolist() for i in (1,2)})
        row['accepted']=min(detail)>=.65
        row['reason']='PASS' if row['accepted'] else 'TEMPLATE_MISMATCH'
        return row

    S.update(stage="B424.04.12", cases=[], action_dispatched=False, active_scale=0.0)
    mujoco.mj_forward(m, d)
    axis = d.cam_xmat[cam].reshape(3, 3)[:, 0].copy()
    def render_rgb(displacement):
        m.geom_pos[:] = pos
        for i in (1, 2):
            m.geom_pos[groups[i], :2] += displacement[i-1]
        mujoco.mj_setState(m, d, state, spec)
        mujoco.mj_forward(m, d)
        renderer.disable_segmentation_rendering()
        renderer.update_scene(d, camera="front_cam")
        return renderer.render().copy()

    def small(rgb):
        return np.asarray(Image.fromarray(rgb).resize((320, 240),
                          Image.Resampling.BOX), dtype=np.int16)

    def locate(rgb):
        target = small(rgb)
        cache = {}
        def score(q):
            key = tuple(q.ravel())
            if key not in cache:
                candidate = small(render_rgb(q / 1000.0))
                cache[key] = float(np.abs(candidate - target).mean())
            return cache[key]

        q = np.zeros((2, 2), dtype=int)
        best = score(q)
        for step in (6, 2, 1):
            for sweep in range(2):
                changed = False
                for box in range(2):
                    for dim in range(2):
                        base = q.copy()
                        offsets = range(-36, 37, 6) if step == 6 else range(-3*step, 3*step+1, step)
                        for delta in offsets:
                            trial = base.copy()
                            trial[box, dim] += delta
                            if abs(trial[box, dim]) > 36:
                                continue
                            loss = score(trial)
                            if loss < best:
                                q, best, changed = trial, loss, True
                if not changed:
                    break
        if best > .25:
            for sweep in range(2):
                before = best
                for box in range(2):
                    for dim in range(2):
                        base = q.copy()
                        for value in range(-36, 37):
                            trial = base.copy()
                            trial[box, dim] = value
                            loss = score(trial)
                            if loss < best:
                                q, best = trial, loss
                if best == before or best <= .25:
                    break
        # 按盒联合搜索局部 XY，两个盒子都从粗搜索结果出发。
        if best > .25:
            q = q.astype(float)
            for sweep in range(2):
                before = best
                for box in range(2):
                    base = q.copy()
                    for dx in np.arange(-2, 2.01, .5):
                        for dy in np.arange(-2, 2.01, .5):
                            trial = base.copy()
                            trial[box] += [dx, dy]
                            if np.max(np.abs(trial[box])) > 36:
                                continue
                            loss = score(trial)
                            if loss < best:
                                q, best = trial, loss
                if best == before or best == 0:
                    break
        return q, best, len(cache)

    nom = np.stack([nominal_centers[i] for i in (1, 2)])
    def evaluate(name, split, rgb, truth):
        shift_mm, loss, evaluations = locate(rgb)
        fitted = nom.copy()
        fitted[:, :2] += shift_mm / 1000.0
        errors = 1000 * np.linalg.norm(fitted - truth, axis=1)
        projection = fitted @ axis
        separation = float(abs(projection[1] - projection[0]))
        route = np.argsort(projection)
        correct_route = np.array_equal(route, np.argsort(truth @ axis))
        passed = bool(loss <= .25 and max(errors) <= 10 and separation > .03 and correct_route)
        row = dict(case=name, split=split, errors_mm=errors.tolist(),
                   estimated_centers_m=fitted.tolist(), truth_m=truth.tolist(),
                   route=(route+1).tolist(), separation_m=separation,
                   rgb_mae=loss, accepted=bool(loss <= .25), evaluations=evaluations, passed=passed)
        if split == "regression":
            # 搜索结束后独立重渲染，同时检查同一输入重复渲染的一致性。
            displacement = (truth - nom)[:, :2]
            reference = small(rgb)
            at_truth = small(render_rgb(displacement))
            at_truth_repeat = small(render_rgb(displacement))
            at_zero = small(render_rgb(np.zeros((2, 2))))
            row["archive_vs_truth_mae"] = float(np.abs(reference - at_truth).mean())
            row["archive_vs_zero_mae"] = float(np.abs(reference - at_zero).mean())
            row["truth_repeat_mae"] = float(np.abs(at_truth - at_truth_repeat).mean())
            if not passed:
                Image.fromarray(rgb).save(O / (name + "_archive.png"))
                Image.fromarray(render_rgb(displacement)).save(O / (name + "_truth.png"))
                print("RENDER_CHECK", name, "archive_vs_truth", row["archive_vs_truth_mae"],
                      "archive_vs_zero", row["archive_vs_zero_mae"],
                      "repeat", row["truth_repeat_mae"], flush=True)
        S["cases"].append(row)
        print(split, name, "PASS" if passed else "FAIL",
              "errors_mm", errors.round(2), flush=True)

    zero = np.zeros((2, 2))
    cold = small(render_rgb(zero))
    warm1 = small(render_rgb(zero))
    warm2 = small(render_rgb(zero))
    S["warmup"] = dict(
        first_to_second_mae=float(np.abs(cold - warm1).mean()),
        second_to_third_mae=float(np.abs(warm1 - warm2).mean()),
    )
    print("WARMUP", S["warmup"], flush=True)
    assert S["warmup"]["second_to_third_mae"] <= .01, "RENDER_NOT_STABLE"
    with zipfile.ZipFile(H / "B424_04_6_RESULTS.zip") as previous:
        prior = json.loads(previous.read("SUMMARY.json"))
        assert prior["frozen_unchanged"] and len(prior["cases"]) == 24
        for row in prior["cases"]:
            name = row["case"]
            with Image.open(io.BytesIO(previous.read(name + ".png"))) as im:
                rgb = np.array(im.convert("RGB"))
            truth = np.asarray(row["truth_m"], dtype=float)
            evaluate(name, "archived", rgb, truth)
            fresh = render_rgb((truth - nom)[:, :2])
            evaluate(name, "regression", fresh, truth)

    # 两个盒子同时移动。生成图像之后，估计器从零位移开始搜索。
    new_cases = [
        ((11,-17),(-13,19)), ((-11,17),(13,-19)),
        ((17,11),(-19,-13)), ((-17,-11),(19,13)),
        ((0,-23),(0,11)), ((0,23),(0,-11)),
        ((13,0),(0,-23)), ((-13,0),(0,23))
    ]
    for i, offsets in enumerate(new_cases, 1):
        displacement = np.array(offsets, dtype=float) / 1000
        truth = nom.copy()
        truth[:, :2] += displacement
        rgb = render_rgb(displacement)
        evaluate(f"new_{i:02d}", "new", rgb, truth)

    fractional_cases = [
        ((10.5,-16.5),(-12.5,18.5)),
        ((-14.5,9.5),(17.5,-13.5)),
        ((-24.5,0.5),(1.5,2.5)),
        ((2.5,21.5),(-1.5,-22.5)),
    ]
    for i, offsets in enumerate(fractional_cases, 1):
        displacement = np.asarray(offsets, dtype=float) / 1000
        truth = nom.copy()
        truth[:, :2] += displacement
        evaluate(f"fractional_{i:02d}", "fractional",
                 render_rgb(displacement), truth)

    nominal = render_rgb(np.zeros((2, 2)))
    occluded = nominal.copy()
    h, w = nominal.shape[:2]
    occluded[h//4:3*h//4, w//4:3*w//4] = 0
    rng = np.random.default_rng(424049)
    negative_images = {
        "black": np.zeros_like(nominal),
        "white": np.full_like(nominal, 255),
        "gray": np.full_like(nominal, 127),
        "noise": rng.integers(0, 256, nominal.shape, dtype=np.uint8),
        "occluded": occluded,
    }
    S["negative"] = {}
    for name, image in negative_images.items():
        _, loss, evaluations = locate(image)
        S["negative"][name] = dict(rejected=bool(loss > .25),
                                   rgb_mae=loss, evaluations=evaluations)
        print("NEGATIVE", name, "REJECT" if loss > .25 else "ACCEPT", loss, flush=True)
    S["rgb_mae_limit"] = .25
    S["counts"] = {}
    for split in ("regression", "new", "fractional"):
        rows = [r for r in S["cases"] if r["split"] == split]
        S["counts"][split] = dict(passed=sum(r["passed"] for r in rows), total=len(rows))
    expected = {"regression": 24, "new": 8, "fractional": 4}
    archived = [r for r in S["cases"] if r["split"] == "archived"]
    rejected = [r["case"] for r in archived if not r["accepted"]]
    S["archive_check"] = dict(total=len(archived),
                              passed=sum(r["passed"] for r in archived),
                              rejected=rejected)
    history_ok = (len(archived) == 24 and S["archive_check"]["passed"] == 23
                  and rejected == ["bin1_x-25_y+0"])
    print("ARCHIVE_CHECK", S["archive_check"], flush=True)
    positives_ok = all(S["counts"][k] == dict(passed=n, total=n)
                       for k, n in expected.items())
    negatives_ok = sum(r["rejected"] for r in S["negative"].values()) == 5
    S["status"] = "STATIC_RGB_GATE_PASS" if history_ok and positives_ok and negatives_ok else "STATIC_RGB_GATE_FAIL"
    print("RGB_REGISTRATION", S["counts"], flush=True)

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

raise SystemExit(0 if S["status"] == "STATIC_RGB_GATE_PASS" else 1)
