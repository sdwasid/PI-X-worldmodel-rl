"""B422.07.2: static synthetic dataset pilot, no robot or physics stepping."""
import os, json, hashlib, zipfile, traceback, io
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw
H=Path.home()
B=Path.cwd()/'outputs/b409_mujoco'
O=B/('B422_07_2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
O.mkdir(parents=True)
Z=H/'B422_07_2_RESULTS.zip'
S=dict(stage='B422.07.2',status='STARTED',physics_steps=0,hardware=False,training=False,records=[],rejected=[])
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
    for seed in range(16):
        rng=np.random.default_rng(4220700+seed)
        split=('in_range' if seed%8<4 else 'wider_range') if seed<8 else ('holdout_in_range' if seed%8<4 else 'holdout_wider_range')
        m.geom_pos[:]=pos; m.cam_pos[:]=cp; m.cam_quat[:]=cq
        shifts={}
        for i,ids in groups.items():
            factor=1. if seed%8<4 else 1.5
            delta=np.r_[rng.uniform(-.018,.018)*factor,rng.uniform(-.008,.008)*factor,0.]
            m.geom_pos[ids]+=delta
            shifts[str(i)]=delta.tolist()
        camera_delta=rng.uniform(-.025,.025,3)*factor
        m.cam_pos[cam]+=camera_delta
        mujoco.mj_setState(m,d,state,spec)
        mujoco.mj_forward(m,d)
        for appearance in ('transparent','opaque'):
            m.geom_rgba[:]=rgba; m.geom_matid[:]=mat
            if appearance=='opaque':
                colors=[(.18,.58,.83,1.),(.82,.31,.22,1.)]
                if seed%2: colors=colors[::-1]
                for i,ids in groups.items():
                    m.geom_matid[ids]=-1
                    m.geom_rgba[ids]=colors[i-1]
            renderer.disable_segmentation_rendering()
            renderer.update_scene(d,camera='front_cam')
            rgb=renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(d,camera='front_cam')
            seg=renderer.render().copy()
            renderer.disable_segmentation_rendering()
            assert seg.shape==(480,640,2) and rgb.shape==(480,640,3)
            # MuJoCo segmentation channels are object ID, object type.
            # Transparent RGB visibility is not equivalent to segmentation visibility.
            geom=(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
            labels=[]; mask=np.zeros((480,640),np.uint8)
            for i,ids in groups.items():
                visible=geom & np.isin(seg[:,:,0],ids)
                y,x=np.where(visible)
                if len(x)<100: continue
                box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
                if box[2]-box[0]<12 or box[3]-box[1]<12: continue
                mask[visible]=i
                labels.append(dict(bin_id=i,category='container',bbox_xyxy=box,visible_pixels=int(len(x))))
            stem=f'{split}/scene{seed:02d}_{appearance}'
            if len(labels)!=2:
                S['rejected'].append(dict(scene=seed,appearance=appearance,labels=labels))
                continue
            (O/split).mkdir(exist_ok=True)
            Image.fromarray(rgb).save(O/(stem+'.png'))
            Image.fromarray(mask).save(O/(stem+'_mask.png'))
            vis=Image.fromarray(rgb); draw=ImageDraw.Draw(vis)
            for label in labels:
                draw.rectangle(label['bbox_xyxy'],outline='lime',width=2)
                draw.text(tuple(label['bbox_xyxy'][:2]),str(label['bin_id']),fill='yellow')
            if seed in (0,4,7): vis.save(O/(stem+'_preview.png'))
            S['records'].append(dict(scene=seed,split=split,appearance=appearance,image=stem+'.png',mask=stem+'_mask.png',labels=labels,bin_shifts_m=shifts,camera_shift_m=camera_delta.tolist()))
        print('SCENE',seed,split,'accepted',len(S['records']),flush=True)
    S['split_counts']={k:sum(r['split']==k for r in S['records']) for k in ('in_range','wider_range','holdout_in_range','holdout_wider_range')}
    S['appearance_counts']={k:sum(r['appearance']==k for r in S['records']) for k in ('transparent','opaque')}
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
    # Compare frozen RGB predictions against simulator oracle masks.
    # Oracle outputs are diagnostics only and never eligible for control.
    S['diagnostics']=[]
    for r in S['records']:
        im=Image.open(O/r['image']).convert('RGB')
        cd=np.asarray(r['camera_shift_m'])
        gt=np.array(Image.fromarray(clean(np.array(Image.open(O/r['mask'])))).resize((320,240),Image.Resampling.NEAREST))
        pred=clean(predict(im))
        truth={i:np.asarray(r['bin_shifts_m'][str(i)])[:2] for i in (1,2)}
        exact=render_template(truth,cd)
        visual=estimate(im,cd,pred)
        oracle=estimate(im,cd,gt)
        for result in (visual,oracle):
            if 'estimated_shifts_m' in result:
                result['errors_mm']={str(i):float(1000*np.linalg.norm(np.asarray(result['estimated_shifts_m'][str(i)])-truth[i])) for i in (1,2)}
        row=dict(scene=r['scene'],split=r['split'],appearance=r['appearance'],prediction_vs_label_iou=ious(pred,gt),label_vs_exact_template_iou=ious(gt,exact),prediction_vs_exact_template_iou=ious(pred,exact),visual=visual,oracle=oracle)
        S['diagnostics'].append(row)
        print('DIAGNOSTIC',json.dumps(row),flush=True)
    # Nominal frozen placement scene; no geometry perturbation and no physics.
    m.geom_pos[:]=pos; m.cam_pos[:]=cp; m.cam_quat[:]=cq
    m.geom_rgba[:]=rgba; m.geom_matid[:]=mat
    mujoco.mj_setState(m,d,state,spec); mujoco.mj_forward(m,d)
    renderer.disable_segmentation_rendering(); renderer.update_scene(d,camera='front_cam')
    im=Image.fromarray(renderer.render().copy()); im.save(O/'nominal_rgb.png')
    nominal=estimate(im,np.zeros(3))
    nominal['errors_mm']={str(i):float(1000*np.linalg.norm(np.asarray(v))) for i,v in [(int(k),v) for k,v in nominal.get('estimated_shifts_m',{}).items()]}
    S['nominal']=nominal
    S['nominal_offline_candidate_pass']=nominal['accepted'] and len(nominal['errors_mm'])==2 and max(nominal['errors_mm'].values())<=10
    S['counts']={}
    for name in ('visual','oracle'):
        rows=[r[name] for r in S['diagnostics']]
        S['counts'][name]=dict(total=len(rows),accepted=sum(r['accepted'] for r in rows),within_10mm=sum(r['accepted'] and len(r.get('errors_mm',{}))==2 and max(r['errors_mm'].values())<=10 for r in rows))
    S['status']='DIAGNOSTIC_COMPLETE'
    S['scope']='oracle diagnostic only; repeated B422.07.1 scenes, not new independent test; nominal RGB candidate only, no action authorization'
    print('COUNTS',S['counts'],'NOMINAL',nominal,'CANDIDATE',S['nominal_offline_candidate_pass'],flush=True)

except Exception as e:
    S.update(status='BLOCKED',error=repr(e))
    (O/'error.txt').write_text(traceback.format_exc())
    traceback.print_exc()
finally:
    if renderer is not None: renderer.close()
    S['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p.read_bytes())==v for p,v in protected.items())
    (O/'SUMMARY.json').write_text(json.dumps(S,indent=2))
    with zipfile.ZipFile(Z,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(O.rglob('*')):
            if p.is_file(): archive.write(p,p.relative_to(O))
        archive.write(Path(__file__),'run.py')
    print('FINAL',S['status'],'COUNTS',S.get('split_counts'),'FROZEN',S['frozen_unchanged'],'UPLOAD',Z,flush=True)
