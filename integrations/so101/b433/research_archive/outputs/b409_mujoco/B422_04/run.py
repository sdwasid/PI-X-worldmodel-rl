"""B422.04: static synthetic dataset pilot, no robot or physics stepping."""
import os, json, hashlib, zipfile, traceback, io
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw
H=Path.home()
B=Path.cwd()/'outputs/b409_mujoco'
O=B/('B422_04_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
O.mkdir(parents=True)
Z=H/'B422_04_RESULTS.zip'
S=dict(stage='B422.04',status='STARTED',physics_steps=0,hardware=False,training=False,records=[],rejected=[])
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
    for seed in range(24):
        rng=np.random.default_rng(4220400+seed)
        split='train' if seed<16 else 'val' if seed<20 else 'test'
        m.geom_pos[:]=pos; m.cam_pos[:]=cp; m.cam_quat[:]=cq
        shifts={}
        for i,ids in groups.items():
            delta=np.zeros(3) if seed==0 else np.r_[rng.uniform(-.018,.018),rng.uniform(-.008,.008),0.]
            m.geom_pos[ids]+=delta
            shifts[str(i)]=delta.tolist()
        camera_delta=np.zeros(3) if seed==0 else rng.uniform(-.025,.025,3)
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
            if seed in (0,16,20,23): vis.save(O/(stem+'_preview.png'))
            S['records'].append(dict(scene=seed,split=split,appearance=appearance,image=stem+'.png',mask=stem+'_mask.png',labels=labels,bin_shifts_m=shifts,camera_shift_m=camera_delta.tolist()))
        print('SCENE',seed,split,'accepted',len(S['records']),flush=True)
    S['split_counts']={k:sum(r['split']==k for r in S['records']) for k in ('train','val','test')}
    S['appearance_counts']={k:sum(r['appearance']==k for r in S['records']) for k in ('transparent','opaque')}
    S['status']='DATASET_PILOT_COMPLETE' if len(S['records'])==48 else 'DATASET_PILOT_PARTIAL'
    S['scope']='static disposable model render variants; segmentation-derived visible bounds, not real RGB ground truth or dynamically feasible states'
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
