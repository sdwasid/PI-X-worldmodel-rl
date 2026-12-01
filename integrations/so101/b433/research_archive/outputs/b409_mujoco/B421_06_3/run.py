"""Simulation-only paired symbolic language routing with a shared grasp prefix.
No new grasp synthesis or learned language routing.
"""
import os, ast, json, hashlib, types, time, traceback, zipfile
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares, lsq_linear
assert os.environ.get('ACTIVE_SCALE') == '0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
B=Path.cwd()/'outputs/b409_mujoco'; OUT=B/'B421_06_3'; OUT.mkdir(exist_ok=True)
MAX_SECONDS=180.; MAX_PROBES=45000; MAX_COMMITS=1500
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protected={}
for rel,h in {
'B421_04_10/run.py':'3691a5de2b0bd313d637cf624d3ef20c4ddb588846b5b1b1a7202a5f13442fcf',
'B421_04_7/run.py':'66c076e1dbeef988f268641efdbd33fb716e5b8d6d5c783462b9f850472de4d6',
'B421_04_7/B421_04_7_FINAL.json':'2a006ac68601db8783d0c75b11cc932063e9e8d9de979fff990db1958a852b5c',
'B421_04_7/EP18_right_CONTAINED_LOWER_placement_trace.json':'12c047d6638a419075376508e8959a9ee4bd94191eeeeb762707b505ccf0ed5b'}.items():
    p=B/rel; assert sha(p)==h,rel; protected[p]=h
# Import the same definitions as the preceding placement experiment.
p=B/'B411_02/run.py'; text=p.read_text(); anchor="\nsummary={'stage':'B411.02'"; assert text.count(anchor)==1
old=types.ModuleType('b421_grasp_defs'); exec(compile(text.split(anchor)[0],str(p),'exec'),old.__dict__)
protected.update(old.protected)
for snap,trace in old.CFG.values():
    for rel in (snap,trace): protected[B/rel]=sha(B/rel)

for rel,h in {'B421_05_2/run.py':'bdeaf81b69d08e485fdcdb653d923b7cbd60e4e35eb500d25c63191630ed6dab', 'B421_05_2/B421_05_2_FINAL.json':'a70a766955dace474c4f8bc9fd45143181f5e998dfb77a78921c7d61343c65a1'}.items():
    p=B/rel; assert sha(p)==h,rel; protected[p]=h

def place(c,direction,route,deadline,mode="screen", supplied_plan=None, vla_prior=None):
    m,d,w=c.m,c.d,c.w; fk=mujoco.MjData(m); trial=c.trial; clone=old.prev.v.clone_state
    def gid(name):
        i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name); assert i>=0,name; return i
    bins=[gid('b409_bin1_physical_floor'),gid('b386_visual_bin2_floor')]
    cam=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'front_cam'); assert cam>=0
    # Camera-right axis; explicit symbolic router, not a learned goal selector.
    right=d.cam_xmat[cam].reshape(3,3)[:,0]
    bins.sort(key=lambda i: float(d.geom_xpos[i]@right)); goal_id=bins[direction=='right']; center=d.geom_xpos[goal_id].copy()
    bin_index=1 if goal_id==gid('b409_bin1_physical_floor') else 2
    walls=[gid(f'b386_visual_bin{bin_index}_{x}') for x in ('left','right','near','far')]
    all_walls=[gid(f'b386_visual_bin{k}_{x}') for k in (1,2) for x in ('left','right','near','far')]
    def extent(data,i): return np.abs(data.geom_xmat[i].reshape(3,3))@m.geom_size[i,:3]
    wall_top=max(float(d.geom_xpos[i,2]+extent(d,i)[2]) for i in all_walls)

    CLEARANCE_MARGIN = .008
    CLEARANCE_TARGET = .012

    def bottom(data):
        return float(
            data.geom_xpos[c.obj,2]
            - extent(data,c.obj)[2]
        )

    def top_clear(data):
        return (
            bottom(data)
            >= wall_top + CLEARANCE_MARGIN
        )

    support_ids={i for i in range(m.ngeom) if int(m.geom_bodyid[i])==0 and (w.name(i) or '').startswith(('b409_table_','b409_bin1_physical_floor'))}
    support_ids.add(goal_id)
    def supports(data):
        return [int(x.geom2) if int(x.geom1)==c.obj else int(x.geom1) for x in data.contact[:data.ncon] if c.obj in (int(x.geom1),int(x.geom2)) and int(m.geom_bodyid[int(x.geom2) if int(x.geom1)==c.obj else int(x.geom1)])==0]
    # Explicit regional mapping: only the observed coplanar right table is eligible.
    target_support_ids={goal_id}
    if direction=='right':
        table=gid('b409_table_far')
        assert int(m.geom_bodyid[table])==0
        assert m.geom_type[table]==mujoco.mjtGeom.mjGEOM_BOX
        assert m.geom_type[goal_id]==mujoco.mjtGeom.mjGEOM_BOX
        assert abs((d.geom_xpos[table,2]+extent(d,table)[2])-(center[2]+extent(d,goal_id)[2]))<=1e-6
        target_support_ids.add(table)

    def target_contact(data,x):
        ids={int(x.geom1),int(x.geom2)}
        if c.obj not in ids or len(ids)!=2: return False
        i=next(iter(ids-{c.obj}))
        if i not in target_support_ids or not inside(data): return False
        p=np.asarray(x.pos)
        top=float(center[2]+extent(data,goal_id)[2])
        if abs(p[2]-top)>.002 or bottom(data)<top-.003: return False
        if abs(float(x.frame[2]))<.9: return False
        if np.any(np.abs(p[:2]-center[:2])>m.geom_size[goal_id,:2]-.004): return False
        if np.any(np.abs(p[:2]-data.geom_xpos[i,:2])>extent(data,i)[:2]+1e-6): return False
        return True

    def loaded_support(data):
        force=0.
        for i in range(data.ncon):
            x=data.contact[i]
            if target_contact(data,x):
                cf=np.zeros(6); mujoco.mj_contactForce(m,data,i,cf)
                force+=max(0.,float(cf[0]))
        return force

    def target_supported(data):
        return inside(data) and loaded_support(data)>0.

    def inside(data):
        # Conservative footprint containment within the designated floor footprint.
        return bool(np.all(np.abs(data.geom_xpos[c.obj,:2]-center[:2])+extent(data,c.obj)[:2] <= m.geom_size[goal_id,:2]-.004))
    pos=d.geom_xpos[w.fid].copy(); rot=d.geom_xmat[w.fid].copy(); obj=d.geom_xpos[c.obj].copy(); jaw=float(d.ctrl[c.a[5]])
    def gap(q):
        fk.qpos[:]=d.qpos; fk.qpos[c.q[5]]=q; mujoco.mj_forward(m,fk); return np.linalg.norm(fk.geom_xpos[w.fid]-fk.geom_xpos[w.mid])
    sign=-1 if gap(max(c.lo[5],jaw-.005))<gap(min(c.hi[5],jaw+.005)) else 1
    from collections import Counter
    rejects=Counter()
    ref_local=c.ref_rotation.reshape(3,3).T@c.ref
    def slips(data):
        relative=data.geom_xpos[c.obj]-data.geom_xpos[w.fid]
        return (float(np.linalg.norm(data.geom_xmat[w.fid].reshape(3,3).T@relative-ref_local)*1000),float(np.linalg.norm(relative-c.ref)*1000))
    trace=[]; probes=0; row=dict(route=route,events=[],bin_index=bin_index,target_xy=center[:2].tolist(),camera_right_axis=right.tolist(),placement_pass=False,phase='TRANSFER',max_slip_mm=0.)
    def budget():
        if time.monotonic() >= deadline or probes >= MAX_PROBES or len(trace) >= MAX_COMMITS:
            raise RuntimeError('PLACEMENT_BUDGET_EXHAUSTED')
    def transition(phase):
        row['phase']=phase; row['events'].append(dict(phase=phase,steps=len(trace),probes=probes))
        print('PHASE',direction,route,phase,flush=True)
    def record_wrong_support(data, ids):
        report=row.setdefault('wrong_support_detail',{})
        for i in set(ids):
            if i==goal_id: continue
            key=str(i)+':'+str(w.name(i))
            item=report.setdefault(key,dict(count=0, geom_id=i,
                name=w.name(i), center=data.geom_xpos[i].tolist(),
                size=m.geom_size[i].tolist(),
                top_m=float(data.geom_xpos[i,2]+extent(data,i)[2]),
                target_name=w.name(goal_id),
                target_top_m=float(center[2]+extent(data,goal_id)[2]),
                contacts=[]))
            item['count']+=1
            if len(item['contacts'])<5:
                for k in range(data.ncon):
                    contact=data.contact[k]
                    if {int(contact.geom1),int(contact.geom2)}=={int(c.obj),i}:
                        cf=np.zeros(6); mujoco.mj_contactForce(m,data,k,cf)
                        item['contacts'].append(dict(position=contact.pos.tolist(),
                            distance_m=float(contact.dist), normal_force_N=float(cf[0]),
                            object_bottom_m=bottom(data), inside=inside(data)))
    def valid(data,phase):
        nonlocal probes
        budget(); probes+=1
        f,opp,support,bad=c.metrics(data); slip,world_slip=slips(data)
        def reject(reason):
            rejects[reason]+=1
            return False,f,slip
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and np.isfinite(data.ctrl).all() and np.isfinite(f).all() and np.isfinite(slip) and np.isfinite(world_slip)):
            return reject('NONFINITE_SIM_STATE')
        if bad: return reject('FORBIDDEN_CONTACT:'+str(bad[0]))
        if max(f)>12: return reject('FORCE_LIMIT')
        if w.clearance(data)[0]<=0: return reject('CLEARANCE')
        relative=rot.reshape(3,3).T@data.geom_xmat[w.fid].reshape(3,3)
        angle=float(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))
        if phase in ('CLEAR_WALLS','TRANSFER','LOWER') and angle>np.deg2rad(20): return reject('ORIENTATION')
        ids=supports(data)
        if any(i not in support_ids for i in ids):
            record_wrong_support(data,ids)
            return reject('WRONG_SUPPORT')
        if phase in ('TRANSFER','CLEAR_WALLS') and ids:
            return reject('TRANSFER_SUPPORT')

        if phase=='TRANSFER' and not top_clear(data):
            return reject('OBJECT_WALL_CLEARANCE')

        if phase in ('LOWER','RELEASE') and not inside(data):
            return reject('OBJECT_OUTSIDE_TARGET')


        if phase in ('LOWER','RELEASE'):
            for x in data.contact[:data.ncon]:
                pair=(int(x.geom1),int(x.geom2))
                if c.obj in pair:
                    other=pair[1] if pair[0]==c.obj else pair[0]
                    if other in ids and not target_contact(data,x):
                        record_wrong_support(data,ids)
                        return reject('WRONG_TARGET_SUPPORT')
        if phase in ('CLEAR_WALLS','TRANSFER','LOWER'):
            if min(f)<.8: return reject('LOW_FORCE')
            if not opp: return reject('NORMALS')
            if slip>5: return reject('LOCAL_SLIP')
        return True,f,slip

    def step_cart_original(targetpos,phase):
        nonlocal jaw

        budget()

        current=d.ctrl[c.a].copy()
        actual=d.qpos[c.q[:5]].copy()

        jp=np.zeros((3,m.nv))
        jr=np.zeros((3,m.nv))

        mujoco.mj_jacGeom(
            m,d,jp,jr,w.fid
        )

        J=jp[:,c.vel[:5]]

        R=d.geom_xmat[w.fid].reshape(3,3)
        R0=rot.reshape(3,3)

        initial_error=float(
            np.linalg.norm(
                targetpos-d.geom_xpos[w.fid]
            )*1000
        )

        e=targetpos-d.geom_xpos[w.fid]

        e=e*min(
            1.,
            .002/max(np.linalg.norm(e),1e-12)
        )

        er=.5*sum(
            np.cross(R[:,i],R0[:,i])
            for i in range(3)
        )

        weight=(
            .025 if route=='LOCAL_POSE'
            else .008
        )

        f0=np.asarray(c.metrics(d)[0])

        jaw0=float(d.qpos[c.q[5]])

        best=None

        seen=set()

        best_data=mujoco.MjData(m)

        def evaluate(arm,j):
            nonlocal best

            t=np.r_[arm,j]

            if not np.isfinite(t).all():
                return False

            if np.any(t<c.lo) or np.any(t>c.hi):
                return False

            key=tuple(np.round(t,9))

            if key in seen:
                return False

            seen.add(key)

            clone(m,d,trial)

            records=[]
            penalty=0.

            # 每个预测物理步都必须通过原有安全检查。
            # 只提交已经逐步检查通过的仿真状态。

            for _ in range(3):

                c.advance(trial,t)

                good,f,slip=valid(trial,phase)

                if not good:
                    return False

                _,world_slip=slips(trial)

                error=float(
                    np.linalg.norm(
                        targetpos-
                        trial.geom_xpos[w.fid]
                    )*1000
                )

                penalty+=(
                    .02*sum(
                        (x-2.)**2 for x in f
                    )
                    +.03*(f[0]-f[1])**2
                    +.02*slip**2
                )

                records.append(dict(
                    phase=phase,
                    object_xyz=(
                        trial.geom_xpos[c.obj].tolist()
                    ),
                    force_N=list(f),
                    slip_mm=slip,
                    world_relative_change_mm=world_slip,
                    target=t.tolist(),
                    tracking_error_mm=error,
                    object_bottom_m=bottom(trial),
                    wall_clearance_mm=(
                        bottom(trial)-wall_top
                    )*1000.,
                ))

                # 下降阶段检测到目标支撑后，
                # 不继续提交额外下降物理步。

                if (
                    phase=='LOWER'
                    and target_supported(trial)
                    and inside(trial)
                ):
                    break

            error=records[-1]['tracking_error_mm']

            score=8.*error+penalty

            if phase=='CLEAR_WALLS':

                deficit=max(
                    0.,
                    wall_top+CLEARANCE_TARGET
                    -bottom(trial)
                )

                score+=3000.*deficit


            if (
                phase=='LOWER'
                and target_supported(trial)
                and inside(trial)
            ):
                score-=1000.

            if best is None or score<best[0]:

                best=(
                    score,
                    t.copy(),
                    records,
                    error,
                )

                clone(m,trial,best_data)

            return True

        # 第一优先级：上一有效夹爪控制附近。
        # 仅在第一组无法产生有效进展时扩展候选。

        for level in (0,1,2):

            if level==0:
                dampings=(.008,)
                fractions=(1.,.5)
                offsets=(0.,.00012,-.00012,
                         .0003,-.0003)

            elif level==1:
                dampings=(.008,.025)
                fractions=(1.,.5,0.)
                offsets=(0.,.0003,-.0003,
                         .0006,-.0006)

            else:
                dampings=(.008,.025)
                fractions=(1.,.5,0.,-.25)
                offsets=(0.,.00012,-.00012,
                         .0003,-.0003,
                         .0006,-.0006,
                         .0012,-.0012)

            for damping in dampings:

                A=np.vstack((
                    J,
                    weight*jr[:,c.vel[:5]],
                    damping*np.eye(5)
                ))

                rhs=np.r_[
                    e,
                    weight*.25*er,
                    np.zeros(5)
                ]

                dq=np.linalg.lstsq(
                    A,rhs,rcond=None
                )[0]

                dq*=min(
                    1.,
                    .012/max(
                        np.max(np.abs(dq)),1e-12
                    )
                )

                for fraction in fractions:

                    arm=(
                        actual+fraction*dq
                        -.003*d.qvel[c.vel[:5]]
                    )

                    arm=np.clip(
                        arm,
                        current[:5]-.006,
                        current[:5]+.006
                    )

                    arm=np.clip(
                        arm,c.lo[:5],c.hi[:5]
                    )

                    jaws=[
                        np.clip(
                            jaw+sign*x,
                            c.lo[5],
                            c.hi[5]
                        )
                        for x in offsets
                    ]

                    if level==2:

                        jaws.extend(
                            np.clip(
                                jaw0+sign*x,
                                c.lo[5],
                                c.hi[5]
                            )
                            for x in offsets
                        )

                    for j in jaws:
                        evaluate(arm,j)

            # 有真实进展时不继续扩大搜索。

            if best is not None and (
                best[3] < initial_error-.01
                or best[3] <= .5
                or best[0] < 0.
            ):
                break

        if best is None:

            row['failure_state']=dict(
                qpos=d.qpos.tolist(),
                qvel=d.qvel.tolist(),
                ctrl=d.ctrl.tolist(),
                force_N=list(f0),
            )

            raise RuntimeError(
                'NO_SAFE_LOCAL_ACTION'
            )

        t=best[1]
        records=best[2]

        assert (
            len(trace)+len(records)<=MAX_COMMITS
        ), 'COMMIT_BUDGET_EXHAUSTED'

        # best_data是逐物理步完成检查的状态，
        # 直接提交其状态，避免重复预测。

        clone(m,best_data,d)

        jaw=float(t[5])

        for record in records:

            row['max_slip_mm']=max(
                row['max_slip_mm'],
                record['slip_mm']
            )

            row[
                'max_world_relative_change_mm'
            ]=max(
                row.get(
                    'max_world_relative_change_mm',
                    0.
                ),
                record['world_relative_change_mm']
            )

            trace.append(record)

        row['accepted_batches']=(
            row.get('accepted_batches',0)+1
        )

        if row['accepted_batches']%20==0:

            print(
                'ROLLING_PROGRESS',
                direction,
                route,
                row['phase'],
                'STEPS',len(trace),
                'PROBES',probes,
                'ERROR_MM',best[3],
                flush=True
            )


    def step_cart(targetpos,phase):

        nonlocal jaw

        # 已通过的越墙控制保持不变。
        if phase=='CLEAR_WALLS':

            return step_cart_original(
                targetpos,phase
            )

        budget()

        current=d.ctrl[c.a].copy()

        actual=d.qpos[c.q[:5]].copy()

        velocity=d.qvel[c.vel[:5]].copy()

        jp=np.zeros((3,m.nv))
        jr=np.zeros((3,m.nv))

        mujoco.mj_jacGeom(
            m,d,jp,jr,w.fid
        )

        J=jp[:,c.vel[:5]]
        JR=jr[:,c.vel[:5]]

        R=d.geom_xmat[w.fid].reshape(3,3)
        R0=rot.reshape(3,3)

        e=targetpos-d.geom_xpos[w.fid]

        initial_error=float(
            np.linalg.norm(e)*1000.
        )

        e=e*min(
            1.,
            .0015/max(
                np.linalg.norm(e),1e-12
            )
        )

        er=.5*sum(
            np.cross(R[:,i],R0[:,i])
            for i in range(3)
        )

        def orientation(data):

            relative=(
                R0.T
                @data.geom_xmat[w.fid]
                .reshape(3,3)
            )

            return float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            (np.trace(relative)-1)/2,
                            -1,1
                        )
                    )
                )
            )

        angle0=orientation(d)

        f0=np.asarray(
            c.metrics(d)[0],
            dtype=float
        )

        jaw0=float(d.qpos[c.q[5]])

        # 根据当前动作边界建立实际可行域。
        low=np.maximum(
            c.lo[:5],
            current[:5]-.006
        )

        high=np.minimum(
            c.hi[:5],
            current[:5]+.006
        )

        mid=.5*(c.lo[:5]+c.hi[:5])

        ranges=c.hi[:5]-c.lo[:5]

        # 在接近关节边界时，引导控制量向内部恢复。
        edge_distance=np.minimum(
            actual-c.lo[:5],
            c.hi[:5]-actual
        )

        edge_weight=np.clip(
            (.15-edge_distance)/.15,
            0.,1.
        )

        center_step=np.clip(
            .03*(mid-actual)/ranges,
            -.003,.003
        )*edge_weight

        lower=low-actual
        upper=high-actual

        assert np.all(lower<upper), (
            'INVALID_IK_BOUNDS'
        )

        best=None

        seen=set()

        best_data=mujoco.MjData(m)

        def evaluate(arm,j,horizon):

            nonlocal best

            t=np.r_[arm,j]

            if not np.isfinite(t).all():
                return False

            if np.any(t<c.lo) or np.any(t>c.hi):
                return False

            key=(
                horizon,
                *np.round(t,9)
            )

            if key in seen:
                return False

            seen.add(key)

            clone(m,d,trial)

            records=[]

            penalty=0.

            for _ in range(horizon):

                c.advance(trial,t)

                good,f,slip=valid(
                    trial,phase
                )

                if not good:
                    return False

                angle=orientation(trial)

                _,world_slip=slips(trial)

                error=float(
                    np.linalg.norm(
                        targetpos
                        -trial.geom_xpos[w.fid]
                    )*1000.
                )

                q=trial.qpos[c.q[:5]]

                joint_margin=np.minimum(
                    q-c.lo[:5],
                    c.hi[:5]-q
                )

                # 增加姿态漂移和关节限位代价。
                # 这不是对原有安全限制的替代。

                penalty+=(
                    .05*sum(
                        (x-3.)**2 for x in f
                    )
                    +.04*(f[0]-f[1])**2
                    +.02*slip**2
                    +.015*angle**2
                    +2.*np.sum(
                        np.maximum(
                            .08-joint_margin,0.
                        )
                    )
                )

                records.append(dict(
                    phase=phase,
                    object_xyz=(
                        trial.geom_xpos[c.obj]
                        .tolist()
                    ),
                    force_N=list(f),
                    slip_mm=slip,
                    world_relative_change_mm=(
                        world_slip
                    ),
                    target=t.tolist(),
                    tracking_error_mm=error,
                    orientation_error_deg=angle,
                    joint_margin_rad=(
                        joint_margin.tolist()
                    ),
                    object_bottom_m=bottom(trial),
                    wall_clearance_mm=(
                        bottom(trial)-wall_top
                    )*1000.,
                    prediction_horizon=horizon,
                ))

                if (
                    phase=='LOWER'
                    and target_supported(trial)
                    and inside(trial)
                    and loaded_support(trial)>0.
                ):
                    break

            error=records[-1][
                'tracking_error_mm'
            ]

            score=(
                8.*error
                +penalty/len(records)
                +.1*(3-horizon)
            )

            if (
                phase=='LOWER'
                and target_supported(trial)
                and inside(trial)
                and loaded_support(trial)>0.
            ):
                score-=1000.

            if best is None or score<best[0]:

                best=(
                    score,
                    t.copy(),
                    records,
                    error
                )

                clone(m,trial,best_data)

            return True

        def bounded_arm(
            damping,
            orient_weight,
            fraction,
            center_weight
        ):

            # 关节边界直接进入求解器，
            # 不再先求无约束解再进行大幅裁剪。

            A=np.vstack((
                J,
                orient_weight*JR,
                damping*np.eye(5),
                np.diag(
                    .04*edge_weight
                )
            ))

            rhs=np.r_[
                fraction*e,
                orient_weight*.65*er,
                np.zeros(5),
                .04*edge_weight
                *center_step*center_weight,
            ]

            solution=lsq_linear(
                A,
                rhs,
                bounds=(lower,upper),
                method='trf',
                tol=1e-7,
                max_iter=50,
            )

            if not solution.success:

                return None

            dq=solution.x

            arm=actual+dq-.002*velocity

            return np.clip(
                arm,low,high
            )

        # 先尝试长预测，再扩展短预测。
        # 单步候选仍然必须通过原有valid检查。

        for level in (0,1,2):

            if level==0:

                horizons=(3,)

                dampings=(.008,)

                weights=(
                    .05 if route=='LOCAL_POSE'
                    else .025,
                )

                fractions=(1.,.5)

                offsets=(
                    0.,.00015,-.00015,
                    .0004,-.0004
                )

                center_weights=(1.,)

            elif level==1:

                horizons=(3,2,1)

                dampings=(.008,.025)

                weights=(.06,.035,.015)

                fractions=(1.,.5,0.)

                offsets=(
                    0.,.0003,-.0003,
                    .0008,-.0008
                )

                center_weights=(1.,)

            else:

                horizons=(2,1)

                dampings=(.015,)

                weights=(.08,.04,.02)

                fractions=(.5,0.,-.25)

                offsets=(
                    0.,.0002,-.0002,
                    .0006,-.0006,
                    .0012,-.0012
                )

                center_weights=(1.,2.)

            # 姿态接近限制时，
            # 优先增加姿态恢复候选。

            if angle0>15.:

                weights=tuple(
                    dict.fromkeys(
                        (.08,)+weights
                    )
                )

            # 夹持力偏低时，
            # 优先加入小幅闭合候选。
            # sign由实际夹爪几何方向确定。

            force_offset=np.clip(
                (3.-float(np.min(f0)))
                *.0002,
                -.0006,.0006
            )

            jaw_candidates=[]

            for reference in (
                jaw,
                jaw+sign*force_offset,
                jaw0 if level==2 else jaw
            ):

                for offset in offsets:

                    value=np.clip(
                        reference+sign*offset,
                        max(c.lo[5],jaw-.0012),
                        min(c.hi[5],jaw+.0012)
                    )

                    jaw_candidates.append(
                        float(value)
                    )

            jaw_candidates=list(
                dict.fromkeys(
                    round(x,9)
                    for x in jaw_candidates
                )
            )

            for horizon in horizons:

                arms=[]

                for damping in dampings:

                    for weight in weights:

                        for fraction in fractions:

                            for cw in center_weights:

                                arm=bounded_arm(
                                    damping,
                                    weight,
                                    fraction,
                                    cw
                                )

                                if arm is not None:

                                    arms.append(arm)

                # 增加减速和短时保持候选。

                arms.extend((
                    np.clip(
                        actual-.004*velocity,
                        low,high
                    ),
                    np.clip(
                        current[:5],
                        low,high
                    ),
                ))

                for arm in arms:

                    for j in jaw_candidates:

                        evaluate(
                            arm,j,horizon
                        )

                if best is not None and (
                    best[3]<initial_error-.01
                    or best[3]<=.5
                    or best[0]<0.
                ):
                    break

            if best is not None and (
                best[3]<initial_error-.01
                or best[3]<=.5
                or best[0]<0.
            ):
                break

        if best is None:

            row['failure_state']=dict(
                qpos=d.qpos.tolist(),
                qvel=d.qvel.tolist(),
                ctrl=d.ctrl.tolist(),
                force_N=f0.tolist(),
                orientation_error_deg=angle0,
                joint_margin_rad=(
                    edge_distance.tolist()
                ),
                target_xyz=targetpos.tolist(),
                actual_xyz=(
                    d.geom_xpos[w.fid].tolist()
                ),
            )

            raise RuntimeError(
                'NO_SAFE_BOUNDED_IK_ACTION'
            )

        t=best[1]
        records=best[2]

        assert (
            len(trace)+len(records)<=MAX_COMMITS
        ), 'COMMIT_BUDGET_EXHAUSTED'

        clone(m,best_data,d)

        jaw=float(t[5])

        for record in records:

            row['max_slip_mm']=max(
                row['max_slip_mm'],
                record['slip_mm']
            )

            row['max_orientation_error_deg']=max(
                row.get(
                    'max_orientation_error_deg',0.
                ),
                record[
                    'orientation_error_deg'
                ]
            )

            row[
                'max_world_relative_change_mm'
            ]=max(
                row.get(
                    'max_world_relative_change_mm',
                    0.
                ),
                record[
                    'world_relative_change_mm'
                ]
            )

            trace.append(record)

        counts=row.setdefault(
            'accepted_horizons',{}
        )

        key=str(
            records[0]['prediction_horizon']
        )

        counts[key]=counts.get(key,0)+1

        row['accepted_batches']=(
            row.get('accepted_batches',0)+1
        )

        if row['accepted_batches']%20==0:

            print(
                'BOUNDED_IK_PROGRESS',
                direction,
                route,
                phase,
                'STEPS',len(trace),
                'PROBES',probes,
                'ANGLE',orientation(d),
                'ERROR_MM',best[3],
                flush=True
            )

    def move(goal,phase):

        start=d.geom_xpos[w.fid].copy()

        delta=goal-start

        length=float(np.linalg.norm(delta))

        if length<=.0005:

            if phase!='LOWER':
                return

        axis=delta/max(length,1e-12)

        best_progress=-float('inf')
        best_error=float('inf')

        stale=0

        while True:

            budget()

            if (
                phase=='LOWER'
                and target_supported(d)
                and inside(d)
            ):
                return

            current=d.geom_xpos[w.fid].copy()

            error=float(
                np.linalg.norm(goal-current)
            )

            progress=float(
                np.dot(current-start,axis)
            )

            # 最终目标误差仍然使用0.5mm。
            # 不再要求每个中间航点都独立收敛。

            if error<=.0005:
                return

            lookahead=min(
                length,
                max(0.,progress)+.003
            )

            targetpos=start+axis*lookahead

            step_cart(targetpos,phase)

            current=d.geom_xpos[w.fid].copy()

            new_error=float(
                np.linalg.norm(goal-current)
            )

            new_progress=float(
                np.dot(current-start,axis)
            )

            if (
                new_progress>best_progress+.00005
                or new_error<best_error-.00005
            ):

                best_progress=max(
                    best_progress,new_progress
                )

                best_error=min(
                    best_error,new_error
                )

                stale=0

            else:
                stale+=1

            if stale>=40:

                row['tracking_failure']=dict(
                    target_xyz=goal.tolist(),
                    actual_xyz=current.tolist(),
                    error_mm=new_error*1000,
                    progress_mm=new_progress*1000,
                    stale_batches=stale,
                )

                raise RuntimeError(
                    'ROLLING_TRACKING_STAGNATION'
                )


    def clear_object_walls():

        target=wall_top+CLEARANCE_TARGET

        row['wall_top_m']=wall_top
        row['clearance_required_m']=(
            wall_top+CLEARANCE_MARGIN
        )
        row['clearance_control_target_m']=target

        row['clearance_history']=[]

        initial=bottom(d)
        best=initial
        stale=0

        initial_tip_z=float(
            d.geom_xpos[w.fid,2]
        )

        for i in range(160):

            budget()

            actual=bottom(d)

            row['clearance_history'].append(
                dict(
                    iteration=i,
                    bottom_m=actual,
                    deficit_mm=max(
                        0.,target-actual
                    )*1000.,
                    tip_z_m=float(
                        d.geom_xpos[w.fid,2]
                    ),
                )
            )

            if actual>=target:

                row[
                    'object_bottom_before_transfer_m'
                ]=actual

                row['clearance_pass']=True

                print(
                    'OBJECT_CLEARANCE_PASS',
                    direction,
                    route,
                    'BOTTOM_MM',
                    actual*1000.,
                    'MARGIN_MM',
                    (actual-wall_top)*1000.,
                    flush=True,
                )

                return

            # 每次仅生成小幅垂直反馈目标。
            # 实际控制由原有受约束候选搜索完成。

            delta=np.clip(
                target-actual+.001,
                .001,
                .003
            )

            targetpos=(
                d.geom_xpos[w.fid].copy()
            )

            targetpos[2]+=delta

            step_cart(
                targetpos,
                'CLEAR_WALLS'
            )

            new=bottom(d)

            if new>best+.00005:

                best=new
                stale=0

            else:
                stale+=1

            rise=float(
                d.geom_xpos[w.fid,2]
                -initial_tip_z
            )

            if rise>.080:

                raise RuntimeError(
                    'CLEARANCE_RISE_LIMIT'
                )

            if stale>=30:

                raise RuntimeError(
                    'OBJECT_HEIGHT_STAGNATION'
                )

        raise RuntimeError(
            'CLEARANCE_FEEDBACK_BUDGET'
        )

    def align_object_center():

        row['alignment_history']=[]

        for i in range(12):

            budget()

            error_xy=(
                center[:2]
                -d.geom_xpos[c.obj,:2]
            )

            error=float(
                np.linalg.norm(error_xy)
            )

            row['alignment_history'].append(
                dict(
                    iteration=i,
                    error_mm=error*1000.,
                    object_xy=(
                        d.geom_xpos[c.obj,:2]
                        .tolist()
                    ),
                )
            )

            if error<=.0005 and inside(d):

                row['alignment_pass']=True

                return

            # 先重新确认越墙高度，再执行横向动作。

            assert top_clear(d), (
                'TRANSFER_CLEARANCE_LOST'
            )

            goal=(
                d.geom_xpos[w.fid].copy()
            )

            goal[:2]+=error_xy

            move(goal,'TRANSFER')

        raise RuntimeError(
            'OBJECT_CENTER_ALIGNMENT_FAILED'
        )

    def lower_until_supported():

        row['lower_history']=[]

        initial_z=float(
            d.geom_xpos[c.obj,2]
        )

        best_z=initial_z
        stale=0

        floor_top=float(
            center[2]
            +extent(d,goal_id)[2]
        )

        for i in range(240):

            budget()

            supported=(
                target_supported(d)
                and inside(d)
                and loaded_support(d)>0.
            )

            current_bottom=bottom(d)

            row['lower_history'].append(
                dict(
                    iteration=i,
                    bottom_m=current_bottom,
                    floor_top_m=floor_top,
                    support_force_N=(
                        loaded_support(d)
                    ),
                    inside=inside(d),
                )
            )

            if supported:

                row['target_support_pass']=True

                print(
                    'TARGET_SUPPORT_PASS',
                    direction,
                    route,
                    'SUPPORT_FORCE_N',
                    loaded_support(d),
                    flush=True,
                )

                return

            assert inside(d), (
                'LOWER_OBJECT_OUTSIDE_FOOTPRINT'
            )

            targetpos=(
                d.geom_xpos[w.fid].copy()
            )

            distance=max(
                0.,
                current_bottom-floor_top
            )

            delta=np.clip(
                distance+.0003,
                .0005,
                .002
            )

            targetpos[2]-=delta

            step_cart(
                targetpos,
                'LOWER'
            )

            current_z=float(
                d.geom_xpos[c.obj,2]
            )

            if current_z<best_z-.00005:

                best_z=current_z
                stale=0

            else:
                stale+=1

            if bottom(d)<floor_top-.003:

                raise RuntimeError(
                    'FLOOR_PENETRATION_LIMIT'
                )

            if stale>=30:

                raise RuntimeError(
                    'LOWER_OBJECT_STAGNATION'
                )

        raise RuntimeError(
            'LOWER_FEEDBACK_BUDGET'
        )


    def global_plan():
        """Rigid-grasp geometric proxy only; no physical state is committed."""
        from scipy.spatial.transform import Rotation

        q_start=d.qpos[c.q[:5]].copy()
        R_start=d.geom_xmat[w.fid].reshape(3,3).copy()
        R_ref=rot.reshape(3,3)
        tip_start=d.geom_xpos[w.fid].copy()
        body=int(w.object_body)
        j=int(m.body_jntadr[body])
        assert j>=0 and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE
        adr=int(m.jnt_qposadr[j])
        rel_p=R_start.T@(d.xpos[body]-tip_start)
        rel_R=R_start.T@d.xmat[body].reshape(3,3)
        obj0=d.geom_xpos[c.obj].copy()
        bottom0=bottom(d)
        floor_top=float(center[2]+extent(d,goal_id)[2])
        lo=c.lo[:5]+.003
        hi=c.hi[:5]-.003
        rng=np.random.default_rng(42104)
        geom_evals=0
        diagnostics=[]
        geom_rejects=Counter()
        row['geometric_rejections']=geom_rejects
        row['global_planner']=diagnostics

        def pose(q):
            nonlocal geom_evals
            geom_evals+=1
            row['geometric_evals']=geom_evals
            if geom_evals>60000 or time.monotonic()>=deadline:
                raise RuntimeError('GLOBAL_KINEMATIC_BUDGET')
            fk.qpos[:]=d.qpos
            fk.qpos[c.q[:5]]=q
            mujoco.mj_kinematics(m,fk)
            R=fk.geom_xmat[w.fid].reshape(3,3).copy()
            p=fk.geom_xpos[w.fid].copy()
            fk.qpos[adr:adr+3]=p+R@rel_p
            quat=np.zeros(4)
            mujoco.mju_mat2Quat(quat,np.ascontiguousarray(R@rel_R).ravel())
            fk.qpos[adr+3:adr+7]=quat
            mujoco.mj_kinematics(m,fk)
            rv=Rotation.from_matrix(R_ref.T@R).as_rotvec()
            return fk.geom_xpos[c.obj,:2].copy(),bottom(fk),rv

        xy0,b0,rv0=pose(q_start)
        assert np.linalg.norm(xy0-obj0[:2])<1e-7
        assert abs(b0-bottom0)<1e-7

        def safe_edge(q0,q1,phase):
            n=max(1,int(np.ceil(np.max(np.abs(q1-q0))/.02)))
            for k in range(1,n+1):
                q=q0+(q1-q0)*(k/n)
                xy,b,rv=pose(q)
                if np.linalg.norm(rv)>np.deg2rad(19.0):
                    geom_rejects['EDGE_ORIENTATION']+=1
                    return False
                if phase=='TRANSFER' and b<wall_top+.009:
                    geom_rejects['EDGE_WALL_HEIGHT']+=1
                    return False
                if phase=='LOWER' and (not inside(fk) or b<floor_top+.001):
                    geom_rejects['EDGE_LOWER_FOOTPRINT_OR_HEIGHT']+=1
                    return False
                mujoco.mj_forward(m,fk)
                if w.clearance(fk)[0]<=0:
                    geom_rejects['EDGE_COLLISION']+=1
                    return False
            return True

        def interpolate(a,b,spacing):
            n=max(1,int(np.ceil(np.linalg.norm(b-a)/spacing)))
            return [a+(b-a)*i/n for i in range(1,n+1)]

        # Each route tests whole paths before moving the actual simulation state.
        # Placement is defined by full footprint containment and support,
        # not necessarily exact center. Preserve 4 mm footprint margin.
        # For an already-contained object, avoid unnecessary wall crossing.
        direct = route=='CONTAINED_LOWER'
        if direct and not inside(d):
            raise RuntimeError('DIRECT_LOWER_NOT_INSIDE')
        offsets=(0.,-.020,-.040) if route=='GLOBAL_DIRECT' else (-.040,-.025,.020)
        heights=(wall_top+.014,wall_top+.0125)
        candidates=[]
        if direct:
            candidates=[(0.,bottom0,obj0[:2].copy())]
        else:
            # Sample nearer and lateral interior points, then screen whole paths.
            delta=obj0[:2]-center[:2]
            axis=delta/max(np.linalg.norm(delta),1e-12)
            perp=np.array([-axis[1],axis[0]])
            margin=np.maximum(m.geom_size[goal_id,:2]-extent(d,c.obj)[:2]-.006,0.)
            def bounded_xy(v):
                return center[:2]+np.clip(v,-margin,margin)
            targets=[bounded_xy(axis*.025),bounded_xy(axis*.04),
                     center[:2].copy(),bounded_xy(axis*.025+perp*.018),
                     bounded_xy(axis*.025-perp*.018)]
            if route=='GLOBAL_VIA':
                targets=targets[3:]+targets[:3]
            for xy in targets:
                for shift in offsets:
                    for height in heights:
                        candidates.append((shift,height,xy))
        for shift,height,landing in candidates:
            if True:
                waypoints=[]
                via=np.r_[obj0[:2]+[shift,0.],height]
                start=np.r_[obj0[:2],bottom0]
                goal=np.r_[landing,height]
                approach=np.r_[landing,floor_top+.004]
                segments=(('LOWER',start,approach),) if direct else (
                    ('CLEAR_WALLS',start,via),
                    ('TRANSFER',via,goal),
                    ('LOWER',goal,approach),
                )
                for phase,a,b in segments:
                    waypoints.extend((phase,x) for x in interpolate(a,b,.012))
                beam=[(0.,q_start,[])]
                for i,(phase,target) in enumerate(waypoints):
                    next_beam=[]
                    for cost,qprev,path in beam:
                        def residual(q):
                            xy,b,rv=pose(q)
                            margin=np.minimum(q-c.lo[:5],c.hi[:5]-q)
                            return np.r_[
                                1000*(xy-target[:2]),
                                1000*(b-target[2]),
                                45*max(0.,np.linalg.norm(rv)-np.deg2rad(12.)),
                                .4*rv,
                                2*(q-qprev),
                                18*np.maximum(.05-margin,0.),
                            ]
                        seeds=[qprev, qprev+np.array([0.,.10,-.15,-.12,0.])]
                        seeds += [qprev+rng.normal(0.,.10,5) for _ in range(2)]
                        for seed in seeds:
                            sol=least_squares(residual,np.clip(seed,lo+1e-8,hi-1e-8),
                                              bounds=(lo,hi),max_nfev=55,
                                              ftol=1e-5,xtol=1e-5,gtol=1e-5)
                            q=sol.x
                            xy,b,rv=pose(q)
                            err=np.linalg.norm(xy-target[:2])
                            if err>.0015 or abs(b-target[2])>.0015:
                                geom_rejects['POSE_POSITION_ERROR']+=1
                                continue
                            if np.linalg.norm(rv)>np.deg2rad(18.5):
                                geom_rejects['POSE_ORIENTATION']+=1
                                continue
                            if np.max(np.abs(q-qprev))>.25:
                                geom_rejects['JOINT_DISCONTINUITY']+=1
                                continue
                            if not safe_edge(qprev,q,phase):
                                geom_rejects['EDGE_REJECTED']+=1
                                continue
                            if any(np.linalg.norm(q-x[1])<.003 for x in next_beam):
                                continue
                            item=dict(phase=phase,q=q.tolist(),target=target.tolist(),
                                      predicted_xy=xy.tolist(),predicted_bottom_m=b,
                                      orientation_deg=float(np.degrees(np.linalg.norm(rv))),
                                      min_joint_margin_rad=float(np.min(np.minimum(q-c.lo[:5],c.hi[:5]-q))))
                            score=cost+np.linalg.norm(q-qprev)+.05*np.linalg.norm(rv)
                            next_beam.append((score,q.copy(),path+[item]))
                    if not next_beam:
                        diagnostics.append(dict(shift_m=shift,height_m=height,
                                                failed_waypoint=i,phase=phase,
                                                target=target.tolist(),landing_xy=landing.tolist(),geom_evals=geom_evals))
                        break
                    beam=sorted(next_beam,key=lambda x:x[0])[:3]
                else:
                    plan=beam[0][2]
                    diagnostics.append(dict(shift_m=shift,height_m=height,
                                            waypoints=len(plan),geom_evals=geom_evals,
                                            status='GEOMETRIC_PROXY_PASS'))
                    row['global_plan']=plan
                    row['planned_landing_xy']=landing.tolist()
                    print('GLOBAL_PLAN_PASS',direction,route,len(plan),geom_evals,flush=True)
                    return plan
        raise RuntimeError('NO_FULL_GEOMETRIC_PATH_FOUND')

    def execute_planned_waypoint_original(item):
        """Joint-space tracking; every committed physics step passes original valid()."""
        nonlocal jaw
        phase=item['phase']
        qref=np.asarray(item['q'],dtype=float)
        best_error=float('inf')
        stale=0
        for iteration in range(180):
            budget()
            if phase=='LOWER' and target_supported(d) and inside(d) and loaded_support(d)>0.:
                return
            actual=d.qpos[c.q[:5]].copy()
            current=d.ctrl[c.a].copy()
            error=float(np.max(np.abs(qref-actual)))
            if error<=.004:
                return
            v=d.qvel[c.vel[:5]].copy()
            f0=np.asarray(c.metrics(d)[0])
            low=np.maximum(c.lo[:5],current[:5]-.006)
            high=np.minimum(c.hi[:5],current[:5]+.006)
            dq=qref-actual
            dq*=min(1.,.006/max(np.max(np.abs(dq)),1e-12))
            force_delta=np.clip((3.-min(f0))*.0002,-.0006,.0006)
            best=None
            best_data=mujoco.MjData(m)
            seen=set()
            adaptive=direction=='left' and phase=='TRANSFER'
            if adaptive:
                speed_cap=.002 if route=='GLOBAL_VIA_SLOW' else .0035
                dq*=min(1.,speed_cap/max(np.max(np.abs(dq)),1e-12))
            for horizon in ((3,2,1) if adaptive else (3,1)):
                for factor in ((1.,.5,.25,0.,-.25,'COAST','BRAKE') if adaptive else (1.,.5,.25,0.)):
                    if factor=='COAST':
                        arm=np.clip(actual+.004*v,low,high)
                    elif factor=='BRAKE':
                        arm=np.clip(actual-.008*v,low,high)
                    else:
                        arm=np.clip(actual+factor*dq-(.004 if adaptive else .002)*v,low,high)
                    jaw_values=[jaw+sign*delta for delta in
                        (0.,force_delta,.00015,-.00015,.0004,-.0004,.0008,-.0008,.0012,-.0012)]
                    if adaptive:
                        jaw_actual=float(d.qpos[c.q[5]])
                        jaw_values.extend(jaw_actual+sign*delta for delta in
                            (.0002,.0005,.001,-.0002,-.0005))
                    for value in jaw_values:
                        j=float(np.clip(value,max(c.lo[5],jaw-.0012),min(c.hi[5],jaw+.0012)))
                        t=np.r_[arm,j]
                        key=(horizon,*np.round(t,9))
                        if key in seen:
                            continue
                        seen.add(key)
                        clone(m,d,trial)
                        records=[]
                        for _ in range(horizon):
                            c.advance(trial,t)
                            good,f,slip=valid(trial,phase)
                            if not good:
                                break
                            angle=float(np.degrees(Rotation_angle(trial)))
                            records.append(dict(phase=phase,object_xyz=trial.geom_xpos[c.obj].tolist(),
                                                force_N=list(f),slip_mm=slip,target=t.tolist(),
                                                object_bottom_m=bottom(trial),orientation_error_deg=angle,
                                                joint_error_rad=float(np.max(np.abs(qref-trial.qpos[c.q[:5]])))))
                            if phase=='LOWER' and target_supported(trial) and inside(trial) and loaded_support(trial)>0.:
                                break
                        supported=phase=='LOWER' and target_supported(trial) and inside(trial) and loaded_support(trial)>0.
                        # Reject partial horizons unless the final checked step reached support.
                        if not records or (len(records)!=horizon and not (good and supported)):
                            continue
                        last=records[-1]
                        score=1000*last['joint_error_rad']+.04*sum((x-3.)**2 for x in last['force_N'])+.02*last['slip_mm']**2
                        if adaptive:
                            score+=.5*sum((x-3.)**2 for x in last['force_N'])
                            score+=4.*max(0.,2.0-min(min(rec['force_N']) for rec in records))**2
                            score+=.5*float(np.linalg.norm(trial.qvel[c.vel[:5]])**2)
                        if supported:
                            score-=10000.
                        if best is None or score<best[0]:
                            best=(score,t.copy(),records)
                            clone(m,trial,best_data)
                if best is not None and (best[2][-1]['joint_error_rad']<error-1e-5 or best[0]<0):
                    break
            if best is None:
                row['dynamic_failure_state']=dict(qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),
                    ctrl=d.ctrl.tolist(),force_N=f0.tolist(),qref=qref.tolist(),
                    joint_error_rad=error,phase=phase,object_bottom_m=bottom(d))
                raise RuntimeError('GLOBAL_PATH_DYNAMIC_REJECTED')
            assert len(trace)+len(best[2])<=MAX_COMMITS
            clone(m,best_data,d)
            jaw=float(best[1][5])
            for record in best[2]:
                trace.append(record)
                row['max_slip_mm']=max(row['max_slip_mm'],record['slip_mm'])
                row['max_orientation_error_deg']=max(row.get('max_orientation_error_deg',0.),record['orientation_error_deg'])
            new=float(np.max(np.abs(qref-d.qpos[c.q[:5]])))
            if new<best_error-1e-5:
                stale=0
                best_error=new
            else:
                stale+=1
            if stale>=30:
                raise RuntimeError('GLOBAL_PATH_DYNAMIC_STAGNATION')
        raise RuntimeError('GLOBAL_WAYPOINT_TIMEOUT')

    def execute_planned_waypoint(item):
        return execute_planned_waypoint_original(item)

    def search_dynamic_path(items):
        prior_vec=np.asarray(np.zeros(5) if vla_prior is None else vla_prior,dtype=float)
        assert prior_vec.shape==(5,) and np.isfinite(prior_vec).all()
        assert np.linalg.norm(prior_vec)<=1.000001
        row['vla_prior']=prior_vec.tolist()
        row['vla_score_weight']=0.1
        # All branches are simulation-only. Backtracking restores the full
        # integration state, not merely qpos. No rejected state enters trace.
        nonlocal jaw
        prefix_len=len(trace)
        start_data=mujoco.MjData(m)
        clone(m,d,start_data)
        stats=row.setdefault('dynamic_search',dict(expanded=0,backtracks=0,
            deepest_waypoint=-1,explored_safe_steps=0,dead_ends=0))
        refs=[np.asarray(item['q'],float) for _,item in items]
        cap=.005 if route=='GLOBAL_VIA' else .003
        target_force=3. if route=='GLOBAL_VIA' else 4.
        # Node: independent full integration state, next waypoint, parent,
        # accepted record, depth, accumulated idle steps.
        root=(start_data,0,None,None,0,0)
        node=root
        import heapq
        from itertools import count
        alternatives=[]
        serial=count()
        visited=set()
        best_progress=(-1,-float('inf'))
        # Limit stored alternatives and total accepted-path length. The
        # existing prediction budget counts *every* trial, including backtracks.
        # Bound by total trial checks, rather than a small independent DFS limit.
        max_backtracks=600
        max_alternatives=512
        stats['strategy']='progress_priority_diverse_frontier'
        def signature(n):
            data,k,_,_,_,_=n
            return (k,*np.rint(data.qpos[c.q]/.0005).astype(int),
                    *np.rint(data.qvel[c.vel]/.04).astype(int),
                    *np.rint(data.ctrl[c.a]/.0003).astype(int),
                    *np.rint(data.geom_xpos[c.obj]/.0003).astype(int),
                    *np.rint(data.geom_xmat[c.obj]/.005).astype(int),
                    *np.rint(data.qvel[-6:]/.04).astype(int),
                    *np.rint(np.asarray(c.metrics(data)[0])/.25).astype(int))
        def enqueue(score,n):
            key=signature(n)
            if key in visited: return
            visited.add(key)
            heapq.heappush(alternatives,(-n[1],score,next(serial),n))
            if len(alternatives)>max_alternatives:
                alternatives[:]=heapq.nsmallest(max_alternatives,alternatives)
                heapq.heapify(alternatives)
        def reached(base,k):
            idx,item=items[k]
            phase=item['phase']
            if phase=='LOWER' and target_supported(base): return True
            if phase=='LOWER' and k==len(items)-1: return False
            if np.max(np.abs(refs[k]-base.qpos[c.q[:5]]))>.004: return False
            if phase=='CLEAR_WALLS' and (k+1==len(items) or items[k+1][1]['phase']!='CLEAR_WALLS'):
                return bottom(base)>=wall_top+CLEARANCE_TARGET
            return True
        def advance_index(base,k):
            while k<len(items) and reached(base,k):
                if items[k][1]['phase']=='TRANSFER' and k+1<len(items) and items[k+1][1]['phase']=='LOWER' and not inside(base): break
                k+=1
            return k
        def commit_path(n):
            nonlocal jaw
            records=[]
            state=n[0]
            while n[2] is not None:
                records.append(n[3]); n=n[2]
            records.reverse()
            assert prefix_len+len(records)<=MAX_COMMITS
            clone(m,state,d); jaw=float(d.ctrl[c.a[5]])
            for rec in records:
                trace.append(rec)
                row['max_slip_mm']=max(row['max_slip_mm'],rec['slip_mm'])
                row['max_orientation_error_deg']=max(row.get('max_orientation_error_deg',0.),rec['orientation_error_deg'])
            stats['accepted_search_steps']=len(records)
        while True:
            budget()
            base,k,parent,record,depth,idle=node
            k=advance_index(base,k)
            if k==len(items):
                assert target_supported(base) and inside(base), 'SEARCH_TERMINAL_SUPPORT_REQUIRED'
                commit_path(node)
                row['waypoint_index']=items[-1][0]
                stats['completed']=True
                return
            if probes>=MAX_PROBES-1200: raise RuntimeError('SEARCH_BUDGET_RESERVED_FOR_RELEASE')
            idx,item=items[k]; phase=item['phase']; qref=refs[k]
            actual=base.qpos[c.q[:5]].copy(); ctrl=base.ctrl[c.a].copy(); v=base.qvel[c.vel[:5]].copy()
            err=float(np.max(np.abs(qref-actual)))
            progress=(k,-max(0.,bottom(base)-float(center[2]+extent(base,goal_id)[2]))) if phase=='LOWER' and k==len(items)-1 else (k,-err)
            if progress>best_progress:
                best_progress=progress
                stats['deepest_waypoint']=idx
                stats['best_joint_error_rad']=err
                stats['best_object_xyz']=base.geom_xpos[c.obj].tolist()
                stats['best_object_bottom_m']=bottom(base)
                stats['best_support_N']=loaded_support(base)
            stats['expanded']+=1
            f0=np.asarray(c.metrics(base)[0],float)
            lo=np.maximum(c.lo[:5],ctrl[:5]-.006); hi=np.minimum(c.hi[:5],ctrl[:5]+.006)
            terminal_lower = phase=='LOWER' and k==len(items)-1
            floor_top=float(center[2]+extent(base,goal_id)[2])
            height_error=max(0.,bottom(base)-floor_top)
            dq=qref-actual
            if terminal_lower:
                # The last geometric waypoint deliberately stops 4 mm above
                # the floor. Seek actual support, not zero joint error.
                jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv))
                mujoco.mj_jacGeom(m,base,jp,jr,w.fid)
                J=jp[:,c.vel[:5]]
                e=np.r_[np.zeros(2),-np.clip(height_error+.0002,.0002,.001)]
                A=np.vstack((J,.035*jr[:,c.vel[:5]],.008*np.eye(5)))
                rhs=np.r_[e,np.zeros(8)]
                dq=np.linalg.lstsq(A,rhs,rcond=None)[0]
            dq*=min(1.,cap/max(np.max(np.abs(dq)),1e-12))
            j0=float(ctrl[5]); ja=float(base.qpos[c.q[5]])
            jlo=max(c.lo[5],j0-.0012); jhi=min(c.hi[5],j0+.0012)
            correction=float(np.clip((target_force-min(f0))*.0002,-.0006,.0006))
            candidates=[]; seen=set()
            def probe(arm,j):
                t=np.r_[np.clip(arm,lo,hi),np.clip(j,jlo,jhi)]
                key=tuple(np.round(t,9))
                if key in seen: return
                seen.add(key)
                if not np.isfinite(t).all() or np.any(t<c.lo) or np.any(t>c.hi): return
                if probes>=MAX_PROBES-1200: return
                clone(m,base,trial); c.advance(trial,t)
                good,f,slip=valid(trial,phase)
                if not good: return
                e=float(np.max(np.abs(qref-trial.qpos[c.q[:5]])))
                next_k=advance_index(trial,k)
                improved=(bottom(trial)<bottom(base)-.000005) if terminal_lower else e<err-1e-5
                new_idle=0 if next_k>k or improved else idle+1
                if new_idle>24: return
                angle=float(np.degrees(Rotation_angle(trial)))
                force_risk=.35*sum((x-target_force)**2 for x in f)+5.*max(0.,1.6-min(f))**2
                score=1000.*e+force_risk+.02*slip**2+.15*float(np.linalg.norm(trial.qvel[c.vel[:5]])**2)
                if terminal_lower:
                    score-=1000.*e
                    score+=8000.*max(0.,bottom(trial)-floor_top)
                if next_k>k: score-=100.
                if phase=='LOWER' and target_supported(trial): score-=1000.
                base_score=float(score)
                # Fixed learned language contrast, used only to rank already safe
                # candidates. Arm increments are scaled by the existing .006 rad
                # action-step bound. No modification to the action or safety gate.
                vla_term=-0.1*float(np.dot(prior_vec,(t[:5]-ctrl[:5])/.006))
                score+=vla_term
                # Retain diverse viable controls instead of a single greedy state.
                rec=dict(phase=phase,waypoint_index=idx,object_xyz=trial.geom_xpos[c.obj].tolist(),
                    force_N=list(f),slip_mm=slip,target=t.tolist(),object_bottom_m=bottom(trial),
                    orientation_error_deg=angle,joint_error_rad=e,backtracking_search=True,base_score=base_score,vla_score_term=vla_term)
                state=mujoco.MjData(m); clone(m,trial,state)
                candidates.append((score,(state,next_k,node,rec,depth+1,new_idle)))
                stats['explored_safe_steps']+=1
            if prefix_len+depth<MAX_COMMITS:
                # Cheap nominal controls first, then a broad recovery sweep only
                # if viable branches are scarce. Include velocity-following jaw
                # commands to avoid forcing the contact across an oscillation.
                arm=actual+dq-.002*v
                for j in (j0,j0+sign*correction,ja,ja+.005*base.qvel[c.vel[5]],j0+sign*.0004,j0-sign*.0004):
                    probe(arm,j)
                for j in (j0,j0+sign*correction,ja):
                    probe(actual+.5*dq-.002*v,j)
                if len(candidates)<3:
                    for arm in (actual+dq,actual+.004*v,actual-.006*v,ctrl[:5],actual-.25*dq):
                        for j in (j0,ja,j0+sign*.0008,j0-sign*.0008,ja+sign*.0012,ja-sign*.0012):
                            probe(arm,j)
            if candidates:
                nominal_best=min(candidates,key=lambda x:x[1][3]['base_score'])
                candidates.sort(key=lambda x:x[0])
                stats['ranked_nodes']=stats.get('ranked_nodes',0)+1
                if candidates[0][1] is not nominal_best[1]:
                    stats['top_rank_changed_nodes']=stats.get('top_rank_changed_nodes',0)+1
                # Save up to two alternatives at each step. On a dead end,
                # resume a previous feasible branch; no unsafe state is committed.
                unique=[]
                local=set()
                for score,alt in candidates:
                    key=signature(alt)
                    if key not in visited and key not in local:
                        local.add(key); unique.append((score,alt))
                if unique:
                    for score,alt in unique[1:5]: enqueue(score,alt)
                    node=unique[0][1]; visited.add(signature(node))
                    if stats['expanded']%100==0:
                        print('DYNAMIC_SEARCH',route,'waypoint',idx,'probes',probes,'backtracks',stats['backtracks'],'frontier',len(alternatives),flush=True)
                    continue
                candidates=[]
            if not candidates:
                stats['dead_ends']+=1
                if not alternatives or stats['backtracks']>=max_backtracks:
                    row['dynamic_failure_state']=dict(qpos=base.qpos.tolist(),qvel=base.qvel.tolist(),ctrl=base.ctrl.tolist(),
                        force_N=f0.tolist(),qref=qref.tolist(),joint_error_rad=err,phase=phase,object_bottom_m=bottom(base))
                    raise RuntimeError('DYNAMIC_BACKTRACK_EXHAUSTED')
                node=heapq.heappop(alternatives)[3]; stats['backtracks']+=1
            if stats['expanded']%100==0:
                print('DYNAMIC_SEARCH',route,'waypoint',idx,'probes',probes,'backtracks',stats['backtracks'],flush=True)

    def Rotation_angle(data):
        relative=rot.reshape(3,3).T@data.geom_xmat[w.fid].reshape(3,3)
        return np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))

    try:
        row['slip_metric']='gripper-local translation relative to lift-start; original world-relative metric retained separately'
        row['initial_local_slip_mm'],row['initial_world_relative_change_mm']=slips(d)
        row['max_slip_mm']=row['initial_local_slip_mm']
        row['target_support_names']=[w.name(i) for i in sorted(target_support_ids)]
        row['target_floor_collision_mask']=[int(m.geom_contype[goal_id]),int(m.geom_conaffinity[goal_id])]
        assert row['initial_local_slip_mm']<=5.,'INITIAL_LOCAL_SLIP_LIMIT'

        transition('GLOBAL_PLAN')
        plan=global_plan() if supplied_plan is None else supplied_plan
        row['global_plan']=plan
        row['geometric_plan_pass']=True
        if mode=='screen':
            row['status']='GEOMETRIC_PROXY_PASS'
            return row
        row['target_floor_geometry']=dict(name=w.name(goal_id),center=center.tolist(),
            size=m.geom_size[goal_id].tolist(),top_m=float(center[2]+extent(d,goal_id)[2]))
        row['geometric_plan_pass']=True
        transition('JOINT_CLEARANCE_TRANSFER_LOWER_SEARCH')
        search_dynamic_path(list(enumerate(plan)))
        assert target_supported(d) and inside(d) and loaded_support(d)>0., 'NO_TARGET_SUPPORT'
        row['clearance_pass']=True
        row['footprint_pass']=True
        row['target_support_pass']=True
        row['center_error_mm']=float(np.linalg.norm(d.geom_xpos[c.obj,:2]-center[:2])*1000)
        transition('LOWER_SUPPORTED')

        transition('RELEASE'); arm=d.ctrl[c.a].copy(); stable=0
        for i in range(800):
            budget()
            arm[5]=np.clip(arm[5]-sign*.0005,c.lo[5],c.hi[5]); clone(m,d,trial); c.advance(trial,arm)
            ok,f,_=valid(trial,'RELEASE'); assert ok,'RELEASE_UNSAFE'; clone(m,trial,d)
            supported=target_supported(d) and inside(d) and loaded_support(d)>0.; speed=float(np.linalg.norm(d.cvel[w.object_body][3:])); angular=float(np.linalg.norm(d.cvel[w.object_body][:3])); stable=stable+1 if supported and max(f)<.05 and speed<.01 and angular<.1 else 0
            trace.append(dict(phase='RELEASE',object_xyz=d.geom_xpos[c.obj].tolist(),force_N=f,speed=speed,target=arm.tolist()))
            if stable>=40: break
        row['placement_pass']=stable>=40; transition('DONE' if row['placement_pass'] else 'RELEASE_INCOMPLETE'); row['stable_release_steps']=stable; row['status']='PLACEMENT_PASS' if row['placement_pass'] else 'RELEASE_TIMEOUT'
    except Exception as e: row.update(status='FAIL',reason=str(e))
    row['prediction_calls']=probes; row['prediction_rejections']=dict(rejects); row['final_object_xyz']=d.geom_xpos[c.obj].tolist(); row['final_inside']=inside(d); row['steps']=len(trace); (OUT/f'{c.candidate_id}_{direction}_{route}_{mode}_placement_trace.json').write_text(json.dumps(trace)); return row
# Paired symbolic-language intervention, same recorded grasp and controller.
import re
for rel,h in {
'B421_05_3/run.py':'dfba7b2bc21ca66a5892b14cdb298657a5a9c5f07ba1a5104a016c019f23bdf5',
'B421_05_3/B421_05_3_FINAL.json':'083f52757c08898e8cc479778f6fdbad3bd24b5b34f20635f97d3963af1367b2',
'B421_05_3/EP18_first50_left_GLOBAL_VIA_execute_placement_trace.json':'5cbf2fe4bc2dd3550ec02aaa32a74557a3a454d6ffb192a93027b9937b5344ba',
}.items():
    p=B/rel; assert sha(p)==h,rel; protected[p]=h

def route_language(task):
    match=re.fullmatch(r'pick up the object and place it on the (left|right)\.', ' '.join(task.lower().split()))
    if match is None: raise ValueError('UNSUPPORTED_OR_AMBIGUOUS_TASK')
    return match.group(1)

def state(c):
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    x=np.empty(mujoco.mj_stateSize(c.m,spec),dtype=np.float64)
    mujoco.mj_getState(c.m,c.d,x,spec)
    return x

def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


# No model download or inference: use the verified static probes as a fixed prior.
EXPECTED = {'B421_06_1/B421_06_1_FINAL.json': 'f03563d6fdd93d198cba84939e1c8ce6524efd153d7e5b311dfef38e57080ded', 'B421_06_1/COMMON_STATE.npz': 'ec517cb300b6c065f3f9a971543fa2e0a016badaa1ccd918e3283e092e90dca1', 'B421_06_1/EP18_common_left_GLOBAL_VIA_execute_placement_trace.json': '5cbf2fe4bc2dd3550ec02aaa32a74557a3a454d6ffb192a93027b9937b5344ba', 'B421_06_1/EP18_common_right_CONTAINED_LOWER_execute_placement_trace.json': '9ec7888604f03e0f71817f7896933ae94b114b8ce3ed56fda8ae105bc2a8d222', 'B421_06_1/run.py': 'ef0e459dc0bcc84e234cf970f04180d556017f35f06161fe2017b52782893f32', 'B421_06_2/B421_06_2_FINAL.json': 'e4cc0457f812113a5ce40c2f169188848d40a212772b0e0c940ed753caeac259', 'B421_06_2/OBSERVATION.npz': '162fa01ae896fa249a14c9017bbb675bc7e6e29fa5b6f5d1280ae73a20596231'}
summary=dict(stage='B421.06.3',status='STARTED',scope='symbolic goal routing with fixed learned action-contrast ranking prior; not autonomous learned goal selection or online VLA',active_scale=0.,hardware=False,results=[],training=False)
def save():
    p=OUT/'B421_06_3_FINAL.json'; t=p.with_suffix('.tmp')
    t.write_text(json.dumps(summary,indent=2)); t.replace(p)
try:
    for rel,h in EXPECTED.items():
        p=B/rel; assert sha(p)==h,rel; protected[p]=h
    previous=json.loads((B/'B421_06_1/B421_06_1_FINAL.json').read_text())
    probe=json.loads((B/'B421_06_2/B421_06_2_FINAL.json').read_text())
    assert previous['status']=='PAIRED_SYMBOLIC_PASS' and previous['pass_count']==2
    assert probe['status']=='LANGUAGE_ACTION_EFFECT_PASS' and probe['repeat_pass_count']==3 and probe['language_effect_count']==3
    with np.load(B/'B421_06_2/OBSERVATION.npz',allow_pickle=False) as obs:
        for key,h in probe['observation_hashes'].items(): assert fingerprint(obs[key])==h,key
    with np.load(B/'B421_06_1/COMMON_STATE.npz',allow_pickle=False) as ar:
        common=ar['placement_start'].copy()
        ref=ar['ref'].copy(); ref_rotation=ar['ref_rotation'].copy()
    assert fingerprint(common)==previous['common_state_sha256']==probe['common_state_sha256']
    diffs=[]
    for r in probe['results']:
        a=np.asarray(r['actions']['left'],float); b=np.asarray(r['actions']['right'],float)
        assert a.shape==b.shape==(6,) and np.isfinite(a).all() and np.isfinite(b).all()
        assert np.array_equal(a,np.asarray(r['actions']['left_repeat']))
        assert np.array_equal(b,np.asarray(r['actions']['right_repeat']))
        diffs.append(np.deg2rad((a-b)[:5]))
    contrast=np.mean(diffs,axis=0)
    assert np.linalg.norm(contrast)>1e-8
    contrast=contrast/np.linalg.norm(contrast)
    summary.update(common_state_sha256=fingerprint(common),left_prior=contrast.tolist(),right_prior=(-contrast).tolist(),score_weight=.1,gripper_prior_used=False,online_model_inference=False)
    c=old.Case(18)
    c.ref=ref; c.ref_rotation=ref_rotation
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    for oldrow in previous['results']:
        task=oldrow['task']; direction=route_language(task)
        chosen=next(a for a in oldrow['attempts'] if a['placement_pass'])
        route=chosen['route']; plan=chosen['global_plan']
        matched=contrast if direction=='left' else -contrast
        for variant,prior in [('zero',np.zeros(5)),('matched',matched),('swapped',-matched)]:
            c.d=mujoco.MjData(c.m); c.trial=mujoco.MjData(c.m)
            mujoco.mj_setState(c.m,c.d,common,spec); mujoco.mj_forward(c.m,c.d)
            assert np.array_equal(state(c),common)
            c.candidate_id='EP18_'+variant
            row=dict(task=task,direction=direction,variant=variant,initial_state_sha256=fingerprint(state(c)))
            summary['results'].append(row); save()
            print('ABLATION',direction,variant,flush=True)
            result=place(c,direction,route,time.monotonic()+MAX_SECONDS,mode='execute',supplied_plan=plan,vla_prior=prior)
            row['result']=result
            m,d=c.m,c.d
            other_name='b386_visual_bin2_floor' if direction=='left' else 'b409_bin1_physical_floor'
            other=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,other_name); assert other>=0
            ext=np.abs(d.geom_xmat[c.obj].reshape(3,3))@m.geom_size[c.obj,:3]
            row['opposite_inside']=bool(np.all(np.abs(d.geom_xpos[c.obj,:2]-d.geom_xpos[other,:2])+ext[:2]<=m.geom_size[other,:2]-.004))
            row['pass']=bool(result['placement_pass'] and result['final_inside'] and not row['opposite_inside'] and result.get('stable_release_steps',0)>=40 and result['bin_index']==(1 if direction=='left' else 2))
            trace_path=OUT/f'{c.candidate_id}_{direction}_{route}_execute_placement_trace.json'
            trace=json.loads(trace_path.read_text())
            row['action_trace_sha256']=fingerprint(np.asarray([r['target'] for r in trace],dtype=np.float64))
            print('ABLATION_RESULT',direction,variant,row['pass'],result.get('prediction_calls'),result.get('dynamic_search',{}).get('top_rank_changed_nodes',0),flush=True)
            save()
    summary['pass_counts']={v:sum(r['pass'] for r in summary['results'] if r['variant']==v) for v in ('zero','matched','swapped')}
    comparisons=[]
    for direction in ('left','right'):
        rows={r['variant']:r for r in summary['results'] if r['direction']==direction}
        comparisons.append(dict(direction=direction,matched_action_trace_changed=rows['matched']['action_trace_sha256']!=rows['zero']['action_trace_sha256'],swapped_action_trace_changed=rows['swapped']['action_trace_sha256']!=rows['zero']['action_trace_sha256'],matched_vs_swapped_changed=rows['matched']['action_trace_sha256']!=rows['swapped']['action_trace_sha256']))
    summary['comparisons']=comparisons
    summary['status']='ABLATION_COMPLETE'
except Exception as exc:
    summary.update(status='BLOCKED',error=repr(exc),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    summary['frozen_unchanged']=all(p.is_file() and sha(p)==h for p,h in protected.items())
    save()
    print('FINAL',summary['status'],summary.get('pass_counts'),summary['frozen_unchanged'],flush=True)
    assert summary['frozen_unchanged']
