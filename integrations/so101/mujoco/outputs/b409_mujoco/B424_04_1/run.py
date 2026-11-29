import os,io,json,zipfile,hashlib
from pathlib import Path
import numpy as np
assert os.environ.get("ACTIVE_SCALE")=="0.0"
assert not any(k in os.environ for k in ("SO101_HARDWARE_CONNECT_APPROVED","SO101_HARDWARE_SETUP_APPROVED","SO101_HARDWARE_TORQUE_APPROVED","SO101_HARDWARE_APPROVED","HARDWARE_APPROVED"))
H=Path(os.environ.get("B424_INPUT_DIR",str(Path.home())))
O=Path(os.environ.get("B424_OUTPUT_DIR",str(Path.cwd()/"outputs/b409_mujoco/B424_04_1")))
O.mkdir(parents=True,exist_ok=True)
hashes={"B424_03_4_RESULTS.zip":"6f4bce195167e2793cbd8eb349ce39b4065fcf79070e7268142ac34f2563bef4","B424_03_5_RESULTS.zip":"6a8e1f0cc73ef9280fd522555a4f0acfc15ae05d9ec3c550a8cb0d937b5ec749","B422_08_2_RESULTS.zip":"48419799f494b0a55c355bd72711ebf4bdd4f4ab104d75cd92a756bedc0d7e92","B422_08_1_RESULTS.zip":"c0288a2dd553bf3676333e0cc49ccec562925aba557ac9ebf6c6ac7f1de4818d"}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(z,n):
    with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as a: return {k:a[k].copy() for k in a.files}
for n,h in hashes.items():
    assert sha(H/n)==h,n
    with zipfile.ZipFile(H/n) as z: assert z.testzip() is None
with zipfile.ZipFile(H/"B424_03_5_RESULTS.zip") as z:
    models=[load(z,f"RGB_FOLD_{i}.npz") for i in range(4)]
for m in models:
    assert m["mean"].shape==m["scale"].shape==(4096,)
    assert m["coef"].shape==(1,4096) and m["intercept"].shape==(1,)
    assert np.array_equal(m["classes"],[0,1])
    assert all(np.isfinite(x).all() for x in m.values()) and np.all(m["scale"]>0)
with zipfile.ZipFile(H/"B422_08_2_RESULTS.zip") as z:
    perception=json.loads(z.read("PERCEPTION.json"))
    left=json.loads(z.read("SUMMARY.json"))
with zipfile.ZipFile(H/"B422_08_1_RESULTS.zip") as z:
    right=json.loads(z.read("SUMMARY.json"))
nom=perception["nominal"]
axis=np.array(perception["camera_right_axis"])
assert axis.shape==(3,) and np.isfinite(axis).all()
def candidate(feature,fold,visual):
    x=np.asarray(feature)
    if x.shape!=(4096,) or not np.isfinite(x).all(): return {"accepted":False,"reason":"INVALID_FEATURE"}
    if not visual.get("accepted",False): return {"accepted":False,"reason":"VISUAL_REJECT"}
    try:
        std=float(visual["rgb_std"])
        areas=np.array(visual["pred_pixels"],float)
        ious=np.array(visual["template_ious"],float)
        centers=np.array([visual["estimated_centers_m"][str(i)] for i in (1,2)],float)
        if areas.shape!=(2,) or ious.shape!=(2,) or centers.shape!=(2,3): raise ValueError()
        if not np.isfinite(np.r_[std,areas,ious,centers.ravel()]).all(): raise ValueError()
        if std<5 or min(areas)<500 or min(ious)<.65 or max(ious)>1: raise ValueError()
        projection=centers@axis
        if abs(projection[0]-projection[1])<.01: raise ValueError()
    except (KeyError,ValueError,TypeError):
        return {"accepted":False,"reason":"INVALID_LOCALIZATION"}
    m=models[fold]
    logit=float((((x-m["mean"])/m["scale"])@m["coef"].T+m["intercept"]).item())
    if not np.isfinite(logit) or abs(logit)<1e-8: return {"accepted":False,"reason":"AMBIGUOUS_SCORE"}
    label=int(logit>0)
    idx=int(np.argmax(projection) if label else np.argmin(projection))
    return dict(accepted=True,direction="right" if label else "left",visual_id=idx+1,visual_center=centers[idx].tolist(),logit=logit,execution_authorized=False)
rows=[]; negatives=[]
with zipfile.ZipFile(H/"B424_03_4_RESULTS.zip") as z:
    for direction in ("left","right"):
        a=load(z,f"EP18_{direction}_FEATURES.npz")
        n=len(a["feature_rgb"])
        for j in range(n):
            fold=min(j*4//n,3)
            for key,expected in (("feature_rgb",direction),("feature_lang_swap","right" if direction=="left" else "left")):
                r=candidate(a[key][j],fold,nom)
                # Historical localization is a fixture, not a synchronized fresh measurement.
                rows.append(dict(source=direction,index=j,fold=fold,condition=key,expected=expected,correct=r.get("direction")==expected,**r))
            for key in ("feature_blank","feature_blank_lang_swap"):
                r=candidate(a[key][j],fold,{"accepted":False})
                negatives.append(dict(condition=key,**r))
        x=a["feature_rgb"][0]
        for v in perception["negative_visual"]:
            negatives.append(dict(condition=v["name"],**candidate(x,0,v)))
        for name,bad in (("nan",np.full(4096,np.nan)),("inf",np.full(4096,np.inf)),("shape",np.zeros(6))):
            negatives.append(dict(condition=name,**candidate(bad,0,nom)))
        for name,patch in (("bad_iou",{"template_ious":[.1,.9]}),("bad_center",{"estimated_centers_m":{"1":[0,0,0],"2":[0,0,0]}})):
            negatives.append(dict(condition=name,**candidate(x,0,dict(nom,**patch))))
refs={}
for direction,report in (("left",left),("right",right)):
    rr=[r for r in report["results"] if r["direction"]==direction and r["pass"]]
    assert len(rr)==1
    r=rr[0]
    refs[direction]={"visual_id":r["visual_id"],"visual_center":r["visual_center"],"initial_state_sha256":r["initial_state_sha256"]}
assert refs["left"]["initial_state_sha256"]==refs["right"]["initial_state_sha256"]
for r in rows:
    r["route_id_match"]=r.get("visual_id")==refs[r["expected"]]["visual_id"]
    r["historical_center_match"]=r.get("accepted",False) and bool(np.allclose(r["visual_center"],refs[r["expected"]]["visual_center"],atol=1e-8))
passed=sum(r["correct"] and r["route_id_match"] and r["historical_center_match"] for r in rows)
rejected=sum(not r["accepted"] for r in negatives)
frozen=all(sha(H/n)==h for n,h in hashes.items())
report=dict(stage="B424.04.1",status="OFFLINE_ROUTE_CONTRACT_PASS" if passed==len(rows) and rejected==len(negatives) and frozen else "OFFLINE_ROUTE_CONTRACT_FAIL",route_pass=passed,route_total=len(rows),negative_rejected=rejected,negative_total=len(negatives),frozen_unchanged=frozen,physics_steps=0,hardware=False,active_scale=0.,action_dispatched=False,scope="Held-out time-block feature readout with archived nominal localization fixture; no live perception, planner invocation or dynamics; single initial scene.",references=refs,rows=rows,negative_cases=negatives)
(O/"SUMMARY.json").write_text(json.dumps(report,indent=2))
archive=O/"B424_04_1_RESULTS.zip"
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    z.write(O/"SUMMARY.json","SUMMARY.json")
    z.write(Path(__file__),"run.py")
print({k:v for k,v in report.items() if k not in ("rows","negative_cases","references")})
assert report["status"]=="OFFLINE_ROUTE_CONTRACT_PASS"
