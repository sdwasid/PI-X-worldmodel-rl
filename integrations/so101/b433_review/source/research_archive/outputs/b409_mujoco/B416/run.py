"""Offline grouped evaluation of cached PI05 features; no robot or model loading."""
import os,json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
assert os.environ.get('ACTIVE_SCALE')=='0.0' and not os.environ.get('HARDWARE_APPROVED')
b=Path('outputs/b409_mujoco'); out=b/'B416';out.mkdir(parents=True,exist_ok=True)
with np.load(b/'B415_07/features.npz',allow_pickle=False) as z:
    S,Y,E,V,B=[z[k] for k in ('state','target','episode','visual','blank')]
assert S.shape==(375,6) and Y.shape==(375,50,6) and len(np.unique(E))==75
assert all(np.isfinite(x).all() for x in (S,Y,V,B))
# Cached states/features were extracted using the original training split normalization.
# Grouped evaluation below is exploratory, not a fresh independent holdout.
rows=[]
for fold,(tr,te) in enumerate(GroupKFold(5).split(S,Y,E),1):
    assert not set(E[tr]) & set(E[te])
    lo,hi=np.quantile(Y[tr].reshape(-1,6),[.01,.99],axis=0); span=np.maximum(hi-lo,1e-6)
    target=((Y-lo)/span).reshape(len(E),-1)
    pca=PCA(n_components=32,svd_solver='randomized',random_state=416)
    v=pca.fit_transform(V[tr]); scale=np.maximum(v.std(0),1e-6)
    real=pca.transform(V)/scale; blank=pca.transform(B)/scale
    xs={'state':S,'visual':np.c_[S,real],'blank':np.c_[S,blank]}
    r={'fold':fold,'test_episodes':sorted(map(int,np.unique(E[te]))),'metrics':{}}
    for name,x in xs.items():
        model=Ridge(alpha=10).fit(x[tr],target[tr]); pred=model.predict(x[te]); err=np.abs(pred-target[te]).reshape(-1,50,6)
        r['metrics'][name]={'mae':float(err.mean()),'per_joint_mae':err.mean((0,1)).tolist()}
        if name=='visual':
            # Permute images across held-out episodes at the same sampled phase.
            ids=E[te]; order=np.argsort(ids,kind='stable'); assert len(order)%5==0
            perm=order.reshape(-1,5); perm=np.roll(perm,1,axis=0).ravel(); shuffled=np.empty_like(real[te]); shuffled[order]=real[te][perm]
            for label,f in [('visual_blank',blank[te]),('visual_shuffled',shuffled)]:
                err=np.abs(model.predict(np.c_[S[te],f])-target[te]).reshape(-1,50,6)
                r['metrics'][label]={'mae':float(err.mean()),'per_joint_mae':err.mean((0,1)).tolist()}
    rows.append(r); print('FOLD',fold,json.dumps(r['metrics']),flush=True)
means={k:float(np.mean([r['metrics'][k]['mae'] for r in rows])) for k in rows[0]['metrics']}
result={'stage':'B416','status':'EXPLORATORY_GROUPED_EVAL_COMPLETE','folds':rows,'mean_fold_mae':means,'visual_beats_controls':means['visual']<min(means['state'],means['blank']),'independent_generalization_verified':False,'physical_rollout_tested':False,'language_task_generalization_tested':False,'active_scale':0.0,'hardware':False,'limitations':'Cached features use original split state normalization; all episodes previously used; fixed ridge probe, not deployed adapter.'}
(out/'B416_FINAL.json').write_text(json.dumps(result,indent=2));print(json.dumps(means),flush=True)
