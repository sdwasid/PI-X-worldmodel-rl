import numpy as np, json, zipfile, io, hashlib, sys
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
paths=[root/'B424_02_1_RESULTS.zip',root/'B424_02_2_RESULTS.zip']; ds=[]
with zipfile.ZipFile(paths[0]) as a, zipfile.ZipFile(paths[1]) as b:
 assert a.testzip() is None and b.testzip() is None
 for e in (18,37,56,74):
  d=dict(np.load(io.BytesIO(b.read(f'EP{e}_FEATURES.npz')),allow_pickle=False)); r=dict(np.load(io.BytesIO(a.read(f'EP{e}/ALIGNED.npz')),allow_pickle=False)); i=d['sample_indices']; assert np.array_equal(d['action_chunk_rad'],r['action_chunk_rad']); assert np.array_equal(d['chunk_valid'],r['chunk_valid']); assert np.allclose(d['previous_ctrl_rad'],r['previous_ctrl_rad'][i]);
  # causal difference: previous control at t minus previous control 10 steps ago
  j=np.maximum(i-10,0); d['rate']=(r['previous_ctrl_rad'][i]-r['previous_ctrl_rad'][j])/np.maximum(i-j,1)[:,None]; ds.append(d)
cat=lambda k:np.concatenate([d[k] for d in ds]); ep=np.concatenate([np.full(len(d['sample_indices']),int(d['episode'])) for d in ds]); y=cat('action_chunk_rad').astype(float); mask=cat('chunk_valid'); prev=cat('previous_ctrl_rad'); phase=cat('phase'); rate=cat('rate'); state=cat('state_rad'); vel=cat('velocity_rad_s'); rgb=cat('feature_rgb'); blank=cat('feature_blank'); shuf=cat('feature_shuffled'); H=10; y=y[:,:H]; mask=mask[:,:H]; hold=np.broadcast_to(prev[:,None,:],y.shape).copy(); cv=hold+rate[:,None,:]*np.arange(1,H+1)[None,:,None]; xbase=np.column_stack([state-prev,vel,rate]); names=['HOLD','CV','STATE','RGB','BLANK_TRAIN','RGB_BLANK','RGB_SHUFFLED']; pred={k:hold.copy() for k in names}; pred['CV']=cv.copy(); folds=[]
for e in sorted(set(ep)):
 tr=ep!=e; te=~tr; params={}
 for ph in ['LOWER','OTHER']:
  g=(phase=='LOWER') if ph=='LOWER' else (phase!='LOWER'); train=tr&g; test=te&g
  if not test.any(): continue
  for name,feat in [('STATE',None),('RGB',rgb),('BLANK_TRAIN',blank)]:
   if feat is None: x=xbase; tests={name:x}
   else:
    pca=PCA(n_components=8,svd_solver='full').fit(feat[train]); combine=lambda f:np.column_stack([xbase,pca.transform(f)]); x=combine(feat); tests={name:x}; params[ph+'_'+name+'_pca_mean']=pca.mean_; params[ph+'_'+name+'_pca_components']=pca.components_
    if name=='RGB': tests.update(RGB_BLANK=combine(blank),RGB_SHUFFLED=combine(shuf))
   sc=StandardScaler().fit(x[train]); xx=sc.transform(x[train]); tt={k:sc.transform(v[test]) for k,v in tests.items()}; co=[]; intercept=[]
   for t in range(H):
    valid=mask[train,t]; reg=Ridge(alpha=100).fit(xx[valid],(y-cv)[train,t][valid]); co.append(reg.coef_); intercept.append(reg.intercept_)
    for k,v in tt.items(): pred[k][test,t]=cv[test,t]+reg.predict(v)
   prefix=ph+'_'+name; params.update({prefix+'_mean':sc.mean_,prefix+'_scale':sc.scale_,prefix+'_coef':np.array(co),prefix+'_intercept':np.array(intercept)})
 np.savez_compressed(out/f'FOLD_EP{e}.npz',**params)
def metric(p,sel,h):
 m=mask[sel,:h]; return float(np.abs(p[sel,:h]-y[sel,:h])[m].mean())
allsel=np.ones(len(ep),bool); metrics=lambda sel:{k:{str(h):metric(v,sel,h) for h in (1,5,10)} for k,v in pred.items()}
summary=dict(status='SHORT_HORIZON_LOEO_COMPLETE',samples=len(ep),horizon=H,alpha=100,pca_dim=8,pooled=metrics(allsel),folds={str(e):metrics(ep==e) for e in sorted(set(ep))},phase={p:metrics(phase==p) for p in sorted(set(phase))},source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},physics_steps=0,hardware=False,scope='exploratory repeated LOEO; phase given by planner; CV uses past controls only; no online execution; four right-placement trajectories')
(out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)); np.savez_compressed(out/'OOF.npz',episode=ep,phase=phase,target=y,mask=mask,**pred)
with zipfile.ZipFile(out.parent/'B424_03_1_RESULTS.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in sorted(out.iterdir()): z.write(f,f.name)
 z.write(__file__,'run.py')
print(json.dumps(summary['pooled'],indent=2)); print(json.dumps(summary['folds'],indent=2))
