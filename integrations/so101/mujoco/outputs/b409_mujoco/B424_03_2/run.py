import numpy as np, json, zipfile, io, hashlib, sys
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
paths=[root/'B424_02_1_RESULTS.zip',root/'B424_02_2_RESULTS.zip']
expected=['30ac206a7b472068596d9c80d7242ebcac48b587a19637e50bec7aa881136450','f38a802c531b870f259df1c26790e3c77512a82f7aaaf19560c3af51fddb0ff3']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''): h.update(x)
 return h.hexdigest()
assert [sha(p) for p in paths]==expected,'INPUT_HASH_MISMATCH'
rows=[]
with zipfile.ZipFile(paths[0]) as a,zipfile.ZipFile(paths[1]) as b:
 assert a.testzip() is None and b.testzip() is None
 for e in (18,37,56,74):
  d=dict(np.load(io.BytesIO(b.read(f'EP{e}_FEATURES.npz')),allow_pickle=False))
  r=dict(np.load(io.BytesIO(a.read(f'EP{e}/ALIGNED.npz')),allow_pickle=False))
  i=d['sample_indices']; j=np.maximum(i-10,0)
  assert np.array_equal(i,r['sample_indices']) and np.array_equal(d['phase'],r['phase'][i])
  assert np.array_equal(d['action_chunk_rad'],r['action_chunk_rad'])
  assert np.allclose(d['previous_ctrl_rad'],r['previous_ctrl_rad'][i])
  d['rate']=(r['previous_ctrl_rad'][i]-r['previous_ctrl_rad'][j])/np.maximum(i-j,1)[:,None]
  d['future_release']=np.array([np.any(r['phase'][t:min(t+51,len(r['phase']))]!='LOWER') for t in i],int)
  rows.append(d)
cat=lambda k:np.concatenate([d[k] for d in rows])
ep=np.concatenate([np.full(len(d['sample_indices']),int(d['episode'])) for d in rows])
phase=cat('phase'); y=(phase!='LOWER').astype(int)
x=np.column_stack([cat('state_rad'),cat('state_rad')-cat('previous_ctrl_rad'),cat('velocity_rad_s'),cat('rate')])
time=cat('sample_indices')[:,None].astype(float)
rgb=cat('feature_rgb'); blank=cat('feature_blank'); shuf=cat('feature_shuffled')
assert all(np.isfinite(v).all() for v in (x,time,rgb,blank,shuf))
names=['MAJORITY','TIME','STATE','STATE_TIME','RGB','BLANK_TRAIN','RGB_BLANK','RGB_SHUFFLED']
def run(task,y,eligible):
 pred={k:np.full(len(ep),-1,int) for k in names}
 for e in sorted(set(ep)):
  tr=(ep!=e)&eligible; te=(ep==e)&eligible
  if not te.any(): continue
  assert len(np.unique(y[tr]))==2
  pred['MAJORITY'][te]=np.bincount(y[tr],minlength=2).argmax()
  params={}
  for name,f in [('TIME',time),('STATE',x),('STATE_TIME',np.column_stack([x,time])),('RGB',rgb),('BLANK_TRAIN',blank)]:
   tests={}
   if name in ('RGB','BLANK_TRAIN'):
    pca=PCA(n_components=min(8,int(tr.sum())-1),svd_solver='full').fit(f[tr])
    combine=lambda v:np.column_stack([x,pca.transform(v)])
    xx=combine(f); tests[name]=xx
    params[name+'_pca_mean']=pca.mean_; params[name+'_pca_components']=pca.components_
    if name=='RGB': tests.update(RGB_BLANK=combine(blank),RGB_SHUFFLED=combine(shuf))
   else: xx=f; tests[name]=xx
   sc=StandardScaler().fit(xx[tr])
   m=LogisticRegression(C=0.1,class_weight='balanced',max_iter=2000,random_state=424032).fit(sc.transform(xx[tr]),y[tr])
   for k,v in tests.items(): pred[k][te]=m.predict(sc.transform(v[te]))
   params.update({name+'_mean':sc.mean_,name+'_scale':sc.scale_,name+'_coef':m.coef_,name+'_intercept':m.intercept_})
  np.savez_compressed(out/f'{task}_FOLD_EP{e}.npz',**params)
 def metrics(sel):
  return {k:dict(accuracy=float(accuracy_score(y[sel],v[sel])),balanced_accuracy=float(balanced_accuracy_score(y[sel],v[sel])),macro_f1=float(f1_score(y[sel],v[sel],labels=[0,1],average='macro',zero_division=0)),confusion=confusion_matrix(y[sel],v[sel],labels=[0,1]).tolist()) for k,v in pred.items()}
 np.savez_compressed(out/f'{task}_OOF.npz',episode=ep,target=y,eligible=eligible,**pred)
 return dict(samples=int(eligible.sum()),counts=np.bincount(y[eligible],minlength=2).tolist(),pooled=metrics(eligible),folds={str(e):metrics((ep==e)&eligible) for e in sorted(set(ep))})
summary=dict(status='HIGH_LEVEL_LOEO_COMPLETE',phase_counts={str(e):{str(k):int(v) for k,v in zip(*np.unique(phase[ep==e],return_counts=True))} for e in sorted(set(ep))},current_phase=run('PHASE',y,np.ones(len(ep),bool)),transition=run('TRANSITION',cat('future_release'),y==0),source_sha256=dict(zip([p.name for p in paths],expected)),physics_steps=0,hardware=False,scope='Repeated exploratory LOEO on four right-placement trajectories; release and retreat merged; transition predicts release within next 50 physics steps from LOWER only, conditional on planner phase; no live skill dispatch; shuffled features may include training episode images.')
(out/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
with zipfile.ZipFile(out.parent/'B424_03_2_RESULTS.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in sorted(out.iterdir()):
  if f.is_file(): z.write(f,f.name)
 z.write(__file__,'run.py')
print(json.dumps(summary,indent=2))
