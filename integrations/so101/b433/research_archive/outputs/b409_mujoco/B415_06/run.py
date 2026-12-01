import os,json
from pathlib import Path
import numpy as np
assert os.getenv('ACTIVE_SCALE')=='0.0' and not os.getenv('HARDWARE_APPROVED')
b=Path('outputs/b409_mujoco'); src=b/'B415_05'; out=b/'B415_06';out.mkdir(parents=True,exist_ok=True)
r=json.loads((src/'B415_05_FINAL.json').read_text())
with np.load(src/'features.npz') as f: X,S,Y,E=[f[k] for k in ('raw','state','target','episode')]
with np.load(src/'pi05_output_adapter.npz') as f: lo,hi=[f[k] for k in ('action_q01','action_q99')]
assert X.shape==(150,50,32) and Y.shape==(150,50,6) and np.isfinite(X).all()
train=np.array(r['train_episodes']); test=np.array(r['test_episodes']); assert not set(train)&set(test)
# Select only on inner episode folds. Previously inspected test is a diagnostic set, not a fresh holdout.
ss=np.broadcast_to(S[:,None,:],(len(S),50,6)); t=np.broadcast_to(np.linspace(0,1,50)[None,:,None],(len(S),50,1))
f0=np.concatenate([ss,t,ss*t,t*t],axis=-1)
F={'state':f0,'pi32':np.concatenate([f0,X],axis=-1),'pi6':np.concatenate([f0,X[:,:,:6]],axis=-1),'pi_context':np.concatenate([f0,X,np.broadcast_to(X.mean(1)[:,None,:],X.shape)],axis=-1)}
Z=2*(Y-lo)/(hi-lo)-1

def fit(f, mask, reg):
 a=f[mask].reshape(-1,f.shape[-1]); y=Z[mask].reshape(-1,6); mu=a.mean(0); sd=np.maximum(a.std(0),1e-6)
 def design(v):
  v=(v-mu)/sd;return np.concatenate([v,np.ones((*v.shape[:-1],1))],axis=-1)
 a=design(a); pen=np.eye(a.shape[-1])*reg;pen[-1,-1]=0
 w=np.linalg.solve(a.T@a+pen,a.T@y);return design(f)@w,(mu,sd,w)
def mae(p,m):return float(np.abs(p[m]-Z[m]).mean()/2)
folds=np.array_split(np.random.default_rng(41506).permutation(train),3); scores=[]
for name,f in F.items():
 for reg in (10.,100.,1000.):
  vals=[]
  for v in folds:
   p,_=fit(f,np.isin(E,np.setdiff1d(train,v)),reg);vals.append(mae(p,np.isin(E,v)))
  scores.append(dict(name=name,reg=reg,cv_mae=float(np.mean(vals))))
 print('CV_COMPLETE',name,flush=True)
results={}; preds={}
for kind,choices in [('state',[s for s in scores if s['name']=='state']),('pi',[s for s in scores if s['name']!='state'])]:
 best=min(choices,key=lambda s:s['cv_mae']);p,params=fit(F[best['name']],np.isin(E,train),best['reg']);preds[kind]=p
 results[kind]={**best,'test_mae':mae(p,np.isin(E,test))}
 np.savez_compressed(out/f'{kind}_adapter.npz',mean=params[0],std=params[1],weight=params[2],action_q01=lo,action_q99=hi,architecture=best['name'])
# Pairwise episode results; no claim of independent confirmatory evidence.
rows=[{'episode':int(e),'state':mae(preds['state'],E==e),'pi':mae(preds['pi'],E==e)} for e in test]
res=dict(stage='B415.06',status='COMPLETE',scores=scores,selected=results,episodes=rows,pi_beats_state=results['pi']['test_mae']<results['state']['test_mae'],test_reused=True,hardware=False,physics_steps=0,active_scale=0.0)
(out/'B415_06_FINAL.json').write_text(json.dumps(res,indent=2));print(json.dumps(results,indent=2));print('PI_BEATS_STATE:',res['pi_beats_state'])
