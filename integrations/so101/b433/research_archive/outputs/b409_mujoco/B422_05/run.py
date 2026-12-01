import os, io, json, zipfile, hashlib, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image
from scipy.ndimage import label
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
H=Path.home(); B=H/'Projects/SO101-ACT-Residual-PPO/outputs/b409_mujoco'
O=B/('B422_05_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); O.mkdir(parents=True)
Z=H/'B422_05_RESULTS.zip'; S={'status':'STARTED','stage':'B422.05','hardware':False,'physics_steps':0,'training_started':False}; protected={}
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  def block(a,b): return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU())
  self.a=block(3,16); self.b=block(16,32); self.c=block(32,64); self.d=block(96,32); self.e=block(48,16); self.out=nn.Conv2d(16,3,1)
 def forward(self,x):
  a=self.a(x); b=self.b(F.max_pool2d(a,2)); c=self.c(F.max_pool2d(b,2)); d=self.d(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1)); return self.out(self.e(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1)))
try:
 assert os.environ.get('ACTIVE_SCALE')=='0.0'
 assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
 with zipfile.ZipFile(H/'B421_07_FINAL_EVIDENCE.zip') as z:
  manifest=json.loads(z.read('MANIFEST.json'))
  for r in manifest:
   assert hashlib.sha256(z.read(r['archive'])).hexdigest()==r['sha256']
   if r['archive'].startswith('experiments/'):
    p=B/r['archive'].removeprefix('experiments/'); assert sha(p)==r['sha256']; protected[p]=r['sha256']
 p=H/'B422_04_RESULTS.zip'; protected[p]=sha(p)
 D={k:[] for k in ('train','val','test')}; scenes={k:set() for k in D}; cleaning=[]
 with zipfile.ZipFile(p) as z:
  s=json.loads(z.read('SUMMARY.json')); assert s['status']=='DATASET_PILOT_COMPLETE'
  for r in s['records']:
   im=Image.open(io.BytesIO(z.read(r['image']))).convert('RGB'); a=np.array(Image.open(io.BytesIO(z.read(r['mask'])))); assert a.shape==(480,640) and set(np.unique(a))=={0,1,2}; b=np.zeros_like(a)
   for i in (1,2):
    l,n=label(a==i,structure=np.ones((3,3))); c=np.bincount(l.ravel()); c[0]=0; keep=l==c.argmax(); ratio=float(keep.sum()/(a==i).sum()); assert ratio>.75; b[keep]=i; cleaning.append({'image':r['image'],'id':i,'retained':ratio})
   x=np.array(im.resize((320,240),Image.Resampling.BILINEAR),dtype=np.float32)/255.; y=np.array(Image.fromarray(b).resize((320,240),Image.Resampling.NEAREST),dtype=np.int64)
   D[r['split']].append((x.transpose(2,0,1),y,r)); scenes[r['split']].add(r['scene'])
 assert [len(D[k]) for k in D]==[32,8,8]; assert sum(map(len,scenes.values()))==len(set.union(*scenes.values()))==24
 S['cleaning']=cleaning; S['split_counts']={k:len(v) for k,v in D.items()}; S['scene_counts']={k:len(v) for k,v in scenes.items()}
 torch.manual_seed(42205); np.random.seed(42205); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); S['device']=str(device)
 model=Net().to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001); weights=torch.tensor([.25,1.,1.],device=device)
 def tensors(k): return torch.tensor(np.stack([r[0] for r in D[k]])),torch.tensor(np.stack([r[1] for r in D[k]]))
 X,Y=tensors('train'); V,W=tensors('val'); T,U=tensors('test')
 loader=DataLoader(TensorDataset(X,Y),batch_size=4,shuffle=True,generator=torch.Generator().manual_seed(42205))
 def metrics(pred,y):
  out=[]
  for i in (1,2):
   a=pred==i; b=y==i; inter=(a&b).sum().item(); union=(a|b).sum().item(); out.append(inter/max(1,union))
  return {'iou_bin1':out[0],'iou_bin2':out[1],'miou':sum(out)/2}
 @torch.no_grad()
 def predict(x):
  model.eval(); return torch.cat([model(v.to(device)).argmax(1).cpu() for v in x.split(4)])
 best=-1.; hist=[]; S['training_started']=True
 for epoch in range(1,61):
  model.train(); losses=[]
  for x,y in loader:
   x=x.to(device); y=y.to(device); gain=torch.rand((len(x),1,1,1),device=device)*.4+.8; x=(x*gain).clamp(0,1); opt.zero_grad(); logits=model(x); ce=F.cross_entropy(logits,y,weight=weights); probs=logits.softmax(1)[:,1:]; target=F.one_hot(y,3).permute(0,3,1,2)[:,1:].float(); dice=(2*(probs*target).sum((0,2,3))+1)/((probs+target).sum((0,2,3))+1); loss=ce+1-dice.mean(); loss.backward(); opt.step(); losses.append(loss.item())
  val=metrics(predict(V),W); hist.append({'epoch':epoch,'loss':float(np.mean(losses)),**val})
  if val['miou']>best:
   best=val['miou']; S['best_epoch']=epoch; torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},O/'model.pt')
  if epoch%5==0: print('EPOCH',epoch,'VAL',val,flush=True)
 S['history']=hist; model.load_state_dict(torch.load(O/'model.pt',map_location=device,weights_only=True)); pred=predict(T); blank=predict(torch.zeros_like(T)); shuffled=predict(T.roll(2,0)); prior=F.one_hot(Y,3).float().mean(0).argmax(-1).expand_as(U)
 S['test']={k:metrics(v,U) for k,v in [('rgb',pred),('blank',blank),('shuffled',shuffled),('position_only',prior)]}; S['per_image']=[]
 for j,(_,_,r) in enumerate(D['test']):
  row={'scene':r['scene'],'appearance':r['appearance'],**metrics(pred[j],U[j])}; S['per_image'].append(row)
  palette=np.array([[0,0,0],[0,220,255],[255,80,50]],np.uint8); rgb=np.array(T[j].permute(1,2,0)*255,dtype=np.uint8); panel=np.concatenate([rgb,palette[U[j].numpy()],palette[pred[j].numpy()]],axis=1); Image.fromarray(panel).save(O/f"scene{r['scene']}_{r['appearance']}.png")
 S['status']='PILOT_COMPLETE'; S['pilot_gate_pass']=S['test']['rgb']['miou']>=.75 and S['test']['rgb']['miou']-max(S['test'][k]['miou'] for k in ('blank','position_only'))>=.10; S['scope']='fixed-camera-range synthetic semantic bin ID segmentation; not independent real-world grounding or deployment'
except Exception as e:
 S.update(status='BLOCKED',error=repr(e)); (O/'error.txt').write_text(traceback.format_exc()); traceback.print_exc()
finally:
 S['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p)==v for p,v in protected.items()); (O/'SUMMARY.json').write_text(json.dumps(S,indent=2));
 with zipfile.ZipFile(Z,'w',zipfile.ZIP_DEFLATED) as z:
  for p in O.iterdir():
   if p.is_file(): z.write(p,p.name)
  z.write(Path(__file__),'run.py')
 print('FINAL',S['status'],'TEST',S.get('test'),'PILOT_GATE',S.get('pilot_gate_pass'),'FROZEN',S['frozen_unchanged'],'UPLOAD',Z,flush=True)
