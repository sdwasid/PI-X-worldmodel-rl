"""Offline PI05 checkpoint and real simulated image inference probe; no physics or hardware actions."""
import os, json, time, traceback, sys, gc
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE') == '0.0' and not os.environ.get('HARDWARE_APPROVED')
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'): os.environ[k]='1'
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B415_05'; O.mkdir(parents=True,exist_ok=True)
P=Path('/media/pc-workzl/软件/EmbodiedAI/models/pi05_base')
R={'stage':'B415.05','status':'STARTED','active_scale':0.0,'hardware':False,'physics_steps':0,'scope':'frozen PI05 supervised output adapter; episode-disjoint evaluation; no deployment','probes':[]}
def save():
    p=O/'B415_05_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(R,indent=2,ensure_ascii=False)); t.replace(p)
def mark(status,**kwargs):
    R.update(status=status,**kwargs); save(); print(status,flush=True)
save()
try:
    import torch, numpy as np, mujoco
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from lerobot.configs import PreTrainedConfig, PolicyFeature, FeatureType
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    from lerobot.utils.constants import OBS_STATE, ACTION
    assert os.path.ismount('/media/pc-workzl/软件')
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    R['gpu']=torch.cuda.get_device_name(0); R['free_vram_gib']=torch.cuda.mem_get_info()[0]/2**30
    cfg=PreTrainedConfig.from_pretrained(str(P),local_files_only=True)
    cfg.device='cpu'; cfg.dtype=torch.bfloat16; cfg.compile_model=False; cfg.gradient_checkpointing=False
    cfg.use_visual_memory=False; cfg.use_proprioceptive_memory=False
    cfg.num_inference_steps=10
    if cfg.input_features is None: cfg.input_features={}
    if cfg.output_features is None: cfg.output_features={}
    keys=[k for k in cfg.input_features if k.startswith('observation.images.')]
    if len(keys)<2:
        keys=['observation.images.camera1','observation.images.camera2']
        cfg.input_features={k:v for k,v in cfg.input_features.items() if not k.startswith('observation.images.')}
        for k in keys: cfg.input_features[k]=PolicyFeature(type=FeatureType.VISUAL,shape=(3,*cfg.image_resolution))
    cfg.input_features[OBS_STATE]=PolicyFeature(type=FeatureType.STATE,shape=(6,))
    cfg.output_features[ACTION]=PolicyFeature(type=FeatureType.ACTION,shape=(cfg.max_action_dim,))
    mark('CONFIG_PASS',image_keys=keys,chunk_size=cfg.chunk_size,max_action_dim=cfg.max_action_dim)
    # Keep real CPU buffers (e.g. rotary frequencies); construct parameters on meta.
    # B415 source calls the core's .to(config.device) after initialization. Skip only that CPU move.
    core=PI05Policy.model_class; original_to=core.to
    def defer_cpu(self,*args,**kwargs):
        if len(args)==1 and args[0]=='cpu' and not kwargs: return self
        return original_to(self,*args,**kwargs)
    core.to=defer_cpu
    try:
        with init_empty_weights(include_buffers=False): policy=PI05Policy(cfg)
    finally: core.to=original_to
    mark('EMPTY_MODEL_PASS')
    raw=load_file(str(P/'model.safetensors'),device='cpu')
    mapped=policy._convert_openpi_state_dict(raw)
    expected=policy.state_dict(); missing=sorted(set(expected)-set(mapped)); unexpected=sorted(set(mapped)-set(expected))
    R.update(missing_keys=missing,unexpected_keys=unexpected); save()
    assert not missing and not unexpected, 'STRICT_CHECKPOINT_KEY_MISMATCH'
    for k,t in expected.items(): assert mapped[k].shape==t.shape, f'SHAPE_MISMATCH {k}'
    mark('CHECKPOINT_KEYS_PASS',checkpoint_keys=len(expected))
    # Use the architecture's selected precision, not the FP32 checkpoint dtype.
    # Allocate each tensor on GPU directly rather than materializing a full CPU model.
    aliases={}; seen={}
    for k,t in policy.named_parameters(remove_duplicate=False):
        if id(t) in seen: aliases[k]=seen[id(t)]
        else: seen[id(t)]=k
    gpu={}
    for k,t in expected.items():
        if k in aliases: continue
        gpu[k]=mapped[k].to(device='cuda',dtype=t.dtype)
    for k,other in aliases.items():
        assert torch.equal(mapped[k],mapped[other]), f'TIED_CHECKPOINT_MISMATCH {k}'
        gpu[k]=gpu[other]
    policy.load_state_dict(gpu,strict=True,assign=True)
    del raw,mapped,expected,gpu; gc.collect()
    assert not any(t.is_meta for t in policy.parameters()), 'META_PARAMETER_REMAINING'
    assert not any(t.is_meta for t in policy.buffers()), 'META_BUFFER_REMAINING'
    policy.to('cuda').eval(); cfg.device='cuda'
    mark('PI05_WEIGHT_LOAD_PASS',allocated_gib=torch.cuda.memory_allocated()/2**30)
    tok=AutoTokenizer.from_pretrained(cfg.text_tokenizer_name,local_files_only=True,padding_side='right')
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root=Path('/media/pc-workzl/软件/EmbodiedAI/huggingface/lerobot/local/so101_pick_place_left_to_right_final75')
    meta=json.loads((root/'meta/info.json').read_text())
    assert meta['total_episodes']==75 and meta['total_frames']==26923
    ds=LeRobotDataset(repo_id='local/so101_pick_place_left_to_right_final75',root=root,video_backend='pyav')
    assert len(ds)==26923
    rows=[]
    for p in sorted((root/'data').rglob('*.parquet')):
        rows.extend(pq.read_table(p,columns=['index','episode_index','frame_index','action','observation.state']).to_pylist())
    rows.sort(key=lambda r:r['index'])
    assert [r['index'] for r in rows]==list(range(len(ds)))
    groups={}
    for r in rows: groups.setdefault(r['episode_index'],[]).append(r)
    assert len(groups)==75
    for ep,g in groups.items():
        assert [r['frame_index'] for r in g]==list(range(len(g)))
    rng=np.random.default_rng(41505)
    ids=rng.permutation(sorted(groups)); train=set(map(int,ids[:60])); test=set(map(int,ids[60:]))
    assert not train & test
    train_rows=[r for r in rows if r['episode_index'] in train]
    sl,sh=np.quantile(np.array([r['observation.state'] for r in train_rows]),[.01,.99],axis=0)
    al,ah=np.quantile(np.array([r['action'] for r in train_rows]),[.01,.99],axis=0)
    assert np.all(sh>sl) and np.all(ah>al)
    def norm(x,l,h): return 2*(x-l)/(h-l)-1
    def decode(x): return (x+1)*.5*(ah-al)+al
    mark('DATA_SPLIT_PASS',train_episodes=sorted(train),test_episodes=sorted(test),samples_per_episode=2,normalization='train episodes only')
    X=[]; S=[]; Y=[]; E=[]; clipped=[]
    for ep in sorted(groups):
        g=groups[ep]; assert len(g)>=50
        for j in np.linspace(0,len(g)-50,2,dtype=int):
            row=g[j]; item=ds[row['index']]
            assert int(item['episode_index'])==ep and int(item['frame_index'])==j
            physical=np.asarray(row['observation.state'],dtype=float)
            assert np.allclose(item[OBS_STATE].cpu().numpy(),physical,atol=1e-4)
            state_raw=norm(physical,sl,sh); state=np.clip(state_raw,-1,1)
            clipped.append(int(np.sum(np.abs(state_raw)>1)))
            bins=np.digitize(state,np.linspace(-1,1,257)[:-1])-1
            task=item['task']; assert isinstance(task,str) and task.strip()
            prompt=f'Task: {task}, State: '+ ' '.join(map(str,bins))+';\nAction: '
            enc=tok([prompt],padding='max_length',max_length=cfg.tokenizer_max_length,truncation=True,return_tensors='pt')
            batch={OBS_STATE:torch.tensor(state,dtype=torch.float32,device='cuda').unsqueeze(0),OBS_LANGUAGE_TOKENS:enc['input_ids'].to('cuda'),OBS_LANGUAGE_ATTENTION_MASK:enc['attention_mask'].bool().to('cuda')}
            for key,cam in zip(keys[:2],('front','wrist')):
                im=item['observation.images.'+cam]; assert im.ndim==3 and im.shape[0]==3
                assert torch.isfinite(im).all() and im.min()>=0 and im.max()<=1
                batch[key]=im.unsqueeze(0).float().to('cuda')
            generator=torch.Generator(device='cuda').manual_seed(41505)
            noise=torch.randn((1,cfg.chunk_size,cfg.max_action_dim),generator=generator,device='cuda',dtype=torch.float32)
            policy.reset()
            with torch.inference_mode(): arr=policy.predict_action_chunk(batch,noise=noise).float().cpu().numpy()[0]
            assert arr.shape==(50,32) and np.isfinite(arr).all()
            target=np.asarray([r['action'] for r in g[j:j+50]],dtype=float)
            assert target.shape==(50,6) and np.isfinite(target).all()
            X.append(arr); S.append(state); Y.append(target); E.append(ep)
        print('FEATURE_PROGRESS',len(E),'/150',flush=True)
    X,S,Y,E=map(np.asarray,(X,S,Y,E)); tr=np.isin(E,list(train)); te=~tr
    np.savez_compressed(O/'features.npz',raw=X,state=S,target=Y,episode=E)
    # Shared linear adapter across chunk steps; no backward pass through PI05.
    def features(use_pi):
        ss=np.repeat(S[:,None,:],50,axis=1); phase=np.broadcast_to(np.linspace(0,1,50)[None,:,None],(len(S),50,1))
        return np.concatenate(([X] if use_pi else [])+[ss,phase],axis=-1)
    def fit(f):
        a=f[tr].reshape(-1,f.shape[-1]); b=norm(Y[tr],al,ah).reshape(-1,6)
        mean=a.mean(0); std=np.maximum(a.std(0),1e-6)
        def design(x):
            x=(x-mean)/std; return np.concatenate([x,np.ones((*x.shape[:-1],1))],axis=-1)
        a=design(a); reg=np.eye(a.shape[-1])*10.; reg[-1,-1]=0
        w=np.linalg.solve(a.T@a+reg,a.T@b)
        pred=decode(design(f)@w)
        return pred,dict(weight=w,mean=mean,std=std)
    state_only,_=fit(features(False)); adapted,params=fit(features(True)); raw_pred=decode(X[:,:,:6])
    def metric(p):
        err=p-Y; ne=err/(ah-al)
        return {'test_normalized_mae':float(np.abs(ne[te]).mean()),'test_mae_per_joint':np.abs(err[te]).mean(axis=(0,1)).tolist(),'train_normalized_mae':float(np.abs(ne[tr]).mean()),'test_episode_normalized_mae':{str(ep):float(np.abs(ne[E==ep]).mean()) for ep in sorted(test)}}
    metrics={k:metric(v) for k,v in [('raw_pi05',raw_pred),('state_only',state_only),('pi05_adapter',adapted)]}
    np.savez_compressed(O/'pi05_output_adapter.npz',**params,state_q01=sl,state_q99=sh,action_q01=al,action_q99=ah)
    better=metrics['pi05_adapter']['test_normalized_mae']<min(metrics[k]['test_normalized_mae'] for k in ('raw_pi05','state_only'))
    mark('ADAPTER_EVALUATION_COMPLETE',metrics=metrics,adapter_beats_both_baselines=bool(better),sample_count=len(E),state_clip_counts=clipped,peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,backbone_frozen=True,physics_steps=0,embodiment_alignment_verified=False)
except Exception as e:
    R.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); save(); traceback.print_exc(); sys.exit(1)
