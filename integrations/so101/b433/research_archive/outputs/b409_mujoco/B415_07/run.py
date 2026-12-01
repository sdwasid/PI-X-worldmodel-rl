"""Offline PI05 checkpoint and real simulated image inference probe; no physics or hardware actions."""
import os, json, time, traceback, sys, gc
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE') == '0.0' and not os.environ.get('HARDWARE_APPROVED')
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'): os.environ[k]='1'
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B415_07'; O.mkdir(parents=True,exist_ok=True)
P=Path('/media/pc-workzl/软件/EmbodiedAI/models/pi05_base')
R={'stage':'B415.07','status':'STARTED','active_scale':0.0,'hardware':False,'physics_steps':0,'scope':'frozen PI05 contextual features; nonlinear adapter; reused diagnostic episodes; no deployment','probes':[]}
def save():
    p=O/'B415_07_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(R,indent=2,ensure_ascii=False)); t.replace(p)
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
    mark('DATA_SPLIT_PASS',train_episodes=sorted(train),test_episodes=sorted(test),samples_per_episode=5,normalization='train episodes only')
    X=[]; S=[]; Y=[]; E=[]; V=[]; ABL=[]; clipped=[]
    # Capture contextual hidden states from the actual prefix forward call.
    core_model=policy.model
    lm=core_model.paligemma_with_expert.paligemma.model.language_model
    original_embed=core_model.embed_prefix
    original_forward=lm.forward
    captured={}
    def embed(*args,**kwargs):
        out=original_embed(*args,**kwargs)
        captured['mask']=out[1]
        return out
    def forward(*args,**kwargs):
        out=original_forward(*args,**kwargs)
        h=out.last_hidden_state.float()
        mask=captured['mask']
        assert h.shape[:2]==mask.shape
        n=cfg.tokenizer_max_length
        assert h.shape[1]>n
        pooled=[]
        for x,m in ((h[:,:-n],mask[:,:-n]),(h[:,-n:],mask[:,-n:])):
            pooled.append((x*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True).clamp_min(1))
        captured['feature']=torch.cat(pooled,dim=-1).cpu().numpy()[0]
        return out
    core_model.embed_prefix=embed
    lm.forward=forward
    for ep in sorted(groups):
        g=groups[ep]; assert len(g)>=50
        for j in np.linspace(0,len(g)-50,5,dtype=int):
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
            assert 'feature' in captured
            V.append(captured.pop('feature'))
            blank=dict(batch)
            for key in keys[:2]: blank[key]=torch.zeros_like(batch[key])
            policy.reset()
            with torch.inference_mode(): policy.predict_action_chunk(blank,noise=noise.clone())
            ABL.append(captured.pop('feature'))
            target=np.asarray([r['action'] for r in g[j:j+50]],dtype=float)
            assert target.shape==(50,6) and np.isfinite(target).all()
            X.append(arr); S.append(state); Y.append(target); E.append(ep)
        print('FEATURE_PROGRESS',len(E),'/375',flush=True)
    X,S,Y,E,V,ABL=map(np.asarray,(X,S,Y,E,V,ABL)); tr=np.isin(E,list(train)); te=~tr
    assert len(E)==375 and np.isfinite(V).all() and np.isfinite(ABL).all()
    np.savez_compressed(O/'features.npz',raw=X,state=S,target=Y,episode=E,visual=V,blank=ABL)
    mark('FEATURE_EXTRACTION_COMPLETE',sample_count=len(E),feature_dim=V.shape[-1],peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
    del policy,core_model,lm,original_embed,original_forward; gc.collect(); torch.cuda.empty_cache()
    # Fit PCA on training real images only; apply identical transform to blank images.
    mu=V[tr].mean(0); _,_,vt=np.linalg.svd(V[tr]-mu,full_matrices=False)
    basis=vt[:32].T; real=(V-mu)@basis; blank=(ABL-mu)@basis
    scale=np.maximum(real[tr].std(0),1e-6)
    real=real/scale; blank=blank/scale
    features={'state':np.c_[S,np.zeros_like(real)],'visual':np.c_[S,real],'blank':np.c_[S,blank]}
    Z=norm(Y,al,ah).reshape(len(E),-1)
    metrics={}; predictions={}
    for name,f in features.items():
        f=torch.tensor(f,dtype=torch.float32); y=torch.tensor(Z,dtype=torch.float32)
        runs=[]; preds=[]
        for seed in (41507,41508,41509):
            torch.manual_seed(seed)
            net=torch.nn.Sequential(torch.nn.Linear(f.shape[1],128),torch.nn.GELU(),torch.nn.Linear(128,128),torch.nn.GELU(),torch.nn.Linear(128,300))
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
            for epoch in range(100):
                net.train(); opt.zero_grad(); loss=torch.nn.functional.l1_loss(net(f[tr]),y[tr]); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): p=net(f).numpy().reshape(-1,50,6)
            err=np.abs(p-norm(Y,al,ah))/2
            runs.append(float(err[te].mean())); preds.append(p)
            torch.save(net.state_dict(),O/f'{name}_{seed}.pt')
        predictions[name]=np.mean(preds,axis=0)
        metrics[name]={'seed_mae':runs,'mean_seed_mae':float(np.mean(runs)),'ensemble_mae':float((np.abs(predictions[name][te]-norm(Y[te],al,ah))/2).mean())}
        print('ADAPTER_COMPLETE',name,metrics[name],flush=True)
    # Inference-only image removal with the same trained visual model.
    ablated=[]
    for seed in (41507,41508,41509):
        net=torch.nn.Sequential(torch.nn.Linear(features['visual'].shape[1],128),torch.nn.GELU(),torch.nn.Linear(128,128),torch.nn.GELU(),torch.nn.Linear(128,300))
        net.load_state_dict(torch.load(O/f'visual_{seed}.pt',map_location='cpu',weights_only=True));net.eval()
        with torch.no_grad(): ablated.append(net(torch.tensor(features['blank'],dtype=torch.float32)).numpy().reshape(-1,50,6))
    metrics['visual_test_blank']={'ensemble_mae':float((np.abs(np.mean(ablated,axis=0)[te]-norm(Y[te],al,ah))/2).mean())}
    np.savez_compressed(O/'adapter_transform.npz',mean=mu,basis=basis,scale=scale,state_q01=sl,state_q99=sh,action_q01=al,action_q99=ah)
    better=metrics['visual']['ensemble_mae']<min(metrics[k]['ensemble_mae'] for k in ('state','blank','visual_test_blank'))
    mark('ADAPTER_EVALUATION_COMPLETE',metrics=metrics,visual_beats_controls=bool(better),test_reused=True,backbone_frozen=True,embodiment_alignment_verified=False,physics_steps=0)
except Exception as e:
    R.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); save(); traceback.print_exc(); sys.exit(1)
