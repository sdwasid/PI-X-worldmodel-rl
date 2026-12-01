"""B424.02.2: frozen PI05 feature extraction for aligned expert data. No physics steps or training."""
import os, sys, json, io, gc, hashlib, zipfile, tempfile, traceback
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE')=='0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'): os.environ[k]='1'
sys.path.insert(0,str(Path.home()/'Downloads/lerobot061-src/src'))
B=Path.cwd()/'outputs/b409_mujoco'; O=Path(tempfile.mkdtemp(prefix='B424_02_2_',dir=B))
P=Path('/media/pc-workzl/软件/EmbodiedAI/models/pi05_base')
R=dict(stage='B424.02.2',status='BLOCKED',hardware=False,active_scale=0.0,physics_steps=0,training=False,action_dispatched=False,results=[])
protected={}
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hash_legacy(f)
def hash_legacy(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def archive(stem,digest):
    for folder in (Path.home(),Path.home()/'Downloads',B/'B423_06',B/'B422_09'):
        for p in folder.glob(stem+'*.zip'):
            if sha(p)==digest: protected[p]=digest; return p
    raise RuntimeError('MISSING_OR_HASH_MISMATCH '+stem)
def save(): (O/'SUMMARY.json').write_text(json.dumps(R,indent=2,ensure_ascii=False))
def mark(status,**kw):
    R.update(status=status,**kw); save(); print(status,flush=True)
try:
    data=archive('B424_02_1_RESULTS','30ac206a7b472068596d9c80d7242ebcac48b587a19637e50bec7aa881136450')
    final=archive('B423_06_FINAL_EVIDENCE','303218a6a4591edcf4e5a238ff0f7e1abaa2823a2fda5e2150b83f6dd06cc5bc')
    with zipfile.ZipFile(final) as f:
        rows=json.loads(f.read('MANIFEST.json')); assert len(rows)==31
        for r in rows:
            b=f.read(r['archive']); assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
    R['verified_b423_files']=31
    transform=B/'B415_07/adapter_transform.npz'
    assert sha(transform)=='ee11af945b24d8271764da5ba3a3437aeb775d352f0c9edce865f6f5a321525f'
    protected[transform]=sha(transform)
    for p in (P/'config.json',P/'model.safetensors'): protected[p]=sha(p)
    import mujoco
    from PIL import Image
    import torch, numpy as np
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from lerobot.configs import PreTrainedConfig, PolicyFeature, FeatureType
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    from lerobot.utils.constants import OBS_STATE, ACTION
    tok=AutoTokenizer.from_pretrained('/media/pc-workzl/软件/EmbodiedAI/huggingface/hub/models--google--paligemma-3b-pt-224/snapshots/35e4f46485b4d07967e7e9935bc3786aad50687c',local_files_only=True,padding_side='right')
    assert P.is_dir()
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
    assert len(keys)>=2 and cfg.chunk_size==50 and cfg.max_action_dim==32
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
    with np.load(transform,allow_pickle=False) as t:
        sl,sh=t['state_q01'].copy(),t['state_q99'].copy()
    assert sl.shape==(6,) and np.all(sh>sl)
    allrows=[]
    with zipfile.ZipFile(data) as z:
        rows=json.loads(z.read('MANIFEST.json')); assert len(rows)==500
        for r in rows:
            b=z.read(r['archive']); assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
        R['verified_dataset_files']=len(rows)
        inputs={}
        for ep in (18,37,56,74):
            with np.load(io.BytesIO(z.read(f'EP{ep}/ALIGNED.npz')),allow_pickle=False) as n:
                inputs[ep]={k:n[k].copy() for k in n.files}
        for ep,x in inputs.items():
            mp=B/'B410_1'/f'EP{ep:02d}_LIVE_MODEL.mjb'
            assert sha(mp)==str(x['model_sha256'].item())
            protected[mp]=sha(mp)
            m=mujoco.MjModel.from_binary_path(str(mp))
            gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,'gripper')
            assert gid>=0 and m.actuator_ctrllimited[gid]
            lo,hi=m.actuator_ctrlrange[gid]; assert hi>lo
            ids=x['sample_indices']; physical=np.rad2deg(x['state_rad'][ids]).astype(np.float32)
            physical[:,5]=np.clip((x['state_rad'][ids,5]-lo)/(hi-lo)*100,0,100)
            rawstate=2*(physical-sl)/(sh-sl)-1; state=np.clip(rawstate,-1,1)
            assert np.isfinite(state).all()
            task=str(x['task'].item())
            feats={k:[] for k in ('RGB','BLANK','SHUFFLED')}
            raws=[]
            other_ep={18:37,37:56,56:74,74:18}[ep]
            other_ids=inputs[other_ep]['sample_indices']
            def image(e,i,cam):
                a=np.asarray(Image.open(io.BytesIO(z.read(f'EP{e}/{cam}/{int(i):05d}.png'))).convert('RGB')).copy()
                assert a.shape==(480,640,3)
                return a
            for j,i in enumerate(ids):
                bins=np.digitize(state[j],np.linspace(-1,1,257)[:-1])-1
                prompt=f'Task: {task}, State: '+' '.join(map(str,bins))+';\nAction: '
                enc=tok([prompt],padding='max_length',max_length=cfg.tokenizer_max_length,truncation=True,return_tensors='pt')
                assert len(tok(prompt,add_special_tokens=True)['input_ids'])<=cfg.tokenizer_max_length
                # Deterministic cross-episode image mismatch; preserve current state and language.
                oi=other_ids[round(j*(len(other_ids)-1)/max(1,len(ids)-1))]
                for cond in feats:
                    batch={OBS_STATE:torch.tensor(state[j],dtype=torch.float32,device='cuda').unsqueeze(0),OBS_LANGUAGE_TOKENS:enc['input_ids'].to('cuda'),OBS_LANGUAGE_ATTENTION_MASK:enc['attention_mask'].bool().to('cuda')}
                    for key,cam in zip(keys[:2],('front','wrist')):
                        im=image(other_ep,oi,cam) if cond=='SHUFFLED' else image(ep,i,cam)
                        if cond=='BLANK': im=np.zeros_like(im)
                        batch[key]=torch.from_numpy(im).permute(2,0,1).unsqueeze(0).float().to('cuda')/255
                    noise=torch.randn((1,50,32),generator=torch.Generator(device='cuda').manual_seed(42401),device='cuda',dtype=torch.float32)
                    captured.clear(); policy.reset()
                    with torch.inference_mode(): raw=policy.predict_action_chunk(batch,noise=noise).float().cpu().numpy()[0]
                    feature=captured.pop('feature')
                    assert raw.shape==(50,32) and feature.shape==(4096,) and np.isfinite(raw).all() and np.isfinite(feature).all()
                    feats[cond].append(feature)
                    if cond=='RGB': raws.append(raw)
                allrows.append(dict(ep=ep,index=int(i),phase=str(x['phase'][i]),outside=int(np.sum(abs(rawstate[j])>1)),rgb_blank_l2=float(np.linalg.norm(feats['RGB'][-1]-feats['BLANK'][-1])),rgb_shuffle_l2=float(np.linalg.norm(feats['RGB'][-1]-feats['SHUFFLED'][-1])),shuffle_ep=other_ep,shuffle_index=int(oi)))
                R['completed_samples']=len(allrows)
                if j%10==0 or j==len(ids)-1: print('EP',ep,'SAMPLE',j+1,'/',len(ids),flush=True)
            np.savez_compressed(O/f'EP{ep}_FEATURES.npz',episode=ep,sample_indices=ids,feature_rgb=np.asarray(feats['RGB']),feature_blank=np.asarray(feats['BLANK']),feature_shuffled=np.asarray(feats['SHUFFLED']),raw_rgb=np.asarray(raws),state_rad=x['state_rad'][ids],velocity_rad_s=x['velocity_rad_s'][ids],previous_ctrl_rad=x['previous_ctrl_rad'][ids],phase=x['phase'][ids],action_chunk_rad=x['action_chunk_rad'],chunk_valid=x['chunk_valid'],prompt_state_raw=rawstate,prompt_state=state,task=x['task'],dt_s=x['dt_s'])
    R['results']=allrows
    assert len(allrows)==247
    mark('FEATURE_DATASET_PASS',samples=247,inferences=741,peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,scope='right placement only; frozen historical prompt normalization; no fitted transform or adapter')
except Exception as e:
    R.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    R['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p)==h for p,h in protected.items())
    if not R['frozen_unchanged']: R['status']='FROZEN_INTEGRITY_FAIL'
    save()
    out=Path.home()/'B424_02_2_RESULTS.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for p in O.iterdir(): z.write(p,p.name)
        z.write(__file__,'run.py')
    print('FINAL',R['status'],out,flush=True)
