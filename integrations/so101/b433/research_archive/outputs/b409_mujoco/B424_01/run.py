"""B424.01: frozen PI05 feature and adapter transfer probe. No simulator, training or action dispatch."""
import os, sys, json, io, gc, hashlib, zipfile, tempfile, traceback
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE')=='0.0'
assert not any(k in os.environ for k in ('SO101_HARDWARE_CONNECT_APPROVED','SO101_HARDWARE_SETUP_APPROVED','SO101_HARDWARE_TORQUE_APPROVED','SO101_HARDWARE_APPROVED','HARDWARE_APPROVED'))
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'): os.environ[k]='1'
sys.path.insert(0,str(Path.home()/'Downloads/lerobot061-src/src'))
B=Path.cwd()/'outputs/b409_mujoco'; O=Path(tempfile.mkdtemp(prefix='B424_01_',dir=B))
P=Path('/media/pc-workzl/软件/EmbodiedAI/models/pi05_base')
R=dict(stage='B424.01',status='BLOCKED',hardware=False,active_scale=0.0,physics_steps=0,training=False,action_dispatched=False,results=[])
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
    final=archive('B423_06_FINAL_EVIDENCE','303218a6a4591edcf4e5a238ff0f7e1abaa2823a2fda5e2150b83f6dd06cc5bc')
    with zipfile.ZipFile(final) as z:
        assert z.testzip() is None
        rows=json.loads(z.read('MANIFEST.json')); assert len(rows)==31
        for r in rows:
            b=z.read(r['archive']); assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
        names=[n for n in z.namelist() if n.endswith('/B423_05_1_RESULTS.zip') or n=='B423_05_1_RESULTS.zip']; assert len(names)==1,names
        source=z.read(names[0]); assert hashlib.sha256(source).hexdigest()=='6a4244d658c28a2dc3a7819c872afcd1b3bb47c023261bbe3c4a2e1a6e7d8b99'
    R['verified_b423_manifest_files']=31
    a=B/'B415_07'; transform=a/'adapter_transform.npz'
    files=[transform]+[a/f'{kind}_{seed}.pt' for kind in ('state','visual') for seed in (41507,41508,41509)]
    expected_hashes={'state_41508.pt': '32dc69dce859b5cb4542eac6e3d57fa101b1b807b12b06ee55a22f0c312f6612', 'visual_41509.pt': 'd613c1daa51aad940edef914e1b8f4d856a322c873f7e2c431659223111f3065', 'visual_41508.pt': '100ee736d341be8e1ffbc3cfe1428c5e276193dc205e23da1c5f95fa1dd31aa1', 'state_41507.pt': 'aac825ce405298cda53bf38fe73c4fbc7d707d246e8873fd6cd65070a5478171', 'visual_41507.pt': '3d64380669d7ece5c496f26ff487b5509c6b08a75f398095849a4f63980f3062', 'adapter_transform.npz': 'ee11af945b24d8271764da5ba3a3437aeb775d352f0c9edce865f6f5a321525f', 'state_41509.pt': '75505d047b3dfa24ca02119cfc50fa6114e665f463e966e46dac4f7fb6c02c94'}
    for p in files:
        assert sha(p)==expected_hashes[p.name],p
        protected[p]=expected_hashes[p.name]
    for p in (P/'config.json',P/'model.safetensors'): protected[p]=sha(p)
    import torch, numpy as np
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from lerobot.configs import PreTrainedConfig, PolicyFeature, FeatureType
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    from lerobot.utils.constants import OBS_STATE, ACTION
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
    tok=AutoTokenizer.from_pretrained('/media/pc-workzl/软件/EmbodiedAI/huggingface/hub/models--google--paligemma-3b-pt-224/snapshots/35e4f46485b4d07967e7e9935bc3786aad50687c',local_files_only=True,padding_side='right')
    assert len(keys)>=2 and cfg.chunk_size==50 and cfg.max_action_dim==32
    with np.load(transform,allow_pickle=False) as t:
        tr={k:t[k].copy() for k in t.files}
    sl,sh,al,ah=[tr[k] for k in ('state_q01','state_q99','action_q01','action_q99')]
    assert np.all(sh>sl) and np.all(ah>al)
    nets={}
    for kind in ('state','visual'):
        nets[kind]=[]
        for seed in (41507,41508,41509):
            net=torch.nn.Sequential(torch.nn.Linear(38,128),torch.nn.GELU(),torch.nn.Linear(128,128),torch.nn.GELU(),torch.nn.Linear(128,300))
            net.load_state_dict(torch.load(a/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True)); net.eval(); nets[kind].append(net)
    def adapt(kind,state,feature):
        f=(feature-tr['mean'])@tr['basis']/tr['scale'] if kind=='visual' else np.zeros(32)
        x=torch.tensor(np.r_[state,f],dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode(): y=np.mean([n(x).numpy().reshape(50,6) for n in nets[kind]],axis=0)
        return (y+1)*.5*(ah-al)+al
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
    arrays={}
    tasks={'LEFT':'Place the object in the left container.','RIGHT':'Place the object in the right container.'}
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        assert z.testzip() is None
        prior=json.loads(z.read('SUMMARY.json')); assert prior['pass_count']==4 and prior['frozen_unchanged']
        inputs={}
        for ep in (18,37,56,74):
            with np.load(io.BytesIO(z.read(f'EP{ep}_INPUT.npz')),allow_pickle=False) as n: inputs[ep]={k:n[k].copy() for k in n.files}
        for ep in inputs:
            x=inputs[ep]; physical=x['state']; state_raw=2*(physical-sl)/(sh-sl)-1; state=np.clip(state_raw,-1,1)
            assert state.shape==(6,) and np.isfinite(state).all()
            bins=np.digitize(state,np.linspace(-1,1,257)[:-1])-1
            for task_id,task in tasks.items():
                prompt=f'Task: {task}, State: '+' '.join(map(str,bins))+';\nAction: '
                enc=tok([prompt],padding='max_length',max_length=cfg.tokenizer_max_length,truncation=True,return_tensors='pt')
                assert len(tok(prompt,add_special_tokens=True)['input_ids'])<=cfg.tokenizer_max_length,'PROMPT_TRUNCATED'
                for condition in ('RGB','BLANK','WRIST_BLANK','FRONT_BLANK','SHUFFLED','RGB_REPEAT'):
                    batch={OBS_STATE:torch.tensor(state,dtype=torch.float32,device='cuda').unsqueeze(0),OBS_LANGUAGE_TOKENS:enc['input_ids'].to('cuda'),OBS_LANGUAGE_ATTENTION_MASK:enc['attention_mask'].bool().to('cuda')}
                    other=inputs[{18:37,37:56,56:74,74:18}[ep]]
                    for key,cam in zip(keys[:2],('front','wrist')):
                        im=(other if condition=='SHUFFLED' else x)[cam]; assert im.shape==(480,640,3) and im.dtype==np.uint8
                        if condition=='BLANK' or condition==cam.upper()+'_BLANK': im=np.zeros_like(im)
                        batch[key]=torch.from_numpy(im).permute(2,0,1).unsqueeze(0).float().to('cuda')/255
                    noise=torch.randn((1,50,32),generator=torch.Generator(device='cuda').manual_seed(42401),device='cuda',dtype=torch.float32)
                    captured.clear(); policy.reset()
                    with torch.inference_mode(): raw=policy.predict_action_chunk(batch,noise=noise).float().cpu().numpy()[0]
                    feature=captured.pop('feature'); assert raw.shape==(50,32) and feature.shape==(4096,) and np.isfinite(raw).all() and np.isfinite(feature).all()
                    visual=adapt('visual',state,feature); base=adapt('state',state,feature)
                    assert np.isfinite(visual).all() and np.isfinite(base).all()
                    tag=f'EP{ep}_{task_id}_{condition}'
                    for name,val in [('raw',raw),('feature',feature),('visual',visual),('state',base)]: arrays[tag+'_'+name]=val
                    R['results'].append(dict(ep=ep,task=task_id,condition=condition,input_state_outside_quantiles=int(np.sum(abs(state_raw)>1)),input_state_normalized_raw=state_raw.tolist(),adapter_outside_action_quantiles=int(np.sum((visual<al)|(visual>ah))),adapter_first_action=visual[0].tolist()))
                    print(tag,'PASS',flush=True)
    comparisons=[]
    for ep in inputs:
        for task in tasks:
            prefix=f'EP{ep}_{task}_'; ref=prefix+'RGB'; row=dict(ep=ep,task=task)
            for condition in ('BLANK','WRIST_BLANK','FRONT_BLANK','SHUFFLED','RGB_REPEAT'):
                row[condition]={k:float(np.max(np.abs(arrays[ref+'_'+k]-arrays[prefix+condition+'_'+k]))) for k in ('raw','feature','visual','state')}
            comparisons.append(row)
    R['comparisons']=comparisons
    R['language_contrasts']=[dict(ep=ep,**{k:float(np.max(np.abs(arrays[f'EP{ep}_LEFT_RGB_{k}']-arrays[f'EP{ep}_RIGHT_RGB_{k}']))) for k in ('raw','feature','visual','state')}) for ep in inputs]
    np.savez_compressed(O/'CANDIDATES.npz',**arrays)
    mark('PI05_SHADOW_PROBE_COMPLETE',cases=len(R['results']),peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,scope='candidate only; adapter output in original dataset units, no joint mapping or correctness labels')
except Exception as e:
    R.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); traceback.print_exc()
finally:
    R['frozen_unchanged']=bool(protected) and all(p.is_file() and sha(p)==h for p,h in protected.items())
    if not R['frozen_unchanged']: R['status']='FROZEN_INTEGRITY_FAIL'
    save()
    out=Path.home()/'B424_01_RESULTS.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for p in O.iterdir(): z.write(p,p.name)
        z.write(__file__,'run.py')
    print('FINAL',R['status'],out,flush=True)
