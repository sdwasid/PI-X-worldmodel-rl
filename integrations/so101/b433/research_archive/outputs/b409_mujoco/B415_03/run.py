"""Offline PI05 checkpoint and real simulated image inference probe; no physics or hardware actions."""
import os, json, time, traceback, sys, gc
from pathlib import Path
assert os.environ.get('ACTIVE_SCALE') == '0.0' and not os.environ.get('HARDWARE_APPROVED')
for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'): os.environ[k]='1'
B=Path.cwd()/'outputs/b409_mujoco'; O=B/'B415_03'; O.mkdir(parents=True,exist_ok=True)
P=Path('/media/pc-workzl/软件/EmbodiedAI/models/pi05_base')
R={'stage':'B415.03','status':'STARTED','active_scale':0.0,'hardware':False,'physics_steps':0,'scope':'base checkpoint normalized-action inference probe; no SO101 normalization calibration or deployment','probes':[]}
def save():
    p=O/'B415_03_FINAL.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(R,indent=2,ensure_ascii=False)); t.replace(p)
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
    # Render an existing EP18 snapshot directly, with no simulation step.
    m=mujoco.MjModel.from_binary_path(str(B/'B410_1/EP18_LIVE_MODEL.mjb')); d=mujoco.MjData(m)
    with np.load(B/'B410_1/EP18_STEP90.npz') as snap:
        d.qpos[:]=snap['qpos']; d.qvel[:]=snap['qvel']; d.ctrl[:]=snap['ctrl']
    mujoco.mj_forward(m,d)
    names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
    ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in names]; assert min(ids)>=0
    lo,hi=m.jnt_range[ids].T; assert np.all(hi>lo)
    q=d.qpos[m.jnt_qposadr[ids]].copy(); state=np.clip(2*(q-lo)/(hi-lo)-1,-1,1)
    # Joint-range normalization is a probe only, not the pretrained dataset normalization.
    bins=np.digitize(state,np.linspace(-1,1,257)[:-1])-1
    images={}
    with mujoco.Renderer(m,height=480,width=640) as renderer:
        for key,cam in zip(keys[:2],('front_cam','wrist_cam')):
            renderer.update_scene(d,camera=cam); im=renderer.render().copy(); assert im.shape==(480,640,3)
            images[key]=torch.from_numpy(im).permute(2,0,1).unsqueeze(0).float().to('cuda')/255
    mark('DUAL_VISION_PASS',camera_mapping=dict(zip(keys[:2],('front_cam','wrist_cam'))),state_normalization='joint range probe only',state_dim=6)
    generator=torch.Generator(device='cuda').manual_seed(41503)
    noise=torch.randn((1,cfg.chunk_size,cfg.max_action_dim),generator=generator,device='cuda',dtype=torch.float32)
    outputs=[]
    for task in ('Pick up the object and place it on the right.','Pick up the object and place it on the left.'):
        prompt=f'Task: {task}, State: '+ ' '.join(map(str,bins))+';\nAction: '
        enc=tok([prompt],padding='max_length',max_length=cfg.tokenizer_max_length,truncation=True,return_tensors='pt')
        batch={**images,OBS_STATE:torch.tensor(state,dtype=torch.float32,device='cuda').unsqueeze(0),OBS_LANGUAGE_TOKENS:enc['input_ids'].to('cuda'),OBS_LANGUAGE_ATTENTION_MASK:enc['attention_mask'].bool().to('cuda')}
        policy.reset(); torch.cuda.synchronize(); start=time.monotonic()
        with torch.inference_mode(): a=policy.predict_action_chunk(batch,noise=noise.clone())
        torch.cuda.synchronize(); arr=a.float().cpu().numpy(); assert arr.shape==(1,cfg.chunk_size,cfg.max_action_dim) and np.isfinite(arr).all()
        outputs.append(arr); np.save(O/f'action_{len(outputs)}.npy',arr)
        R['probes'].append({'task':task,'shape':list(arr.shape),'six_dim_slice_shape':list(arr[:,:,:6].shape),'seconds':time.monotonic()-start,'first_six_normalized':arr[0,0,:6].tolist()}); save(); print('INFERENCE_PASS',task,flush=True)
    diff=float(np.max(np.abs(outputs[0]-outputs[1]))); mark('PI05_OFFLINE_INFERENCE_PASS',language_max_difference=diff,language_difference_pass=diff>1e-6,peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,action_adapter='first six normalized coordinates only; physical semantics and normalization not verified')
except Exception as e:
    R.update(status='BLOCKED',error=repr(e),traceback=traceback.format_exc()); save(); traceback.print_exc(); sys.exit(1)
