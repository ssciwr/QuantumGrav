"""E0046: E0044's recipe (E0042's third zero-initialized neighbor-residual pass second.neighbor_residual_third, 16x32, in the single Adam group; E0038's pool, stream and orientation) extended to 138,240 updates (720 passes of 192 batches), validation every 96 updates, 1,441 looks.
Copied from E0044/run_experiment.py (sha 82301f2e...); changes: 138,240-update budget and 96-update looks, prefix gate at look 720 against E0044 (candidate looks 0-720 against E0044 looks 0,2,...,1440), E0044 raw as the single locked control, truncation arm (earliest raw-NLL minimum within looks 0-720), F1-curve slope over looks 960-1440, launch-specific output paths, non_evidential marker in smoke summaries, E0046 labels."""
import argparse, csv, glob, hashlib, importlib.util, json, multiprocessing, os, struct, sys, time, types
import torch.nn.functional as F
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook as _regpre

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
RUNNER="run_experiment.py"
EXPERIMENT_ID="E0046"; PLAN_SHA="e1213a331dd631e9fff14f4a400b462963828f98ef04dc3bf50e1ed5a8a442df"; GEN_SHA="d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3"
E38_MANIFEST="41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498"; E38_RAW_CK={7:"cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8",17:"7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481"}; E38_RAW_EP={7:1428,17:1383}; E38_RAW_REF={7:(.60,.9002167508006096),17:(.55,.9055872308090329)}; LOCK_CUT={7:.55,17:.55}; CURVE_STEP=12; THIRD="second.neighbor_residual_third"; DATA02_MANIFEST="4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d"; PREFIX_UPDATES=69120; E38_TOTAL=34560; E42_MANIFEST="d170d026aa7be0179da0da0da722723c759d6bdd9dc7a64a8434cee436fec169"; E42_RAW_EP={7:1280,17:1409}; E42_RAW_CUT={7:.59,17:.58}
E44_MANIFEST="34a4902067a48ab6aa35805037032ec615f5b8b8dffda0ee338fed1c8e8548f0"; E44_RAW_CK={7:"7ab11eceed6b0b07d826b562903988259d5603243d79375b03e80456903d730d",17:"8a9465e814f18489b3158fbaaec45c0dca7a3c5a853718ecfbc15d66642515bc"}; E44_RAW_EP={7:1342,17:1406}; E44_RAW_REF={7:(.55,.9089860245585442),17:(.55,.9124308479949832)}; E44_TOTAL=69120; REF_EVERY=48; EQ_EVERY=48; EQ_UPDATES=48; TRUNC_MAX=720; SLOPE_FIRST=960
E33_MANIFEST="bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98"
E33_RUNNER="d42c31b74d0e658e0f6ecb48f431944758e365e00b56c11d4400f5c5ddd9a562"
E33_RAW_CK={7:"a5907a2f59541461b86f3252ca1383f9a81cd8f365f4cb17fb6164429b1c800b",17:"ad76361a56d6951d404f4d9cd24cd8e49149bb6aeceee130fbff6bb5f98ff2d0"}
E33_RAW_EP={7:1425,17:1434}; E33_RAW_REF={7:(.60,.8941283617168665),17:(.56,.8956108475103974)}
GEN_PATH=HERE.parent/'E0033'/'generate.jl'
E19_MANIFEST="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
E23_MANIFEST="1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6"
E32_MANIFEST={7:"2568e1215805384c0bb4011d5efc4919292cac4cd6cb8e4e3866f52ab8021ad0",17:"149cf763253fb057de9cadffac998eeb9ef52100d845a38cda69384c643d244b"}
E32_ATT={7:"attempt-01",17:"attempt-02"}
E32_RAW_CK={7:"0e773bc43c8e629d46104165f18f8a991b9ad50f2030b104ef777b1e59930bdf",17:"2d3a67bccb24639e86e7d5e2dee27ce8c1df717c90a024bab505d52791d98848"}
E32_RAW_EP={7:1402,17:1415}; E32_RAW_REF={7:(.55,.8850148404017091),17:(.56,.8809924004599452)}
EPOCHS32=1440; TOTAL_UPDATES=138240; LR0=1e-3; ATOMS=64; EVERY=96; EVERY_GATE=24; BATCH=32; NPOOL33=3072; NPOOL=6144; NPILOT=384; NNEW=2688; NNEW2=3072; SEED02=102688; PASS_BATCHES=192; PASSES=720; DATA01_MANIFEST="b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e"
SEEDS=(7,17)
REF23={7:(.56,.8632742138579488),17:(.56,.8544828649610281)}
CK23={7:"c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee",17:"cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9"}
EP23={7:60,17:59}
DECAY=.99
REF19={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
CK19={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
COEF=.25
PERM_SEED=20261204
BLOCKS=((600,720),(1320,1440))
SMOKE=bool(os.environ.get('E0046_SMOKE'))
if SMOKE:   # non-evidential end-to-end smoke test: 768 updates (4 passes, original/dual/original/dual), looks every 96 (9 looks), prefix gate at update 384 (look 4 vs E0044 look 8), truncation window looks 0-4
    TOTAL_UPDATES=768; PREFIX_UPDATES=384; CURVE_STEP=4; PASSES=4; BLOCKS=((2,4),(6,8)); TRUNC_MAX=4; SLOPE_FIRST=4
NLOOK=TOTAL_UPDATES//EVERY+1
ARMS=('E0044_raw','raw','ema','trunc')
def install_third_neighbor_residual(model):
    """Same construction as install_second_neighbor_residual (E0019), third pass: z + F.linear(cat(incoming@z, outgoing@z), neighbor_residual_third), z = two-pass encoder output."""
    model.second.register_parameter("neighbor_residual_third", torch.nn.Parameter(torch.zeros((16, 32))))
    original = model.encode
    def encode_with_third_neighbor_residual(self, features, incoming, outgoing):
        z = original(features, incoming, outgoing)
        messages = torch.cat((incoming @ z, outgoing @ z), dim=-1)
        return z + F.linear(messages, self.second.neighbor_residual_third)
    model.encode = types.MethodType(encode_with_third_neighbor_residual, model)
    return model

def adam_factory(params): return torch.optim.Adam(params,lr=LR0,betas=(.9,.999),eps=1e-8,weight_decay=0)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

class LRLog:
    """Records optimizer type, group count, rate and decay on every step (observation only)."""
    def __init__(self): self.lrs=[]; self.wds=[]; self.types=set(); self.groups=set(); self.handle=None
    def hook(self,optimizer,args,kwargs):
        self.types.add(type(optimizer)); self.groups.add(len(optimizer.param_groups)); self.lrs.append([g['lr'] for g in optimizer.param_groups]); self.wds.append([g['weight_decay'] for g in optimizer.param_groups])
    def __enter__(self): self.handle=_regpre(self.hook); return self
    def __exit__(self,*e): self.handle.remove()

class EMA:
    """Exponential moving average of trainable params; lazy update (applied before next use), no RNG."""
    def __init__(self,model,names): self.model=model; self.names=names; self.ema=None; self.pending=False; self.updates=0
    def params(self): d=dict(self.model.named_parameters()); return {n:d[n] for n in self.names}
    def start(self): self.ema={n:p.detach().clone() for n,p in self.params().items()}
    def sync(self):
        if self.pending:
            with torch.no_grad():
                for n,p in self.params().items(): self.ema[n].mul_(DECAY).add_(p.detach(),alpha=1-DECAY)
            self.pending=False; self.updates+=1
    def evaluate(self,fn):
        ps=self.params(); raw={n:p.detach().clone() for n,p in ps.items()}
        with torch.no_grad():
            for n,p in ps.items(): p.copy_(self.ema[n])
        try: return fn()
        finally:
            with torch.no_grad():
                for n,p in ps.items(): p.copy_(raw[n])
    def state(self):
        st={k:v.detach().clone() for k,v in self.model.state_dict().items()}
        for n,v in self.ema.items(): st[n]=v.clone()
        return st

def edge_lists(cover): return [sorted((int(u),int(v)) for u,v in g.nonzero().tolist()) for g in cover]
def dual_edges(edges): return sorted((ATOMS-1-v,ATOMS-1-u) for u,v in edges)
def fingerprint(edges):
    h=hashlib.sha256(f"{ATOMS}:".encode())
    for p,c in edges: h.update(f"{p},{c};".encode())
    return h.hexdigest()
def tensor_from_edges(lists):
    out=torch.zeros(len(lists),ATOMS,ATOMS,dtype=torch.bool)
    for i,e in enumerate(lists):
        for u,v in e: out[i,u,v]=True
    return out
def read_links(path):
    """Parse the generator's little-endian Int32 binary into sorted per-graph edge lists."""
    b=Path(path).read_bytes(); count,n,seed=struct.unpack_from('<iii',b,0); off=12; graphs=[]
    for _ in range(count):
        k,=struct.unpack_from('<i',b,off); off+=4; graphs.append(sorted(struct.iter_unpack('<ii',b[off:off+8*k]))); off+=8*k
    assert off==len(b) and n==ATOMS
    return count,n,seed,graphs

def crossfit(G,perm):
    A,B=perm[:32],perm[32:]
    ia=int(np.argmax(G[:,A].mean(axis=1))); ib=int(np.argmax(G[:,B].mean(axis=1)))
    cf=np.empty(64); cf[B]=G[ia,B]; cf[A]=G[ib,A]
    return cf,ia,ib
def loo(G):
    out=np.empty(64); sel=[]
    for i in range(64):
        keep=np.arange(64)!=i; k=int(np.argmax(G[:,keep].mean(axis=1))); out[i]=G[k,i]; sel.append(k)
    return out,sel

# ---------------- process pool for threshold grids ----------------
_POOL={}
def _grid_job(pc):
    torch.set_num_threads(1)
    with torch.no_grad():
        return pc,_POOL['metrics'](_POOL['rollout'](_POOL['model'],_POOL['res'],pc/100).unsqueeze(1),_POOL['target'])['f1'][:,0].double().numpy()
def grid_seq(S,model,res,target):
    Gm=np.empty((99,64))
    with torch.no_grad():
        for pc in range(1,100): Gm[pc-1]=S.metrics(S.rollout(model,res,pc/100).unsqueeze(1),target)['f1'][:,0].double().numpy()
    return Gm
def grid_pool(S,model,res,target,workers):
    _POOL.update(model=model,res=res,target=target,metrics=S.metrics,rollout=S.rollout)
    with multiprocessing.get_context('fork').Pool(workers) as p: rows=p.map(_grid_job,range(1,100),chunksize=1)
    Gm=np.empty((99,64))
    for pc,v in rows: Gm[pc-1]=v
    return Gm
def grid_stacked(S,model,res,target,device='cpu'):
    """All 99 thresholds as one stacked 6,336-row batch (benchmark only)."""
    th=torch.arange(1,100,dtype=torch.float32)/100
    resS=res.repeat(99,1,1); acc=th.repeat_interleave(64).view(-1,1,1).expand(-1,ATOMS,ATOMS).contiguous()
    m=model
    if device!='cpu': m=model.to(device); resS=resS.to(device); acc=acc.to(device)
    with torch.no_grad(): pred=S.rollout(m,resS,acc)
    pred=pred.cpu(); out=S.metrics(pred.unsqueeze(1),target.repeat(99,1,1))['f1'][:,0].double().numpy().reshape(99,64)
    if device!='cpu': model.to('cpu')
    return out

# ---------------- training loop over a pool (copies e0002.fit's update semantics) ----------------
def fit_pool(S,model,seed,N,total_updates,every,train_fn,val_fn,internal=None,source_state=None,log_every=120,optimizer_factory=None,before_step=None,boundary_check=None,after_step=None,at_end=None):
    e0002=S.e0002; trainable=e0002.HEAD+e0002.ENCODER
    model.requires_grad_(False); params=[]
    for name,value in model.named_parameters():
        if name.startswith(trainable): params.append(value.requires_grad_(True))
    optimizer=(optimizer_factory or (lambda ps: torch.optim.Adam(ps,lr=e0002.LEARNING_RATE)))(params)
    order=torch.Generator(device='cpu').manual_seed(seed)
    assert N%e0002.BATCH==0 and total_updates%every==0
    per_pass=N//e0002.BATCH
    trace=[]; sources=[]; rows=[]; best=float('inf'); best_state=None; best_look=None
    egm=dict.fromkeys(e0002.ENCODER,0.0); started=time.perf_counter()
    def look(training):
        nonlocal best,best_state,best_look
        model.eval()
        with torch.no_grad(): value=val_fn(model,len(rows)).mean().item()
        assert value<float('inf')
        if value<best: best=value; best_look=len(rows); best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        rows.append((len(rows),float(np.mean(training)) if training else '',value))
        if log_every and len(rows)%log_every==1: print(f"Seed {seed} look {len(rows)-1} (update {len(trace)}): {value:.6f}",flush=True)
        if boundary_check is not None: boundary_check(len(rows)-1,optimizer,params,model,trace,sources)
    look([]); training=[]; pass_idx=0
    while len(trace)<total_updates:
        pass_idx+=1; dual=pass_idx%2==0; perm=torch.randperm(N,generator=order); seen=[]
        for indices in perm.split(e0002.BATCH):
            model.train(); optimizer.zero_grad(set_to_none=True)
            loss=train_fn(model,indices,dual); loss.mean().backward()
            for name,parameter in model.named_parameters():
                if name.startswith(e0002.ENCODER) and parameter.grad is not None:
                    block=name.split('.')[0]+'.'; egm[block]=max(egm[block],parameter.grad.abs().max().item())
            torch.nn.utils.clip_grad_norm_(params,e0002.CLIP,error_if_nonfinite=True)
            if before_step is not None: before_step(optimizer,len(trace)+1)
            optimizer.step()
            if after_step is not None: after_step(len(trace)+1)
            trace.append(indices.tolist()); sources.append('M'); training.extend(loss.detach().tolist()); seen.extend(indices.tolist())
            if len(trace)%every==0: look(training); training=[]
            if len(trace)==total_updates: break
        else:
            assert sorted(seen)==list(range(N))  # every full pass visits each pool graph exactly once
    if at_end is not None: at_end(optimizer,params,model)
    changes=None; enc_ok=None; frozen_mismatch=None
    if source_state is not None:
        state=model.state_dict()
        frozen_mismatch=[name for name,value in state.items() if not name.startswith(trainable) and not torch.equal(value,source_state[name])]   # recorded, not asserted, so the fit outputs are saved first
        changes={block:max((state[n]-source_state[n]).abs().max().item() for n in state if n.startswith(block)) for block in e0002.ENCODER}
        enc_ok=bool(all(v>0 for v in changes.values()) and all(v>0 for v in egm.values()))   # recorded, not asserted, so the fit outputs are saved first
    if internal is not None:
        internal.mkdir(parents=True,exist_ok=True)
        torch.save({'model':best_state,'epoch':best_look,'validation_nll':best},internal/'checkpoint.pt')
        with (internal/'learning_curve.csv').open('w') as f:
            w=csv.writer(f); w.writerow(['look','mean_train_nll_during_updates','mean_validation_nll']); w.writerows(rows)
        (internal/'README.txt').write_text('fit_pool internal outputs: checkpoint.pt holds the RAW weights at the look with the lowest EMA development NLL (the value returned by the validation callback); learning_curve.csv has one row per look (every 24 updates): mean per-graph training loss during the updates of the look and the callback (EMA) development NLL. Not a raw-selected fit output.\n')
    return {'optimizer_steps':len(trace),'passes_started':pass_idx,'looks':len(rows),'ema_selected_internal_look':best_look,'ema_selected_internal_nll':best,'encoder_param_changes':changes,'encoder_changes_positive':enc_ok,'decoder_frozen_mismatch':frozen_mismatch,'looks_count_ok':len(rows)==total_updates//every+1,'encoder_grad_max':egm,'seconds':time.perf_counter()-started},trace,sources,rows

def setup(a):
    S=SimpleNamespace(); S.a=a
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True); S.out=out; S.root=root
    assert sha(HERE/RUNNER)==sha(out/'launch-records'/a.launch_label/'source-snapshots'/RUNNER); S.runner_sha=sha(HERE/RUNNER)  # this launch's snapshot equals the executed runner
    assert sha(HERE/'plan.md')==PLAN_SHA and sha(GEN_PATH)==GEN_SHA
    e19=HERE.parent/'E0019/run_experiment.py'; assert sha(e19)=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    ref=load(e19,'e0019_reference'); S.ref=ref
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002(); S.e0004,S.e0003,S.e0002=e0004,e0003,e0002
    S.digest,S.encode=e0003.digest,e0003.encode
    bases={}
    def reg(base,manifest,expected,eid):
        assert S.digest(manifest)==expected; m=read(manifest); assert m['experiment_id']==eid; bases[base]={x['path']:x for x in m['artifacts']}; return m
    def verify(path):
        path=Path(path)
        for base,files in bases.items():
            if path.is_relative_to(base):
                item=files[str(path.relative_to(base))]; assert path.stat().st_size==item['size_bytes'] and S.digest(path)==item['sha256'],path; return item['sha256']
        raise AssertionError(('no manifest covers',path))
    S.verify=verify
    S.r38=root/'E0038/attempt-01'; S.r33=root/'E0033/attempt-01'; S.r19=root/'E0019/attempt-01'; S.r23=root/'E0023/attempt-01'; S.r32={s:root/'E0032'/E32_ATT[s] for s in SEEDS}
    reg(S.r38,S.r38/'artifact-manifest.json',E38_MANIFEST,'E0038')
    reg(S.r33,S.r33/'artifact-manifest.json',E33_MANIFEST,'E0033')
    assert sha(S.r33/'launch-run_experiment.py')==E33_RUNNER
    verify(S.r33/'summary.json')
    e33_summary=read(S.r33/'summary.json')['seeds']
    S.e33={}
    for s in SEEDS:
        assert verify(S.r33/f'{s}/raw/checkpoint.pt')==E33_RAW_CK[s]
        for rel in (f'{s}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s}/fit/actual_update_trace.json',f'{s}/fit/batch_source_log.json',f'{s}/fit/ema_validation_curve.json',f'{s}/per_graph.json',f'{s}/fit/ema_selected_internal/learning_curve.csv'):
            verify(S.r33/rel)
        row=e33_summary[str(s)]['arms']['raw']
        assert row['checkpoint_epoch']==E33_RAW_EP[s] and row['threshold']==E33_RAW_REF[s][0] and abs(row['validation_free_f1']-E33_RAW_REF[s][1])<=1e-12
        S.e33[s]=row
    e38_summary=read(S.r38/'summary.json')['seeds']; verify(S.r38/'summary.json'); S.e38={}
    for s in SEEDS:
        assert verify(S.r38/f'{s}/raw/checkpoint.pt')==E38_RAW_CK[s]
        for rel in (f'{s}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s}/fit/actual_update_trace.json',f'{s}/fit/ema_validation_curve.json',f'{s}/fit/batch_source_log.json',f'{s}/per_graph.json'): verify(S.r38/rel)
        row=e38_summary[str(s)]['arms']['raw']; assert (row['threshold'],row['checkpoint_epoch'])==(E38_RAW_REF[s][0],E38_RAW_EP[s]) and abs(row['validation_free_f1']-E38_RAW_REF[s][1])<=1e-12; S.e38[s]=row
    S.r42=root/'E0042/attempt-01'; reg(S.r42,S.r42/'artifact-manifest.json',E42_MANIFEST,'E0042'); verify(S.r42/'summary.json'); e42_summary=read(S.r42/'summary.json')['seeds']; S.e42={}; S.e42_ck_sha={}
    for s_ in SEEDS:
        S.e42_ck_sha[s_]=verify(S.r42/f'{s_}/raw/checkpoint.pt')
        for rel in (f'{s_}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/batch_source_log.json',f'{s_}/per_graph.json'): verify(S.r42/rel)
        row=e42_summary[str(s_)]['arms']['raw']; assert (row['threshold'],row['checkpoint_epoch'])==(E42_RAW_CUT[s_],E42_RAW_EP[s_]); S.e42[s_]=row
    S.r44=root/'E0044/attempt-01'; reg(S.r44,S.r44/'artifact-manifest.json',E44_MANIFEST,'E0044'); verify(S.r44/'summary.json'); e44_summary=read(S.r44/'summary.json')['seeds']; S.e44={}
    for s_ in SEEDS:
        assert verify(S.r44/f'{s_}/raw/checkpoint.pt')==E44_RAW_CK[s_]
        for rel in (f'{s_}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/batch_source_log.json',f'{s_}/per_graph.json',f'{s_}/fit/free_f1_curve.json'): verify(S.r44/rel)
        row=e44_summary[str(s_)]['arms']['raw']; assert (row['threshold'],row['checkpoint_epoch'])==(E44_RAW_REF[s_][0],E44_RAW_EP[s_]) and abs(row['validation_free_f1']-E44_RAW_REF[s_][1])<=1e-12; S.e44[s_]=row
    reg(S.r19,S.r19/'artifact-manifest.json',E19_MANIFEST,'E0019'); reg(S.r23,S.r23/'artifact-manifest.json',E23_MANIFEST,'E0023')
    S.m32={}
    for s in SEEDS:
        if S.r32[s] not in bases: S.m32[s]=reg(S.r32[s],S.r32[s]/'artifact-manifest.json',E32_MANIFEST[s],'E0032'); assert S.m32[s]['attempt']==E32_ATT[s]
    for s in SEEDS:
        assert verify(S.r19/f'{s}/candidate/checkpoint.pt')==CK19[s]; assert verify(S.r23/f'{s}/candidate/checkpoint.pt')==CK23[s]
        assert verify(S.r32[s]/f'{s}/raw/checkpoint.pt')==E32_RAW_CK[s]; verify(S.r32[s]/f'{s}/ema/checkpoint.pt')
        for rel in ('per_graph.json','raw/grid_f1_per_graph_99_thresholds.npy','fit/actual_update_trace.json','fit/batch_source_log.json','fit/ema_validation_curve.json','fit/ema_selected_internal/learning_curve.csv'): verify(S.r32[s]/f'{s}/{rel}')
    verify(S.r23/'summary.json'); supp=read(S.r23/'summary.json')
    S.e32sum={}
    for s in SEEDS:
        verify(S.r32[s]/'summary.json'); d=read(S.r32[s]/'summary.json')['seeds'][str(s)]; S.e32sum[s]=d
        assert d['arms']['raw']['checkpoint_epoch']==E32_RAW_EP[s] and d['arms']['raw']['threshold']==E32_RAW_REF[s][0] and abs(d['arms']['raw']['validation_free_f1']-E32_RAW_REF[s][1])<=1e-12
        sc=supp['seeds'][str(s)]['arms']['candidate']; assert sc['checkpoint_epoch']==EP23[s] and sc['threshold']==REF23[s][0] and abs(sc['validation_free_f1']-REF23[s][1])<=1e-12
    S.e32_ema_ref={s:(S.e32sum[s]['arms']['ema']['threshold'],S.e32sum[s]['arms']['ema']['validation_free_f1'],S.e32sum[s]['arms']['ema']['checkpoint_epoch']) for s in SEEDS}
    b=root/'B0000/attempt-01'; bm=b/'artifact-manifest.json'; assert S.digest(bm)=='542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
    reg(b,bm,'542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036','B0000')
    S.results=b/'results'; cohort=read(S.results/'cohort.json'); verify(S.results/'cohort.json'); prov=read(S.results/'manifest.json'); verify(S.results/'manifest.json'); S.cohort=cohort
    hist=a.main_checkout/'analysis/atom_tables/autoencoder'; sys.path.insert(0,str(hist))
    from evaluate_decoding import metrics,pack,rollout
    from test_parent_scorer import NonlinearScorer,cache_likelihood,collate,link_nll,select_threshold
    from train import AtomAutoencoder,get_loader,initialize,prepare,verify_nll
    import yaml
    import QuantumGrav.models.autoregressive_decoder as decoder
    S.metrics,S.pack,S.rollout,S.cache_likelihood,S.collate,S.link_nll,S.select_threshold=metrics,pack,rollout,cache_likelihood,collate,link_nll,select_threshold
    S.AtomAutoencoder,S.get_loader,S.initialize,S.prepare,S.verify_nll,S.yaml=AtomAutoencoder,get_loader,initialize,prepare,verify_nll,yaml
    baseline=e0003.load_baseline(); S.baseline=baseline
    if SMOKE:
        _w=baseline.write
        def _smoke_write(path,contents):
            _w(path,({'non_evidential':True,**contents} if isinstance(contents,dict) else contents))
        baseline.write=_smoke_write
    assert baseline.SPLIT_SHA=='6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5'
    assert sha(AUDIT/'experiments/autoencoder-program/baseline/run.py')=='441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    assert S.digest(Path(decoder.__file__))==baseline.DECODER_SHA=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.module_digests(a.main_checkout,Path('analysis'))==prov['historical_source_sha256']
    folds,co=baseline.read_pilot(AUDIT/'experiments/minkowski64-pilot'); assert co==cohort   # train and validation payloads only; the test fold is never read
    raw_train_cover,raw_dev_cover=folds['train'],folds['validation']; assert len(raw_train_cover)==NPILOT and len(raw_dev_cover)==64
    # ---------------- new training data ----------------
    dd=a.data_dir.resolve(strict=True); dm=dd/'artifact-manifest.json'; man=read(dm); S.data_manifest_sha=sha(dm); assert S.data_manifest_sha==DATA01_MANIFEST
    for x in man['artifacts']: assert (dd/x['path']).stat().st_size==x['size_bytes'] and sha(dd/x['path'])==x['sha256'],x
    assert man['generator_sha256']==GEN_SHA and man['count']==NNEW and man['base_seed']==100000
    count,n,seed0,new_edges=read_links(dd/'links.bin'); assert (count,n,seed0)==(NNEW,ATOMS,100000)
    d2=a.data_dir2.resolve(strict=True); dm2=d2/'artifact-manifest.json'; man2=read(dm2); S.data2_manifest_sha=sha(dm2); assert S.data2_manifest_sha==a.data2_manifest_sha
    for x in man2['artifacts']: assert (d2/x['path']).stat().st_size==x['size_bytes'] and sha(d2/x['path'])==x['sha256'],x
    assert S.data2_manifest_sha==DATA02_MANIFEST and man2['generator_sha256']==GEN_SHA and man2['count']==NNEW2 and man2['base_seed']==SEED02 and man2['atoms']==ATOMS
    count2,n2,seed2,new2_edges=read_links(d2/'links.bin'); assert (count2,n2,seed2)==(NNEW2,ATOMS,SEED02)
    tr_edges=edge_lists(raw_train_cover); dv_edges=edge_lists(raw_dev_cover)
    fp_tr=[fingerprint(e) for e in tr_edges]; fp_dv=[fingerprint(e) for e in dv_edges]; fp_new=[fingerprint(e) for e in new_edges]
    assert fp_tr==[r['ordered_cover_sha256'] for r in cohort['train']] and fp_dv==[r['ordered_cover_sha256'] for r in cohort['validation']]
    assert [g['ordered_cover_sha256'] for g in man['graphs']]==fp_new and [g['edge_count'] for g in man['graphs']]==[len(e) for e in new_edges] and [g['seed'] for g in man['graphs']]==[100000+k for k in range(1,NNEW+1)]
    fp_new2=[fingerprint(e) for e in new2_edges]
    assert [g['ordered_cover_sha256'] for g in man2['graphs']]==fp_new2 and [g['edge_count'] for g in man2['graphs']]==[len(e) for e in new2_edges] and [g['seed'] for g in man2['graphs']]==[SEED02+k for k in range(1,NNEW2+1)]
    new_cover=tensor_from_edges(new_edges); assert bool(baseline.valid_cover(new_cover).all())
    new2_cover=tensor_from_edges(new2_edges); assert bool(baseline.valid_cover(new2_cover).all()); S.new2_cover=new2_cover
    pool_edges=tr_edges+new_edges+new2_edges; fp_pool=fp_tr+fp_new+fp_new2
    pool_cover=torch.cat([raw_train_cover,new_cover,new2_cover]); assert pool_cover.shape==(NPOOL,ATOMS,ATOMS)
    du_edges=[dual_edges(e) for e in pool_edges]; du_cover=tensor_from_edges(du_edges); fp_du=[fingerprint(e) for e in du_edges]
    c1={'edge_counts_unchanged':all(len(x)==len(y) for x,y in zip(pool_edges,du_edges)),'every_source_below_destination':all(u<v for e in du_edges for u,v in e) and all(u<v for e in pool_edges for u,v in e),
        'all_valid_ordered_cover_reductions':bool(baseline.valid_cover(du_cover).all()),'edge_lists_have_no_duplicates':all(len(set(e))==len(e) for e in du_edges),
        'tensor_flip_agrees_with_edge_level_dual':bool(torch.equal(du_cover,pool_cover.flip(-1).flip(-2).transpose(-1,-2))),'dual_graph_count':len(du_edges)}
    c2={'double_dual_edge_lists_equal_original':all(dual_edges(d)==e for d,e in zip(du_edges,pool_edges)),'double_dual_tensor_equal_original':bool(torch.equal(tensor_from_edges([dual_edges(d) for d in du_edges]),pool_cover))}
    set_pool=set(fp_pool); set_dv=set(fp_dv); selfdual=[i for i in range(NPOOL) if fp_du[i]==fp_pool[i]]
    c3={'self_dual_pool_count':len(selfdual),'self_dual_new_count':sum(1 for i in selfdual if i>=NPILOT),'self_dual_train_extra_02_count':sum(1 for i in selfdual if i>=NPOOL33),'self_dual_pilot_count':sum(1 for i in selfdual if i<NPILOT),'self_dual_pool_indices':selfdual,
        'dual_equals_other_pool_fingerprint_count':sum(1 for i in range(NPOOL) if fp_du[i]!=fp_pool[i] and fp_du[i] in set_pool),'dual_equals_development_fingerprint_count':sum(1 for f in fp_du if f in set_dv),
        'duplicate_pool_fingerprints':NPOOL-len(set_pool),'duplicate_dual_fingerprints':NPOOL-len(set(fp_du)),'pool_development_overlap':len(set_pool&set_dv)}
    dual_ok=all(v for k,v in {**c1,**c2}.items() if isinstance(v,bool)) and all(c3[k]==0 for k in ('dual_equals_other_pool_fingerprint_count','dual_equals_development_fingerprint_count','duplicate_pool_fingerprints','duplicate_dual_fingerprints','pool_development_overlap'))
    S.dual_checks={'labelling':{'generator_sha256':GEN_SHA,'generator_asserts_time_order_on_every_cover':'@assert atoms[source][1] < atoms[destination][1]' in GEN_PATH.read_text(),'all_pool_covers_have_source_below_destination':bool(all((g.triu(diagonal=1)==g).all() for g in (pool_cover,raw_dev_cover)))},
                   'check1_valid_duals':c1,'check2_double_dual':c2,'check3_no_collisions':c3,'data_manifest_sha256':S.data_manifest_sha,'all_passed':dual_ok}
    S.dual_ok=dual_ok and S.dual_checks['labelling']['generator_asserts_time_order_on_every_cover'] and S.dual_checks['labelling']['all_pool_covers_have_source_below_destination']
    S.selfdual_count=len(selfdual)
    S.pool_cover,S.du_cover,S.raw_train_cover,S.raw_dev_cover=pool_cover,du_cover,raw_train_cover,raw_dev_cover
    if not S.dual_ok:
        baseline.write(out/'dual_checks_FAILED.json',S.dual_checks); raise SystemExit('DUAL CHECKS FAILED')
    S.dev=prepare(raw_dev_cover); S.train=prepare(pool_cover); S.train_d=prepare(du_cover); S.target=S.dev[-2]
    t384=prepare(raw_train_cover); assert all(torch.equal(x[:NPILOT],y) for x,y in zip(S.train,t384))
    t3072=prepare(pool_cover[:NPOOL33]); S.dual_checks['prepare_first_3072_rows_equal_E0033_style_preparation']=all(torch.equal(x[:NPOOL33],y) for x,y in zip(S.train,t3072))   # pool rows 0..383 equal the 384-graph preparation exactly
    assert torch.equal(S.train_d[3],du_cover) and all(x.data_ptr()!=y.data_ptr() for x,y in zip(S.train,S.train_d))
    S.ordered,S.omitted=e0003.omitted_pairs(*S.train[-2:]); assert int(S.omitted.sum())>0
    S.ordered_d,S.omitted_d=e0003.omitted_pairs(*S.train_d[-2:]); assert int(S.omitted_d.sum())>0
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    assert (e0002.EPOCHS,e0002.BATCH,e0002.LEARNING_RATE,e0002.CLIP)==(60,32,.001,10)
    S.trainable=e0002.HEAD+e0002.ENCODER; S.candidate_type=e0004.birth_gap_scorer(NonlinearScorer)
    donor=torch.arange(64).roll(1); S.donor=donor; S.altered=S.target[donor]; assert not torch.equal(S.target,S.altered)
    return S

def sub_view(v,n):
    t=lambda x: tuple(p[:n] for p in x)
    return SimpleNamespace(N=n,train=t(v.train),train_d=t(v.train_d),cache=v.cache[:n],cache_d=v.cache_d[:n],neg=v.neg[:n],neg_d=v.neg_d[:n])

def seed_ctx(S,seed,caches):
    """Per-seed models, replay of locked references, frozen-tensor checks, epoch-zero diagnostics; optionally the training caches over the whole pool."""
    C=SimpleNamespace(seed=seed); e0003=S.e0003; encode=S.encode; trainable=S.trainable; dev=S.dev; target=S.target; baseline=S.baseline
    config=S.results/str(seed)/'decoder.yaml'; S.verify(config); parsed=S.yaml.load(config.read_text(),Loader=S.get_loader())['decoder']
    torch.manual_seed(seed); base,latent,_=S.initialize(parsed,seed,baseline.ATOMS)
    def create(): return S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(S.candidate_type(S.AtomAutoencoder(base,latent,48,birth_only=False))))
    def create3(): return install_third_neighbor_residual(create())
    C.create=create; C.create3=create3
    reference=create(); ck19=torch.load(S.r19/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); reference.load_state_dict(ck19['model'],strict=True); reference.eval(); C.reference=reference
    frozen_ref={k:v.detach().clone() for k,v in reference.state_dict().items() if not k.startswith(trainable)}; assert frozen_ref
    def frozen_equal(st,label_):
        nt={k:v for k,v in st.items() if not k.startswith(trainable)}
        assert set(nt)==set(frozen_ref),label_; assert all(torch.equal(nt[k],frozen_ref[k]) for k in frozen_ref),label_; return len(frozen_ref)
    C.frozen_equal=frozen_equal; frozen_log={}; C.frozen_log=frozen_log
    ck20=torch.load(S.r23/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck20['epoch']==EP23[seed]; C.ck20=ck20
    control=create(); control.load_state_dict({k:v.clone() for k,v in ck20['model'].items()},strict=True); control.eval()
    r32=S.r32[seed]
    ck32r=torch.load(r32/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck32r['epoch']==E32_RAW_EP[seed]
    ck32e=torch.load(r32/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck32e['epoch']==S.e32_ema_ref[seed][2]
    ctl32r=create(); ctl32r.load_state_dict({k:v.clone() for k,v in ck32r['model'].items()},strict=True); ctl32r.eval()
    ctl32e=create(); ctl32e.load_state_dict({k:v.clone() for k,v in ck32e['model'].items()},strict=True); ctl32e.eval()
    C.ctl32r,C.ctl32e,C.ck32r,C.ck32e=ctl32r,ctl32e,ck32r,ck32e
    ck33r=torch.load(S.r33/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck33r['epoch']==E33_RAW_EP[seed] and sha(S.r33/f'{seed}/raw/checkpoint.pt')==E33_RAW_CK[seed]
    ctl33r=create(); ctl33r.load_state_dict({k:v.clone() for k,v in ck33r['model'].items()},strict=True); ctl33r.eval()
    C.ctl33r,C.ck33r=ctl33r,ck33r
    ck38r=torch.load(S.r38/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck38r['epoch']==E38_RAW_EP[seed] and sha(S.r38/f'{seed}/raw/checkpoint.pt')==E38_RAW_CK[seed]
    ctl38r=create(); ctl38r.load_state_dict({k:v.clone() for k,v in ck38r['model'].items()},strict=True); ctl38r.eval()
    C.ctl38r,C.ck38r=ctl38r,ck38r
    ck42r=torch.load(S.r42/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck42r['epoch']==E42_RAW_EP[seed] and sha(S.r42/f'{seed}/raw/checkpoint.pt')==S.e42_ck_sha[seed]
    ctl42r=install_third_neighbor_residual(create()); ctl42r.load_state_dict({k:v.clone() for k,v in ck42r['model'].items()},strict=True); ctl42r.eval()
    C.ctl42r,C.ck42r=ctl42r,ck42r
    ck44r=torch.load(S.r44/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck44r['epoch']==E44_RAW_EP[seed] and sha(S.r44/f'{seed}/raw/checkpoint.pt')==E44_RAW_CK[seed]
    ctl44r=install_third_neighbor_residual(create()); ctl44r.load_state_dict({k:v.clone() for k,v in ck44r['model'].items()},strict=True); ctl44r.eval()
    C.ctl44r,C.ck44r=ctl44r,ck44r
    src2={k:v.detach().clone() for k,v in ck20['model'].items()}; src=dict(src2); src[THIRD]=torch.zeros(16,32); C.src=src; C.src2=src2
    def new_candidate():
        m=create3(); m.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); m.eval(); return m
    C.new_candidate=new_candidate; candidate=new_candidate()
    flags_init=all(torch.equal(candidate.state_dict()[k],src[k]) for k in src); assert flags_init
    for label_,st in (('E0023_start',ck20['model']),('E0032_raw',ck32r['model']),('E0032_ema',ck32e['model']),('candidate_initial',candidate.state_dict())): frozen_log[label_]=frozen_equal(st,label_)
    devbatch=S.collate(S.cache_likelihood(reference,dev,encode(reference,dev),32),list(range(64))); C.devbatch=devbatch
    def validation(model,_joint=True): return S.link_nll(model,(encode(model,dev),*devbatch[1:]))
    def original_vec(model): return model.nll(model.residual(encode(model,dev)),target,dev[-1])
    C.validation,C.original_vec=validation,original_vec
    if caches:
        t=time.perf_counter(); tr,trd=S.train,S.train_d
        cache=S.cache_likelihood(reference,tr,encode(reference,tr),32); allcache=S.cache_likelihood(reference,(*tr[:-1],S.ordered),encode(reference,tr),32)
        cache_d=S.cache_likelihood(reference,trd,encode(reference,trd),32); allcache_d=S.cache_likelihood(reference,(*trd[:-1],S.ordered_d),encode(reference,trd),32)
        def negatives(allc,om):
            neg=[]
            for g,row in enumerate(allc):
                codes,parents,children,logits,targets=row; keep=om[g,parents,children]; assert not targets[keep].any(); neg.append((codes,parents[keep],children[keep],logits[keep],targets[keep]))
            return neg
        C.view=SimpleNamespace(N=NPOOL,train=tr,train_d=trd,cache=cache,cache_d=cache_d,neg=negatives(allcache,S.omitted),neg_d=negatives(allcache_d,S.omitted_d)); C.cache_seconds=time.perf_counter()-t
        # cache for the 384 pilot graphs equals the cache built over only those 384 (first 12 batches are identical): spot check of one graph
        assert all(torch.equal(x,y) for x,y in zip(C.view.cache[0],S.cache_likelihood(reference,tuple(p[:32] for p in tr),encode(reference,tuple(p[:32] for p in tr)),32)[0]))
    C.rev=torch.zeros(NPOOL,dtype=torch.bool); C.flag_log=[]
    def train_batch(view,model,indices,dual_pass):
        """Mixed-orientation batch (inherited from E0036): row i is dual iff (pass is dual-pass) XOR (row in C.rev). E0037 always uses an empty C.rev, i.e. E0033's whole-pass orientation."""
        n=len(indices); mask=torch.full((n,),bool(dual_pass))^C.rev[indices]
        def pick(o,d): return torch.where(mask.view(-1,*([1]*(o.dim()-1))),d,o)
        orig=view.train[3][indices]; dual_cov=view.train_d[3][indices]; flipped=orig.flip(-1).flip(-2).transpose(-1,-2)
        assert torch.equal(dual_cov[mask],flipped[mask]) and torch.equal(pick(orig,dual_cov)[~mask],orig[~mask])
        parts=[pick(view.train[k][indices],view.train_d[k][indices]) for k in range(3)]
        codes=model.encode(*parts); assert codes.shape==(n,64,16) and codes.dtype==torch.float32 and codes.requires_grad
        ids=indices.tolist(); flags=mask.tolist(); C.flag_log.append(mask.numpy().copy())
        pos=S.link_nll(model,(codes,*S.collate([view.cache_d[i] if f else view.cache[i] for i,f in zip(ids,flags)],list(range(n)))[1:]))
        ns=S.collate([view.neg_d[i] if f else view.neg[i] for i,f in zip(ids,flags)],list(range(n))); assert not ns[-1].any()
        return pos+COEF*S.link_nll(model,(codes,*ns[1:]))
    C.train_batch=train_batch
    # --- preflight checks (epoch-zero diagnostics) ---
    codes20=encode(candidate,dev); assert codes20.shape==(64,64,16) and codes20.dtype==torch.float32
    v20=validation(candidate); torch.testing.assert_close(v20,original_vec(candidate),rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(v20.mean(),torch.tensor(ck20['validation_nll']),rtol=1.3e-6,atol=1e-5)
    v19=validation(reference); torch.testing.assert_close(v19,original_vec(reference),rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(v19.mean(),torch.tensor(ck19['validation_nll']),rtol=1.3e-6,atol=1e-5)
    names=[n for n,_ in candidate.named_parameters() if n.startswith(trainable)]; assert names; C.names=names
    probe=EMA(candidate,names); probe.start(); before={k:v.clone() for k,v in candidate.state_dict().items()}
    cand0=probe.evaluate(lambda: validation(candidate)); flags={}
    flags['swap_restore']=all(torch.equal(candidate.state_dict()[k],before[k]) for k in before); flags['ema0_state']=all(torch.equal(probe.state()[k],src[k]) for k in src); assert flags['swap_restore'] and flags['ema0_state']
    flags['ema0_vec']=torch.equal(cand0,v20); assert flags['ema0_vec']; torch.testing.assert_close(cand0,original_vec(candidate),rtol=1.3e-6,atol=1e-5)
    probe.ema[names[0]].view(-1)[0].add_(.01); moved=probe.evaluate(lambda: validation(candidate)); assert not torch.equal(moved,v20); assert all(torch.equal(candidate.state_dict()[k],before[k]) for k in before)
    del probe
    # --- third-pass specific start-identity checks ---
    third_flags={}
    assert THIRD in names and candidate.second.neighbor_residual_third.shape==(16,32) and not candidate.second.neighbor_residual_third.any()
    with torch.no_grad(): e3=encode(candidate,dev); e2=encode(control,dev)
    third_flags['encoder_output_dev_bitwise_equal_two_pass']=bool(torch.equal(e3,e2)) and e3.dtype==e2.dtype; assert third_flags['encoder_output_dev_bitwise_equal_two_pass']
    # EMA-side perturbation of the new parameter changes the evaluated vector, and the swap restores exactly
    probe3=EMA(candidate,names); probe3.start(); probe3.ema[THIRD].view(-1)[0].add_(.05); moved3=probe3.evaluate(lambda: validation(candidate)); third_flags['ema_perturbed_third_changes_validation']=not torch.equal(moved3,v20); assert third_flags['ema_perturbed_third_changes_validation'] and all(torch.equal(candidate.state_dict()[k],before[k]) for k in before); del probe3
    original={k:v.detach().clone() for k,v in candidate.state_dict().items()}; stale=cand0.clone(); stale_codes=encode(candidate,dev).detach().clone()
    candidate.first.weight.data[0,0].add_(.01); perturbed=validation(candidate)
    pert_uncached=original_vec(candidate); torch.testing.assert_close(perturbed,pert_uncached,rtol=1.3e-6,atol=1e-5); flags['perturbed_cached_vs_uncached_max_abs']=(perturbed-pert_uncached).abs().max().item()
    flags['codes_differ']=not torch.equal(encode(candidate,dev),stale_codes); flags['val_differs']=not torch.equal(perturbed,stale); assert flags['codes_differ'] and flags['val_differs']
    candidate.load_state_dict(original,strict=True); flags['restored']=all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items()); assert flags['restored']
    stale3=encode(candidate,dev).detach().clone(); candidate.second.neighbor_residual_third.data[0,0].add_(.01); pert3=validation(candidate); pert3_unc=original_vec(candidate); torch.testing.assert_close(pert3,pert3_unc,rtol=1.3e-6,atol=1e-5)
    third_flags['third_perturbed_cached_vs_uncached_max_abs']=(pert3-pert3_unc).abs().max().item(); third_flags['third_perturbed_codes_differ']=not torch.equal(encode(candidate,dev),stale3); third_flags['third_perturbed_val_differs']=not torch.equal(pert3,stale); assert third_flags['third_perturbed_codes_differ'] and third_flags['third_perturbed_val_differs']
    candidate.load_state_dict(original,strict=True); third_flags['third_restored']=all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items()); assert third_flags['third_restored']
    replay={}
    for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0023',control,REF23[seed]),('E0032_raw',ctl32r,E32_RAW_REF[seed]),('E0032_ema',ctl32e,S.e32_ema_ref[seed][:2]),('E0033_raw',ctl33r,E33_RAW_REF[seed]),('E0038_raw',ctl38r,(S.e38[seed]['threshold'],S.e38[seed]['validation_free_f1'])),('E0042_raw',ctl42r,(S.e42[seed]['threshold'],S.e42[seed]['validation_free_f1'])),('E0044_raw',ctl44r,(S.e44[seed]['threshold'],S.e44[seed]['validation_free_f1']))):
        with torch.no_grad(): pred=S.rollout(model,model.residual(encode(model,dev)),q)
        got=S.pack(S.metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6,(name,got,f); replay[name]={'threshold':q,'f1':got,'locked_f1':f,'abs_error':abs(got-f)}
    with torch.no_grad(): p38=S.rollout(ctl38r,ctl38r.residual(encode(ctl38r,dev)),S.e38[seed]['threshold'])
    f38=S.metrics(p38.unsqueeze(1),target)['f1'][:,0].double().numpy(); r38rows=read(S.r38/f'{seed}/per_graph.json'); st38=np.array([r['raw']['matched']['f1'] for r in r38rows]); assert np.abs(f38-st38).max()<=1e-6
    replay['E0038_raw_per_graph_rows_max_abs_diff']=float(np.abs(f38-st38).max())
    with torch.no_grad(): p42=S.rollout(ctl42r,ctl42r.residual(encode(ctl42r,dev)),S.e42[seed]['threshold'])
    f42=S.metrics(p42.unsqueeze(1),target)['f1'][:,0].double().numpy(); r42rows=read(S.r42/f'{seed}/per_graph.json'); st42=np.array([r['raw']['matched']['f1'] for r in r42rows]); assert np.abs(f42-st42).max()<=1e-6
    replay['E0042_raw_per_graph_rows_max_abs_diff']=float(np.abs(f42-st42).max())
    with torch.no_grad(): p44=S.rollout(ctl44r,ctl44r.residual(encode(ctl44r,dev)),S.e44[seed]['threshold'])
    f44=S.metrics(p44.unsqueeze(1),target)['f1'][:,0].double().numpy(); r44rows=read(S.r44/f'{seed}/per_graph.json'); st44=np.array([r['raw']['matched']['f1'] for r in r44rows]); assert np.abs(f44-st44).max()<=1e-6
    replay['E0044_raw_per_graph_rows_max_abs_diff']=float(np.abs(f44-st44).max())
    C.pre={'E0023_start_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'E0023_start_checkpoint_sha256':CK23[seed],'E0019_checkpoint_sha256':CK19[seed],'E0032_raw_checkpoint_sha256':E32_RAW_CK[seed],'epoch_zero_callback_max_abs_error_vs_E0023_start_state':(v20-original_vec(candidate)).abs().max().item(),
           'epoch_zero_callback_mean':v20.mean().item(),'saved_E0023_start_scalar':ck20['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':flags['ema0_state'],'ema_epoch_zero_vector_equals_raw_exactly':flags['ema0_vec'],'ema_swap_restores_exactly':flags['swap_restore'],
           'candidate_initial_state_exact':flags_init,'perturbed_codes_differ':flags['codes_differ'],'perturbed_validation_differs':flags['val_differs'],'perturbed_cached_vs_uncached_validation_max_abs_error':flags['perturbed_cached_vs_uncached_max_abs'],'state_restored_exactly':flags['restored'],'third_pass_checks':third_flags,'locked_reference_replay':replay,'frozen_tensor_count_checked':frozen_log,
           'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'E0032_ema_locked':{'threshold':S.e32_ema_ref[seed][0],'f1':S.e32_ema_ref[seed][1],'epoch':S.e32_ema_ref[seed][2]}}
    if caches: C.pre['cache_build_seconds']=C.cache_seconds
    return C

def run_fit(S,C,view,total_updates,rev,internal=None,log_every=0,optimizer_factory=None,track_updates=False,at_end=None,every=EVERY,curve_cut=None,prefix_ref=None,boundary_check=None):
    C.rev=rev; C.flag_log=[]; upd_hashes=[]
    cand=C.new_candidate(); ema=EMA(cand,C.names); seed=C.seed
    st={'best':float('inf'),'best_state':None,'best_epoch':None,'rbest':float('inf'),'rbest_state':None,'rbest_epoch':None,'tbest':float('inf'),'tbest_state':None,'tbest_epoch':None,'third_norm':[],'third_norm_ema':[],'raw_hash2':[],'third_grad_first':None,'third_norm_u24':None,'curve':[],'rcurve':[],'raw_hash':[],'epoch0_state':None,'f1_looks':[],'f1_raw':[],'f1_ema':[]}
    scorer=C.create3().eval() if curve_cut is not None else None   # separate model copy: the descriptive F1 curve never touches the training model
    def f1_of(state):
        scorer.load_state_dict(state,strict=True)
        with torch.no_grad(): pred=S.rollout(scorer,scorer.residual(S.encode(scorer,S.dev)),curve_cut)
        return S.pack(S.metrics(pred.unsqueeze(1),S.target))['f1']
    def raw_hash(): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(cand.state_dict().items()))).hexdigest()
    def raw_hash2(): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(cand.state_dict().items()) if k!=THIRD)).hexdigest()
    def bstep(opt,n):
        if n==1:
            g=cand.second.neighbor_residual_third.grad; assert g is not None
            st['third_grad_first']={'finite':bool(torch.isfinite(g).all()),'nonzero':bool((g!=0).any()),'norm':float(g.norm()),'max_abs':float(g.abs().max()),'param_all_zero_before_step':not bool(cand.second.neighbor_residual_third.any())}
    def astep(n):
        if n==24: st['third_norm_u24']=float(cand.second.neighbor_residual_third.norm())
        if track_updates: upd_hashes.append(raw_hash2())
    def train_ema(model,indices,dual):
        ema.sync(); loss=C.train_batch(view,model,indices,dual); ema.pending=True; return loss
    def val_ema(model,look):
        if ema.ema is None: ema.start()
        ema.sync(); epoch=len(st['curve']); assert epoch==look
        st['raw_hash'].append(raw_hash()); st['raw_hash2'].append(raw_hash2()); st['third_norm'].append(float(model.second.neighbor_residual_third.norm()))
        rvec=C.validation(model); rv=rvec.mean().item(); st['rcurve'].append(rv)
        if rv<st['rbest']: st['rbest']=rv; st['rbest_epoch']=epoch; st['rbest_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch<=TRUNC_MAX and rv<st['tbest']: st['tbest']=rv; st['tbest_epoch']=epoch; st['tbest_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch==0: st['epoch0_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
        vec=ema.evaluate(lambda: C.validation(model)); value=vec.mean().item(); st['curve'].append(value); st['third_norm_ema'].append(float(ema.ema[THIRD].norm()))
        if value<st['best']: st['best']=value; st['best_epoch']=epoch; st['best_state']=ema.state()
        if epoch==0: assert torch.equal(rvec,vec)
        if scorer is not None and epoch%CURVE_STEP==0:
            st['f1_looks'].append(epoch); st['f1_raw'].append(f1_of(model.state_dict())); st['f1_ema'].append(f1_of(ema.state()))
        if prefix_ref is not None and epoch<=PREFIX_UPDATES//every:
            j=epoch*(every//REF_EVERY)   # candidate look k (96 updates) is E0044 look 2k (48 updates) at the same update count
            pl={'candidate_look':epoch,'update':epoch*every,'E0044_look':j,'raw_hash_equal':st['raw_hash'][epoch]==prefix_ref['hashes'][j],'raw_nll_equal':rv==prefix_ref['rnll'][j],'ema_nll_equal':value==prefix_ref['enll'][j]}; prefix_ref['log'].append(pl)
            if not (pl['raw_hash_equal'] and pl['raw_nll_equal'] and pl['ema_nll_equal']): prefix_ref['fail'](prefix_ref['log'])
        return vec
    lrlog=LRLog()
    with lrlog: result,trace,sources,rows=fit_pool(S,cand,seed,view.N,total_updates,every,train_ema,val_ema,internal,{k:v.detach().clone() for k,v in cand.state_dict().items()},log_every=log_every,optimizer_factory=optimizer_factory,before_step=bstep,after_step=astep,at_end=at_end,boundary_check=boundary_check)
    flags=np.stack(C.flag_log); flags_shape_ok=flags.shape==(total_updates,BATCH)
    return SimpleNamespace(flags_shape_ok=flags_shape_ok,cand=cand,ema=ema,st=st,lrlog=lrlog,result=result,trace=trace,sources=sources,rows=rows,flags=flags,update_hashes=upd_hashes)

def e32_refs(S,seed):
    r=S.r32[seed]/str(seed); cv=read(r/'fit/ema_validation_curve.json')
    return {'trace':read(r/'fit/actual_update_trace.json')['batches'],'sources':read(r/'fit/batch_source_log.json')['sources_by_update'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'cv':cv}

def e33_ref(S,seed):
    base=S.r33/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch']}
    assert len(ref['trace'])==TOTAL_UPDATES and len(ref['sources'])==TOTAL_UPDATES
    return ref

def rule_flags(trace):
    """Independent numpy implementation of the plan's orientation rule: True = dual. Whole passes: even 1-based passes are dual. trace is the 17,280-update batch list (192 batches per pass)."""
    out=np.zeros((len(trace),BATCH),dtype=bool)
    for u in range(len(trace)): out[u]=((u//PASS_BATCHES+1)%2==0)
    return out

def e38_ref(S,seed):
    base=S.r38/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E38_TOTAL and len(ref['sources'])==E38_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441
    return ref

def e42_ref(S,seed):
    base=S.r42/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E38_TOTAL and len(ref['sources'])==E38_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def e44_ref(S,seed):
    base=S.r44/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E44_TOTAL and len(ref['sources'])==E44_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def equivalence_gate(S,C):
    """Prefix equivalence with E0044: full 6,144 pool, 48 updates, validating at updates 0 and 48 (E0044 looks 0 and 1). The first 24 updates and the first 48 updates are compared separately."""
    r44=e44_ref(S,C.seed); view=C.view
    N=run_fit(S,C,view,EQ_UPDATES,torch.zeros(NPOOL,dtype=torch.bool),optimizer_factory=adam_factory,track_updates=True,every=EQ_EVERY)
    used=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in N.flags)
    nchk={'pool_rows':view.N,'batch_trace_24_updates_equal_E0044':N.trace[:24]==r44['trace'][:24],'batch_trace_48_updates_equal_E0044':N.trace==r44['trace'][:EQ_UPDATES],'flags_shape_ok':N.flags_shape_ok,
         'sources_24_updates_equal_E0044_and_original':used[:24]==r44['sources'][:24]=='O'*24,'sources_48_updates_equal_E0044':used==r44['sources'][:EQ_UPDATES],
         'raw_state_hash_look0_equal_E0044_look0':N.st['raw_hash'][0]==r44['hashes'][0],'raw_state_hash_update48_equal_E0044_look1':N.st['raw_hash'][1]==r44['hashes'][1],
         'dev_raw_nll_look0_equal_E0044_exact':N.st['rcurve'][0]==r44['rnll'][0],'dev_ema_nll_look0_equal_E0044_exact':N.st['curve'][0]==r44['enll'][0],
         'dev_raw_nll_update48_equal_E0044_look1_exact':N.st['rcurve'][1]==r44['rnll'][1],'dev_ema_nll_update48_equal_E0044_look1_exact':N.st['curve'][1]==r44['enll'][1],
         'third_first_batch_gradient_finite_nonzero_and_param_zero':bool(N.st['third_grad_first'] and N.st['third_grad_first']['finite'] and N.st['third_grad_first']['nonzero'] and N.st['third_grad_first']['param_all_zero_before_step']),
         'third_norm_at_update_24_positive':bool(N.st['third_norm_u24'] and N.st['third_norm_u24']>0),
         'looks_count_is_2':N.result['looks']==2,
         'learning_rate_constant':all(x==[LR0] for x in N.lrlog.lrs) and len(N.lrlog.lrs)==EQ_UPDATES and N.lrlog.types=={torch.optim.Adam} and N.lrlog.groups=={1}}
    required=[k for k in nchk if k!='pool_rows']
    return {'seed':C.seed,'interpretation':'full 6,144 pool, per-seed randperm(6144), 48 updates, validation at updates 0 and 48; reference E0044 looks 0 and 1; third pass zero at start','third_first_batch_gradient':N.st['third_grad_first'],'third_norm_at_update_24':N.st['third_norm_u24'],'raw_nll_looks_0_1_candidate':N.st['rcurve'],'raw_nll_looks_0_1_E0044':r44['rnll'][:2],'ema_nll_looks_0_1_candidate':N.st['curve'],'ema_nll_looks_0_1_E0044':r44['enll'][:2],'checks':nchk,'max_abs_dev_raw_nll_diff_vs_E0044':max(abs(x-y) for x,y in zip(N.st['rcurve'],r44['rnll'][:2])),'passed':all(nchk[k] for k in required),'optimizer_steps':N.result['optimizer_steps'],'looks':N.result['looks'],'seconds':N.result['seconds']}

def full_pool_gate(S,C):
    """Full 6,144-row pool, 24 updates: pass structure, new rows, duals (every row of the pool, and a dual-presented batch through the training path)."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view
    R=run_fit(S,C,view,24,zero,optimizer_factory=adam_factory,track_updates=True,every=EVERY_GATE)
    gen=torch.Generator(device='cpu').manual_seed(C.seed); perms=[torch.randperm(NPOOL,generator=gen) for _ in range(PASSES)]
    full=torch.arange(NPOOL)
    perm_ok=all(torch.equal(p.sort().values,full) for p in perms); flat=[i for b in R.trace for i in b]
    first_pass_prefix=flat==perms[0][:24*BATCH].tolist(); new_rows_used=sorted(set(flat)&set(range(NPOOL33,NPOOL)))
    flip=lambda x: x.flip(-1).flip(-2).transpose(-1,-2)
    duals_all_rows=bool(torch.equal(view.train_d[3],flip(view.train[3])))
    new_rows_loaded=bool(torch.equal(view.train[3][NPOOL33:],S.new2_cover)) and bool(torch.equal(view.train[3][:NPOOL33],S.pool_cover[:NPOOL33])) and view.N==NPOOL and len(view.cache)==NPOOL and len(view.cache_d)==NPOOL and len(view.neg)==NPOOL and len(view.neg_d)==NPOOL
    # one dual-presented batch drawn from the new rows through the training path (asserts dual == flipped original inside train_batch)
    m=C.new_candidate(); m.train(); m.requires_grad_(False)
    for n_,p_ in m.named_parameters():
        if n_.startswith(S.trainable): p_.requires_grad_(True)
    C.rev=zero; idx=torch.cat([torch.arange(NPOOL33,NPOOL33+16),torch.arange(NPOOL-16,NPOOL)]); C.flag_log=[]
    loss=C.train_batch(view,m,idx,True); dual_batch_ok=bool(torch.isfinite(loss).all()) and bool(C.flag_log[-1].all())
    chk={'per_seed_randperm_6144_each_of_360_passes_is_a_permutation_of_0_6143':bool(perm_ok),'first_24_batches_are_prefix_of_pass_1_permutation':first_pass_prefix,'new_rows_used_in_24_updates':len(new_rows_used),'new_rows_loaded_equal_generated_covers_and_E0033_prefix_unchanged':new_rows_loaded,
         'dual_tensor_equals_flipped_transposed_original_all_6144_rows':duals_all_rows,'dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite':dual_batch_ok,'batch_trace_len':len(R.trace),'all_original_in_pass_1':bool((~R.flags).all()),
         'learning_rate_constant':all(x==[LR0] for x in R.lrlog.lrs) and len(R.lrlog.lrs)==24 and R.lrlog.types=={torch.optim.Adam} and R.lrlog.groups=={1}}
    req=('per_seed_randperm_6144_each_of_360_passes_is_a_permutation_of_0_6143','first_24_batches_are_prefix_of_pass_1_permutation','new_rows_loaded_equal_generated_covers_and_E0033_prefix_unchanged','dual_tensor_equals_flipped_transposed_original_all_6144_rows','dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite','all_original_in_pass_1','learning_rate_constant')
    return {'seed':C.seed,'checks':chk,'passed':all(chk[k] for k in req) and len(new_rows_used)>0 and len(R.trace)==24,'raw_nll_looks_0_1_2':R.st['rcurve'],'seconds':R.result['seconds']}

def pool_gate_and_bench(S,C,workers,bench):
    """Replay of the E0044 raw 99-threshold grid against its archive (process pool first, sequential fallback). bench is unused (kept for the call signature)."""
    target=S.target; info={'seed':C.seed,'workers':workers}; gp={}; arch={}; models={'E0044_raw':(C.ctl44r,S.r44)}
    for nm,(model,root) in models.items():
        with torch.no_grad(): res=model.residual(S.encode(model,S.dev))
        arch[nm]=np.load(root/f'{C.seed}/raw/grid_f1_per_graph_99_thresholds.npy'); assert arch[nm].shape==(99,64)
        t=time.perf_counter(); gp[nm]=grid_pool(S,model,res,target,workers); info[f'{nm}_pool_seconds']=time.perf_counter()-t
        info[f'{nm}_pool_equals_archived_exactly']=bool(np.array_equal(gp[nm],arch[nm])); info[f'{nm}_pool_max_abs_diff_vs_archived']=float(np.abs(gp[nm]-arch[nm]).max())
    info['use_pool']=all(info[f'{nm}_pool_equals_archived_exactly'] for nm in models)
    if not info['use_pool']:
        ok=True
        for nm,(model,root) in models.items():
            with torch.no_grad(): res=model.residual(S.encode(model,S.dev))
            t=time.perf_counter(); gs=grid_seq(S,model,res,target); info[f'{nm}_sequential_seconds']=time.perf_counter()-t
            info[f'{nm}_sequential_equals_archived_exactly']=bool(np.array_equal(gs,arch[nm])); info[f'{nm}_sequential_max_abs_diff_vs_archived']=float(np.abs(gs-arch[nm]).max()); ok=ok and info[f'{nm}_sequential_equals_archived_exactly']
        info['sequential_ok']=ok
    info['passed']=info['use_pool'] or info.get('sequential_ok',False)
    return info,None

def suffix_of(label): return label[label.index('-retry'):] if '-retry' in label else ''

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=('preflight','fit','score')); ap.add_argument('--seed',type=int,default=None)
    ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--data-dir',required=True,type=Path); ap.add_argument('--data-dir2',required=True,type=Path); ap.add_argument('--data2-manifest-sha',required=True)
    ap.add_argument('--start-epoch',type=float,default=None); ap.add_argument('--pool-workers',type=int,default=4)
    ap.add_argument('--launch-label',required=True); ap.add_argument('--pre-suffix',default=''); ap.add_argument('--fit-suffix-7',default=''); ap.add_argument('--fit-suffix-17',default=''); a=ap.parse_args()
    T0=a.start_epoch if a.start_epoch is not None else time.time()
    def elapsed(): return time.time()-T0
    S=setup(a); out=S.out; baseline=S.baseline; encode=S.encode
    own=suffix_of(a.launch_label)   # '' for a first launch, '-retry-NN' for a retry: every launch writes only into its own suffixed paths
    pre_suf=own if a.mode=='preflight' else a.pre_suffix
    pdir=out/('preflight'+pre_suf); fit_suf={7:a.fit_suffix_7,17:a.fit_suffix_17}
    if a.mode=='preflight':
        pdir.mkdir(parents=True,exist_ok=False); baseline.write(pdir/'dual_checks.json',S.dual_checks)
        perm=np.random.default_rng(PERM_SEED).permutation(64); baseline.write(out/('split'+own+'.json'),{'rng_seed':PERM_SEED,'permutation':perm.tolist(),'half_A':perm[:32].tolist(),'half_B':perm[32:].tolist()})
        eq={}; fg={}; pg={}; bench=None
        for seed in SEEDS:
            (pdir/str(seed)).mkdir(exist_ok=True); t=time.perf_counter(); C=seed_ctx(S,seed,True); baseline.write(pdir/str(seed)/'preflight.json',C.pre); print('seed',seed,'preflight checks passed; caches',round(C.cache_seconds,1),'s',flush=True)
            candidate=C.new_candidate(); names=[n for n,_ in candidate.named_parameters() if n.startswith(S.trainable)]; params=[p for n,p in candidate.named_parameters() if n.startswith(S.trainable)]
            assert names==C.names and set(names) and all(torch.equal(candidate.state_dict()[k],C.src[k]) for k in C.src)
            probe_opt=adam_factory(params); e38names=[n for n,_ in C.reference.named_parameters() if n.startswith(S.trainable)]
            opt_gate={'candidate_start_exact':True,'trainable_parameter_names':names,'one_group':len(probe_opt.param_groups)==1,'all_and_only_trainable_parameters':len(probe_opt.param_groups[0]['params'])==len(params) and all(a is b for a,b in zip(probe_opt.param_groups[0]['params'],params)),'e0038_trainable_names':e38names,'contains_every_E0038_trainable_plus_third_only':set(names)==set(e38names)|{THIRD} and len(names)==len(e38names)+1,'third_shape_16x32_all_zero':tuple(candidate.second.neighbor_residual_third.shape)==(16,32) and not bool(candidate.second.neighbor_residual_third.any()),'third_parameter_count':int(candidate.second.neighbor_residual_third.numel()),'third_in_single_group':any(p is candidate.second.neighbor_residual_third for p in probe_opt.param_groups[0]['params']),'optimizer':type(probe_opt).__name__,'lr':probe_opt.param_groups[0]['lr'],'weight_decay':probe_opt.param_groups[0]['weight_decay'],'betas':list(probe_opt.param_groups[0]['betas']),'eps':probe_opt.param_groups[0]['eps']}
            opt_gate['passed']=all(opt_gate[k] for k in ('candidate_start_exact','one_group','all_and_only_trainable_parameters','contains_every_E0038_trainable_plus_third_only','third_shape_16x32_all_zero','third_in_single_group')) and opt_gate['lr']==LR0 and opt_gate['weight_decay']==0 and opt_gate['optimizer']=='Adam' and opt_gate['betas']==[.9,.999] and opt_gate['eps']==1e-8
            baseline.write(pdir/str(seed)/'optimizer_gate.json',opt_gate); assert opt_gate['passed'],opt_gate
            eq[seed]=equivalence_gate(S,C); baseline.write(pdir/'equivalence_gate.json',{str(k):v for k,v in eq.items()}); print('E0044 prefix equivalence seed',seed,eq[seed]['passed'],flush=True)
            if not eq[seed]['passed']: raise SystemExit('E0044 PREFIX EQUIVALENCE GATE FAILED '+json.dumps(eq[seed]))
            fg[seed]=full_pool_gate(S,C); baseline.write(pdir/'full_pool_gate.json',{str(k):v for k,v in fg.items()}); print('full-pool gate seed',seed,fg[seed]['passed'],flush=True)
            if not fg[seed]['passed']: raise SystemExit('FULL POOL GATE FAILED '+json.dumps(fg[seed]))
            pg[seed],b=pool_gate_and_bench(S,C,a.pool_workers,bench=False)
            if b is not None: bench=b
            baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}); print('pool gate seed',seed,pg[seed],flush=True)
            if bench is not None: baseline.write(pdir/'timing_benchmark.json',bench)
        baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}|{'use_pool_for_scoring':all(v['use_pool'] for v in pg.values())})
        print('preflight done',round(elapsed(),1),flush=True); return
    if a.mode=='fit':
        seed=a.seed; sfx=own; assert seed in SEEDS and json.loads((pdir/'equivalence_gate.json').read_text())[str(seed)]['passed']
        for d in ('raw','ema','trunc','fit'): (out/str(seed)/(d+sfx)).mkdir(parents=True,exist_ok=False)
        (out/str(seed)/('README'+sfx+'.txt')).write_text('E0046 attempt, this launch only. fit/ema_selected_internal/ holds the raw weights at the EMA-selected look and the learning curve, written by fit_pool; it is not a raw-selected fit output.\nfit/batch_source_log.json records for each of the 138,240 updates whether the batch read original (O) or dual (D) tensors.\nfit/free_f1_curve.json is the descriptive free-rollout F1 curve (every 12th look, E0044 locked cutoff 0.55), never used for selection.\nfit/third_norm_trajectory.json holds the norm of second.neighbor_residual_third at every look (raw and EMA).\nfit/prefix_gate_look_720.json holds the sub-checks of the prefix gate against E0044 (candidate looks 0-720 against E0044 looks 0,2,...,1440).\ntrunc/ holds the earliest raw-NLL minimum within looks 0-720 (descriptive truncation arm).\nLooks are 96 updates apart (1,441 looks over 138,240 updates).\n')
        C=seed_ctx(S,seed,True); baseline.write(out/str(seed)/('preflight'+sfx+'.json'),C.pre); fitdir=out/str(seed)/('fit'+sfx); internal=fitdir/'ema_selected_internal'
        zero=torch.zeros(NPOOL,dtype=torch.bool); assert json.loads((pdir/'full_pool_gate.json').read_text())[str(seed)]['passed']
        step_info={}
        def at_end(opt,params,model):
            nm=[n for n,_ in model.named_parameters() if n.startswith(S.trainable)]
            steps={n:(int(opt.state[p]['step'].item()) if p in opt.state else 0) for n,p in zip(nm,params)}
            step_info.update({'parameter_count':len(steps),'parameter_names_match_count':len(nm)==len(params),'steps_by_parameter':steps,'all_equal_total':all(v==TOTAL_UPDATES for v in steps.values()),'param_group_count':len(opt.param_groups),'weight_decay':[g['weight_decay'] for g in opt.param_groups],'final_lr':[g['lr'] for g in opt.param_groups],'optimizer':type(opt).__name__})
        r44=e44_ref(S,seed); prefix_look=PREFIX_UPDATES//EVERY; stride=EVERY//REF_EVERY
        prefix_checks={}; prefix_ref_live={'hashes':r44['hashes'],'rnll':r44['rnll'],'enll':r44['enll'],'log':[]}
        def prefix_fail(log):
            baseline.write(fitdir/'prefix_gate_failure.json',{'per_look_log':log,'note':'first per-look mismatch against E0044; fit aborted at this look'}); raise SystemExit('E0046 PREFIX MISMATCH vs E0044 at '+json.dumps(log[-1]))
        prefix_ref_live['fail']=prefix_fail
        def verify_prefix(look,opt,params,model,trace,sources):
            if look!=prefix_look: return
            steps=[int(opt.state[p]['step'].item()) for p in params if p in opt.state]
            # fit_pool's `sources` holds placeholder 'M' entries; the orientation actually used is C.flag_log (per-row dual flags)
            used=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in C.flag_log[:PREFIX_UPDATES])
            lg=prefix_ref_live['log']
            prefix_checks.update({'look':look,'updates':len(trace),'candidate_look_to_E0044_look_stride':stride,
                'subcheck_batch_trace_equals_E0044':trace==r44['trace'][:PREFIX_UPDATES],
                'subcheck_orientation_from_actual_dual_flags_equals_E0044':used==r44['sources'][:PREFIX_UPDATES],'fit_pool_placeholder_sources_all_M':set(sources)=={'M'},
                'subcheck_raw_state_hash_looks_0_720_equal_E0044':len(lg)==prefix_look+1 and all(x['raw_hash_equal'] for x in lg),'subcheck_raw_nll_looks_0_720_equal_E0044':len(lg)==prefix_look+1 and all(x['raw_nll_equal'] for x in lg),'subcheck_ema_nll_looks_0_720_equal_E0044':len(lg)==prefix_look+1 and all(x['ema_nll_equal'] for x in lg),
                'initialized_trainable_parameter_count':len(steps),'trainable_parameter_count':len(params),'initialized_count_equals_trainable':len(steps)==len(params),'subcheck_all_adam_steps_equal_prefix':bool(steps) and all(x==PREFIX_UPDATES for x in steps),'adam_step_counts_at_prefix_look':sorted(set(steps)),
                'per_look_log':lg})
            baseline.write(fitdir/f'prefix_gate_look_{prefix_look}.json',prefix_checks)
            for k in [k for k in prefix_checks if k.startswith('subcheck_')]+['initialized_count_equals_trainable']: assert prefix_checks[k],k
        t=time.perf_counter(); R=run_fit(S,C,C.view,TOTAL_UPDATES,zero,internal,log_every=120,optimizer_factory=adam_factory,at_end=at_end,every=EVERY,curve_cut=LOCK_CUT[seed],prefix_ref=prefix_ref_live,boundary_check=verify_prefix); fit_seconds=time.perf_counter()-t
        st,lrlog,result,trace,sources,ema=R.st,R.lrlog,R.result,R.trace,R.sources,R.ema; rc=st['rcurve']
        # ---- write every fit output before any post-fit assertion ----
        rawdir=out/str(seed)/('raw'+sfx); emadir=out/str(seed)/('ema'+sfx); trdir=out/str(seed)/('trunc'+sfx)
        baseline.write(fitdir/'adam_final_step_counts.json',step_info)
        baseline.write(fitdir/'per_update_optimizer.json',{'optimizer':'torch.optim.Adam','count':len(lrlog.lrs),'group_count':1,'weight_decay_zero_all_updates':all(x==[0] for x in lrlog.wds),'constant_learning_rate':LR0,'distinct_learning_rates':sorted({x[0] for x in lrlog.lrs})})
        baseline.write(fitdir/'free_f1_curve.json',{'descriptive_only':True,'never_used_for_selection':True,'cutoff':LOCK_CUT[seed],'cutoff_source':'E0044 raw locked cutoff','look_step':CURVE_STEP,'update_per_look':EVERY,'looks':st['f1_looks'],'raw_mean_dev_free_f1':st['f1_raw'],'ema_mean_dev_free_f1':st['f1_ema']})
        baseline.write(fitdir/'third_norm_trajectory.json',{'parameter':THIRD,'norm':'Frobenius','look_count':len(st['third_norm']),'update_per_look':EVERY,'raw_norm_by_look':st['third_norm'],'ema_norm_by_look':st['third_norm_ema'],'norm_at_update_24':st['third_norm_u24'],'first_batch_gradient':st['third_grad_first']})
        np.save(fitdir/'row_dual_flags.npy',R.flags)
        rule=rule_flags(trace); cnt=np.zeros(NPOOL,dtype=np.int64); dl=np.zeros(NPOOL,dtype=np.int64)
        for u,b in enumerate(trace): cnt[b]+=1; dl[np.array(b)[R.flags[u]]]+=1
        flags_rule_equal=bool(np.array_equal(R.flags,rule)); per_graph_exposure=bool((cnt==PASSES).all() and (dl==PASSES//2).all() and ((cnt-dl)==PASSES//2).all())
        src_str=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in R.flags)
        passes=[sorted(i for b in trace[p*PASS_BATCHES:(p+1)*PASS_BATCHES] for i in b) for p in range(PASSES)]
        orient=['dual' if (p+1)%2==0 else 'original' for p in range(PASSES)]
        baseline.write(fitdir/'per_pass_orientation.json',{'passes':PASSES,'batches_per_pass':PASS_BATCHES,'orientation_by_pass_1based':orient,'every_pass_is_a_permutation_of_0_6143':all(x==list(range(NPOOL)) for x in passes),'presentations_per_graph':PASSES,'dual_presentations_per_graph':PASSES//2})
        baseline.write(fitdir/'batch_source_log.json',{'updates':TOTAL_UPDATES,'legend':'whole passes in one orientation; per-row dual flags are in row_dual_flags.npy (updates x 32 bool, True = dual), aligned with actual_update_trace.json','sources_by_update':src_str})
        torch.save({'model':st['rbest_state'],'epoch':st['rbest_epoch'],'validation_nll':st['rbest']},rawdir/'checkpoint.pt'); torch.save({'model':st['best_state'],'epoch':st['best_epoch'],'validation_nll':st['best']},emadir/'checkpoint.pt'); torch.save({'model':st['tbest_state'],'epoch':st['tbest_epoch'],'validation_nll':st['tbest']},trdir/'checkpoint.pt')
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'validation_nll_by_epoch':st['curve'],'selected_epoch':st['best_epoch'],'selected_validation_nll':st['best'],'raw_validation_nll_by_epoch':rc,'raw_selected_epoch':st['rbest_epoch'],'raw_selected_validation_nll':st['rbest'],'trunc_selected_epoch':st['tbest_epoch'],'trunc_selected_validation_nll':st['tbest'],'raw_state_sha256_by_epoch':st['raw_hash'],'raw_state_sha256_two_pass_keys_by_epoch':st['raw_hash2'],'note':'epoch = look = 96 updates'})
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':TOTAL_UPDATES,'batches':trace})
        def st_equal(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
        idx44=[k*stride for k in range(prefix_look+1)]
        # selected-checkpoint callback diagnostics: recorded (not asserted) so the evidence is written first
        diag={}; diag_ok=True
        for nm,pth in (('raw',rawdir),('ema',emadir),('trunc',trdir)):
            try:
                ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=C.create3().eval(); mm.load_state_dict(ld['model'],strict=True)
                C.frozen_log[nm+'_selected']=C.frozen_equal(ld['model'],nm+'_selected')
                vv=C.validation(mm); ov=C.original_vec(mm); diag[nm]={'epoch':ld['epoch'],'vector_max_abs_error':(vv-ov).abs().max().item(),'callback_mean':vv.mean().item(),'checkpoint_scalar':ld['validation_nll'],'checkpoint_sha256':sha(pth/'checkpoint.pt')}
                torch.testing.assert_close(vv,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(vv.mean(),torch.tensor(ld['validation_nll']),rtol=1.3e-6,atol=1e-5); diag[nm]['passed']=True
            except Exception as e: diag.setdefault(nm,{}); diag[nm]['passed']=False; diag[nm]['error']=repr(e); diag_ok=False
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'selected_diagnostics':diag,'fit_seconds':fit_seconds,'optimizer_steps':TOTAL_UPDATES,'ema_selected_epoch':st['best_epoch'],'raw_selected_epoch':st['rbest_epoch'],'trunc_selected_epoch':st['tbest_epoch'],'frozen_tensor_checks':C.frozen_log,'cache_build_seconds':C.cache_seconds,'adam_final_step_counts':step_info,f'prefix_gate_look_{prefix_look}':{k:v for k,v in prefix_checks.items() if k!='per_look_log'},'elapsed_at_end':elapsed()})
        ident={'fit_result_steps_and_ema_updates_and_lengths':result['optimizer_steps']==TOTAL_UPDATES and ema.updates==TOTAL_UPDATES and len(sources)==TOTAL_UPDATES,
               'selected_epochs_are_earliest_minima':st['rbest_epoch']==min(range(NLOOK),key=lambda i:(rc[i],i)) and st['best_epoch']==min(range(NLOOK),key=lambda i:(st['curve'][i],i)) and st['tbest_epoch']==min(range(TRUNC_MAX+1),key=lambda i:(rc[i],i)),
               'lr_log_one_adam_group_constant_rate_zero_decay':lrlog.types=={torch.optim.Adam} and lrlog.groups=={1} and len(lrlog.lrs)==TOTAL_UPDATES and all(x==[LR0] for x in lrlog.lrs) and all(x==[0] for x in lrlog.wds),
               'trace_total_updates':len(trace)==TOTAL_UPDATES,'first_prefix_batches_equal_E0044_archived_trace':trace[:PREFIX_UPDATES]==r44['trace'][:PREFIX_UPDATES],
               'sources_first_prefix_equal_E0044_archived':src_str[:PREFIX_UPDATES]==r44['sources'][:PREFIX_UPDATES],
               'raw_state_hashes_prefix_looks_equal_E0044':st['raw_hash'][:prefix_look+1]==[r44['hashes'][j] for j in idx44],'raw_nll_prefix_looks_equal_E0044_exact':rc[:prefix_look+1]==[r44['rnll'][j] for j in idx44],'ema_nll_prefix_looks_equal_E0044_exact':st['curve'][:prefix_look+1]==[r44['enll'][j] for j in idx44],
               'prefix_gate_passed':bool(prefix_checks) and all(v for k,v in prefix_checks.items() if k.startswith('subcheck_')) and prefix_checks['initialized_count_equals_trainable'],
               'row_flags_equal_independent_rule':flags_rule_equal,'flags_shape_ok':R.flags_shape_ok,'every_graph_presented_total_passes_half_dual':per_graph_exposure,'sources_follow_pass_orientation':src_str==''.join(('D' if ((u//PASS_BATCHES)+1)%2==0 else 'O') for u in range(TOTAL_UPDATES)),'every_pass_visits_each_pool_graph_once':all(x==list(range(NPOOL)) for x in passes),'passes_count':len(passes)==PASSES,'epoch0_raw_state_equals_E0023_start_plus_zero_third':st_equal(st['epoch0_state'],C.src),
               'third_first_batch_gradient_finite_nonzero':bool(st['third_grad_first']['finite'] and st['third_grad_first']['nonzero']),
               'adam_final_state_one_group_zero_decay_constant_rate':step_info['param_group_count']==1 and step_info['weight_decay']==[0] and step_info['final_lr']==[LR0] and step_info['optimizer']=='Adam',
               'adam_final_step_counts_all_total_including_third':step_info['all_equal_total'] and step_info['parameter_count']>0 and step_info['steps_by_parameter'].get(THIRD)==TOTAL_UPDATES,
               'decoder_bitwise_frozen':result['decoder_frozen_mismatch']==[],'fit_pool_looks_count_ok':bool(result['looks_count_ok']),
               'looks_1441':len(rc)==NLOOK and len(st['curve'])==NLOOK,'raw_state_hashes_1441':len(st['raw_hash'])==NLOOK,'third_norm_trajectory_1441':len(st['third_norm'])==NLOOK,'free_f1_curve_121_points':st['f1_looks']==list(range(0,NLOOK,CURVE_STEP)) and len(st['f1_raw'])==len(st['f1_ema'])==len(range(0,NLOOK,CURVE_STEP)),
               'encoder_changed_and_gradients_seen':bool(result.get('encoder_changes_positive')),'selected_checkpoint_callback_checks':diag_ok,'optimizer_updates':len(lrlog.lrs)}
        ident['all_passed']=all(v for k,v in ident.items() if k!='optimizer_updates'); baseline.write(fitdir/'identity_checks.json',ident)
        if not ident['all_passed']: raise SystemExit('E0046 IDENTITY CHECKS FAILED '+json.dumps(ident))
        baseline.write(out/str(seed)/('fit_done'+sfx+'.json'),{'seed':seed,'launch_label':a.launch_label,'fit_seconds':fit_seconds,'raw_epoch':st['rbest_epoch'],'ema_epoch':st['best_epoch'],'trunc_epoch':st['tbest_epoch']}); print('fit done seed',seed,round(fit_seconds,1),flush=True); return
    # ---------------- score ----------------
    ssuf=('-score'+own) if own else ''
    summary_path=out/('summary'+ssuf+'.json'); assert not summary_path.exists()
    rg=lambda n:{k:v for k,v in read(pdir/n).items() if k!='non_evidential'}   # gate files: drop the smoke-only marker key
    fpg=rg('full_pool_gate.json'); assert all(v['passed'] for v in fpg.values())
    gate=rg('pool_gate.json'); use_pool=bool(gate['use_pool_for_scoring']); eqg=rg('equivalence_gate.json'); assert all(v['passed'] for v in eqg.values())
    perm=np.random.default_rng(PERM_SEED).permutation(64)
    summary={'experiment_id':EXPERIMENT_ID,'launch_label':a.launch_label,'fit_suffixes':{str(s):fit_suf[s] for s in SEEDS},'preflight_suffix':pre_suf,'E0044_manifest_sha256':E44_MANIFEST,'E0044_raw_checkpoint_sha256':E44_RAW_CK,'E0042_manifest_sha256':E42_MANIFEST,'data2_manifest_sha256':S.data2_manifest_sha,'runner_sha256':S.runner_sha,'plan_sha256':PLAN_SHA,'generate_jl_sha256':GEN_SHA,'data_manifest_sha256':S.data_manifest_sha,'E0033_manifest_sha256':E33_MANIFEST,'E0038_manifest_sha256':E38_MANIFEST,'labelling_confirmed':True,'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'equivalence_gate_E0044_prefix':eqg,'full_pool_gate':fpg,'pool_gate':gate,'grid_method':'process_pool' if use_pool else 'sequential','treatment':'single continuous Adam, constant rate 0.001, zero weight decay; E0044 recipe (E0038 pool, stream and orientation rule, zero-initialized third neighbor-residual pass in the same group) with the update budget doubled to 720 passes = 138,240 updates, validation every 96 updates (1,441 looks)','seeds':{}}
    G={}; F={}; grid_agrees={}; blocks={}; curves={}; ablations={}; norms={}
    dnames=('raw_minus_E0044_raw','ema_minus_E0044_raw','ema_minus_raw','raw_matched_minus_shuffled','trunc_minus_E0044_raw_descriptive','raw_minus_trunc_descriptive')
    deltas={n:[] for n in dnames}
    def f1slope(looks,vals,first,upd):
        """OLS slope of the descriptive free-F1 curve against update count over looks >= first, per 10,000 updates."""
        xs=np.array([l*upd for l in looks if l>=first],dtype=np.float64); ys=np.array([v for l,v in zip(looks,vals) if l>=first],dtype=np.float64)
        return float(np.polyfit(xs,ys,1)[0]*10000),int(len(xs))
    for seed in SEEDS:
        fs=fit_suf[seed]; C=seed_ctx(S,seed,False); dev,target=S.dev,S.target; fitdir=out/str(seed)/('fit'+fs)
        ckdir={nm:out/str(seed)/(nm+fs) for nm in ('raw','ema','trunc')}
        adir={arm:out/str(seed)/(arm+ssuf) for arm in ARMS}
        pgp=out/str(seed)/('per_graph'+ssuf+'.json'); assert not pgp.exists()
        for arm in ARMS:
            adir[arm].mkdir(parents=True,exist_ok=True); assert not (adir[arm]/'grid_f1_per_graph_99_thresholds.npy').exists() and not (adir[arm]/'selected-validation-callback.json').exists()
        assert read(out/str(seed)/('fit_done'+fs+'.json'))['seed']==seed; ident=read(fitdir/'identity_checks.json'); assert ident['all_passed']
        models={'E0044_raw':C.ctl44r}; loaded={}
        for nm in ('raw','ema','trunc'):
            ld=torch.load(ckdir[nm]/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=C.create3().eval(); mm.load_state_dict(ld['model'],strict=True); models[nm]=mm; loaded[nm]=ld
        epochs={'E0044_raw':C.ck44r['epoch'],'raw':loaded['raw']['epoch'],'ema':loaded['ema']['epoch'],'trunc':loaded['trunc']['epoch']}
        scalars={'E0044_raw':C.ck44r['validation_nll'],'raw':loaded['raw']['validation_nll'],'ema':loaded['ema']['validation_nll'],'trunc':loaded['trunc']['validation_nll']}
        locked={'E0044_raw':E44_RAW_REF[seed]}
        e44rows=read(S.r44/f'{seed}/per_graph.json'); assert [r['sample_id'] for r in e44rows]==[r['sample_id'] for r in S.cohort['validation']]
        rows=[{'sample_id':r['sample_id'],'donor_id':S.cohort['validation'][(i-1)%64]['sample_id']} for i,r in enumerate(S.cohort['validation'])]; summaries={}
        for arm in ARMS:
            model=models[arm]; d=adir[arm]; codes=encode(model,dev); assert codes.shape==(64,64,16) and codes.dtype==torch.float32
            C.frozen_equal(model.state_dict(),arm+'_scored')
            val=C.validation(model); ov=C.original_vec(model); torch.testing.assert_close(val,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(val.mean(),torch.tensor(scalars[arm]),rtol=1.3e-6,atol=1e-5)
            baseline.write(d/'selected-validation-callback.json',{'callback_vector_shape':list(val.shape),'vector_max_abs_error':(val-ov).abs().max().item(),'callback_mean':val.mean().item(),'saved_checkpoint_scalar':scalars[arm],'rtol':1.3e-6,'atol':1e-5,'passed':True})
            with torch.no_grad(): residual0=model.residual(encode(model,dev))
            t=time.perf_counter(); Gm=grid_pool(S,model,residual0,target,a.pool_workers) if use_pool else grid_seq(S,model,residual0,target); gsec=time.perf_counter()-t
            np.save(d/'grid_f1_per_graph_99_thresholds.npy',Gm); G[(seed,arm)]=Gm
            extra={}
            if arm=='E0044_raw':
                arch44=np.load(S.r44/f'{seed}/raw/grid_f1_per_graph_99_thresholds.npy'); extra['grid_equals_E0044_archived_exactly']=bool(np.array_equal(Gm,arch44)); extra['grid_max_abs_diff_vs_E0044_archived']=float(np.abs(Gm-arch44).max()); assert extra['grid_equals_E0044_archived_exactly']
            if arm in locked: selected={'threshold':locked[arm][0],'validation_free_f1':locked[arm][1]}
            else:
                (d/'calibration').mkdir(exist_ok=True); selected=S.select_threshold(model,codes,target,d/'calibration')
                kg=int(np.argmax(Gm.mean(axis=1))); assert abs(Gm[round(selected['threshold']*100)-1].mean()-selected['validation_free_f1'])<=1e-12,(arm,seed,selected,kg); grid_agrees[(seed,arm)]=round(selected['threshold']*100)==kg+1
            info={'checkpoint_epoch':epochs[arm],**selected,'grid_seconds':gsec,**extra,'conditions':{}}
            for cond,cc in (('matched',codes),('shuffled',codes[S.donor])):
                residual=model.residual(cc)
                with torch.no_grad(): pred=S.rollout(model,residual,selected['threshold'])
                m=S.metrics(pred.unsqueeze(1),target); valid=baseline.valid_cover(pred); assert valid.all()
                torch.save(pred,d/f'{cond}_cover.pt')
                with torch.no_grad(): regenerated=S.rollout(model,model.residual(cc),selected['threshold'])
                m_alt=S.metrics(pred.unsqueeze(1),S.altered); assert torch.equal(pred,regenerated) and not torch.equal(m['f1'],m_alt['f1'])
                if cond=='matched':
                    assert abs(S.pack(m)['f1']-selected['validation_free_f1'])<=1e-6
                    assert np.array_equal(m['f1'][:,0].double().numpy(),Gm[round(selected['threshold']*100)-1])
                nll=model.nll(residual,dev[-2],dev[-1])
                if cond=='matched': torch.testing.assert_close(nll,val,rtol=1.3e-6,atol=1e-5)
                info['conditions'][cond]={**S.pack(m),'mean_teacher_forced_link_nll':nll.double().mean().item(),'valid_ordered_covers':int(valid.sum()),'target_substitution_rescore_changes_f1':True,'altered_target_f1':S.pack(m_alt)['f1']}
                for i,row in enumerate(rows): row.setdefault(arm,{})[cond]={**{k:v[i,0].item() for k,v in m.items()},'eligible_teacher_forced_link_nll':nll[i].item(),'valid_ordered_cover':valid[i].item()}
            if arm in ('raw','ema'):
                # descriptive ablation: zero the third pass at the selected state, rescore at the selected cutoff, restore and verify
                p3=model.second.neighbor_residual_third; saved=p3.detach().clone(); before_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                with torch.no_grad(): p3.zero_()
                with torch.no_grad(): pa=S.rollout(model,model.residual(encode(model,dev)),selected['threshold'])
                ma=S.metrics(pa.unsqueeze(1),target); fa=ma['f1'][:,0].double().numpy(); validab=baseline.valid_cover(pa)
                with torch.no_grad(): p3.copy_(saved)
                restored=all(torch.equal(model.state_dict()[k],v) for k,v in before_state.items())
                with torch.no_grad(): pr=S.rollout(model,model.residual(encode(model,dev)),selected['threshold'])
                restored_cover=bool(torch.equal(pr,S.rollout(model,model.residual(codes),selected['threshold']))) and bool(np.array_equal(S.metrics(pr.unsqueeze(1),target)['f1'][:,0].double().numpy(),Gm[round(selected['threshold']*100)-1]))
                assert restored and restored_cover
                fm=np.array([rows[i][arm]['matched']['f1'] for i in range(64)])
                info['ablation_zero_third']={'descriptive_only':True,'cutoff':selected['threshold'],'f1_with_third':float(fm.mean()),'f1_third_zeroed':float(fa.mean()),'f1_change_zeroed_minus_with':float(fa.mean()-fm.mean()),'third_norm':float(saved.norm()),'valid_ordered_covers_when_zeroed':int(validab.sum()),'restore_state_exact':restored,'restore_rescore_equals_original':restored_cover}
                ablations[(seed,arm)]=fa-fm
            if arm=='E0044_raw':
                pg_=np.array([rows[i][arm]['matched']['f1'] for i in range(64)]); stored=np.array([r['raw']['matched']['f1'] for r in e44rows])
                info['per_graph_max_abs_diff_vs_E0044_archived_rows']=float(np.abs(pg_-stored).max()); assert info['per_graph_max_abs_diff_vs_E0044_archived_rows']<=1e-6
            S.verify_nll(model,dev); S.verify_nll(model,tuple(p[:NPILOT] for p in S.train))
            def infer():
                with torch.no_grad(): return S.rollout(model,model.residual(encode(model,dev)),selected['threshold'])
            infer(); tm=[]
            for _ in range(5):
                t0=time.perf_counter(); infer(); tm.append(time.perf_counter()-t0)
            info['warm_64_graph_seconds']=tm; info['median_warm_64_graph_seconds']=sorted(tm)[2]
            summaries[arm]=info
        for name,(x,y) in {'raw_minus_E0044_raw':('raw','E0044_raw'),'ema_minus_E0044_raw':('ema','E0044_raw'),'ema_minus_raw':('ema','raw'),'trunc_minus_E0044_raw_descriptive':('trunc','E0044_raw'),'raw_minus_trunc_descriptive':('raw','trunc')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['raw_matched_minus_shuffled'].append([rows[i]['raw']['matched']['f1']-rows[i]['raw']['shuffled']['f1'] for i in range(64)])
        F[seed]={arm:np.array([rows[i][arm]['matched']['f1'] for i in range(64)]) for arm in ARMS}
        baseline.write(pgp,rows)
        # NLL block medians and minima beside E0044's
        cv46=read(fitdir/'ema_validation_curve.json'); cv44=read(S.r44/f'{seed}/fit/ema_validation_curve.json')
        def med(c,a_,b_): return float(np.median(c[a_:b_+1]))
        r46,e46,r44,e44=cv46['raw_validation_nll_by_epoch'],cv46['validation_nll_by_epoch'],cv44['raw_validation_nll_by_epoch'],cv44['validation_nll_by_epoch']
        st_=EVERY//REF_EVERY   # E0044 looks are 48 updates apart; candidate look k is its look 2k
        def same_update(c,a_,b_): return med(c,a_*st_,b_*st_) if b_*st_<len(c) else None
        blocks[seed]={f'{a_}-{b_}':{'candidate_raw_dev_nll_median':med(r46,a_,b_),'candidate_ema_dev_nll_median':med(e46,a_,b_),'E0044_raw_dev_nll_median_same_updates':same_update(r44,a_,b_),'E0044_ema_dev_nll_median_same_updates':same_update(e44,a_,b_)} for a_,b_ in BLOCKS}
        blocks[seed]['minimum']={'candidate_raw_dev_nll_min':min(r46),'candidate_raw_min_look':int(np.argmin(r46)),'candidate_ema_dev_nll_min':min(e46),'candidate_ema_min_look':int(np.argmin(e46)),'candidate_raw_min_within_looks_0_720':min(r46[:TRUNC_MAX+1]),'candidate_raw_min_look_within_0_720':int(np.argmin(r46[:TRUNC_MAX+1])),'E0044_raw_dev_nll_min':min(r44),'E0044_raw_min_look':int(np.argmin(r44)),'E0044_ema_dev_nll_min':min(e44),'E0044_ema_min_look':int(np.argmin(e44))}
        blocks[seed]['note']='inclusive look indices; candidate looks are 96 updates apart, E0044 looks 48 apart: comparator medians use looks 2a..2b (same update window) and are null where the window lies beyond update 69,120; raw callback on the original 64 development graphs'
        tn=read(fitdir/'third_norm_trajectory.json'); nr=np.array(tn['raw_norm_by_look']); ne=np.array(tn['ema_norm_by_look']); pl=PREFIX_UPDATES//EVERY
        norms[seed]={'norm_at_update_24':tn['norm_at_update_24'],'raw_norm_at_look_0':float(nr[0]),'raw_norm_at_look_1':float(nr[1]),'raw_norm_at_look_720_update_69120':float(nr[pl]),'raw_norm_max':float(nr.max()),'raw_norm_max_look':int(nr.argmax()),'raw_norm_at_raw_selected_look':float(nr[loaded['raw']['epoch']]),'raw_norm_final':float(nr[-1]),'ema_norm_at_ema_selected_look':float(ne[loaded['ema']['epoch']]),'ema_norm_final':float(ne[-1]),'raw_norm_every_120_looks':[float(x) for x in nr[::120]],'monotone_nondecreasing_fraction':float(np.mean(np.diff(nr)>=0))}
        fc=read(fitdir/'free_f1_curve.json'); f44c=read(S.r44/f'{seed}/fit/free_f1_curve.json'); curves[seed]={}
        for stname,key in (('raw','raw_mean_dev_free_f1'),('ema','ema_mean_dev_free_f1')):
            v=fc[key]; k=int(np.argmax(v)); sl,npts=f1slope(fc['looks'],v,SLOPE_FIRST,EVERY); sl44,npts44=f1slope(f44c['looks'],f44c[key],SLOPE_FIRST,REF_EVERY)
            curves[seed][stname]={'cutoff':fc['cutoff'],'max_f1':v[k],'look_of_max':fc['looks'][k],'f1_at_look_720_update_69120':v[fc['looks'].index(pl)],'f1_at_last_look':v[-1],'f1_at_look_0':v[0],'points':len(v),'slope_per_10000_updates_looks_960_1440':sl,'slope_points':npts,'E0044_own_curve_slope_per_10000_updates_looks_960_1440_at_its_E0038_cutoff_descriptive':sl44,'E0044_slope_points':npts44,'E0044_curve_cutoff':f44c['cutoff']}
        fe=read(fitdir/'fit_evidence_before_scoring.json')
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates':TOTAL_UPDATES,'raw_selected_epoch':loaded['raw']['epoch'],'ema_selected_epoch':loaded['ema']['epoch'],'trunc_selected_epoch':loaded['trunc']['epoch'],'raw_curve_argmin_epoch':cv46['raw_selected_epoch'],'ema_curve_argmin_epoch':cv46['selected_epoch'],'fit_seconds':fe['fit_seconds'],'cache_build_seconds':fe['cache_build_seconds'],
                                     'identity_checks':ident,'frozen_tensor_checks':C.frozen_log,'nll_blocks':blocks[seed],'free_f1_curve_summary':curves[seed],'third_norm_summary':norms[seed],'candidate_raw_dev_nll_min':cv46['raw_selected_validation_nll'],'candidate_raw_dev_nll_at_final_look':r46[-1],'candidate_ema_dev_nll_min':cv46['selected_validation_nll'],'preflight':C.pre['locked_reference_replay']}
        baseline.write(summary_path,summary)
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['raw_minus_E0044_raw']
    summary['ablation_zero_third_per_graph_change']={f'{k[0]}/{k[1]}':{'mean':float(v.mean()),'min':float(v.min()),'max':float(v.max())} for k,v in ablations.items()}
    desc={'split_rng_seed':PERM_SEED,'note':'threshold-only; descriptive, never a decision input; computed from the 99-threshold per-graph grids of the fixed selected states'}
    for kind,fn in (('cross_fitted',lambda g: crossfit(g,perm)[0]),('leave_one_out',lambda g: loo(g)[0])):
        per={arm:{s:fn(G[(s,arm)]) for s in SEEDS} for arm in ARMS}
        desc[kind]={**{f'{arm}_mean_f1':float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in ARMS},
                    'primary_contrast_raw_minus_E0044_raw':baseline.bootstrap([per['raw'][s]-per['E0044_raw'][s] for s in SEEDS]),'ema_minus_E0044_raw':baseline.bootstrap([per['ema'][s]-per['E0044_raw'][s] for s in SEEDS]),'trunc_minus_E0044_raw_descriptive':baseline.bootstrap([per['trunc'][s]-per['E0044_raw'][s] for s in SEEDS])}
    summary['descriptive_selection_corrected']=desc; summary['nll_blocks_by_seed']={str(s):blocks[s] for s in SEEDS}; summary['free_f1_curve_summary_by_seed']={str(s):curves[s] for s in SEEDS}; summary['third_norm_summary_by_seed']={str(s):norms[s] for s in SEEDS}
    summary['grid_argmax_threshold_agrees_with_calibration']={f'{k[0]}/{k[1]}':v for k,v in grid_agrees.items()}
    summary['all_checks_passed']=bool(all(summary['seeds'][str(s)]['identity_checks']['all_passed'] for s in SEEDS) and all(v['passed'] for v in eqg.values()) and all(v['passed'] for v in fpg.values()) and all(v['passed'] for k,v in gate.items() if isinstance(v,dict)) and all(read(pdir/str(s)/'optimizer_gate.json')['passed'] for s in SEEDS) and summary['dual_checks_all_passed'] and summary['labelling_confirmed'])
    summary['qualifies']=bool(summary['all_checks_passed'] and q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0)
    summary['total_seconds']=elapsed(); baseline.write(summary_path,summary); print('done',round(elapsed(),1),flush=True)

if __name__=='__main__': main()
