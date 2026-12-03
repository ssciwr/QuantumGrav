"""E0033: an eight-times-larger fresh training pool (384 pilot + 2,688 new graphs, 3,072 total) at E0032's update budget.
Everything else matches E0032 (time-reversal duals in even passes, batch 32, 17,280 Adam updates at 1e-3, clip 10, negative-pair coefficient 0.25,
EMA 0.99, validation every 12 updates on the original 64 development graphs). Modes: preflight, fit (one seed per process), score."""
import argparse, csv, glob, hashlib, importlib.util, json, multiprocessing, os, struct, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook as _regpre

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
RUNNER="run_experiment.py"
PLAN_SHA="155f403c494ad37a30f51c29949989c5e1c43282a77cb0e445270fcdf66fd15a"; GEN_SHA="d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3"
E19_MANIFEST="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
E23_MANIFEST="1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6"
E32_MANIFEST={7:"2568e1215805384c0bb4011d5efc4919292cac4cd6cb8e4e3866f52ab8021ad0",17:"149cf763253fb057de9cadffac998eeb9ef52100d845a38cda69384c643d244b"}
E32_ATT={7:"attempt-01",17:"attempt-02"}
E32_RAW_CK={7:"0e773bc43c8e629d46104165f18f8a991b9ad50f2030b104ef777b1e59930bdf",17:"2d3a67bccb24639e86e7d5e2dee27ce8c1df717c90a024bab505d52791d98848"}
E32_RAW_EP={7:1402,17:1415}; E32_RAW_REF={7:(.55,.8850148404017091),17:(.56,.8809924004599452)}
EPOCHS32=1440; TOTAL_UPDATES=17280; LR0=1e-3; ATOMS=64; EVERY=12; BATCH=32; NPOOL=3072; NPILOT=384; NNEW=2688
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
ARMS=('E0032_raw','raw','ema')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

class LRLog:
    """Records the learning rate of every optimizer step via torch's global step-pre-hook (observation only)."""
    def __init__(self): self.lrs=[]; self.types=set(); self.groups=set(); self.handle=None
    def hook(self,optimizer,args,kwargs):
        self.types.add(type(optimizer)); self.groups.add(len(optimizer.param_groups)); self.lrs.append([g['lr'] for g in optimizer.param_groups])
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
def fit_pool(S,model,seed,N,total_updates,every,train_fn,val_fn,internal=None,source_state=None,log_every=120):
    e0002=S.e0002; trainable=e0002.HEAD+e0002.ENCODER
    model.requires_grad_(False); params=[]
    for name,value in model.named_parameters():
        if name.startswith(trainable): params.append(value.requires_grad_(True))
    optimizer=torch.optim.Adam(params,lr=e0002.LEARNING_RATE)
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
    look([]); training=[]; pass_idx=0
    while len(trace)<total_updates:
        pass_idx+=1; dual=pass_idx%2==0; perm=torch.randperm(N,generator=order); seen=[]
        for indices in perm.split(e0002.BATCH):
            model.train(); optimizer.zero_grad(set_to_none=True)
            loss=train_fn(model,indices,dual); loss.mean().backward()
            for name,parameter in model.named_parameters():
                if name.startswith(e0002.ENCODER) and parameter.grad is not None:
                    block=name.split('.')[0]+'.'; egm[block]=max(egm[block],parameter.grad.abs().max().item())
            torch.nn.utils.clip_grad_norm_(params,e0002.CLIP,error_if_nonfinite=True); optimizer.step()
            trace.append(indices.tolist()); sources.append('D' if dual else 'O'); training.extend(loss.detach().tolist()); seen.extend(indices.tolist())
            if len(trace)%every==0: look(training); training=[]
            if len(trace)==total_updates: break
        else:
            assert sorted(seen)==list(range(N))  # every full pass visits each pool graph exactly once
    assert len(rows)==total_updates//every+1
    changes=None
    if source_state is not None:
        state=model.state_dict()
        for name,value in state.items():
            if not name.startswith(trainable): assert torch.equal(value,source_state[name]),name
        changes={block:max((state[n]-source_state[n]).abs().max().item() for n in state if n.startswith(block)) for block in e0002.ENCODER}
        assert all(v>0 for v in changes.values()) and all(v>0 for v in egm.values())
    if internal is not None:
        internal.mkdir(parents=True,exist_ok=True)
        torch.save({'model':best_state,'epoch':best_look,'validation_nll':best},internal/'checkpoint.pt')
        with (internal/'learning_curve.csv').open('w') as f:
            w=csv.writer(f); w.writerow(['look','mean_train_nll_during_updates','mean_validation_nll']); w.writerows(rows)
        (internal/'README.txt').write_text('fit_pool internal outputs: checkpoint.pt holds the RAW weights at the look with the lowest EMA development NLL (the value returned by the validation callback); learning_curve.csv has one row per look (every 12 updates): mean per-graph training loss during the updates of the look and the callback (EMA) development NLL. Not a raw-selected fit output.\n')
    return {'optimizer_steps':len(trace),'passes_started':pass_idx,'looks':len(rows),'ema_selected_internal_look':best_look,'ema_selected_internal_nll':best,'encoder_param_changes':changes,'encoder_grad_max':egm,'seconds':time.perf_counter()-started},trace,sources,rows

def setup(a):
    S=SimpleNamespace(); S.a=a
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True); S.out=out; S.root=root
    assert sha(HERE/RUNNER)==sha(out/('launch-'+RUNNER)); S.runner_sha=sha(HERE/RUNNER)  # launch copy equals executed runner
    assert sha(HERE/'plan.md')==PLAN_SHA and sha(HERE/'generate.jl')==GEN_SHA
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
    S.r19=root/'E0019/attempt-01'; S.r23=root/'E0023/attempt-01'; S.r32={s:root/'E0032'/E32_ATT[s] for s in SEEDS}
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
    baseline=e0003.load_baseline(); S.baseline=baseline; assert baseline.SPLIT_SHA=='6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5'
    assert sha(AUDIT/'experiments/autoencoder-program/baseline/run.py')=='441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    assert S.digest(Path(decoder.__file__))==baseline.DECODER_SHA=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.module_digests(a.main_checkout,Path('analysis'))==prov['historical_source_sha256']
    folds,co=baseline.read_pilot(AUDIT/'experiments/minkowski64-pilot'); assert co==cohort   # train and validation payloads only; the test fold is never read
    raw_train_cover,raw_dev_cover=folds['train'],folds['validation']; assert len(raw_train_cover)==NPILOT and len(raw_dev_cover)==64
    # ---------------- new training data ----------------
    dd=a.data_dir.resolve(strict=True); dm=dd/'artifact-manifest.json'; man=read(dm); S.data_manifest_sha=sha(dm)
    for x in man['artifacts']: assert (dd/x['path']).stat().st_size==x['size_bytes'] and sha(dd/x['path'])==x['sha256'],x
    assert man['generator_sha256']==GEN_SHA and man['count']==NNEW and man['base_seed']==100000
    count,n,seed0,new_edges=read_links(dd/'links.bin'); assert (count,n,seed0)==(NNEW,ATOMS,100000)
    tr_edges=edge_lists(raw_train_cover); dv_edges=edge_lists(raw_dev_cover)
    fp_tr=[fingerprint(e) for e in tr_edges]; fp_dv=[fingerprint(e) for e in dv_edges]; fp_new=[fingerprint(e) for e in new_edges]
    assert fp_tr==[r['ordered_cover_sha256'] for r in cohort['train']] and fp_dv==[r['ordered_cover_sha256'] for r in cohort['validation']]
    assert [g['ordered_cover_sha256'] for g in man['graphs']]==fp_new and [g['edge_count'] for g in man['graphs']]==[len(e) for e in new_edges] and [g['seed'] for g in man['graphs']]==[100000+k for k in range(1,NNEW+1)]
    new_cover=tensor_from_edges(new_edges); assert bool(baseline.valid_cover(new_cover).all())
    pool_edges=tr_edges+new_edges; fp_pool=fp_tr+fp_new
    pool_cover=torch.cat([raw_train_cover,new_cover]); assert pool_cover.shape==(NPOOL,ATOMS,ATOMS)
    du_edges=[dual_edges(e) for e in pool_edges]; du_cover=tensor_from_edges(du_edges); fp_du=[fingerprint(e) for e in du_edges]
    c1={'edge_counts_unchanged':all(len(x)==len(y) for x,y in zip(pool_edges,du_edges)),'every_source_below_destination':all(u<v for e in du_edges for u,v in e) and all(u<v for e in pool_edges for u,v in e),
        'all_valid_ordered_cover_reductions':bool(baseline.valid_cover(du_cover).all()),'edge_lists_have_no_duplicates':all(len(set(e))==len(e) for e in du_edges),
        'tensor_flip_agrees_with_edge_level_dual':bool(torch.equal(du_cover,pool_cover.flip(-1).flip(-2).transpose(-1,-2))),'dual_graph_count':len(du_edges)}
    c2={'double_dual_edge_lists_equal_original':all(dual_edges(d)==e for d,e in zip(du_edges,pool_edges)),'double_dual_tensor_equal_original':bool(torch.equal(tensor_from_edges([dual_edges(d) for d in du_edges]),pool_cover))}
    set_pool=set(fp_pool); set_dv=set(fp_dv); selfdual=[i for i in range(NPOOL) if fp_du[i]==fp_pool[i]]
    c3={'self_dual_pool_count':len(selfdual),'self_dual_new_count':sum(1 for i in selfdual if i>=NPILOT),'self_dual_pilot_count':sum(1 for i in selfdual if i<NPILOT),'self_dual_pool_indices':selfdual,
        'dual_equals_other_pool_fingerprint_count':sum(1 for i in range(NPOOL) if fp_du[i]!=fp_pool[i] and fp_du[i] in set_pool),'dual_equals_development_fingerprint_count':sum(1 for f in fp_du if f in set_dv),
        'duplicate_pool_fingerprints':NPOOL-len(set_pool),'duplicate_dual_fingerprints':NPOOL-len(set(fp_du)),'pool_development_overlap':len(set_pool&set_dv)}
    dual_ok=all(v for k,v in {**c1,**c2}.items() if isinstance(v,bool)) and all(c3[k]==0 for k in ('dual_equals_other_pool_fingerprint_count','dual_equals_development_fingerprint_count','duplicate_pool_fingerprints','duplicate_dual_fingerprints','pool_development_overlap'))
    S.dual_checks={'labelling':{'generator_sha256':GEN_SHA,'generator_asserts_time_order_on_every_cover':'@assert atoms[source][1] < atoms[destination][1]' in (HERE/'generate.jl').read_text(),'all_pool_covers_have_source_below_destination':bool(all((g.triu(diagonal=1)==g).all() for g in (pool_cover,raw_dev_cover)))},
                   'check1_valid_duals':c1,'check2_double_dual':c2,'check3_no_collisions':c3,'data_manifest_sha256':S.data_manifest_sha,'all_passed':dual_ok}
    S.dual_ok=dual_ok and S.dual_checks['labelling']['generator_asserts_time_order_on_every_cover'] and S.dual_checks['labelling']['all_pool_covers_have_source_below_destination']
    S.selfdual_count=len(selfdual)
    S.pool_cover,S.du_cover,S.raw_train_cover,S.raw_dev_cover=pool_cover,du_cover,raw_train_cover,raw_dev_cover
    if not S.dual_ok:
        baseline.write(out/'dual_checks_FAILED.json',S.dual_checks); raise SystemExit('DUAL CHECKS FAILED')
    S.dev=prepare(raw_dev_cover); S.train=prepare(pool_cover); S.train_d=prepare(du_cover); S.target=S.dev[-2]
    t384=prepare(raw_train_cover); assert all(torch.equal(x[:NPILOT],y) for x,y in zip(S.train,t384))   # pool rows 0..383 equal the 384-graph preparation exactly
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
    C.create=create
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
    src={k:v.detach().clone() for k,v in ck20['model'].items()}; C.src=src
    def new_candidate():
        m=create(); m.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); m.eval(); return m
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
    def train_batch(view,model,indices,dual):
        tr,ca,ng=(view.train_d,view.cache_d,view.neg_d) if dual else (view.train,view.cache,view.neg)
        flip=torch.equal(tr[3][indices],view.train[3][indices].flip(-1).flip(-2).transpose(-1,-2)) if dual else torch.equal(tr[3][indices],view.train[3][indices]); assert flip
        codes=model.encode(*(part[indices] for part in tr[:3])); assert codes.shape==(len(indices),64,16) and codes.dtype==torch.float32 and codes.requires_grad
        ids=indices.tolist(); pos=S.link_nll(model,(codes,*S.collate(ca,ids)[1:])); ns=S.collate(ng,ids); assert not ns[-1].any()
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
    original={k:v.detach().clone() for k,v in candidate.state_dict().items()}; stale=cand0.clone(); stale_codes=encode(candidate,dev).detach().clone()
    candidate.first.weight.data[0,0].add_(.01); perturbed=validation(candidate)
    flags['codes_differ']=not torch.equal(encode(candidate,dev),stale_codes); flags['val_differs']=not torch.equal(perturbed,stale); assert flags['codes_differ'] and flags['val_differs']
    candidate.load_state_dict(original,strict=True); flags['restored']=all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items()); assert flags['restored']
    replay={}
    for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0023',control,REF23[seed]),('E0032_raw',ctl32r,E32_RAW_REF[seed]),('E0032_ema',ctl32e,S.e32_ema_ref[seed][:2])):
        with torch.no_grad(): pred=S.rollout(model,model.residual(encode(model,dev)),q)
        got=S.pack(S.metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6,(name,got,f); replay[name]={'threshold':q,'f1':got,'locked_f1':f,'abs_error':abs(got-f)}
    C.pre={'E0023_start_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'E0023_start_checkpoint_sha256':CK23[seed],'E0019_checkpoint_sha256':CK19[seed],'E0032_raw_checkpoint_sha256':E32_RAW_CK[seed],'epoch_zero_callback_max_abs_error_vs_E0023_start_state':(v20-original_vec(candidate)).abs().max().item(),
           'epoch_zero_callback_mean':v20.mean().item(),'saved_E0023_start_scalar':ck20['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':flags['ema0_state'],'ema_epoch_zero_vector_equals_raw_exactly':flags['ema0_vec'],'ema_swap_restores_exactly':flags['swap_restore'],
           'candidate_initial_state_exact':flags_init,'perturbed_codes_differ':flags['codes_differ'],'perturbed_validation_differs':flags['val_differs'],'state_restored_exactly':flags['restored'],'locked_reference_replay':replay,'frozen_tensor_count_checked':frozen_log,
           'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'E0032_ema_locked':{'threshold':S.e32_ema_ref[seed][0],'f1':S.e32_ema_ref[seed][1],'epoch':S.e32_ema_ref[seed][2]}}
    if caches: C.pre['cache_build_seconds']=C.cache_seconds
    return C

def run_fit(S,C,view,total_updates,internal=None,log_every=0):
    cand=C.new_candidate(); ema=EMA(cand,C.names); seed=C.seed
    st={'best':float('inf'),'best_state':None,'best_epoch':None,'rbest':float('inf'),'rbest_state':None,'rbest_epoch':None,'curve':[],'rcurve':[],'raw_hash':[],'epoch0_state':None}
    def raw_hash(): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(cand.state_dict().items()))).hexdigest()
    def train_ema(model,indices,dual):
        ema.sync(); loss=C.train_batch(view,model,indices,dual); ema.pending=True; return loss
    def val_ema(model,look):
        if ema.ema is None: ema.start()
        ema.sync(); epoch=len(st['curve']); assert epoch==look
        st['raw_hash'].append(raw_hash())
        rvec=C.validation(model); rv=rvec.mean().item(); st['rcurve'].append(rv)
        if rv<st['rbest']: st['rbest']=rv; st['rbest_epoch']=epoch; st['rbest_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch==0: st['epoch0_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
        vec=ema.evaluate(lambda: C.validation(model)); value=vec.mean().item(); st['curve'].append(value)
        if value<st['best']: st['best']=value; st['best_epoch']=epoch; st['best_state']=ema.state()
        if epoch==0: assert torch.equal(rvec,vec)
        return vec
    lrlog=LRLog()
    with lrlog: result,trace,sources,rows=fit_pool(S,cand,seed,view.N,total_updates,EVERY,train_ema,val_ema,internal,{k:v.detach().clone() for k,v in cand.state_dict().items()},log_every=log_every)
    return SimpleNamespace(cand=cand,ema=ema,st=st,lrlog=lrlog,result=result,trace=trace,sources=sources,rows=rows)

def e32_refs(S,seed):
    r=S.r32[seed]/str(seed); cv=read(r/'fit/ema_validation_curve.json')
    return {'trace':read(r/'fit/actual_update_trace.json')['batches'],'sources':read(r/'fit/batch_source_log.json')['sources_by_update'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'cv':cv}

def equivalence_gate(S,C):
    """With the pool restricted to the original 384 graphs and a look every 12 updates, fit_pool must reproduce E0032's first 24 updates."""
    ref=e32_refs(S,C.seed); R=run_fit(S,C,sub_view(C.view,NPILOT),24)
    chk={'batch_trace_24_updates_equal':R.trace==ref['trace'][:24],'dual_original_source_pattern_equal':''.join(R.sources)==ref['sources'][:24]=='O'*12+'D'*12,
         'raw_state_hashes_looks_0_1_2_equal':R.st['raw_hash']==ref['hashes'][:3],'dev_raw_nll_looks_0_1_2_equal_exact':R.st['rcurve']==ref['rnll'][:3],'dev_ema_nll_looks_0_1_2_equal_exact':R.st['curve']==ref['enll'][:3],
         'learning_rate_constant':all(x==[LR0] for x in R.lrlog.lrs) and len(R.lrlog.lrs)==24}
    return {'seed':C.seed,'reference':str(S.r32[C.seed]/str(C.seed)/'fit'),'checks':chk,'max_abs_dev_raw_nll_diff':max(abs(x-y) for x,y in zip(R.st['rcurve'],ref['rnll'][:3])),'passed':all(chk.values()),'optimizer_steps':R.result['optimizer_steps'],'looks':R.result['looks'],'seconds':R.result['seconds']}

def pool_gate_and_bench(S,C,workers,bench):
    model=C.ctl32r; target=S.target
    with torch.no_grad(): res=model.residual(S.encode(model,S.dev))
    arch=np.load(S.r32[C.seed]/f'{C.seed}/raw/grid_f1_per_graph_99_thresholds.npy'); assert arch.shape==(99,64)
    info={'seed':C.seed,'workers':workers}
    t=time.perf_counter(); gp=grid_pool(S,model,res,target,workers); info['pool_seconds']=time.perf_counter()-t
    info['pool_equals_archived_exactly']=bool(np.array_equal(gp,arch)); info['pool_max_abs_diff_vs_archived']=float(np.abs(gp-arch).max())
    gs=None
    if bench or not info['pool_equals_archived_exactly']:
        t=time.perf_counter(); gs=grid_seq(S,model,res,target); info['sequential_seconds']=time.perf_counter()-t
        info['sequential_equals_archived_exactly']=bool(np.array_equal(gs,arch)); info['sequential_max_abs_diff_vs_archived']=float(np.abs(gs-arch).max())
    info['use_pool']=info['pool_equals_archived_exactly']
    info['passed']=info['pool_equals_archived_exactly']
    bres=None
    if bench:
        bres={'load_average_at_start':os.getloadavg(),'cpu_count':os.cpu_count(),'note':'timing only; nothing evidential runs on MPS','grid_99_thresholds':{'sequential_cpu_seconds':info['sequential_seconds'],'process_pool_seconds':info['pool_seconds'],'process_pool_workers':workers,'process_pool_max_abs_f1_diff_vs_sequential':float(np.abs(gp-gs).max())}}
        t=time.perf_counter(); gk=grid_stacked(S,model,res,target); bres['grid_99_thresholds']['stacked_6336_cpu_seconds']=time.perf_counter()-t; bres['grid_99_thresholds']['stacked_cpu_max_abs_f1_diff_vs_sequential']=float(np.abs(gk-gs).max())
        try:
            mps=torch.backends.mps.is_available(); bres['grid_99_thresholds']['mps_available']=mps
            if mps:
                torch.use_deterministic_algorithms(False)
                try:
                    t=time.perf_counter(); gm=grid_stacked(S,model,res,target,'mps'); bres['grid_99_thresholds']['stacked_6336_mps_seconds_incl_transfer_and_first_call_compile']=time.perf_counter()-t
                    bres['grid_99_thresholds']['stacked_mps_max_abs_f1_diff_vs_sequential']=float(np.abs(gm-gs).max())
                    t=time.perf_counter(); gm2=grid_stacked(S,model,res,target,'mps'); bres['grid_99_thresholds']['stacked_6336_mps_seconds_second_call']=time.perf_counter()-t
                finally: torch.use_deterministic_algorithms(True)
        except Exception as e: bres['grid_99_thresholds']['mps_error']=repr(e)
        def upd(device,n=100):
            m=C.new_candidate(); m.to(device); m.train(); m.requires_grad_(False); ps=[v.requires_grad_(True) for k,v in m.named_parameters() if k.startswith(S.trainable)]
            opt=torch.optim.Adam(ps,lr=LR0); view=C.view; perm=torch.randperm(view.N,generator=torch.Generator().manual_seed(0)).split(BATCH); mv=lambda xs:[x.to(device) for x in xs]
            def step(k):
                idx=perm[k%len(perm)]; opt.zero_grad(set_to_none=True)
                codes=m.encode(*mv(p[idx] for p in view.train[:3])); ids=idx.tolist()
                pos=S.link_nll(m,(codes,*mv(S.collate(view.cache,ids)[1:]))); ns=S.collate(view.neg,ids)
                loss=(pos+COEF*S.link_nll(m,(codes,*mv(ns[1:])))).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(ps,10,error_if_nonfinite=True); opt.step()
            step(0)  # warm-up update (not timed)
            if device=='mps': torch.mps.synchronize()
            t=time.perf_counter()
            for k in range(1,n+1): step(k)
            if device=='mps': torch.mps.synchronize()
            return time.perf_counter()-t
        bres['updates_100_batch32']={'cpu_seconds':upd('cpu'),'note':'one untimed warm-up update; batches taken from the training pool with a fixed generator; throwaway model copy'}
        try:
            torch.use_deterministic_algorithms(False)
            try: bres['updates_100_batch32']['mps_seconds']=upd('mps')
            finally: torch.use_deterministic_algorithms(True)
        except Exception as e: bres['updates_100_batch32']['mps_error']=repr(e)
    return info,bres

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=('preflight','fit','score')); ap.add_argument('--seed',type=int,default=None)
    ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--data-dir',required=True,type=Path)
    ap.add_argument('--start-epoch',type=float,default=None); ap.add_argument('--pool-workers',type=int,default=4); a=ap.parse_args()
    T0=a.start_epoch if a.start_epoch is not None else time.time()
    def elapsed(): return time.time()-T0
    S=setup(a); out=S.out; baseline=S.baseline; encode=S.encode
    pdir=out/'preflight'
    if a.mode=='preflight':
        pdir.mkdir(exist_ok=True); baseline.write(pdir/'dual_checks.json',S.dual_checks)
        perm=np.random.default_rng(PERM_SEED).permutation(64); baseline.write(out/'split.json',{'rng_seed':PERM_SEED,'permutation':perm.tolist(),'half_A':perm[:32].tolist(),'half_B':perm[32:].tolist()})
        eq={}; pg={}; bench=None
        for seed in SEEDS:
            (pdir/str(seed)).mkdir(exist_ok=True); t=time.perf_counter(); C=seed_ctx(S,seed,True); baseline.write(pdir/str(seed)/'preflight.json',C.pre); print('seed',seed,'preflight checks passed; caches',round(C.cache_seconds,1),'s',flush=True)
            eq[seed]=equivalence_gate(S,C); baseline.write(pdir/'equivalence_gate.json',{str(k):v for k,v in eq.items()}); print('equivalence gate seed',seed,eq[seed]['passed'],flush=True)
            if not eq[seed]['passed']: raise SystemExit('E0033 EQUIVALENCE GATE FAILED '+json.dumps(eq[seed]))
            pg[seed],b=pool_gate_and_bench(S,C,a.pool_workers,bench=(seed==SEEDS[0]))
            if b is not None: bench=b
            baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}); print('pool gate seed',seed,pg[seed],flush=True)
            if bench is not None: baseline.write(pdir/'timing_benchmark.json',bench)
        baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}|{'use_pool_for_scoring':all(v['use_pool'] for v in pg.values())})
        print('preflight done',round(elapsed(),1),flush=True); return
    if a.mode=='fit':
        seed=a.seed; assert seed in SEEDS and json.loads((pdir/'equivalence_gate.json').read_text())[str(seed)]['passed']
        for d in ('raw','ema','fit'): (out/str(seed)/d).mkdir(parents=True,exist_ok=True)
        (out/'README.txt').write_text('E0033 attempt. fit/ema_selected_internal/ (per seed) holds the raw weights at the EMA-selected look and the learning curve, written by fit_pool; it is not a raw-selected fit output.\nfit/batch_source_log.json records for each of the 17,280 updates whether the batch read original (O) or dual (D) tensors.\n')
        C=seed_ctx(S,seed,True); baseline.write(out/str(seed)/'preflight.json',C.pre); fitdir=out/str(seed)/'fit'; internal=fitdir/'ema_selected_internal'
        t=time.perf_counter(); R=run_fit(S,C,C.view,TOTAL_UPDATES,internal,log_every=120); fit_seconds=time.perf_counter()-t
        st,lrlog,result,trace,sources,ema=R.st,R.lrlog,R.result,R.trace,R.sources,R.ema; rc=st['rcurve']
        assert result['optimizer_steps']==TOTAL_UPDATES and ema.updates==TOTAL_UPDATES and len(st['curve'])==1441 and len(rc)==1441 and len(st['raw_hash'])==1441 and len(sources)==TOTAL_UPDATES
        assert lrlog.types=={torch.optim.Adam} and lrlog.groups=={1} and len(lrlog.lrs)==TOTAL_UPDATES and all(x==[LR0] for x in lrlog.lrs)
        baseline.write(fitdir/'per_update_learning_rates.json',{'optimizer':'torch.optim.Adam (unmodified, no schedule)','count':len(lrlog.lrs),'all_equal_1e-3':True,'lrs':[x[0] for x in lrlog.lrs]})
        expected=''.join('D' if (i//(NPOOL//BATCH))%2==1 else 'O' for i in range(TOTAL_UPDATES))
        baseline.write(fitdir/'batch_source_log.json',{'updates':TOTAL_UPDATES,'legend':'O=original tensors (odd passes), D=dual tensors (even passes); a pass is randperm(3072) split into 96 batches; 180 passes; a look every 12 updates','sources_by_update':''.join(sources)})
        rawdir=out/str(seed)/'raw'; emadir=out/str(seed)/'ema'
        torch.save({'model':st['rbest_state'],'epoch':st['rbest_epoch'],'validation_nll':st['rbest']},rawdir/'checkpoint.pt'); torch.save({'model':st['best_state'],'epoch':st['best_epoch'],'validation_nll':st['best']},emadir/'checkpoint.pt')
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'validation_nll_by_epoch':st['curve'],'selected_epoch':st['best_epoch'],'selected_validation_nll':st['best'],'raw_validation_nll_by_epoch':rc,'raw_selected_epoch':st['rbest_epoch'],'raw_selected_validation_nll':st['rbest'],'raw_state_sha256_by_epoch':st['raw_hash'],'note':'epoch = look = 12 updates'})
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':TOTAL_UPDATES,'batches':trace})
        assert st['rbest_epoch']==min(range(1441),key=lambda i:(rc[i],i)) and st['best_epoch']==min(range(1441),key=lambda i:(st['curve'][i],i))
        def st_equal(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
        passes=[sorted(i for b in trace[p*96:(p+1)*96] for i in b) for p in range(180)]
        ident={'trace_17280_updates':len(trace)==TOTAL_UPDATES,'every_pass_visits_each_pool_graph_once':all(x==list(range(NPOOL)) for x in passes),'epoch0_raw_state_equals_E0023_start':st_equal(st['epoch0_state'],C.src),
               'lr_constant_1e-3_all_updates':all(x==[LR0] for x in lrlog.lrs) and lrlog.types=={torch.optim.Adam} and lrlog.groups=={1},'even_passes_dual_odd_passes_original_per_batch_log':''.join(sources)==expected and sources.count('D')==TOTAL_UPDATES//2,
               'looks_1441':len(rc)==1441 and len(st['curve'])==1441,'raw_state_hashes_1441':len(st['raw_hash'])==1441,'optimizer_updates':len(lrlog.lrs)}
        ident['all_passed']=all(v for k,v in ident.items() if k!='optimizer_updates'); baseline.write(fitdir/'identity_checks.json',ident)
        diag={}
        for nm,pth in (('raw',rawdir),('ema',emadir)):
            ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=C.create().eval(); mm.load_state_dict(ld['model'],strict=True)
            C.frozen_log[nm+'_selected']=C.frozen_equal(ld['model'],nm+'_selected')
            vv=C.validation(mm); ov=C.original_vec(mm); torch.testing.assert_close(vv,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(vv.mean(),torch.tensor(ld['validation_nll']),rtol=1.3e-6,atol=1e-5)
            diag[nm]={'epoch':ld['epoch'],'vector_max_abs_error':(vv-ov).abs().max().item(),'callback_mean':vv.mean().item(),'checkpoint_scalar':ld['validation_nll'],'checkpoint_sha256':sha(pth/'checkpoint.pt')}
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'selected_diagnostics':diag,'fit_seconds':fit_seconds,'optimizer_steps':TOTAL_UPDATES,'ema_selected_epoch':st['best_epoch'],'raw_selected_epoch':st['rbest_epoch'],'frozen_tensor_checks':C.frozen_log,'cache_build_seconds':C.cache_seconds,'elapsed_at_end':elapsed()})
        if not ident['all_passed']: raise SystemExit('E0033 IDENTITY CHECKS FAILED '+json.dumps(ident))
        baseline.write(out/str(seed)/'fit_done.json',{'seed':seed,'fit_seconds':fit_seconds,'raw_epoch':st['rbest_epoch'],'ema_epoch':st['best_epoch']}); print('fit done seed',seed,round(fit_seconds,1),flush=True); return
    # ---------------- score ----------------
    gate=read(pdir/'pool_gate.json'); use_pool=bool(gate['use_pool_for_scoring']); eqg=read(pdir/'equivalence_gate.json'); assert all(v['passed'] for v in eqg.values())
    perm=np.random.default_rng(PERM_SEED).permutation(64)
    summary={'experiment_id':'E0033','runner_sha256':S.runner_sha,'plan_sha256':PLAN_SHA,'generate_jl_sha256':GEN_SHA,'data_manifest_sha256':S.data_manifest_sha,'labelling_confirmed':True,'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'equivalence_gate':eqg,'pool_gate':gate,'grid_method':'process_pool' if use_pool else 'sequential','seeds':{}}
    G={}; F={}; grid_agrees={}; blocks={}; deltas={n:[] for n in ('raw_minus_E0032_raw','ema_minus_E0032_raw','ema_minus_raw','raw_matched_minus_shuffled')}
    for seed in SEEDS:
        C=seed_ctx(S,seed,False); dev,target=S.dev,S.target; fitdir=out/str(seed)/'fit'; rawdir=out/str(seed)/'raw'; emadir=out/str(seed)/'ema'; (out/str(seed)/'E0032_raw').mkdir(exist_ok=True)
        assert read(out/str(seed)/'fit_done.json')['seed']==seed; ident=read(fitdir/'identity_checks.json'); assert ident['all_passed']
        models={'E0032_raw':C.ctl32r}; loaded={}
        for nm,pth in (('raw',rawdir),('ema',emadir)):
            ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=C.create().eval(); mm.load_state_dict(ld['model'],strict=True); models[nm]=mm; loaded[nm]=ld
        epochs={'E0032_raw':C.ck32r['epoch'],'raw':loaded['raw']['epoch'],'ema':loaded['ema']['epoch']}
        scalars={'E0032_raw':C.ck32r['validation_nll'],'raw':loaded['raw']['validation_nll'],'ema':loaded['ema']['validation_nll']}
        locked={'E0032_raw':E32_RAW_REF[seed]}
        e32rows=read(S.r32[seed]/f'{seed}/per_graph.json'); assert [r['sample_id'] for r in e32rows]==[r['sample_id'] for r in S.cohort['validation']]
        rows=[{'sample_id':r['sample_id'],'donor_id':S.cohort['validation'][(i-1)%64]['sample_id']} for i,r in enumerate(S.cohort['validation'])]; summaries={}
        for arm in ARMS:
            model=models[arm]; d=out/str(seed)/arm; codes=encode(model,dev); assert codes.shape==(64,64,16) and codes.dtype==torch.float32
            C.frozen_equal(model.state_dict(),arm+'_scored')
            val=C.validation(model); ov=C.original_vec(model); torch.testing.assert_close(val,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(val.mean(),torch.tensor(scalars[arm]),rtol=1.3e-6,atol=1e-5)
            baseline.write(d/'selected-validation-callback.json',{'callback_vector_shape':list(val.shape),'vector_max_abs_error':(val-ov).abs().max().item(),'callback_mean':val.mean().item(),'saved_checkpoint_scalar':scalars[arm],'rtol':1.3e-6,'atol':1e-5,'passed':True})
            with torch.no_grad(): residual0=model.residual(encode(model,dev))
            t=time.perf_counter(); Gm=grid_pool(S,model,residual0,target,a.pool_workers) if use_pool else grid_seq(S,model,residual0,target); gsec=time.perf_counter()-t
            np.save(d/'grid_f1_per_graph_99_thresholds.npy',Gm); G[(seed,arm)]=Gm
            extra={}
            if arm=='E0032_raw':
                arch=np.load(S.r32[seed]/f'{seed}/raw/grid_f1_per_graph_99_thresholds.npy'); extra['grid_equals_E0032_archived_exactly']=bool(np.array_equal(Gm,arch)); extra['grid_max_abs_diff_vs_E0032_archived']=float(np.abs(Gm-arch).max())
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
            if arm=='E0032_raw':
                pg_=np.array([rows[i][arm]['matched']['f1'] for i in range(64)]); stored=np.array([r['raw']['matched']['f1'] for r in e32rows])
                info['per_graph_max_abs_diff_vs_E0032_archived_rows']=float(np.abs(pg_-stored).max()); assert info['per_graph_max_abs_diff_vs_E0032_archived_rows']<=1e-6
            S.verify_nll(model,dev); S.verify_nll(model,tuple(p[:NPILOT] for p in S.train))
            def infer():
                with torch.no_grad(): return S.rollout(model,model.residual(encode(model,dev)),selected['threshold'])
            infer(); tm=[]
            for _ in range(5):
                t0=time.perf_counter(); infer(); tm.append(time.perf_counter()-t0)
            info['warm_64_graph_seconds']=tm; info['median_warm_64_graph_seconds']=sorted(tm)[2]
            summaries[arm]=info
        for name,(x,y) in {'raw_minus_E0032_raw':('raw','E0032_raw'),'ema_minus_E0032_raw':('ema','E0032_raw'),'ema_minus_raw':('ema','raw')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['raw_matched_minus_shuffled'].append([rows[i]['raw']['matched']['f1']-rows[i]['raw']['shuffled']['f1'] for i in range(64)])
        F[seed]={arm:np.array([rows[i][arm]['matched']['f1'] for i in range(64)]) for arm in ARMS}
        baseline.write(out/str(seed)/'per_graph.json',rows)
        # NLL block medians next to E0032's
        cv33=read(fitdir/'ema_validation_curve.json'); r32=S.r32[seed]/str(seed); cv32=read(r32/'fit/ema_validation_curve.json')
        def train_curve(p):
            rr=list(csv.reader(open(p)))[1:]; assert len(rr)==1441; return [float(x[1]) for x in rr[1:]]
        tc33=train_curve(fitdir/'ema_selected_internal/learning_curve.csv'); tc32=train_curve(r32/'fit/ema_selected_internal/learning_curve.csv')
        def med(c,a_,b_,off): return float(np.median(c[a_-off:b_-off+1]))
        blocks[seed]={f'{a_}-{b_}':{'train_nll_E0033':med(tc33,a_,b_,1),'train_nll_E0032':med(tc32,a_,b_,1),'dev_raw_nll_E0033':med(cv33['raw_validation_nll_by_epoch'],a_,b_,0),'dev_raw_nll_E0032':med(cv32['raw_validation_nll_by_epoch'],a_,b_,0),'dev_ema_nll_E0033':med(cv33['validation_nll_by_epoch'],a_,b_,0),'dev_ema_nll_E0032':med(cv32['validation_nll_by_epoch'],a_,b_,0)} for a_,b_ in BLOCKS}
        blocks[seed]['note']='looks inclusive (E0032 epochs = 12 updates = one pass over 384; E0033 looks = 12 updates = 1/8 pass over 3,072); training NLL is the mean per-graph training loss during the updates of the look (even passes on duals); development NLL is on the original 64 development graphs'
        fe=read(fitdir/'fit_evidence_before_scoring.json')
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates':TOTAL_UPDATES,'raw_selected_epoch':loaded['raw']['epoch'],'ema_selected_epoch':loaded['ema']['epoch'],'raw_curve_argmin_epoch':cv33['raw_selected_epoch'],'ema_curve_argmin_epoch':cv33['selected_epoch'],'fit_seconds':fe['fit_seconds'],'cache_build_seconds':fe['cache_build_seconds'],
                                     'identity_checks':ident,'frozen_tensor_checks':C.frozen_log,'nll_blocks':blocks[seed],'raw_dev_nll_min':cv33['raw_selected_validation_nll'],'raw_dev_nll_at_1440':cv33['raw_validation_nll_by_epoch'][1440],'ema_dev_nll_min':cv33['selected_validation_nll'],'preflight':C.pre['locked_reference_replay']}
        baseline.write(out/'summary.json',summary)
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['raw_minus_E0032_raw']
    desc={'split_rng_seed':PERM_SEED,'note':'threshold-only; descriptive, never a decision input; computed from the 99-threshold per-graph grids of the fixed selected states'}
    for kind,fn in (('cross_fitted',lambda g: crossfit(g,perm)[0]),('leave_one_out',lambda g: loo(g)[0])):
        per={arm:{s:fn(G[(s,arm)]) for s in SEEDS} for arm in ARMS}
        desc[kind]={'raw_candidate_mean_f1':float(np.mean([per['raw'][s].mean() for s in SEEDS])),'E0032_raw_mean_f1':float(np.mean([per['E0032_raw'][s].mean() for s in SEEDS])),'ema_candidate_mean_f1':float(np.mean([per['ema'][s].mean() for s in SEEDS])),
                    'primary_contrast_raw_minus_E0032_raw':baseline.bootstrap([per['raw'][s]-per['E0032_raw'][s] for s in SEEDS]),'ema_minus_E0032_raw':baseline.bootstrap([per['ema'][s]-per['E0032_raw'][s] for s in SEEDS])}
    summary['descriptive_selection_corrected']=desc; summary['nll_blocks_by_seed']={str(s):blocks[s] for s in SEEDS}
    summary['grid_argmax_threshold_agrees_with_calibration']={f'{k[0]}/{k[1]}':v for k,v in grid_agrees.items()}
    summary['all_checks_passed']=bool(all(summary['seeds'][str(s)]['identity_checks']['all_passed'] for s in SEEDS) and all(v['passed'] for v in eqg.values()) and summary['dual_checks_all_passed'] and summary['labelling_confirmed'])
    summary['qualifies']=bool(summary['all_checks_passed'] and q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0)
    summary['total_seconds']=elapsed(); baseline.write(out/'summary.json',summary); print('done',round(elapsed(),1),flush=True)

if __name__=='__main__': main()
