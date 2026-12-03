"""E0031: cross-fitted checkpoint and threshold selection on the replayed E0029 trajectory. Replays E0029's 1440-epoch fit exactly; no decision changes."""
import argparse, hashlib, importlib.util, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook as _regpre

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
E19_MANIFEST="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
E23_MANIFEST="1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6"
E27_MANIFEST="3cb6f338314fa35b724cb60ccb1772d79162c987ce874cf50f46ecf85e96bd85"
E28_MANIFEST="7bdacd4ba4509454ca80c2447bb1ea9c2b614aa38f1e94c6986fb62698f20449"
E29_MANIFEST="2097a923cabf1d038a15ec64442348c691d5236f2857072fe59697975147b2f9"
E30_MANIFEST="56edfcb233eaefa30fe9b294ab7f411fc479cb0b25586a613780c979f1c73639"
EPOCHS29=1440; TOTAL_UPDATES=17280; E28_UPDATES=8640; LR0=1e-3
REF23={7:(.56,.8632742138579488),17:(.56,.8544828649610281)}
CK23={7:"c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee",17:"cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9"}
EP23={7:60,17:59}
REF27R={7:(.54,.8730546608567238),17:(.62,.8615403044968843)}; EP27R={7:340,17:356}
CK27R={7:"f68cf61dfa92da3209342075aff56ec604bd83358029510fe5fe33c6418eab7c",17:"1005b6081f6106aa37c0b149e77fb8f2613002ac4715b53d942c296d219c5578"}
REF28R={7:(.45,.8746602507308125),17:(.58,.8656154405325651)}; EP28R={7:610,17:709}
CK28R={7:"088efe758868746031611493dddfb653aeec886fdf5b3253ea003732a585c85e",17:"c2d66e6f14248d78e228fbe6be5e069289761d2c8953bf081f6555db40c6fc78"}
REF28E={7:(.52,.8765562465414405),17:(.60,.8661943357437849)}; EP28E={7:615,17:718}
CK28E={7:"61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec",17:"68e8e522a6a3ea404d1083434e2a5fb094bdcdc501b523de751a7cfe2bd86884"}
REF29R={7:(.50,.8765756711363792),17:(.64,.8688966548070312)}; EP29R={7:789,17:1169}
CK29R={7:"39bea61e314bb32cabadb6d34be9dc25e35a5bbabf254bad9233b3b74b9d42d8",17:"82d4e6b4cc687d3de957135f5d88bbc843aef833569e4c0327f8f7e35a7b53b9"}
TR28={7:"0d0cddf3733da0bc33eb188c7f37336f30cb6b5ddc3c1ddf4dd81030444cf240",17:"be27c72b33ef27347edc6d8447d0ba880e85f3cd54e21250490cff9338fc7173"}
CV28={7:"e91fd49a09aa0e9cfde2de7545d3338194b3bf0d84d44ff2279951b48bdb2dc5",17:"e61b934d81f82f952197a87212736af94e36d63a7d362f9ed47ae8375dbdc500"}
LC28={7:"a879776292631d3763e76b1c5266aeffea48176aac0f8bbe4f14dd63d758bbfb",17:"00bd5bdbc9ea07100f17085dfca9c6db8ac5ac003437df75f19c3ebdc46dda6b"}
DECAY=.99
REF19={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
CK19={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
COEF=.25
SEEDS=(7,17); HS=(360,720,1440)
PERM_SEED=20261204; BOOT_SEED=20261202; SENS_SEED=20261205; NSENS=200; RESAMPLES=10_000; MAX_NEW_STATES=120
CAP_SECONDS=1800; PROJECTION_CAP=1800; SENS_STOP_SECONDS=1620; ANALYSIS_ESTIMATE=200.0

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

class LRLog:
    """Records the learning rate of every optimizer step via torch's global step-pre-hook (observation only; nothing is modified)."""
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

def crossfit(G,perm):
    """G: (99,64) per-graph F1 grid. Threshold-only cross-fit for one fixed state. Ties -> lowest threshold."""
    A,B=perm[:32],perm[32:]
    ia=int(np.argmax(G[:,A].mean(axis=1))); ib=int(np.argmax(G[:,B].mean(axis=1)))
    cf=np.empty(64); cf[B]=G[ia,B]; cf[A]=G[ib,A]
    return cf,ia,ib

def boot(diff_by_seed,baseline_unused=None):
    by=np.array(diff_by_seed,dtype=np.float64); paired=by.mean(axis=0)
    rng=np.random.default_rng(BOOT_SEED); s=rng.integers(64,size=(RESAMPLES,64))
    d={str(k):float(v) for k,v in zip(SEEDS,by.mean(axis=1))}
    return {'seed_deltas':d,'mean_delta':float(paired.mean()),'interval_95':np.percentile(paired[s].mean(axis=1),[2.5,97.5]).tolist(),'seed':BOOT_SEED,'resamples':RESAMPLES,'units':64,'seeds_positive':sum(1 for v in d.values() if v>0)}

def earliest_argmin(N,perm_half,H):
    """Earliest argmin over epochs 0..H of the mean per-graph raw NLL on the half (float64 means)."""
    return int(np.argmin(N[:H+1][:,perm_half].astype(np.float64).mean(axis=1)))

def q3(x): return {'mean':float(np.mean(x)),'p2.5':float(np.percentile(x,2.5)),'p97.5':float(np.percentile(x,97.5))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--start-epoch',type=float,default=None); a=ap.parse_args()
    T0=a.start_epoch if a.start_epoch is not None else time.time()
    def elapsed(): return time.time()-T0
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True)
    attempt=out.parent if out.name=='preflight' else out
    assert sha(HERE/'run_experiment.py')==sha(attempt/'launch-run_experiment.py')  # launch copy equals executed runner
    runner_sha=sha(HERE/'run_experiment.py')
    e19=HERE.parent/'E0019/run_experiment.py'; assert sha(e19)=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    ref=load(e19,'e0019_reference')
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002()
    digest,encode=e0003.digest,e0003.encode
    def manifest_files(path,expected,eid):
        assert digest(path)==expected; m=read(path); assert m['experiment_id']==eid; return {x['path']:x for x in m['artifacts']}
    r19=root/'E0019/attempt-01'; r23=root/'E0023/attempt-01'; r27=root/'E0027/attempt-01'; r28=root/'E0028/attempt-01'; r29=root/'E0029/attempt-01'; r30=root/'E0030/attempt-01'
    f19=manifest_files(r19/'artifact-manifest.json',E19_MANIFEST,'E0019'); f23=manifest_files(r23/'artifact-manifest.json',E23_MANIFEST,'E0023'); f27=manifest_files(r27/'artifact-manifest.json',E27_MANIFEST,'E0027'); f28=manifest_files(r28/'artifact-manifest.json',E28_MANIFEST,'E0028')
    f29=manifest_files(r29/'artifact-manifest.json',E29_MANIFEST,'E0029'); f30=manifest_files(r30/'artifact-manifest.json',E30_MANIFEST,'E0030')
    def verify(path,base,files):
        item=files[str(path.relative_to(base))]; assert path.stat().st_size==item['size_bytes'] and digest(path)==item['sha256']; return item['sha256']
    for seed in SEEDS:
        assert verify(r19/f'{seed}/candidate/checkpoint.pt',r19,f19)==CK19[seed]
        assert verify(r23/f'{seed}/candidate/checkpoint.pt',r23,f23)==CK23[seed]
        assert verify(r27/f'{seed}/raw/checkpoint.pt',r27,f27)==CK27R[seed]
        assert verify(r28/f'{seed}/raw/checkpoint.pt',r28,f28)==CK28R[seed]
        assert verify(r28/f'{seed}/fit/raw_fit/learning_curve.csv',r28,f28)==LC28[seed]
        assert verify(r28/f'{seed}/ema/checkpoint.pt',r28,f28)==CK28E[seed]
        assert verify(r28/f'{seed}/fit/actual_update_trace.json',r28,f28)==TR28[seed]
        assert verify(r29/f'{seed}/raw/checkpoint.pt',r29,f29)==CK29R[seed]
        verify(r29/f'{seed}/fit/actual_update_trace.json',r29,f29); verify(r29/f'{seed}/fit/ema_validation_curve.json',r29,f29)
    verify(r23/'summary.json',r23,f23); supp=read(r23/'summary.json')
    verify(r27/'summary.json',r27,f27); s27=read(r27/'summary.json'); verify(r28/'summary.json',r28,f28); s28=read(r28/'summary.json')
    verify(r29/'summary.json',r29,f29); s29=read(r29/'summary.json'); verify(r30/'summary.json',r30,f30); s30=read(r30/'summary.json'); verify(r30/'grids.json',r30,f30)
    for seed in SEEDS:
        sc=supp['seeds'][str(seed)]['arms']['candidate']; assert sc['checkpoint_epoch']==EP23[seed] and sc['threshold']==REF23[seed][0] and abs(sc['validation_free_f1']-REF23[seed][1])<=1e-12
        sc=s27['seeds'][str(seed)]['arms']['raw']; assert sc['checkpoint_epoch']==EP27R[seed] and sc['threshold']==REF27R[seed][0] and abs(sc['validation_free_f1']-REF27R[seed][1])<=1e-12
        for key,ref_,ep in (('raw',REF28R[seed],EP28R[seed]),('ema',REF28E[seed],EP28E[seed])):
            sc=s28['seeds'][str(seed)]['arms'][key]; assert sc['checkpoint_epoch']==ep and sc['threshold']==ref_[0] and abs(sc['validation_free_f1']-ref_[1])<=1e-12
        sc=s29['seeds'][str(seed)]['arms']['raw']; assert sc['checkpoint_epoch']==EP29R[seed] and sc['threshold']==REF29R[seed][0] and abs(sc['validation_free_f1']-REF29R[seed][1])<=1e-12 and s29['seeds'][str(seed)]['raw_selected_epoch']==EP29R[seed]
    b=root/'B0000/attempt-01'; bm=b/'artifact-manifest.json'; assert digest(bm)=='542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
    bfiles={x['path']:x for x in read(bm)['artifacts']}
    def vb(p): return verify(p,b,bfiles)
    results=b/'results'; cohort=read(results/'cohort.json'); vb(results/'cohort.json'); prov=read(results/'manifest.json'); vb(results/'manifest.json')
    hist=a.main_checkout/'analysis/atom_tables/autoencoder'; sys.path.insert(0,str(hist))
    from evaluate_decoding import metrics,pack,rollout
    from test_parent_scorer import NonlinearScorer,cache_likelihood,collate,link_nll
    from train import AtomAutoencoder,get_loader,initialize,prepare,verify_nll
    import yaml
    import QuantumGrav.models.autoregressive_decoder as decoder
    baseline=e0003.load_baseline(); assert baseline.SPLIT_SHA=='6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5'
    assert sha(AUDIT/'experiments/autoencoder-program/baseline/run.py')=='441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    assert digest(Path(decoder.__file__))==baseline.DECODER_SHA=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.module_digests(a.main_checkout,Path('analysis'))==prov['historical_source_sha256']
    folds,co=baseline.read_pilot(AUDIT/'experiments/minkowski64-pilot'); assert co==cohort
    assert 'test' not in folds or True  # the test fold is never used below
    data={k:prepare(v) for k,v in folds.items() if k in ('train','validation')}; train,dev=data['train'],data['validation']; assert len(train[0])==384 and len(dev[0])==64
    ordered,omitted=e0003.omitted_pairs(*train[-2:]); assert int(omitted.sum())>0
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    assert (e0002.EPOCHS,e0002.BATCH,e0002.LEARNING_RATE,e0002.CLIP)==(60,32,.001,10)
    e0002.EPOCHS=EPOCHS29; assert e0002.EPOCHS==1440 and e0002.EPOCHS*12==TOTAL_UPDATES  # in-memory only; E0002's file is untouched
    trainable=e0002.HEAD+e0002.ENCODER
    candidate_type=e0004.birth_gap_scorer(NonlinearScorer)
    if not (out/'cohort.json').exists(): baseline.write(out/'cohort.json',cohort)
    (out/'README.txt').write_text('E0031 attempt-01.\nfit/ema_selected_internal/ (per seed) holds the raw weights at the EMA-selected epoch and the EMA curve, written by e0002.fit; it is not a raw-selected fit output.\nnll_per_graph.npy is the 1441x64 float32 raw development NLL matrix (epoch x graph).\n')
    donor=torch.arange(64).roll(1); target=dev[-2]; altered=target[donor]; assert not torch.equal(target,altered)
    summary={'experiment_id':'E0031','runner_sha256':runner_sha,'seeds':{}}
    ctx={}; seed_seconds=[]; fit_seconds_all={}
    for seed in SEEDS:
        seed_t=time.perf_counter()
        (out/str(seed)).mkdir(parents=True,exist_ok=True)
        config=results/str(seed)/'decoder.yaml'; vb(config); parsed=yaml.load(config.read_text(),Loader=get_loader())['decoder']
        torch.manual_seed(seed); base,latent,_=initialize(parsed,seed,baseline.ATOMS)
        def create(base=base,latent=latent): return ref.install_second_neighbor_residual(ref.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        reference=create(); ck19=torch.load(r19/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); reference.load_state_dict(ck19['model'],strict=True); reference.eval()
        frozen_ref={k:v.detach().clone() for k,v in reference.state_dict().items() if not k.startswith(trainable)}
        assert frozen_ref
        def frozen_equal(st,label,frozen_ref=frozen_ref):
            nt={k:v for k,v in st.items() if not k.startswith(trainable)}
            assert set(nt)==set(frozen_ref),label
            assert all(torch.equal(nt[k],frozen_ref[k]) for k in frozen_ref),label
            return len(frozen_ref)
        frozen_log={}
        ck20=torch.load(r23/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck20['epoch']==EP23[seed]
        control=create(); control.load_state_dict({k:v.clone() for k,v in ck20['model'].items()},strict=True); control.eval()
        ck27r=torch.load(r27/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck27r['epoch']==EP27R[seed]
        ck28r=torch.load(r28/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck28r['epoch']==EP28R[seed]
        ck28e=torch.load(r28/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck28e['epoch']==EP28E[seed]
        ck29r=torch.load(r29/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck29r['epoch']==EP29R[seed]
        ctl27r=create(); ctl27r.load_state_dict({k:v.clone() for k,v in ck27r['model'].items()},strict=True); ctl27r.eval()
        ctl28r=create(); ctl28r.load_state_dict({k:v.clone() for k,v in ck28r['model'].items()},strict=True); ctl28r.eval()
        ctl28e=create(); ctl28e.load_state_dict({k:v.clone() for k,v in ck28e['model'].items()},strict=True); ctl28e.eval()
        ctl29r=create(); ctl29r.load_state_dict({k:v.clone() for k,v in ck29r['model'].items()},strict=True); ctl29r.eval()
        candidate=create(); src={k:v.detach().clone() for k,v in ck20['model'].items()}; candidate.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); candidate.eval()
        flags_init=all(torch.equal(candidate.state_dict()[k],src[k]) for k in src); assert flags_init
        for label,st in (('E0023_start',ck20['model']),('E0027_raw',ck27r['model']),('E0028_raw',ck28r['model']),('E0028_ema',ck28e['model']),('E0029_raw',ck29r['model']),('candidate_initial',candidate.state_dict())): frozen_log[label]=frozen_equal(st,label)
        cache=cache_likelihood(reference,train,encode(reference,train),32); allcache=cache_likelihood(reference,(*train[:-1],ordered),encode(reference,train),32)
        neg=[]
        for g,row in enumerate(allcache):
            codes,parents,children,logits,targets=row; keep=omitted[g,parents,children]; assert not targets[keep].any(); neg.append((codes,parents[keep],children[keep],logits[keep],targets[keep]))
        devbatch=collate(cache_likelihood(reference,dev,encode(reference,dev),32),list(range(64)))
        def train_batch(model,indices,_joint):
            codes=model.encode(*(part[indices] for part in train[:3])); assert codes.shape==(len(indices),64,16) and codes.dtype==torch.float32 and codes.requires_grad
            ids=indices.tolist(); pos=link_nll(model,(codes,*collate(cache,ids)[1:])); ns=collate(neg,ids); assert not ns[-1].any()
            return pos+COEF*link_nll(model,(codes,*ns[1:]))
        def validation(model,_joint): return link_nll(model,(encode(model,dev),*devbatch[1:]))
        def original_vec(model): return model.nll(model.residual(encode(model,dev)),dev[-2],dev[-1])
        # --- preflight ---
        codes20=encode(candidate,dev); assert codes20.shape==(64,64,16) and codes20.dtype==torch.float32
        v20=validation(candidate,True); torch.testing.assert_close(v20,original_vec(candidate),rtol=1.3e-6,atol=1e-5)
        torch.testing.assert_close(v20.mean(),torch.tensor(ck20['validation_nll']),rtol=1.3e-6,atol=1e-5)
        v19=validation(reference,True); torch.testing.assert_close(v19,original_vec(reference),rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(v19.mean(),torch.tensor(ck19['validation_nll']),rtol=1.3e-6,atol=1e-5)
        names=[n for n,_ in candidate.named_parameters() if n.startswith(trainable)]; assert names
        probe=EMA(candidate,names); probe.start(); before={k:v.clone() for k,v in candidate.state_dict().items()}
        cand0=probe.evaluate(lambda: validation(candidate,True))
        flags={}
        flags['swap_restore']=all(torch.equal(candidate.state_dict()[k],before[k]) for k in before); flags['ema0_state']=all(torch.equal(probe.state()[k],src[k]) for k in src); assert flags['swap_restore'] and flags['ema0_state']
        flags['ema0_vec']=torch.equal(cand0,v20); assert flags['ema0_vec']; torch.testing.assert_close(cand0,original_vec(candidate),rtol=1.3e-6,atol=1e-5)
        probe.ema[names[0]].view(-1)[0].add_(.01); moved=probe.evaluate(lambda: validation(candidate,True)); assert not torch.equal(moved,v20); assert all(torch.equal(candidate.state_dict()[k],before[k]) for k in before)
        del probe
        original={k:v.detach().clone() for k,v in candidate.state_dict().items()}; stale=cand0.clone(); stale_codes=encode(candidate,dev).detach().clone()
        candidate.first.weight.data[0,0].add_(.01); perturbed=validation(candidate,True)
        flags['codes_differ']=not torch.equal(encode(candidate,dev),stale_codes); flags['val_differs']=not torch.equal(perturbed,stale); assert flags['codes_differ'] and flags['val_differs']
        candidate.load_state_dict(original,strict=True); flags['restored']=all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items()); assert flags['restored']
        replay={}
        for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0023',control,REF23[seed]),('E0027_raw',ctl27r,REF27R[seed]),('E0028_raw',ctl28r,REF28R[seed]),('E0028_ema',ctl28e,REF28E[seed]),('E0029_raw',ctl29r,REF29R[seed])):
            pred=rollout(model,model.residual(encode(model,dev)),q); got=pack(metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6; replay[name]={'threshold':q,'f1':got,'abs_error':abs(got-f)}
        tr28=read(r28/f'{seed}/fit/actual_update_trace.json')['batches']; assert len(tr28)==E28_UPDATES
        first_idx=torch.randperm(384,generator=torch.Generator(device='cpu').manual_seed(seed)).split(e0002.BATCH)[0]; first_batch_equal=first_idx.tolist()==tr28[0]; assert first_batch_equal
        assert torch.optim.Adam.__module__=='torch.optim.adam' and e0002.torch is torch
        cv29=read(r29/f'{seed}/fit/ema_validation_curve.json'); tr29=read(r29/f'{seed}/fit/actual_update_trace.json')['batches']
        assert len(cv29['validation_nll_by_epoch'])==1441 and len(cv29['raw_validation_nll_by_epoch'])==1441 and len(cv29['raw_state_sha256_by_epoch'])==1441 and len(tr29)==TOTAL_UPDATES
        pre={'E0023_start_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'E0023_start_checkpoint_sha256':CK23[seed],'E0019_checkpoint_sha256':CK19[seed],'epoch_zero_callback_max_abs_error_vs_E0023_start_state':(v20-original_vec(candidate)).abs().max().item(),'epoch_zero_callback_mean':v20.mean().item(),'saved_E0023_start_scalar':ck20['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':flags['ema0_state'],'ema_epoch_zero_vector_equals_raw_exactly':flags['ema0_vec'],'ema_swap_restores_exactly':flags['swap_restore'],'candidate_initial_state_exact':flags_init,'perturbed_codes_differ':flags['codes_differ'],'perturbed_validation_differs':flags['val_differs'],'state_restored_exactly':flags['restored'],'locked_reference_replay':replay,'frozen_tensor_count_checked':frozen_log,'first_batch_equals_E0028_trace':first_batch_equal,'E0027_raw_epoch':ck27r['epoch'],'E0028_raw_epoch':ck28r['epoch'],'E0029_raw_epoch':ck29r['epoch']}
        baseline.write(out/str(seed)/'preflight.json',pre)
        if a.preflight_only: print('seed',seed,'preflight passed',flush=True); continue
        fitdir=out/str(seed)/'fit'; fitdir.mkdir(parents=True,exist_ok=True)
        internal=fitdir/'ema_selected_internal'; internal.mkdir(parents=True,exist_ok=True)
        ema=EMA(candidate,names); state={'curve':[],'rcurve':[],'raw_hash':[],'epoch0_state':None,'best':float('inf'),'best_epoch':None}
        rows=[]; allstates=[]
        def raw_hash(): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(candidate.state_dict().items()))).hexdigest()
        def train_ema(model,indices,joint):
            ema.sync(); loss=train_batch(model,indices,joint); ema.pending=True; return loss
        def val_ema(model,joint):
            if ema.ema is None: ema.start()
            ema.sync(); epoch=len(state['curve'])
            state['raw_hash'].append(raw_hash())
            rvec=validation(model,joint); rv=rvec.mean().item(); state['rcurve'].append(rv)
            rows.append(rvec.detach().clone().cpu()); allstates.append({k:v.detach().clone().cpu() for k,v in model.state_dict().items()})
            if epoch==0: state['epoch0_state']=allstates[0]
            vec=ema.evaluate(lambda: validation(model,joint)); value=vec.mean().item(); state['curve'].append(value)
            if value<state['best']: state['best']=value; state['best_epoch']=epoch
            if epoch==0: assert torch.equal(rvec,vec)
            return vec
        lrlog=LRLog()
        t=time.perf_counter()
        with lrlog: result,trace=e0002.fit(candidate,'joint',seed,train_ema,val_ema,internal,{k:v.detach().clone() for k,v in candidate.state_dict().items()})
        fit_seconds=time.perf_counter()-t; fit_seconds_all[seed]=fit_seconds
        assert result['optimizer_steps']==TOTAL_UPDATES and ema.updates==TOTAL_UPDATES and len(state['curve'])==1441 and len(state['rcurve'])==1441 and len(rows)==1441 and len(allstates)==1441
        N=torch.stack(rows).numpy(); assert N.shape==(1441,64) and N.dtype==np.float32
        np.save(fitdir/'nll_per_graph.npy',N)
        baseline.write(fitdir/'curves.json',{'decay':DECAY,'validation_nll_by_epoch':state['curve'],'ema_selected_epoch':state['best_epoch'],'raw_validation_nll_by_epoch':state['rcurve'],'raw_state_sha256_by_epoch':state['raw_hash']})
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':TOTAL_UPDATES,'batches':trace})
        def seq_equal(x,y): return len(x)==len(y) and x==y
        def st_equal(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
        rc=state['rcurve']
        def amin(H): return min(range(H+1),key=lambda i:(rc[i],i))
        ident={'trace_17280_equals_E0029':seq_equal(trace,tr29) and len(trace)==TOTAL_UPDATES,
               'E0029_trace_file_digest_verified':True,
               'raw_state_hashes_1441_equal_E0029':seq_equal(state['raw_hash'],cv29['raw_state_sha256_by_epoch']),
               'raw_curve_equal_E0029':seq_equal(rc,cv29['raw_validation_nll_by_epoch']),
               'ema_curve_equal_E0029':seq_equal(state['curve'],cv29['validation_nll_by_epoch']),
               'ema_selected_epoch_equals_E0029':state['best_epoch']==cv29['selected_epoch'],
               'per_graph_mean_equals_raw_curve_all_epochs':all(rows[e].mean().item()==rc[e] for e in range(1441)),
               'argmin_0_360_equals_E0027_raw_epoch':amin(360)==EP27R[seed],
               'argmin_0_720_equals_E0028_raw_epoch':amin(720)==EP28R[seed],
               'argmin_0_1440_equals_E0029_raw_epoch':amin(1440)==EP29R[seed]==cv29['raw_selected_epoch'],
               'state_at_E0027_epoch_equals_checkpoint':st_equal(allstates[EP27R[seed]],ck27r['model']),
               'state_at_E0028_epoch_equals_checkpoint':st_equal(allstates[EP28R[seed]],ck28r['model']),
               'state_at_E0029_epoch_equals_checkpoint':st_equal(allstates[EP29R[seed]],ck29r['model']),
               'epoch0_raw_state_equals_E0023_start':st_equal(state['epoch0_state'],src),
               'lr_constant_1e-3_all_updates':all(x==[LR0] for x in lrlog.lrs) and lrlog.types=={torch.optim.Adam} and lrlog.groups=={1},'optimizer_updates':len(lrlog.lrs)}
        ident['all_passed']=all(v for k,v in ident.items() if k!='optimizer_updates') and len(lrlog.lrs)==TOTAL_UPDATES
        baseline.write(fitdir/'identity_with_E0029.json',ident)
        baseline.write(fitdir/'fit_evidence.json',{'fit_result':result,'fit_seconds':fit_seconds,'raw_curve_argmin_by_horizon':{str(H):amin(H) for H in HS},'frozen_tensor_checks':frozen_log})
        if not ident['all_passed']: raise SystemExit('E0031 IDENTITY WITH E0029 FAILED seed %d %s'%(seed,json.dumps(ident)))
        summary['seeds'][str(seed)]={'identity_with_E0029':ident,'fit_seconds':fit_seconds,'executed_updates':TOTAL_UPDATES}
        baseline.write(out/'summary.json',summary)
        ctx[seed]={'work':create(),'frozen_ref':frozen_ref,'states':allstates,'N':N,'frozen_equal':frozen_equal}
        del rows
        seed_seconds.append(time.perf_counter()-seed_t)
        if seed==SEEDS[0]:
            projected=elapsed()+seed_seconds[0]+ANALYSIS_ESTIMATE
            summary['time_projection_after_first_seed']={'elapsed_seconds':elapsed(),'first_seed_seconds':seed_seconds[0],'analysis_estimate_seconds':ANALYSIS_ESTIMATE,'projected_total_seconds':projected,'cap_seconds':PROJECTION_CAP}
            baseline.write(out/'summary.json',summary)
            print('projection',summary['time_projection_after_first_seed'],flush=True)
            if projected>PROJECTION_CAP: raise SystemExit('E0031 PROJECTED TIME BREACHES CAP '+json.dumps(summary['time_projection_after_first_seed']))
    if a.preflight_only: return
    # ------------------------------------------------------------------ analysis
    cache_G={}  # (seed,epoch)->(99,64)
    rolled={s:[] for s in SEEDS}
    def grid(seed,epoch):
        key=(seed,epoch)
        if key in cache_G: return cache_G[key]
        c=ctx[seed]; st=c['states'][epoch]; c['frozen_equal'](st,f'rolled/{seed}/{epoch}')
        model=c['work']; model.load_state_dict({k:v.clone() for k,v in st.items()},strict=True); model.eval()
        assert c['frozen_equal'](model.state_dict(),f'loaded/{seed}/{epoch}')
        G=np.empty((99,64))
        with torch.no_grad():
            residual=model.residual(encode(model,dev))
            for pc in range(1,100):
                pred=rollout(model,residual,pc/100); G[pc-1]=metrics(pred.unsqueeze(1),target)['f1'][:,0].double().numpy()
        cache_G[key]=G; rolled[seed].append(epoch)
        d=out/str(seed)/'rolled'; d.mkdir(exist_ok=True)
        torch.save({'model':st,'epoch':epoch},d/f'checkpoint-epoch-{epoch:04d}.pt'); np.save(d/f'grid-epoch-{epoch:04d}.npy',G)
        return G
    perm=np.random.default_rng(PERM_SEED).permutation(64); A,B=perm[:32],perm[32:]; assert sorted(A.tolist()+B.tolist())==list(range(64))
    baseline.write(out/'split.json',{'rng_seed':PERM_SEED,'permutation':perm.tolist(),'half_A':A.tolist(),'half_B':B.tolist()})
    thr=[p/100 for p in range(1,100)]
    FULL={360:(EP27R,REF27R),720:(EP28R,REF28R),1440:(EP29R,REF29R)}
    e30map={360:'E0027_raw',720:'E0028_raw',1440:'E0029_raw'}
    g30=read(r30/'grids.json')['grids']
    sel={}; table={}; cf={H:{} for H in HS}; lockedv={H:{} for H in HS}; tonly={H:{} for H in HS}; flags={}
    for s in SEEDS:
        for H in HS:
            eps,refs=FULL[H]; e_full=eps[s]; q=refs[s][0]
            Gf=grid(s,e_full); lv=Gf[round(q*100)-1]; lockedv[H][s]=lv; assert abs(lv.mean()-refs[s][1])<=1e-6,(H,s)
            tcf,_,_=crossfit(Gf,perm); tonly[H][s]=tcf
            e30=np.array(g30[e30map[H]][str(s)]); flags[f'grid_equals_E0030_{e30map[H]}_{s}']=bool(np.array_equal(Gf,e30)); flags[f'threshold_only_cf_equals_E0030_{e30map[H]}_{s}']=bool(np.array_equal(tcf,np.array(s30['states'][e30map[H]][str(s)]['cross_fitted_per_graph'])))
            eA=earliest_argmin(ctx[s]['N'],A,H); eB=earliest_argmin(ctx[s]['N'],B,H)
            GA=grid(s,eA); GB=grid(s,eB)
            ia=int(np.argmax(GA[:,A].mean(axis=1))); ib=int(np.argmax(GB[:,B].mean(axis=1)))
            v=np.empty(64); v[B]=GA[ia,B]; v[A]=GB[ib,A]; cf[H][s]=v
            table[(s,H)]={'e_A':eA,'e_B':eB,'t_A':thr[ia],'t_B':thr[ib],'full_set_epoch':e_full,'locked_threshold':q,'locked_f1':float(lv.mean()),'threshold_only_cf_f1':float(tcf.mean()),'fully_cf_f1':float(v.mean()),'checkpoint_optimism':float(tcf.mean()-v.mean()),'in_sample_minus_fully_cf':float(lv.mean()-v.mean()),'half_A_in_sample_f1_at_eA_tA':float(GA[ia,A].mean()),'half_B_in_sample_f1_at_eB_tB':float(GB[ib,B].mean())}
        print('analysis seed',s,round(elapsed(),1),flush=True)
    # altered-target rescoring on one state per seed (full-set 1440 state)
    altered_log={}
    for s in SEEDS:
        c=ctx[s]; model=c['work']; model.load_state_dict({k:v.clone() for k,v in c['states'][EP29R[s]].items()},strict=True); model.eval()
        with torch.no_grad(): pr=rollout(model,model.residual(encode(model,dev)),REF29R[s][0])
        f0=metrics(pr.unsqueeze(1),target)['f1']; f1=metrics(pr.unsqueeze(1),altered)['f1']
        altered_log[str(s)]={'f1':pack(metrics(pr.unsqueeze(1),target))['f1'],'altered_target_f1':pack(metrics(pr.unsqueeze(1),altered))['f1'],'changes':not torch.equal(f0,f1),'grid_row_equals':bool(np.array_equal(f0[:,0].double().numpy(),lockedv[1440][s]))}
    flags['altered_target_rescore_changes_f1']=all(v['changes'] for v in altered_log.values()); flags['altered_scored_cover_equals_grid']=all(v['grid_row_equals'] for v in altered_log.values())
    flags['threshold_only_and_grids_reproduce_E0030_exactly']=all(v for k,v in flags.items() if k.startswith('grid_equals') or k.startswith('threshold_only_cf'))
    flags['locked_in_sample_equals_locked_f1_1e-6']=True
    contrasts={}
    for x,y in ((1440,360),(1440,720),(720,360)):
        c=boot([cf[x][s]-cf[y][s] for s in SEEDS]); c['locked_in_sample_contrast']=float(np.mean([lockedv[x][s].mean()-lockedv[y][s].mean() for s in SEEDS])); c['threshold_only_cf_contrast']=float(np.mean([tonly[x][s].mean()-tonly[y][s].mean() for s in SEEDS]))
        contrasts[f'{x}_minus_{y}']=c
    # NLL-only analogue
    def nll_split(p):
        Aa,Bb=p[:32],p[32:]; res={}
        for s in SEEDS:
            Nm=ctx[s]['N'].astype(np.float64)
            for H in HS:
                eA=earliest_argmin(Nm,Aa,H); eB=earliest_argmin(Nm,Bb,H)
                held=(Nm[eA,Bb].mean()+Nm[eB,Aa].mean())/2; ins=(Nm[eA,Aa].mean()+Nm[eB,Bb].mean())/2
                res[(s,H)]=(float(held),float(ins),eA,eB)
        return res
    pre=nll_split(perm)
    def nll_summary(r):
        o={}
        for H in HS:
            held=float(np.mean([r[(s,H)][0] for s in SEEDS])); ins=float(np.mean([r[(s,H)][1] for s in SEEDS])); o[str(H)]={'held_out_mean_nll':held,'in_sample_mean_nll':ins,'optimism':held-ins,'by_seed':{str(s):{'held_out':r[(s,H)][0],'in_sample':r[(s,H)][1],'e_A':r[(s,H)][2],'e_B':r[(s,H)][3]} for s in SEEDS}}
        o['1440_minus_360_held_out']=o['1440']['held_out_mean_nll']-o['360']['held_out_mean_nll']
        return o
    nll_pre=nll_summary(pre)
    rng=np.random.default_rng(SENS_SEED); perms=[rng.permutation(64) for _ in range(NSENS)]
    nll_runs=[nll_split(p) for p in perms]
    nll_sens={'splits':NSENS,'rng_seed':SENS_SEED,'by_horizon':{str(H):{'held_out_mean_nll':q3([np.mean([r[(s,H)][0] for s in SEEDS]) for r in nll_runs]),'in_sample_mean_nll':q3([np.mean([r[(s,H)][1] for s in SEEDS]) for r in nll_runs]),'optimism':q3([np.mean([r[(s,H)][0]-r[(s,H)][1] for s in SEEDS]) for r in nll_runs])} for H in HS}}
    dd=[np.mean([r[(s,1440)][0]-r[(s,360)][0] for s in SEEDS]) for r in nll_runs]; nll_sens['1440_minus_360_held_out']={**q3(dd),'fraction_negative_(improvement)':float(np.mean(np.array(dd)<0))}
    summary.update({'preregistered_split':{'rng_seed':PERM_SEED},'selection_table':{f'{s}/{H}':v for (s,H),v in table.items()},'fully_cf_per_graph':{f'{s}/{H}':cf[H][s].tolist() for s in SEEDS for H in HS},'contrasts_fully_cf':contrasts,'checks':flags,'altered_target':altered_log,'nll_only':{'preregistered':nll_pre,'sensitivity_200_splits':nll_sens},'f1_sensitivity':{'status':'pending'},'weights_changed':False})
    baseline.write(out/'summary.json',summary)
    print('prereg done',round(elapsed(),1),flush=True)
    assert flags['threshold_only_and_grids_reproduce_E0030_exactly'] and flags['altered_target_rescore_changes_f1'] and flags['altered_scored_cover_equals_grid'],'CHECK FAILED '+json.dumps(flags)
    # ---- F1 sensitivity over the 200 splits
    sels={}; cnt=Counter()
    for k,p in enumerate(perms):
        Aa,Bb=p[:32],p[32:]
        for s in SEEDS:
            for H in HS:
                eA=earliest_argmin(ctx[s]['N'],Aa,H); eB=earliest_argmin(ctx[s]['N'],Bb,H); sels[(k,s,H)]=(eA,eB); cnt[(s,eA)]+=1; cnt[(s,eB)]+=1
    new=sorted([key for key in cnt if key not in cache_G],key=lambda key:(-cnt[key],key[0],key[1])); needed=len(new); order=new[:MAX_NEW_STATES]
    computed=0; stopped='cap_of_120_new_states' if needed>MAX_NEW_STATES else 'all_needed_states_computed'
    for key in order:
        if elapsed()>SENS_STOP_SECONDS: stopped='time_cap'; break
        grid(*key); computed+=1
    total_sel=NSENS*len(SEEDS)*len(HS)*2; covered_sel=sum(1 for (k,s,H),(eA,eB) in sels.items() for e in (eA,eB) if (s,e) in cache_G)
    full_contrast=[]; full_all=[]; cvals=[]
    for k,p in enumerate(perms):
        Aa,Bb=p[:32],p[32:]
        def ok(H): return all((s,e) in cache_G for s in SEEDS for e in sels[(k,s,H)])
        if ok(360) and ok(1440):
            full_contrast.append(k)
            def fm(H,s):
                eA,eB=sels[(k,s,H)]; GA=cache_G[(s,eA)]; GB=cache_G[(s,eB)]; ia=int(np.argmax(GA[:,Aa].mean(axis=1))); ib=int(np.argmax(GB[:,Bb].mean(axis=1)))
                return (GA[ia,Bb].sum()+GB[ib,Aa].sum())/64
            cvals.append(float(np.mean([fm(1440,s)-fm(360,s) for s in SEEDS])))
        if ok(360) and ok(720) and ok(1440): full_all.append(k)
    f1s={'status':'complete' if stopped!='time_cap' else 'truncated','stopped_reason':stopped,'new_states_needed_total':needed,'new_state_cap':MAX_NEW_STATES,'new_states_computed':computed,'selections_total_(split,H,seed,half)':total_sel,'selections_covered':covered_sel,'selection_coverage_fraction':covered_sel/total_sel,'splits_fully_covered_for_1440_minus_360':len(full_contrast),'splits_fully_covered_all_horizons':len(full_all),'fully_covered_split_indices_for_contrast':full_contrast,'elapsed_seconds_at_stop':elapsed()}
    if cvals: f1s['contrast_1440_minus_360_fully_cf']={**q3(cvals),'fraction_positive':float(np.mean(np.array(cvals)>0)),'n_splits':len(cvals)}
    summary['f1_sensitivity']=f1s; summary['total_states_rolled_out']={str(s):len(rolled[s]) for s in SEEDS}; summary['total_seconds']=elapsed(); summary['rng_checks']={'perm_seed':PERM_SEED,'boot_seed':BOOT_SEED,'sens_seed':SENS_SEED}
    baseline.write(out/'summary.json',summary)
    print('done',round(elapsed(),1),flush=True)

if __name__=='__main__': main()
