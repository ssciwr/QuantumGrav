"""E0026: cosine learning-rate annealing over the E0025 budget (one uninterrupted 180-epoch fit from the E0023 incumbent); raw earliest-minimum primary, EMA (0.99) secondary."""
import argparse, hashlib, importlib.util, json, math, sys, time
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
E19_MANIFEST="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
E23_MANIFEST="1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6"
E25_MANIFEST="5c60e7a5f0dd5f7a2495f636c5812c8a94c842ce9d345a7640a730dd2a82c68c"
EPOCHS26=180; TOTAL_UPDATES=2160; LR0=1e-3
REF23={7:(.56,.8632742138579488),17:(.56,.8544828649610281)}
CK23={7:"c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee",17:"cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9"}
EP23={7:60,17:59}
REF25R={7:(.53,.8674639714881778),17:(.51,.8584504285827279)}; EP25R={7:173,17:165}
CK25R={7:"11bbde9d6df9cc5bf2855a91eccea43340e4fc1c9744898d7b9704aebab78517",17:"f54bde9c8b7f93570ff484a087421eb38443eee99bdddf6148e01cee84e444a3"}
REF25E={7:(.61,.8685897495597601),17:(.57,.8572499481961131)}; EP25E=180
CK25E={7:"cc65abbd5804987d09b82599546ac137715985a5b3fecc7c0984892d9514fab7",17:"6f1ea1b9a02f21412e5710ad3bd1206ba34cc179551c203981894dd0b575a7ac"}
TR25={7:"a451ad20576730e0e74dda9ecaa7976eca4487d4030ed67b7e1f5c8dad7d2772",17:"2196efa48737751398ca98a51fbc5236cd927a9031d21b12ad60a34f246d4b69"}
DECAY=.99
REF19={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
CK19={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
COEF=.25

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def cosine_lr(t): return LR0*.5*(1+math.cos(math.pi*t/TOTAL_UPDATES))

def make_scheduled_adam(log):
    """Adam subclass: before every step() set each param group's lr from this optimizer's own update count (0-based t)."""
    class ScheduledAdam(torch.optim.Adam):
        def step(self,closure=None):
            t=len(log['lrs']); lr=cosine_lr(t)
            for g in self.param_groups: g['lr']=lr
            log['lrs'].append(lr)
            out=super().step(closure)
            if t==0: log['first_params']=[p.detach().clone() for g in self.param_groups for p in g['params']]
            return out
    return ScheduledAdam

class _Proxy:
    """Forwards everything to the wrapped object except explicitly overridden attributes."""
    def __init__(self,real,**over): object.__setattr__(self,'_real',real); object.__setattr__(self,'_over',over)
    def __getattr__(self,n):
        o=object.__getattribute__(self,'_over')
        return o[n] if n in o else getattr(object.__getattribute__(self,'_real'),n)

def fit_with_schedule(e0002,log,*args):
    """Run e0002.fit with the module-global `torch` in e0002's namespace replaced by a proxy whose optim.Adam is the scheduled subclass.
    The real torch module (and torch.optim.Adam) are never modified; the e0002 global is restored in `finally`."""
    orig_torch=e0002.torch; orig_adam=torch.optim.Adam
    assert orig_torch is torch
    proxy=_Proxy(torch,optim=_Proxy(torch.optim,Adam=make_scheduled_adam(log)))
    e0002.torch=proxy
    try: return e0002.fit(*args)
    finally:
        e0002.torch=orig_torch
        assert e0002.torch is torch and torch.optim.Adam is orig_adam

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
        """Run fn with EMA weights swapped in-place into the model's parameters, restoring raw weights exactly."""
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


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--preflight-only',action='store_true'); a=ap.parse_args()
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True)
    e19=HERE.parent/'E0019/run_experiment.py'; assert sha(e19)=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    ref=load(e19,'e0019_reference')
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002()
    digest,encode=e0003.digest,e0003.encode
    def manifest_files(path,expected,eid):
        assert digest(path)==expected; m=read(path); assert m['experiment_id']==eid; return {x['path']:x for x in m['artifacts']}
    r19=root/'E0019/attempt-01'; r23=root/'E0023/attempt-01'; r25=root/'E0025/attempt-01'
    f19=manifest_files(r19/'artifact-manifest.json',E19_MANIFEST,'E0019'); f23=manifest_files(r23/'artifact-manifest.json',E23_MANIFEST,'E0023'); f25=manifest_files(r25/'artifact-manifest.json',E25_MANIFEST,'E0025')
    def verify(path,base,files):
        item=files[str(path.relative_to(base))]; assert path.stat().st_size==item['size_bytes'] and digest(path)==item['sha256']; return item['sha256']
    for seed in (7,17):
        assert verify(r19/f'{seed}/candidate/checkpoint.pt',r19,f19)==CK19[seed]
        assert verify(r23/f'{seed}/candidate/checkpoint.pt',r23,f23)==CK23[seed]
        assert verify(r25/f'{seed}/raw/checkpoint.pt',r25,f25)==CK25R[seed]
        assert verify(r25/f'{seed}/candidate/checkpoint.pt',r25,f25)==CK25E[seed]
        assert verify(r25/f'{seed}/candidate/actual_update_trace.json',r25,f25)==TR25[seed]
    verify(r23/'summary.json',r23,f23); supp=read(r23/'summary.json')
    verify(r25/'summary.json',r25,f25); s25=read(r25/'summary.json')
    for seed in (7,17):
        sc=supp['seeds'][str(seed)]['arms']['candidate']; assert sc['checkpoint_epoch']==EP23[seed] and sc['threshold']==REF23[seed][0] and abs(sc['validation_free_f1']-REF23[seed][1])<=1e-12
        for key,ref_,ep in (('raw',REF25R[seed],EP25R[seed]),('candidate',REF25E[seed],EP25E)):
            sc=s25['seeds'][str(seed)]['arms'][key]; assert sc['checkpoint_epoch']==ep and sc['threshold']==ref_[0] and abs(sc['validation_free_f1']-ref_[1])<=1e-12
    b=root/'B0000/attempt-01'; bm=b/'artifact-manifest.json'; assert digest(bm)=='542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
    bfiles={x['path']:x for x in read(bm)['artifacts']}
    def vb(p): return verify(p,b,bfiles)
    results=b/'results'; cohort=read(results/'cohort.json'); vb(results/'cohort.json'); prov=read(results/'manifest.json'); vb(results/'manifest.json')
    hist=a.main_checkout/'analysis/atom_tables/autoencoder'; sys.path.insert(0,str(hist))
    from evaluate_decoding import metrics,pack,rollout
    from test_parent_scorer import NonlinearScorer,cache_likelihood,collate,link_nll,select_threshold
    from train import AtomAutoencoder,get_loader,initialize,prepare,verify_nll
    import yaml
    import QuantumGrav.models.autoregressive_decoder as decoder
    baseline=e0003.load_baseline(); assert baseline.SPLIT_SHA=='6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5'
    assert digest(Path(decoder.__file__))==baseline.DECODER_SHA=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.module_digests(a.main_checkout,Path('analysis'))==prov['historical_source_sha256']
    folds,co=baseline.read_pilot(AUDIT/'experiments/minkowski64-pilot'); assert co==cohort
    data={k:prepare(v) for k,v in folds.items()}; train,dev=data['train'],data['validation']; assert len(train[0])==384 and len(dev[0])==64
    ordered,omitted=e0003.omitted_pairs(*train[-2:]); assert int(omitted.sum())>0
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    assert (e0002.EPOCHS,e0002.BATCH,e0002.LEARNING_RATE,e0002.CLIP)==(60,32,.001,10)
    e0002.EPOCHS=EPOCHS26; assert e0002.EPOCHS==180  # budget as in E0025; E0002's file is untouched
    trainable=e0002.HEAD+e0002.ENCODER
    candidate_type=e0004.birth_gap_scorer(NonlinearScorer)
    if not (out/'cohort.json').exists(): baseline.write(out/'cohort.json',cohort)
    ARMS=('E0023','E0025_raw','E0025_ema','raw','ema')
    start=time.perf_counter(); summary={'experiment_id':'E0026','seeds':{}}
    deltas={n:[] for n in ('raw_minus_E0023','raw_minus_E0025_raw','ema_minus_E0025_ema','raw_minus_E0025_ema','ema_minus_E0023','ema_minus_raw','raw_matched_minus_shuffled')}
    donor=torch.arange(64).roll(1)
    for seed in (7,17):
        for arm in ARMS: (out/str(seed)/arm).mkdir(parents=True,exist_ok=True)
        assert len({str(out/str(s)/x) for s in (7,17) for x in ARMS})==10
        config=results/str(seed)/'decoder.yaml'; vb(config); parsed=yaml.load(config.read_text(),Loader=get_loader())['decoder']
        torch.manual_seed(seed); base,latent,_=initialize(parsed,seed,baseline.ATOMS)
        def create(): return ref.install_second_neighbor_residual(ref.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        reference=create(); ck19=torch.load(r19/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); reference.load_state_dict(ck19['model'],strict=True); reference.eval()
        frozen_ref={k:v.detach().clone() for k,v in reference.state_dict().items() if not k.startswith(trainable)}
        assert frozen_ref
        def frozen_equal(st,label):
            """Review fix 2: every non-trainable tensor (base.*, latent, buffers) equals the cache-building model's."""
            nt={k:v for k,v in st.items() if not k.startswith(trainable)}
            assert set(nt)==set(frozen_ref),label
            assert all(torch.equal(nt[k],frozen_ref[k]) for k in frozen_ref),label
            return len(frozen_ref)
        frozen_log={}
        ck20=torch.load(r23/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck20['epoch']==EP23[seed]
        control=create(); control.load_state_dict({k:v.clone() for k,v in ck20['model'].items()},strict=True); control.eval()
        ck25r=torch.load(r25/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck25r['epoch']==EP25R[seed]
        ck25e=torch.load(r25/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck25e['epoch']==EP25E
        ctl25r=create(); ctl25r.load_state_dict({k:v.clone() for k,v in ck25r['model'].items()},strict=True); ctl25r.eval()
        ctl25e=create(); ctl25e.load_state_dict({k:v.clone() for k,v in ck25e['model'].items()},strict=True); ctl25e.eval()
        candidate=create(); src={k:v.detach().clone() for k,v in ck20['model'].items()}; candidate.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); candidate.eval()
        assert all(torch.equal(candidate.state_dict()[k],src[k]) for k in src)
        for label,st in (('E0023_start',ck20['model']),('E0025_raw',ck25r['model']),('E0025_ema',ck25e['model']),('candidate_initial',candidate.state_dict())): frozen_log[label]=frozen_equal(st,label)
        cache=cache_likelihood(reference,train,encode(reference,train),32); allcache=cache_likelihood(reference,(*train[:-1],ordered),encode(reference,train),32)
        neg=[]
        for g,row in enumerate(allcache):
            codes,parents,children,logits,targets=row; keep=omitted[g,parents,children]; assert not targets[keep].any(); neg.append((codes,parents[keep],children[keep],logits[keep],targets[keep]))
        devbatch=collate(cache_likelihood(reference,dev,encode(reference,dev),32),list(range(64))); target=dev[-2]
        altered=target[donor]; assert not torch.equal(target,altered)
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
        assert all(torch.equal(candidate.state_dict()[k],before[k]) for k in before) and all(torch.equal(probe.state()[k],src[k]) for k in src)
        assert torch.equal(cand0,v20); torch.testing.assert_close(cand0,original_vec(candidate),rtol=1.3e-6,atol=1e-5)
        probe.ema[names[0]].view(-1)[0].add_(.01); moved=probe.evaluate(lambda: validation(candidate,True)); assert not torch.equal(moved,v20); assert all(torch.equal(candidate.state_dict()[k],before[k]) for k in before)
        del probe
        original={k:v.detach().clone() for k,v in candidate.state_dict().items()}; stale=cand0.clone(); stale_codes=encode(candidate,dev).detach().clone()
        candidate.first.weight.data[0,0].add_(.01); perturbed=validation(candidate,True)
        assert not torch.equal(encode(candidate,dev),stale_codes) and not torch.equal(perturbed,stale)
        candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items())
        replay={}
        for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0023',control,REF23[seed]),('E0025_raw',ctl25r,REF25R[seed]),('E0025_ema',ctl25e,REF25E[seed])):
            pred=rollout(model,model.residual(encode(model,dev)),q); got=pack(metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6; replay[name]={'threshold':q,'f1':got,'abs_error':abs(got-f)}
        # first-update schedule identity: one update at constant 1e-3 (what E0025 does) vs the schedule; must be torch.equal
        tr25=read(r25/f'{seed}/candidate/actual_update_trace.json')['batches']; assert len(tr25)==TOTAL_UPDATES
        first_idx=torch.randperm(384,generator=torch.Generator(device='cpu').manual_seed(seed)).split(e0002.BATCH)[0]; assert first_idx.tolist()==tr25[0]
        def first_update(opt_cls):
            m=create(); m.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); m.requires_grad_(False)
            ps=[p.requires_grad_(True) for n,p in m.named_parameters() if n.startswith(trainable)]
            opt=opt_cls(ps,lr=e0002.LEARNING_RATE); m.train(); opt.zero_grad(set_to_none=True)
            train_batch(m,first_idx,True).mean().backward(); torch.nn.utils.clip_grad_norm_(ps,e0002.CLIP,error_if_nonfinite=True); opt.step()
            return [p.detach().clone() for p in ps],{k:v.detach().clone() for k,v in m.state_dict().items()}
        const_params,const_state=first_update(torch.optim.Adam)
        plog={'lrs':[]}; sched_params,sched_state=first_update(make_scheduled_adam(plog))
        assert plog['lrs']==[1e-3] and cosine_lr(0)==1e-3
        first_equal=len(const_params)==len(sched_params) and all(torch.equal(x,y) for x,y in zip(const_params,sched_params)) and all(torch.equal(const_state[k],sched_state[k]) for k in const_state)
        assert first_equal and not all(torch.equal(const_state[k],src[k]) for k in src)
        sched=[cosine_lr(t) for t in range(TOTAL_UPDATES)]
        pre={'E0023_start_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'E0023_start_checkpoint_sha256':CK23[seed],'E0019_checkpoint_sha256':CK19[seed],'epoch_zero_callback_max_abs_error_vs_E0023_start_state':(v20-original_vec(candidate)).abs().max().item(),'epoch_zero_callback_mean':v20.mean().item(),'saved_E0023_start_scalar':ck20['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':True,'ema_epoch_zero_vector_equals_raw_exactly':True,'ema_swap_restores_exactly':True,'candidate_initial_state_exact':True,'perturbed_codes_differ':True,'perturbed_validation_differs':True,'state_restored_exactly':True,'locked_reference_replay':replay,'frozen_tensor_count_checked':frozen_log,'first_update_scheduled_equals_constant_lr_exactly':first_equal,'first_batch_equals_E0025_trace':True,'schedule_lr_first':sched[0],'schedule_lr_last':sched[-1],'schedule_monotone_nonincreasing':all(x>=y for x,y in zip(sched,sched[1:])),'schedule_len':len(sched),'E0025_raw_epoch':ck25r['epoch'],'E0025_ema_epoch':ck25e['epoch']}
        baseline.write(out/str(seed)/'preflight.json',pre)
        if a.preflight_only: print('seed',seed,'preflight passed',flush=True); continue
        fitdir=out/str(seed)/'fit'; fitdir.mkdir(parents=True,exist_ok=True)
        assert not (fitdir/'checkpoint.pt').exists()
        raw_dir=fitdir/'raw_fit'; raw_dir.mkdir(parents=True,exist_ok=True)
        ema=EMA(candidate,names); state={'best':float('inf'),'best_state':None,'best_epoch':None,'rbest':float('inf'),'rbest_state':None,'rbest_epoch':None,'curve':[],'rcurve':[],'raw_hash':[],'epoch0_state':None}
        def raw_hash(): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(candidate.state_dict().items()))).hexdigest()
        def train_ema(model,indices,joint):
            ema.sync(); loss=train_batch(model,indices,joint); ema.pending=True; return loss
        def val_ema(model,joint):
            if ema.ema is None: ema.start()
            ema.sync(); epoch=len(state['curve'])
            state['raw_hash'].append(raw_hash())
            rvec=validation(model,joint); rv=rvec.mean().item(); state['rcurve'].append(rv)
            if rv<state['rbest']: state['rbest']=rv; state['rbest_epoch']=epoch; state['rbest_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
            if epoch==0: state['epoch0_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
            vec=ema.evaluate(lambda: validation(model,joint)); value=vec.mean().item(); state['curve'].append(value)
            if value<state['best']: state['best']=value; state['best_epoch']=epoch; state['best_state']=ema.state()
            if epoch==0: assert torch.equal(rvec,vec)
            return vec
        log={'lrs':[]}
        t=time.perf_counter(); result,trace=fit_with_schedule(e0002,log,candidate,'joint',seed,train_ema,val_ema,raw_dir,{k:v.detach().clone() for k,v in candidate.state_dict().items()})
        fit_seconds=time.perf_counter()-t
        assert result['optimizer_steps']==2160 and ema.updates==2160 and len(state['curve'])==181 and len(state['rcurve'])==181
        assert len(log['lrs'])==TOTAL_UPDATES==2160 and log['lrs']==sched
        baseline.write(fitdir/'per_update_learning_rates.json',{'formula':'lr_t = 1e-3*0.5*(1+cos(pi*t/2160)), t 0-based','count':len(log['lrs']),'lrs':log['lrs']})
        rawdir=out/str(seed)/'raw'; emadir=out/str(seed)/'ema'
        torch.save({'model':state['rbest_state'],'epoch':state['rbest_epoch'],'validation_nll':state['rbest']},rawdir/'checkpoint.pt')
        torch.save({'model':state['best_state'],'epoch':state['best_epoch'],'validation_nll':state['best']},emadir/'checkpoint.pt')
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'validation_nll_by_epoch':state['curve'],'selected_epoch':state['best_epoch'],'selected_validation_nll':state['best'],'raw_validation_nll_by_epoch':state['rcurve'],'raw_selected_epoch':state['rbest_epoch'],'raw_selected_validation_nll':state['rbest'],'raw_state_sha256_by_epoch':state['raw_hash']})
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':2160,'batches':trace})
        # vector and scalar diagnostic on both selected states, saved before scoring
        diag={}
        for nm,pth in (('raw',rawdir),('ema',emadir)):
            ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=create().eval(); mm.load_state_dict(ld['model'],strict=True)
            frozen_log[nm+'_selected']=frozen_equal(ld['model'],nm+'_selected')
            vv=validation(mm,True); ov=original_vec(mm); torch.testing.assert_close(vv,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(vv.mean(),torch.tensor(ld['validation_nll']),rtol=1.3e-6,atol=1e-5)
            diag[nm]={'epoch':ld['epoch'],'vector_max_abs_error':(vv-ov).abs().max().item(),'callback_mean':vv.mean().item(),'checkpoint_scalar':ld['validation_nll'],'checkpoint_sha256':sha(pth/'checkpoint.pt')}
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'selected_diagnostics':diag,'fit_seconds':fit_seconds,'optimizer_steps':2160,'ema_selected_epoch':state['best_epoch'],'raw_selected_epoch':state['rbest_epoch'],'raw_curve_argmin_epoch':min(range(181),key=lambda i:(state['rcurve'][i],i)),'ema_curve_argmin_epoch':min(range(181),key=lambda i:(state['curve'][i],i)),'frozen_tensor_checks':frozen_log})
        result['fit_seconds_total']=fit_seconds
        ident={'trace_all_2160_equal_E0025':trace==tr25,
               'trace_sha256_matches_E0025_locked':True,
               'epoch0_raw_state_equals_E0023_start':set(state['epoch0_state'])==set(src) and all(torch.equal(state['epoch0_state'][k],src[k]) for k in src),
               'first_update_params_in_fit_equal_E0025_constant_lr_first_update':len(log['first_params'])==len(const_params) and all(torch.equal(x,y) for x,y in zip(log['first_params'],const_params)),
               'lr_trace_matches_formula_2160':log['lrs']==sched,'optimizer_updates':len(log['lrs'])}
        ident['all_passed']=all(ident.values()); baseline.write(fitdir/'identity_with_E0025.json',ident)
        if not ident['all_passed']: raise SystemExit('E0026 IDENTITY WITH E0025 FAILED '+json.dumps(ident))
        # --- scoring ---
        loaded={}; models={'E0023':control,'E0025_raw':ctl25r,'E0025_ema':ctl25e}
        for nm,pth in (('raw',rawdir),('ema',emadir)):
            ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=create().eval(); mm.load_state_dict(ld['model'],strict=True); models[nm]=mm; loaded[nm]=ld
        models={k:models[k] for k in ARMS}
        epochs={'E0023':ck20['epoch'],'E0025_raw':ck25r['epoch'],'E0025_ema':ck25e['epoch'],'raw':loaded['raw']['epoch'],'ema':loaded['ema']['epoch']}
        scalars={'E0023':ck20['validation_nll'],'E0025_raw':ck25r['validation_nll'],'E0025_ema':ck25e['validation_nll'],'raw':loaded['raw']['validation_nll'],'ema':loaded['ema']['validation_nll']}
        locked={'E0023':REF23[seed],'E0025_raw':REF25R[seed],'E0025_ema':REF25E[seed]}
        rows=[{'sample_id':r['sample_id'],'donor_id':cohort['validation'][(i-1)%64]['sample_id']} for i,r in enumerate(cohort['validation'])]; summaries={}
        for arm,model in models.items():
            d=out/str(seed)/arm; codes=encode(model,dev); assert codes.shape==(64,64,16) and codes.dtype==torch.float32
            frozen_equal(model.state_dict(),arm+'_scored')
            val=validation(model,True); ov=original_vec(model); torch.testing.assert_close(val,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(val.mean(),torch.tensor(scalars[arm]),rtol=1.3e-6,atol=1e-5)
            baseline.write(d/'selected-validation-callback.json',{'callback_vector_shape':list(val.shape),'vector_max_abs_error':(val-ov).abs().max().item(),'callback_mean':val.mean().item(),'saved_checkpoint_scalar':scalars[arm],'rtol':1.3e-6,'atol':1e-5,'passed':True})
            if arm in locked: selected={'threshold':locked[arm][0],'validation_free_f1':locked[arm][1]}
            else: (d/'calibration').mkdir(exist_ok=True); selected=select_threshold(model,codes,target,d/'calibration')
            info={'checkpoint_epoch':epochs[arm],**selected,'conditions':{}}
            for cond,cc in (('matched',codes),('shuffled',codes[donor])):
                residual=model.residual(cc); pred=rollout(model,residual,selected['threshold']); m=metrics(pred.unsqueeze(1),target); valid=baseline.valid_cover(pred); assert valid.all()
                torch.save(pred,d/f'{cond}_cover.pt')
                assert torch.equal(pred,rollout(model,model.residual(cc),selected['threshold']))
                # review fix 1: rescore the same saved cover against altered targets; prediction identical, F1 must change
                regenerated=rollout(model,model.residual(cc),selected['threshold']); m_alt=metrics(pred.unsqueeze(1),altered)
                assert torch.equal(pred,regenerated) and not torch.equal(m['f1'],m_alt['f1'])
                if cond=='matched' and arm in locked: assert abs(pack(m)['f1']-selected['validation_free_f1'])<=1e-6
                nll=model.nll(residual,dev[-2],dev[-1])
                if cond=='matched': torch.testing.assert_close(nll,val,rtol=1.3e-6,atol=1e-5)
                info['conditions'][cond]={**pack(m),'mean_teacher_forced_link_nll':nll.double().mean().item(),'valid_ordered_covers':int(valid.sum()),'target_substitution_rescore_changes_f1':True,'altered_target_f1':pack(m_alt)['f1']}
                for i,row in enumerate(rows): row.setdefault(arm,{})[cond]={**{k:v[i,0].item() for k,v in m.items()},'eligible_teacher_forced_link_nll':nll[i].item(),'valid_ordered_cover':valid[i].item()}
            verify_nll(model,dev); verify_nll(model,train)
            def infer(): return rollout(model,model.residual(encode(model,dev)),selected['threshold'])
            infer(); tm=[]
            for _ in range(5):
                t0=time.perf_counter(); infer(); tm.append(time.perf_counter()-t0)
            info['warm_64_graph_seconds']=tm; info['median_warm_64_graph_seconds']=sorted(tm)[2]
            summaries[arm]=info
        for name,(x,y) in {'raw_minus_E0023':('raw','E0023'),'raw_minus_E0025_raw':('raw','E0025_raw'),'ema_minus_E0025_ema':('ema','E0025_ema'),'raw_minus_E0025_ema':('raw','E0025_ema'),'ema_minus_E0023':('ema','E0023'),'ema_minus_raw':('ema','raw')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['raw_matched_minus_shuffled'].append([rows[i]['raw']['matched']['f1']-rows[i]['raw']['shuffled']['f1'] for i in range(64)])
        baseline.write(out/str(seed)/'per_graph.json',rows)
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates':2160,'raw_selected_epoch':loaded['raw']['epoch'],'ema_selected_epoch':loaded['ema']['epoch'],'raw_curve_argmin_epoch':min(range(181),key=lambda i:(state['rcurve'][i],i)),'ema_curve_argmin_epoch':min(range(181),key=lambda i:(state['curve'][i],i)),'fit_seconds':fit_seconds,'identity_with_E0025':ident,'frozen_tensor_checks':frozen_log}
        baseline.write(out/'summary.json',summary)
    if a.preflight_only: return
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['raw_minus_E0023']
    summary['qualifies']=bool(q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0); summary['total_seconds']=time.perf_counter()-start; baseline.write(out/'summary.json',summary)

if __name__=='__main__': main()
