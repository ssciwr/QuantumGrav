"""E0023: E0022 trajectory rerun bit-identically with an EMA (decay 0.99) used for selection and scoring."""
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
E19_MANIFEST="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
E22_MANIFEST="bb6549954342852d3654e052ebd4924df6c1efb4b21ccb445e36c536cdf3796a"
REF22={7:(.53,.8621796360239387),17:(.54,.8527497230097651)}
CK22={7:"11c082da5ac13c26ad0cf674477ee79840f6e4812a1ab5dbd97eed796caaaf60",17:"c21792488fdf661080777c6feee0b552506ab786f01b002b15fed424c859e0a0"}
TR22={7:"2828c580b9d6786a40ce3f14875cdade04159d469ba87b099fe1cc4887abe8d6",17:"5c169e06212ddb2e19dbe14948646ab2af6d4e20562b1c7ec59d2e6b8fd7c8e6"}
EP22={7:37,17:56}
DECAY=.99
E21_MANIFEST="ada393e381fd2f8ed6093b4e703b85c473ab70f9efec9bbeff16a983c5e08b8d"
REF19={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
REF21={7:(.58,.8627259861677885),17:(.57,.8515326129272580)}
CK19={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
CK21={7:"f625d25ddcbd167bbdc273f080b3a195543a3efe472f6116a29fa36047f12984",17:"4c4bf63f2720006d9fb07df56f4626a3c4c8c6b8d90ef45b60e0e048c2452d80"}
EP20={7:49,17:56}
EP21={7:48,17:59}
COEF=.25

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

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
    r19=root/'E0019/attempt-01'; r21=root/'E0021/attempt-01'; r22=root/'E0022/attempt-01'
    f19=manifest_files(r19/'artifact-manifest.json',E19_MANIFEST,'E0019'); f21=manifest_files(r21/'artifact-manifest.json',E21_MANIFEST,'E0021'); f22=manifest_files(r22/'artifact-manifest.json',E22_MANIFEST,'E0022')
    def verify(path,base,files):
        item=files[str(path.relative_to(base))]; assert path.stat().st_size==item['size_bytes'] and digest(path)==item['sha256']; return item['sha256']
    for seed in (7,17):
        assert verify(r19/f'{seed}/candidate/checkpoint.pt',r19,f19)==CK19[seed]
        assert verify(r21/f'{seed}/candidate/checkpoint.pt',r21,f21)==CK21[seed]
        verify(r21/f'{seed}/candidate/actual_update_trace.json',r21,f21)
        assert verify(r22/f'{seed}/candidate/checkpoint.pt',r22,f22)==CK22[seed]; assert verify(r22/f'{seed}/candidate/actual_update_trace.json',r22,f22)==TR22[seed]
    verify(r21/'summary.json',r21,f21); supp=read(r21/'summary.json'); verify(r22/'summary.json',r22,f22); supp22=read(r22/'summary.json')
    for seed in (7,17):
        sc=supp['seeds'][str(seed)]['arms']['candidate']; assert sc['checkpoint_epoch']==EP21[seed] and sc['threshold']==REF21[seed][0] and abs(sc['validation_free_f1']-REF21[seed][1])<=1e-12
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
    candidate_type=e0004.birth_gap_scorer(NonlinearScorer)
    if not (out/'cohort.json').exists(): baseline.write(out/'cohort.json',cohort)
    for seed in (7,17):
        sc=supp22['seeds'][str(seed)]['arms']['candidate']; assert sc['checkpoint_epoch']==EP22[seed] and sc['threshold']==REF22[seed][0] and abs(sc['validation_free_f1']-REF22[seed][1])<=1e-12
    ARMS=('E0019','E0022_candidate','candidate')
    start=time.perf_counter(); summary={'experiment_id':'E0023','seeds':{}}
    deltas={n:[] for n in ('candidate_minus_E0019','candidate_minus_E0022_candidate','E0022_candidate_minus_E0019','candidate_matched_minus_shuffled')}
    donor=torch.arange(64).roll(1)
    for seed in (7,17):
        for arm in ARMS: (out/str(seed)/arm).mkdir(parents=True,exist_ok=True)
        assert len({str(out/str(s)/x) for s in (7,17) for x in ARMS})==6
        config=results/str(seed)/'decoder.yaml'; vb(config); parsed=yaml.load(config.read_text(),Loader=get_loader())['decoder']
        torch.manual_seed(seed); base,latent,_=initialize(parsed,seed,baseline.ATOMS)
        def create(): return ref.install_second_neighbor_residual(ref.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        reference=create(); ck19=torch.load(r19/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); reference.load_state_dict(ck19['model'],strict=True); reference.eval()
        ck20=torch.load(r21/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck20['epoch']==EP21[seed]
        control=create(); ck22=torch.load(r22/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck22['epoch']==EP22[seed]; control.load_state_dict(ck22['model'],strict=True); control.eval()
        candidate=create(); src={k:v.detach().clone() for k,v in ck20['model'].items()}; candidate.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); candidate.eval()
        assert all(torch.equal(candidate.state_dict()[k],src[k]) for k in src)
        # frozen cache from E0019 reference (frozen parts are identical across all states)
        cache=cache_likelihood(reference,train,encode(reference,train),32); allcache=cache_likelihood(reference,(*train[:-1],ordered),encode(reference,train),32)
        neg=[]
        for g,row in enumerate(allcache):
            codes,parents,children,logits,targets=row; keep=omitted[g,parents,children]; assert not targets[keep].any(); neg.append((codes,parents[keep],children[keep],logits[keep],targets[keep]))
        devbatch=collate(cache_likelihood(reference,dev,encode(reference,dev),32),list(range(64))); target=dev[-2]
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
        v22=validation(control,True); torch.testing.assert_close(v22,original_vec(control),rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(v22.mean(),torch.tensor(ck22['validation_nll']),rtol=1.3e-6,atol=1e-5)
        v19=validation(reference,True); torch.testing.assert_close(v19,original_vec(reference),rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(v19.mean(),torch.tensor(ck19['validation_nll']),rtol=1.3e-6,atol=1e-5)
        # epoch-zero EMA evaluation path on the start state
        names=[n for n,_ in candidate.named_parameters() if n.startswith(e0002.HEAD+e0002.ENCODER)]; assert names
        probe=EMA(candidate,names); probe.start(); before={k:v.clone() for k,v in candidate.state_dict().items()}
        cand0=probe.evaluate(lambda: validation(candidate,True))
        assert all(torch.equal(candidate.state_dict()[k],before[k]) for k in before) and all(torch.equal(probe.state()[k],src[k]) for k in src)
        assert torch.equal(cand0,v20); torch.testing.assert_close(cand0,original_vec(candidate),rtol=1.3e-6,atol=1e-5)
        # swap sensitivity: a modified EMA must change the evaluation and the swap must restore exactly
        probe.ema[names[0]].view(-1)[0].add_(.01); moved=probe.evaluate(lambda: validation(candidate,True)); assert not torch.equal(moved,v20); assert all(torch.equal(candidate.state_dict()[k],before[k]) for k in before)
        del probe
        original={k:v.detach().clone() for k,v in candidate.state_dict().items()}; stale=cand0.clone(); stale_codes=encode(candidate,dev).detach().clone()
        candidate.first.weight.data[0,0].add_(.01); perturbed=validation(candidate,True)
        assert not torch.equal(encode(candidate,dev),stale_codes) and not torch.equal(perturbed,stale)
        candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items())
        replay={}
        for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0022_candidate',control,REF22[seed])):
            pred=rollout(model,model.residual(encode(model,dev)),q); got=pack(metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6; replay[name]={'threshold':q,'f1':got,'abs_error':abs(got-f)}
        pre={'E0021_start_epoch':ck20['epoch'],'E0022_candidate_epoch':ck22['epoch'],'E0022_candidate_checkpoint_sha256':CK22[seed],'E0019_epoch':ck19['epoch'],'E0021_start_checkpoint_sha256':CK21[seed],'E0019_checkpoint_sha256':CK19[seed],'epoch_zero_callback_max_abs_error':(v20-original_vec(control)).abs().max().item(),'epoch_zero_callback_mean':v20.mean().item(),'saved_E0021_start_scalar':ck20['validation_nll'],'saved_E0022_candidate_scalar':ck22['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':True,'ema_epoch_zero_vector_equals_raw_exactly':True,'ema_swap_restores_exactly':True,'candidate_initial_state_exact':True,'perturbed_codes_differ':True,'perturbed_validation_differs':True,'state_restored_exactly':True,'locked_reference_replay':replay}
        baseline.write(out/str(seed)/'preflight.json',pre)
        if a.preflight_only: print('seed',seed,'preflight passed',flush=True); continue
        fitdir=out/str(seed)/'candidate'
        assert not (fitdir/'checkpoint.pt').exists()
        raw_dir=fitdir/'raw_fit'; raw_dir.mkdir(parents=True,exist_ok=True)
        ema=EMA(candidate,names); calls=[]; state={'best':float('inf'),'best_state':None,'best_epoch':None,'raw_target':None,'curve':[],'raw_hash':[]}
        def raw_hash(): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(candidate.state_dict().items()))).hexdigest()
        def train_ema(model,indices,joint):
            ema.sync(); loss=train_batch(model,indices,joint); ema.pending=True; return loss
        def val_ema(model,joint):
            if ema.ema is None: ema.start()
            ema.sync(); epoch=len(state['curve'])
            state['raw_hash'].append(raw_hash())
            if epoch==EP22[seed]: state['raw_target']={k:v.detach().clone() for k,v in model.state_dict().items()}
            vec=ema.evaluate(lambda: validation(model,joint)); value=vec.mean().item(); state['curve'].append(value)
            if value<state['best']: state['best']=value; state['best_epoch']=epoch; state['best_state']=ema.state()
            return vec
        t=time.perf_counter(); result,trace=e0002.fit(candidate,'joint',seed,train_ema,val_ema,raw_dir,{k:v.detach().clone() for k,v in candidate.state_dict().items()})
        fit_seconds=time.perf_counter()-t
        assert result['optimizer_steps']==720 and ema.updates==720 and len(state['curve'])==61
        torch.save({'model':state['best_state'],'epoch':state['best_epoch'],'validation_nll':state['best']},fitdir/'checkpoint.pt')
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'validation_nll_by_epoch':state['curve'],'selected_epoch':state['best_epoch'],'selected_validation_nll':state['best'],'raw_state_sha256_by_epoch':state['raw_hash']})
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':720,'batches':trace})
        # raw-trajectory identity (stop before scoring on failure)
        ctrace=read(r22/f'{seed}/candidate/actual_update_trace.json')['batches']; tr_ok=trace==ctrace
        e22csv=(r22/f'{seed}/candidate/learning_curve.csv').read_text().splitlines(); mycsv=(raw_dir/'learning_curve.csv').read_text().splitlines()
        train_col=lambda L:[r.split(',')[1] for r in L[1:]]; loss_ok=train_col(e22csv)==train_col(mycsv)
        rawsel=state['raw_target']; state_ok=rawsel is not None and set(rawsel)==set(ck22['model']) and all(torch.equal(rawsel[k],ck22['model'][k]) for k in rawsel)
        ident={'trace_equals_E0022':tr_ok,'trace_sha256':sha(fitdir/'actual_update_trace.json'),'E0022_trace_sha256':TR22[seed],'train_nll_column_identical_to_E0022_learning_curve':loss_ok,'raw_state_at_E0022_selected_epoch_equals_E0022_checkpoint':state_ok,'E0022_selected_epoch':EP22[seed]}
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'identity':ident,'checkpoint_sha256':sha(fitdir/'checkpoint.pt'),'fit_seconds':fit_seconds,'optimizer_steps':720,'ema_selected_epoch':state['best_epoch']})
        if not (tr_ok and state_ok and loss_ok): print('RAW TRAJECTORY IDENTITY FAILED',seed,ident,flush=True); sys.exit(3)
        result['fit_seconds_total']=fit_seconds
        # --- scoring ---
        loaded=torch.load(fitdir/'checkpoint.pt',weights_only=True,map_location='cpu'); cand=create().eval(); cand.load_state_dict(loaded['model'],strict=True)
        models={'E0019':reference,'E0022_candidate':control,'candidate':cand}; epochs={'E0019':ck19['epoch'],'E0022_candidate':ck22['epoch'],'candidate':loaded['epoch']}
        scalars={'E0019':ck19['validation_nll'],'E0022_candidate':ck22['validation_nll'],'candidate':loaded['validation_nll']}
        locked={'E0019':REF19[seed],'E0022_candidate':REF22[seed]}
        rows=[{'sample_id':r['sample_id'],'donor_id':cohort['validation'][(i-1)%64]['sample_id']} for i,r in enumerate(cohort['validation'])]; summaries={}
        for arm,model in models.items():
            d=out/str(seed)/arm; codes=encode(model,dev); assert codes.shape==(64,64,16) and codes.dtype==torch.float32
            val=validation(model,True); ov=original_vec(model); torch.testing.assert_close(val,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(val.mean(),torch.tensor(scalars[arm]),rtol=1.3e-6,atol=1e-5)
            baseline.write(d/'selected-validation-callback.json',{'callback_vector_shape':list(val.shape),'vector_max_abs_error':(val-ov).abs().max().item(),'callback_mean':val.mean().item(),'saved_checkpoint_scalar':scalars[arm],'rtol':1.3e-6,'atol':1e-5,'passed':True})
            if arm in locked: selected={'threshold':locked[arm][0],'validation_free_f1':locked[arm][1]}
            else: (d/'calibration').mkdir(exist_ok=True); selected=select_threshold(model,codes,target,d/'calibration')
            info={'checkpoint_epoch':epochs[arm],**selected,'conditions':{}}
            for cond,cc in (('matched',codes),('shuffled',codes[donor])):
                residual=model.residual(cc); pred=rollout(model,residual,selected['threshold']); m=metrics(pred.unsqueeze(1),target); valid=baseline.valid_cover(pred); assert valid.all()
                torch.save(pred,d/f'{cond}_cover.pt')
                assert torch.equal(pred,rollout(model,model.residual(cc),selected['threshold']))
                if cond=='matched' and arm in locked: assert abs(pack(m)['f1']-selected['validation_free_f1'])<=1e-6
                nll=model.nll(residual,dev[-2],dev[-1])  # active code, recipient target/mask
                if cond=='matched': torch.testing.assert_close(nll,val,rtol=1.3e-6,atol=1e-5)
                info['conditions'][cond]={**pack(m),'mean_teacher_forced_link_nll':nll.double().mean().item(),'valid_ordered_covers':int(valid.sum()),'target_substitution_predictions_unchanged':True}
                for i,row in enumerate(rows): row.setdefault(arm,{})[cond]={**{k:v[i,0].item() for k,v in m.items()},'eligible_teacher_forced_link_nll':nll[i].item(),'valid_ordered_cover':valid[i].item()}
            verify_nll(model,dev); verify_nll(model,train)
            def infer(): return rollout(model,model.residual(encode(model,dev)),selected['threshold'])
            infer(); tm=[]
            for _ in range(5):
                t0=time.perf_counter(); infer(); tm.append(time.perf_counter()-t0)
            info['warm_64_graph_seconds']=tm; info['median_warm_64_graph_seconds']=sorted(tm)[2]
            summaries[arm]=info
        for name,(x,y) in {'candidate_minus_E0019':('candidate','E0019'),'candidate_minus_E0022_candidate':('candidate','E0022_candidate'),'E0022_candidate_minus_E0019':('E0022_candidate','E0019')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['candidate_matched_minus_shuffled'].append([rows[i]['candidate']['matched']['f1']-rows[i]['candidate']['shuffled']['f1'] for i in range(64)])
        baseline.write(out/str(seed)/'per_graph.json',rows)
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates':720,'identity':ident,'ema_selected_epoch':loaded['epoch'],'retained_updates_since_E0021_candidate':12*loaded['epoch'],'retained_updates_since_E0019':12*(EP20[seed]+ck20['epoch']+loaded['epoch']),'planned_updates_since_E0019':2160,'fit_seconds':fit_seconds}
        baseline.write(out/'summary.json',summary)
    if a.preflight_only: return
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['candidate_minus_E0019']
    summary['qualifies']=bool(q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0); summary['total_seconds']=time.perf_counter()-start; baseline.write(out/'summary.json',summary)

if __name__=='__main__': main()
