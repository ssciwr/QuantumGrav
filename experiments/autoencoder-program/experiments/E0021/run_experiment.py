"""E0021: one more standard 60-epoch block from the archived E0020 standard control."""
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
E19_MANIFEST="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
E20_MANIFEST="98dcecc455d22f4728d3ac9439a9711cb12a24ed65a7a75b4cd822ac25c698ae"
E20_SUPP="d9b5ba529e9d3bbb03dddf7880c8a3195e323aa002e1b1623bed85df35c5fbda"
REF19={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
REF20={7:(.61,.8603422576561570),17:(.57,.8490128749981523)}
CK19={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
CK20={7:"458b1ca1bc648d501f42a1e6fe7a313c6cf742486082b73e9f323437e7bc1174",17:"49ca6bc8294a11baa7f38835d59c70eb077a8614bedc0e8d260485adc5f95c56"}
EP20={7:49,17:56}
COEF=.25

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--preflight-only',action='store_true'); a=ap.parse_args()
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True)
    e19=HERE.parent/'E0019/run_experiment.py'; assert sha(e19)=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    ref=load(e19,'e0019_reference')
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002()
    digest,encode=e0003.digest,e0003.encode
    def manifest_files(path,expected,eid):
        assert digest(path)==expected; m=read(path); assert m['experiment_id']==eid; return {x['path']:x for x in m['artifacts']}
    r19=root/'E0019/attempt-01'; r20=root/'E0020/attempt-01'; r20s=root/'E0020/attempt-02'
    f19=manifest_files(r19/'artifact-manifest.json',E19_MANIFEST,'E0019'); f20=manifest_files(r20/'artifact-manifest.json',E20_MANIFEST,'E0020'); f20s=manifest_files(r20s/'artifact-manifest.json',E20_SUPP,'E0020')
    def verify(path,base,files):
        item=files[str(path.relative_to(base))]; assert path.stat().st_size==item['size_bytes'] and digest(path)==item['sha256']; return item['sha256']
    for seed in (7,17):
        assert verify(r19/f'{seed}/candidate/checkpoint.pt',r19,f19)==CK19[seed]
        assert verify(r20/f'{seed}/control/checkpoint.pt',r20,f20)==CK20[seed]
        verify(r20/f'{seed}/control/actual_update_trace.json',r20,f20)
    for n in ('corrected_summary.json','7_per_graph_corrected.json','17_per_graph_corrected.json'): verify(r20s/n,r20s,f20s)
    supp=read(r20s/'corrected_summary.json')
    for seed in (7,17):
        sc=supp['seeds'][str(seed)]['arms']['control']; assert sc['checkpoint_epoch']==EP20[seed] and sc['threshold']==REF20[seed][0] and abs(sc['validation_free_f1']-REF20[seed][1])<=1e-12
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
    ARMS=('E0019','E0020_control','candidate')
    start=time.perf_counter(); summary={'experiment_id':'E0021','seeds':{}}
    deltas={n:[] for n in ('candidate_minus_E0019','candidate_minus_E0020_control','E0020_control_minus_E0019','candidate_matched_minus_shuffled')}
    donor=torch.arange(64).roll(1)
    for seed in (7,17):
        for arm in ARMS: (out/str(seed)/arm).mkdir(parents=True,exist_ok=True)
        assert len({str(out/str(s)/x) for s in (7,17) for x in ARMS})==6
        config=results/str(seed)/'decoder.yaml'; vb(config); parsed=yaml.load(config.read_text(),Loader=get_loader())['decoder']
        torch.manual_seed(seed); base,latent,_=initialize(parsed,seed,baseline.ATOMS)
        def create(): return ref.install_second_neighbor_residual(ref.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        reference=create(); ck19=torch.load(r19/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); reference.load_state_dict(ck19['model'],strict=True); reference.eval()
        control=create(); ck20=torch.load(r20/f'{seed}/control/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck20['epoch']==EP20[seed]; control.load_state_dict(ck20['model'],strict=True); control.eval()
        candidate=create(); src={k:v.detach().clone() for k,v in ck20['model'].items()}; candidate.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); candidate.eval()
        assert all(torch.equal(candidate.state_dict()[k],src[k]) and torch.equal(control.state_dict()[k],src[k]) for k in src)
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
        codes20=encode(control,dev); assert codes20.shape==(64,64,16) and codes20.dtype==torch.float32
        v20=validation(control,True); torch.testing.assert_close(v20,original_vec(control),rtol=1.3e-6,atol=1e-5)
        torch.testing.assert_close(v20.mean(),torch.tensor(ck20['validation_nll']),rtol=1.3e-6,atol=1e-5)
        v19=validation(reference,True); torch.testing.assert_close(v19,original_vec(reference),rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(v19.mean(),torch.tensor(ck19['validation_nll']),rtol=1.3e-6,atol=1e-5)
        cand0=validation(candidate,True); assert torch.equal(cand0,v20)  # epoch-zero candidate == inherited control
        original={k:v.detach().clone() for k,v in candidate.state_dict().items()}; stale=cand0.clone(); stale_codes=encode(candidate,dev).detach().clone()
        candidate.first.weight.data[0,0].add_(.01); perturbed=validation(candidate,True)
        assert not torch.equal(encode(candidate,dev),stale_codes) and not torch.equal(perturbed,stale)
        candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items())
        replay={}
        for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0020_control',control,REF20[seed])):
            pred=rollout(model,model.residual(encode(model,dev)),q); got=pack(metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6; replay[name]={'threshold':q,'f1':got,'abs_error':abs(got-f)}
        pre={'E0020_control_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'control_checkpoint_sha256':CK20[seed],'E0019_checkpoint_sha256':CK19[seed],'epoch_zero_callback_max_abs_error':(v20-original_vec(control)).abs().max().item(),'epoch_zero_callback_mean':v20.mean().item(),'saved_control_scalar':ck20['validation_nll'],'candidate_initial_state_exact':True,'perturbed_codes_differ':True,'perturbed_validation_differs':True,'state_restored_exactly':True,'locked_reference_replay':replay}
        baseline.write(out/str(seed)/'preflight.json',pre)
        if a.preflight_only: print('seed',seed,'preflight passed',flush=True); continue
        fitdir=out/str(seed)/'candidate'
        assert not (fitdir/'checkpoint.pt').exists()
        t=time.perf_counter(); result,trace=e0002.fit(candidate,'joint',seed,train_batch,validation,fitdir,{k:v.detach().clone() for k,v in candidate.state_dict().items()})
        assert result['optimizer_steps']==720
        ctrace=read(r20/f'{seed}/control/actual_update_trace.json')['batches']; assert trace==ctrace
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':720,'batches':trace,'matches_E0020_control_order':True})
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'trace_sha256':sha(fitdir/'actual_update_trace.json'),'checkpoint_sha256':sha(fitdir/'checkpoint.pt'),'fit_seconds':time.perf_counter()-t,'optimizer_steps':720})
        # --- scoring ---
        loaded=torch.load(fitdir/'checkpoint.pt',weights_only=True,map_location='cpu'); cand=create().eval(); cand.load_state_dict(loaded['model'],strict=True)
        models={'E0019':reference,'E0020_control':control,'candidate':cand}; epochs={'E0019':ck19['epoch'],'E0020_control':ck20['epoch'],'candidate':loaded['epoch']}
        scalars={'E0019':ck19['validation_nll'],'E0020_control':ck20['validation_nll'],'candidate':loaded['validation_nll']}
        locked={'E0019':REF19[seed],'E0020_control':REF20[seed]}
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
        for name,(x,y) in {'candidate_minus_E0019':('candidate','E0019'),'candidate_minus_E0020_control':('candidate','E0020_control'),'E0020_control_minus_E0019':('E0020_control','E0019')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['candidate_matched_minus_shuffled'].append([rows[i]['candidate']['matched']['f1']-rows[i]['candidate']['shuffled']['f1'] for i in range(64)])
        baseline.write(out/str(seed)/'per_graph.json',rows)
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates':720,'retained_updates_since_E0020_control':12*loaded['epoch'],'retained_updates_since_E0019':12*(ck20['epoch']+loaded['epoch']),'planned_updates_since_E0019':1440,'fit_seconds':result['fit_seconds']}
        baseline.write(out/'summary.json',summary)
    if a.preflight_only: return
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['candidate_minus_E0019']
    summary['qualifies']=bool(q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0); summary['total_seconds']=time.perf_counter()-start; baseline.write(out/'summary.json',summary)

if __name__=='__main__': main()
