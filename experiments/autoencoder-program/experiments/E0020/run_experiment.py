"""E0020: graph-shared code-channel dropout during optimization only."""
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
ARCHIVE_MANIFEST_SHA="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
REFERENCE={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
CKPT={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
P=.05

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--preflight-only',action='store_true'); a=ap.parse_args()
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True)
    e19=HERE.parent/'E0019/run_experiment.py'; assert sha(e19)=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    e18=HERE.parent/'E0018/run_experiment.py'; assert sha(e18)=='f145792e292170e40a4336b4fb78c97441bd07ce60129a45f7c2219c63970e59'
    ref=load(e19,'e0019_reference')
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002()
    digest,encode=e0003.digest,e0003.encode
    e19root=root/'E0019/attempt-01'; manifest=e19root/'artifact-manifest.json'
    assert digest(manifest)==ARCHIVE_MANIFEST_SHA
    mf=read(manifest); assert mf['experiment_id']=='E0019'; files={x['path']:x for x in mf['artifacts']}
    def verify(path,base=e19root):
        item=files[str(path.relative_to(base))]; assert path.stat().st_size==item['size_bytes'] and digest(path)==item['sha256']; return item['sha256']
    for seed,expected in CKPT.items(): assert verify(e19root/f'{seed}/candidate/checkpoint.pt')==expected
    b=root/'B0000/attempt-01'; bm=b/'artifact-manifest.json'; assert digest(bm)=='542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
    bfiles={x['path']:x for x in read(bm)['artifacts']}
    def vb(p):
        x=bfiles[str(p.relative_to(b))]; assert p.stat().st_size==x['size_bytes'] and digest(p)==x['sha256']; return x['sha256']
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
    prepared_inputs={}
    for seed in (7,17):
        (out/str(seed)).mkdir(parents=True,exist_ok=True)
        config=results/str(seed)/'decoder.yaml'; vb(config); parsed=yaml.load(config.read_text(),Loader=get_loader())['decoder']
        torch.manual_seed(seed); base,latent,_=initialize(parsed,seed,baseline.ATOMS)
        def create(): return ref.install_second_neighbor_residual(ref.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        reference=create(); ck=torch.load(e19root/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); reference.load_state_dict(ck['model'],strict=True); reference.eval()
        cache=cache_likelihood(reference,train,encode(reference,train),32); allcache=cache_likelihood(reference,(*train[:-1],ordered),encode(reference,train),32)
        neg=[]
        for g,row in enumerate(allcache):
            codes,parents,children,logits,targets=row; keep=omitted[g,parents,children]; assert not targets[keep].any(); neg.append((codes,parents[keep],children[keep],logits[keep],targets[keep]))
        devcache=cache_likelihood(reference,dev,encode(reference,dev),32); devbatch=collate(devcache,list(range(64)))
        prepared_inputs[seed]=(create,reference,ck,cache,neg,devbatch,parsed)
    if not (out/'cohort.json').exists(): baseline.write(out/'cohort.json',cohort)
    start=time.perf_counter(); summary={'experiment_id':'E0020','seeds':{}}; deltas={n:[] for n in ('candidate_minus_E0019','control_minus_E0019','candidate_minus_control','candidate_matched_minus_shuffled')}
    for seed in (7,17):
        create,reference,refck,cache,neg,devbatch,parsed=prepared_inputs[seed]; refcodes=encode(reference,dev); target=dev[-2]
        control=create().eval(); candidate=create().eval()
        src={k:v.detach().clone() for k,v in refck['model'].items()}; control.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); candidate.load_state_dict({k:v.clone() for k,v in src.items()},strict=True)
        assert all(torch.equal(control.state_dict()[k],candidate.state_dict()[k]) and torch.equal(candidate.state_dict()[k],src[k]) for k in src)
        generator=torch.Generator(device='cpu').manual_seed(20000+seed); draws=[]
        def loss_with_codes(model,indices,codes):
            ids=indices.tolist(); pos=link_nll(model,(codes,*collate(cache,ids)[1:])); ns=collate(neg,ids); assert not ns[-1].any()
            return pos+.25*link_nll(model,(codes,*ns[1:]))
        def make_batch(model,indices,drop,fixed_mask=None):
            codes=model.encode(*(part[indices] for part in train[:3])); assert codes.shape==(len(indices),64,16) and codes.dtype==torch.float32 and codes.requires_grad
            mask=None; kept=dropped=0
            if drop:
                mask=fixed_mask if fixed_mask is not None else (torch.rand((len(indices),1,16),generator=generator,dtype=torch.float32)>=P).to(codes.dtype)
                kept=int(mask.sum()); dropped=mask.numel()-kept; codes=codes*mask/(1-P)
            if drop and fixed_mask is None: draws.append({'shape':list(mask.shape),'kept':kept,'dropped':dropped})
            return loss_with_codes(model,indices,codes)
        def validation(model,_joint): return link_nll(model,(encode(model,dev),*devbatch[1:]))
        # Fixed-mask and gradient checks precede any optimizer fitting.
        testgen=torch.Generator(device='cpu').manual_seed(91000+seed); toy=torch.ones((3,64,16),requires_grad=True); fixed=(torch.rand((3,1,16),generator=testgen)>=P).float(); masked=toy*fixed/.95
        toy_loss=masked.square().mean(); toy_loss.backward(); assert toy.grad is not None and toy.grad.abs().sum()>0 and fixed.sum()>0 and (fixed==0).any()
        ids=torch.tensor([0,1]); synthetic_gen=torch.Generator(device='cpu').manual_seed(10000+seed); fixedmask=(torch.rand((2,1,16),generator=synthetic_gen)>=P).float()
        real=encode(candidate,tuple(x[ids] for x in train)); masked_real=real*fixedmask/.95
        actual=make_batch(candidate,ids,True,fixedmask); direct1=link_nll(candidate,(masked_real,*collate(cache,[0,1])[1:])); ncache=collate(neg,[0,1]); direct2=link_nll(candidate,(masked_real,*ncache[1:])); expected=direct1+.25*direct2
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        actual.mean().backward(); assert candidate.first.weight.grad is not None and candidate.first.weight.grad.abs().sum()>0
        candidate.zero_grad(set_to_none=True)
        # Live validation must use current codes, and validation must not consume the fit RNG.
        generator_before=generator.get_state().clone(); initial_codes=encode(candidate,dev).detach().clone(); initial_val=validation(candidate,True)
        ref_val=validation(reference,True); torch.testing.assert_close(initial_val,ref_val,rtol=0,atol=0); assert torch.equal(initial_codes,refcodes)
        original={k:v.detach().clone() for k,v in candidate.state_dict().items()}; stale=initial_val.clone(); candidate.first.weight.data[0,0].add_(.01)
        perturbed=validation(candidate,True); assert not torch.equal(encode(candidate,dev),initial_codes) and not torch.equal(perturbed,stale)
        candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items())
        assert torch.equal(generator_before,generator.get_state())
        original_codes=encode(reference,dev); assert torch.equal(original_codes,refcodes)
        ref_dev=link_nll(reference,(refcodes,*devbatch[1:])); torch.testing.assert_close(ref_dev.mean(),torch.tensor(refck['validation_nll']),rtol=1.3e-6,atol=1e-5)
        pre={'initial_state_exact':True,'reference_checkpoint_sha256':CKPT[seed],'code_shape':list(refcodes.shape),'reference_validation_mean':ref_dev.mean().item(),'checkpoint_validation_scalar':refck['validation_nll'],'synthetic_mask_shape':list(fixed.shape),'synthetic_kept':int(fixed.sum()),'synthetic_dropped':int((fixed==0).sum()),'nonzero_gradient':True,'fixed_mask_real_batch_loss_checked':True,'real_masked_loss_gradient_nonzero':True,'epoch_zero_live_validation_matches_original_vector':True,'perturbed_current_codes_differ_from_stale':True,'perturbed_live_validation_differs_from_stale':True,'state_restored_exactly':True,'fit_rng_draws_before_fit':0,'locked_reference_replay':{}}
        for name,(q,f) in [('E0019',REFERENCE[seed])]:
            pred=rollout(reference,reference.residual(refcodes),q); observed=pack(metrics(pred.unsqueeze(1),target))['f1']; assert abs(observed-f)<=1e-6; pre['locked_reference_replay'][name]={'threshold':q,'f1':observed}
        baseline.write(out/str(seed)/'preflight.json',pre)
        if a.preflight_only: continue
        # Both arms continue from the complete E0019 checkpoint; candidate alone draws dropout masks.
        results_fit={}; arm_models={'control':control,'candidate':candidate}
        for arm,model in arm_models.items():
            fitdir=out/str(seed)/arm; fitdir.mkdir(parents=True,exist_ok=True)
            tracepath=fitdir/'actual_update_trace.json'; evidencepath=fitdir/'fit_evidence_before_scoring.json'
            if (fitdir/'checkpoint.pt').is_file() and tracepath.is_file() and evidencepath.is_file():
                # Resume scoring from immutable, already persisted fit outputs.
                record=read(tracepath); evidence=read(evidencepath); trace=record['batches']; result=evidence['fit_result']
                assert result['optimizer_steps']==720 and len(trace)==720 and sha(fitdir/'checkpoint.pt')==evidence['checkpoint_sha256']
                if arm=='candidate':
                    saved=record['dropout_draws']; assert len(saved)==720==record['dropout_updates']; draws.extend(saved)
                    for batch,entry in zip(trace,saved,strict=True):
                        replay=(torch.rand((len(batch),1,16),generator=generator,dtype=torch.float32)>=P)
                        assert list(replay.shape)==entry['shape'] and int(replay.sum())==entry['kept'] and replay.numel()-int(replay.sum())==entry['dropped']
                else: assert record['dropout_updates']==0 and not record['dropout_draws']
            else:
                assert not tracepath.exists() and not evidencepath.exists() and not (fitdir/'checkpoint.pt').exists(), 'partial fit artifacts require coordinator review'
                t=time.perf_counter(); train_batch=lambda m,idx,joint,drop=(arm=='candidate'): make_batch(m,idx,drop)
                result,trace=e0002.fit(model,'joint',seed,train_batch,validation,fitdir,{k:v.detach().clone() for k,v in model.state_dict().items()})
                assert result['optimizer_steps']==720
                record={'optimizer_steps':len(trace),'batches':trace,'dropout_updates':len(draws) if arm=='candidate' else 0,'dropout_draws':draws if arm=='candidate' else [],'dropout_seed':20000+seed if arm=='candidate' else None,'mask_shape_per_update':'[batch,1,16]' if arm=='candidate' else None}
                baseline.write(tracepath,record)
                baseline.write(evidencepath,{'fit_result':result,'trace_sha256':sha(tracepath),'checkpoint_sha256':sha(fitdir/'checkpoint.pt'),'fit_seconds':time.perf_counter()-t,'optimizer_steps':720})
                if arm=='candidate': assert len(draws)==720
            results_fit[arm]=result
        assert read(out/str(seed)/'control/actual_update_trace.json')['batches']==read(out/str(seed)/'candidate/actual_update_trace.json')['batches']
        expected_rng=torch.Generator(device='cpu').manual_seed(20000+seed)
        for batch in read(out/str(seed)/'candidate/actual_update_trace.json')['batches']:
            torch.rand((len(batch),1,16),generator=expected_rng,dtype=torch.float32)
        assert len(draws)==720 and torch.equal(generator.get_state(),expected_rng.get_state())
        rng_after_fit=generator.get_state().clone()
        # Score only after both traces and checkpoints have been persisted.
        rows=[{'sample_id':r['sample_id'],'donor_id':cohort['validation'][(i+1)%64]['sample_id']} for i,r in enumerate(cohort['validation'])]; summaries={}
        donor=torch.arange(64).roll(1)
        models={'E0019':reference}
        for arm in ('control','candidate'):
            loaded=torch.load(out/str(seed)/arm/'checkpoint.pt',weights_only=True,map_location='cpu'); model=create().eval(); model.load_state_dict(loaded['model'],strict=True); models[arm]=model
        for arm,model in models.items():
            (out/str(seed)/arm).mkdir(parents=True,exist_ok=True)
            codes=encode(model,dev); assert codes.shape==(64,64,16) and codes.dtype==torch.float32
            val=validation(model,True)
            original_vector=model.nll(model.residual(codes),dev[-2],dev[-1])
            torch.testing.assert_close(val,original_vector,rtol=1.3e-6,atol=1e-5)
            scalar=refck['validation_nll'] if arm=='E0019' else torch.load(out/str(seed)/arm/'checkpoint.pt',weights_only=True,map_location='cpu')['validation_nll']
            torch.testing.assert_close(val.mean(),torch.tensor(scalar),rtol=1.3e-6,atol=1e-5)
            baseline.write(out/str(seed)/arm/'selected-validation-callback.json',{'callback_vector_shape':list(val.shape),'original_vector_max_abs_error':(val-original_vector).abs().max().item(),'callback_mean':val.mean().item(),'saved_checkpoint_scalar':scalar,'rtol':1.3e-6,'atol':1e-5,'passed':True})
            if arm=='E0019': cutoff=REFERENCE[seed][0]; selected={'threshold':cutoff,'validation_free_f1':REFERENCE[seed][1]}
            else:
                (out/str(seed)/arm/'calibration').mkdir(parents=True,exist_ok=True)
                selected=select_threshold(model,codes,target,out/str(seed)/arm/'calibration')
            info={'checkpoint_epoch':refck['epoch'] if arm=='E0019' else loaded['epoch'],'checkpoint_sha256':sha(e19root/f'{seed}/candidate/checkpoint.pt') if arm=='E0019' else sha(out/str(seed)/arm/'checkpoint.pt'),**selected,'conditions':{}}
            for cond,cc in [('matched',codes),('shuffled',codes[donor])]:
                pred=rollout(model,model.residual(cc),selected['threshold']); m=metrics(pred.unsqueeze(1),target); valid=baseline.valid_cover(pred); assert valid.all(); torch.save(pred,out/str(seed)/arm/f'{cond}_cover.pt')
                # The free rollout has no target argument; substituting evaluation labels cannot change it.
                altered_targets=target.roll(1,0); assert not torch.equal(target,altered_targets)
                pred_after_target_substitution=rollout(model,model.residual(cc),selected['threshold']); assert torch.equal(pred,pred_after_target_substitution)
                info['conditions'][cond]={**pack(m),'valid_ordered_covers':int(valid.sum()),'target_substitution_predictions_unchanged':True}
                for i,row in enumerate(rows): row.setdefault(arm,{})[cond]={**{k:v[i,0].item() for k,v in m.items()},'eligible_teacher_forced_link_nll':model.nll(model.residual(codes[i:i+1]),dev[-2][i:i+1],dev[-1][i:i+1]).item()}
            teacher=model.nll(model.residual(codes),dev[-2],dev[-1]); info['mean_teacher_forced_link_nll']=teacher.double().mean().item()
            verify_nll(model,dev)
            def infer(): return rollout(model,model.residual(encode(model,dev)),selected['threshold'])
            infer(); timings=[]
            for _ in range(5):
                t=time.perf_counter(); infer(); timings.append(time.perf_counter()-t)
            info['warm_64_graph_seconds']=timings; info['median_warm_64_graph_seconds']=sorted(timings)[len(timings)//2]
            summaries[arm]=info
        for name,(x,y) in {'candidate_minus_E0019':('candidate','E0019'),'control_minus_E0019':('control','E0019'),'candidate_minus_control':('candidate','control'),'candidate_matched_minus_shuffled':('candidate','candidate')}.items():
            if name=='candidate_matched_minus_shuffled': vals=[rows[i]['candidate']['matched']['f1']-rows[i]['candidate']['shuffled']['f1'] for i in range(64)]
            else: vals=[rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)]
            deltas[name].append(vals)
        baseline.write(out/str(seed)/'per_graph.json',rows); summary['seeds'][str(seed)]={'arms':summaries,'optimizer_updates':{'control':720,'candidate':720},'dropout_draw_count':720,'dropout_kept_dropped':{'kept':sum(x['kept'] for x in draws),'dropped':sum(x['dropped'] for x in draws)}}; baseline.write(out/'summary.json',summary)
        assert torch.equal(generator.get_state(),rng_after_fit)
    if a.preflight_only:return
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['candidate_minus_E0019']; summary['qualifies']=q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0; summary['total_seconds']=time.perf_counter()-start; baseline.write(out/'summary.json',summary)

if __name__=='__main__': main()
