"""E0030: split-half threshold-optimism diagnostic. Frozen weights only; no fitting, no optimizer."""
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
MAN={'E0019':"0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4",'E0023':"1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6",'E0027':"3cb6f338314fa35b724cb60ccb1772d79162c987ce874cf50f46ecf85e96bd85",'E0028':"7bdacd4ba4509454ca80c2447bb1ea9c2b614aa38f1e94c6986fb62698f20449",'E0029':"2097a923cabf1d038a15ec64442348c691d5236f2857072fe59697975147b2f9"}
# label -> (attempt, relative path, {seed:(threshold,f1)}, {seed:sha})
LOCKED={
 'E0019':('E0019','candidate',{7:(.60,.8562337234616280),17:(.57,.8488894598558545)},{7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}),
 'E0023':('E0023','candidate',{7:(.56,.8632742138579488),17:(.56,.8544828649610281)},{7:"c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee",17:"cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9"}),
 'E0027_raw':('E0027','raw',{7:(.54,.8730546608567238),17:(.62,.8615403044968843)},{7:"f68cf61dfa92da3209342075aff56ec604bd83358029510fe5fe33c6418eab7c",17:"1005b6081f6106aa37c0b149e77fb8f2613002ac4715b53d942c296d219c5578"}),
 'E0028_raw':('E0028','raw',{7:(.45,.8746602507308125),17:(.58,.8656154405325651)},{7:"088efe758868746031611493dddfb653aeec886fdf5b3253ea003732a585c85e",17:"c2d66e6f14248d78e228fbe6be5e069289761d2c8953bf081f6555db40c6fc78"}),
 'E0028_ema':('E0028','ema',{7:(.52,.8765562465414405),17:(.60,.8661943357437849)},{7:"61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec",17:"68e8e522a6a3ea404d1083434e2a5fb094bdcdc501b523de751a7cfe2bd86884"}),
 'E0029_raw':('E0029','raw',{7:(.50,.8765756711363792),17:(.64,.8688966548070312)},{7:"39bea61e314bb32cabadb6d34be9dc25e35a5bbabf254bad9233b3b74b9d42d8",17:"82d4e6b4cc687d3de957135f5d88bbc843aef833569e4c0327f8f7e35a7b53b9"}),
 'E0029_ema':('E0029','ema',None,{7:"61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec",17:"7372947457ef184f76f89538bce900756615e52d16a038492eeeedb737febc0c"}),
}
LABELS=list(LOCKED)
CONTRASTS=[('E0029_raw','E0027_raw'),('E0029_raw','E0019'),('E0027_raw','E0023'),('E0023','E0019'),('E0029_ema','E0029_raw'),('E0028_ema','E0028_raw')]
PERM_SEED=20261204; BOOT_SEED=20261202; SENS_SEED=20261205; NSENS=200; RESAMPLES=10_000
SEEDS=(7,17)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def crossfit(G,perm):
    """G: (99,64) per-graph F1 grid. Returns cross-fitted per-graph vector and split details. Ties -> lowest threshold (argmax = first)."""
    A,B=perm[:32],perm[32:]
    ia=int(np.argmax(G[:,A].mean(axis=1))); ib=int(np.argmax(G[:,B].mean(axis=1)))
    cf=np.empty(64); cf[B]=G[ia,B]; cf[A]=G[ib,A]
    return cf,ia,ib,float(G[ia,A].mean()),float(G[ib,B].mean())

def boot(diff_by_seed):
    by=np.array(diff_by_seed,dtype=np.float64); paired=by.mean(axis=0)
    rng=np.random.default_rng(BOOT_SEED); s=rng.integers(64,size=(RESAMPLES,64))
    return {'seed_deltas':{str(k):float(v) for k,v in zip(SEEDS,by.mean(axis=1))},'mean_delta':float(paired.mean()),'interval_95':np.percentile(paired[s].mean(axis=1),[2.5,97.5]).tolist(),'seed':BOOT_SEED,'resamples':RESAMPLES,'units':64}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); a=ap.parse_args()
    t_start=time.perf_counter()
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True)
    assert sha(HERE/'run_experiment.py')==sha(out/'launch-run_experiment.py')  # launch copy equals executed runner
    e19=HERE.parent/'E0019/run_experiment.py'; assert sha(e19)=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    ref=load(e19,'e0019_reference')
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002()
    digest,encode=e0003.digest,e0003.encode
    # ---- digest verification before loading ----
    files={}; atts={}
    for eid,exp in MAN.items():
        atts[eid]=root/eid/'attempt-01'; assert digest(atts[eid]/'artifact-manifest.json')==exp
        m=read(atts[eid]/'artifact-manifest.json'); assert m['experiment_id']==eid; files[eid]={x['path']:x for x in m['artifacts']}
    def verify(path,eid):
        item=files[eid][str(path.relative_to(atts[eid]))]; assert path.stat().st_size==item['size_bytes'] and digest(path)==item['sha256']; return item['sha256']
    ckpath={}; digests_checked={}
    for lab,(eid,sub,_ref,cks) in LOCKED.items():
        for seed in SEEDS:
            p=atts[eid]/f'{seed}/{sub}/checkpoint.pt'; assert verify(p,eid)==cks[seed]; ckpath[(lab,seed)]=p; digests_checked[f'{lab}/{seed}']=cks[seed]
    verify(atts['E0029']/'summary.json','E0029'); s29=read(atts['E0029']/'summary.json')
    locked={}
    for lab,(eid,sub,r,_c) in LOCKED.items():
        locked[lab]={}
        for seed in SEEDS:
            if r is None:
                sc=s29['seeds'][str(seed)]['arms']['ema']; locked[lab][seed]=(sc['threshold'],sc['validation_free_f1'])
            else: locked[lab][seed]=r[seed]
    # cross-check hard-coded locked values against E0029 summary where it holds them
    for seed in SEEDS:
        for lab,arm in (('E0029_raw','raw'),('E0028_raw','E0028_raw'),('E0028_ema','E0028_ema'),('E0027_raw','E0027_raw'),('E0023','E0023')):
            sc=s29['seeds'][str(seed)]['arms'][arm]; assert sc['threshold']==locked[lab][seed][0] and abs(sc['validation_free_f1']-locked[lab][seed][1])<=1e-12,(lab,seed)
    b=root/'B0000/attempt-01'; bm=b/'artifact-manifest.json'; assert digest(bm)=='542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
    bfiles={x['path']:x for x in read(bm)['artifacts']}
    def vb(p):
        item=bfiles[str(p.relative_to(b))]; assert p.stat().st_size==item['size_bytes'] and digest(p)==item['sha256']; return item['sha256']
    results=b/'results'; cohort=read(results/'cohort.json'); vb(results/'cohort.json'); prov=read(results/'manifest.json'); vb(results/'manifest.json')
    hist=a.main_checkout/'analysis/atom_tables/autoencoder'; sys.path.insert(0,str(hist))
    from evaluate_decoding import metrics,pack,rollout
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder,get_loader,initialize,prepare
    import yaml
    import QuantumGrav.models.autoregressive_decoder as decoder
    baseline=e0003.load_baseline(); assert baseline.SPLIT_SHA=='6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5'
    assert sha(AUDIT/'experiments/autoencoder-program/baseline/run.py')=='441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    assert digest(Path(decoder.__file__))==baseline.DECODER_SHA=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.module_digests(a.main_checkout,Path('analysis'))==prov['historical_source_sha256']
    folds,co=baseline.read_pilot(AUDIT/'experiments/minkowski64-pilot'); assert co==cohort
    assert set(folds)=={'train','validation'} or 'test' not in folds
    dev=prepare(folds['validation']); assert len(dev[0])==64
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    trainable=e0002.HEAD+e0002.ENCODER
    candidate_type=e0004.birth_gap_scorer(NonlinearScorer)
    baseline.write(out/'cohort.json',cohort)
    target=dev[-2]; donor=torch.arange(64).roll(1); altered=target[donor]; assert not torch.equal(target,altered)
    grids={lab:{} for lab in LABELS}; replay={}; frozen_log={}; altered_log={}; flags={}
    pred_cache={}
    for seed in SEEDS:
        config=results/str(seed)/'decoder.yaml'; vb(config); parsed=yaml.load(config.read_text(),Loader=get_loader())['decoder']
        torch.manual_seed(seed); base,latent,_=initialize(parsed,seed,baseline.ATOMS)
        def create(): return ref.install_second_neighbor_residual(ref.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        reference=create(); ck19=torch.load(ckpath[('E0019',seed)],weights_only=True,map_location='cpu'); reference.load_state_dict(ck19['model'],strict=True); reference.eval()
        frozen_ref={k:v.detach().clone() for k,v in reference.state_dict().items() if not k.startswith(trainable)}; assert frozen_ref
        for lab in LABELS:
            ck=torch.load(ckpath[(lab,seed)],weights_only=True,map_location='cpu')
            model=create(); model.load_state_dict({k:v.clone() for k,v in ck['model'].items()},strict=True); model.eval()
            st=model.state_dict(); nt={k:v for k,v in st.items() if not k.startswith(trainable)}
            assert set(nt)==set(frozen_ref) and all(torch.equal(nt[k],frozen_ref[k]) for k in frozen_ref),lab
            frozen_log[f'{lab}/{seed}']=len(frozen_ref)
            with torch.no_grad():
                residual=model.residual(encode(model,dev))
                G=np.empty((99,64))
                for pc in range(1,100):
                    pred=rollout(model,residual,pc/100); f=metrics(pred.unsqueeze(1),target)['f1']
                    G[pc-1]=f[:,0].double().numpy()
                    if pc/100==locked[lab][seed][0]: pred_cache[(lab,seed)]=pred.clone()
                grids[lab][seed]=G
                q=locked[lab][seed][0]; assert (lab,seed) in pred_cache
                if lab in ('E0029_raw','E0019'):  # one state per seed: same saved cover rescored on altered targets must change F1
                    pr=pred_cache[(lab,seed)]; f0=metrics(pr.unsqueeze(1),target)['f1']; f1=metrics(pr.unsqueeze(1),altered)['f1']
                    altered_log[f'{lab}/{seed}']={'f1':pack(metrics(pr.unsqueeze(1),target))['f1'],'altered_target_f1':pack(metrics(pr.unsqueeze(1),altered))['f1'],'changes':not torch.equal(f0,f1)}
            mean_at=float(G[round(q*100)-1].mean()); replay[f'{lab}/{seed}']={'threshold':q,'locked_f1':locked[lab][seed][1],'grid_mean_f1':mean_at,'abs_error':abs(mean_at-locked[lab][seed][1]),'checkpoint_epoch':ck['epoch'],'checkpoint_sha256':sha(ckpath[(lab,seed)])}
            print('scored',lab,seed,round(time.perf_counter()-t_start,1),flush=True)
    # save grids and replay before asserting so failure leaves evidence
    baseline.write(out/'grids.json',{'thresholds':[p/100 for p in range(1,100)],'graph_order':'frozen development order of the cohort','grids':{lab:{str(s):grids[lab][s].tolist() for s in SEEDS} for lab in LABELS}})
    baseline.write(out/'replay.json',replay)
    replay_ok=all(r['abs_error']<=1e-6 for r in replay.values()); flags['replay_all_within_1e-6']=replay_ok
    flags['frozen_tensors_equal_all_states']=len(frozen_log)==len(LABELS)*len(SEEDS)
    flags['altered_target_rescore_changes_f1']=len(altered_log)==2*len(SEEDS) and all(v['changes'] for v in altered_log.values())
    flags['E0029_ema_seed7_grid_equals_E0028_ema_seed7']=bool(np.array_equal(grids['E0029_ema'][7],grids['E0028_ema'][7]))
    baseline.write(out/'preflight_checks.json',{'digests_checked':digests_checked,'frozen_tensor_counts':frozen_log,'altered_target':altered_log,'flags':flags,'locked_references':{l:{str(s):list(v) for s,v in d.items()} for l,d in locked.items()}})
    assert replay_ok,'REPLAY MISMATCH '+json.dumps({k:v['abs_error'] for k,v in replay.items() if v['abs_error']>1e-6})
    assert flags['frozen_tensors_equal_all_states'] and flags['altered_target_rescore_changes_f1'] and flags['E0029_ema_seed7_grid_equals_E0028_ema_seed7']
    # ---- analysis ----
    perm=np.random.default_rng(PERM_SEED).permutation(64); A,B=perm[:32],perm[32:]
    assert sorted(A.tolist()+B.tolist())==list(range(64))
    baseline.write(out/'split.json',{'rng_seed':PERM_SEED,'permutation':perm.tolist(),'half_A':A.tolist(),'half_B':B.tolist()})
    thr=[p/100 for p in range(1,100)]
    states={}; cf={lab:{} for lab in LABELS}; lockedvec={lab:{} for lab in LABELS}
    for lab in LABELS:
        states[lab]={}
        for s in SEEDS:
            G=grids[lab][s]; v,ia,ib,oa,ob=crossfit(G,perm); cf[lab][s]=v; lockedvec[lab][s]=G[round(locked[lab][s][0]*100)-1]
            lk=float(lockedvec[lab][s].mean())
            states[lab][str(s)]={'locked_threshold':locked[lab][s][0],'locked_f1':lk,'cross_fitted_f1':float(v.mean()),'optimism':lk-float(v.mean()),'t_A':thr[ia],'t_B':thr[ib],'oracle_A_f1':oa,'oracle_B_f1':ob,'cross_fitted_per_graph':v.tolist()}
    contrasts={}
    for x,y in CONTRASTS:
        c=boot([cf[x][s]-cf[y][s] for s in SEEDS]); c['locked_threshold_contrast']=float(np.mean([lockedvec[x][s].mean()-lockedvec[y][s].mean() for s in SEEDS]))
        c['locked_threshold_seed_deltas']={str(s):float(lockedvec[x][s].mean()-lockedvec[y][s].mean()) for s in SEEDS}
        c['seeds_positive']=sum(1 for v in c['seed_deltas'].values() if v>0)
        c['supported']=bool(c['mean_delta']>0 and c['seeds_positive']==2 and c['interval_95'][0]>0)
        contrasts[f'{x}_minus_{y}']=c
    # sensitivity
    rng=np.random.default_rng(SENS_SEED); opt={(l,s):[] for l in LABELS for s in SEEDS}; optm={l:[] for l in LABELS}; cm={f'{x}_minus_{y}':[] for x,y in CONTRASTS}
    for _ in range(NSENS):
        p=rng.permutation(64); v={}
        for l in LABELS:
            for s in SEEDS:
                v[(l,s)]=crossfit(grids[l][s],p)[0]; opt[(l,s)].append(float(lockedvec[l][s].mean()-v[(l,s)].mean()))
            optm[l].append(float(np.mean([opt[(l,s)][-1] for s in SEEDS])))
        for x,y in CONTRASTS: cm[f'{x}_minus_{y}'].append(float(np.mean([v[(x,s)].mean()-v[(y,s)].mean() for s in SEEDS])))
    def q3(x): return {'mean':float(np.mean(x)),'p2.5':float(np.percentile(x,2.5)),'p97.5':float(np.percentile(x,97.5))}
    sens={'splits':NSENS,'rng_seed':SENS_SEED,'optimism_by_state_seed':{f'{l}/{s}':q3(opt[(l,s)]) for l in LABELS for s in SEEDS},'optimism_seed_mean_by_state':{l:q3(optm[l]) for l in LABELS},
          'contrast_cross_fitted_mean':{k:{**q3(v),'fraction_positive':float(np.mean(np.array(v)>0))} for k,v in cm.items()}}
    summary={'experiment_id':'E0030','states':states,'contrasts':contrasts,'sensitivity':sens,'replay_max_abs_error':max(r['abs_error'] for r in replay.values()),'checks':flags,'weights_changed':False,'fitting':False,'total_seconds':time.perf_counter()-t_start}
    baseline.write(out/'summary.json',summary)

if __name__=='__main__': main()
