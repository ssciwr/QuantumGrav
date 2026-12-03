"""E0032 attempt-02 (amendment.md): fits and scores seed 17 only; seed 7 is loaded from the sealed attempt-01 and re-scored at locked thresholds without refitting. Original: E0032 order-dual (time-reversal) training augmentation at E0029's budget and order. Even epochs present the duals of the training graphs; everything else matches E0029."""
import argparse, glob, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook as _regpre

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
E19_MANIFEST="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
E23_MANIFEST="1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6"
E29_MANIFEST="2097a923cabf1d038a15ec64442348c691d5236f2857072fe59697975147b2f9"
A01_MANIFEST="2568e1215805384c0bb4011d5efc4919292cac4cd6cb8e4e3866f52ab8021ad0"  # sealed attempt-01 (aborted-at-cap-seed-17)
FIT_SEEDS=(17,); LOAD_SEEDS=(7,)
RUNNER="run_experiment_attempt02.py"
EPOCHS32=1440; TOTAL_UPDATES=17280; LR0=1e-3; ATOMS=64
SEEDS=(7,17)
REF23={7:(.56,.8632742138579488),17:(.56,.8544828649610281)}
CK23={7:"c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee",17:"cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9"}
EP23={7:60,17:59}
REF29R={7:(.50,.8765756711363792),17:(.64,.8688966548070312)}; EP29R={7:789,17:1169}
CK29R={7:"39bea61e314bb32cabadb6d34be9dc25e35a5bbabf254bad9233b3b74b9d42d8",17:"82d4e6b4cc687d3de957135f5d88bbc843aef833569e4c0327f8f7e35a7b53b9"}
REF29E={7:(.52,.8765562465414405),17:(.62,.8703302200883627)}; EP29E={7:615,17:1099}
CK29E={7:"61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec",17:"7372947457ef184f76f89538bce900756615e52d16a038492eeeedb737febc0c"}
DECAY=.99
REF19={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
CK19={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
COEF=.25
PERM_SEED=20261204; PROJECTION_CAP=1800; ANALYSIS_ESTIMATE=120.0
BLOCKS=((600,720),(1320,1440))
JULIA_DEPOT_GLOB=str(Path.home()/'.julia/packages/CausalSets/*/src/manifolds/manifold.jl')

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

def edge_lists(cover):
    """Per-graph sorted (u,v) edge lists of a bool cover tensor (B,64,64)."""
    return [sorted((int(u),int(v)) for u,v in g.nonzero().tolist()) for g in cover]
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

def crossfit(G,perm):
    """G: (99,64) per-graph F1 grid. Threshold-only 2-fold cross-fit for one fixed state. Ties -> lowest threshold."""
    A,B=perm[:32],perm[32:]
    ia=int(np.argmax(G[:,A].mean(axis=1))); ib=int(np.argmax(G[:,B].mean(axis=1)))
    cf=np.empty(64); cf[B]=G[ia,B]; cf[A]=G[ib,A]
    return cf,ia,ib
def loo(G):
    """Threshold-only leave-one-graph-out: threshold chosen on the other 63 graphs, scored on the held-out graph."""
    out=np.empty(64); sel=[]
    for i in range(64):
        keep=np.arange(64)!=i; k=int(np.argmax(G[:,keep].mean(axis=1))); out[i]=G[k,i]; sel.append(k)
    return out,sel

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--attempt01',required=True,type=Path); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--start-epoch',type=float,default=None); a=ap.parse_args()
    T0=a.start_epoch if a.start_epoch is not None else time.time()
    def elapsed(): return time.time()-T0
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True)
    attempt=out.parent if out.name=='preflight' else out
    assert sha(HERE/RUNNER)==sha(attempt/'launch-run_experiment_attempt02.py')  # launch copy equals executed runner
    runner_sha=sha(HERE/RUNNER)
    e19=HERE.parent/'E0019/run_experiment.py'; assert sha(e19)=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    ref=load(e19,'e0019_reference')
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002()
    digest,encode=e0003.digest,e0003.encode
    def manifest_files(path,expected,eid):
        assert digest(path)==expected; m=read(path); assert m['experiment_id']==eid; return {x['path']:x for x in m['artifacts']}
    r19=root/'E0019/attempt-01'; r23=root/'E0023/attempt-01'; r29=root/'E0029/attempt-01'
    f19=manifest_files(r19/'artifact-manifest.json',E19_MANIFEST,'E0019'); f23=manifest_files(r23/'artifact-manifest.json',E23_MANIFEST,'E0023'); f29=manifest_files(r29/'artifact-manifest.json',E29_MANIFEST,'E0029')
    def verify(path,base,files):
        item=files[str(path.relative_to(base))]; assert path.stat().st_size==item['size_bytes'] and digest(path)==item['sha256']; return item['sha256']
    for seed in SEEDS:
        assert verify(r19/f'{seed}/candidate/checkpoint.pt',r19,f19)==CK19[seed]
        assert verify(r23/f'{seed}/candidate/checkpoint.pt',r23,f23)==CK23[seed]
        assert verify(r29/f'{seed}/raw/checkpoint.pt',r29,f29)==CK29R[seed]
        assert verify(r29/f'{seed}/ema/checkpoint.pt',r29,f29)==CK29E[seed]
        verify(r29/f'{seed}/fit/actual_update_trace.json',r29,f29); verify(r29/f'{seed}/fit/ema_validation_curve.json',r29,f29); verify(r29/f'{seed}/fit/raw_fit/learning_curve.csv',r29,f29)
    verify(r23/'summary.json',r23,f23); supp=read(r23/'summary.json')
    verify(r29/'summary.json',r29,f29); s29=read(r29/'summary.json')
    for seed in SEEDS:
        sc=supp['seeds'][str(seed)]['arms']['candidate']; assert sc['checkpoint_epoch']==EP23[seed] and sc['threshold']==REF23[seed][0] and abs(sc['validation_free_f1']-REF23[seed][1])<=1e-12
        for key,ref_,ep in (('raw',REF29R[seed],EP29R[seed]),('ema',REF29E[seed],EP29E[seed])):
            sc=s29['seeds'][str(seed)]['arms'][key]; assert sc['checkpoint_epoch']==ep and sc['threshold']==ref_[0] and abs(sc['validation_free_f1']-ref_[1])<=1e-12
    a1=a.attempt01.resolve(strict=True); assert a1==root/'E0032/attempt-01'; assert digest(a1/'artifact-manifest.json')==A01_MANIFEST
    m1=read(a1/'artifact-manifest.json'); assert m1['experiment_id']=='E0032' and m1['attempt']=='attempt-01' and m1['status']=='aborted-at-cap-seed-17'; fa1={x['path']:x for x in m1['artifacts']}
    def v1(path): return verify(path,a1,fa1)
    a1summary=read(a1/'summary.json'); v1(a1/'summary.json')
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
    assert sha(AUDIT/'experiments/autoencoder-program/baseline/run.py')=='441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    assert digest(Path(decoder.__file__))==baseline.DECODER_SHA=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.module_digests(a.main_checkout,Path('analysis'))==prov['historical_source_sha256']
    folds,co=baseline.read_pilot(AUDIT/'experiments/minkowski64-pilot'); assert co==cohort
    # the test fold is never prepared or used below; only train and validation are kept
    raw_train_cover,raw_dev_cover=folds['train'],folds['validation']; assert len(raw_train_cover)==384 and len(raw_dev_cover)==64
    # ---------------- labelling precondition (read-only reads of the Julia depot and the generator) ----------------
    depot=sorted(glob.glob(JULIA_DEPOT_GLOB)); assert depot, 'CausalSets.jl source not found in the Julia depot'
    label={'depot_files':{},'generator':str(AUDIT/'experiments/minkowski64-pilot/generate.jl'),'generator_sha256':sha(AUDIT/'experiments/minkowski64-pilot/generate.jl')}
    for f in depot:
        txt=Path(f).read_text()
        ok=('The returned coordinates are always sorted by the time coordinate' in txt and 'searchsortedfirst(atoms, coords, lt = (x, y) -> isless_coord_time(manifold, x, y))' in txt and 'insert!(atoms, j, coords)' in txt and 'atoms = sort(preset_atoms, lt = (x, y) -> isless_coord_time(manifold, x, y))' in txt)
        assert ok,f; label['depot_files'][f]={'sha256':sha(f),'sorted_by_time_confirmed':True}
    gen=Path(label['generator']).read_text(); assert '@assert atoms[source][1] < atoms[destination][1]' in gen and '@assert 1 <= source < destination <= n' in gen and 'CausalSets.generate_sprinkling(manifold, diamond, n; rng=Xoshiro(seed + sample))' in gen
    label['generator_asserts_time_order_on_every_cover']=True; label['all_covers_have_source_below_destination']=bool(all((g.triu(diagonal=1)==g).all() for g in (raw_train_cover,raw_dev_cover))); assert label['all_covers_have_source_below_destination']
    label['confirmed']=True
    # ---------------- dual construction at edge-list level and checks 1-3 ----------------
    tr_edges=edge_lists(raw_train_cover); dv_edges=edge_lists(raw_dev_cover)
    du_edges=[dual_edges(e) for e in tr_edges]
    du_cover=tensor_from_edges(du_edges)
    c1={}
    c1['edge_counts_unchanged']=all(len(x)==len(y) for x,y in zip(tr_edges,du_edges))
    c1['every_source_below_destination']=all(u<v for e in du_edges for u,v in e)
    c1['all_valid_ordered_cover_reductions']=bool(baseline.valid_cover(du_cover).all()); c1['edge_lists_have_no_duplicates']=all(len(set(e))==len(e) for e in du_edges)
    c1['tensor_flip_agrees_with_edge_level_dual']=bool(torch.equal(du_cover,raw_train_cover.flip(-1).flip(-2).transpose(-1,-2)))
    c1['dual_graph_count']=len(du_edges)
    dd=[dual_edges(e) for e in du_edges]
    c2={'double_dual_edge_lists_equal_original':all(x==y for x,y in zip(dd,tr_edges)),'double_dual_tensor_equal_original':bool(torch.equal(tensor_from_edges(dd),raw_train_cover))}
    fp_tr=[fingerprint(e) for e in tr_edges]; fp_dv=[fingerprint(e) for e in dv_edges]; fp_du=[fingerprint(e) for e in du_edges]
    assert fp_tr==[r['ordered_cover_sha256'] for r in cohort['train']] and fp_dv==[r['ordered_cover_sha256'] for r in cohort['validation']]
    set_tr=set(fp_tr); set_dv=set(fp_dv)
    selfdual=[i for i in range(384) if fp_du[i]==fp_tr[i]]
    c3={'self_dual_training_graph_count':len(selfdual),'self_dual_training_indices':selfdual,
        'dual_equals_other_training_fingerprint_count':sum(1 for i in range(384) if fp_du[i]!=fp_tr[i] and fp_du[i] in set_tr),
        'dual_equals_development_fingerprint_count':sum(1 for f in fp_du if f in set_dv),
        'duplicate_dual_fingerprints':len(fp_du)-len(set(fp_du)),'training_development_overlap':len(set_tr&set_dv)}
    dual_ok=all(v for k,v in {**c1,**c2}.items() if isinstance(v,bool)) and c3['dual_equals_other_training_fingerprint_count']==0 and c3['dual_equals_development_fingerprint_count']==0 and c3['duplicate_dual_fingerprints']==0 and c3['training_development_overlap']==0
    baseline.write(out/'dual_checks.json',{'labelling':label,'check1_valid_duals':c1,'check2_double_dual':c2,'check3_no_collisions':c3,'all_passed':dual_ok})
    assert dual_ok,'DUAL CHECKS FAILED '+json.dumps({'c1':c1,'c2':c2,'c3':c3})
    data={'train':prepare(raw_train_cover),'validation':prepare(raw_dev_cover)}; train,dev=data['train'],data['validation']; assert len(train[0])==384 and len(dev[0])==64
    train_d=prepare(du_cover); assert len(train_d[0])==384 and torch.equal(train_d[3],du_cover)
    assert all(x.data_ptr()!=y.data_ptr() for x,y in zip(train,train_d))
    ordered,omitted=e0003.omitted_pairs(*train[-2:]); assert int(omitted.sum())>0
    ordered_d,omitted_d=e0003.omitted_pairs(*train_d[-2:]); assert int(omitted_d.sum())>0
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    assert (e0002.EPOCHS,e0002.BATCH,e0002.LEARNING_RATE,e0002.CLIP)==(60,32,.001,10)
    e0002.EPOCHS=EPOCHS32; assert e0002.EPOCHS==1440 and e0002.EPOCHS*12==TOTAL_UPDATES  # in-memory only; E0002's file is untouched
    trainable=e0002.HEAD+e0002.ENCODER
    candidate_type=e0004.birth_gap_scorer(NonlinearScorer)
    if not (out/'cohort.json').exists(): baseline.write(out/'cohort.json',cohort)
    (out/'README.txt').write_text('E0032 attempt-02 (seed 17 fitted here; seed 7 loaded from sealed attempt-01 and re-scored).\nfit/ema_selected_internal/ (per seed) holds the raw weights at the EMA-selected epoch and the training/validation learning curve, written by e0002.fit; it is not a raw-selected fit output.\nfit/batch_source_log.json records, for each of the 17,280 updates, whether the batch read original (O) or dual (D) tensors.\n')
    ARMS=('E0029_raw','E0029_ema','raw','ema')
    donor=torch.arange(64).roll(1); target=dev[-2]; altered=target[donor]; assert not torch.equal(target,altered)
    summary={'experiment_id':'E0032','attempt':'attempt-02','attempt01_manifest_sha256':A01_MANIFEST,'fit_seeds':list(FIT_SEEDS),'loaded_seeds':list(LOAD_SEEDS),'runner_sha256':runner_sha,'labelling_confirmed':True,'dual_checks_all_passed':True,'self_dual_count':len(selfdual),'seeds':{}}
    G={}; F={}; grid_agrees={}; blocks={}; seed_seconds=[]; deltas={n:[] for n in ('raw_minus_E0029_raw','ema_minus_E0029_raw','ema_minus_raw','ema_minus_E0029_ema','raw_matched_minus_shuffled')}
    perm=np.random.default_rng(PERM_SEED).permutation(64); baseline.write(out/'split.json',{'rng_seed':PERM_SEED,'permutation':perm.tolist(),'half_A':perm[:32].tolist(),'half_B':perm[32:].tolist()})
    cont={'dual_checks_equal_attempt01':read(out/'dual_checks.json')==read(a1/'dual_checks.json') and v1(a1/'dual_checks.json') is not None,
          'split_equal_attempt01':read(out/'split.json')==read(a1/'split.json') and v1(a1/'split.json') is not None,
          'note':'dual_checks.json contains no timing fields, so the whole file is compared'}
    assert cont['dual_checks_equal_attempt01'] and cont['split_equal_attempt01'],cont
    for seed in SEEDS:
        seed_t=time.perf_counter()
        for arm in ARMS: (out/str(seed)/arm).mkdir(parents=True,exist_ok=True)
        config=results/str(seed)/'decoder.yaml'; vb(config); parsed=yaml.load(config.read_text(),Loader=get_loader())['decoder']
        torch.manual_seed(seed); base,latent,_=initialize(parsed,seed,baseline.ATOMS)
        def create(base=base,latent=latent): return ref.install_second_neighbor_residual(ref.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        reference=create(); ck19=torch.load(r19/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); reference.load_state_dict(ck19['model'],strict=True); reference.eval()
        frozen_ref={k:v.detach().clone() for k,v in reference.state_dict().items() if not k.startswith(trainable)}
        assert frozen_ref
        def frozen_equal(st,label_,frozen_ref=frozen_ref):
            nt={k:v for k,v in st.items() if not k.startswith(trainable)}
            assert set(nt)==set(frozen_ref),label_
            assert all(torch.equal(nt[k],frozen_ref[k]) for k in frozen_ref),label_
            return len(frozen_ref)
        frozen_log={}
        ck20=torch.load(r23/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck20['epoch']==EP23[seed]
        control=create(); control.load_state_dict({k:v.clone() for k,v in ck20['model'].items()},strict=True); control.eval()
        ck29r=torch.load(r29/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck29r['epoch']==EP29R[seed]
        ck29e=torch.load(r29/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck29e['epoch']==EP29E[seed]
        ctl29r=create(); ctl29r.load_state_dict({k:v.clone() for k,v in ck29r['model'].items()},strict=True); ctl29r.eval()
        ctl29e=create(); ctl29e.load_state_dict({k:v.clone() for k,v in ck29e['model'].items()},strict=True); ctl29e.eval()
        if seed in LOAD_SEEDS:
            if a.preflight_only: print('seed',seed,'skipped in preflight (loaded from attempt-01)',flush=True); continue
            sdir=a1/str(seed); s1=a1summary['seeds'][str(seed)]; files=sorted(p for p in sdir.rglob('*') if p.is_file()); verified=[v1(p) for p in files]
            rows=read(sdir/'per_graph.json'); assert len(rows)==64 and [r['sample_id'] for r in rows]==[r['sample_id'] for r in cohort['validation']]
            tgt=dev[-2]; rescore={'verified_files':len(files),'arms':{}}
            lmodels={'E0029_raw':ctl29r,'E0029_ema':ctl29e}
            for nm in ('raw','ema'):
                ld=torch.load(sdir/nm/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=create().eval(); mm.load_state_dict(ld['model'],strict=True); lmodels[nm]=mm; frozen_equal(ld['model'],'attempt01_'+nm); assert ld['epoch']==s1['arms'][nm]['checkpoint_epoch']
            Gm7={}
            for arm in ARMS:
                Gm=np.load(sdir/arm/'grid_f1_per_graph_99_thresholds.npy'); assert Gm.shape==(99,64); Gm7[arm]=Gm; G[(seed,arm)]=Gm
                thr=s1['arms'][arm]['threshold']; mm=lmodels[arm]
                with torch.no_grad(): m_=metrics(rollout(mm,mm.residual(encode(mm,dev)),thr).unsqueeze(1),tgt)
                f1=pack(m_)['f1']; pg=m_['f1'][:,0].double().numpy(); stored=np.array([r[arm]['matched']['f1'] for r in rows])
                err=abs(f1-s1['arms'][arm]['validation_free_f1']); pgerr=float(np.abs(pg-stored).max()); griderr=float(np.abs(pg-Gm[round(thr*100)-1]).max())
                assert err<=1e-6 and pgerr<=1e-6 and griderr<=1e-6,(arm,err,pgerr,griderr)
                rescore['arms'][arm]={'threshold':thr,'attempt01_f1':s1['arms'][arm]['validation_free_f1'],'rescored_f1':f1,'abs_error':err,'per_graph_max_abs_error_vs_attempt01_rows':pgerr,'per_graph_max_abs_error_vs_attempt01_grid':griderr,'checkpoint_epoch':s1['arms'][arm]['checkpoint_epoch']}
                if arm in ('raw','ema'): grid_agrees[(seed,arm)]=round(thr*100)==int(np.argmax(Gm.mean(axis=1)))+1
            rescore['all_within_1e-6']=True; baseline.write(out/str(seed)/'rescore_from_attempt01.json',rescore)
            for name,(x,y) in {'raw_minus_E0029_raw':('raw','E0029_raw'),'ema_minus_E0029_raw':('ema','E0029_raw'),'ema_minus_raw':('ema','raw'),'ema_minus_E0029_ema':('ema','E0029_ema')}.items(): deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
            deltas['raw_matched_minus_shuffled'].append([rows[i]['raw']['matched']['f1']-rows[i]['raw']['shuffled']['f1'] for i in range(64)])
            F[seed]={arm:np.array([rows[i][arm]['matched']['f1'] for i in range(64)]) for arm in ARMS}; blocks[seed]=s1['nll_blocks']
            summary['seeds'][str(seed)]={**s1,'source':'sealed attempt-01 (loaded, digest-verified, re-scored without refitting)','rescore_from_attempt01':rescore}
            baseline.write(out/'summary.json',summary); print('seed',seed,'loaded and re-scored',flush=True); continue
        candidate=create(); src={k:v.detach().clone() for k,v in ck20['model'].items()}; candidate.load_state_dict({k:v.clone() for k,v in src.items()},strict=True); candidate.eval()
        flags_init=all(torch.equal(candidate.state_dict()[k],src[k]) for k in src); assert flags_init
        for label_,st in (('E0023_start',ck20['model']),('E0029_raw',ck29r['model']),('E0029_ema',ck29e['model']),('candidate_initial',candidate.state_dict())): frozen_log[label_]=frozen_equal(st,label_)
        cache=cache_likelihood(reference,train,encode(reference,train),32); allcache=cache_likelihood(reference,(*train[:-1],ordered),encode(reference,train),32)
        cache_d=cache_likelihood(reference,train_d,encode(reference,train_d),32); allcache_d=cache_likelihood(reference,(*train_d[:-1],ordered_d),encode(reference,train_d),32)
        def negatives(allc,om):
            neg=[]
            for g,row in enumerate(allc):
                codes,parents,children,logits,targets=row; keep=om[g,parents,children]; assert not targets[keep].any(); neg.append((codes,parents[keep],children[keep],logits[keep],targets[keep]))
            return neg
        neg=negatives(allcache,omitted); neg_d=negatives(allcache_d,omitted_d)
        devbatch=collate(cache_likelihood(reference,dev,encode(reference,dev),32),list(range(64)))
        state={'best':float('inf'),'best_state':None,'best_epoch':None,'rbest':float('inf'),'rbest_state':None,'rbest_epoch':None,'curve':[],'rcurve':[],'raw_hash':[],'epoch0_state':None}
        calls=[0]; sources=[]
        def train_batch(model,indices,_joint):
            epoch=calls[0]//12+1; assert epoch==len(state['curve']),(epoch,len(state['curve']))  # batch-count epoch equals the validation-callback epoch counter
            dual=epoch%2==0; tr,ca,ng=(train_d,cache_d,neg_d) if dual else (train,cache,neg)
            assert tr[0].data_ptr()==(train_d if dual else train)[0].data_ptr() and tr[0].data_ptr()!=(train if dual else train_d)[0].data_ptr()
            assert torch.equal(tr[3][indices],train[3][indices].flip(-1).flip(-2).transpose(-1,-2)) if dual else torch.equal(tr[3][indices],train[3][indices])
            codes=model.encode(*(part[indices] for part in tr[:3])); assert codes.shape==(len(indices),64,16) and codes.dtype==torch.float32 and codes.requires_grad
            ids=indices.tolist(); pos=link_nll(model,(codes,*collate(ca,ids)[1:])); ns=collate(ng,ids); assert not ns[-1].any()
            calls[0]+=1; sources.append('D' if dual else 'O')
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
        for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0023',control,REF23[seed]),('E0029_raw',ctl29r,REF29R[seed]),('E0029_ema',ctl29e,REF29E[seed])):
            pred=rollout(model,model.residual(encode(model,dev)),q); got=pack(metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6; replay[name]={'threshold':q,'f1':got,'abs_error':abs(got-f)}
        tr29=read(r29/f'{seed}/fit/actual_update_trace.json')['batches']; assert len(tr29)==TOTAL_UPDATES
        first_idx=torch.randperm(384,generator=torch.Generator(device='cpu').manual_seed(seed)).split(e0002.BATCH)[0]; first_batch_equal=first_idx.tolist()==tr29[0]; assert first_batch_equal
        assert torch.optim.Adam.__module__=='torch.optim.adam' and e0002.torch is torch
        cv29=read(r29/f'{seed}/fit/ema_validation_curve.json')
        assert len(cv29['validation_nll_by_epoch'])==1441 and len(cv29['raw_validation_nll_by_epoch'])==1441 and len(cv29['raw_state_sha256_by_epoch'])==1441
        pre={'E0023_start_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'E0023_start_checkpoint_sha256':CK23[seed],'E0019_checkpoint_sha256':CK19[seed],'epoch_zero_callback_max_abs_error_vs_E0023_start_state':(v20-original_vec(candidate)).abs().max().item(),'epoch_zero_callback_mean':v20.mean().item(),'saved_E0023_start_scalar':ck20['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':flags['ema0_state'],'ema_epoch_zero_vector_equals_raw_exactly':flags['ema0_vec'],'ema_swap_restores_exactly':flags['swap_restore'],'candidate_initial_state_exact':flags_init,'perturbed_codes_differ':flags['codes_differ'],'perturbed_validation_differs':flags['val_differs'],'state_restored_exactly':flags['restored'],'locked_reference_replay':replay,'frozen_tensor_count_checked':frozen_log,'first_batch_equals_E0029_trace':first_batch_equal,'E0029_raw_epoch':ck29r['epoch'],'E0029_ema_epoch':ck29e['epoch'],'dual_checks_all_passed':True,'self_dual_count':len(selfdual)}
        baseline.write(out/str(seed)/'preflight.json',pre)
        if a.preflight_only: print('seed',seed,'preflight passed',flush=True); continue
        fitdir=out/str(seed)/'fit'; fitdir.mkdir(parents=True,exist_ok=True)
        internal=fitdir/'ema_selected_internal'; internal.mkdir(parents=True,exist_ok=True)
        ema=EMA(candidate,names)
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
        lrlog=LRLog()
        t=time.perf_counter()
        with lrlog: result,trace=e0002.fit(candidate,'joint',seed,train_ema,val_ema,internal,{k:v.detach().clone() for k,v in candidate.state_dict().items()})
        fit_seconds=time.perf_counter()-t
        assert result['optimizer_steps']==TOTAL_UPDATES and ema.updates==TOTAL_UPDATES and len(state['curve'])==1441 and len(state['rcurve'])==1441 and calls[0]==TOTAL_UPDATES==len(sources)
        assert lrlog.types=={torch.optim.Adam} and lrlog.groups=={1} and len(lrlog.lrs)==TOTAL_UPDATES and all(x==[LR0] for x in lrlog.lrs)
        baseline.write(fitdir/'per_update_learning_rates.json',{'optimizer':'torch.optim.Adam (unmodified, no schedule)','count':len(lrlog.lrs),'all_equal_1e-3':True,'lrs':[x[0] for x in lrlog.lrs]})
        baseline.write(fitdir/'batch_source_log.json',{'updates':TOTAL_UPDATES,'legend':'O=original training tensors (odd epochs), D=dual tensors (even epochs); 12 updates per epoch, epoch = floor(update_index/12)+1','sources_by_update':''.join(sources)})
        rawdir=out/str(seed)/'raw'; emadir=out/str(seed)/'ema'
        torch.save({'model':state['rbest_state'],'epoch':state['rbest_epoch'],'validation_nll':state['rbest']},rawdir/'checkpoint.pt')
        torch.save({'model':state['best_state'],'epoch':state['best_epoch'],'validation_nll':state['best']},emadir/'checkpoint.pt')
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'validation_nll_by_epoch':state['curve'],'selected_epoch':state['best_epoch'],'selected_validation_nll':state['best'],'raw_validation_nll_by_epoch':state['rcurve'],'raw_selected_epoch':state['rbest_epoch'],'raw_selected_validation_nll':state['rbest'],'raw_state_sha256_by_epoch':state['raw_hash']})
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':TOTAL_UPDATES,'batches':trace})
        rc=state['rcurve']; assert state['rbest_epoch']==min(range(1441),key=lambda i:(rc[i],i)) and state['best_epoch']==min(range(1441),key=lambda i:(state['curve'][i],i))
        def seq_equal(x,y): return len(x)==len(y) and x==y
        def st_equal(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
        h32,h29=state['raw_hash'],cv29['raw_state_sha256_by_epoch']
        expected=''.join('D' if (i//12+1)%2==0 else 'O' for i in range(TOTAL_UPDATES))
        ident={'check4_trace_17280_equals_E0029':seq_equal(trace,tr29) and len(trace)==TOTAL_UPDATES,
               'E0029_trace_file_digest_verified':True,
               'check5_raw_state_hashes_epochs_0_1_equal_E0029':h32[0]==h29[0] and h32[1]==h29[1],
               'check5_raw_state_hash_epoch_2_differs_from_E0029':h32[2]!=h29[2],
               'raw_dev_nll_epochs_0_1_equal_E0029':rc[0]==cv29['raw_validation_nll_by_epoch'][0] and rc[1]==cv29['raw_validation_nll_by_epoch'][1],
               'epoch0_raw_state_equals_E0023_start':st_equal(state['epoch0_state'],src),
               'check6_lr_constant_1e-3_all_updates':all(x==[LR0] for x in lrlog.lrs) and lrlog.types=={torch.optim.Adam} and lrlog.groups=={1},'optimizer_updates':len(lrlog.lrs),
               'check7_even_epochs_dual_odd_epochs_original_per_batch_log':''.join(sources)==expected and sources.count('D')==TOTAL_UPDATES//2,
               'batch_count_epoch_equals_validation_callback_counter':True}
        import csv as _csv
        p1=a1/str(seed)/'fit/ema_selected_internal/learning_curve.csv'; v1(p1); r1=list(_csv.reader(open(p1))); r2=list(_csv.reader(open(internal/'learning_curve.csv')))
        cont_s={**cont,'partial_curve_rows_attempt01':len(r1)-1,'partial_curve_rows_all_equal_attempt02':len(r1)>1 and r1==r2[:len(r1)],'attempt02_curve_rows':len(r2)-1,
                'trace_equals_E0029':ident['check4_trace_17280_equals_E0029'],'epoch01_hashes_equal_E0029':ident['check5_raw_state_hashes_epochs_0_1_equal_E0029'],'epoch2_hash_differs_from_E0029':ident['check5_raw_state_hash_epoch_2_differs_from_E0029'],
                'preflight_json_equal_attempt01':read(out/str(seed)/'preflight.json')==read(a1/str(seed)/'preflight.json')}
        cont_s['all_passed']=all(v for k,v in cont_s.items() if isinstance(v,bool) and k!='preflight_json_equal_attempt01')
        baseline.write(fitdir/'continuity_with_attempt01.json',cont_s); ident['continuity_with_attempt01']=cont_s
        ident['all_passed']=all(v for k,v in ident.items() if k not in ('optimizer_updates','continuity_with_attempt01')) and len(lrlog.lrs)==TOTAL_UPDATES and cont_s['all_passed']
        baseline.write(fitdir/'identity_with_E0029.json',ident)
        diag={}
        for nm,pth in (('raw',rawdir),('ema',emadir)):
            ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=create().eval(); mm.load_state_dict(ld['model'],strict=True)
            frozen_log[nm+'_selected']=frozen_equal(ld['model'],nm+'_selected')
            vv=validation(mm,True); ov=original_vec(mm); torch.testing.assert_close(vv,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(vv.mean(),torch.tensor(ld['validation_nll']),rtol=1.3e-6,atol=1e-5)
            diag[nm]={'epoch':ld['epoch'],'vector_max_abs_error':(vv-ov).abs().max().item(),'callback_mean':vv.mean().item(),'checkpoint_scalar':ld['validation_nll'],'checkpoint_sha256':sha(pth/'checkpoint.pt')}
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'selected_diagnostics':diag,'fit_seconds':fit_seconds,'optimizer_steps':TOTAL_UPDATES,'ema_selected_epoch':state['best_epoch'],'raw_selected_epoch':state['rbest_epoch'],'frozen_tensor_checks':frozen_log})
        if not ident['all_passed']: raise SystemExit('E0032 IDENTITY CHECKS FAILED '+json.dumps(ident))
        # --- NLL block medians (training NLL per update-mean from e0002's curve; E0029's from its archived curve) ---
        import csv
        def train_curve(p):
            rows=list(csv.reader(open(p)))[1:]; assert len(rows)==1441; return [float(x[1]) for x in rows[1:]]  # epochs 1..1440
        tc32=train_curve(internal/'learning_curve.csv'); tc29=train_curve(r29/f'{seed}/fit/raw_fit/learning_curve.csv')
        def med(c,a_,b_,off): return float(np.median(c[a_-off:b_-off+1]))
        blocks[seed]={f'{a_}-{b_}':{'train_nll_E0032':med(tc32,a_,b_,1),'train_nll_E0029':med(tc29,a_,b_,1),'dev_raw_nll_E0032':med(rc,a_,b_,0),'dev_raw_nll_E0029':med(cv29['raw_validation_nll_by_epoch'],a_,b_,0),'dev_ema_nll_E0032':med(state['curve'],a_,b_,0),'dev_ema_nll_E0029':med(cv29['validation_nll_by_epoch'],a_,b_,0)} for a_,b_ in BLOCKS}
        blocks[seed]['note']='epochs inclusive; training NLL is the mean per-graph training loss during the updates of the epoch (E0032 even epochs are computed on duals); development NLL is on the original 64 development graphs'
        # --- scoring ---
        models={'E0029_raw':ctl29r,'E0029_ema':ctl29e}; loaded={}
        for nm,pth in (('raw',rawdir),('ema',emadir)):
            ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=create().eval(); mm.load_state_dict(ld['model'],strict=True); models[nm]=mm; loaded[nm]=ld
        models={k:models[k] for k in ARMS}
        epochs={'E0029_raw':ck29r['epoch'],'E0029_ema':ck29e['epoch'],'raw':loaded['raw']['epoch'],'ema':loaded['ema']['epoch']}
        scalars={'E0029_raw':ck29r['validation_nll'],'E0029_ema':ck29e['validation_nll'],'raw':loaded['raw']['validation_nll'],'ema':loaded['ema']['validation_nll']}
        locked={'E0029_raw':REF29R[seed],'E0029_ema':REF29E[seed]}
        rows=[{'sample_id':r['sample_id'],'donor_id':cohort['validation'][(i-1)%64]['sample_id']} for i,r in enumerate(cohort['validation'])]; summaries={}
        for arm,model in models.items():
            d=out/str(seed)/arm; codes=encode(model,dev); assert codes.shape==(64,64,16) and codes.dtype==torch.float32
            frozen_equal(model.state_dict(),arm+'_scored')
            val=validation(model,True); ov=original_vec(model); torch.testing.assert_close(val,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(val.mean(),torch.tensor(scalars[arm]),rtol=1.3e-6,atol=1e-5)
            baseline.write(d/'selected-validation-callback.json',{'callback_vector_shape':list(val.shape),'vector_max_abs_error':(val-ov).abs().max().item(),'callback_mean':val.mean().item(),'saved_checkpoint_scalar':scalars[arm],'rtol':1.3e-6,'atol':1e-5,'passed':True})
            # full 99-threshold per-graph F1 grid for every scored state
            Gm=np.empty((99,64))
            with torch.no_grad():
                residual0=model.residual(encode(model,dev))
                for pc in range(1,100): Gm[pc-1]=metrics(rollout(model,residual0,pc/100).unsqueeze(1),target)['f1'][:,0].double().numpy()
            np.save(d/'grid_f1_per_graph_99_thresholds.npy',Gm); G[(seed,arm)]=Gm
            if arm in locked: selected={'threshold':locked[arm][0],'validation_free_f1':locked[arm][1]}
            else:
                (d/'calibration').mkdir(exist_ok=True); selected=select_threshold(model,codes,target,d/'calibration')
                kg=int(np.argmax(Gm.mean(axis=1))); assert abs(Gm[round(selected['threshold']*100)-1].mean()-selected['validation_free_f1'])<=1e-12,(arm,seed,selected,kg); grid_agrees[(seed,arm)]=round(selected['threshold']*100)==kg+1
            info={'checkpoint_epoch':epochs[arm],**selected,'conditions':{}}
            for cond,cc in (('matched',codes),('shuffled',codes[donor])):
                residual=model.residual(cc); pred=rollout(model,residual,selected['threshold']); m=metrics(pred.unsqueeze(1),target); valid=baseline.valid_cover(pred); assert valid.all()
                torch.save(pred,d/f'{cond}_cover.pt')
                assert torch.equal(pred,rollout(model,model.residual(cc),selected['threshold']))
                # altered-target rescoring: the same saved cover scored against altered targets; prediction identical, F1 must change
                regenerated=rollout(model,model.residual(cc),selected['threshold']); m_alt=metrics(pred.unsqueeze(1),altered)
                assert torch.equal(pred,regenerated) and not torch.equal(m['f1'],m_alt['f1'])
                if cond=='matched':
                    assert abs(pack(m)['f1']-selected['validation_free_f1'])<=1e-6
                    assert np.array_equal(m['f1'][:,0].double().numpy(),Gm[round(selected['threshold']*100)-1])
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
        for name,(x,y) in {'raw_minus_E0029_raw':('raw','E0029_raw'),'ema_minus_E0029_raw':('ema','E0029_raw'),'ema_minus_raw':('ema','raw'),'ema_minus_E0029_ema':('ema','E0029_ema')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['raw_matched_minus_shuffled'].append([rows[i]['raw']['matched']['f1']-rows[i]['raw']['shuffled']['f1'] for i in range(64)])
        F[seed]={arm:np.array([rows[i][arm]['matched']['f1'] for i in range(64)]) for arm in ARMS}
        baseline.write(out/str(seed)/'per_graph.json',rows)
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates':TOTAL_UPDATES,'raw_selected_epoch':loaded['raw']['epoch'],'ema_selected_epoch':loaded['ema']['epoch'],'raw_curve_argmin_epoch':state['rbest_epoch'],'ema_curve_argmin_epoch':state['best_epoch'],'fit_seconds':fit_seconds,'identity_with_E0029':ident,'frozen_tensor_checks':frozen_log,'nll_blocks':blocks[seed],'raw_dev_nll_min':state['rbest'],'raw_dev_nll_at_1440':rc[1440],'ema_dev_nll_min':state['best']}
        baseline.write(out/'summary.json',summary)
        seed_seconds.append(time.perf_counter()-seed_t)
    if a.preflight_only: return
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['raw_minus_E0029_raw']
    # descriptive threshold-only cross-fitted (E0030's preregistered split) and leave-one-out versions of the primary contrast
    desc={'split_rng_seed':PERM_SEED,'note':'threshold-only; descriptive, never a decision input; computed from the 99-threshold per-graph grids of the fixed selected states'}
    for kind,fn in (('cross_fitted',lambda g: crossfit(g,perm)[0]),('leave_one_out',lambda g: loo(g)[0])):
        per={arm:{s:fn(G[(s,arm)]) for s in SEEDS} for arm in ('raw','E0029_raw','ema')}
        desc[kind]={'raw_candidate_mean_f1':float(np.mean([per['raw'][s].mean() for s in SEEDS])),'E0029_raw_mean_f1':float(np.mean([per['E0029_raw'][s].mean() for s in SEEDS])),'primary_contrast_raw_minus_E0029_raw':baseline.bootstrap([per['raw'][s]-per['E0029_raw'][s] for s in SEEDS]),'ema_minus_E0029_raw':baseline.bootstrap([per['ema'][s]-per['E0029_raw'][s] for s in SEEDS])}
    summary['descriptive_selection_corrected']=desc
    summary['nll_blocks_by_seed']={str(s):blocks[s] for s in SEEDS}
    summary['grid_argmax_threshold_agrees_with_calibration']={f'{k[0]}/{k[1]}':v for k,v in grid_agrees.items()}
    summary['all_checks_passed']=all(summary['seeds'][str(s)]['identity_with_E0029']['all_passed'] for s in SEEDS) and all(summary['seeds'][str(s)]['rescore_from_attempt01']['all_within_1e-6'] for s in LOAD_SEEDS) and summary['dual_checks_all_passed'] and summary['labelling_confirmed']
    summary['qualifies']=bool(summary['all_checks_passed'] and q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0)
    summary['total_seconds']=elapsed(); baseline.write(out/'summary.json',summary)
    print('done',round(elapsed(),1),flush=True)

if __name__=='__main__': main()
