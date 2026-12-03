"""Run the frozen C0001 fresh confirmation; no fitting or threshold selection."""
import hashlib, json, os, secrets, struct, subprocess, sys, time
from pathlib import Path

AUDIT=Path(__file__).resolve().parents[3]
MAIN=Path('/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav')
ZOO=Path('/Users/fabianwagner/Desktop/git_projects/Causal sets/CausalSetZoology')
ROOT=Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
ATT=ROOT/'C0001/attempt-01'
PYTHON=MAIN/'.venv/bin/python'
JULIA=Path('/Users/fabianwagner/.juliaup/bin/julia')
BASE=ROOT/'B0000/attempt-01'; INC=ROOT/'E0019/attempt-01'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def archive_and_draw():
    # Freeze all source bytes and exact launch metadata before asking the OS for entropy.
    files={
      'runner':AUDIT/'experiments/autoencoder-program/confirmation/run_confirmation.py',
      'launcher':AUDIT/'experiments/autoencoder-program/confirmation/launch.sh',
      'generator':AUDIT/'experiments/minkowski64-pilot/generate.jl',
      'baseline_runner':AUDIT/'experiments/autoencoder-program/baseline/run.py',
      'incumbent_constructor':AUDIT/'experiments/autoencoder-program/experiments/E0019/run_experiment.py',
      'decoder':AUDIT/'QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py',
      'zoology_manifest':ZOO/'Manifest.toml',
      'zoology_module':ZOO/'src/CausalSetZoology.jl',
      'zoology_generator':ZOO/'src/data_generation/SparseLinksCauset.jl',
      'freeze':AUDIT/'experiments/autoencoder-program/confirmation/freeze.md',
    }
    archive=ATT/'source-snapshot'; archive.mkdir(exist_ok=True)
    source_hashes={}
    for k,p in files.items():
        b=p.read_bytes(); (archive/(k+p.suffix)).write_bytes(b); source_hashes[k]=hashlib.sha256(b).hexdigest()
    assert source_hashes['generator']=='473b79a628389447e0a2f08e96fe767ba85db21d494b6895554dd545d7196a75'
    assert source_hashes['incumbent_constructor']=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    assert source_hashes['decoder']=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert source_hashes['zoology_manifest']=='79d241589dcab5c79e76f24d52ea2e874dfac6461afcef5808c26ca55e305c3e'
    assert source_hashes['zoology_module']=='21f16e7bb965b4d20e32b0d71427448dd72348cba40506e980dffc6204a77e89'
    assert source_hashes['zoology_generator']=='86e7e96ae25e1ad3485bee9873667397ced1af4cdb91f3a6bc567320adcedf62'
    source_state={'freeze_commit':'c7e13a0a92d935b0429b87d68e4310af6eff42ad','origin_commit':'c7e13a0a92d935b0429b87d68e4310af6eff42ad','sources':source_hashes}
    dump(ATT/'source-snapshot.json',source_state)
    base_seed=secrets.randbelow(1999000001)+1000000
    dump(ATT/'seed.json',{'base_seed':base_seed,'rng':'Python secrets.randbelow(1999000001)+1000000 (OS entropy)','drawn_before_generation':True,'freeze_commit':source_state['freeze_commit']})
    return base_seed

def generate(seed):
    data=ATT/'fresh-cohort.bin'; log=ATT/'julia.log'
    depot=ATT/'julia-depot'; depot.mkdir(exist_ok=True)
    env=os.environ.copy(); env.update({'JULIA_DEPOT_PATH':str(depot)+':/Users/fabianwagner/.julia','JULIA_NUM_THREADS':'1','TMPDIR':str(ATT/'tmp')})
    Path(env['TMPDIR']).mkdir(exist_ok=True)
    cmd=[str(JULIA),'--startup-file=no','--compiled-modules=existing','--pkgimages=existing',f'--project={ZOO}',str(AUDIT/'experiments/minkowski64-pilot/generate.jl'),str(data),'256','64',str(seed)]
    dump(ATT/'launch.json',{'command':cmd,'working_directory':str(AUDIT),'environment':{k:env[k] for k in ('JULIA_DEPOT_PATH','JULIA_NUM_THREADS','TMPDIR')},'version_command':[str(JULIA),'--version'],'packages':'existing only; no update'})
    with log.open('wb') as f: subprocess.run(cmd,cwd=AUDIT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1400)
    return data

def main():
    started=time.monotonic(); seed=archive_and_draw(); data=generate(seed)
    # Import the frozen historical evaluation and constructor, without opening any pilot data.
    hist=MAIN/'analysis/atom_tables/autoencoder'; sys.path.insert(0,str(hist))
    e19path=AUDIT/'experiments/autoencoder-program/experiments/E0019/run_experiment.py'
    import importlib.util
    spec=importlib.util.spec_from_file_location('frozen_e19',e19path); e19=importlib.util.module_from_spec(spec); spec.loader.exec_module(e19)
    e4=e19.load_e0004(); e3=e4.load_e0003(); e2=e3.load_e0002()
    from evaluate_decoding import metrics,pack,rollout
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder,get_loader,initialize,prepare
    import yaml, torch, numpy as np
    decmod=__import__('QuantumGrav.models.autoregressive_decoder',fromlist=['x'])
    assert sha(decmod.__file__)=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert sha(BASE/'artifact-manifest.json')=='542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
    assert sha(INC/'artifact-manifest.json')=='0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4'
    expected={('B0000',7):('results/7/mlp_residual/checkpoint.pt','a237244e34761f6c4e958fed4818fc3ec6c5f6ac0b3c48d0b6de28cb76451fc5',.44),('B0000',17):('results/17/mlp_residual/checkpoint.pt','336a1dd6007301beb612d12d618b995cac7a54303087695db59de0d05213a546',.50),('E0019',7):('7/candidate/checkpoint.pt','a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c',.60),('E0019',17):('17/candidate/checkpoint.pt','50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416',.57)}
    bmanifest=json.loads((BASE/'artifact-manifest.json').read_text()); bfiles={x['path']:x for x in bmanifest['artifacts']}
    for (arm,s),(rel,h,t) in expected.items():
        path=(BASE if arm=='B0000' else INC)/rel; assert sha(path)==h
        if arm=='B0000': assert bfiles[rel]['sha256']==h and path.stat().st_size==bfiles[rel]['size_bytes']
    cohort=json.loads((BASE/'results/cohort.json').read_text()); known_groups={x['source_group'] for v in cohort.values() for x in v}; known_fp={x['ordered_cover_sha256'] for v in cohort.values() for x in v}
    raw=data.read_bytes(); count,n,header_seed=struct.unpack_from('<iii',raw,0); assert (count,n,header_seed)==(256,64,seed)
    pos=12; covers=[]; ids=[]; groups=[]; fps=[]; packed=[]
    for i in range(count):
        m,=struct.unpack_from('<i',raw,pos); pos+=4; payload=raw[pos:pos+8*m]; assert len(payload)==8*m; pos+=8*m
        edges=sorted(struct.iter_unpack('<ii',payload)); assert len(edges)==m and len(set(edges))==m and all(0<=u<v<64 for u,v in edges)
        c=torch.zeros(64,64,dtype=torch.bool)
        fp=hashlib.sha256(b'64:')
        for u,v in edges: c[u,v]=True; fp.update(f'{u},{v};'.encode())
        covers.append(c); ids.append(f'C0001#{i+1:03d}'); groups.append(seed+i+1); fps.append(fp.hexdigest()); packed.append(hashlib.sha256(payload).hexdigest())
    assert pos==len(raw) and len(set(groups))==256 and len(set(fps))==256
    assert not(set(groups)&known_groups) and not(set(fps)&known_fp)
    target=torch.stack(covers); assert e2.load_baseline().valid_cover(target).all()
    with (ATT/'fresh-cohort.bin').open('rb') as f: os.fsync(f.fileno())
    dump(ATT/'cohort.json',{'graph_ids':ids,'source_groups':groups,'ordered_cover_fingerprints':fps,'packed_edge_payload_sha256':packed,'atom_count':64,'count':256,'generation_order':'indices 1..256; Xoshiro(base_seed+index)','overlap_check':'disjoint against signed B0000 train+development source_group and exact ordered-cover fingerprints; no isomorphism search','pilot_test_access':'none'})
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    prepared=prepare(target); codes=[]; results={}; pergraph=[{'graph_id':ids[i],'source_group':groups[i]} for i in range(256)]; seed_diffs=[]
    yaml_root=BASE/'results'
    for s in (7,17):
        cfg=yaml.load((yaml_root/str(s)/'decoder.yaml').read_text(),Loader=get_loader())['decoder']; base,latent,_=initialize(cfg,s,64)
        bmodel=AtomAutoencoder(base,latent,48,birth_only=False); ec=e19.install_second_neighbor_residual(e19.install_neighbor_residual(e19.candidate_type(AtomAutoencoder(base,latent,48,birth_only=False)))) if hasattr(e19,'candidate_type') else None
        # E0019's frozen class stack: birth-gap scorer plus two sequential residual neighbor passes.
        candidate_type=e4.birth_gap_scorer(NonlinearScorer)
        emodel=e19.install_second_neighbor_residual(e19.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        bp=BASE/expected[('B0000',s)][0]; ep=INC/expected[('E0019',s)][0]
        bmodel.load_state_dict(torch.load(bp,weights_only=True,map_location='cpu')['model'],strict=True)
        emodel.load_state_dict(torch.load(ep,weights_only=True,map_location='cpu')['model'],strict=True)
        for name,model,arm in (('B0000',bmodel,'B0000'),('E0019',emodel,'E0019')):
            model.eval().requires_grad_(False); z=model.encode(*prepared[:3]); assert z.shape==(256,64,16) and z.dtype==torch.float32 and torch.isfinite(z).all()
            threshold=expected[(arm,s)][2]; pred=rollout(model,model.residual(z),threshold); assert e2.load_baseline().valid_cover(pred).all()
            score=metrics(pred.unsqueeze(1),target)
            results.setdefault(arm,{})[str(s)]={'threshold':threshold,'mean_f1':pack(score)['f1'],'precision':pack(score)['precision'],'recall':pack(score)['recall'],'exact_ordered_matches':int(score['exact'].sum()),'valid_covers':int(e2.load_baseline().valid_cover(pred).sum()),'per_graph_f1':score['f1'][:,0].double().tolist(),'per_graph_precision':score['precision'][:,0].double().tolist(),'per_graph_recall':score['recall'][:,0].double().tolist(),'per_graph_exact':score['exact'][:,0].tolist(),'generated_cover_sha256':hashlib.sha256(pred.numpy().tobytes()).hexdigest()}
            if arm=='E0019': pergraph=[{**row,'E0019_seed'+str(s):float(score['f1'][i,0])} for i,row in enumerate(pergraph)]
    for s in (7,17): seed_diffs.append(np.array(results['E0019'][str(s)]['per_graph_f1'])-np.array(results['B0000'][str(s)]['per_graph_f1']))
    paired=np.mean(seed_diffs,axis=0); rng=np.random.default_rng(20261202); ix=rng.integers(256,size=(10000,256)); interval=np.percentile(paired[ix].mean(axis=1),[2.5,97.5]).tolist()
    summary={'experiment_id':'C0001','cohort_seed':seed,'bootstrap_seed':20261202,'bootstrap_resamples':10000,'paired_unit':'256 independent source groups','arms':results,'paired_E0019_minus_B0000':{'seed_deltas':{str(s):float(d.mean()) for s,d in zip((7,17),seed_diffs)},'mean_delta':float(paired.mean()),'interval_95':interval,'lower_endpoint_exceeds_zero':interval[0]>0},'checks':{'all_256_ordered_covers_valid':True,'all_source_groups_unique':True,'all_ordered_fingerprints_unique':True,'disjoint_signed_B0000_train_development_groups_and_fingerprints':True,'strict_thresholds':True,'no_fit_or_calibration':True,'inference_counts':{'B0000':2,'E0019':2},'all_models_matched_same_ordered_cohort':True},'elapsed_seconds':time.monotonic()-started}
    dump(ATT/'summary.json',summary); dump(ATT/'per_graph.json',pergraph)
    print(json.dumps({k:v for k,v in summary.items() if k!='arms'},indent=2))

if __name__=='__main__': main()
