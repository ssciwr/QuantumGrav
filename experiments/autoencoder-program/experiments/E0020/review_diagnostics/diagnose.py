"""Correct only E0020's donor labels, shuffled singleton NLLs, and control epochs."""
import argparse, csv, hashlib, importlib.metadata, importlib.util, json, platform, sys
from copy import deepcopy
from pathlib import Path
import torch, yaml

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[4]
RUNNER=AUDIT/'experiments/autoencoder-program/experiments/E0020/run_experiment.py'
RUNNER_SHA='997f8803899bf3d8e8319990f60a3e88925fd7ac60d047e5a1c1d2df4a6d0e00'
E0019_RUNNER=AUDIT/'experiments/autoencoder-program/experiments/E0019/run_experiment.py'
E0019_RUNNER_SHA='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
E0019_MANIFEST_SHA='0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4'
E0020_MANIFEST_SHA='98dcecc455d22f4728d3ac9439a9711cb12a24ed65a7a75b4cd822ac25c698ae'
B0000_MANIFEST_SHA='542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
DECODER_SHA='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
def verify_manifest(root,expected_sha,experiment):
    p=root/'artifact-manifest.json'; assert sha(p)==expected_sha
    m=read(p); assert m['experiment_id']==experiment
    return p,m,{x['path']:x for x in m['artifacts']}
def verify_file(root,files,rel):
    p=root/rel; x=files[str(rel)]; assert p.stat().st_size==x['size_bytes'] and sha(p)==x['sha256']; return p
def tree_digest(root):
    entries=[]
    for p in sorted(x for x in root.rglob('*') if x.is_file()):
        b=p.read_bytes(); entries.append({'path':str(p.relative_to(root)),'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
    raw=json.dumps(entries,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest(),entries

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); a=ap.parse_args()
    archive=a.archive_root.resolve(strict=True); out=a.output.resolve(strict=True); e20=archive/'E0020/attempt-01'; e19=archive/'E0019/attempt-01'; b0=archive/'B0000/attempt-01'
    attempt01_tree_before,attempt01_files_before=tree_digest(e20)
    assert sha(RUNNER)==RUNNER_SHA and sha(E0019_RUNNER)==E0019_RUNNER_SHA
    e20mp,e20m,e20files=verify_manifest(e20,E0020_MANIFEST_SHA,'E0020')
    e19mp,e19m,e19files=verify_manifest(e19,E0019_MANIFEST_SHA,'E0019')
    b0mp,b0m,b0files=verify_manifest(b0,B0000_MANIFEST_SHA,'B0000')
    for rel in ('cohort.json','summary.json','7/per_graph.json','17/per_graph.json','7/control/checkpoint.pt','7/control/learning_curve.csv','17/control/checkpoint.pt','17/control/learning_curve.csv','7/candidate/checkpoint.pt','17/candidate/checkpoint.pt','7/candidate/learning_curve.csv','17/candidate/learning_curve.csv'):
        verify_file(e20,e20files,Path(rel))
    for rel in ('7/candidate/checkpoint.pt','17/candidate/checkpoint.pt'):
        verify_file(e19,e19files,Path(rel))
    for rel in ('results/cohort.json','results/manifest.json','results/7/decoder.yaml','results/17/decoder.yaml'):
        verify_file(b0,b0files,Path(rel))

    historical=a.main_checkout/'analysis/atom_tables/autoencoder'; sys.path.insert(0,str(historical))
    from evaluate_decoding import metrics,pack,rollout
    from test_parent_scorer import NonlinearScorer,cache_likelihood,collate,link_nll,select_threshold
    from train import AtomAutoencoder,get_loader,initialize,prepare
    import QuantumGrav.models.autoregressive_decoder as decoder
    assert sha(Path(decoder.__file__))==DECODER_SHA
    ref=load_module(E0019_RUNNER,'e0019_locked_constructor')
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002(); baseline=e0003.load_baseline()
    b0_provenance=read(b0/'results/manifest.json')
    historical_source=baseline.module_digests(a.main_checkout,Path('analysis'))
    assert historical_source==b0_provenance['historical_source_sha256']
    folds,cohort=baseline.read_pilot(AUDIT/'experiments/minkowski64-pilot')
    assert cohort==read(e20/'cohort.json')==read(b0/'results/cohort.json')
    data={name:prepare(cover) for name,cover in folds.items()}; dev=data['validation']; assert len(data['train'][0])==384 and len(dev[0])==64
    summary=read(e20/'summary.json'); originals={s:read(e20/s/'per_graph.json') for s in ('7','17')}
    corrected={}; diagnostics={}; expected_epochs={'7':49,'17':56}
    candidate_type=e0004.birth_gap_scorer(NonlinearScorer)
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    for seed in ('7','17'):
        seed_i=int(seed); curve_epochs={}
        checkpoint_epochs={}
        for arm in ('control','candidate'):
            path=e20/seed/arm/'learning_curve.csv'
            with path.open(newline='') as f: curve=list(csv.DictReader(f))
            best=min(float(row['mean_validation_nll']) for row in curve)
            curve_epochs[arm]=next(int(row['epoch']) for row in curve if float(row['mean_validation_nll'])==best)
            checkpoint=torch.load(e20/seed/arm/'checkpoint.pt',weights_only=True,map_location='cpu')
            checkpoint_epochs[arm]=int(checkpoint['epoch'])
            assert checkpoint_epochs[arm]==curve_epochs[arm]
            torch.testing.assert_close(torch.tensor(float(checkpoint['validation_nll'])),torch.tensor(best),rtol=1.3e-6,atol=1e-5)
        assert curve_epochs['control']==expected_epochs[seed]

        config_path=verify_file(b0,b0files,Path(f'results/{seed}/decoder.yaml'))
        parsed=yaml.load(config_path.read_text(),Loader=get_loader())['decoder']
        torch.manual_seed(seed_i); base,latent,_=initialize(parsed,seed_i,baseline.ATOMS)
        def create():
            return ref.install_second_neighbor_residual(ref.install_neighbor_residual(candidate_type(AtomAutoencoder(base,latent,48,birth_only=False))))
        models={}
        ckpaths={'E0019':e19/seed/'candidate/checkpoint.pt','control':e20/seed/'control/checkpoint.pt','candidate':e20/seed/'candidate/checkpoint.pt'}
        for arm,path in ckpaths.items():
            state=torch.load(path,weights_only=True,map_location='cpu')
            model=create().eval(); model.load_state_dict(state['model'],strict=True); model.requires_grad_(False)
            models[arm]=model
        codes={arm:e0003.encode(model,dev) for arm,model in models.items()}
        assert all(x.shape==(64,64,16) and x.dtype==torch.float32 for x in codes.values())
        rows=deepcopy(originals[seed]); assert len(rows)==len(cohort['validation'])==64
        expected_donors=[cohort['validation'][(i-1)%64]['sample_id'] for i in range(64)]
        assert [x['sample_id'] for x in rows]==[x['sample_id'] for x in cohort['validation']]
        recipient_target,recipient_eligible=dev[-2],dev[-1]
        per_arm={}; matched_max={}; shuffled_max={}
        for arm,model in models.items():
            matched=[]; shuffled=[]; max_m=0.; max_s=0.
            for i in range(64):
                one_target=recipient_target[i:i+1]; one_eligible=recipient_eligible[i:i+1]
                matched_code=codes[arm][i:i+1]
                donor_code=codes[arm][(i-1)%64:(i-1)%64+1] if i>0 else codes[arm][63:64]
                matched_nll=model.nll(model.residual(matched_code),one_target,one_eligible)[0]
                shuffled_nll=model.nll(model.residual(donor_code),one_target,one_eligible)[0]
                saved=torch.tensor(rows[i][arm]['matched']['eligible_teacher_forced_link_nll'],dtype=torch.float32)
                torch.testing.assert_close(matched_nll,saved,rtol=1.3e-6,atol=1e-5)
                max_m=max(max_m,abs(float(matched_nll-saved)))
                matched.append(float(matched_nll)); shuffled.append(float(shuffled_nll))
                rows[i]['donor_id']=expected_donors[i]
                rows[i][arm]['shuffled']['eligible_teacher_forced_link_nll']=float(shuffled_nll)
            per_arm[arm]={'matched_mean':sum(matched)/64,'matched_sum':sum(matched),'shuffled_mean':sum(shuffled)/64,'shuffled_sum':sum(shuffled)}
            matched_max[arm]=max_m
            old=[x[arm]['shuffled']['eligible_teacher_forced_link_nll'] for x in originals[seed]]
            shuffled_max[arm]=max(abs(old[i]-shuffled[i]) for i in range(64))

        # Assert every row differs from attempt-01 only in donor_id and shuffled singleton NLLs.
        changes={'donor_id':0,'shuffled_eligible_teacher_forced_link_nll':{arm:0 for arm in models}}
        changed_nll_values={'shuffled_eligible_teacher_forced_link_nll':{arm:0 for arm in models}}
        for i,(before,after) in enumerate(zip(originals[seed],rows,strict=True)):
            assert before['sample_id']==after['sample_id'] and after['donor_id']==expected_donors[i]
            if before['donor_id']!=after['donor_id']: changes['donor_id']+=1
            for key in before:
                if key in ('donor_id',): continue
                if key in models:
                    assert before[key]['matched']==after[key]['matched']
                    for cond in ('shuffled',):
                        for field in before[key][cond]:
                            if field=='eligible_teacher_forced_link_nll':
                                changes['shuffled_eligible_teacher_forced_link_nll'][key]+=1
                                if before[key][cond][field]!=after[key][cond][field]: changed_nll_values['shuffled_eligible_teacher_forced_link_nll'][key]+=1
                            else: assert before[key][cond][field]==after[key][cond][field],(seed,i,key,cond,field)
                else: assert before[key]==after[key],(seed,i,key)
        assert changes['donor_id']==64 and all(n==64 for n in changes['shuffled_eligible_teacher_forced_link_nll'].values())
        corrected[seed]=rows
        diagnostics[seed]={'verified_checkpoint_epochs':checkpoint_epochs,'learning_curve_argmin_epochs':curve_epochs,'expected_control_epochs':expected_epochs[seed],
          'donor_rotation':'donor index (i-1) mod 64','donor_label_mismatch_count':changes['donor_id'],
          'corrected_shuffled_singleton_nll_assignment_count':changes['shuffled_eligible_teacher_forced_link_nll'],'shuffled_nll_values_that_changed':changed_nll_values['shuffled_eligible_teacher_forced_link_nll'],
          'matched_nll_max_abs_discrepancy_vs_archived':matched_max,'shuffled_nll_max_abs_change_vs_archived':shuffled_max,
          'pooled_teacher_forced_eligible_nll':per_arm,'strict_checkpoint_loads':True,
          'dev_codes_shape':[64,64,16],'fit_or_free_rollout':False}

    new_summary=deepcopy(summary)
    for seed in ('7','17'):
        new_summary['seeds'][seed]['arms']['control']['checkpoint_epoch']=expected_epochs[seed]
    new_summary['review_diagnostic_correction']={
      'source_attempt01_manifest_sha256':E0020_MANIFEST_SHA,
      'corrected_fields':['per_graph donor_id','per_graph shuffled eligible_teacher_forced_link_nll','summary control checkpoint_epoch'],
      'attempt01_preserved_byte_for_byte':True,'free_covers_scores_thresholds_and_paired_f1_preserved':True,
      'diagnostics':diagnostics}
    assert new_summary['paired']==summary['paired'] and new_summary['qualifies']==summary['qualifies']
    assert new_summary['seeds']['7']['arms']['E0019']['conditions']==summary['seeds']['7']['arms']['E0019']['conditions']
    assert new_summary['seeds']['17']['arms']['candidate']['conditions']==summary['seeds']['17']['arms']['candidate']['conditions']
    for seed in ('7','17'): write(out/f'{seed}_per_graph_corrected.json',corrected[seed])
    write(out/'corrected_summary.json',new_summary)
    attempt01_tree_after,attempt01_files_after=tree_digest(e20); assert attempt01_tree_before==attempt01_tree_after and attempt01_files_before==attempt01_files_after
    write(out/'attempt01_snapshot.json',{'tree_sha256_before':attempt01_tree_before,'tree_sha256_after':attempt01_tree_after,'files_before':attempt01_files_before,'files_after':attempt01_files_after,'unchanged':True})
    provenance={'experiment_id':'E0020','diagnostic_only':True,'python_executable':sys.executable,'python_version':sys.version,'platform':platform.platform(),
      'packages':{n:importlib.metadata.version(n) for n in ('torch','torch-geometric','numpy','PyYAML')},
      'attempt01_manifest_sha256':sha(e20mp),'E0019_manifest_sha256':sha(e19mp),'B0000_manifest_sha256':sha(b0mp),
      'E0020_constructor_runner_sha256':sha(RUNNER),'E0019_constructor_sha256':sha(E0019_RUNNER),'audit_decoder_sha256':sha(Path(decoder.__file__)),
      'split_sha256':baseline.SPLIT_SHA,'ordered_cohort_sha256':sha(e20/'cohort.json'),'historical_source_sha256':historical_source,
      'attempt01_tree_sha256_before_and_after':attempt01_tree_after,'fit_updates':0,'rollouts':0,'threshold_selection':False}
    write(out/'diagnostic_provenance.json',provenance)
    print(json.dumps({'diagnostics':diagnostics,'paired_unchanged':True,'qualifies':summary['qualifies']},indent=2))

if __name__=='__main__': main()
