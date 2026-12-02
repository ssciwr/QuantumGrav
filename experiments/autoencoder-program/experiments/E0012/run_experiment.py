"""E0012 parameter-matched node-local residual experiment."""

import argparse, csv, hashlib, importlib.metadata, importlib.util, json, platform, sys, time, types
from pathlib import Path
from statistics import median
import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
ARCHIVE_SHAS = {
    "B0000": "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036",
    "E0006": "265b2882ff2eef0cab34fcb2da17687a0a425f012e01a3f01b876baba07d620b",
    "E0007": "9c51ddb18d4c7068be96858ec70b94e6e3dbac7c2fbfc649a53621c1c76fb2a8",
    "E0009": "fa56388c061b0353fe12c695be7a0af85bcb6ad3fc3071c20a4f4fae5fcb42ef",
    "E0011": "7a3e28a718ab45bf42570ac8d7bd2ee54e4f5885de1288869a4a460c3331705d",
}
SOURCE_SHAS = {
    "E0002": "",  # resolved and pinned by E0003
    "E0004": "92412970b036e952477536427799ee6d360390f210662ab51da75ba55976215e",
    "E0006": "552eaf10a124d2bd1098f058ab3958de70515f1b13ff01013acd02c8a633ba26",
    "E0007": "5ca06e9d4b9f8e04986451ca65eb5b4c5e3c61a15225db183899a6fc25702835",
    "E0009": "fec33d7d383ba7270a906c9c1287451195ef2e702d437a9ce5190830a83713e6",
    "E0011": "d4baea4377b3ca0932fc5e9fbfbe8ff482c5ea69685093eef0a7211bbcdcffe9",
}
E0006_CKPTS = {7: "95a43562ef69bbf80059c0edd7d2c986bfd7c80b5a684bc328750b1f033b2f0c",
               17: "a96051a7509415beebd91d94c3437b7ca27c0cc906aa61c1199c3bb91221a773"}
E0009_F1 = {7: 0.8258447833359241, 17: 0.8198674004524946}
E0011_F1 = {7: 0.8351888014003634, 17: 0.8288106909021735}
E0009_Q = {7: .53, 17: .53}
E0011_Q = {7: .48, 17: .53}
COEFFICIENT = .25
LAUNCH_HEAD = '70f4a5f4dd9acc26f0b3591ed5784cc561e68ca9'
REPAIR_SHA = '7bd8447e2d9410fb461e033270fd44c9cd1d3b6134a99f83e51b19f930f48a86'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
def install_local(model):
    model.second.register_parameter("local_residual", torch.nn.Parameter(torch.zeros((16,32),dtype=torch.float32)))
    original=model.encode
    def encode_local(self, features, incoming, outgoing):
        z=original(features,incoming,outgoing)
        return z + F.linear(torch.cat((z, torch.tanh(z)), dim=-1), self.second.local_residual)
    model.encode=types.MethodType(encode_local,model)
    return model

def main():
    p=argparse.ArgumentParser(); p.add_argument('--main-checkout',required=True,type=Path); p.add_argument('--output',required=True,type=Path); a=p.parse_args()
    output=a.output.resolve(strict=True); root=output.parents[1]
    e0004=load(HERE.parent/'E0004/run_experiment.py','e0004'); e0003=e0004.load_e0003(); e0002=e0003.load_e0002(); baseline=e0003.load_baseline()
    baseline.read=e0003.read
    assert sha(HERE/'plan.md') == 'b9a1e35b1d07157a7fc084a548a943f25e88ca156341c78b2e148bc5b01b8e8b'
    assert output.name=='attempt-02' and sha(HERE/'repair.md')==REPAIR_SHA
    assert sha(HERE.parent/'E0011/run_experiment.py') == SOURCE_SHAS['E0011']
    assert sha(HERE.parent/'E0007/run_experiment.py') == SOURCE_SHAS['E0007']
    assert sha(HERE.parent/'E0006/run_experiment.py') == SOURCE_SHAS['E0006']
    assert sha(HERE.parent/'E0009/run_experiment.py') == SOURCE_SHAS['E0009']
    assert sha(HERE.parent/'E0004/run_experiment.py') == SOURCE_SHAS['E0004']
    assert sha(HERE.parent/'E0002/run_experiment.py') == e0003.E0002_SHA
    assert (e0002.EPOCHS,e0002.BATCH,e0002.LEARNING_RATE,e0002.CLIP)==(60,32,.001,10)
    assert sha(HERE.parents[1]/'baseline/run.py') == '441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    archives={n:root/n/'attempt-01' for n in ARCHIVE_SHAS}; manifests={}; items={}
    for n,path in archives.items():
        mp=path/'artifact-manifest.json'; assert sha(mp)==ARCHIVE_SHAS[n], (n,sha(mp)); manifests[n]=baseline.read(mp); items[n]={x['path']:x for x in manifests[n]['artifacts']}
    def verified(n, rel):
        path=archives[n]/rel; item=items[n][str(rel)]; assert path.stat().st_size==item['size_bytes'] and sha(path)==item['sha256'], (n,rel); return path
    hist=a.main_checkout/'analysis/atom_tables/autoencoder'; sys.path.insert(0,str(hist))
    from evaluate_decoding import metrics,pack,rollout
    from test_parent_scorer import NonlinearScorer,cache_likelihood,collate,link_nll,select_threshold
    from train import AtomAutoencoder,get_loader,initialize,prepare,verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    assert sha(Path(decoder.__file__))=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.SPLIT_SHA=='6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5'
    bmanifest=baseline.read(verified('B0000','results/manifest.json'))
    historical_source=baseline.module_digests(a.main_checkout,Path('analysis')); assert historical_source==bmanifest['historical_source_sha256']
    pilot=AUDIT/'experiments/minkowski64-pilot'; folds,cohort=baseline.read_pilot(pilot); assert cohort==baseline.read(verified('B0000','results/cohort.json'))
    assert {k:len(v) for k,v in cohort.items()}=={'train':384,'validation':64}
    assert len({r['source_group'] for fold in ('train','validation') for r in cohort[fold]})==448
    prepared={k:prepare(v) for k,v in folds.items()}; train,dev=prepared['train'],prepared['validation']; target=dev[-2]
    baseline.write(output/'cohort.json',cohort)
    provenance={'experiment':'E0012','launch_head':LAUNCH_HEAD,'plan_sha256':sha(HERE/'plan.md'),'repair_plan_sha256':REPAIR_SHA,
      'archive_manifest_sha256':ARCHIVE_SHAS,'source_runner_sha256':SOURCE_SHAS,'baseline_runner_sha256':sha(HERE.parents[1]/'baseline/run.py'),
      'decoder_sha256':baseline.DECODER_SHA,'split_sha256':baseline.SPLIT_SHA,'cohort_sha256':sha(verified('B0000','results/cohort.json')),
      'historical_source_sha256':historical_source,'audit_source_sha256':baseline.module_digests(AUDIT,Path('QuantumGravPy/src')),
      'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),
      'packages':{n:importlib.metadata.version(n) for n in ('torch','torch-geometric','numpy','PyYAML','zarr','jsonschema')},
      'settings':{'blocks':2,'epochs_per_block':60,'batch_size':32,'optimizer':'fresh Adam per block','learning_rate':.001,'clip_norm':10,
       'objective':'E0011 eligible graph-mean link NLL + 0.25 omitted-train-negative NLL','candidate':'z + linear(concat(z,tanh(z)),W), W zero [16,32], no bias',
       'checkpoint':'earliest minimum development eligible link NLL, epoch 0 included','threshold_grid':[i/100 for i in range(1,100)],
       'threshold_comparison':'strict >','device':'cpu','threads':1,'deterministic':True,'code_shape':[64,16],'code_dtype':'float32'},'inputs':{}}
    baseline.write(output/'provenance.json',provenance)
    recipients=torch.arange(64); donors=recipients.roll(1); assert (donors!=recipients).all() and len(donors.unique())==64
    contrasts={'block2_minus_E0011':(('block2','matched'),('E0011','matched')),'block1_minus_E0009':(('block1','matched'),('E0009','matched')),
       'block1_matched_minus_shuffled':(('block1','matched'),('block1','shuffled')),'block2_matched_minus_shuffled':(('block2','matched'),('block2','shuffled'))}
    differences={n:[] for n in contrasts}; summary={'seeds':{}}; started=time.perf_counter(); scorer=e0004.birth_gap_scorer(NonlinearScorer)
    for seed in (7,17):
        sd=output/str(seed); sd.mkdir(exist_ok=True); original=archives['B0000']/'results'/str(seed); config=verified('B0000',f'results/{seed}/decoder.yaml')
        hist_yaml=hist/'results'/str(seed)/'decoder.yaml'; assert sha(config)==sha(hist_yaml)==bmanifest['runs'][str(seed)]['historical_input_sha256'][str(hist_yaml.relative_to(a.main_checkout))]
        parsed=yaml.load(config.read_text(),Loader=get_loader())['decoder']; assert parsed['parent_birth_position'] and parsed['parent_step_context']
        reference=manifests['E0006']['input_provenance']['inputs'][str(seed)]; frozen=verified('B0000',Path(reference['frozen_reference']).relative_to(archives['B0000']))
        frozen_state=torch.load(frozen,weights_only=True,map_location='cpu')['model']
        source=verified('E0006',f'{seed}/candidate/checkpoint.pt'); assert sha(source)==E0006_CKPTS[seed]
        source_ckpt=torch.load(source,weights_only=True,map_location='cpu'); source_state=source_ckpt['model']
        torch.manual_seed(seed)
        def create():
            base,latent,_=initialize(parsed,seed,baseline.ATOMS); return install_local(scorer(AtomAutoencoder(base,latent,48,birth_only=False)))
        ref_base,ref_latent,_=initialize(parsed,seed,baseline.ATOMS)
        reference_model=scorer(AtomAutoencoder(ref_base,ref_latent,48,birth_only=False))
        reference_model.load_state_dict(source_state,strict=True); reference_model.eval().requires_grad_(False)
        model=create(); model.load_state_dict(source_state,strict=False)
        assert set(model.state_dict())==set(source_state)|{'second.local_residual'}
        assert torch.equal(model.second.local_residual,torch.zeros((16,32),dtype=torch.float32))
        for n,v in source_state.items(): assert torch.equal(model.state_dict()[n],v),n
        for n,v in source_state.items():
            if not n.startswith(e0002.HEAD+e0002.ENCODER): assert torch.equal(v,frozen_state[n]),n
        # Locked controls are archive-bound predictions; validate their saved rows and tensors independently.
        rows=[{'sample_id':r['sample_id'],'donor_id':cohort['validation'][donors[i]]['sample_id']} for i,r in enumerate(cohort['validation'])]
        controls={}
        for label,arch,q,f1 in (('E0009','E0009',E0009_Q[seed],E0009_F1[seed]),('E0011','E0011',E0011_Q[seed],E0011_F1[seed])):
            cp=verified(arch,f'{seed}/candidate/matched_cover.pt'); saved=torch.load(cp,weights_only=True,map_location='cpu')
            archived_rows=baseline.read(verified(arch,f'{seed}/per_graph.json')); assert [(x['sample_id'],x['donor_id']) for x in archived_rows]==[(x['sample_id'],x['donor_id']) for x in rows]
            m=metrics(saved.unsqueeze(1),target); valid=baseline.valid_cover(saved); assert valid.all()
            lock_summary=baseline.read(verified(arch,'summary.json'))['seeds'][str(seed)]['arms']['candidate']
            locked_ckpt=verified(arch,f'{seed}/candidate/checkpoint.pt')
            assert sha(locked_ckpt)==lock_summary['checkpoint_sha256']
            assert lock_summary['threshold']==q and abs(pack(m)['f1']-f1)<=1e-6
            assert abs(lock_summary['conditions']['matched']['f1']-f1)<=1e-6
            assert pack(m)=={k:lock_summary['conditions']['matched'][k] for k in pack(m)}
            update=baseline.read(verified(arch,f'{seed}/executed_update_order.json'))['candidate']; assert len(update)==720
            e7trace=baseline.read(verified('E0007',f'{seed}/executed_update_order.json'))
            assert update==e7trace['block1']
            for i,row in enumerate(rows):
                vals={k:v[i,0].item() for k,v in m.items()}; assert all(archived_rows[i]['candidate']['matched'][k]==v for k,v in vals.items()); row[label]={'matched':vals,'valid_ordered_cover':bool(valid[i])}
            controls[label]={'threshold':q,'f1':f1,'prediction_sha256':sha(cp),'checkpoint_sha256':sha(locked_ckpt),
              'update_count':len(update),'archive_manifest_sha256':ARCHIVE_SHAS[arch]}
        initial_codes={f:e0003.encode(model,d) for f,d in prepared.items()}
        reference_codes={f:e0003.encode(reference_model,d) for f,d in prepared.items()}
        assert all(torch.equal(initial_codes[f],reference_codes[f]) for f in prepared)
        initial_residual=model.residual(initial_codes['validation']); initial_pred=rollout(model,initial_residual, .41 if seed==7 else .43)
        reference_residual=reference_model.residual(reference_codes['validation'])
        reference_pred=rollout(reference_model,reference_residual,.41 if seed==7 else .43)
        assert torch.equal(initial_residual,reference_residual) and torch.equal(initial_pred,reference_pred)
        e6_summary=baseline.read(verified('E0006','summary.json'))['seeds'][str(seed)]['arms']['candidate']
        assert e6_summary['checkpoint_sha256']==E0006_CKPTS[seed]
        assert e6_summary['threshold']==(.41 if seed==7 else .43)
        e6_saved=torch.load(verified('E0006',f'{seed}/candidate/matched_cover.pt'),weights_only=True,map_location='cpu')
        assert torch.equal(initial_pred,e6_saved)
        cache={f:cache_likelihood(model,d,initial_codes[f],32) for f,d in prepared.items()}
        ordered,omitted=e0003.omitted_pairs(*train[-2:]); allpairs=cache_likelihood(model,(*train[:-1],ordered),initial_codes['train'],32)
        omitted_cache=[]
        for i,(codes,pa,ch,logits,targ) in enumerate(allpairs):
            keep=omitted[i,pa,ch]; omitted_cache.append((codes,pa[keep],ch[keep],logits[keep],targ[keep]))
        vbatch=collate(cache['validation'],recipients.tolist())
        def train_batch(mod,idx,_joint):
            codes=mod.encode(*(part[idx] for part in train[:3])); assert codes.shape==(len(idx),64,16) and codes.dtype==torch.float32 and codes.requires_grad
            cached=collate(cache['train'],idx.tolist()); neg=collate(omitted_cache,idx.tolist()); assert not neg[-1].any()
            return link_nll(mod,(codes,*cached[1:]))+COEFFICIENT*link_nll(mod,(codes,*neg[1:]))
        def validation_loss(mod,_joint): return link_nll(mod,(e0003.encode(mod,dev),*vbatch[1:]))
        @torch.no_grad()
        def verify_cached(mod):
            out={}; nlls={}
            for name,data,mask,entries in (('train_eligible',train,train[-1],cache['train']),('dev_eligible',dev,dev[-1],cache['validation']),('train_all_pairs',train,ordered,allpairs),('train_omitted_negatives',train,omitted,omitted_cache)):
                vals=[]; errs=[]; ids=torch.arange(len(data[0])); batches=(ids,) if data is dev else ids.split(32)
                for ix in batches:
                    codes=e0003.encode(mod,tuple(x[ix] for x in data)); packed=collate(entries,ix.tolist()); actual=link_nll(mod,(codes,*packed[1:])); original_nll=mod.nll(mod.residual(codes),data[-2][ix],mask[ix]); torch.testing.assert_close(actual,original_nll); errs.append((actual-original_nll).abs().max().item()); vals.append(actual)
                out[name]=max(errs); nlls[name]=torch.cat(vals)
            return out,nlls
        with torch.no_grad():
            checks,initial_nll=verify_cached(model); verify_nll(model,train); verify_nll(model,dev); cb=validation_loss(model,True); orig=model.nll(model.residual(e0003.encode(model,dev)),*dev[-2:])
            torch.testing.assert_close(cb,orig,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(cb.mean(),torch.tensor(source_ckpt['validation_nll']),rtol=1.3e-6,atol=1e-5)
            stale=initial_codes['validation'].clone(); old=model.second.local_residual.detach().clone(); model.second.local_residual[0,0]=.01
            live=e0003.encode(model,dev); live_cb=validation_loss(model,True); stale_nll=link_nll(model,(stale,*vbatch[1:])); live_orig=model.nll(model.residual(live),*dev[-2:])
            torch.testing.assert_close(live_cb,live_orig,rtol=1.3e-6,atol=1e-5); assert not torch.equal(live,stale) and (live_cb-stale_nll).abs().max().item()>0
            model.second.local_residual.copy_(old); assert torch.equal(model.second.local_residual,old) and torch.equal(e0003.encode(model,dev),stale)
        preflight={'zero_W':True,'shape':[16,32],'dtype':'float32','shared_state_exact':True,'initial_codes_residual_loss_prediction_match_E0006':True,
          'initial_validation_callback_shape':list(cb.shape),'vector_max_abs':(cb-orig).abs().max().item(),'callback_mean':cb.mean().item(),'checkpoint_mean':source_ckpt['validation_nll'],
          'rtol':1.3e-6,'atol':1e-5,'cached_original_max_abs':checks,'live_stale':{'different_codes':True,'live_vs_original_max_abs':(live_cb-live_orig).abs().max().item(),'live_vs_stale_max_abs':(live_cb-stale_nll).abs().max().item(),'restored_exact':True}}
        baseline.write(sd/'validation-preflight.json',preflight)
        print(f"Seed {seed} pre-fit checks passed: zero W, E0006 initial replay exact, full-64 vector/scalar and live-stale diagnostics; callback mean={cb.mean().item():.10f}",flush=True)
        traces={}; arm_results={}; source_model=create(); source_model.load_state_dict(source_state,strict=False); source_model.eval().requires_grad_(False)
        # Exact E0006 selected state as block-1 start, then strict reload of each selected local checkpoint.
        checkpoint=source_ckpt; start=source; selected_epochs=[]; blocks={}
        for block in (1,2):
            name=f'block{block}'; directory=sd/name; directory.mkdir(); mod=create()
            if block==1:
                mod.load_state_dict(checkpoint['model'],strict=False)
                assert torch.equal(mod.second.local_residual,torch.zeros((16,32),dtype=torch.float32))
                for key,value in source_state.items(): assert torch.equal(mod.state_dict()[key],value),key
            else:
                mod.load_state_dict(checkpoint['model'],strict=True)
                assert set(mod.state_dict())==set(checkpoint['model'])
                assert all(torch.equal(value,checkpoint['model'][key]) for key,value in mod.state_dict().items())
                assert torch.equal(mod.second.local_residual,checkpoint['model']['second.local_residual'])
            mod.eval()
            assert torch.equal(validation_loss(mod,True).mean(),torch.tensor(checkpoint['validation_nll']))
            start_state={key:value.detach().clone() for key,value in mod.state_dict().items()}
            assert set(start_state)==set(mod.state_dict()) and all(torch.equal(value,mod.state_dict()[key]) for key,value in start_state.items())
            assert 'second.local_residual' in start_state and set(start_state)==set(mod.state_dict())
            assert all(key in start_state for key in mod.state_dict() if key.startswith(('first.','second.','query.','key.','mlp.')))
            if block==1:
                assert set(start_state)==set(source_state)|{'second.local_residual'}
                assert torch.equal(start_state['second.local_residual'],torch.zeros((16,32),dtype=torch.float32))
            else:
                assert all(torch.equal(value,checkpoint['model'][key]) for key,value in start_state.items())
            torch.save({'model':start_state,'source_checkpoint_sha256':sha(start)},directory/'start_snapshot.pt')
            audit={'gradmax':0.,'gradient_updates':0,'last':None,'updates':0,'max_change':0.}; optstep=torch.optim.Adam.step
            def watched(opt,*args,**kwargs):
                par=mod.second.local_residual
                if par.grad is not None:
                    audit['gradmax']=max(audit['gradmax'],par.grad.detach().abs().max().item()); audit['gradient_updates']+=1
                before=par.detach().clone(); ret=optstep(opt,*args,**kwargs); audit['last']=par.detach().clone(); audit['updates']+=1
                audit['max_change']=max(audit['max_change'],(par.detach()-before).abs().max().item()); return ret
            torch.optim.Adam.step=watched
            try: result,tr=e0002.fit(mod,'joint',seed,train_batch,validation_loss,directory,start_state)
            finally: torch.optim.Adam.step=optstep
            baseline.write(directory/'actual_update_trace.json',{'optimizer_steps':len(tr),'batches':tr,
              'fit_seconds':result['fit_seconds'],'W_gradient_max':audit['gradmax'],'W_gradient_updates':audit['gradient_updates'],
              'W_updates':audit['updates'],'W_max_single_update_change':audit['max_change'],
              'W_final_fit_change_max':(audit['last']-start_state['second.local_residual']).abs().max().item()})
            assert result['optimizer_steps']==720 and len(tr)==720
            e7_order=baseline.read(verified('E0007',f'{seed}/executed_update_order.json'))
            assert tr==e7_order[name], f'{seed} {name} update order differs from E0007'
            traces[name]=tr; ck=torch.load(directory/'checkpoint.pt',weights_only=True,map_location='cpu'); mod.load_state_dict(ck['model'],strict=True)
            W=ck['model']['second.local_residual']; assert W.abs().max().item()>0 and audit['gradmax']>0
            with (directory/'learning_curve.csv').open() as f: curve=list(csv.DictReader(f))
            assert len(curve)==61 and float(curve[0]['mean_validation_nll'])==checkpoint['validation_nll']
            assert int(min(curve,key=lambda x:float(x['mean_validation_nll']))['epoch'])==result['epoch']
            assert audit['updates']==720 and audit['gradient_updates']==720 and audit['last'] is not None
            result.update({'block':block,'fit_seconds':result['fit_seconds'],'executed_optimizer_steps':720,'selected_epoch':ck['epoch'],
              'planned_updates_since_E0006':block*720,
              'selected_effective_updates_since_E0006':(source_ckpt['epoch']+sum(selected_epochs)+ck['epoch'])*12,
              'W_gradient_max':audit['gradmax'],'W_selected_max':W.abs().max().item(),'W_updates':audit['updates'],
              'W_gradient_updates':audit['gradient_updates'],'W_max_single_update_change':audit['max_change'],
              'W_final_fit_change_max':(audit['last']-start_state['second.local_residual']).abs().max().item(),
              'W_selected_change_max':(W-start_state['second.local_residual']).abs().max().item(),
              'checkpoint_sha256':sha(directory/'checkpoint.pt')})
            trace_path=directory/'actual_update_trace.json'
            baseline.write(trace_path,{'optimizer_steps':len(tr),'batches':tr,'W_gradient_max':audit['gradmax'],
              'W_selected_max':W.abs().max().item(),'W_updates':audit['updates'],'W_gradient_updates':audit['gradient_updates'],
              'W_max_single_update_change':audit['max_change'],'W_final_fit_change_max':(audit['last']-start_state['second.local_residual']).abs().max().item(),
              'fit_seconds':result['fit_seconds'],'selected_epoch':ck['epoch'],'selected_validation_nll':ck['validation_nll']})
            baseline.write(directory/'fit-evidence.json',{'fit_result':result,'trace_sha256':sha(trace_path),
              'selected_checkpoint_sha256':sha(directory/'checkpoint.pt'),'executed_steps':720})
            if seed==7 and block==1:
                prior=output.parent/'attempt-01'/'7'/'block1'
                old_curve=(prior/'learning_curve.csv').read_bytes(); new_curve=(directory/'learning_curve.csv').read_bytes()
                old=torch.load(prior/'checkpoint.pt',weights_only=True,map_location='cpu'); new=torch.load(directory/'checkpoint.pt',weights_only=True,map_location='cpu')
                tensors_exact=set(old['model'])==set(new['model']) and all(torch.equal(old['model'][k],new['model'][k]) for k in old['model'])
                comparison={'attempt01_checkpoint_sha256':sha(prior/'checkpoint.pt'),'attempt02_checkpoint_sha256':sha(directory/'checkpoint.pt'),
                  'attempt01_learning_curve_sha256':sha(prior/'learning_curve.csv'),'attempt02_learning_curve_sha256':sha(directory/'learning_curve.csv'),
                  'selected_epoch_equal':old['epoch']==new['epoch'],'selected_validation_nll_equal':old['validation_nll']==new['validation_nll'],
                  'all_selected_tensors_exact':tensors_exact,'learning_curve_bytes_exact':old_curve==new_curve}
                baseline.write(directory/'attempt01-reproduction-comparison.json',comparison)
                assert all(comparison[k] for k in ('selected_epoch_equal','selected_validation_nll_equal','all_selected_tensors_exact','learning_curve_bytes_exact'))
            selected_epochs.append(ck['epoch']); blocks[name]=result
            model_selected=create(); model_selected.load_state_dict(ck['model'],strict=True); model_selected.eval().requires_grad_(False)
            assert tuple(e0003.encode(model_selected,dev).shape)==(64,64,16)
            sel_checks,sel_nll=verify_cached(model_selected); callback=validation_loss(model_selected,True); original_nll=model_selected.nll(model_selected.residual(e0003.encode(model_selected,dev)),*dev[-2:])
            verify_nll(model_selected,train); verify_nll(model_selected,dev)
            torch.testing.assert_close(callback,original_nll,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(callback.mean(),torch.tensor(ck['validation_nll']),rtol=1.3e-6,atol=1e-5)
            info=select_threshold(model_selected,e0003.encode(model_selected,dev),target,directory); q=info['threshold']; result.update(info)
            result.update({'selected_cached_vs_original_nll_max_abs':sel_checks,'selected_callback_vector_max_abs':(callback-original_nll).abs().max().item(),'selected_callback_mean_abs':abs(callback.mean().item()-ck['validation_nll'])})
            for cond,ids in (('matched',recipients),('shuffled',donors)):
                codes=e0003.encode(model_selected,dev)[ids]; residual=model_selected.residual(codes); pred=rollout(model_selected,residual,q); scores=metrics(pred.unsqueeze(1),target); valid=baseline.valid_cover(pred); assert valid.all()
                swapped=rollout(model_selected,residual,q); assert torch.equal(pred,swapped)
                altered=target[donors]; altered_scores=metrics(swapped.unsqueeze(1),altered); assert not torch.equal(scores['f1'],altered_scores['f1'])
                nll=model_selected.nll(residual,*dev[-2:])
                result.setdefault('conditions',{})[cond]={**pack(scores),'valid_ordered_covers':int(valid.sum()),'mean_teacher_forced_link_nll':nll.double().mean().item(),'target_substitution_predictions_exact':True}
                torch.save(pred,directory/f'{cond}_cover.pt')
                for i,row in enumerate(rows): row.setdefault(name,{})[cond]={**{k:v[i,0].item() for k,v in scores.items()},'teacher_forced_link_nll':nll[i].item(),'valid_ordered_cover':bool(valid[i])}
            def infer():return rollout(model_selected,model_selected.residual(e0003.encode(model_selected,dev)),q)
            infer(); timings=[]
            for _ in range(5): t=time.perf_counter(); infer(); timings.append(time.perf_counter()-t)
            result['warmed_inference_seconds']=timings; result['median_warmed_inference_seconds']=median(timings)
            arm_results[name]=result
            print(f"Seed {seed} {name}: epoch={ck['epoch']} q={q:.2f} free-F1={result['conditions']['matched']['f1']:.10f} Wmax={W.abs().max().item():.6g}",flush=True)
            checkpoint=torch.load(directory/'checkpoint.pt',weights_only=True,map_location='cpu'); start=directory/'checkpoint.pt'
            if block==1:
                next_start=create(); next_start.load_state_dict(checkpoint['model'],strict=True)
                torch.testing.assert_close(validation_loss(next_start,True).mean(),torch.tensor(checkpoint['validation_nll']),rtol=1.3e-6,atol=1e-5)
        # Controls are held outputs; compare and paired bootstrap use identical graph rows.
        for label,control in (('block1','E0009'),('block2','E0011')):
            differences[f'{label}_minus_{control}'].append([r[label]['matched']['f1']-r[control]['matched']['f1'] for r in rows])
        for block in ('block1','block2'): differences[f'{block}_matched_minus_shuffled'].append([r[block]['matched']['f1']-r[block]['shuffled']['f1'] for r in rows])
        baseline.write(sd/'executed_update_order.json',traces); baseline.write(sd/'per_graph.json',rows)
        summary['seeds'][str(seed)]={'controls':controls,'blocks':blocks,'checks':{'cohort_equal_B0000':True,'initial_E0006_W_zero_and_shared_state_exact':True,'epoch0_live_stale_and_vector_scalar_pass':True,'train_updates_per_block':[720,720],'control_saved_predictions_recomputed':True}}
        baseline.write(output/'summary.json',summary)
    summary['paired']={n:baseline.bootstrap(v) for n,v in differences.items()}; primary=summary['paired']['block2_minus_E0011']
    summary['qualifies']=(primary['mean_delta']>=.005 and min(primary['seed_deltas'].values())>0 and primary['interval_95'][0]>0)
    summary['evaluation_and_fitting_seconds']=time.perf_counter()-started; baseline.write(output/'summary.json',summary)

if __name__=='__main__': main()
