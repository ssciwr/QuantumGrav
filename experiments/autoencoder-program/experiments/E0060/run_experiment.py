"""E0060: EMA horizon 0.999 instead of 0.99 on the incumbent's fit, read from E0059's fit (score-only record).
The 0.999 tracker ran inside E0059's fit (E0059/run_experiment.py, sealed with its attempt); this runner reads the saved 0.999 states from E0059's sealed attempt, replays E0058's EMA/raw controls, scores the candidate (the 0.999 state at its earliest 0.999-EMA development-NLL minimum over looks 0-1,440) against E0058's EMA, and writes its own attempt. Reuses E0059's setup, seed context, grids and diagnostics by importing E0059/run_experiment.py (no code is duplicated; its sha256 is recorded)."""
import argparse, copy, csv, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
RUNNER="run_experiment.py"
E59_RUNNER_PATH=HERE.parent/'E0059'/'run_experiment.py'
EXPERIMENT_ID="E0060"; PLAN_SHA="94026aa9c32677ebdb45903c26c5e157ba91cb6a729ebfe38d687822a4c5169c"
E59_PLAN_SHA="850c6d27156d7fa52c6ec437df29b00da66f03c780bf649842253a6541b0c753"
SPLIT_SEED=20261204; BOOT_SEED=20261202
SEEDS=(7,17)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod   # registered so the grid process pool can pickle E0059's job function

def rows_of(x): return x['rows'] if isinstance(x,dict) else x   # smoke runs wrap list files as {'non_evidential':True,'rows':[...]}

def suffix_of(label): return label[label.index('-retry'):] if '-retry' in label else ''

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=('score',)); ap.add_argument('--seed',type=int,default=None)
    ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--data-dir',required=True,type=Path); ap.add_argument('--data-dir2',required=True,type=Path); ap.add_argument('--data2-manifest-sha',required=True)
    ap.add_argument('--e0059-attempt',required=True,type=Path)
    ap.add_argument('--start-epoch',type=float,default=None); ap.add_argument('--pool-workers',type=int,default=4)
    ap.add_argument('--launch-label',required=True); ap.add_argument('--pre-suffix',default=''); ap.add_argument('--fit-suffix-7',default=''); ap.add_argument('--fit-suffix-17',default=''); ap.add_argument('--e0059-score-suffix',default=''); a=ap.parse_args()
    T0=a.start_epoch if a.start_epoch is not None else time.time()
    def elapsed(): return time.time()-T0
    m=load(E59_RUNNER_PATH,'e0059_module'); m.OWN_DIR=HERE; m.OWN_PLAN_SHA=PLAN_SHA   # E0059's setup, with this record's own runner snapshot and plan digests
    SMOKE=m.SMOKE
    S=m.setup(a); out=S.out; baseline=S.baseline; encode=S.encode
    own=suffix_of(a.launch_label); ssuf=('-score'+own) if own else ''
    E59=a.e0059_attempt.resolve(strict=True); fit_suf={7:a.fit_suffix_7,17:a.fit_suffix_17}
    summary_path=out/('summary'+ssuf+'.json'); assert not summary_path.exists()
    # ---- E0059's attempt: sealed manifest, digest recorded, every file read is verified against it ----
    if SMOKE:
        m59=None; E59_MANIFEST_SHA=None; files59={}
    else:
        mp=E59/'artifact-manifest.json'; m59=read(mp); E59_MANIFEST_SHA=sha(mp); assert m59['experiment_id']=='E0059' and m59['attempt']=='attempt-01' and m59['verdict']=='valid' and m59['plan_sha256']==m.PLAN_SHA and m59['archive_directory']==str(E59)
        files59={x['path']:x for x in m59['artifacts']}
    def v59(path):
        if SMOKE: return m.sha(path)
        item=files59[Path(path).relative_to(E59).as_posix()]; assert Path(path).stat().st_size==item['size_bytes'] and m.sha(path)==item['sha256'],path; return item['sha256']
    E59S=a.e0059_score_suffix; s59=read(E59/('summary'+E59S+'.json')); v59(E59/('summary'+E59S+'.json'))
    assert s59['experiment_id']=='E0059' and s59['plan_sha256']==m.PLAN_SHA and s59['all_checks_passed'] is True and s59['prefix_gate_passed'] is True and (SMOKE or s59['truncation_gate_passed'] is True)
    assert sha(E59_RUNNER_PATH)==s59['runner_sha256']   # E0059's runner is the one that scored E0059 and the one imported here
    v59(E59/'preflight'/'pool_gate.json'); use_pool=bool(read(E59/'preflight'/'pool_gate.json')['use_pool_for_scoring'])
    ARMS=('E0058_raw','E0058_ema','E0059_ema','ema999_trunc','ema999')   # locked controls, E0059's 0.99 primary (locked, descriptive reference) and the 0.999 candidates
    LOCKED=('E0058_raw','E0058_ema','E0059_ema')
    BLOCKS60=m.BLOCKS if SMOKE else ((300,360),(660,720),(1320,1440))
    summary={'experiment_id':EXPERIMENT_ID,'launch_label':a.launch_label,'fit_suffixes':{str(s):fit_suf[s] for s in SEEDS},'preflight_suffix':'','plan_sha256':PLAN_SHA,'E0059_plan_sha256':m.PLAN_SHA,'runner_sha256':S.runner_sha,'E0059_runner_sha256':sha(E59_RUNNER_PATH),'E0059_manifest_sha256':E59_MANIFEST_SHA,'E0059_attempt':str(E59),'E0059_summary_sha256':sha(E59/('summary'+E59S+'.json')),'E0059_launch_commit':(m59['launch_commit'] if m59 else None),'E0059_all_checks_passed':s59['all_checks_passed'],'E0059_prefix_gate_passed':s59['prefix_gate_passed'],'E0059_truncation_gate_passed':s59['truncation_gate_passed'],
             'E0044_manifest_sha256':m.E44_MANIFEST,'E0047_manifest_sha256':m.E47_MANIFEST,'E0048_manifest_sha256':m.E48_MANIFEST,'E0050_manifest_sha256':m.E50_MANIFEST,'E0051_manifest_sha256':m.E51_MANIFEST,'E0052_manifest_sha256':m.E52_MANIFEST,'E0055_manifest_sha256':m.E55_MANIFEST,'E0056_manifest_sha256':m.E56_MANIFEST,'E0057_manifest_sha256':m.E57_MANIFEST,'E0053_manifest_sha256':m.E53_MANIFEST,'E0058_manifest_sha256':m.E58_MANIFEST,'E0058_raw_checkpoint_sha256':m.E58_RAW_CK,'E0058_ema_checkpoint_sha256':m.E58_EMA_CK,'E0042_manifest_sha256':m.E42_MANIFEST,
             'data2_manifest_sha256':S.data2_manifest_sha,'generate_jl_sha256':m.GEN_SHA,'data_manifest_sha256':S.data_manifest_sha,'E0033_manifest_sha256':m.E33_MANIFEST,'E0038_manifest_sha256':m.E38_MANIFEST,'labelling_confirmed':True,'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'grid_method':'process_pool' if use_pool else 'sequential',
             'primary_rule':'Candidate = the 0.999 EMA tracker state at its earliest 0.999-EMA development-NLL minimum over looks 0-1,440 of E0059\'s fit, cutoff calibrated on 0.01-0.99 (ties toward the lowest); control = E0058 EMA locked (seed 7 look 1439 cutoff 0.52, seed 17 look 1376 cutoff 0.58); the 0.999 tracker minus E0058 raw (seed 7 look 1360 cutoff 0.54, seed 17 look 1305 cutoff 0.54, locked) is reported instead of a raw secondary; descriptive: the 0.999 tracker at its earliest minimum over all 2,881 looks against E0059\'s 0.99 primary state',
             'treatment':'The tracker decay: 0.999 instead of 0.99, the same tracker class and code, read-only on E0059\'s fit whose looks 0-1,440 replay E0058 bitwise (E0059 prefix gate).','seeds':{}}
    G={}; deltas={n:[] for n in ('primary_ema999_minus_E0058_ema','ema999_minus_E0058_raw','ema999_full_minus_E0059_ema_descriptive','ema999_trunc_matched_minus_shuffled')}
    sel_table={}; blocks_by_seed={}; curves_by_seed={}; diag_by_seed={}; tax_arrays={'ema999_trunc':{},'ema999':{},'E0058_ema':{}}; grid_agrees={}; norms_by_seed={}
    def tcurve_med(c,a_,b_): return float(np.median(c[a_:b_+1])) if len(c)>b_ else None
    def f1slope(looks,vals,first,upd,last=None):
        sel=[(l,v) for l,v in zip(looks,vals) if l>=first and (last is None or l<=last)]
        if len(sel)<2: return None,len(sel)
        xs=np.array([l*upd for l,_ in sel],dtype=np.float64); ys=np.array([v for _,v in sel],dtype=np.float64)
        return float(np.polyfit(xs,ys,1)[0]*10000),int(len(xs))
    for seed in SEEDS:
        fs=fit_suf[seed]; C=m.seed_ctx(S,seed,False); dev,target=S.dev,S.target; fdir=E59/str(seed)/('fit'+fs)
        adir={arm:out/str(seed)/(arm+ssuf) for arm in ARMS}; pgp=out/str(seed)/('per_graph'+ssuf+'.json'); assert not pgp.exists()
        for arm in ARMS: adir[arm].mkdir(parents=True,exist_ok=True)
        for rel in ('identity_checks.json','prefix_gate.json','ema999_validation_curve.json','ema_validation_curve.json','selections.json','training_subset_nll.json','free_f1_curve.json','wide_norm_trajectory.json','pre_clip_grad_norm_per_look.json'): v59(fdir/rel)
        for rel in (f'ema999{fs}/checkpoint.pt',f'ema999_trunc{fs}/checkpoint.pt',f'ema{fs}/checkpoint.pt','per_graph'+E59S+'.json',f'ema{E59S}/grid_f1_per_graph_99_thresholds.npy'): v59(E59/str(seed)/rel)
        ident=read(fdir/'identity_checks.json'); pg59=read(fdir/'prefix_gate.json'); assert ident['all_passed'] and pg59['passed']
        loaded={nm:torch.load(E59/str(seed)/(nm+fs)/'checkpoint.pt',weights_only=True,map_location='cpu') for nm in ('ema999_trunc','ema999','ema')}
        models={'E0058_raw':C.ctl58r,'E0058_ema':C.ctl58e}
        for nm in ('ema999_trunc','ema999','ema'):
            mm=C.createB().eval(); mm.load_state_dict(loaded[nm]['model'],strict=True); models[{'ema':'E0059_ema'}.get(nm,nm)]=mm
        arm59=s59['seeds'][str(seed)]['arms']['ema']
        epochs={'E0058_raw':C.ck58r['epoch'],'E0058_ema':C.ck58e['epoch'],'E0059_ema':loaded['ema']['epoch'],'ema999_trunc':loaded['ema999_trunc']['epoch'],'ema999':loaded['ema999']['epoch']}
        scalars={'E0058_raw':C.ck58r['validation_nll'],'E0058_ema':C.ck58e['validation_nll'],'E0059_ema':loaded['ema']['validation_nll'],'ema999_trunc':loaded['ema999_trunc']['validation_nll'],'ema999':loaded['ema999']['validation_nll']}
        locked={'E0058_raw':m.E58_RAW_REF[seed],'E0058_ema':m.E58_EMA_REF[seed],'E0059_ema':(arm59['threshold'],arm59['validation_free_f1'])}
        assert arm59['checkpoint_epoch']==loaded['ema']['epoch']
        archgrid={'E0058_raw':(S.r58,'raw'),'E0058_ema':(S.r58,'ema')}
        archrows={'E0058_raw':read(S.r58/f'{seed}/per_graph.json'),'E0058_ema':read(S.r58/f'{seed}/per_graph.json'),'E0059_ema':rows_of(read(E59/str(seed)/('per_graph'+E59S+'.json')))}; archkey={'E0058_raw':'raw','E0058_ema':'ema','E0059_ema':'ema'}
        for k_,v_ in archrows.items(): assert [r['sample_id'] for r in v_]==[r['sample_id'] for r in S.cohort['validation']],k_
        rows=[{'sample_id':r['sample_id'],'donor_id':S.cohort['validation'][(i-1)%64]['sample_id']} for i,r in enumerate(S.cohort['validation'])]; summaries={}
        for arm in ARMS:
            model=models[arm]; d=adir[arm]; codes=encode(model,dev); assert codes.shape==(64,64,16) and codes.dtype==torch.float32
            C.frozen_equal(model.state_dict(),arm+'_scored')
            val=C.validation(model); ov=C.original_vec(model); torch.testing.assert_close(val,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(val.mean(),torch.tensor(scalars[arm]),rtol=1.3e-6,atol=1e-5)
            baseline.write(d/'selected-validation-callback.json',{'callback_vector_shape':list(val.shape),'vector_max_abs_error':(val-ov).abs().max().item(),'callback_mean':val.mean().item(),'saved_checkpoint_scalar':scalars[arm],'rtol':1.3e-6,'atol':1e-5,'passed':True})
            with torch.no_grad(): residual0=model.residual(encode(model,dev))
            t=time.perf_counter(); Gm=m.grid_pool(S,model,residual0,target,a.pool_workers) if use_pool else m.grid_seq(S,model,residual0,target); gsec=time.perf_counter()-t
            assert Gm.shape==(99,64)   # internal layout (cutoffs x graphs); saved as (64 graphs, 99 cutoffs)
            np.save(d/'grid_f1_per_graph_99_thresholds.npy',np.ascontiguousarray(Gm.T)); G[(seed,arm)]=Gm
            extra={}
            if arm in LOCKED:
                arch_=m.load_grid(archgrid[arm][0]/f'{seed}/{archgrid[arm][1]}/grid_f1_per_graph_99_thresholds.npy') if arm in archgrid else m.load_grid(E59/str(seed)/f'ema{E59S}/grid_f1_per_graph_99_thresholds.npy')
                extra['grid_equals_archived_exactly']=bool(np.array_equal(Gm,arch_)); extra['grid_max_abs_diff_vs_archived']=float(np.abs(Gm-arch_).max()); assert extra['grid_equals_archived_exactly'],arm   # archived grids are 64x99 (E0058, E0059): oriented by shape
                selected={'threshold':locked[arm][0],'validation_free_f1':locked[arm][1]}
            else:
                (d/'calibration').mkdir(exist_ok=True); selected=S.select_threshold(model,codes,target,d/'calibration')
                kg=int(np.argmax(Gm.mean(axis=1))); assert abs(Gm[round(selected['threshold']*100)-1].mean()-selected['validation_free_f1'])<=1e-12,(arm,seed,selected,kg); grid_agrees[(seed,arm)]=round(selected['threshold']*100)==kg+1
            info={'checkpoint_epoch':epochs[arm],**selected,'grid_seconds':gsec,**extra,'conditions':{}}
            for cond,cc in (('matched',codes),('shuffled',codes[S.donor])):
                residual=model.residual(cc)
                with torch.no_grad(): pred=S.rollout(model,residual,selected['threshold'])
                mt=S.metrics(pred.unsqueeze(1),target); valid=baseline.valid_cover(pred); assert valid.all()
                torch.save(pred,d/f'{cond}_cover.pt')
                with torch.no_grad(): regenerated=S.rollout(model,model.residual(cc),selected['threshold'])
                m_alt=S.metrics(pred.unsqueeze(1),S.altered); assert torch.equal(pred,regenerated) and not torch.equal(mt['f1'],m_alt['f1'])   # target substitution changes the score
                if cond=='matched':
                    assert abs(S.pack(mt)['f1']-selected['validation_free_f1'])<=1e-6
                    assert np.array_equal(mt['f1'][:,0].double().numpy(),Gm[round(selected['threshold']*100)-1])
                nll=model.nll(residual,dev[-2],dev[-1])
                if cond=='matched': torch.testing.assert_close(nll,val,rtol=1.3e-6,atol=1e-5)
                info['conditions'][cond]={**S.pack(mt),'mean_teacher_forced_link_nll':nll.double().mean().item(),'valid_ordered_covers':int(valid.sum()),'target_substitution_rescore_changes_f1':True,'altered_target_f1':S.pack(m_alt)['f1']}
                for i,row in enumerate(rows): row.setdefault(arm,{})[cond]={**{k:v[i,0].item() for k,v in mt.items()},'eligible_teacher_forced_link_nll':nll[i].item(),'valid_ordered_cover':valid[i].item()}
            if arm in LOCKED:
                pg_=np.array([rows[i][arm]['matched']['f1'] for i in range(64)]); stored=np.array([r[archkey[arm]]['matched']['f1'] for r in archrows[arm]])
                info['per_graph_max_abs_diff_vs_archived_rows']=float(np.abs(pg_-stored).max()); assert info['per_graph_max_abs_diff_vs_archived_rows']<=1e-6,arm
            S.verify_nll(model,dev); S.verify_nll(model,tuple(p[:m.NPILOT] for p in S.train))
            summaries[arm]=info
        sel_table[seed]={arm:{'look':epochs[arm],'cutoff':summaries[arm]['threshold'],'f1':summaries[arm]['validation_free_f1']} for arm in ('ema999_trunc','ema999','E0058_ema','E0058_raw','E0059_ema')}
        for name,(x,y) in {'primary_ema999_minus_E0058_ema':('ema999_trunc','E0058_ema'),'ema999_minus_E0058_raw':('ema999_trunc','E0058_raw'),'ema999_full_minus_E0059_ema_descriptive':('ema999','E0059_ema')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['ema999_trunc_matched_minus_shuffled'].append([rows[i]['ema999_trunc']['matched']['f1']-rows[i]['ema999_trunc']['shuffled']['f1'] for i in range(64)])
        baseline.write(pgp,rows)
        # diagnostics (E0051's definitions): free versus true-prefix gap and error taxonomy on the selected 0.999 states, E0058's EMA as the reference
        dgA,arrA=m.diagnostics(S,models['ema999_trunc'],summaries['ema999_trunc']['threshold'],seed,out/str(seed)/('diagnostics_ema999_trunc'+ssuf)); baseline.write(out/str(seed)/('diagnostics_ema999_trunc'+ssuf)/'diagnostics_ema999_trunc.json',dgA)
        dgB,arrB=m.diagnostics(S,models['ema999'],summaries['ema999']['threshold'],seed,out/str(seed)/('diagnostics_ema999'+ssuf)); baseline.write(out/str(seed)/('diagnostics_ema999'+ssuf)/'diagnostics_ema999.json',dgB)
        dgC,arrC=m.diagnostics(S,C.ctl58e,m.E58_EMA_REF[seed][0],seed,out/str(seed)/('diagnostics_E0058_ema'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0058_ema'+ssuf)/'diagnostics_E0058_ema.json',dgC)
        diag_by_seed[seed]={'ema999_trunc':dgA,'ema999':dgB,'E0058_ema':dgC}
        for k_,v_ in arrA.items(): tax_arrays['ema999_trunc'].setdefault(k_,[]).append(v_)
        for k_,v_ in arrB.items(): tax_arrays['ema999'].setdefault(k_,[]).append(v_)
        for k_,v_ in arrC.items(): tax_arrays['E0058_ema'].setdefault(k_,[]).append(v_)
        # NLL curves: 0.999 and 0.99 side by side (E0059's fit), against E0058's own curve
        c99=read(fdir/'ema_validation_curve.json'); c999=read(fdir/'ema999_validation_curve.json'); c58=read(S.r58/f'{seed}/fit/ema_validation_curve.json'); sub=read(fdir/'training_subset_nll.json')
        r99,e99,e999=c99['raw_validation_nll_by_epoch'],c99['validation_nll_by_epoch'],c999['validation_nll_by_epoch']; r58,e58=c58['raw_validation_nll_by_epoch'],c58['validation_nll_by_epoch']
        P=m.PREFIX_LOOKS
        def smed(vals,a_,b_):
            v=[x for l,x in zip(sub['looks'],vals) if a_<=l<=b_]; return float(np.median(v)) if v else None
        blocks_by_seed[seed]={f'{a_}-{b_}':{'looks':[a_,b_],'update_range':[a_*m.EVERY,b_*m.EVERY],'raw_dev_nll_median':tcurve_med(r99,a_,b_),'ema099_dev_nll_median':tcurve_med(e99,a_,b_),'ema999_dev_nll_median':tcurve_med(e999,a_,b_),'E0058_raw_dev_nll_median':tcurve_med(r58,a_,b_),'E0058_ema099_dev_nll_median':tcurve_med(e58,a_,b_),'ema999_minus_ema099_median':(tcurve_med(e999,a_,b_)-tcurve_med(e99,a_,b_)) if len(e99)>b_ else None,'training_subset_nll_raw_median':smed(sub['raw_training_subset_nll_by_look'],a_,b_),'training_subset_nll_ema099_median':smed(sub['ema_training_subset_nll_by_look'],a_,b_),'training_subset_nll_ema999_median':smed(sub['ema999_training_subset_nll_by_look'],a_,b_)} for a_,b_ in BLOCKS60}
        blocks_by_seed[seed]['minimum']={'ema999_dev_nll_min_over_looks_0_%d'%P:min(e999[:P+1]),'ema999_min_look_over_looks_0_%d'%P:int(np.argmin(e999[:P+1])),'ema999_dev_nll_min_over_all_looks':min(e999),'ema999_min_look_over_all_looks':int(np.argmin(e999)),'ema099_dev_nll_min_over_looks_0_%d'%P:min(e99[:P+1]),'ema099_min_look_over_looks_0_%d'%P:int(np.argmin(e99[:P+1])),'ema099_dev_nll_min_over_all_looks':min(e99),'ema099_min_look_over_all_looks':int(np.argmin(e99)),'E0058_ema099_dev_nll_min':min(e58),'E0058_ema099_min_look':int(np.argmin(e58)),'ema999_dev_nll_at_look_%d'%P:e999[P],'ema099_dev_nll_at_look_%d'%P:e99[P],'ema999_dev_nll_at_final_look':e999[-1],'ema099_dev_nll_at_final_look':e99[-1],'ema099_equals_E0058_curve_looks_0_%d'%P:e99[:P+1]==e58[:P+1],'raw_equals_E0058_curve_looks_0_%d'%P:r99[:P+1]==r58[:P+1]}
        blocks_by_seed[seed]['note']='inclusive look indices (192 updates apart); development NLL of the saved states on the original 64 development graphs; E0059 looks 0-1,440 equal E0058 bitwise (prefix gate), so the 0.99 and raw curves over those looks are E0058\'s'
        fc=read(fdir/'free_f1_curve.json'); curves_by_seed[seed]={}
        for stname,key in (('raw','raw_mean_dev_free_f1'),('ema099','ema_mean_dev_free_f1'),('ema999','ema999_mean_dev_free_f1')):
            v=fc[key]; k=int(np.argmax(v)); curves_by_seed[seed][stname]={'cutoff_E0058_ema':fc['cutoff'],'max_f1':v[k],'look_of_max':fc['looks'][k],'f1_at_last_look':v[-1],'f1_at_look_0':v[0],'points':len(v),'f1_at_look_%d_if_recorded'%P:(v[fc['looks'].index(P)] if P in fc['looks'] else None)}
        tn=read(fdir/'wide_norm_trajectory.json'); n2=tn['ema999_norm_by_look']
        norms_by_seed[seed]={k_:{'ema999_norm_at_ema999_selected_look_trunc':float(n2[k_][loaded['ema999_trunc']['epoch']]),'ema999_norm_final':float(n2[k_][-1]),'ema999_norm_every_12_looks':[float(x) for x in n2[k_][::12]]} for k_ in n2}
        summary['seeds'][str(seed)]={'arms':summaries,'E0059_prefix_gate':pg59,'E0059_identity_all_passed':ident['all_passed'],'E0059_selections':read(fdir/'selections.json'),'ema999_trunc_selected_epoch':loaded['ema999_trunc']['epoch'],'ema999_selected_epoch':loaded['ema999']['epoch'],'frozen_tensor_checks':C.frozen_log,'nll_blocks':blocks_by_seed[seed],'free_f1_curve_summary':curves_by_seed[seed],'norm_summary':norms_by_seed[seed],'preflight_locked_reference_replay':C.pre['locked_reference_replay'],'diagnostics':diag_by_seed[seed],
                                     'checkpoint_sha256':{'ema999_trunc':sha(E59/str(seed)/('ema999_trunc'+fs)/'checkpoint.pt'),'ema999':sha(E59/str(seed)/('ema999'+fs)/'checkpoint.pt'),'E0059_ema':sha(E59/str(seed)/('ema'+fs)/'checkpoint.pt'),'E0058_ema':m.E58_EMA_CK[seed],'E0058_raw':m.E58_RAW_CK[seed]}}
        baseline.write(summary_path,summary)
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['primary_ema999_minus_E0058_ema']
    summary['selection_table']={str(s):sel_table[s] for s in SEEDS}
    summary['grid_layout']='each grid_f1_per_graph_99_thresholds.npy is saved as (64 graphs, 99 cutoffs), column j = cutoff (j+1)/100; locked arms were compared to the archived 64x99 grids (oriented by shape) and are equal exactly'
    perm=np.random.default_rng(SPLIT_SEED).permutation(64)
    desc={'split_rng_seed':SPLIT_SEED,'half_A':perm[:32].tolist(),'half_B':perm[32:].tolist(),'note':'threshold-only; descriptive, never a decision input; computed from the 99-cutoff per-graph grids of the fixed selected states. control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    locked_ref={'E0058_ema':m.E58_EMA_REF,'E0058_raw':m.E58_RAW_REF,'E0059_ema':{s:(sel_table[s]['E0059_ema']['cutoff'],sel_table[s]['E0059_ema']['f1']) for s in SEEDS}}
    def lockedrow(s_,arm_): return G[(s_,arm_)][round(locked_ref[arm_][s_][0]*100)-1]
    for kind,fn in (('cross_fitted',lambda g: m.crossfit(g,perm)[0]),('leave_one_out',lambda g: m.loo(g)[0])):
        per={arm:{s:fn(G[(s,arm)]) for s in SEEDS} for arm in ARMS}; desc[kind]={}
        for nm,(x,y) in {'primary_ema999_minus_E0058_ema':('ema999_trunc','E0058_ema'),'ema999_minus_E0058_raw':('ema999_trunc','E0058_raw'),'ema999_full_minus_E0059_ema_descriptive':('ema999','E0059_ema')}.items():
            desc[kind][nm]={'control_recalibrated':{f'{x}_mean_f1':float(np.mean([per[x][s].mean() for s in SEEDS])),f'{y}_mean_f1':float(np.mean([per[y][s].mean() for s in SEEDS])),'delta':baseline.bootstrap([per[x][s]-per[y][s] for s in SEEDS])},
                            'control_locked':{f'{x}_mean_f1':float(np.mean([per[x][s].mean() for s in SEEDS])),f'{y}_locked_mean_f1':float(np.mean([lockedrow(s,y).mean() for s in SEEDS])),'delta':baseline.bootstrap([per[x][s]-lockedrow(s,y) for s in SEEDS])}}
    summary['descriptive_selection_corrected']=desc; summary['nll_blocks_by_seed']={str(s):blocks_by_seed[s] for s in SEEDS}; summary['free_f1_curve_summary_by_seed']={str(s):curves_by_seed[s] for s in SEEDS}; summary['norm_summary_by_seed']={str(s):norms_by_seed[s] for s in SEEDS}
    qs=m.qstats
    summary['diagnostics_pooled']={k:{'true_prefix_minus_free_paired_gap':baseline.bootstrap([diag_by_seed[s][k]['prefix']['gap_per_graph'] for s in SEEDS]),'taxonomy_margin_pooled_over_seeds':{k_:qs(np.concatenate(v_)) for k_,v_ in tax_arrays[k].items()}} for k in ('ema999_trunc','ema999','E0058_ema')}
    summary['diagnostics_pooled']['gap_ema999_trunc_minus_E0058_ema']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['ema999_trunc']['prefix']['gap_per_graph'],diag_by_seed[s]['E0058_ema']['prefix']['gap_per_graph'])] for s in SEEDS])
    summary['grid_argmax_threshold_agrees_with_calibration']={f'{k[0]}/{k[1]}':v for k,v in grid_agrees.items()}
    summary['all_checks_passed']=bool(s59['all_checks_passed'] and s59['prefix_gate_passed'] and all(summary['seeds'][str(s)]['E0059_prefix_gate']['passed'] and summary['seeds'][str(s)]['E0059_identity_all_passed'] for s in SEEDS) and (SMOKE or E59_MANIFEST_SHA is not None))
    summary['qualifies']=bool(summary['all_checks_passed'] and q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0)
    summary['total_seconds']=elapsed(); baseline.write(summary_path,summary); print('done',round(elapsed(),1),flush=True)

if __name__=='__main__': main()
