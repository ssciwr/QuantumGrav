"""Provenance helper (not part of the run): builds E0070's sources.
run_experiment.py = E0067/run_experiment.py (12,288-graph pool, fresh stream, split outputs) relabelled E0070, plus E0068's hunks (rate 0.001 set after load_state_dict, first-update ratio gate with the registered tolerance), plus gates against E0067's archived stream files and the E0070 descriptive contrasts.
launch.py, seal.py, verify_seal.py, analysis_extra.py, pipeline.py, check_digests.py = E0068's files relabelled E0070 with E0067's train-extra-03 additions.
Usage: build_runner.py  (rewrites the files next to it)."""
import pathlib, re
H = pathlib.Path(__file__).resolve().parent; X = H.parent

def R(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:120])
    return t.replace(old, new)

def sub_re(t, pat, new, n=1):
    r, c = re.subn(pat, lambda m: new, t, flags=re.S)
    assert c == n, (c, pat[:80]); return r

PLAN = '8a84dc97ba7886e9a2e86efded77d6ad0f5093c67b6eebafea2bb75f90859385'
COMMIT = '6541636372f0d85bef531b3ce13b4bb2b7b30f05'

# ------------------------------------------------------------------ run_experiment.py
t = (X / 'E0067/run_experiment.py').read_text()
t = t.replace('E0067', 'E0070')   # E0067 as a reference record is introduced below, after this relabelling
t = sub_re(t, r'^""".*?"""\n', '''"""E0070: E0065's recipe (31 tensors, Adam, clip max_norm 1,000), RESUMED from E0065's sealed end state (update 276,480, look 1,440), updates 276,481-552,960 (looks 1,441-2,880), with TWO changes relative to E0066, both acting only in the second half: (1) the second half draws from a 12,288-graph pool (E0065's 6,144 rows plus train-extra-03) with a fresh per-seed permutation stream (torch.Generator seeded 20261215+seed, randperm(12288) per pass, 384 batches of 32, duals on even global passes) instead of the continued 6,144-graph stream (E0067's factor); (2) the Adam rate is 0.001 instead of 0.002, set on the single param group right after optimizer.load_state_dict (E0068's factor). Control and matched reference: E0066 EMA (locked); raw secondary: E0066 raw (locked). Selection runs over all 2,881 looks (E0065's sealed curves for looks 0-1,440 and this record's for 1,441-2,880).
Built by build_runner.py from E0067/run_experiment.py (sha 1ec476d5...) plus E0068's rate and first-update-ratio hunks (E0068/run_experiment.py sha 66e7f3be...), gates against E0067's archived stream files, and the descriptive contrasts E0070-E0067, E0070-E0068, E0070-E0065 and the interaction."""
''')
t = R(t, 'PLAN_SHA="3093364420ad312036708c3b62092863b3eccec4e641b71203aea9c07b946020"', 'PLAN_SHA="%s"' % PLAN)
t = R(t, 'LR0=2e-3; LR_CTL=2e-3;', 'LR0=1e-3; LR_LOAD=2e-3; LR_CTL=2e-3;')
t = R(t, 'E66_TOTAL=552960; E66_FIT_SECONDS=15014.282284167013\n',
 'E66_TOTAL=552960; E66_FIT_SECONDS=15014.282284167013\n'
 "RATIO_TOL=1e-5   # registered first-update ratio tolerance: relative 1e-5 plus one float32 ulp of the parameter\n"
 "E67_MANIFEST='4757bc3d0c2e57c8c6407694fc1105c7d431b10a90feb976f7f2d545ffaf78f5'; E68_MANIFEST='2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b'\n"
 "E67_TRACE_SHA={7:'3263a1bfbbc210d8ba2dcd0416f290b1cf948d379361b168ab8eb307147ed8d1',17:'2da6c72b5899ed11709e486e8170236cca2c73ff981fd785aa0126f4cfa25915'}; E67_PPO_SHA={7:'098e6b5a52b81be795b1dc9f6445be1d92b57781e65e9257df547a40c19cb9a5',17:'f8d3ad5ab2be1f1a4347c000b1b275ae544ba34ef003aa1b6561078243049c09'}\n"
 "E67_EMA_EP={7:2795,17:2566}; E67_EMA_REF={7:(.58,0.9575854493305087),17:(.64,0.9576630871742964)}; E67_EMA_CK_PREFIX={7:'84598bbd',17:'75b88662'}\n"
 "E68_EMA_EP={7:2777,17:2842}; E68_EMA_REF={7:(.65,0.958536327816546),17:(.63,0.9597413558512926)}; E68_EMA_CK_PREFIX={7:'ff3416c9',17:'f4994bf8'}\n")

# fit_pool: resume_lr (E0068's only scientific hunk; applied on both resume branches)
t = R(t, 'resume=None,clip=None,snap=None):\n    e0002=S.e0002', 'resume=None,clip=None,snap=None,resume_lr=None):\n    e0002=S.e0002')
t = R(t, "        optimizer.load_state_dict(resume['adam']); torch.set_rng_state(resume['global_rng_state'].clone())\n        order=torch.Generator",
 "        optimizer.load_state_dict(resume['adam'])\n        if resume_lr is not None:\n            for g_ in optimizer.param_groups: g_['lr']=resume_lr   # E0070's rate change: the loaded E0065 state restores 0.002; the segment runs at 0.001\n        torch.set_rng_state(resume['global_rng_state'].clone())\n        order=torch.Generator")
t = R(t, "    elif resume:\n        optimizer.load_state_dict(resume['adam']); torch.set_rng_state(resume['global_rng_state'].clone()); order.set_state",
 "    elif resume:\n        optimizer.load_state_dict(resume['adam'])\n        if resume_lr is not None:\n            for g_ in optimizer.param_groups: g_['lr']=resume_lr\n        torch.set_rng_state(resume['global_rng_state'].clone()); order.set_state")
t = R(t, 'resume=None,sub=False,curve_cut2=None,snap=None):', 'resume=None,sub=False,curve_cut2=None,snap=None,resume_lr=LR0):')
t = R(t, 'boundary_check=boundary_check,resume=resume,clip=(CLIP_CTL if control else S_CLIP),snap=snap_w or None)', 'boundary_check=boundary_check,resume=resume,clip=(CLIP_CTL if control else S_CLIP),snap=snap_w or None,resume_lr=resume_lr)')

# loaded-state gate: the loaded optimizer carries E0065's rate 0.002
t = R(t, "len(ad['param_groups'][0]['params'])==31 and ad['param_groups'][0]['lr']==LR0 and ad['param_groups'][0]['weight_decay']==0", "len(ad['param_groups'][0]['params'])==31 and ad['param_groups'][0]['lr']==LR_LOAD and ad['param_groups'][0]['weight_decay']==0")

# archived E0067 stream files (plan digests; also manifest-verified in setup)
t = R(t, 'def regen_stream(seed,passes):', '''def e67_stream_files(S,seed):
    """E0067's archived stream files for this seed: batch trace (updates 276,481-552,960) as an int array, per-update orientation string, per-pass orientation record. Digests of the trace and per-pass files are the plan's."""
    if seed in S.e67_stream_cache: return S.e67_stream_cache[seed]
    base=S.r67/str(seed)/'fit'; assert sha(base/'actual_update_trace.json')==E67_TRACE_SHA[seed] and sha(base/'per_pass_orientation.json')==E67_PPO_SHA[seed],('E0067 stream file digests',seed)
    tr=read(base/'actual_update_trace.json'); assert tr['first_update']==E65_TOTAL+1 and tr['optimizer_steps_in_segment']==E65_TOTAL
    arr=np.array(tr['batches'],dtype=np.int64); del tr; assert arr.shape==(E65_TOTAL,BATCH)
    src=read(base/'batch_source_log.json'); assert src['first_update']==E65_TOTAL+1 and len(src['sources_by_update'])==E65_TOTAL
    ppo=read(base/'per_pass_orientation.json'); assert ppo['first_global_pass_1based']==1441 and ppo['passes_in_segment']==720 and len(ppo['orientation_by_global_pass_1based'])==720
    S.e67_stream_cache[seed]=(arr,src['sources_by_update'],ppo); return S.e67_stream_cache[seed]

def regen_stream(seed,passes):''')

# first-update ratio gate (E0068's, with the scheduled batch taken from E0067's archived trace)
ratio = '''def first_update_ratio_gate(S,C,es):
    """First-update ratio gate: from E0065's loaded end state take update 276,481 twice on its scheduled batch (E0067's archived trace, first entry), once at 0.001 (the E0070 setting) and once, on a separate copy, at 0.002 (E0066's rate). The Adam moments and step counts after the step must be bitwise equal between the two, and every element's parameter change at 0.001 must be 0.5 times the change at 0.002 within relative 1e-5 plus one float32 ulp of the parameter (registered in the plan). Records the maximum deviation."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view; sched=e67_stream_files(S,C.seed)[0][0].tolist()
    R1=run_fit(S,C,view,E65_TOTAL+1,zero,optimizer_factory=adam_factory,every=1,resume=es,resume_lr=LR0)
    R2=run_fit(S,C,view,E65_TOTAL+1,zero,optimizer_factory=adam_factory,every=1,resume=es,resume_lr=LR_LOAD)
    e1,e2=R1.st['end_state'],R2.st['end_state']; ad1,ad2=e1['adam'],e2['adam']
    mom_eq=set(ad1['state'])==set(ad2['state']) and len(ad1['state'])==NPARAMS and all(set(ad1['state'][k])==set(ad2['state'][k]) and all(torch.equal(ad1['state'][k][n],ad2['state'][k][n]) for n in ad1['state'][k]) for k in ad1['state'])
    steps1=sorted({int(v['step']) for v in ad1['state'].values()}); steps2=sorted({int(v['step']) for v in ad2['state'].values()})
    per={}; worst_l2=0.0; worst_ratio=0.0; all_ok=True
    for n in C.names:
        p0=es['raw'][n].double(); p1=e1['raw'][n].double(); p2=e2['raw'][n].double(); d1=p1-p0; d2=p2-p0
        dev=(d1-0.5*d2).abs(); bound=RATIO_TOL*d2.abs()+2.0**-23*torch.maximum(p0.abs(),torch.maximum(p1.abs(),p2.abs()))
        l2=float(torch.linalg.norm(d1-0.5*d2)/torch.linalg.norm(d2)) if float(torch.linalg.norm(d2))>0 else 0.0
        r=float((dev/bound.clamp_min(1e-300)).max()); ok=bool((dev<=bound).all())
        per[n]={'relative_l2_deviation':l2,'max_deviation_over_bound':r,'within_bound':ok,'max_abs_change_at_0.002':float(d2.abs().max()),'elements_with_nonzero_change':int((d2!=0).sum().item()),'numel':int(d2.numel())}; worst_l2=max(worst_l2,l2); worst_ratio=max(worst_ratio,r); all_ok=all_ok and ok
    pg1,pg2=ad1['param_groups'],ad2['param_groups']
    chk={'adam_moments_and_step_counts_bitwise_equal_between_the_two_rates':bool(mom_eq),'adam_step_counts_276481_both':steps1==[E65_TOTAL+1]==steps2,
         'lr_log_0.001_and_0.002':R1.lrlog.lrs==[[LR0]] and R2.lrlog.lrs==[[LR_LOAD]],'optimizer_after_load_one_group_31_tensors_lr_0.001_zero_decay_betas_eps_unchanged':len(pg1)==1 and len(pg1[0]['params'])==31 and pg1[0]['lr']==LR0 and pg1[0]['weight_decay']==0 and tuple(pg1[0]['betas'])==(0.9,0.999) and pg1[0]['eps']==1e-8,
         'comparison_copy_group_lr_0.002':len(pg2)==1 and pg2[0]['lr']==LR_LOAD,'clip_max_norm_1000_both':R1.result['clip_max_norm_used']==1000==R2.result['clip_max_norm_used'],
         'same_scheduled_batch_equal_E0067_archived_trace_update_276481':R1.trace[-1]==sched==R2.trace[-1],'pre_clip_grad_norm_bitwise_equal':R1.result['pre_clip_grad_norms']==R2.result['pre_clip_grad_norms'],
         'parameter_change_ratio_0.5_within_1e-5_plus_one_float32_ulp_all_tensors':bool(all_ok),'frozen_tensors_unchanged':all(torch.equal(e1['raw'][k],es['raw'][k]) for k in es['raw'] if k not in C.names)}
    chk['passed']=all(chk.values()); chk['seed']=C.seed; chk['max_relative_l2_deviation_over_tensors']=worst_l2; chk['max_deviation_over_bound_over_tensors']=worst_ratio; chk['tolerance_relative']=RATIO_TOL; chk['tolerance_absolute']='one float32 ulp of the parameter (2^-23 * max |p|, computed in float64)'; chk['per_tensor']=per
    return chk

def resume_gate(S,C,odir,es):'''
t = R(t, 'def resume_gate(S,C,odir,es):', ratio)
# resume gate: scratch state outside the attempt directory (nothing is deleted under the attempt directory); archived-trace check
t = R(t, "    path=odir/'resume_gate_state_96.pt'; torch.save(B1.st['end_state'],path)", "    import tempfile; scratch=tempfile.TemporaryDirectory(prefix='e0070-resume-gate-'); path=Path(scratch.name)/'resume_gate_state_96.pt'; torch.save(B1.st['end_state'],path)")
t = R(t, "    path.unlink()   # the 96-update interim state is a gate scratch file, not an artifact\n", "    scratch.cleanup()   # the 96-update interim state is a gate scratch file in the system temp area, outside the attempt directory, not an artifact\n")
t = R(t, "    t59=regen_stream(C.seed,1)[0][:192]; s59='O'*192\n", "    t59=regen_stream(C.seed,1)[0][:192]; s59='O'*192; a67,s67_,p67_=e67_stream_files(S,C.seed)\n")
t = R(t, "'orientation_updates_276481_to_276672_all_original_pass_1441':srcA==s59,", "'orientation_updates_276481_to_276672_all_original_pass_1441':srcA==s59,'stream_updates_276481_to_276672_equal_E0067_archived_trace_prefix':bool(np.array_equal(atr,a67[:192])),'orientation_updates_276481_to_276672_equal_E0067_archived_log_prefix':srcA==s67_[:192],")
t = R(t, "'state_file']=path.name\n", "'state_file']=path.name+' (system temp scratch, cleaned up)'\n") if "'state_file']=path.name\n" in t else R(t, "chk['state_file']=path.name", "chk['state_file']=path.name+' (system temp scratch, cleaned up)'")
# full pool gate: archived-trace equality for passes 1,441 and 1,442
t = R(t, "    flip=lambda x: x.flip(-1).flip(-2).transpose(-1,-2)\n    duals_all_rows", "    a67,s67_,p67_=e67_stream_files(S,C.seed); flat_flags=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in R.flags)\n    flip=lambda x: x.flip(-1).flip(-2).transpose(-1,-2)\n    duals_all_rows")
t = R(t, "'learning_rate_constant':all(x==[LR0] for x in R.lrlog.lrs) and len(R.lrlog.lrs)==GU and", "'updates_276481_to_277248_equal_first_768_entries_of_E0067_archived_trace':bool(np.array_equal(seg,a67[:2*PB])),'batch_indices_and_orientations_of_updates_276481_to_276864_equal_E0067_archived_first_384_entries':bool(np.array_equal(seg[:PB],a67[:PB])) and flat_flags[:PB]==s67_[:PB]=='O'*PB,'orientation_updates_276481_to_277248_equal_E0067_archived_log_prefix_and_per_pass_orientation':flat_flags==s67_[:2*PB] and p67_['orientation_by_global_pass_1based'][:2]==['original','dual'],'learning_rate_constant_0.001':all(x==[LR0] for x in R.lrlog.lrs) and LR0==1e-3 and len(R.lrlog.lrs)==GU and")
t = R(t, "'learning_rate_constant')\n    return {'seed':C.seed,'checks':chk,'passed':all(chk[k] for k in req)", "'updates_276481_to_277248_equal_first_768_entries_of_E0067_archived_trace','batch_indices_and_orientations_of_updates_276481_to_276864_equal_E0067_archived_first_384_entries','orientation_updates_276481_to_277248_equal_E0067_archived_log_prefix_and_per_pass_orientation','learning_rate_constant_0.001')\n    return {'seed':C.seed,'checks':chk,'passed':all(chk[k] for k in req)")

# setup: register E0067 and E0068 sealed archives (manifest-verified), stream files, EMA checkpoints and grids
setup_add = '''    S.r67=root/'E0067/attempt-01'; reg(S.r67,S.r67/'artifact-manifest.json',E67_MANIFEST,'E0067'); verify(S.r67/'summary.json'); e67_all=read(S.r67/'summary.json'); assert e67_all['all_checks_passed'] is True and e67_all['experiment_id']=='E0067'; S.e67sum=e67_all
    S.r68=root/'E0068/attempt-01'; reg(S.r68,S.r68/'artifact-manifest.json',E68_MANIFEST,'E0068'); verify(S.r68/'summary.json'); e68_all=read(S.r68/'summary.json'); assert e68_all['all_checks_passed'] is True and e68_all['experiment_id']=='E0068'; S.e68sum=e68_all
    S.e67_stream_cache={}; S.e67_ck_sha={}; S.e68_ck_sha={}
    for s_ in SEEDS:
        for rid_,rt_,sm_,CKP_,REF_,EP_,ckd_ in (('E0067',S.r67,e67_all,E67_EMA_CK_PREFIX,E67_EMA_REF,E67_EMA_EP,S.e67_ck_sha),('E0068',S.r68,e68_all,E68_EMA_CK_PREFIX,E68_EMA_REF,E68_EMA_EP,S.e68_ck_sha)):
            ckd_[s_]=verify(rt_/f'{s_}/ema/checkpoint.pt'); assert ckd_[s_].startswith(CKP_[s_]),(rid_,'EMA checkpoint',s_)
            assert load_grid(rt_/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(rt_/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy')
            row=sm_['seeds'][str(s_)]['arms']['ema']; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-12,(rid_,'ema',s_)
            for rel in (f'{s_}/per_graph.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/training_subset_nll.json'): verify(rt_/rel)
        for rel in (f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/per_pass_orientation.json',f'{s_}/fit/batch_source_log.json'): verify(S.r67/rel)
        assert sha(S.r67/f'{s_}/fit/actual_update_trace.json')==E67_TRACE_SHA[s_] and sha(S.r67/f'{s_}/fit/per_pass_orientation.json')==E67_PPO_SHA[s_],('E0067 stream file digests (plan)',s_)
    assert abs(np.mean([E67_EMA_REF[s][1] for s in SEEDS])-0.9576243)<1e-6 and abs(np.mean([E68_EMA_REF[s][1] for s in SEEDS])-0.9591389)<1e-6
'''
t = R(t, "    S.r54=root/'E0054/attempt-01'; assert", setup_add + "    S.r54=root/'E0054/attempt-01'; assert")
t = R(t, "'E0065':E65_MANIFEST}\n    summary={", "'E0065':E65_MANIFEST,'E0067':E67_MANIFEST,'E0068':E68_MANIFEST}\n    summary={")

# fit stage: exact equality of the segment stream with E0067's archived files (digests in the plan; prefix only in the smoke test)
t = R(t, "        regtrace,_perms=regen_stream(seed,PASS_SEG)\n", "        regtrace,_perms=regen_stream(seed,PASS_SEG); a67,s67_,p67_=e67_stream_files(S,seed)\n")
t = R(t, "'segment_batch_trace_equals_independently_regenerated_stream_seed_20261215_plus_seed_720_passes':", "'segment_batch_trace_equals_E0067_archived_trace_exactly':bool(np.array_equal(np.array(seg_trace,dtype=np.int64),a67[:len(seg_trace)])) and (SMOKE or len(seg_trace)==a67.shape[0]),'segment_trace_file_sha256_equals_plan_E0067_digest':SMOKE or sha(fitdir/'actual_update_trace.json')==E67_TRACE_SHA[seed],'segment_per_pass_orientation_file_sha256_equals_plan_E0067_digest':SMOKE or sha(fitdir/'per_pass_orientation.json')==E67_PPO_SHA[seed],'segment_per_pass_orientation_list_equals_E0067_archived':read(fitdir/'per_pass_orientation.json')['orientation_by_global_pass_1based']==p67_['orientation_by_global_pass_1based'][:PASS_SEG] and (SMOKE or PASS_SEG==720),'segment_orientation_log_equals_E0067_archived_batch_source_log':src_str==s67_[:SEG_UPDATES] and (SMOKE or len(src_str)==len(s67_)),'segment_batch_trace_equals_independently_regenerated_stream_seed_20261215_plus_seed_720_passes':")

# analysis: E0067 and E0068 reference blocks, descriptive contrasts, interaction
t = R(t, "refv={'E0065':{},'E0066':{}}", "refv={'E0065':{},'E0066':{},'E0067':{},'E0068':{}}")
t = R(t, "for nm_,rt_,REF_,sf_ in (('E0065',S.r65,E65_EMA_REF,''),):", "for nm_,rt_,REF_,sf_ in (('E0065',S.r65,E65_EMA_REF,''),('E0067',S.r67,E67_EMA_REF,''),('E0068',S.r68,E68_EMA_REF,'')):")
blocks_add = '''        for rid_,rt_ in (('E0067',S.r67),('E0068',S.r68)):   # descriptive references from the sealed archives (verified in setup)
            cvx=read(rt_/f'{seed}/fit/ema_validation_curve.json'); rx,ex=cvx['raw_validation_nll_by_epoch'],cvx['validation_nll_by_epoch']; assert len(rx)==len(ex)==E66_TOTAL//EVERY+1; rx,ex=rx[:NLOOK],ex[:NLOOK]   # the reference curves are 2,881 looks long; the smoke test uses a shorter segment
            tx=t65+tcurve(rt_/f'{seed}/fit/ema_selected_internal/learning_curve.csv'); sbx=read(rt_/f'{seed}/fit/training_subset_nll.json'); slx=sub65['looks']+sbx['looks']; srx=sub65['raw_training_subset_nll_by_look']+sbx['raw_training_subset_nll_by_look']; sex=sub65['ema_training_subset_nll_by_look']+sbx['ema_training_subset_nll_by_look']
            for a_,b_ in BLOCKS: blocks[seed][f'{a_}-{b_}'].update({f'{rid_}_raw_dev_nll_median':med(rx,a_,b_),f'{rid_}_ema_dev_nll_median':med(ex,a_,b_),f'{rid_}_train_loss_median':med(tx,a_,b_),f'{rid_}_training_subset_nll_raw_median':smed(slx,srx,a_,b_),f'{rid_}_training_subset_nll_ema_median':smed(slx,sex,a_,b_)})
            blocks[seed]['minimum'].update({f'{rid_}_raw_dev_nll_min':min(rx),f'{rid_}_raw_min_look':int(np.argmin(rx)),f'{rid_}_ema_dev_nll_min':min(ex),f'{rid_}_ema_min_look':int(np.argmin(ex))})
'''
t = R(t, "        blocks[seed]['note']='inclusive look indices", blocks_add + "        blocks[seed]['note']='inclusive look indices")
contr = '''    ref67={s_:refv['E0067'][s_] for s_ in SEEDS}; ref68={s_:refv['E0068'][s_] for s_ in SEEDS}
    summary['descriptive_interaction_E0070_minus_E0067_minus_E0068_plus_E0066']=desc_contrast('E0070-E0067-E0068+E0066',[e67[s_]-ref67[s_]-ref68[s_]+e66r[s_] for s_ in SEEDS],'Interaction of the pool factor and the rate factor (2 x 2 at fixed start, budget and recipe), EMA at each record\\'s own selected look and cutoff, against 0 (additive). The additive prediction for the primary is +0.003579 over E0066 (E0067 +0.001032 plus E0068 +0.002547)')
    summary['descriptive_E0070_minus_E0067']=desc_contrast('E0070-E0067',[e67[s_]-ref67[s_] for s_ in SEEDS],'The rate effect (0.001 vs 0.002) on the 12,288-graph pool, against E0068\\'s +0.002547 on the 6,144-graph pool')
    summary['descriptive_E0070_minus_E0068']=desc_contrast('E0070-E0068',[e67[s_]-ref68[s_] for s_ in SEEDS],'The pool effect (12,288 vs 6,144 graphs) at rate 0.001, against E0067\\'s +0.001032 at rate 0.002')
    summary['reference_E0067_E0068']={'E0067_manifest_sha256':E67_MANIFEST,'E0068_manifest_sha256':E68_MANIFEST,'E0067_ema_refs':{str(k):list(v) for k,v in E67_EMA_REF.items()},'E0068_ema_refs':{str(k):list(v) for k,v in E68_EMA_REF.items()},'E0067_ema_checkpoint_sha256':{str(k):v for k,v in S.e67_ck_sha.items()},'E0068_ema_checkpoint_sha256':{str(k):v for k,v in S.e68_ck_sha.items()},'E0067_ema_f1_mean':float(np.mean([ref67[s_].mean() for s_ in SEEDS])),'E0068_ema_f1_mean':float(np.mean([ref68[s_].mean() for s_ in SEEDS])),'registered_reference_values':{'additive_prediction_primary_over_E0066':0.003579,'E0066_minus_E0065':0.002688,'E0067_minus_E0065':0.003721,'E0068_minus_E0065':0.005235,'E0066_ema_minus_own_raw':0.003750,'E0067_ema_minus_own_raw':0.003620,'E0068_ema_minus_own_raw':0.001988,'E0067_minus_E0066':0.001032,'E0068_minus_E0066':0.002547,'source':'E0070 plan'}}
'''
t = R(t, "    summary['reference_E0066']={'note':", contr + "    summary['reference_E0066']={'note':")
# treatment / primary text
t = sub_re(t, r"'treatment':'E0065 recipe \(31 tensors in one Adam group at a constant 0\.002.*?differs only in the second-half pool and stream \(6,144 graphs, continued stream\)'", "'treatment':'E0065 recipe (31 tensors in one Adam group, zero weight decay, EMA 0.99, clip max_norm 1,000) at 552,960 updates: E0065 sealed end state (update 276,480, look 1,440, Adam rate 0.002) is loaded, the single param group rate is set to 0.001, and updates 276,481-552,960 (looks 1,441-2,880) are run at the constant rate 0.001 on a 12,288-graph pool (E0065 rows plus train-extra-03) with the fresh per-seed stream torch.Generator seeded 20261215+seed, randperm(12288) per pass of 384 batches of 32 (global passes 1,441-2,160, duals on even global passes); the control and matched reference E0066 differs only in the second-half rate (0.002) and pool/stream (6,144 graphs, continued stream)'")
t = R(t, "descriptive (never used for selection or promotion): E0070-E0065", "descriptive (never used for selection or promotion): E0070-E0065, E0070-E0067, E0070-E0068 and the interaction")
t = R(t, "against E0066 - E0065 = +0.002688 on the 6,144-graph pool'", "against E0066 - E0065 = +0.002688, E0067 - E0065 = +0.003721 and E0068 - E0065 = +0.005235'")
t = R(t, "the second half on the 12,288-graph pool, against", "the whole second half (12,288-graph pool at rate 0.001), against")
# first-update ratio gate wiring (preflight call, score-stage read-back, summary, all_checks_passed)
t = R(t, "            rgt[seed]=resume_gate(S,C,pdir/str(seed),es);", "            frg=first_update_ratio_gate(S,C,es); baseline.write(pdir/str(seed)/'first_update_ratio_gate.json',frg); print('first-update ratio gate seed',seed,frg['passed'],'max rel L2 dev',frg['max_relative_l2_deviation_over_tensors'],'max dev/bound',frg['max_deviation_over_bound_over_tensors'],flush=True)\n            if not frg['passed']: raise SystemExit('FIRST UPDATE RATIO GATE FAILED '+json.dumps({k:v for k,v in frg.items() if k!='per_tensor' and (v is False or k=='passed')}))\n            rgt[seed]=resume_gate(S,C,pdir/str(seed),es);")
t = R(t, "    rsg=rg('resume_gate.json'); assert all(v['passed'] for v in rsg.values())\n", "    rsg=rg('resume_gate.json'); assert all(v['passed'] for v in rsg.values())\n    frg={str(s_):{k:v for k,v in read(pdir/str(s_)/'first_update_ratio_gate.json').items() if k!='non_evidential'} for s_ in SEEDS}; assert all(v['passed'] for v in frg.values())\n")
t = R(t, "'full_pool_gate':fpg,", "'first_update_ratio_gate':frg,'full_pool_gate':fpg,")
t = R(t, "and all(v['passed'] for v in rsg.values()) and all(v['passed'] for v in fpg.values())", "and all(v['passed'] for v in rsg.values()) and all(v['passed'] for v in frg.values()) and all(v['passed'] for v in fpg.values())")
(H / 'run_experiment.py').write_text(t)

# ------------------------------------------------------------------ launcher, sealer, verifier, analysis, digests, pipeline (from E0068, relabelled)
def from68(name):
    return (X / 'E0068' / name).read_text().replace('E0068', 'E0070')

l = from68('launch.py')
l = R(l, "BASE_COMMIT = '35036d6128e0375f626be1190c1ad6c20d6d061d'", "BASE_COMMIT = '%s'" % COMMIT)
l = R(l, "LAUNCH_COMMIT = '35036d6128e0375f626be1190c1ad6c20d6d061d'   # launch commit named by the assignment (HEAD when the worker started)", "LAUNCH_COMMIT = '%s'   # launch commit named by the assignment" % COMMIT)
l = R(l, "PLAN_SHA = 'ebadf28869672d6cdbc872f0b402d3c3c098571768b094d092d07864729d40c0'", "PLAN_SHA = '%s'" % PLAN)
l = R(l, "DATA2 = ARCHIVE / 'data/train-extra-02'\n", "DATA2 = ARCHIVE / 'data/train-extra-02'\nDATA3 = ARCHIVE / 'data/train-extra-03'\n")
l = R(l, "ARCHIVE/'E0065/attempt-01/artifact-manifest.json',", "ARCHIVE/'E0065/attempt-01/artifact-manifest.json', ARCHIVE/'E0067/attempt-01/artifact-manifest.json', ARCHIVE/'E0068/attempt-01/artifact-manifest.json', HERE.parent/'E0068/plan.md', HERE.parent/'E0068/run_experiment.py', HERE.parent/'E0068/launch.py', HERE.parent/'E0068/seal.py', HERE.parent/'E0068/verify_seal.py', HERE.parent/'E0068/pipeline.py', HERE.parent/'E0068/result.md', ARCHIVE/'E0067/attempt-01/7/fit/actual_update_trace.json', ARCHIVE/'E0067/attempt-01/17/fit/actual_update_trace.json', ARCHIVE/'E0067/attempt-01/7/fit/per_pass_orientation.json', ARCHIVE/'E0067/attempt-01/17/fit/per_pass_orientation.json', ARCHIVE/'E0054/attempt-01/artifact-manifest.json', ARCHIVE/'E0039/attempt-01/artifact-manifest.json', HERE.parent/'E0054/run_experiment.py', HERE.parent/'E0054/plan.md',")
l = R(l, "    assert probe.read_bytes()==payload; probe.unlink()  # create, write, fsync, read-back, remove (own probe file only)", "    assert probe.read_bytes()==payload   # create, write, fsync, read-back; the probe file is left in place (nothing is deleted under the attempt directory)")
l = R(l, "locks_extra=[DATA2/'artifact-manifest.json',DATA2/'links.bin'] if", "locks_extra=[DATA2/'artifact-manifest.json',DATA2/'links.bin',DATA3/'artifact-manifest.json',DATA3/'links.bin'] if")
l = R(l, "HERE/'pipeline.py',HERE/'build_runner.py']", "HERE/'pipeline.py',HERE/'build_runner.py',HERE/'check_digests.py']")
l = R(l, "'--data2-manifest-sha='+sha(DATA2/'artifact-manifest.json'),'--start-epoch='", "'--data2-manifest-sha='+sha(DATA2/'artifact-manifest.json'),'--data-dir3='+str(DATA3),'--data3-manifest-sha='+sha(DATA3/'artifact-manifest.json'),'--start-epoch='")
l = R(l, "    for seed in (7,17): assert json.loads((p/str(seed)/'first_update_ratio_gate.json').read_text())['passed']\n", "    for seed in (7,17): assert json.loads((p/str(seed)/'first_update_ratio_gate.json').read_text())['passed'] and json.loads((p/str(seed)/'cache_prefix_gate.json').read_text())['passed']\n")
(H / 'launch.py').write_text(l)

s = from68('seal.py')
s = R(s, "EXPECTED_PLAN='ebadf28869672d6cdbc872f0b402d3c3c098571768b094d092d07864729d40c0'", "EXPECTED_PLAN='%s'" % PLAN)
s = R(s, "BASE_COMMIT='35036d6128e0375f626be1190c1ad6c20d6d061d'", "BASE_COMMIT='%s'\nEXPECTED_DATA3_MANIFEST='0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725'\nEXPECTED_E67_MANIFEST='4757bc3d0c2e57c8c6407694fc1105c7d431b10a90feb976f7f2d545ffaf78f5'\nEXPECTED_E68_MANIFEST='2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b'" % COMMIT)
s = R(s, "LAUNCH_COMMIT='35036d6128e0375f626be1190c1ad6c20d6d061d'", "LAUNCH_COMMIT='%s'" % COMMIT)
s = R(s, "    assert sha(e33/'artifact-manifest.json')==EXPECTED_E33_MANIFEST\n", "    d3=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/train-extra-03')\n    assert sha(d3/'artifact-manifest.json')==EXPECTED_DATA3_MANIFEST==summary['data3_manifest_sha256']\n    for x in json.loads((d3/'artifact-manifest.json').read_text())['artifacts']:\n        p=d3/x['path']; assert p.stat().st_size==x['size_bytes'] and sha(p)==x['sha256']\n    assert sha(e33/'artifact-manifest.json')==EXPECTED_E33_MANIFEST\n")
s = R(s, "('E0066',EXPECTED_E66_MANIFEST)):", "('E0066',EXPECTED_E66_MANIFEST),('E0067',EXPECTED_E67_MANIFEST),('E0068',EXPECTED_E68_MANIFEST),('E0054','d9ce367545e73d90015f9ffa2d20ce5a356ff4067872ada85cc9a97f06223257'),('E0039','15176a67cc3030c36963c101546ec2ee94a6b7330eedea32ee84063d1fa111db')):")
s = R(s, "'data2_manifest_sha256':summary['data2_manifest_sha256'],\n        'runner'", "'data2_manifest_sha256':summary['data2_manifest_sha256'],'data3_manifest_sha256':summary['data3_manifest_sha256'],\n        'runner'")
s = R(s, "'new_training_data_manifest_sha256':summary['data2_manifest_sha256'],", "'new_training_data_manifest_sha256':summary['data2_manifest_sha256'],'train_extra_03_manifest':str(d3/'artifact-manifest.json'),'train_extra_03_manifest_sha256':EXPECTED_DATA3_MANIFEST,'control_E0067_manifest_sha256':EXPECTED_E67_MANIFEST,'control_E0068_manifest_sha256':EXPECTED_E68_MANIFEST,")
(H / 'seal.py').write_text(s)

(H / 'verify_seal.py').write_text(from68('verify_seal.py'))
(H / 'analysis_extra.py').write_text(from68('analysis_extra.py'))

d = from68('check_digests.py')
d = R(d, "for e in ('E0061','E0062','E0063','E0064','E0065','E0066','E0067')}", "for e in ('E0061','E0062','E0063','E0064','E0065','E0066','E0067','E0068')}")
d = R(d, "(('DATA01_MANIFEST','train-extra-01'),('DATA02_MANIFEST','train-extra-02')):", "(('DATA01_MANIFEST','train-extra-01'),('DATA02_MANIFEST','train-extra-02'),('DATA03_MANIFEST','train-extra-03')):")
d = R(d, "re.search(nm+r'\\s*=\\s*\"([0-9a-f]{64})\"',src)", "re.search(nm+r'\\s*=\\s*[\"\\']([0-9a-f]{64})[\"\\']',src)")
(H / 'check_digests.py').write_text(d)

p = from68('pipeline.py')
p = R(p, "- plan SHA-256 `ebadf28869672d6cdbc872f0b402d3c3c098571768b094d092d07864729d40c0`; base and launch commit `35036d6128e0375f626be1190c1ad6c20d6d061d`", "- plan SHA-256 `%s`; base and launch commit `%s`" % (PLAN, COMMIT))
p = R(p, "if k.startswith('descriptive_E0070_minus') or k == 'reference_E0066'", "if k.startswith('descriptive_') or k in ('reference_E0066', 'reference_E0067_E0068')")
p = R(p, "('loaded_state_gate', 'resume_gate', 'full_pool_gate', 'pool_gate', 'dual_checks', 'closure_input_gate')", "('loaded_state_gate', 'resume_gate', 'full_pool_gate', 'pool_gate', 'dual_checks', 'closure_input_gate')")
(H / 'pipeline.py').write_text(p)
print('built', [f.name for f in sorted(H.glob('*.py'))])
