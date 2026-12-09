"""Provenance helper (not part of the run): builds E0071's sources from E0070's (source digests asserted below).
run_experiment.py = E0070/run_experiment.py relabelled E0071 and resumed from E0070's sealed end state (update 552,960, look 2,880): updates 552,961-829,440, looks 2,881-4,320, rate 0.001 asserted (not set), the loaded stream generator, permutation, position and pass counter kept; the first-update ratio gate and every gate against E0067's archived trace removed; stream gates against an independent regeneration (fresh generator, 720 passes advanced, then passes 721-1,440); 4,321-look bookkeeping; truncation arm at E0070's sealed selections; resume-gate scratch states under the attempt's preflight directory (no tempfile, nothing deleted); the plan's descriptive outputs.
launch.py, seal.py, verify_seal.py, analysis_extra.py, pipeline.py, check_digests.py = E0070's files relabelled E0071 with the E0070 references added and the ratio gate removed.
Usage: build_runner.py  (rewrites the files next to it)."""
import hashlib, pathlib, re
H = pathlib.Path(__file__).resolve().parent; X = H.parent
PLAN = '51fc83245591c6def55a25cadf00f6ad91e8e2282650700f50b4bb2079571e7a'
COMMIT = '474393aafd67b4d203d2b78ca6cc88faefcdaf7f'
SRC = {'run_experiment.py': 'abb720ef76c8f7ddf49f2b295508cf4cb7ea6070091f6bde4a0fc9f8a7b6582b', 'pipeline.py': 'f86f2d3f220dddf74fed9bd67f727d16b46f005bab9fe0425563f10fdf71f0f7', 'launch.py': '738bd920e9bc05d3374fef751af169b41b87fa96aed047c10eae24f831082ea1', 'seal.py': '8b0e9a53c3ad84a4b341d992cf976a5eaf84b7b0f34edb42a103960169da1204', 'verify_seal.py': 'b710ee4f695e6dc1512ba0a24f488cb25410057e2ad1344df2962d1b5ed50e1f', 'analysis_extra.py': '7f07dab829aea1b2c1f33c8fcc3064080e85445923fd99b73b3ca69d6a20ea4d', 'build_runner.py': '8b052c2c03cb3b5724ec195d8b3072b3fd9c4fc6941d8a941babb75ee118ebff', 'check_digests.py': 'd631a85f53fa550c5404844092998270715168ccbd400d7a794b3c1e5f4e7652'}
for f_, d_ in SRC.items(): assert hashlib.sha256((X / 'E0070' / f_).read_bytes()).hexdigest() == d_, f_

def R(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:140])
    return t.replace(old, new)

def between(t, start, end, new):
    assert t.count(start) == 1, (t.count(start), start[:100]); i = t.index(start); j = t.index(end, i + len(start)); assert t.count(end) >= 1
    return t[:i] + new + t[j:]

def drop_line(t, prefix, n=1):
    lines = t.split('\n'); keep = [l for l in lines if not l.startswith(prefix)]
    assert len(lines) - len(keep) == n, (len(lines) - len(keep), n, prefix[:100])
    return '\n'.join(keep)

# =====================================================================================================  run_experiment.py
t = (X / 'E0070/run_experiment.py').read_text()
t = t.replace('E0070', 'E0071')   # the old text only ever means "this record"; E0070 as a reference record is introduced below, after this relabelling
t = '"""E0071: the rate-0.001 lineage continued. E0070\'s sealed end state (update 552,960, look 2,880: 12,288-graph pool, Adam 0.001) is resumed with EVERYTHING it holds restored (raw and EMA parameters, Adam moments, step counts and lr 0.001, global RNG state, stream generator, permutation, position, pass counter) and updates 552,961-829,440 (looks 2,881-4,320, stream passes 721-1,440, global passes 2,161-2,880) are run unchanged: same recipe (31 tensors, Adam betas (0.9, 0.999), eps 1e-8, zero decay, clip max_norm 1,000, EMA 0.99), same pool, same stream, same rate. Control: E0066 EMA (locked); raw secondary: E0066 raw (locked); matched reference: E0070 (descriptive). Selection runs over all 4,321 looks (E0070 sealed curves for looks 0-2,880, this record for 2,881-4,320).\nBuilt by build_runner.py from E0070/run_experiment.py (sha abb720ef...)."""' + t[t.index('\nimport argparse'):]
t = R(t, 'PLAN_SHA="8a84dc97ba7886e9a2e86efded77d6ad0f5093c67b6eebafea2bb75f90859385"', 'PLAN_SHA="%s"' % PLAN)
t = R(t, 'EPOCHS32=1440; E65_TOTAL=276480; LR0=1e-3; LR_LOAD=2e-3; LR_CTL=2e-3;', 'EPOCHS32=1440; E65_TOTAL=276480; LR0=1e-3;')
t = drop_line(t, 'def adam_factory_ctl(')
t = drop_line(t, 'RATIO_TOL=')
t = drop_line(t, 'E67_TRACE_SHA=')
t = R(t, "E66_TOTAL=552960; E66_FIT_SECONDS=15014.282284167013\n", """E66_TOTAL=552960; E66_FIT_SECONDS=15014.282284167013
E70_MANIFEST='1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2'; E70_TOTAL=552960; E70_LOOKS=2881; E70_PASSES=2160; E70_STREAM_PASSES=720   # E0070's sealed record: 552,960 updates, looks 0-2,880 (curves include E0065's looks 0-1,440), 2,160 global passes of which 720 are stream passes of the 12,288-graph pool
UPD_E65=276480; UPD_E70=276480   # updates in E0065's first half and in E0070's segment
E70_END_SHA={7:'6c76f5ea42f3eddefc829dd9eeb3fcfddadb24ec2c0391883d99418cfb6c5ff3',17:'a506d69c260be96b5239f43197bbefd636270b4e9c23b4238593f584ad4da73e'}
E70_RAW_HASH2880={7:'1f4491d7e34431c2ea1266d809c38368ea5a7f3a6dc0693f2f7cf69059c11bd1',17:'6f3e907344a7ebc013bb958e46c6763d4b95a3c8261833c7e2efc230ad50c8d3'}
E70_NLL2880={7:(27.927650451660156,31.33966636657715),17:(27.678232192993164,29.703018188476562)}   # (EMA, raw) development NLL at look 2,880, float32 values at full precision (plan)
E70_EMA_CK={7:'23e7ff2e0fb84577cec640e939fb0afae377fbe414692da10cdd199f1ed80d1d',17:'802f8c5d07fee603e7494046a6ea58d45fb805b8354cad234e8148d13b143aed'}; E70_RAW_CK={7:'8be0d48895293f8f727433b7e1606071d9d65ffcba822205c52d6fa7cce747f4',17:'96d5e776c476a04a80dd490d116a522a6b2db3a6231eabf35e88fb5b887394e2'}
E70_EMA_EP={7:2851,17:2864}; E70_RAW_EP={7:2848,17:2792}
E70_EMA_REF={7:(.52,0.9590984946116805),17:(.65,0.9593289168551564)}; E70_RAW_REF={7:(.59,0.9569851886481047),17:(.59,0.9559844937175512)}
E70_EMA_MINUS_RAW=0.002729; E66_EMA_MINUS_RAW=0.003750   # plan reference values for the EMA-minus-own-raw contrast
E70_REVIEW_END={'ema_nll_slope_looks_2640_2880':{7:-0.73,17:-0.69},'looks_between_ema_nll_minimum_and_end':{7:29,17:16},'ema_f1_slope_per_10000_cutoffs_0.54_0.64':{7:0.00019,17:0.00020},'ema_f1_slope_per_10000_cutoffs_0.52_0.58':{7:0.00009,17:-0.00001}}   # batch-14 review values, quoted in the plan
""")
# schedule: 276,480 updates, snapshots at 622,080 / 725,760 / 760,320 (plus the end state); smoke = 768 updates (stream passes 721-722)
t = between(t, "SMOKE=bool(os.environ.get('E0071_SMOKE'))", "ARMS=(", """SMOKE=bool(os.environ.get('E0071_SMOKE'))
SEG_UPDATES=276480; SNAP_UPDATES=(622080,725760,760320)
END_WIN=4080; E70_WIN=2640; BLOCKS=((2760,2880),(3480,3600),(4200,4320))   # end-of-budget window (looks 4,080-4,320), E0070's window (looks 2,640-2,880), NLL block medians
if SMOKE:   # non-evidential end-to-end smoke test: load E0070's end state and run 768 updates (looks 2,881-2,884, stream passes 721-722), snapshots at +384 and +576
    SEG_UPDATES=768; CURVE_STEP=2; BLOCKS=((2760,2880),(2881,2882),(2883,2884)); END_WIN=2882; SUB_EVERY=2; SNAP_UPDATES=(E70_TOTAL+384,E70_TOTAL+576)
TOTAL_UPDATES=E70_TOTAL+SEG_UPDATES   # 829,440 (smoke: 553,728)
NLOOK=TOTAL_UPDATES//EVERY+1; NSEG=SEG_UPDATES//EVERY   # 4,321 looks (smoke 2,885); NSEG looks are new
""")

# ---- fit_pool: restore everything from the loaded state, assert (never set) the rate
t = R(t, "resume=None,clip=None,snap=None,resume_lr=None):\n    e0002=S.e0002", "resume=None,clip=None,snap=None):\n    e0002=S.e0002")
t = R(t, "    assert clip is not None and clip in (S_CLIP,CLIP_CTL)   # no default clip in the training path: the candidate is 1,000, the in-memory E0058 control 10\n", "    assert clip==S_CLIP   # no default clip in the training path: 1,000\n")
t = between(t, "    if resume and 'stream' not in resume:", "    else: look([])\n", """    restore_checks=None
    if resume:   # E0070's sealed end state (or this record's own resumable state in the resume gate): restore EVERYTHING it holds; nothing is discarded, reseeded or set
        assert resume['stream'] in ('E0070','E0071') and len(resume['training'])==0 and resume['updates']>=E70_TOTAL
        optimizer.load_state_dict(resume['adam'])
        assert len(optimizer.param_groups)==1 and all(g_['lr']==LR0 for g_ in optimizer.param_groups)   # the loaded state already carries 0.001: asserted, never set
        torch.set_rng_state(resume['global_rng_state'].clone()); order.set_state(resume['order_state']); pass_idx=resume['pass_idx']; perm=resume['perm'].clone(); pos=resume['pos']; seen=list(resume['seen']); training=list(resume['training']); training_new=list(resume['training_new'])
        restore_checks={'adam_one_group_lr_0.001_as_loaded':len(optimizer.param_groups)==1 and optimizer.param_groups[0]['lr']==LR0,'global_rng_state_equal_loaded_bitwise':bool(torch.equal(torch.get_rng_state(),resume['global_rng_state'])),'stream_generator_state_equal_loaded':bool(torch.equal(order.get_state(),resume['order_state'])),'permutation_equal_loaded':bool(torch.equal(perm,resume['perm'])),'position_equal_loaded':pos==resume['pos'],'pass_counter_equal_loaded':pass_idx==resume['pass_idx'],'seen_equal_loaded':seen==list(resume['seen']),'next_batch_indices_equal_loaded':loop_state()['next_batch_indices']==resume['next_batch_indices']}
""")
t = R(t, "'pre_clip_grad_norms':clipnorms,'train_loss_split_rows':split_rows},trace,sources,rows", "'pre_clip_grad_norms':clipnorms,'train_loss_split_rows':split_rows,'restore_checks':restore_checks},trace,sources,rows")
# ---- run_fit
t = R(t, "snap=None,resume_lr=LR0):\n    \"\"\"control=True", "snap=None):\n    \"\"\"control=True")
t = R(t, "clip=(CLIP_CTL if control else S_CLIP),snap=snap_w or None,resume_lr=resume_lr)", "clip=S_CLIP,snap=snap_w or None)")
t = R(t, "'sub_new_ema':[],'end_state':None,'t_val':0.0", "'sub_new_ema':[],'end_state':None,'dist_mean_abs':[],'dist_l2':[],'t_val':0.0")
t = R(t, "        if sub and epoch%SUB_EVERY==0:\n", """        with torch.no_grad():   # per-look raw-to-EMA parameter distance over all trainable tensors (descriptive): mean absolute element difference and global L2 norm
            ds_=0.0; d2_=0.0; ne_=0
            for n_,p_ in model.named_parameters():
                if n_ in ema.ema: dd_=p_.detach().double()-ema.ema[n_].double(); ds_+=float(dd_.abs().sum()); d2_+=float((dd_**2).sum()); ne_+=dd_.numel()
            st['dist_mean_abs'].append(ds_/ne_); st['dist_l2'].append(d2_**0.5)
        if sub and epoch%SUB_EVERY==0:
""")

# ---- gates against the loaded state, independent stream regeneration, resume equality, full-pool stream (replaces E0067-trace gates and the ratio gate)
t = between(t, "def e67_stream_files(S,seed):", "def cache_prefix_gate(S,C):", r'''def e70_ref(S,seed):
    """E0070's sealed curves (looks 0-2,880; looks 0-1,440 are E0065's, verified in E0070), verified against its manifest."""
    base=S.r70/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'cv':cv}
    assert len(ref['rnll'])==E70_LOOKS and len(ref['hashes'])==E70_LOOKS and len(ref['enll'])==E70_LOOKS
    assert min(range(E70_LOOKS),key=lambda i:(ref['enll'][i],i))==E70_EMA_EP[seed]==cv['selected_epoch'] and min(range(E70_LOOKS),key=lambda i:(ref['rnll'][i],i))==E70_RAW_EP[seed]==cv['raw_selected_epoch']
    return ref

def regen_stream(seed,passes,skip=0):
    """Independent regeneration of the stream: a fresh torch.Generator seeded 20261215+seed, randperm(12288) per pass, each cut into 384 batches of 32; `skip` passes are advanced first. Returns (batches of passes skip+1..passes as an int64 array, those passes' permutations, generator state after the skipped passes, the permutation of pass `skip` or None, generator state after all passes)."""
    g=torch.Generator(device='cpu').manual_seed(STREAM_SEED0+seed); last=None
    for _ in range(skip): last=torch.randperm(NPOOL,generator=g)
    st_skip=g.get_state().clone(); perms=[torch.randperm(NPOOL,generator=g) for _ in range(passes-skip)]
    return np.array([b.tolist() for p in perms for b in p.split(BATCH)],dtype=np.int64),perms,st_skip,last,g.get_state().clone()

def end_state_load(S,seed):
    path=S.r70/f'{seed}/fit/resumable_end_state.pt'; assert sha(path)==E70_END_SHA[seed]==S.e70_end_sha[seed]
    return torch.load(path,weights_only=True,map_location='cpu')

def loaded_state_gate(S,C,es):
    """Loaded-state gate: E0070's sealed end state, loaded for this seed, is the look-2,880 state of E0070's own record, carries lr 0.001, and carries the stream state of 720 independently regenerated passes. Every boolean is a gating key."""
    seed=C.seed; r70=e70_ref(S,seed); names=C.names
    keys_ok=set(es)=={'raw','ema','ema_pending','ema_updates','adam','order_state','pass_idx','perm','pos','seen','training','training_new','stream','updates','looks_done','next_batch_indices','global_rng_state'}
    raw_hash=state_hash(es['raw']); ad=es['adam']; pg=ad['param_groups']; steps=sorted({int(v['step']) for v in ad['state'].values()})
    model=C.new_candidate(); model.load_state_dict({k:v.clone() for k,v in es['raw'].items()},strict=True); model.eval()
    ema=EMA(model,names); ema.ema={k:v.clone() for k,v in es['ema'].items()}; ema.pending=bool(es['ema_pending']); ema.updates=int(es['ema_updates'])
    raw_state_before={k:v.detach().clone() for k,v in model.state_dict().items()}
    rawvec=C.validation(model); ema.sync(); emavec=ema.evaluate(lambda: C.validation(model)); restored=all(torch.equal(model.state_dict()[k],v) for k,v in raw_state_before.items())
    frozen=bool(C.frozen_equal(es['raw'],'E0070_end_state_raw'))
    ema_state_hash=state_hash(ema.state()); nxt=es['next_batch_indices']
    reg,perms,st720,perm720,_fin=regen_stream(seed,E70_STREAM_PASSES+1,skip=E70_STREAM_PASSES); p721=perms[0]
    g=torch.Generator(device='cpu'); g.set_state(es['order_state']); nextperm=torch.randperm(NPOOL,generator=g)
    chk={'keys_exactly_the_17_registered_keys':keys_ok,'end_state_file_sha256':S.e70_end_sha[seed],'end_state_file_sha256_equals_plan_and_E0070_manifest':S.e70_end_sha[seed]==E70_END_SHA[seed],
         'raw_state_sha256':raw_hash,'raw_state_sha256_equals_E0070_sealed_look_2880':raw_hash==r70['hashes'][E70_LOOKS-1],'raw_state_sha256_equals_plan_constant':raw_hash==E70_RAW_HASH2880[seed],'raw_state_has_31_trainable_tensors':all(n in es['raw'] for n in names) and len(names)==NPARAMS==31,
         'ema_state_sha256':ema_state_hash,'ema_tensor_hash':state_hash(es['ema']),
         'update_counter_552960':int(es['updates'])==E70_TOTAL,'looks_done_2881_looks_0_to_2880':int(es['looks_done'])==E70_LOOKS,'last_look_index_2880':int(es['looks_done'])-1==2880,'ema_updates_552960':int(es['ema_updates'])==E70_TOTAL,'pass_idx_2160':int(es['pass_idx'])==E70_PASSES,'pos_384_end_of_pass':int(es['pos'])==PB,
         'training_lists_empty_at_look_boundary':len(es['training'])==0 and len(es['training_new'])==0,'seen_is_full_pass':sorted(es['seen'])==list(range(NPOOL)),'stream_label_is_E0070':es['stream']=='E0070','ema_pending_false_at_look_boundary':es['ema_pending'] is False,
         'adam_step_counts':steps,'adam_all_31_tensors_552960_steps':steps==[E70_TOTAL] and len(ad['state'])==NPARAMS==31,'adam_one_group_31_params_lr_0.001_zero_decay_betas_eps':len(pg)==1 and len(pg[0]['params'])==31 and pg[0]['lr']==LR0 and pg[0]['weight_decay']==0 and tuple(pg[0]['betas'])==(0.9,0.999) and pg[0]['eps']==1e-8,
         'raw_nll_equals_plan_look_2880_bitwise':rawvec.mean().item()==E70_NLL2880[seed][1],'raw_nll_equals_E0070_curve_look_2880_bitwise':rawvec.mean().item()==r70['rnll'][E70_LOOKS-1],'raw_nll':rawvec.mean().item(),
         'ema_nll_equals_plan_look_2880_bitwise':emavec.mean().item()==E70_NLL2880[seed][0],'ema_nll_equals_E0070_curve_look_2880_bitwise':emavec.mean().item()==r70['enll'][E70_LOOKS-1],'ema_nll':emavec.mean().item(),
         'swap_restore_exact':restored,'decoder_and_frozen_tensors_equal_E0019_start':frozen,
         'loaded_order_state_equals_state_of_independent_generator_after_720_passes':bool(torch.equal(es['order_state'],st720)),'loaded_perm_equals_regenerated_pass_720':bool(torch.equal(es['perm'],perm720)),'loaded_perm_is_permutation_of_12288_pool':bool(torch.equal(es['perm'].sort().values,torch.arange(NPOOL))),
         'loaded_next_batch_indices_equal_first_32_of_regenerated_pass_721':nxt==p721[:BATCH].tolist() and nxt==reg[0].tolist(),'loaded_generator_next_permutation_equals_regenerated_pass_721':bool(torch.equal(nextperm,p721)),
         'loaded_pass_idx_2160_even_so_global_pass_2161_is_original_orientation_and_2162_dual':int(es['pass_idx'])%2==0 and ((int(es['pass_idx'])+1)%2==1) and ((int(es['pass_idx'])+2)%2==0),'global_rng_state_present_and_nonempty':bool(es['global_rng_state'].numel()>0)}
    req=[k for k,v in chk.items() if isinstance(v,bool)]   # every boolean is gating
    chk['passed']=bool(all(chk[k] for k in req)); chk['seed']=seed
    return chk

def resume_gate(S,C,odir,es):
    """Resume-equality gate from the loaded state: 192 continuous updates (updates 552,961-553,152) against 96 updates, resumable state saved under the attempt's preflight directory and reloaded (weights_only), 96 more. Raw, EMA, Adam (including lr), stream generator state, permutation, position, next-batch indices and the global RNG state must be bitwise equal (all gating). The batch trace of the 192 updates must also equal the independently regenerated stream pass 721 prefix and be original orientation."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view
    A=run_fit(S,C,view,E70_TOTAL+192,zero,optimizer_factory=adam_factory,every=192,resume=es)
    B1=run_fit(S,C,view,E70_TOTAL+96,zero,optimizer_factory=adam_factory,every=96,resume=es)
    odir=Path(odir); odir.mkdir(parents=True,exist_ok=True); path=odir/'resume_gate_state_96.pt'; assert not path.exists(); torch.save(B1.st['end_state'],path); reloaded=torch.load(path,weights_only=True,map_location='cpu')   # kept (never deleted), under E0071/attempt-01/preflight*/
    B2=run_fit(S,C,view,E70_TOTAL+192,zero,optimizer_factory=adam_factory,every=96,resume=reloaded)
    a,b=A.st['end_state'],B2.st['end_state']
    def teq(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
    def adam_eq(x,y):
        sx,sy=x['state'],y['state']
        return set(sx)==set(sy) and all(set(sx[k])==set(sy[k]) and all(torch.equal(sx[k][n],sy[k][n]) for n in sx[k]) for k in sx) and x['param_groups']==y['param_groups']
    t721=regen_stream(C.seed,E70_STREAM_PASSES+1,skip=E70_STREAM_PASSES)[0][:192]; s721='O'*192
    atr=np.array(A.trace[E70_TOTAL:],dtype=np.int64); srcA=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in A.flags)
    chk={'raw_state_bitwise_equal':teq(a['raw'],b['raw']),'ema_state_bitwise_equal':teq(a['ema'],b['ema']),'ema_pending_and_update_count_equal':(a['ema_pending'],a['ema_updates'])==(b['ema_pending'],b['ema_updates']),'adam_state_bitwise_equal':adam_eq(a['adam'],b['adam']),'adam_lr_equal_and_0.001':a['adam']['param_groups'][0]['lr']==b['adam']['param_groups'][0]['lr']==LR0,
         'adam_step_counts_equal_553152':sorted({int(v['step']) for v in a['adam']['state'].values()})==[E70_TOTAL+192]==sorted({int(v['step']) for v in b['adam']['state'].values()}),
         'next_batch_indices_equal':a['next_batch_indices']==b['next_batch_indices'],'stream_generator_state_equal':bool(torch.equal(a['order_state'],b['order_state'])),'global_rng_state_equal_bitwise':bool(torch.equal(a['global_rng_state'],b['global_rng_state'])),'pass_position_equal':(a['pass_idx'],a['pos'],a['updates'])==(b['pass_idx'],b['pos'],b['updates']) and b['looks_done']==a['looks_done']+1,'current_pass_permutation_equal':bool(torch.equal(a['perm'],b['perm'])),
         'second_half_batches_equal':A.trace[E70_TOTAL+96:E70_TOTAL+192]==B2.trace[E70_TOTAL+96:E70_TOTAL+192],'second_half_orientation_equal':bool(np.array_equal(A.flags[96:192],B2.flags)),'final_look_ema_nll_equal':A.st['curve'][-1]==B2.st['curve'][-1],'final_look_raw_nll_equal':A.st['rcurve'][-1]==B2.st['rcurve'][-1],
         'saved_state_reloaded_with_weights_only':True,'segment_one_updates_96_and_second_segment_updates_96':B1.result['optimizer_steps']==E70_TOTAL+96 and B2.result['optimizer_steps']==E70_TOTAL+192 and len(B2.flags)==96,
         'stream_updates_552961_to_553152_equal_independently_regenerated_pass_721_prefix':bool(np.array_equal(atr,t721)),'orientation_updates_552961_to_553152_all_original_pass_2161':srcA==s721,
         'lr_log_0.001_on_all_updates_continuous_and_resumed':all(x==[LR0] for x in A.lrlog.lrs) and all(x==[LR0] for x in B1.lrlog.lrs) and all(x==[LR0] for x in B2.lrlog.lrs),
         'restore_checks_all_true_continuous_and_both_resumes':all(A.result['restore_checks'].values()) and all(B1.result['restore_checks'].values()) and all(B2.result['restore_checks'].values()),
         'looks_labelled_2881_in_continuous_run':a['looks_done']==E70_LOOKS+1}
    chk['passed']=all(v for v in chk.values() if isinstance(v,bool)); chk['seed']=C.seed; chk['next_batch_indices']=a['next_batch_indices'][:8]; chk['state_file']=str(path)
    chk['continuous_192_update_seconds_incl_one_look']=A.result['seconds']; chk['restore_checks_continuous']=A.result['restore_checks']
    return chk

def full_pool_gate(S,C,es):
    """12,288-row pool, 768 updates resumed from E0070's end state (global passes 2,161 and 2,162): stream against an independently regenerated randperm(12288) (passes 721 and 722 after 720 advanced), orientation, restore checks, pool rows, duals (every row of the pool, and a dual-presented batch of new rows through the training path)."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view; GU=2*PB
    R=run_fit(S,C,view,E70_TOTAL+GU,zero,optimizer_factory=adam_factory,track_updates=True,every=EVERY,resume=es)
    reg,perms,st720,perm720,_fin=regen_stream(C.seed,E70_STREAM_PASSES+2,skip=E70_STREAM_PASSES); seg=np.array(R.trace[E70_TOTAL:],dtype=np.int64)
    perm_ok=all(torch.equal(p.sort().values,torch.arange(NPOOL)) for p in perms); flat=[i for b in R.trace[E70_TOTAL:] for i in b]
    pass1=sorted(flat[:PB*BATCH])==list(range(NPOOL)); pass2=sorted(flat[PB*BATCH:])==list(range(NPOOL)); new_rows_used=sorted(set(flat)&set(range(NPOOL65,NPOOL)))
    flat_flags=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in R.flags)
    flip=lambda x: x.flip(-1).flip(-2).transpose(-1,-2)
    duals_all_rows=bool(torch.equal(view.train_d[3],flip(view.train[3])))
    new_rows_loaded=bool(torch.equal(view.train[3][NPOOL65:],S.new3_cover)) and bool(torch.equal(view.train[3][NPOOL33:NPOOL65],S.new2_cover)) and bool(torch.equal(view.train[3][:NPOOL33],S.pool_cover[:NPOOL33])) and bool(torch.equal(view.train[3][:NPOOL65],S.pool_cover[:NPOOL65])) and view.N==NPOOL and len(view.cache)==NPOOL and len(view.cache_d)==NPOOL and len(view.neg)==NPOOL and len(view.neg_d)==NPOOL
    m=C.new_candidate(); m.train(); m.requires_grad_(False)
    for n_,p_ in m.named_parameters():
        if n_.startswith(S.trainable): p_.requires_grad_(True)
    C.rev=zero; idx=torch.cat([torch.arange(NPOOL65,NPOOL65+16),torch.arange(NPOOL-16,NPOOL)]); C.flag_log=[]
    loss=C.train_batch(view,m,idx,True); dual_batch_ok=bool(torch.isfinite(loss).all()) and bool(C.flag_log[-1].all())
    chk={'stream_generator_seed_is_20261215_plus_seed':STREAM_SEED0+C.seed==20261215+C.seed,'updates_552961_to_553344_equal_regenerated_pass_721':bool(np.array_equal(seg[:PB],reg[:PB])),'updates_553345_to_553728_equal_regenerated_pass_722':bool(np.array_equal(seg[PB:2*PB],reg[PB:2*PB])),
         'first_update_batch_equals_loaded_next_batch_indices':seg[0].tolist()==es['next_batch_indices'],'every_regenerated_pass_is_a_permutation_of_0_12287':bool(perm_ok),'pass_2161_covers_all_12288_rows_once':pass1,'pass_2162_covers_all_12288_rows_once':pass2,
         'pass_2161_is_original_orientation':bool((~R.flags[:PB]).all()),'pass_2162_is_dual_orientation':bool(R.flags[PB:2*PB].all()),'orientation_log_is_O_x384_then_D_x384':flat_flags=='O'*PB+'D'*PB,'new_rows_used_in_768_updates':len(new_rows_used),
         'restore_checks_all_true':all(R.result['restore_checks'].values()),'restore_checks':R.result['restore_checks'],
         'new_rows_loaded_equal_generated_covers_and_E0065_pool_prefix_unchanged':new_rows_loaded,'dual_tensor_equals_flipped_transposed_original_all_12288_rows':duals_all_rows,'dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite':dual_batch_ok,'batch_trace_len':len(R.trace),
         'learning_rate_constant_0.001':all(x==[LR0] for x in R.lrlog.lrs) and LR0==1e-3 and len(R.lrlog.lrs)==GU and R.lrlog.types=={torch.optim.Adam} and R.lrlog.groups=={1}}
    req=('stream_generator_seed_is_20261215_plus_seed','updates_552961_to_553344_equal_regenerated_pass_721','updates_553345_to_553728_equal_regenerated_pass_722','first_update_batch_equals_loaded_next_batch_indices','every_regenerated_pass_is_a_permutation_of_0_12287','pass_2161_covers_all_12288_rows_once','pass_2162_covers_all_12288_rows_once','pass_2161_is_original_orientation','pass_2162_is_dual_orientation','orientation_log_is_O_x384_then_D_x384','restore_checks_all_true','new_rows_loaded_equal_generated_covers_and_E0065_pool_prefix_unchanged','dual_tensor_equals_flipped_transposed_original_all_12288_rows','dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite','learning_rate_constant_0.001')
    return {'seed':C.seed,'checks':chk,'passed':all(chk[k] for k in req) and len(new_rows_used)>0 and len(R.trace)==E70_TOTAL+GU,'raw_nll_looks_2881_to_2884':R.st['rcurve'],'seconds':R.result['seconds']}

''')
t = R(t, "'E0065_raw':(C.ctl65r,S.r65,'raw'),'E0065_ema':(C.ctl65e,S.r65,'ema')}", "'E0065_raw':(C.ctl65r,S.r65,'raw'),'E0065_ema':(C.ctl65e,S.r65,'ema'),'E0070_raw':(C.ctl70r,S.r70,'raw'),'E0070_ema':(C.ctl70e,S.r70,'ema')}")
t = R(t, 'Replay of the E0066 and E0065 raw and EMA 99-threshold grids against their archives', 'Replay of the E0066, E0065 and E0070 raw and EMA 99-threshold grids against their archives')

# ---- setup: no E0067 trace files; E0070 registration and verification
t = R(t, "        for rel in (f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/per_pass_orientation.json',f'{s_}/fit/batch_source_log.json'): verify(S.r67/rel)\n", "")
t = drop_line(t, "        assert sha(S.r67/f'{s_}/fit/actual_update_trace.json')==E67_TRACE_SHA[s_]")
t = R(t, "    S.e67_stream_cache={}; S.e67_ck_sha={}; S.e68_ck_sha={}\n", "    S.e67_ck_sha={}; S.e68_ck_sha={}\n")
setup_add = r'''    S.r70=root/'E0070/attempt-01'; reg(S.r70,S.r70/'artifact-manifest.json',E70_MANIFEST,'E0070'); verify(S.r70/'summary.json'); e70_all=read(S.r70/'summary.json'); assert e70_all['all_checks_passed'] is True and e70_all['experiment_id']=='E0070'; S.e70sum=e70_all; S.e70={}; S.e70_ck_sha={}; S.e70_end_sha={}
    for s_ in SEEDS:
        for kd_,CK_,EP_,REF_ in (('raw',E70_RAW_CK,E70_RAW_EP,E70_RAW_REF),('ema',E70_EMA_CK,E70_EMA_EP,E70_EMA_REF)):
            S.e70_ck_sha[(s_,kd_)]=verify(S.r70/f'{s_}/{kd_}/checkpoint.pt'); assert S.e70_ck_sha[(s_,kd_)]==CK_[s_],('E0070 checkpoint',s_,kd_)
            assert load_grid(S.r70/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(S.r70/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy')
            row=e70_all['seeds'][str(s_)]['arms'][kd_]; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-15,('E0070',kd_,s_); S.e70[(s_,kd_)]=row
            st_=e70_all['selection_table'][str(s_)][kd_]; assert (st_['look'],st_['cutoff'],st_['checkpoint_sha256'])==(EP_[s_],REF_[s_][0],CK_[s_]) and abs(st_['f1']-REF_[s_][1])<=1e-15,('E0070 selection_table',s_,kd_)
        for rel in ('per_graph.json','fit/actual_update_trace.json','fit/row_dual_flags.npy','fit/ema_validation_curve.json','fit/free_f1_curve.json','fit/free_f1_curve_at_E0058_cutoffs.json','fit/ema_selected_internal/learning_curve.csv','fit/pre_clip_grad_norms.json','fit/pre_clip_grad_norm_per_look.json','fit/wide_norm_trajectory.json','fit/training_subset_nll.json','fit/train_loss_split.json'): verify(S.r70/f'{s_}/{rel}')
        S.e70_end_sha[s_]=verify(S.r70/f'{s_}/fit/resumable_end_state.pt'); assert S.e70_end_sha[s_]==E70_END_SHA[s_],('E0070 end state',s_)
    verify(S.r70/'preflight/dual_checks.json'); S.e70dual=read(S.r70/'preflight/dual_checks.json')
    assert abs(np.mean([E70_EMA_REF[s][1] for s in SEEDS])-0.9592137)<1e-7 and abs(np.mean([E70_RAW_REF[s][1] for s in SEEDS])-0.9564848)<1e-7
'''
t = R(t, "    S.r54=root/'E0054/attempt-01'; assert", setup_add + "    S.r54=root/'E0054/attempt-01'; assert")
t = R(t, "    assert torch.equal(S.train_d[3],du_cover) and all(x.data_ptr()!=y.data_ptr() for x,y in zip(S.train,S.train_d))\n", """    e70d=S.e70dual; S.dual_checks['pool_rows_equal_E0070_loaded_pool_by_the_same_loader']={'pool_rows_0_6143_fingerprint_list_sha256_equals_E0070_sealed':S.dual_checks['pool_rows_0_6143_fingerprint_list_sha256']==e70d['pool_rows_0_6143_fingerprint_list_sha256'],'train_extra_03_manifest_sha256_equals_E0070_sealed':S.data3_manifest_sha==e70d['data3_manifest_sha256'],'dual_check_results_equal_E0070_sealed':all(S.dual_checks[k_]==e70d[k_] for k_ in ('check1_valid_duals','check2_double_dual','check3_no_collisions')),'pool_rows_0_12287_fingerprint_list_sha256':hashlib.sha256(''.join(fp_pool).encode()).hexdigest()}
    assert S.dual_checks['pool_rows_equal_E0070_loaded_pool_by_the_same_loader']['pool_rows_0_6143_fingerprint_list_sha256_equals_E0070_sealed'] and S.dual_checks['pool_rows_equal_E0070_loaded_pool_by_the_same_loader']['train_extra_03_manifest_sha256_equals_E0070_sealed'] and S.dual_checks['pool_rows_equal_E0070_loaded_pool_by_the_same_loader']['dual_check_results_equal_E0070_sealed']
    assert torch.equal(S.train_d[3],du_cover) and all(x.data_ptr()!=y.data_ptr() for x,y in zip(S.train,S.train_d))
""")

# ---- seed_ctx: E0070 selected states, per-row NLL on pool subsets, replay
t = R(t, "    C.ctl65r,C.ck65r,C.ctl65e,C.ck65e=ctl65r,ck65r,ctl65e,ck65e\n", """    C.ctl65r,C.ck65r,C.ctl65e,C.ck65e=ctl65r,ck65r,ctl65e,ck65e
    ck70r=torch.load(S.r70/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck70r['epoch']==E70_RAW_EP[seed] and sha(S.r70/f'{seed}/raw/checkpoint.pt')==E70_RAW_CK[seed]
    ctl70r=createB(); ctl70r.load_state_dict({k:v.clone() for k,v in ck70r['model'].items()},strict=True); ctl70r.eval()
    ck70e=torch.load(S.r70/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck70e['epoch']==E70_EMA_EP[seed] and sha(S.r70/f'{seed}/ema/checkpoint.pt')==E70_EMA_CK[seed]
    ctl70e=createB(); ctl70e.load_state_dict({k:v.clone() for k,v in ck70e['model'].items()},strict=True); ctl70e.eval()
    C.ctl70r,C.ck70r,C.ctl70e,C.ck70e=ctl70r,ck70r,ctl70e,ck70e
""")
t = R(t, "    C.validation,C.original_vec=validation,original_vec\n", """    C.validation,C.original_vec=validation,original_vec
    def pool_rows_nll(model,start,n=SUB_ROWS):
        \"\"\"Per-graph development-style link NLL on pool rows start..start+n-1 (original orientation), same link_nll and frozen-reference cache construction as development validation (the cache rows are independent of the chunking: see cache_prefix_gate). Descriptive.\"\"\"
        sub=tuple(p[start:start+n] for p in S.train); cch=S.cache_likelihood(reference,sub,encode(reference,sub),32)
        with torch.no_grad(): return S.link_nll(model,(encode(model,sub),*S.collate(cch,list(range(n)))[1:]))
    C.pool_rows_nll=pool_rows_nll
""")
t = R(t, "('E0065_raw',ctl65r,E65_RAW_REF[seed]),('E0065_ema',ctl65e,E65_EMA_REF[seed]),", "('E0065_raw',ctl65r,E65_RAW_REF[seed]),('E0065_ema',ctl65e,E65_EMA_REF[seed]),('E0070_raw',ctl70r,E70_RAW_REF[seed]),('E0070_ema',ctl70e,E70_EMA_REF[seed]),")
t = R(t, "('E0065_ema',ctl65e,S.r65,E65_EMA_REF[seed][0],'ema'),", "('E0065_ema',ctl65e,S.r65,E65_EMA_REF[seed][0],'ema'),('E0070',ctl70r,S.r70,E70_RAW_REF[seed][0],'raw'),('E0070_ema',ctl70e,S.r70,E70_EMA_REF[seed][0],'ema'),")

# ---- preflight (main): no ratio gate, projection from the 552,960 base
t = drop_line(t, "            frg=first_update_ratio_gate(S,C,es);")
t = drop_line(t, "            if not frg['passed']: raise SystemExit('FIRST UPDATE RATIO GATE FAILED")
t = R(t, "(smoke_t['updates']-E65_TOTAL)*276480)", "(smoke_t['updates']-E70_TOTAL)*276480)")
t = R(t, "'E0066_fit_seconds_per_seed_for_276480_updates':E66_FIT_SECONDS,'plan_expectation_seconds_per_seed':'about 4.2-4.5 hours (15,100-16,200 s)'", "'E0070_fit_seconds_both_seeds_for_276480_updates':15932.372482061386,'plan_expectation_seconds_per_seed':'about 4.4-4.6 hours (15,900-16,600 s)'")

# ---- fit stage ----------------------------------------------------------------------------------------------
fit_start = "    if a.mode=='fit':\n"; fit_end = "    # ---------------- score ----------------\n"
i0 = t.index(fit_start); i1 = t.index(fit_end); FIT = t[i0:i1]
FIT = between(FIT, "        (out/str(seed)/('README'+sfx+'.txt')).write_text(", "        C=seed_ctx(S,seed,True)", r'''        (out/str(seed)/('README'+sfx+'.txt')).write_text('E0071 attempt, this launch only. The fit resumes E0070 sealed end state (update 552,960, look 2,880; raw, EMA, Adam including lr 0.001, the global RNG state, the stream generator, the permutation, the position and the pass counter all restored; nothing discarded, reseeded or set) and runs updates 552,961-829,440 (looks 2,881-4,320, stream passes 721-1,440, global passes 2,161-2,880) of E0065 recipe at the constant rate 0.001 on the 12,288-graph pool (E0065 rows 0-6,143 plus train-extra-03 rows 6,144-12,287), stream torch.Generator seeded 20261215+seed, randperm(12288) per pass, 384 batches of 32, duals on even global passes.\nraw/ and ema/ hold the earliest raw / EMA development-NLL minima over all 4,321 looks (E0070 sealed curves for looks 0-2,880, this record for looks 2,881-4,320); if the minimum lies in looks 0-2,880 the checkpoint is a byte copy of E0070 selected state.\nfit/ema_selected_internal/ holds the raw weights at the EMA-selected look WITHIN THIS SEGMENT and the learning curve of looks 2,881-4,320 written by fit_pool; it is not a raw-selected fit output.\nfit/actual_update_trace.json and fit/batch_source_log.json cover updates 552,961-829,440 only (first_update recorded); fit/row_dual_flags.npy has one row per update of the segment.\nfit/free_f1_curve.json is the descriptive free-rollout F1 curve (every 6th look, raw and EMA) at 0.54 (seed 7) / 0.64 (seed 17); fit/free_f1_curve_at_E0058_cutoffs.json is at 0.52 / 0.58. Never used for selection.\nfit/training_subset_nll.json holds the descriptive training-subset NLL (first 64 pool rows, and first 64 train-extra-03 rows = pool rows 6,144-6,207; original orientation) every 12th look of this segment and at the selected looks.\nfit/train_loss_split.json holds the mean training loss per look split by original rows (0-6,143) and new rows (6,144-12,287).\nfit/raw_ema_distance.json holds per look the mean absolute element difference and the global L2 distance between the raw and EMA trainable parameters.\nfit/resumable_state_622080.pt, resumable_state_725760.pt, resumable_state_760320.pt and resumable_end_state.pt hold the raw and EMA tensors, Adam moments and step counts, the stream generator state and position, the look index and the next-batch indices after updates 622,080, 725,760, 760,320 and 829,440.\nfit/wide_norm_trajectory.json holds the Frobenius norms of the added tensors at every look of this segment (first_look recorded).\nfit/pre_clip_grad_norms.json holds the pre-clip global gradient norm of every update of the segment (clip max_norm 1,000); fit/pre_clip_grad_norm_per_look.json holds per look the median, maximum, count above 1e4 and clip-active fraction.\n')
''')
FIT = R(FIT, "        r65=e65_ref(S,seed); assert state_hash(es['raw'])==r65['hashes'][E65_LOOKS-1] and int(es['updates'])==E65_TOTAL and int(es['looks_done'])==E65_LOOKS\n",
        "        r70=e70_ref(S,seed); assert state_hash(es['raw'])==r70['hashes'][E70_LOOKS-1]==E70_RAW_HASH2880[seed] and int(es['updates'])==E70_TOTAL and int(es['looks_done'])==E70_LOOKS\n")
FIT = R(FIT, "(first look 1,441)", "(first look 2,881)", n=2)
FIT = R(FIT, "updates 276,481-552,960; whole passes", "updates 552,961-829,440; whole passes")
FIT = R(FIT, "global pass = 1,441 + u//384 (u = 0-based update in the segment); even global passes are dual", "global pass = 2,161 + u//384 (u = 0-based update in the segment); even global passes are dual")
FIT = R(FIT, "rule[u]=(((E65_TOTAL//192)+(u//PB)+1)%2==0)", "rule[u]=((E70_PASSES+(u//PB)+1)%2==0)")
FIT = between(FIT, "        t65=read(S.r65/f'{seed}/fit/actual_update_trace.json')['batches']", "        PASS_SEG=SEG_UPDATES//PB; PASS_FIRST=E65_TOTAL//192\n", r'''        def exposure(rt_,n_):
            S.verify(rt_/'fit/actual_update_trace.json'); S.verify(rt_/'fit/row_dual_flags.npy'); tt_=read(rt_/'fit/actual_update_trace.json')['batches']; ff_=np.load(rt_/'fit/row_dual_flags.npy'); assert len(tt_)==n_ and ff_.shape==(n_,BATCH)
            c_=np.zeros(NPOOL,dtype=np.int64); d_=np.zeros(NPOOL,dtype=np.int64)
            for u_,b_ in enumerate(tt_): c_[b_]+=1; d_[np.array(b_)[ff_[u_]]]+=1
            return c_,d_
        cnt65,dl65=exposure(S.r65/str(seed),UPD_E65); cnt70,dl70=exposure(S.r70/str(seed),UPD_E70)   # E0065's 1,440 passes (rows 0-6,143) and E0070's 720 passes (all rows)
''')
FIT = R(FIT, "        PASS_SEG=SEG_UPDATES//PB; PASS_FIRST=E65_TOTAL//192\n", "        PASS_SEG=SEG_UPDATES//PB; PASS_FIRST=E70_PASSES\n")
FIT = between(FIT, "        per_graph_exposure=bool(", "        src_str=", r'''        per_graph_exposure=bool((cnt==PASS_SEG).all() and (dl==PASS_SEG//2).all() and ((cnt-dl)==PASS_SEG//2).all() and (cnt70==E70_STREAM_PASSES).all() and (dl70==E70_STREAM_PASSES//2).all() and (cnt65[:NPOOL65]+cnt70[:NPOOL65]+cnt[:NPOOL65]==1440+E70_STREAM_PASSES+PASS_SEG).all() and (dl65[:NPOOL65]+dl70[:NPOOL65]+dl[:NPOOL65]==(1440+E70_STREAM_PASSES+PASS_SEG)//2).all() and (cnt70[NPOOL65:]+cnt[NPOOL65:]==E70_STREAM_PASSES+PASS_SEG).all() and (dl70[NPOOL65:]+dl[NPOOL65:]==(E70_STREAM_PASSES+PASS_SEG)//2).all() and (cnt65[NPOOL65:]==0).all())   # segment: 720 presentations per graph, 360 per orientation; whole run: original rows 1,440+720+720 = 2,880 (1,440 per orientation), train-extra-03 rows 720+720 = 1,440 (720 per orientation)
''')
FIT = R(FIT, "        regtrace,_perms=regen_stream(seed,PASS_SEG); a67,s67_,p67_=e67_stream_files(S,seed)\n", "        regtrace,_perms,_st_skip,_perm_skip,_st_final=regen_stream(seed,E70_STREAM_PASSES+PASS_SEG,skip=E70_STREAM_PASSES)\n")
FIT = between(FIT, "        baseline.write(fitdir/'per_pass_orientation.json',{", "        baseline.write(fitdir/'batch_source_log.json'", r'''        baseline.write(fitdir/'per_pass_orientation.json',{'first_global_pass_1based':PASS_FIRST+1,'passes_in_segment':PASS_SEG,'batches_per_pass':PB,'orientation_by_global_pass_1based':['dual' if (PASS_FIRST+p+1)%2==0 else 'original' for p in range(PASS_SEG)],'every_pass_is_a_permutation_of_0_12287':all(x==list(range(NPOOL)) for x in passes),'segment_presentations_per_graph':int(PASS_SEG),'segment_dual_presentations_per_graph':int(PASS_SEG//2),'original_rows_0_6143_total_presentations':int(1440+E70_STREAM_PASSES+PASS_SEG),'original_rows_0_6143_total_dual_presentations':int((1440+E70_STREAM_PASSES+PASS_SEG)//2),'new_rows_6144_12287_total_presentations':int(E70_STREAM_PASSES+PASS_SEG),'new_rows_total_dual_presentations':int((E70_STREAM_PASSES+PASS_SEG)//2),'stream_seed':'20261215+seed = %d'%(STREAM_SEED0+seed),'stream_passes_in_segment':'721-%d'%(E70_STREAM_PASSES+PASS_SEG)})
''')
FIT = between(FIT, "        # ---- selection over all looks", "        # descriptive training-subset NLL at the selected looks", r'''        # ---- selection over all looks: E0070's sealed curves for looks 0-2,880, this record's for looks 2,881-4,320 ----
        rnll_all=list(r70['rnll'])+list(rc); enll_all=list(r70['enll'])+list(st['curve']); hash_all=list(r70['hashes'])+list(st['raw_hash'])
        assert len(rnll_all)==NLOOK and len(enll_all)==NLOOK
        sel_raw=min(range(NLOOK),key=lambda i:(rnll_all[i],i)); sel_ema=min(range(NLOOK),key=lambda i:(enll_all[i],i)); sel_info={}
        for nm_,sel_,src_ck_,seg_state_,seg_look_,seg_val_,dst_,e70ep_ in (('raw',sel_raw,S.r70/f'{seed}/raw/checkpoint.pt',st['rbest_state'],st['rbest_epoch'],st['rbest'],rawdir,E70_RAW_EP[seed]),('ema',sel_ema,S.r70/f'{seed}/ema/checkpoint.pt',st['best_state'],st['best_epoch'],st['best'],emadir,E70_EMA_EP[seed])):
            if sel_<E70_LOOKS:
                assert sel_==e70ep_,(nm_,sel_,e70ep_); shutil.copyfile(src_ck_,dst_/'checkpoint.pt'); sel_info[nm_]={'look':sel_,'source':'E0070 sealed selected state (byte copy of E0070 checkpoint.pt)','development_nll':(rnll_all if nm_=='raw' else enll_all)[sel_],'segment_best_look':seg_look_,'segment_best_nll':seg_val_}
            else:
                assert seg_look_==sel_ and (seg_val_==(rnll_all if nm_=='raw' else enll_all)[sel_]),(nm_,seg_look_,sel_)
                torch.save({'model':seg_state_,'epoch':seg_look_,'validation_nll':seg_val_},dst_/'checkpoint.pt'); sel_info[nm_]={'look':sel_,'source':'E0071 segment state (looks 2,881-4,320)','development_nll':seg_val_,'segment_best_look':seg_look_,'segment_best_nll':seg_val_}
            sel_info[nm_]['E0070_selected_look']=e70ep_; sel_info[nm_]['E0070_min_over_looks_0_2880']=(r70['rnll'] if nm_=='raw' else r70['enll'])[e70ep_]
        baseline.write(fitdir/'selections.json',{'looks_total':NLOOK,'e0070_looks':E70_LOOKS,'segment_looks':NSEG,'rule':'earliest minimum of the development NLL over all looks; E0070 sealed curve for looks 0-2,880 (looks 0-1,440 are E0065 sealed), this record for looks 2,881-4,320; a segment minimum must be strictly lower than E0070 minimum to be selected','selections':sel_info})
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'looks_0_to_2880':'copied from E0070 sealed fit/ema_validation_curve.json (verified against its manifest)','segment_first_look':E70_LOOKS,'validation_nll_by_epoch':enll_all,'selected_epoch':sel_ema,'selected_validation_nll':enll_all[sel_ema],'raw_validation_nll_by_epoch':rnll_all,'raw_selected_epoch':sel_raw,'raw_selected_validation_nll':rnll_all[sel_raw],'raw_state_sha256_by_epoch':hash_all,'segment_validation_nll_by_epoch':st['curve'],'segment_raw_validation_nll_by_epoch':rc,'note':'epoch = look = 192 updates; raw_state_sha256_by_epoch covers the full 31-tensor state dict (looks 0-2,880 from E0070)'})
        baseline.write(fitdir/'raw_ema_distance.json',{'descriptive_only':True,'first_look':E70_LOOKS,'definition':'per look, over all trainable tensors: mean absolute element difference between the raw and EMA parameters, and the global L2 norm of the difference','mean_abs_element_difference_by_look':st['dist_mean_abs'],'global_l2_distance_by_look':st['dist_l2']})
''')
FIT = R(FIT, "'segment_started_from_loaded_state_E0065_end_state_sha256':sha(S.r65/f'{seed}/fit/resumable_end_state.pt')==E65_END_SHA[seed],'first_segment_batch_differs_from_loaded_next_batch_indices_new_stream':seg_trace[0]!=es['next_batch_indices'],",
        "'segment_started_from_loaded_state_E0070_end_state_sha256':sha(S.r70/f'{seed}/fit/resumable_end_state.pt')==E70_END_SHA[seed],'first_segment_batch_equals_loaded_next_batch_indices':seg_trace[0]==es['next_batch_indices'],'restore_checks_all_true_after_loading':all(result['restore_checks'].values()),'raw_ema_distance_one_per_look':len(st['dist_mean_abs'])==len(st['dist_l2'])==NSEG,")
FIT = between(FIT, "               'segment_batch_trace_equals_E0067_archived_trace_exactly':", "'train_loss_split_rows_one_per_look'", r'''               'segment_batch_trace_equals_independently_regenerated_stream_passes_721_to_1440':bool(np.array_equal(np.array(seg_trace,dtype=np.int64),regtrace)) and len(seg_trace)==PASS_SEG*PB and (SMOKE or PASS_SEG==720),'segment_end_stream_generator_state_equals_regenerated_after_all_passes':bool(torch.equal(st['end_state']['order_state'],_st_final)),'segment_end_permutation_equals_last_regenerated_pass':bool(torch.equal(st['end_state']['perm'],_perms[-1])),'segment_end_pass_counter_and_position':st['end_state']['pass_idx']==E70_PASSES+PASS_SEG and st['end_state']['pos']==PB,'segment_orientation_log_follows_global_pass_parity_pass_2161_original':src_str==''.join(('D' if (PASS_FIRST+(u//PB)+1)%2==0 else 'O') for u in range(SEG_UPDATES)) and src_str[:PB]=='O'*PB and src_str[PB:2*PB]=='D'*PB,'duals_exactly_on_even_global_passes_2162_to_2880':bool(flags_rule_equal) and read(fitdir/'per_pass_orientation.json')['orientation_by_global_pass_1based']==['dual' if (PASS_FIRST+p+1)%2==0 else 'original' for p in range(PASS_SEG)],''')
FIT = R(FIT, "'every_graph_presentation_counts_720_segment_360_per_orientation_and_2160_total_for_original_rows':per_graph_exposure", "'every_graph_presentation_counts_720_segment_360_per_orientation_2880_total_original_rows_1440_total_train_extra_03_rows':per_graph_exposure")
FIT = R(FIT, "'lr_log_one_adam_group_constant_rate_zero_decay':", "'lr_log_one_adam_group_constant_rate_0.001_on_all_updates_zero_decay':")
FIT = FIT.replace('E65_TOTAL', 'E70_TOTAL').replace('E65_LOOKS', 'E70_LOOKS')
for bad in ('E67', 'e67', 'E68', 'e65_ref', 'a67', 'p67_', 's67_', 'E65_END_SHA', 'resume_lr', 'LR_LOAD'):
    assert bad not in FIT, (bad, [FIT[max(0, m.start() - 80):m.start() + 80] for m in re.finditer(re.escape(bad), FIT)][:3])
t = t[:i0] + FIT + t[i1:]

# ---- score stage ----------------------------------------------------------------------------------------------
j0 = t.index(fit_end); j1 = t.index("\nif __name__=='__main__': main()")
SC = t[j0:j1]
SC = drop_line(SC, "    frg={str(s_):")
SC = R(SC, "'E0067':E67_MANIFEST,'E0068':E68_MANIFEST}\n    summary={", "'E0067':E67_MANIFEST,'E0068':E68_MANIFEST,'E0070':E70_MANIFEST}\n    summary={")
SC = R(SC, "'E0065_end_state_sha256':E65_END_SHA,", "'E0065_end_state_sha256':E65_END_SHA,'E0070_raw_checkpoint_sha256':E70_RAW_CK,'E0070_ema_checkpoint_sha256':E70_EMA_CK,'E0070_end_state_sha256':E70_END_SHA,'E0070_raw_selected_looks':E70_RAW_EP,'E0070_ema_selected_looks':E70_EMA_EP,")
SC = R(SC, "'first_update_ratio_gate':frg,'full_pool_gate':fpg,", "'full_pool_gate':fpg,")
SC = between(SC, "             'primary_rule':", "'clip_max_norm':S_CLIP,'E0066_clip_max_norm'", r'''             'primary_rule':'EMA-primary amendment: candidate EMA state at its earliest EMA development-NLL minimum over all 4,321 looks (E0065 sealed looks 0-1,440, E0070 sealed looks 1,441-2,880, this record looks 2,881-4,320), cutoff calibrated on 0.01-0.99 (ties toward the lowest) vs E0066 EMA (seed 7 look 2817 cutoff 0.61; seed 17 look 2837 cutoff 0.59, locked); raw minus E0066 raw (seed 7 look 2697 cutoff 0.54; seed 17 look 2877 cutoff 0.57, locked) is the registered secondary; if a selection lies in looks 0-2,880 the candidate is E0070 sealed selected state',
             'treatment':'E0065 recipe (31 tensors in one Adam group, zero weight decay, EMA 0.99, clip max_norm 1,000), E0070 lineage continued: E0070 sealed end state (update 552,960, look 2,880; Adam rate 0.001; 12,288-graph pool, stream torch.Generator seeded 20261215+seed) is loaded with everything restored (raw, EMA, Adam including lr, global RNG state, stream generator, permutation, position, pass counter) and updates 552,961-829,440 (looks 2,881-4,320, stream passes 721-1,440, global passes 2,161-2,880, duals on even global passes) are run at the constant rate 0.001; the control E0066 EMA (locked) and the matched reference E0070 (552,960 updates) differ only in budget/lineage',
             ''')
SC = R(SC, "refv={'E0065':{},'E0066':{},'E0067':{},'E0068':{}}", "refv={'E0065':{},'E0066':{},'E0070':{}}")
SC = R(SC, "blocks={}; curves={};", "blocks={}; endbs={}; pgns={}; curves={};")
SC = R(SC, "'raw_trunc':S.r65/f'{seed}/raw/checkpoint.pt','ema_trunc':S.r65/f'{seed}/ema/checkpoint.pt'}", "'raw_trunc':S.r70/f'{seed}/raw/checkpoint.pt','ema_trunc':S.r70/f'{seed}/ema/checkpoint.pt'}")
SC = R(SC, "S.verify(ckpath['raw_trunc']); S.verify(ckpath['ema_trunc'])", "S.verify(ckpath['raw_trunc']); S.verify(ckpath['ema_trunc'])   # E0070's sealed selected checkpoints (truncation arm targets)")
SC = R(SC, "cvC=read(fitdir/'ema_validation_curve.json'); r65=e65_ref(S,seed)", "cvC=read(fitdir/'ema_validation_curve.json'); r70=e70_ref(S,seed)")
SC = R(SC, "assert len(rC)==len(eC)==NLOOK and rC[:E65_LOOKS]==r65['rnll'] and eC[:E65_LOOKS]==r65['enll']", "assert len(rC)==len(eC)==NLOOK and rC[:E70_LOOKS]==r70['rnll'] and eC[:E70_LOOKS]==r70['enll']")
SC = R(SC, "for nm_,rt_,REF_,sf_ in (('E0065',S.r65,E65_EMA_REF,''),('E0067',S.r67,E67_EMA_REF,''),('E0068',S.r68,E68_EMA_REF,'')):", "for nm_,rt_,REF_,sf_ in (('E0065',S.r65,E65_EMA_REF,''),('E0070',S.r70,E70_EMA_REF,'')):")
SC = between(SC, "        # truncation arm (validity gate)", "        # descriptive diagnostics (E0051's definitions)", r'''        # truncation arm (validity gate): selection restricted to looks 0-2,880 must reproduce E0070's sealed selections, checkpoints and grids
        tg={}
        for kd_ in ('raw','ema'):
            ta=kd_+'_trunc'; REF_=E70_RAW_REF if kd_=='raw' else E70_EMA_REF; EP_=E70_RAW_EP if kd_=='raw' else E70_EMA_EP; CK_=E70_RAW_CK if kd_=='raw' else E70_EMA_CK; cur_=r70['rnll'] if kd_=='raw' else r70['enll']
            arch_g=load_grid(S.r70/f'{seed}/{kd_}/grid_f1_per_graph_99_thresholds.npy'); f1a=np.array([rows[i][ta]['matched']['f1'] for i in range(64)]); f1b=np.array([r[kd_]['matched']['f1'] for r in read(S.r70/f'{seed}/per_graph.json')])
            g_={'look':loaded[ta]['epoch'],'E0070_look':EP_[seed],'look_equal':loaded[ta]['epoch']==EP_[seed],'earliest_minimum_of_E0070_sealed_curve_over_looks_0_2880':int(min(range(E70_LOOKS),key=lambda i:(cur_[i],i))),'curve_minimum_equals_E0070_look':int(min(range(E70_LOOKS),key=lambda i:(cur_[i],i)))==EP_[seed],
                'cutoff':summaries[ta]['threshold'],'E0070_cutoff':REF_[seed][0],'cutoff_equal':summaries[ta]['threshold']==REF_[seed][0],'checkpoint_sha256':sha(ckpath[ta]),'E0070_checkpoint_sha256':CK_[seed],'checkpoint_digest_equal':sha(ckpath[ta])==CK_[seed],
                'grid_equal_exact':bool(np.array_equal(G[(seed,ta)],arch_g)),'grid_max_abs_diff':float(np.abs(G[(seed,ta)]-arch_g).max()),'f1':summaries[ta]['validation_free_f1'],'E0070_f1':REF_[seed][1],'f1_abs_diff':abs(summaries[ta]['validation_free_f1']-REF_[seed][1]),'per_graph_f1_equal_exact':bool(np.array_equal(f1a,f1b)),
                'full_range_selection_equals_truncated_selection':bool(epochs[kd_]==epochs[ta]),'full_range_selected_state_is_E0070_state':bool(sha(ckpath[kd_])==CK_[seed])}
            g_['passed']=bool(g_['look_equal'] and g_['curve_minimum_equals_E0070_look'] and g_['cutoff_equal'] and g_['checkpoint_digest_equal'] and g_['grid_equal_exact'] and g_['f1_abs_diff']<=1e-12 and g_['per_graph_f1_equal_exact'])
            tg[kd_]=g_
        tg['passed']=bool(tg['raw']['passed'] and tg['ema']['passed']); trunc_gates[seed]=tg; baseline.write(out/str(seed)/('truncation_gate'+ssuf+'.json'),tg)
''')
SC = between(SC, "        # NLL, training loss and training-subset NLL blocks", "        fe=read(fitdir/'fit_evidence_before_scoring.json')", r'''        # descriptive curves, stitched: E0065's sealed looks 0-1,440, E0070's sealed looks 1,441-2,880, this record's looks 2,881-4,320 (looks are 192 updates apart throughout)
        sub65=read(S.r65/f'{seed}/fit/training_subset_nll.json'); sub70=read(S.r70/f'{seed}/fit/training_subset_nll.json'); sub71=read(fitdir/'training_subset_nll.json'); tls=read(fitdir/'train_loss_split.json')['rows']; tls70=read(S.r70/f'{seed}/fit/train_loss_split.json')['rows']
        t65=tcurve(S.r65/f'{seed}/fit/ema_selected_internal/learning_curve.csv'); t70=t65+tcurve(S.r70/f'{seed}/fit/ema_selected_internal/learning_curve.csv'); t71=t70+tcurve(fitdir/'ema_selected_internal/learning_curve.csv'); assert len(t70)==E70_LOOKS and len(t71)==NLOOK
        r70c,e70c=r70['rnll'],r70['enll']
        sl70=sub65['looks']+sub70['looks']; sr70=sub65['raw_training_subset_nll_by_look']+sub70['raw_training_subset_nll_by_look']; se70=sub65['ema_training_subset_nll_by_look']+sub70['ema_training_subset_nll_by_look']
        sl71=sl70+sub71['looks']; sr71=sr70+sub71['raw_training_subset_nll_by_look']; se71=se70+sub71['ema_training_subset_nll_by_look']
        slN=sub70['looks']+sub71['looks']; srN=sub70['raw_training_subset_nll_train_extra_03_by_look']+sub71['raw_training_subset_nll_train_extra_03_by_look']; seN=sub70['ema_training_subset_nll_train_extra_03_by_look']+sub71['ema_training_subset_nll_train_extra_03_by_look']
        def splitmed(rows_,key,a_,b_):
            v=[r_[key] for r_ in rows_ if a_<=r_['look']<=b_ and r_[key] is not None]; return float(np.median(v)) if v else None
        tls_all=tls70+tls
        blocks[seed]={}
        for a_,b_ in BLOCKS:
            blocks[seed][f'{a_}-{b_}']={'looks':[a_,b_],'update_range':[a_*EVERY,b_*EVERY],
                'E0071_raw_dev_nll_median':med(rC,a_,b_),'E0071_ema_dev_nll_median':med(eC,a_,b_),'E0071_train_loss_median':med(t71,a_,b_),'E0071_train_loss_original_rows_median':splitmed(tls_all,'train_loss_original_rows_0_6143',a_,b_),'E0071_train_loss_new_rows_median':splitmed(tls_all,'train_loss_new_rows_6144_12287',a_,b_),
                'E0071_training_subset_nll_raw_median':smed(sl71,sr71,a_,b_),'E0071_training_subset_nll_ema_median':smed(sl71,se71,a_,b_),'E0071_training_subset_nll_train_extra_03_raw_median':smed(slN,srN,a_,b_),'E0071_training_subset_nll_train_extra_03_ema_median':smed(slN,seN,a_,b_),'training_subset_looks_in_block':[l for l in sl71 if a_<=l<=b_]}
        blocks[seed]['E0070_block_2760-2880_from_E0070_own_sealed_files']={'looks':[2760,2880],'E0070_raw_dev_nll_median':med(r70c,2760,2880),'E0070_ema_dev_nll_median':med(e70c,2760,2880),'E0070_train_loss_median':med(t70,2760,2880),'E0070_train_loss_original_rows_median':splitmed(tls70,'train_loss_original_rows_0_6143',2760,2880),'E0070_train_loss_new_rows_median':splitmed(tls70,'train_loss_new_rows_6144_12287',2760,2880),'E0070_training_subset_nll_raw_median':smed(sl70,sr70,2760,2880),'E0070_training_subset_nll_ema_median':smed(sl70,se70,2760,2880),'E0070_training_subset_nll_train_extra_03_raw_median':smed(sub70['looks'],sub70['raw_training_subset_nll_train_extra_03_by_look'],2760,2880),'E0070_training_subset_nll_train_extra_03_ema_median':smed(sub70['looks'],sub70['ema_training_subset_nll_train_extra_03_by_look'],2760,2880)}
        blocks[seed]['minimum']={'E0071_raw_dev_nll_min':min(rC),'E0071_raw_min_look':int(np.argmin(rC)),'E0071_ema_dev_nll_min':min(eC),'E0071_ema_min_look':int(np.argmin(eC)),'E0070_raw_dev_nll_min':min(r70c),'E0070_raw_min_look':int(np.argmin(r70c)),'E0070_ema_dev_nll_min':min(e70c),'E0070_ema_min_look':int(np.argmin(e70c)),'E0071_raw_dev_nll_at_final_look':rC[-1],'E0071_ema_dev_nll_at_final_look':eC[-1],'E0070_raw_dev_nll_at_final_look':r70c[-1],'E0070_ema_dev_nll_at_final_look':e70c[-1],'segment_only_E0071_raw_min':min(rC[E70_LOOKS:]),'segment_only_E0071_raw_min_look':E70_LOOKS+int(np.argmin(rC[E70_LOOKS:])),'segment_only_E0071_ema_min':min(eC[E70_LOOKS:]),'segment_only_E0071_ema_min_look':E70_LOOKS+int(np.argmin(eC[E70_LOOKS:]))}
        blocks[seed]['selected_looks_training_subset_nll']=sub71['selected_looks']; blocks[seed]['E0070_training_subset_nll_at_E0070_selected_looks']=sub70['selected_looks']
        blocks[seed]['note']='inclusive look indices (192 updates apart); raw callback on the original 64 development graphs; training loss is the mean per-graph training loss during the 192 updates of each look (look 0 has none), looks 0-1,440 from E0065 sealed learning curve, looks 1,441-2,880 from E0070, looks 2,881-4,320 from this record; the original/new-row split exists for looks 1,441-4,320 only; training-subset NLL is the first 64 pool rows (and, separately, the first 64 train-extra-03 rows) in original orientation, recorded every 12th look, descriptive only; presentation counts: pilot rows 2,160 at E0070 end, 2,880 at E0071 end; train-extra-03 rows 720 at E0070 end, 1,440 at E0071 end; null where a record has no data in the block'
        # end-of-budget dynamics (descriptive): least-squares slopes against update count
        def nll_slope(c,first,last):
            xs=np.array([l*EVERY for l in range(first,last+1)],dtype=np.float64); ys=np.array(c[first:last+1],dtype=np.float64); return float(np.polyfit(xs,ys,1)[0]*1e5)
        endbs[seed]={'window_looks':[END_WIN,NLOOK-1],'E0070_window_looks':[E70_WIN,E70_LOOKS-1],'units':{'nll':'nats per 100,000 updates (least-squares slope of the development NLL against update count)','f1':'F1 per 10,000 updates (least-squares slope of the fixed-cutoff free F1 curve, looks every 6th)'},
                     'E0071_ema_nll_slope':nll_slope(eC,END_WIN,NLOOK-1),'E0071_raw_nll_slope':nll_slope(rC,END_WIN,NLOOK-1),'E0070_ema_nll_slope':nll_slope(e70c,E70_WIN,E70_LOOKS-1),'E0070_raw_nll_slope':nll_slope(r70c,E70_WIN,E70_LOOKS-1),
                     'E0071_ema_nll_minimum_look':int(np.argmin(eC)),'E0071_looks_between_ema_nll_minimum_and_end':int(NLOOK-1-np.argmin(eC)),'E0070_ema_nll_minimum_look':int(np.argmin(e70c)),'E0070_looks_between_ema_nll_minimum_and_end':int(E70_LOOKS-1-np.argmin(e70c)),
                     'batch14_review_reference_for_E0070':{k_:v_[seed] for k_,v_ in E70_REVIEW_END.items()}}
        pl70=read(S.r70/f'{seed}/fit/pre_clip_grad_norm_per_look.json'); pl71=read(fitdir/'pre_clip_grad_norm_per_look.json'); lookrows=pl70['looks']+pl71['looks']
        n70=np.array(read(S.r70/f'{seed}/fit/pre_clip_grad_norms.json')['norms_by_update'],dtype=np.float64); n71=np.array(read(fitdir/'pre_clip_grad_norms.json')['norms_by_update'],dtype=np.float64)
        clipblocks={}
        for a_,b_ in BLOCKS:
            ls_=[r_ for r_ in lookrows if a_<=r_['look']<=b_]
            clipblocks[f'{a_}-{b_}']={'looks':[a_,b_],'median_of_per_look_median_pre_clip_norm':float(np.median([r_['median_pre_clip_norm'] for r_ in ls_])) if ls_ else None,'max_pre_clip_norm':max([r_['max_pre_clip_norm'] for r_ in ls_]) if ls_ else None,'count_above_1e4':sum(r_['count_above_1e4'] for r_ in ls_),'updates_clip_active_norm_above_1000':sum(r_['updates_clip_active_norm_above_1000'] for r_ in ls_),'clip_active_fraction':sum(r_['updates_clip_active_norm_above_1000'] for r_ in ls_)/(EVERY*len(ls_)) if ls_ else None,'median_clip_coefficient':float(np.median([r_['median_clip_coefficient'] for r_ in ls_])) if ls_ else None}
        def nstats(x): return {'median_pre_clip_norm':float(np.median(x)),'max_pre_clip_norm':float(x.max()),'count_above_1e4':int((x>1e4).sum()),'updates_norm_above_1000':int((x>S_CLIP).sum()),'clip_active_fraction_at_1000':float((x>S_CLIP).mean()),'percentiles_1_50_90_99_99.9_100':[float(v) for v in np.percentile(x,[1,50,90,99,99.9,100])],'updates':int(len(x)),'all_finite':bool(np.isfinite(x).all())}
        clipsum[seed]={'segment_updates_552961_to_829440':nstats(n71),'E0070_segment_updates_276481_to_552960':nstats(n70),'by_block':clipblocks}
        tn65=read(S.r65/f'{seed}/fit/wide_norm_trajectory.json'); tn70=read(S.r70/f'{seed}/fit/wide_norm_trajectory.json'); tn71=read(fitdir/'wide_norm_trajectory.json')
        def stitch(key): return list(tn65[key])+list(tn70[key])+list(tn71[key])
        def trj(nr,ne):
            nr=np.array(nr); ne=np.array(ne)
            return {'raw_norm_at_look_0':float(nr[0]),'raw_norm_at_look_1440_E0065_end':float(nr[E65_LOOKS-1]),'raw_norm_at_look_2880_E0070_end':float(nr[E70_LOOKS-1]),'raw_norm_max':float(nr.max()),'raw_norm_max_look':int(nr.argmax()),'raw_norm_at_raw_selected_look':float(nr[loaded['raw']['epoch']]),'ema_norm_at_ema_selected_look':float(ne[loaded['ema']['epoch']]),'raw_norm_final':float(nr[-1]),'ema_norm_final':float(ne[-1]),'raw_norm_every_12_looks':[float(x) for x in nr[::12]],'ema_norm_every_12_looks':[float(x) for x in ne[::12]],'monotone_nondecreasing_fraction':float(np.mean(np.diff(nr)>=0))}
        NK={'branch_out':('branch_out_raw_norm_by_look','branch_out_ema_norm_by_look'),'branch2_out':('branch2_out_raw_norm_by_look','branch2_out_ema_norm_by_look'),'branch_in':('branch_in_raw_norm_by_look','branch_in_ema_norm_by_look'),'branch2_in':('branch2_in_raw_norm_by_look','branch2_in_ema_norm_by_look'),'first_glob':('first_glob_raw_norm_by_look','first_glob_ema_norm_by_look'),'second_glob':('second_glob_raw_norm_by_look','second_glob_ema_norm_by_look'),'first_glob2':('first_glob2_raw_norm_by_look','first_glob2_ema_norm_by_look'),'second_glob2':('second_glob2_raw_norm_by_look','second_glob2_ema_norm_by_look'),'second_wide':('second_wide_raw_norm_by_look','second_wide_ema_norm_by_look'),'third_pass':('third_raw_norm_by_look','third_ema_norm_by_look')}
        norms[seed]={'E0071':{k_:trj(stitch(kr_),stitch(ke_)) for k_,(kr_,ke_) in NK.items()}}
        rdist=read(fitdir/'raw_ema_distance.json'); norms[seed]['raw_to_EMA_parameter_distance']={'definition':rdist['definition'],'mean_abs_every_12_looks_from_2881':rdist['mean_abs_element_difference_by_look'][::12],'global_l2_every_12_looks_from_2881':rdist['global_l2_distance_by_look'][::12],'mean_abs_at_last_look':rdist['mean_abs_element_difference_by_look'][-1],'global_l2_at_last_look':rdist['global_l2_distance_by_look'][-1]}
        fcA=read(fitdir/'free_f1_curve.json'); fcB=read(fitdir/'free_f1_curve_at_E0058_cutoffs.json'); fc65=read(S.r65/f'{seed}/fit/free_f1_curve.json'); fc70A=read(S.r70/f'{seed}/fit/free_f1_curve.json'); fc70B=read(S.r70/f'{seed}/fit/free_f1_curve_at_E0058_cutoffs.json')
        assert fcA['cutoff']==fc65['cutoff']==fc70A['cutoff']==LOCK_CUT2[seed] and fcB['cutoff']==fc70B['cutoff']==LOCK_CUT[seed]
        curves[seed]={}
        for stname,key in (('raw','raw_mean_dev_free_f1'),('ema','ema_mean_dev_free_f1')):
            stA=list(fc65[key])+list(fc70A[key])+list(fcA[key]); lkA=list(fc65['looks'])+list(fc70A['looks'])+list(fcA['looks']); kmax=int(np.argmax(stA))
            def sl_(fc_,first,last=None): return dict(zip(('slope_per_10000_updates','points'),f1slope(fc_['looks'],fc_[key],first,EVERY,last)))
            curves[seed][stname]={'at_cutoff_0.52_0.58':{'cutoff':fcB['cutoff'],'E0071_slope_end_of_budget_looks_%d_%d'%(END_WIN,NLOOK-1):sl_(fcB,END_WIN),'E0070_slope_looks_%d_%d'%(E70_WIN,E70_LOOKS-1):sl_(fc70B,E70_WIN,E70_LOOKS-1),'E0071_max_f1_segment':max(fcB[key]),'E0071_look_of_max':fcB['looks'][int(np.argmax(fcB[key]))],'E0071_f1_at_last_look':fcB[key][-1],'E0070_f1_at_last_look':fc70B[key][-1],'E0071_points':len(fcB[key])},
                                  'at_cutoff_0.54_0.64':{'cutoff':fcA['cutoff'],'E0071_slope_end_of_budget_looks_%d_%d'%(END_WIN,NLOOK-1):sl_(fcA,END_WIN),'E0070_slope_looks_%d_%d'%(E70_WIN,E70_LOOKS-1):sl_(fc70A,E70_WIN,E70_LOOKS-1),'stitched_E0065_E0070_E0071_max_f1':stA[kmax],'stitched_look_of_max':lkA[kmax],'E0071_f1_at_last_look':fcA[key][-1],'E0070_f1_at_last_look':fc70A[key][-1],'E0065_f1_at_look_1440':fc65[key][-1],'stitched_points':len(stA)}}
        endbs[seed]['ema_f1_slopes_per_10000_updates_E0071_end_of_budget']={'cutoffs_0.54_0.64':curves[seed]['ema']['at_cutoff_0.54_0.64']['E0071_slope_end_of_budget_looks_%d_%d'%(END_WIN,NLOOK-1)],'cutoffs_0.52_0.58':curves[seed]['ema']['at_cutoff_0.52_0.58']['E0071_slope_end_of_budget_looks_%d_%d'%(END_WIN,NLOOK-1)]}
        endbs[seed]['ema_f1_slopes_per_10000_updates_E0070_looks_2640_2880']={'cutoffs_0.54_0.64':curves[seed]['ema']['at_cutoff_0.54_0.64']['E0070_slope_looks_%d_%d'%(E70_WIN,E70_LOOKS-1)],'cutoffs_0.52_0.58':curves[seed]['ema']['at_cutoff_0.52_0.58']['E0070_slope_looks_%d_%d'%(E70_WIN,E70_LOOKS-1)]}
        # per-graph development NLL and NLL per cover link (batch-14 finding 4) at E0065's end state and at this record's selected states
        es65_=torch.load(S.r65/f'{seed}/fit/resumable_end_state.pt',weights_only=True,map_location='cpu'); assert sha(S.r65/f'{seed}/fit/resumable_end_state.pt')==E65_END_SHA[seed]==S.e65_end_sha[seed]
        def state_model(st_):
            mm_=C.createB().eval(); mm_.load_state_dict({k_:v_.clone() for k_,v_ in st_.items()},strict=True); return mm_
        def passes_pilot(u_): return u_//192 if u_<=E65_TOTAL else E65_TOTAL//192+(u_-E65_TOTAL)//PB
        def passes_te03(u_): return 0 if u_<=E65_TOTAL else (u_-E65_TOTAL)//PB
        cov_={'pilot_rows_0_63':S.pool_cover[:SUB_ROWS],'train_extra_03_rows_6144_6207':S.pool_cover[NPOOL65:NPOOL65+SUB_ROWS],'development_64':S.raw_dev_cover}
        st_models={'E0065_end_raw':(state_model(es65_['raw']),E65_TOTAL),'E0065_end_ema':(state_model({**es65_['raw'],**es65_['ema']}),E65_TOTAL),'E0071_selected_raw':(models['raw'],192*loaded['raw']['epoch']),'E0071_selected_ema':(models['ema'],192*loaded['ema']['epoch'])}
        pgn={}
        for nm_,(mm_,u_) in st_models.items():
            with torch.no_grad(): vv_={'pilot_rows_0_63':C.pool_rows_nll(mm_,0),'train_extra_03_rows_6144_6207':C.pool_rows_nll(mm_,NPOOL65),'development_64':C.validation(mm_)}
            ent={'update':u_,'look':u_//192,'full_passes_completed_pilot_rows':passes_pilot(u_),'full_passes_completed_train_extra_03_rows':passes_te03(u_),'note_presentations':'each full pass presents every pool row once (orientation alternates by global pass parity); a partial pass in progress at a mid-pass look is not counted; development graphs are never trained on','sets':{}}
            for k_,v_ in vv_.items():
                nl_=v_.detach().double().numpy(); lk_=cov_[k_].flatten(1).sum(1).double().numpy(); assert nl_.shape==(64,) and lk_.shape==(64,) and (lk_>0).all()
                ent['sets'][k_]={'nll_per_graph':nl_.tolist(),'cover_links_per_graph':lk_.tolist(),'nll_per_cover_link_per_graph':(nl_/lk_).tolist(),'nll_mean':float(nl_.mean()),'nll_median':float(np.median(nl_)),'nll_per_cover_link_mean':float((nl_/lk_).mean()),'nll_per_cover_link_median':float(np.median(nl_/lk_)),'total_nll_over_total_links':float(nl_.sum()/lk_.sum()),'mean_cover_links':float(lk_.mean())}
            pgn[nm_]=ent
        baseline.write(out/str(seed)/('per_graph_nll'+ssuf+'.json'),pgn)
        pgns[seed]={nm_:{'update':e_['update'],'look':e_['look'],'full_passes_completed_pilot_rows':e_['full_passes_completed_pilot_rows'],'full_passes_completed_train_extra_03_rows':e_['full_passes_completed_train_extra_03_rows'],**{k_:{kk_:vv_ for kk_,vv_ in s_.items() if kk_ in ('nll_mean','nll_median','nll_per_cover_link_mean','nll_per_cover_link_median','total_nll_over_total_links','mean_cover_links')} for k_,s_ in e_['sets'].items()}} for nm_,e_ in pgn.items()}
        del es65_
''')
SC = R(SC, "'norm_summary':norms[seed],", "'norm_summary':norms[seed],'end_of_budget_dynamics':endbs[seed],'per_graph_nll_summary':pgns[seed],")
SC = between(SC, "    # descriptive (never used for selection or promotion): E0071-E0065", "    summary['reference_E0066']=", r'''    # descriptive (never used for selection or promotion): E0071-E0070 (matched reference), E0071-E0065 and the common-cutoff primary; EMA at each record's own selected state and cutoff, graph-paired, default_rng(20261202)
    e71={s_:np.array(F[s_]['ema'],dtype=np.float64) for s_ in SEEDS}; e65={s_:refv['E0065'][s_] for s_ in SEEDS}; e70={s_:refv['E0070'][s_] for s_ in SEEDS}; e66r={s_:refv['E0066'][s_] for s_ in SEEDS}
    def desc_contrast(name,vs,definition):
        b=baseline.bootstrap(vs); res='resolved' if (b['interval_95'][0]>0 or b['interval_95'][1]<0) else 'unresolved'
        return {'definition':definition,'contrast':b,'interval_excludes_zero':res=='resolved','called':res,**graph_counts(vs)}
    d70=[e71[s_]-e70[s_] for s_ in SEEDS]
    summary['descriptive_E0071_minus_E0070']=desc_contrast('E0071-E0070',d70,'Matched reference (the budget step at rate 0.001): EMA at each record\'s own selected look and cutoff (E0070 seed 7 look 2,851 cutoff 0.52, seed 17 look 2,864 cutoff 0.65). Identically zero if this record\'s selected EMA state is E0070\'s')
    summary['descriptive_E0071_minus_E0070']['identically_zero']=bool(all(bool(np.all(x==0)) for x in d70)); summary['descriptive_E0071_minus_E0070']['candidate_EMA_state_is_E0070_selected_EMA_state_by_seed']={str(s_):bool(sel_table[s_]['ema']['checkpoint_sha256']==E70_EMA_CK[s_]) for s_ in SEEDS}; summary['descriptive_E0071_minus_E0070']['E0070_ema_f1_by_seed']={str(s_):float(e70[s_].mean()) for s_ in SEEDS}
    summary['descriptive_E0071_minus_E0065']=desc_contrast('E0071-E0065',[e71[s_]-e65[s_] for s_ in SEEDS],'Two second halves at rate 0.001 against none: EMA at each record\'s own selected look and cutoff (E0065 seed 7 look 1,365 cutoff 0.61, seed 17 look 1,436 cutoff 0.60)')
    summary['descriptive_E0071_minus_E0065']['E0065_ema_f1_by_seed']={str(s_):float(e65[s_].mean()) for s_ in SEEDS}; summary['descriptive_E0071_minus_E0065']['E0070_minus_E0065_reference_mean']=float(np.mean([(e70[s_]-e65[s_]).mean() for s_ in SEEDS]))
    cc_={s_:np.array(G[(s_,'ema')][round(E66_EMA_REF[s_][0]*100)-1],dtype=np.float64) for s_ in SEEDS}
    summary['descriptive_common_cutoff_primary']=desc_contrast('E0071_ema_at_E0066_cutoffs-E0066_ema',[cc_[s_]-e66r[s_] for s_ in SEEDS],'The selected E0071 EMA state scored at E0066\'s locked EMA cutoffs (0.61 seed 7, 0.59 seed 17) minus E0066 EMA at the same cutoffs; not the primary')
    summary['descriptive_common_cutoff_primary']['cutoffs']={str(s_):E66_EMA_REF[s_][0] for s_ in SEEDS}; summary['descriptive_common_cutoff_primary']['E0071_ema_f1_at_E0066_cutoff_by_seed']={str(s_):float(cc_[s_].mean()) for s_ in SEEDS}
    summary['descriptive_ema_minus_own_raw']={'E0071':summary['paired']['ema_minus_raw'],'E0070_reference_mean_delta':E70_EMA_MINUS_RAW,'E0066_reference_mean_delta':E66_EMA_MINUS_RAW,'note':'reference values from the plan'}
    summary['end_of_budget_dynamics_by_seed']={str(s_):endbs[s_] for s_ in SEEDS}; summary['per_graph_nll_summary_by_seed']={str(s_):pgns[s_] for s_ in SEEDS}
    summary['reference_E0070']={'manifest_sha256':E70_MANIFEST,'end_state_sha256':E70_END_SHA,'ema_refs':{str(k):list(v) for k,v in E70_EMA_REF.items()},'raw_refs':{str(k):list(v) for k,v in E70_RAW_REF.items()},'ema_checkpoint_sha256':E70_EMA_CK,'raw_checkpoint_sha256':E70_RAW_CK,'ema_selected_looks':E70_EMA_EP,'raw_selected_looks':E70_RAW_EP,'ema_f1_mean':float(np.mean([e70[s_].mean() for s_ in SEEDS]))}
''')
SC = R(SC, "and all(v['passed'] for v in rsg.values()) and all(v['passed'] for v in frg.values()) and all(v['passed'] for v in fpg.values())", "and all(v['passed'] for v in rsg.values()) and all(v['passed'] for v in fpg.values())")
for bad in ('e67', 'e68', 'frg', 'r65[', 'refv[\'E0067', 'LR_LOAD'):
    assert bad not in SC, (bad, [SC[max(0, m.start() - 100):m.start() + 100] for m in re.finditer(re.escape(bad), SC)][:3])
t = t[:j0] + SC + t[j1:]
for bad in ('tempfile', 'unlink', 'rmtree', 'e67_stream', 'E67_TRACE', 'E67_PPO', 'first_update_ratio', 'resume_lr', 'LR_LOAD', 'LR_CTL', 'adam_factory_ctl', 'RATIO_TOL', 'regen_stream(seed,PASS_SEG)', 'E0070_SMOKE'):
    assert bad not in t, bad
(H / 'run_experiment.py').write_text(t)

# =====================================================================================================  launcher, sealer, verifier, analysis, digests, pipeline
def from70(name): return (X / 'E0070' / name).read_text().replace('E0070', 'E0071')

l = from70('launch.py')
l = R(l, "BASE_COMMIT = '6541636372f0d85bef531b3ce13b4bb2b7b30f05'", "BASE_COMMIT = '%s'" % COMMIT)
l = R(l, "LAUNCH_COMMIT = '6541636372f0d85bef531b3ce13b4bb2b7b30f05'   # launch commit named by the assignment", "LAUNCH_COMMIT = '%s'   # launch commit named by the assignment (the checkout HEAD may be later by a state-only commit; recorded as launch_head_commit)" % COMMIT)
l = R(l, "PLAN_SHA = '8a84dc97ba7886e9a2e86efded77d6ad0f5093c67b6eebafea2bb75f90859385'", "PLAN_SHA = '%s'" % PLAN)
e70locks = "HERE/'pipeline.py', HERE/'build_runner.py', HERE/'check_digests.py', HERE.parent/'E0070/plan.md', HERE.parent/'E0070/run_experiment.py', HERE.parent/'E0070/launch.py', HERE.parent/'E0070/seal.py', HERE.parent/'E0070/verify_seal.py', HERE.parent/'E0070/analysis_extra.py', HERE.parent/'E0070/pipeline.py', HERE.parent/'E0070/build_runner.py', HERE.parent/'E0070/check_digests.py', HERE.parent/'E0070/result.md', HERE.parent.parent/'proposals/batch-15.md', HERE.parent.parent/'reviews/batch-14.md', ARCHIVE/'E0070/attempt-01/artifact-manifest.json', ARCHIVE/'E0070/attempt-01/summary.json', ARCHIVE/'E0070/attempt-01/preflight/dual_checks.json'"
for s_ in (7, 17):
    e70locks += ", ARCHIVE/'E0070/attempt-01/%d/fit/resumable_end_state.pt', ARCHIVE/'E0070/attempt-01/%d/fit/ema_validation_curve.json', ARCHIVE/'E0070/attempt-01/%d/ema/checkpoint.pt', ARCHIVE/'E0070/attempt-01/%d/raw/checkpoint.pt', ARCHIVE/'E0070/attempt-01/%d/ema/grid_f1_per_graph_99_thresholds.npy', ARCHIVE/'E0070/attempt-01/%d/raw/grid_f1_per_graph_99_thresholds.npy'" % ((s_,) * 6)
l = R(l, "    HERE.parent/'E0066/plan.md', ", "    " + e70locks + ",\n    HERE.parent/'E0066/plan.md', ")
l = R(l, "    assert probe.read_bytes()==payload   # create, write, fsync, read-back; the probe file is left in place (nothing is deleted under the attempt directory)", "    assert probe.read_bytes()==payload   # create, write, fsync, read-back; the probe file is left in place (nothing is deleted under the attempt directory)")
l = R(l, ",*[BASE/f'preflight{pre_suffix}/{s}/first_update_ratio_gate.json' for s in (7,17)]]", "]")
l = R(l, "    for seed in (7,17): assert json.loads((p/str(seed)/'first_update_ratio_gate.json').read_text())['passed'] and json.loads((p/str(seed)/'cache_prefix_gate.json').read_text())['passed']\n", "    for seed in (7,17): assert json.loads((p/str(seed)/'cache_prefix_gate.json').read_text())['passed']\n")
assert 'unlink' not in l and 'rmtree' not in l and 'tempfile' not in l
(H / 'launch.py').write_text(l)

s = from70('seal.py')
s = R(s, "EXPECTED_PLAN='8a84dc97ba7886e9a2e86efded77d6ad0f5093c67b6eebafea2bb75f90859385'", "EXPECTED_PLAN='%s'" % PLAN)
s = R(s, "BASE_COMMIT='6541636372f0d85bef531b3ce13b4bb2b7b30f05'", "BASE_COMMIT='%s'\nEXPECTED_E70_MANIFEST='1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2'" % COMMIT)
s = R(s, "LAUNCH_COMMIT='6541636372f0d85bef531b3ce13b4bb2b7b30f05'", "LAUNCH_COMMIT='%s'" % COMMIT)
s = R(s, "('E0067',EXPECTED_E67_MANIFEST),('E0068',EXPECTED_E68_MANIFEST),('E0054',", "('E0067',EXPECTED_E67_MANIFEST),('E0068',EXPECTED_E68_MANIFEST),('E0070',EXPECTED_E70_MANIFEST),('E0054',")
s = R(s, "'resumed_from_E0065_manifest_sha256':summary['E0065_manifest_sha256'],", "'resumed_from_E0070_manifest_sha256':summary['E0070_manifest_sha256'],'reference_E0065_manifest_sha256':summary['E0065_manifest_sha256'],")
assert 'unlink' not in s and 'rmtree' not in s
(H / 'seal.py').write_text(s)
(H / 'verify_seal.py').write_text(from70('verify_seal.py'))
(H / 'analysis_extra.py').write_text(from70('analysis_extra.py'))

d = from70('check_digests.py')
d = R(d, "for e in ('E0061','E0062','E0063','E0064','E0065','E0066','E0067','E0068')}", "for e in ('E0061','E0062','E0063','E0064','E0065','E0066','E0067','E0068','E0070')}")
(H / 'check_digests.py').write_text(d)

p = from70('pipeline.py')
p = R(p, "- plan SHA-256 `8a84dc97ba7886e9a2e86efded77d6ad0f5093c67b6eebafea2bb75f90859385`; base and launch commit `6541636372f0d85bef531b3ce13b4bb2b7b30f05`", "- plan SHA-256 `%s`; launch commit `%s`" % (PLAN, COMMIT))
p = R(p, "if k.startswith('descriptive_') or k in ('reference_E0066', 'reference_E0067_E0068')", "if k.startswith('descriptive_') or k in ('reference_E0066', 'reference_E0070', 'end_of_budget_dynamics_by_seed', 'per_graph_nll_summary_by_seed')")
p = between(p, "        f = pre / str(s) / 'first_update_ratio_gate.json'\n", "        f = pre / str(s) / 'time_projection.json'\n", "        for gn in ('cache_prefix_gate', 'optimizer_gate'):\n            f = pre / str(s) / f'{gn}.json'\n            if f.exists(): d = json.loads(f.read_text()); add(f\"- {gn} seed {s}: passed={d.get('passed')}\")\n")
assert 'first_update_ratio' not in p and 'unlink' not in p
(H / 'pipeline.py').write_text(p)
print('built', [f.name for f in sorted(H.glob('*.py'))])
