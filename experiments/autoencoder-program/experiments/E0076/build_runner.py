"""Provenance helper (not part of the run): builds E0076's run_experiment.py from E0075's committed runner (de39101a..., digest asserted), which is E0073 attempt-02's (2cbc788f...) with the schedule hook LR_SCHED.
Every replacement is exact-once (asserted).

Changes, and why (the plan's "Changes" list):
- The per-update schedule hook LR_SCHED is removed entirely: no code writes the optimizer's lr. The loaded group's lr is asserted to equal E76_LR0 = 0.0005 at load (never set), also for a state saved inside this record's segment.
- E76_START = 829,440 (E0073's resumable end state), E76_STREAM_PASSES = 1,440 (stream passes consumed before the segment).
- DENSE_HOOK: module-level callable (look, raw_state, ema_state, validation_nll) invoked inside the validation callback after the EMA evaluation (dense state archive).
- full_pool_gate is adapted to resume from E0073's end state (global passes 2,881 and 2,882; stream passes 1,441 and 1,442; lr constant 0.0005).
- EXPERIMENT_ID is E0076.
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; H75 = H.parent / 'E0075'
SRC_SHA = 'de39101a4de90f786bc2e28e73a7eeae6af6600c6ccf13ea9cc31eb043f85abf'
src = (H75 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest() == SRC_SHA
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


NEW_GATE = r'''def full_pool_gate(S,C,es):
    """12,288-row pool, 768 updates resumed from E0073's end state (update 829,440; global passes 2,881 and 2,882, stream passes 1,441 and 1,442): stream against an independently regenerated randperm(12288) (passes 1,441 and 1,442 after 1,440 advanced), orientation, restore checks, pool rows, duals (every row of the pool, and a dual-presented batch of new rows through the training path), constant lr 0.0005."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view; GU=2*PB; U0=int(es['updates']); assert U0==E76_START
    R=run_fit(S,C,view,U0+GU,zero,optimizer_factory=adam_factory,track_updates=True,every=EVERY,resume=es)
    reg,perms,st1440,perm1440,_fin=regen_stream(C.seed,E76_STREAM_PASSES+2,skip=E76_STREAM_PASSES); seg=np.array(R.trace[U0:],dtype=np.int64)
    perm_ok=all(torch.equal(p.sort().values,torch.arange(NPOOL)) for p in perms); flat=[i for b in R.trace[U0:] for i in b]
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
    chk={'stream_generator_seed_is_20261215_plus_seed':STREAM_SEED0+C.seed==20261215+C.seed,'updates_829441_to_829824_equal_regenerated_pass_1441':bool(np.array_equal(seg[:PB],reg[:PB])),'updates_829825_to_830208_equal_regenerated_pass_1442':bool(np.array_equal(seg[PB:2*PB],reg[PB:2*PB])),
         'first_update_batch_equals_loaded_next_batch_indices':seg[0].tolist()==es['next_batch_indices'],'loaded_order_state_and_perm_equal_regenerated_after_1440_passes':bool(torch.equal(es['order_state'],st1440)) and bool(torch.equal(es['perm'],perm1440)),'every_regenerated_pass_is_a_permutation_of_0_12287':bool(perm_ok),'pass_2881_covers_all_12288_rows_once':pass1,'pass_2882_covers_all_12288_rows_once':pass2,
         'pass_2881_is_original_orientation':bool((~R.flags[:PB]).all()),'pass_2882_is_dual_orientation':bool(R.flags[PB:2*PB].all()),'orientation_log_is_O_x384_then_D_x384':flat_flags=='O'*PB+'D'*PB,'new_rows_used_in_768_updates':len(new_rows_used),
         'restore_checks_all_true':all(R.result['restore_checks'].values()),'restore_checks':R.result['restore_checks'],
         'new_rows_loaded_equal_generated_covers_and_E0065_pool_prefix_unchanged':new_rows_loaded,'dual_tensor_equals_flipped_transposed_original_all_12288_rows':duals_all_rows,'dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite':dual_batch_ok,'batch_trace_len':len(R.trace),
         'learning_rate_constant_0.0005':all(x==[E76_LR0] for x in R.lrlog.lrs) and E76_LR0==0.0005 and len(R.lrlog.lrs)==GU and R.lrlog.types=={torch.optim.Adam} and R.lrlog.groups=={1},
         'adam_steps_829440_plus_768':sorted({int(v['step']) for v in R.st['end_state']['adam']['state'].values()})==[U0+GU]}
    req=tuple(k for k in chk if k not in ('restore_checks','new_rows_used_in_768_updates','batch_trace_len'))
    return {'seed':C.seed,'checks':chk,'passed':all(chk[k] for k in req) and len(new_rows_used)>0 and len(R.trace)==U0+GU,'raw_nll_looks_4321_to_4324':R.st['rcurve'],'seconds':R.result['seconds']}

'''
R(t.splitlines()[0] + '\n', '\"\"\"E0076 runner: E0075\'s runner (de39101a..., itself E0073 attempt-02\'s 2cbc788f..., E0072\'s, H0001 attempt-02\'s and E0071\'s) with the schedule hook removed (no code writes the rate), the dense-state hook DENSE_HOOK and the full-pool gate adapted to E0073\'s end state (see build_runner.py). Built by build_runner.py.\"\"\"\n')
R('EXPERIMENT_ID="E0075"', 'EXPERIMENT_ID="E0076"')
R("LR_SCHED=None   # E0075: callable update -> learning rate, set on the single group before each optimizer.step() when not None (None = the loaded rate)\nE75_START=760320; E75_LR0=0.0005   # E0075: the loaded state is E0073's resumable state at update 760,320, whose group lr is exactly 0.0005",
  "E76_START=829440; E76_LR0=0.0005; E76_STREAM_PASSES=1440   # E0076: the loaded state is E0073's resumable end state at update 829,440 (stream pass 1,440), whose group lr is exactly 0.0005; no code writes the rate\nDENSE_HOOK=None   # E0076: callable (look, raw_state, ema_state, validation_nll) invoked at every look after the EMA evaluation (dense state archive)")
R("        _exp_lr=E75_LR0 if (LR_SCHED is None or resume['updates']==E75_START) else LR_SCHED(resume['updates'])   # E0075: the loaded 760,320 state carries 0.0005; a state saved inside the scheduled segment carries the rate of its last update\n",
  "        _exp_lr=E76_LR0   # E0076: the loaded 829,440 state and every state saved inside this constant-rate segment carry 0.0005 (asserted below, never set)\n")
R("                if LR_SCHED is not None:\n                    _lr_sched=LR_SCHED(len(trace)+1)\n                    for _g_ in optimizer.param_groups: _g_['lr']=_lr_sched\n", "")
R("        if value<st['best']: st['best']=value; st['best_epoch']=epoch; st['best_state']=ema.state()\n",
  "        if value<st['best']: st['best']=value; st['best_epoch']=epoch; st['best_state']=ema.state()\n        if DENSE_HOOK is not None: DENSE_HOOK(epoch,{k:v.detach().clone() for k,v in model.state_dict().items()},ema.state(),value)\n")
i0 = t.index('def full_pool_gate(S,C,es):'); i1 = t.index('def cache_prefix_gate(S,C):'); t = t[:i0] + NEW_GATE.lstrip('\n') + t[i1:]
assert 'LR_SCHED' not in t and 'E75_' not in t
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest())
