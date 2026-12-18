"""Provenance helper (not part of the run): builds E0080's run_experiment.py from E0076's committed runner (57a1625f..., digest asserted), which is E0075's (de39101a...) without the schedule hook and with the dense-state hook.
Every replacement is exact-once (asserted).

Changes, and why (the plan's "Changes" list):
- E76_START = 829,440 / E76_STREAM_PASSES = 1,440 become E80_START = 1,105,920 (E0076's resumable end state) / E80_STREAM_PASSES = 2,160 (stream passes consumed before the segment); every E76_ name is renamed E80_.
  No code writes the optimizer's lr: the loaded group lr is asserted equal to E80_LR0 = 0.0005 at load (never set), also for a state saved inside this record's segment.
- full_pool_gate is adapted to resume from E0076's end state (global passes 3,601 and 3,602; stream passes 2,161 and 2,162; lr constant 0.0005).
- EXPERIMENT_ID is E0080.
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; H76 = H.parent / 'E0076'
SRC_SHA = '57a1625f450303c8b6a63a291d10c44f507884b41659a23b7905459def8e8b41'
src = (H76 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest() == SRC_SHA
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


NEW_GATE = r'''def full_pool_gate(S,C,es):
    """12,288-row pool, 768 updates resumed from E0076's end state (update 1,105,920; global passes 3,601 and 3,602, stream passes 2,161 and 2,162): stream against an independently regenerated randperm(12288) (passes 2,161 and 2,162 after 2,160 advanced), orientation, restore checks, pool rows, duals (every row of the pool, and a dual-presented batch of new rows through the training path), constant lr 0.0005."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view; GU=2*PB; U0=int(es['updates']); assert U0==E80_START
    R=run_fit(S,C,view,U0+GU,zero,optimizer_factory=adam_factory,track_updates=True,every=EVERY,resume=es)
    reg,perms,st2160,perm2160,_fin=regen_stream(C.seed,E80_STREAM_PASSES+2,skip=E80_STREAM_PASSES); seg=np.array(R.trace[U0:],dtype=np.int64)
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
    chk={'stream_generator_seed_is_20261215_plus_seed':STREAM_SEED0+C.seed==20261215+C.seed,'updates_1105921_to_1106304_equal_regenerated_pass_2161':bool(np.array_equal(seg[:PB],reg[:PB])),'updates_1106305_to_1106688_equal_regenerated_pass_2162':bool(np.array_equal(seg[PB:2*PB],reg[PB:2*PB])),
         'first_update_batch_equals_loaded_next_batch_indices':seg[0].tolist()==es['next_batch_indices'],'loaded_order_state_and_perm_equal_regenerated_after_2160_passes':bool(torch.equal(es['order_state'],st2160)) and bool(torch.equal(es['perm'],perm2160)),'every_regenerated_pass_is_a_permutation_of_0_12287':bool(perm_ok),'pass_3601_covers_all_12288_rows_once':pass1,'pass_3602_covers_all_12288_rows_once':pass2,
         'pass_3601_is_original_orientation':bool((~R.flags[:PB]).all()),'pass_3602_is_dual_orientation':bool(R.flags[PB:2*PB].all()),'orientation_log_is_O_x384_then_D_x384':flat_flags=='O'*PB+'D'*PB,'new_rows_used_in_768_updates':len(new_rows_used),
         'restore_checks_all_true':all(R.result['restore_checks'].values()),'restore_checks':R.result['restore_checks'],
         'new_rows_loaded_equal_generated_covers_and_E0065_pool_prefix_unchanged':new_rows_loaded,'dual_tensor_equals_flipped_transposed_original_all_12288_rows':duals_all_rows,'dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite':dual_batch_ok,'batch_trace_len':len(R.trace),
         'learning_rate_constant_0.0005':all(x==[E80_LR0] for x in R.lrlog.lrs) and E80_LR0==0.0005 and len(R.lrlog.lrs)==GU and R.lrlog.types=={torch.optim.Adam} and R.lrlog.groups=={1},
         'adam_steps_1105920_plus_768':sorted({int(v['step']) for v in R.st['end_state']['adam']['state'].values()})==[U0+GU]}
    req=tuple(k for k in chk if k not in ('restore_checks','new_rows_used_in_768_updates','batch_trace_len'))
    return {'seed':C.seed,'checks':chk,'passed':all(chk[k] for k in req) and len(new_rows_used)>0 and len(R.trace)==U0+GU,'raw_nll_looks_5761_to_5764':R.st['rcurve'],'seconds':R.result['seconds']}

'''
R(t.splitlines()[0] + '\n', '\"\"\"E0080 runner: E0076\'s runner (57a1625f..., itself E0075\'s de39101a..., E0073 attempt-02\'s 2cbc788f..., E0072\'s, H0001 attempt-02\'s and E0071\'s) with the start constants of E0076\'s end state (update 1,105,920, stream pass 2,160) and the full-pool gate adapted to it (see build_runner.py). Built by build_runner.py.\"\"\"\n')
R('EXPERIMENT_ID="E0076"', 'EXPERIMENT_ID="E0080"')
R("E76_START=829440; E76_LR0=0.0005; E76_STREAM_PASSES=1440   # E0076: the loaded state is E0073's resumable end state at update 829,440 (stream pass 1,440), whose group lr is exactly 0.0005; no code writes the rate",
  "E80_START=1105920; E80_LR0=0.0005; E80_STREAM_PASSES=2160   # E0080: the loaded state is E0076's resumable end state at update 1,105,920 (stream pass 2,160), whose group lr is exactly 0.0005; no code writes the rate")
R("DENSE_HOOK=None   # E0076:", "DENSE_HOOK=None   # E0080:")
R("        _exp_lr=E76_LR0   # E0076: the loaded 829,440 state and every state saved inside this constant-rate segment carry 0.0005 (asserted below, never set)\n",
  "        _exp_lr=E80_LR0   # E0080: the loaded 1,105,920 state and every state saved inside this constant-rate segment carry 0.0005 (asserted below, never set)\n")
i0 = t.index('def full_pool_gate(S,C,es):'); i1 = t.index('def cache_prefix_gate(S,C):'); t = t[:i0] + NEW_GATE.lstrip('\n') + t[i1:]
t = t.replace('E76_', 'E80_'); assert 'E76_' not in t
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest())
