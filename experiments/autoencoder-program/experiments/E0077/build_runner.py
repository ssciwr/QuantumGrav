"""Provenance helper (not part of the run): builds E0077's run_experiment.py from E0076's committed runner (57a1625f..., digest asserted), which is E0075's (de39101a...), E0073 attempt-02's (2cbc788f...), E0072's,
H0001 attempt-02's and E0071's. Every replacement is exact-once (asserted).

Changes, and why (the plan's "Changes" list):
- E0076's runner has no code that writes the rate. E0077 adds the single constant-rate switch of E0073 attempt-02 (LR_NEW in its build_runner.py, d7ce8874...): module-level LR_NEW (None = the loaded rate 0.0005).
  When a run resumes from E0073's end state (update 829,440), the loaded group lr is asserted to be 0.0005 (never set at load), the resume checks are recorded, and then the single group's lr is set to LR_NEW
  (0.00025) exactly once, before the first optimizer.step(). A state saved inside this record's segment (update > 829,440) must carry LR_NEW (asserted at load, never set).
- full_pool_gate: the lr log is gated constant at 0.00025 (the stage script sets LR_NEW before calling it; the gate also asserts LR_NEW == 0.00025).
- EXPERIMENT_ID is E0077; E76_* constants are renamed E77_* (the start update 829,440, the loaded rate 0.0005, the stream passes 1,440) and E77_LR1 = 0.00025 is added.
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; H76 = H.parent / 'E0076'
SRC_SHA = '57a1625f450303c8b6a63a291d10c44f507884b41659a23b7905459def8e8b41'
src = (H76 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest() == SRC_SHA
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


R(t.splitlines()[0] + '\n', '"""E0077 runner: E0076\'s runner (57a1625f..., itself E0075\'s de39101a..., E0073 attempt-02\'s 2cbc788f..., E0072\'s, H0001 attempt-02\'s and E0071\'s) with the single constant-rate switch LR_NEW (0.0005 -> 0.00025, once, before the first step), the dense-state hook DENSE_HOOK and the full-pool gate adapted to E0073\'s end state at the new rate (see build_runner.py). Built by build_runner.py."""\n')
R('EXPERIMENT_ID="E0076"', 'EXPERIMENT_ID="E0077"')
R("E76_START=829440; E76_LR0=0.0005; E76_STREAM_PASSES=1440   # E0076: the loaded state is E0073's resumable end state at update 829,440 (stream pass 1,440), whose group lr is exactly 0.0005; no code writes the rate",
  "E77_START=829440; E77_LR0=0.0005; E77_LR1=0.00025; E77_STREAM_PASSES=1440   # E0077: the loaded state is E0073's resumable end state at update 829,440 (stream pass 1,440), whose group lr is exactly 0.0005\nLR_NEW=None   # E0077: the rate set ONCE on the single group after the lr-0.0005 load assertion, when resuming E0073's end state at update 829,440 (None = the loaded 0.0005); the only code path that writes the rate")
R("        _exp_lr=E76_LR0   # E0076: the loaded 829,440 state and every state saved inside this constant-rate segment carry 0.0005 (asserted below, never set)\n",
  "        _exp_lr=E77_LR0 if (LR_NEW is None or resume['updates']==E77_START) else LR_NEW   # E0077: E0073's end state (829,440) carries 0.0005; a state saved inside this record's segment carries LR_NEW (asserted below, never set at load)\n")
R("    else: look([])\n",
  "        if LR_NEW is not None and resume['updates']==E77_START:   # E0077: the loaded lr (0.0005) was asserted above and recorded in restore_checks; set the single group's lr ONCE, before the first optimizer.step()\n            assert len(optimizer.param_groups)==1 and optimizer.param_groups[0]['lr']==E77_LR0\n            for g_ in optimizer.param_groups: g_['lr']=LR_NEW\n    else: look([])\n")
R('assert U0==E76_START', 'assert U0==E77_START and LR_NEW==E77_LR1')
R("LR_NEW=None   # E0077:", "REF_TRACE_E0076=None   # E0077: E0076's archived actual_update_trace.json as an int64 array (276,480, 32), set by the stage script; the full-pool gate compares its 768 batches with the first 768 entries\nLR_NEW=None   # E0077:")
R("         'first_update_batch_equals_loaded_next_batch_indices':seg[0].tolist()==es['next_batch_indices'],", "         'first_768_updates_equal_E0076_archived_trace':REF_TRACE_E0076 is not None and REF_TRACE_E0076.shape==(276480,32) and bool(np.array_equal(seg,REF_TRACE_E0076[:GU])),'first_update_batch_equals_loaded_next_batch_indices':seg[0].tolist()==es['next_batch_indices'],")
R("E76_STREAM_PASSES", "E77_STREAM_PASSES", 2)
R("'learning_rate_constant_0.0005':all(x==[E76_LR0] for x in R.lrlog.lrs) and E76_LR0==0.0005 and",
  "'learning_rate_constant_0.00025':all(x==[E77_LR1] for x in R.lrlog.lrs) and E77_LR1==0.00025 and LR_NEW==E77_LR1 and")
R("constant lr 0.0005.", "constant lr 0.00025 (the single switch from the loaded 0.0005).")
assert 'E76_' not in t, [l for l in t.splitlines() if 'E76_' in l][:3]
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest())
