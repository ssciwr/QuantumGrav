"""Provenance helper (not part of the run): builds E0073's run_experiment.py from E0072's committed runner (74f7b008..., digest asserted), which is H0001 attempt-02's runner (cb0c7210...) with
E0072's schedule hook, itself E0071's committed runner (a500c7d9...). Every replacement is exact-once (asserted).

Changes, and why:
- HERE keeps pointing at E0071's folder (one level up from this record's folder is `experiments/`), so every inherited relative path and digest check is unchanged.
- E0072's per-update schedule hook LR_SCHED is removed entirely (no schedule). New module-level LR_NEW (None = inherited constant rate 0.001): when a run resumes from E0070's end state (update 552,960),
  the loaded group lr is asserted to be 0.001 (never set at load), the resume checks are recorded, and then the single group's lr is set to LR_NEW exactly once, before the first optimizer.step().
- A state saved inside this record's segment (update > 552,960) must carry LR_NEW (asserted at load; never set).
- EXPERIMENT_ID is E0073.
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; H72 = H.parents[1] / 'E0072'
SRC_SHA = '74f7b008dd6aa9ca28dbcd6960725df9e90072b7b684edbab0f07df9e9c3e76b'
src = (H72 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest() == SRC_SHA
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


R(t.splitlines()[0] + '\n', '"""E0073 runner: E0072\'s runner (74f7b008..., itself H0001 attempt-02\'s cb0c7210... and E0071\'s a500c7d9...) with the schedule hook replaced by the single constant-rate switch LR_NEW (see build_runner.py). Built by build_runner.py."""\n')
R('EXPERIMENT_ID="E0072"', 'EXPERIMENT_ID="E0073"')
R("HERE=SELF.parents[1]/'E0071'", "HERE=SELF.parents[2]/'E0071'")   # attempt-02: one level deeper
R("LR_SCHED=None   # E0072: callable update -> learning rate, set per update before optimizer.step() when not None", "LR_NEW=None   # E0073: constant rate set ONCE on the single group after the lr-0.001 load assertion, when resuming E0070's end state (None = inherited 0.001)")
R("                if LR_SCHED is not None:\n                    _lr_sched=LR_SCHED(len(trace)+1)\n                    for _g_ in optimizer.param_groups: _g_['lr']=_lr_sched\n", "")
R("_exp_lr=LR0 if (LR_SCHED is None or resume['updates']==E70_TOTAL) else LR_SCHED(resume['updates'])   # E0072: the loaded 483,840 state carries 0.001; a state saved inside the scheduled segment carries the rate of its last update",
  "_exp_lr=LR0 if (LR_NEW is None or resume['updates']==E70_TOTAL) else LR_NEW   # E0073: E0070's end state (552,960) carries 0.001; a state saved inside this record's segment carries LR_NEW")
R("    else: look([])\n",
  "        if LR_NEW is not None and resume['updates']==E70_TOTAL:   # E0073: the loaded lr (0.001) was asserted above and recorded in restore_checks; set the single group's lr ONCE, before the first optimizer.step()\n            assert len(optimizer.param_groups)==1\n            for g_ in optimizer.param_groups: g_['lr']=LR_NEW\n    else: look([])\n")
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest())
