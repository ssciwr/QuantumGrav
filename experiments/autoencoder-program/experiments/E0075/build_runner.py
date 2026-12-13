"""Provenance helper (not part of the run): builds E0075's run_experiment.py from E0073 attempt-02's committed runner (2cbc788f..., digest asserted), which is E0072's with the schedule hook replaced
by a constant-rate switch, itself H0001 attempt-02's (cb0c7210...) and E0071's (a500c7d9...). Every replacement is exact-once (asserted).

Changes, and why (the plan's step-1 list):
- HERE keeps pointing at E0071's folder (E0075's sources sit directly under experiments/E0075/, so the experiments folder is parents[1]); every inherited relative path and digest check is unchanged.
- E0073's constant-rate switch LR_NEW is removed entirely (no constant-rate switch remains). New module-level LR_SCHED (None = the loaded rate): a callable update -> learning rate, set on the single group
  before each optimizer.step() (the hook of E0072's runner 74f7b008..., restored at the same place, after before_step and before optimizer.step()).
- E75_START = 760,320 is the loaded state (E0073's resumable state): its group lr is asserted to be exactly 0.0005 at load (never set at load). A state saved inside this record's segment must carry
  LR_SCHED(its update count) (asserted at load; never set).
- EXPERIMENT_ID is E0075.
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; H73 = H.parent / 'E0073/attempt-02'
SRC_SHA = '2cbc788f2b87a4d6df5d65a4019d7e12d5cae203f1c2e5c1dcc454721ae5d3dc'
src = (H73 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest() == SRC_SHA
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


R(t.splitlines()[0] + '\n', '"""E0075 runner: E0073 attempt-02\'s runner (2cbc788f..., itself E0072\'s 74f7b008..., H0001 attempt-02\'s cb0c7210... and E0071\'s a500c7d9...) with the constant-rate switch replaced by the per-update schedule hook LR_SCHED (see build_runner.py). Built by build_runner.py."""\n')
R('EXPERIMENT_ID="E0073"', 'EXPERIMENT_ID="E0075"')
R("HERE=SELF.parents[2]/'E0071'", "HERE=SELF.parents[1]/'E0071'")
R("LR_NEW=None   # E0073: constant rate set ONCE on the single group after the lr-0.001 load assertion, when resuming E0070's end state (None = inherited 0.001)",
  "LR_SCHED=None   # E0075: callable update -> learning rate, set on the single group before each optimizer.step() when not None (None = the loaded rate)\nE75_START=760320; E75_LR0=0.0005   # E0075: the loaded state is E0073's resumable state at update 760,320, whose group lr is exactly 0.0005")
R("_exp_lr=LR0 if (LR_NEW is None or resume['updates']==E70_TOTAL) else LR_NEW   # E0073: E0070's end state (552,960) carries 0.001; a state saved inside this record's segment carries LR_NEW",
  "_exp_lr=E75_LR0 if (LR_SCHED is None or resume['updates']==E75_START) else LR_SCHED(resume['updates'])   # E0075: the loaded 760,320 state carries 0.0005; a state saved inside the scheduled segment carries the rate of its last update")
R("        if LR_NEW is not None and resume['updates']==E70_TOTAL:   # E0073: the loaded lr (0.001) was asserted above and recorded in restore_checks; set the single group's lr ONCE, before the first optimizer.step()\n            assert len(optimizer.param_groups)==1\n            for g_ in optimizer.param_groups: g_['lr']=LR_NEW\n", "")
R("                if before_step is not None: before_step(optimizer,len(trace)+1)\n                optimizer.step()\n",
  "                if before_step is not None: before_step(optimizer,len(trace)+1)\n                if LR_SCHED is not None:\n                    _lr_sched=LR_SCHED(len(trace)+1)\n                    for _g_ in optimizer.param_groups: _g_['lr']=_lr_sched\n                optimizer.step()\n")
assert 'LR_NEW' not in t
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest())
