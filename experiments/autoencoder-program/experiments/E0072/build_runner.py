"""Provenance helper (not part of the run): builds E0072's run_experiment.py from H0001 attempt-02's committed runner
(digest asserted), which is itself E0071's committed runner (a500c7d9...) built by H0001's build_runner.py. Every replacement is exact-once (asserted).

Changes, and why:
- HERE keeps pointing at E0071's folder (one level up from this record's folder is `experiments/`), so every inherited relative path and digest check is unchanged.
- LR_SCHED: module-level rate schedule (None = inherited constant rate). When set, fit_pool sets the single parameter group's lr to LR_SCHED(update) immediately before every optimizer.step(); the inherited LRLog pre-hook then records the scheduled rate per update.
- Resume lr assertion: a state loaded at update E70_TOTAL (483,840) must carry lr 0.001 (asserted, never set); a state saved inside the scheduled segment must carry the scheduled rate of its last update.
- EXPERIMENT_ID is E0072.
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; H1 = H.parent / 'H0001/attempt-02'
SRC_SHA = 'cb0c7210'
src = (H1 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest().startswith(SRC_SHA)
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


t = '"""E0072 runner: H0001 attempt-02\'s runner (cb0c7210..., E0071\'s with cross-host float equalities recorded) plus the linear learning-rate schedule hook LR_SCHED (see build_runner.py). Built by build_runner.py."""\n' + t
R("HERE=SELF.parents[2]/'E0071'", "HERE=SELF.parents[1]/'E0071'")
R('EXPERIMENT_ID="E0071"', 'EXPERIMENT_ID="E0072"')
R("XHOST={}   # H0001:", "LR_SCHED=None   # E0072: callable update -> learning rate, set per update before optimizer.step() when not None\nXHOST={}   # H0001:")
R("                optimizer.step()\n",
  "                if LR_SCHED is not None:\n                    _lr_sched=LR_SCHED(len(trace)+1)\n                    for _g_ in optimizer.param_groups: _g_['lr']=_lr_sched\n                optimizer.step()\n")
R("assert len(optimizer.param_groups)==1 and all(g_['lr']==LR0 for g_ in optimizer.param_groups)   # the loaded state already carries 0.001: asserted, never set",
  "_exp_lr=LR0 if (LR_SCHED is None or resume['updates']==E70_TOTAL) else LR_SCHED(resume['updates'])   # E0072: the loaded 483,840 state carries 0.001; a state saved inside the scheduled segment carries the rate of its last update\n        assert len(optimizer.param_groups)==1 and all(g_['lr']==_exp_lr for g_ in optimizer.param_groups)   # asserted, never set at load")
R("restore_checks={'adam_one_group_lr_0.001_as_loaded':len(optimizer.param_groups)==1 and optimizer.param_groups[0]['lr']==LR0,",
  "restore_checks={'adam_one_group_lr_as_loaded':len(optimizer.param_groups)==1 and optimizer.param_groups[0]['lr']==_exp_lr,")
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest())
