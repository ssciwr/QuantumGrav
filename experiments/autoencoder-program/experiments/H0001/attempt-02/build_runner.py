"""Provenance helper (not part of the run): builds H0001 attempt-02's run_experiment.py from E0071's committed runner
(digest asserted). Every replacement is exact-once (asserted).

Changes, and why:
- HERE points at E0071's folder, so every inherited relative path (plan, generator, historical runners) and its digest check
  stays exactly as committed; the launch-snapshot check compares against this file itself (SELF).
- Cross-host floating-point equalities against arm64-archived values are RECORDED, not asserted (plan, "Rules carried
  forward": cross-host floating-point equalities are not gates in this record, by design; they are reported). Same-host
  checks (this host against itself, integer and stream checks) are unchanged and still assert.
  * E0058 start identity (seed_ctx): the three keys that compare with E0058's archived look-0 hash/NLLs.
  * Locked reference replay (seed_ctx): each historical record's free F1 at its locked cutoff, and the per-graph rows,
    against the archived values (tolerance 1e-6).
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; E71 = H.parents[1] / 'E0071'
SRC_SHA = 'a500c7d9'
src = (E71 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest().startswith(SRC_SHA)
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


t = '"""H0001 attempt-02 runner: E0071/run_experiment.py with cross-host float equalities recorded instead of asserted (see build_runner.py). Built by build_runner.py."""\n' + t
R("HERE=Path(__file__).resolve().parent\n", "SELF=Path(__file__).resolve(); HERE=SELF.parents[2]/'E0071'   # H0001: E0071's folder, so inherited relative paths and their digest checks are unchanged\nXHOST={}   # H0001: cross-host comparisons against arm64-archived values, recorded not asserted\n")
R("assert sha(HERE/RUNNER)==sha(out/'launch-records'/a.launch_label/'source-snapshots'/RUNNER); S.runner_sha=sha(HERE/RUNNER)",
  "assert sha(SELF)==sha(out/'launch-records'/a.launch_label/'source-snapshots'/RUNNER); S.runner_sha=sha(SELF)")
# E0058 start identity: keep same-host keys as the gate; record the three archive comparisons
R("    s52['all']=all(v for k,v in s52.items()); wide_flags['start_identity_E0058_all']=s52['all']; assert s52['all'],s52\n",
  "    _xk=('model_state_sha256_equals_E0058_archived_raw_hash_look0','look0_raw_nll_equals_E0058_archived_exact','look0_ema_nll_equals_E0058_archived_exact')\n"
  "    XHOST.setdefault(seed,{})['E0058_start_identity_archive_keys']={k:s52[k] for k in _xk}; XHOST[seed]['E0058_look0_nll_host_minus_archived']=v20.mean().item()-r55c['raw_validation_nll_by_epoch'][0]\n"
  "    s52['all']=all(v for k,v in s52.items() if k not in _xk); wide_flags['start_identity_E0058_all']=s52['all']; assert s52['all'],s52\n")
# locked reference replay: record instead of assert
R("        got=S.pack(S.metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6,(name,got,f); replay[name]=",
  "        got=S.pack(S.metrics(pred.unsqueeze(1),target))['f1']; replay[name]=")
for k in ('38', '42', '44'):
    R(f"st{k}=np.array([r['raw']['matched']['f1'] for r in r{k}rows]); assert np.abs(f{k}-st{k}).max()<=1e-6",
      f"st{k}=np.array([r['raw']['matched']['f1'] for r in r{k}rows])")
R("ss_=np.array([r[kd_]['matched']['f1'] for r in rr_]); assert np.abs(ff_-ss_).max()<=1e-6",
  "ss_=np.array([r[kd_]['matched']['f1'] for r in rr_])")
R("    C.pre={'E0023_start_epoch'",
  "    XHOST.setdefault(seed,{})['locked_reference_replay_within_1e-6']={k_:(v_['abs_error']<=1e-6 if isinstance(v_,dict) else v_<=1e-6) for k_,v_ in replay.items()}\n    C.pre={'E0023_start_epoch'")
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest())
