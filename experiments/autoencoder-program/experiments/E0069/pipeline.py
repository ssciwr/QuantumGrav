"""E0069 detached pipeline: fit (two seeds as parallel child processes, via launch.py fit) -> select and score (launch.py score) -> analyse (analysis_extra.py) -> worker-report.md -> seal -> read back.
Usage: pipeline.py [--smoke]. --smoke runs the same stages in OUT/smoke-test (non-evidential) and seals that directory.
Status: BASE/pipeline-status.json (stage, pid, heartbeat_utc, step) refreshed by a heartbeat thread every 60 s and at every stage change.
Any failed gate, exception or non-finite value: failure-record.json + worker-report.md are written, what exists is sealed (seal.py --failed), stage 'failed_sealed' with last_error. Never retries. pipeline-status.json and pipeline.log are outside the sealed set (they change after sealing)."""
import argparse, datetime, hashlib, json, os, pathlib, subprocess, sys, threading, time, traceback

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
ARCHIVE = pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'E0069/attempt-01'
PY = str(REPO / '.venv/bin/python')
HEARTBEAT_SECONDS = 60

def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def sha(p):
    h = hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def strict_json(path):
    def bad(c): raise ValueError('non-finite value in ' + str(path) + ': ' + c)
    return json.loads(pathlib.Path(path).read_text(), parse_constant=bad)

class Status:
    def __init__(self, base):
        self.path = base / 'pipeline-status.json'; self.lock = threading.Lock(); self.d = {}
        try: self.d = json.loads(self.path.read_text())
        except Exception: self.d = {}
        self.d.setdefault('started_utc', utc()); self.stop = False
    def update(self, **kw):
        with self.lock:
            self.d.update(kw); self.d['heartbeat_utc'] = utc(); tmp = self.path.with_name('.pipeline-status.tmp')
            tmp.write_text(json.dumps(self.d, indent=2, sort_keys=True) + '\n'); os.replace(tmp, self.path)
    def beat_loop(self):
        while not self.stop:
            time.sleep(HEARTBEAT_SECONDS)
            if not self.stop:
                try: self.update()
                except Exception: pass

class PipelineFailure(Exception): pass

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); args = ap.parse_args()
    SM = args.smoke; BASE = OUT / 'smoke-test' if SM else OUT; BASE.mkdir(parents=True, exist_ok=True)
    flag = ['--smoke'] if SM else []
    st = Status(BASE); st.update(stage='pipeline', pid=os.getpid(), step='start', last_error=None, smoke_non_evidential=SM)
    threading.Thread(target=st.beat_loop, daemon=True).start()
    timeline = []; failure = {}
    def step(name): st.update(step=name); print(utc(), 'STEP', name, flush=True); return {'step': name, 'start_utc': utc(), 't0': time.time()}
    def done(rec, rc=None):
        rec['end_utc'] = utc(); rec['seconds'] = time.time() - rec.pop('t0'); rec['exit_code'] = rc; timeline.append(rec); return rec
    def run(cmd, log_name, stdout_path=None):
        logp = BASE / 'logs'; logp.mkdir(exist_ok=True)
        with (stdout_path or (logp / log_name)).open('wb') as lf:
            p = subprocess.Popen(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            while p.poll() is None:
                time.sleep(5)
        return p.returncode
    try:
        # ---- 1. fit (two seeds as parallel child processes, waited on by launch.py) ----
        r = step('fit'); rc = run([PY, '-B', str(HERE / 'launch.py'), 'fit', *flag], 'pipeline-fit.log'); done(r, rc)
        if rc: raise PipelineFailure(f'fit stage exited {rc} (see logs/pipeline-fit.log and launch-records)')
        for s in (7, 17):
            for q in sorted((BASE / str(s)).glob('fit*/ema_selected_internal/fit_failure.json')): raise PipelineFailure(f'fit failure record {q}')
        # ---- 2. select and score ----
        r = step('select_and_score'); rc = run([PY, '-B', str(HERE / 'launch.py'), 'score', *flag], 'pipeline-score.log'); done(r, rc)
        if rc: raise PipelineFailure(f'score stage exited {rc} (see logs/pipeline-score.log and launch-records)')
        summ = strict_json(BASE / 'summary.json')   # raises on NaN / Infinity
        if summ.get('all_checks_passed') is not True: raise PipelineFailure('summary.json all_checks_passed is not true')
        # ---- 3. analyse ----
        r = step('analyse'); rc = run([PY, '-B', str(HERE / 'analysis_extra.py'), str(BASE)], 'pipeline-analysis.log'); done(r, rc)
        if rc: raise PipelineFailure(f'analysis_extra.py exited {rc}')
        strict_json(BASE / 'analysis-extra.json')
    except BaseException as e:
        failure = {'error': repr(e), 'traceback': traceback.format_exc(), 'failed_utc': utc(), 'failed_step': st.d.get('step'), 'smoke_non_evidential': SM}
        print('FAILURE', failure['error'], flush=True)
        (BASE / 'failure-record.json').write_text(json.dumps(failure, indent=2) + '\n')
    # ---- 4. report (always written before sealing) ----
    r = step('report')
    try: write_report(BASE, SM, timeline, failure)
    except BaseException as e:
        failure = failure or {'error': 'report generation failed: ' + repr(e), 'traceback': traceback.format_exc(), 'failed_step': 'report'}
        (BASE / 'failure-record.json').write_text(json.dumps(failure, indent=2) + '\n')
        (BASE / 'worker-report.md').write_text('# E0069 worker report (generation failed)\n\n' + json.dumps(failure, indent=2) + '\n')
    done(r, 0)
    # ---- 5. seal and read back ----
    r = step('seal'); sealout = BASE.parent / ('seal-stdout-smoke.txt' if SM else 'seal-stdout.txt'); verifyout = BASE.parent / ('verify-stdout-smoke.txt' if SM else 'verify-stdout.txt')
    seal_cmd = [PY, '-B', str(HERE / 'seal.py'), str(BASE)] + (['--failed'] if failure else ['summary.json']) + flag
    rc = run(seal_cmd, 'pipeline-seal.log', stdout_path=sealout); done(r, rc)
    if rc == 0:
        r = step('read_back'); rc2 = run([PY, '-B', str(HERE / 'verify_seal.py'), str(BASE)], 'pipeline-verify.log', stdout_path=verifyout); done(r, rc2)
        sealed_ok = rc2 == 0
    else: sealed_ok = False
    if failure:
        st.update(stage='failed_sealed' if sealed_ok else 'failed_unsealed', step='finished', last_error=failure.get('error'), pid=os.getpid())
    elif sealed_ok: st.update(stage='sealed', step='finished', last_error=None)
    else: st.update(stage='failed_unsealed', step='finished', last_error='seal or read-back failed (see seal-stdout / verify-stdout)')
    st.stop = True
    print(utc(), 'DONE stage', st.d['stage'], flush=True)
    return 0 if (sealed_ok and not failure) else 1

def jd(x, n=6000):
    t = json.dumps(x, indent=1, sort_keys=True, default=str); return t if len(t) <= n else t[:n] + '\n... [truncated; full object in summary.json]'

def write_report(BASE, SM, timeline, failure):
    L = []; add = L.append
    notes = OUT / ('worker-prelaunch-notes-smoke.md' if SM else 'worker-prelaunch-notes.md')
    if notes.exists(): add(notes.read_text().rstrip() + '\n\n---\n')
    add(f'# E0069 worker report{" (SMOKE TEST, non-evidential)" if SM else ""}\n')
    add(f'Generated by pipeline.py at {utc()}. Verdict so far: **{"FAILED" if failure else "completed; see contrasts below"}**.\n')
    add('## First unresolved failure\n'); add(('```\n' + failure.get('error', '') + '\nstep: ' + str(failure.get('failed_step')) + '\n```\nTraceback in failure-record.json.\n') if failure else 'None.\n')
    add('## Source digests, plan and commits\n')
    add('- plan SHA-256 `9aa7d1e7b3599dbcabde23d1f82b54dbe70f17c06edddc847e9452eec5ca29cf`; base and launch commit `6aac55cd20bcf45e6e66980d80618507f971b3e0`')
    for f in ('run_experiment.py', 'launch.py', 'seal.py', 'verify_seal.py', 'analysis_extra.py', 'pipeline.py', 'build_runner.py', 'check_digests.py', 'plan.md'): add(f'- `{f}` `{sha(HERE / f)}`')
    add('')
    add('## Pipeline stages and runtime\n')
    for t in timeline: add(f"- {t['step']}: {t['start_utc']} -> {t['end_utc']}, {t['seconds']:.0f} s, exit {t['exit_code']}")
    rc = BASE / 'run_clock.json'
    if rc.exists(): add('\nrun_clock.json:\n```\n' + jd(strict_json(rc), 3000) + '\n```')
    add('\n## Commands (launch records)\n')
    for q in sorted((BASE / 'launch-records').glob('*/launch.json')):
        d = json.loads(q.read_text()); add(f"- `{q.parent.name}`: `{' '.join(d['command_argv'])}`")
    add('')
    dc = OUT / 'manifest-digest-check.json'
    if dc.exists():
        d = json.loads(dc.read_text()); add('## Consumed manifests and recorded digests\n'); add(f"all file digests equal the constants: {d['all_file_digests_equal_constants']}; every digest recorded in a result/plan: {d['all_have_recorded_digest']}; missing: {d['missing_recorded']}; mismatched: {d['mismatched']}\n")
        for r_ in d['rows']: add(f"- {r_['name']} ({r_['record']}) `{r_['constant']}` file-equal={r_['file_digest_equals_constant']} recorded={r_['has_recorded_digest']}")
        add('')
    add('## Gates\n')
    pre = BASE / 'preflight'
    for nm in ('start_identity_gate', 'rate_switch_gate', 'resume_gate', 'full_pool_gate', 'pool_gate', 'dual_checks', 'closure_input_gate'):
        f = pre / f'{nm}.json'
        if f.exists():
            d = json.loads(f.read_text()); d = {k: v for k, v in d.items() if k != 'non_evidential'}
            if nm in ('pool_gate', 'dual_checks', 'closure_input_gate'): add(f'- {nm}: passed={d.get("all_passed", d.get("passed", d.get("use_pool_for_scoring")))}')
            else: add(f'- {nm}: ' + ', '.join(f'seed {k}: passed={v.get("passed")}' for k, v in d.items()))
        else: add(f'- {nm}: file missing')
    for s in (7, 17):
        f = pre / str(s) / 'first_update_ratio_gate.json'
        if f.exists():
            d = json.loads(f.read_text()); add(f"- first_update_ratio_gate seed {s}: passed={d['passed']}, max relative L2 deviation {d['max_relative_l2_deviation_over_tensors']:.3e}, max deviation / (1e-5 relative + add rounding) bound {d['max_deviation_over_bound_over_tensors']:.3f}, moments bitwise equal={d['adam_moments_and_step_counts_bitwise_equal_between_the_two_rates']}")
        f = pre / str(s) / 'time_projection.json'
        if f.exists():
            d = json.loads(f.read_text()); add(f"- time_projection seed {s}: projected {d['projection_used_max_of_preflight_and_smoke_component']:.0f} s, x1.2 = {d['projection_times_1.2']:.0f} s (limit 42,600 s)")
    for s in (7, 17):
        f = BASE / str(s) / 'fit'
        for g in sorted(BASE.glob(f'{s}/fit*/identity_checks.json')):
            d = json.loads(g.read_text()); bad = [k for k, v in d.items() if v is False]; add(f"- fit identity checks seed {s} ({g.parent.name}): all_passed={d.get('all_passed')}, failed={bad}")
        for g in sorted(BASE.glob(f'{s}/fit*/ema_selected_internal/fit_failure.json')): add(f'- FIT FAILURE RECORD seed {s}: {g}')
    sp = BASE / 'summary.json'
    if sp.exists():
        try:
            S = strict_json(sp)
        except Exception as e:
            S = None; add(f'\nsummary.json could not be read strictly: {e!r}\n')
        if S:
            add(f"- summary all_checks_passed={S.get('all_checks_passed')}, qualifies={S.get('qualifies')}, total_seconds={S.get('total_seconds')}")
            add('\n## Selection table\n'); add('```\n' + jd(S.get('selection_table'), 5000) + '\n```')
            add('\n## Contrasts (graph-paired, default_rng(20261202))\n'); add('```\n' + jd(S.get('paired'), 7000) + '\n```')
            for k in sorted(S):
                if k.startswith('descriptive_E0069') or k == 'reference_E0066': add(f'\n### {k}\n```\n' + jd(S[k], 3500) + '\n```')
            add('\n## Half-budget selections (descriptive; by seed)\n'); add('```\n' + jd(S.get('descriptive_E0069_half_budget_by_seed'), 4000) + '\n```')
            add('\n## Diagnostics (pooled; error taxonomy and free vs true-prefix gap)\n'); add('```\n' + jd(S.get('diagnostics_pooled'), 6000) + '\n```')
            add('\n## NLL blocks, training loss, training-subset NLL, minima\n'); add('```\n' + jd(S.get('nll_blocks_by_seed'), 9000) + '\n```')
            add('\n## Free-F1 curve slopes\n'); add('```\n' + jd(S.get('free_f1_curve_summary_by_seed'), 6000) + '\n```')
            add('\n## Ablations (descriptive), threshold diagnostics\n'); add('```\n' + jd(S.get('ablation_details'), 3000) + '\n```'); add('```\n' + jd(S.get('descriptive_selection_corrected'), 3000) + '\n```')
            add('\n## Clip / gradient-norm summary, parameter norms\n'); add('```\n' + jd(S.get('pre_clip_gradient_norm_summary_by_seed'), 3000) + '\n```'); add('```\n' + jd(S.get('norm_summary_by_seed'), 3000) + '\n```')
    ae = BASE / 'analysis-extra.json'
    if ae.exists(): add('\n## Fragility block (analysis-extra.json)\n'); add('```\n' + jd(json.loads(ae.read_text()), 5000) + '\n```')
    add('\n## Deviations\n')
    for nm in ('protocol-deviations.json', 'repair-log.json', 'deviations.json'):
        f = BASE / nm
        if f.exists(): add(f'`{nm}`:\n```\n' + jd(json.loads(f.read_text()), 4000) + '\n```')
    add('- pipeline-status.json and pipeline.log are excluded from the sealed manifest because they change after sealing.')
    add('\n## Artifacts\n'); add(f'Archive root `{BASE}`; seal stdout `{BASE.parent / ("seal-stdout-smoke.txt" if SM else "seal-stdout.txt")}` (written outside the attempt directory).')
    (BASE / 'worker-report.md').write_text('\n'.join(L) + '\n')

if __name__ == '__main__': sys.exit(main())
