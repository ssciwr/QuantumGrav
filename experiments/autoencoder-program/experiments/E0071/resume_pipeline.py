"""E0071 resume after the 2026-12-09 host hang: rerun select-and-score from the completed fits, then analyse, report, seal and read back.

Why: both fits finished with exit 0 at 2026-12-08T23:07Z. The score launch at 23:07:36Z never started (the interpreter could not read
.venv/pyvenv.cfg: "Operation not permitted"), the host then hung, and pipeline.py recorded the failure only at 05:56Z during the forced
restart; its seal also failed for the same reason, so nothing was sealed. Authorised by the user on 2026-12-09 ("rerun scoring").

Deviation (recorded in repair-log.json): launch.py's 11 h 50 min deadline is measured on the wall clock from the preflight start, which
the hang exhausted. The resumed score stage instead gets the unused active budget, 42,600 s minus the recorded stage seconds in
run_clock.json. No source file of the registered experiment is changed; launch.py is imported and only LIMIT_SECONDS is overridden.
Fits, preflight and selection inputs are reused unchanged. Nothing under the attempt directory is deleted: the earlier failure files are
moved into prior-failure-01/.

Usage: resume_pipeline.py            (detached driver)
       resume_pipeline.py launch-score   (internal: the patched score launcher)
"""
import datetime, json, os, pathlib, shutil, subprocess, sys, time, traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P   # noqa: E402  (module guard: importing does not run it)

BASE = P.OUT
PRIOR = BASE / 'prior-failure-01'


def active_budget():
    c = json.loads((BASE / 'run_clock.json').read_text())
    return c, 42600 - c['sum_stage_seconds']


def launch_score():
    import launch as L
    c, budget = active_budget()
    assert budget > 0, budget
    # remaining = LIMIT - (now - wall_start) must equal the unused active budget at launch time
    L.LIMIT_SECONDS = (time.time() - c['wall_start_epoch']) + budget
    sys.argv = [str(HERE / 'launch.py'), 'score']
    L.main()


def preserve():
    PRIOR.mkdir(exist_ok=True)
    moved, copied = [], []
    for name in ('failure-record.json', 'worker-report.md'):
        p = BASE / name
        if p.exists(): shutil.move(str(p), str(PRIOR / name)); moved.append(name)
    for name in ('pipeline.log', 'pipeline-status.json', 'logs/pipeline-score.log'):
        p = BASE / name
        if p.exists(): shutil.copy2(p, PRIOR / pathlib.Path(name).name); copied.append(name)
    s = BASE.parent / 'seal-stdout.txt'
    if s.exists(): s.rename(BASE.parent / 'seal-stdout-prior-01.txt'); moved.append('../seal-stdout.txt -> ../seal-stdout-prior-01.txt')
    return moved, copied


def main():
    assert not (BASE / 'artifact-manifest.json').exists(), 'attempt already sealed'
    assert not (BASE / 'summary.json').exists(), 'summary.json already present'
    c, budget = active_budget()
    moved, copied = preserve()
    repair = {
        'experiment_id': 'E0071', 'attempt': 'attempt-01', 'repair': 'resume-01', 'created_utc': P.utc(),
        'authorised_by': 'user, 2026-12-09, in chat: "rerun scoring"',
        'cause': 'fits completed (exit 0, 2026-12-08T23:07Z); score launch failed before interpreter start (PermissionError reading .venv/pyvenv.cfg); host hung and was watchdog-reset 2026-12-09T05:56Z; first seal failed with the same PermissionError; nothing sealed',
        'reused': ['preflight', '7/fit', '17/fit', 'launch-records/fit-seed-7', 'launch-records/fit-seed-17'],
        'rerun': ['select_and_score', 'analyse', 'report', 'seal', 'read_back'],
        'deviation': 'score-stage deadline = 42,600 s minus recorded stage seconds (active budget), not wall clock since preflight start',
        'active_budget_seconds_at_resume': budget, 'run_clock_sum_stage_seconds': c['sum_stage_seconds'],
        'resume_script': {'path': str(HERE / 'resume_pipeline.py'), 'sha256': P.sha(HERE / 'resume_pipeline.py')},
        'unchanged_sources_sha256': {f: P.sha(HERE / f) for f in ('run_experiment.py', 'launch.py', 'pipeline.py', 'seal.py', 'verify_seal.py', 'analysis_extra.py', 'plan.md')},
        'moved_to_prior-failure-01': moved, 'copied_to_prior-failure-01': copied,
        'launch_dirs': [],   # the failed score launch never started, so it left no launch-records directory
    }
    # seal.py reads repair-log.json as a list of entries with 'launch_dirs'
    (BASE / 'repair-log.json').write_text(json.dumps([repair], indent=2, sort_keys=True) + '\n')

    st = P.Status(BASE); st.update(stage='pipeline', pid=os.getpid(), step='resume-01', last_error=None, smoke_non_evidential=False)
    import threading; threading.Thread(target=st.beat_loop, daemon=True).start()
    timeline = []; failure = {}
    def step(name): st.update(step=name); print(P.utc(), 'STEP', name, flush=True); return {'step': name, 'start_utc': P.utc(), 't0': time.time()}
    def done(rec, rc=None):
        rec['end_utc'] = P.utc(); rec['seconds'] = time.time() - rec.pop('t0'); rec['exit_code'] = rc; timeline.append(rec); return rec
    def run(cmd, log_name, stdout_path=None):
        logp = BASE / 'logs'; logp.mkdir(exist_ok=True)
        with (stdout_path or (logp / log_name)).open('wb') as lf:
            p = subprocess.Popen(cmd, cwd=P.REPO, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            while p.poll() is None: time.sleep(5)
        return p.returncode
    timeline.append({'step': 'fit (attempt-01, reused)', 'start_utc': '2026-12-08T15:42:08Z', 'end_utc': '2026-12-08T23:07:31Z', 'seconds': 26721.6, 'exit_code': 0})
    try:
        r = step('select_and_score'); rc = run([P.PY, '-B', str(HERE / 'resume_pipeline.py'), 'launch-score'], 'pipeline-score-resume-01.log'); done(r, rc)
        if rc: raise P.PipelineFailure(f'score stage exited {rc} (see logs/pipeline-score-resume-01.log and launch-records)')
        summ = P.strict_json(BASE / 'summary.json')
        if summ.get('all_checks_passed') is not True: raise P.PipelineFailure('summary.json all_checks_passed is not true')
        r = step('analyse'); rc = run([P.PY, '-B', str(HERE / 'analysis_extra.py'), str(BASE)], 'pipeline-analysis.log'); done(r, rc)
        if rc: raise P.PipelineFailure(f'analysis_extra.py exited {rc}')
        P.strict_json(BASE / 'analysis-extra.json')
    except BaseException as e:
        failure = {'error': repr(e), 'traceback': traceback.format_exc(), 'failed_utc': P.utc(), 'failed_step': st.d.get('step'), 'smoke_non_evidential': False}
        print('FAILURE', failure['error'], flush=True)
        (BASE / 'failure-record.json').write_text(json.dumps(failure, indent=2) + '\n')
    r = step('report')
    try:
        P.write_report(BASE, False, timeline, failure)
        rep = BASE / 'worker-report.md'
        rep.write_text(rep.read_text() + '\n## Resume after host hang (resume-01)\n\n```\n' + json.dumps(repair, indent=1, sort_keys=True) + '\n```\n')
    except BaseException as e:
        failure = failure or {'error': 'report generation failed: ' + repr(e), 'traceback': traceback.format_exc(), 'failed_step': 'report'}
        (BASE / 'failure-record.json').write_text(json.dumps(failure, indent=2) + '\n')
        (BASE / 'worker-report.md').write_text('# E0071 worker report (generation failed)\n\n' + json.dumps(failure, indent=2) + '\n')
    done(r, 0)
    r = step('seal'); sealout = BASE.parent / 'seal-stdout.txt'; verifyout = BASE.parent / 'verify-stdout.txt'
    rc = run([P.PY, '-B', str(HERE / 'seal.py'), str(BASE)] + (['--failed'] if failure else ['summary.json']), 'pipeline-seal.log', stdout_path=sealout); done(r, rc)
    if rc == 0:
        r = step('read_back'); rc2 = run([P.PY, '-B', str(HERE / 'verify_seal.py'), str(BASE)], 'pipeline-verify.log', stdout_path=verifyout); done(r, rc2)
        sealed_ok = rc2 == 0
    else: sealed_ok = False
    if failure: st.update(stage='failed_sealed' if sealed_ok else 'failed_unsealed', step='finished', last_error=failure.get('error'), pid=os.getpid())
    elif sealed_ok: st.update(stage='sealed', step='finished', last_error=None)
    else: st.update(stage='failed_unsealed', step='finished', last_error='seal or read-back failed (see seal-stdout / verify-stdout)')
    st.stop = True
    print(P.utc(), 'DONE stage', st.d['stage'], flush=True)
    return 0 if (sealed_ok and not failure) else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['launch-score']: launch_score()
    else: sys.exit(main())
