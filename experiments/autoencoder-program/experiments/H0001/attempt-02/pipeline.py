"""H0001 attempt-02 detached pipeline: [fit seed 7 | fit seed 17 | S arm] as parallel child processes -> score -> worker-report.md
-> seal -> read back. Usage: pipeline.py [--smoke] (smoke: same stages in OUT/smoke-test, non-evidential).
Status: BASE/pipeline-status.json (stage, pid, heartbeat_utc, step, peak RSS) refreshed every 60 s and at every stage change.
Memory safeguard (CYCLE.md): total RSS of this process and all descendants polled every 15 s; peak recorded; above 56 GiB the
children are terminated and the attempt sealed as failed_sealed with last_error 'memory cap'.
Any failed gate, exception or non-finite value: failure-record.json + worker-report.md, seal what exists (--failed),
stage failed_sealed. Never retries. The preflight ran before launch (preflight/preflight.json must say passed)."""
import argparse, json, os, pathlib, signal, subprocess, sys, threading, time, traceback
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import h0001_base as B
import psutil

HERE = B.HERE; PY = str(B.PY); CAP = 56 * 1024 ** 3; POLL = 15; HEARTBEAT = 60
DEADLINE = 258600   # run-stage deadline, seconds from pipeline start (72 h cap minus 10 min; batch 15 amendment 2)
THREADS = os.environ.get('H0001_THREADS', '1')
ENV = dict(os.environ, H0001_THREADS=THREADS, OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')


class Status:
    def __init__(self, base):
        self.path = base / 'pipeline-status.json'; self.lock = threading.Lock(); self.stop = False
        try: self.d = json.loads(self.path.read_text())
        except Exception: self.d = {}
        self.d.setdefault('started_utc', B.utc())
    def update(self, **kw):
        with self.lock:
            self.d.update(kw); self.d['heartbeat_utc'] = B.utc(); tmp = self.path.with_name('.pipeline-status.tmp')
            tmp.write_text(json.dumps(self.d, indent=2, sort_keys=True) + '\n'); os.replace(tmp, self.path)


def total_rss():
    me = psutil.Process(); tot = 0
    for p in [me] + me.children(recursive=True):
        try: tot += p.memory_info().rss
        except psutil.Error: pass
    return tot


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args(); SM = a.smoke
    BASE = B.OUT / 'smoke-test' if SM else B.OUT; flag = ['--smoke'] if SM else []; logs = BASE / 'logs'; logs.mkdir(parents=True, exist_ok=True)
    st = Status(BASE); st.update(stage='pipeline', pid=os.getpid(), step='start', last_error=None, smoke_non_evidential=SM, peak_total_rss_gib=0.0, deadline_seconds=DEADLINE)
    timeline = []; failure = {}; children = []; mem = {'peak': 0, 'cap_hit': False, 'deadline_hit': False}; T0 = time.time()
    def watcher():
        last_beat = 0
        while not st.stop:
            try:
                r = total_rss()
                if r > mem['peak']: mem['peak'] = r
                if r > CAP and not mem['cap_hit']:
                    mem['cap_hit'] = True
                    for c in children:
                        try: os.killpg(c.pid, signal.SIGTERM)
                        except Exception: pass
                if time.time() - T0 > DEADLINE and not mem['deadline_hit']:
                    mem['deadline_hit'] = True
                    for c in children:
                        try: os.killpg(c.pid, signal.SIGTERM)
                        except Exception: pass
                if time.time() - last_beat >= HEARTBEAT: st.update(peak_total_rss_gib=mem['peak'] / 1024 ** 3, current_total_rss_gib=r / 1024 ** 3); last_beat = time.time()
            except Exception: pass
            time.sleep(POLL)
    threading.Thread(target=watcher, daemon=True).start()
    def step(name): st.update(step=name); print(B.utc(), 'STEP', name, flush=True); return {'step': name, 'start_utc': B.utc(), 't0': time.time()}
    def done(rec, rc): rec['end_utc'] = B.utc(); rec['seconds'] = time.time() - rec.pop('t0'); rec['exit_code'] = rc; timeline.append(rec)
    def spawn(args, log):
        p = subprocess.Popen([PY, '-B', str(HERE / 'h0001.py'), *args, *flag], cwd=B.REPO, env=ENV, stdout=open(logs / log, 'wb'), stderr=subprocess.STDOUT, start_new_session=True)
        children.append(p); return p
    try:
        pre = json.loads((BASE / 'preflight/preflight.json').read_text())
        if not (pre['passed'] or (SM and all(pre[str(s)][k] for s in (7, 17) for k in ('stream_gate', 'loaded_state_gate', 'resume_gate', 'full_pool_gate')))): raise RuntimeError('preflight not passed')
        r = step('fit_and_sarm')
        procs = {'fit-7': spawn(['--stage', 'fit', '--seed', '7'], 'fit-7.log'), 'fit-17': spawn(['--stage', 'fit', '--seed', '17'], 'fit-17.log'), 'sarm': spawn(['--stage', 'sarm'], 'sarm.log')}
        st.update(child_pids={k: p.pid for k, p in procs.items()})
        while any(p.poll() is None for p in procs.values()): time.sleep(5)
        rcs = {k: p.returncode for k, p in procs.items()}; done(r, rcs)
        if mem['cap_hit']: raise RuntimeError('memory cap: total RSS above 56 GiB; children terminated')
        if mem['deadline_hit']: raise RuntimeError('deadline: run stage passed 258,600 s; children terminated')
        if any(rcs.values()): raise RuntimeError(f'child stage failed: {rcs} (see logs/)')
        r = step('score'); p = spawn(['--stage', 'score'], 'score.log'); p.wait(); done(r, p.returncode)
        if mem['cap_hit']: raise RuntimeError('memory cap: total RSS above 56 GiB; children terminated')
        if mem['deadline_hit']: raise RuntimeError('deadline: run stage passed 258,600 s; children terminated')
        if p.returncode: raise RuntimeError(f'score exited {p.returncode}')
        json.loads((BASE / 'summary.json').read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError('non-finite ' + c)))
    except BaseException as e:
        failure = {'error': repr(e), 'traceback': traceback.format_exc(), 'failed_utc': B.utc(), 'failed_step': st.d.get('step'), 'smoke_non_evidential': SM}
        (BASE / 'failure-record.json').write_text(json.dumps(failure, indent=2) + '\n'); print('FAILURE', failure['error'], flush=True)
    r = step('report')
    try: write_report(BASE, SM, timeline, failure, mem['peak'])
    except BaseException as e:
        (BASE / 'worker-report.md').write_text('# H0001 worker report (generation failed)\n\n```\n' + traceback.format_exc() + '\n```\n' + json.dumps(failure, indent=2) + '\n')
    done(r, 0)
    r = step('seal'); so = BASE.parent / ('seal-stdout-smoke.txt' if SM else 'H0001-attempt-02-seal-stdout.txt'); vo = BASE.parent / ('verify-stdout-smoke.txt' if SM else 'H0001-attempt-02-verify-stdout.txt')
    rc = subprocess.run([PY, '-B', str(HERE / 'seal.py'), str(BASE)] + (['--failed'] if failure else []), cwd=B.REPO, env=ENV, stdout=open(so, 'wb'), stderr=subprocess.STDOUT).returncode; done(r, rc)
    ok = False
    if rc == 0:
        r = step('read_back'); rc2 = subprocess.run([PY, '-B', str(HERE / 'verify_seal.py'), str(BASE)], cwd=B.REPO, stdout=open(vo, 'wb'), stderr=subprocess.STDOUT).returncode; done(r, rc2); ok = rc2 == 0
    if failure: st.update(stage='failed_sealed' if ok else 'failed_unsealed', step='finished', last_error=failure['error'], peak_total_rss_gib=mem['peak'] / 1024 ** 3)
    elif ok: st.update(stage='sealed', step='finished', last_error=None, peak_total_rss_gib=mem['peak'] / 1024 ** 3)
    else: st.update(stage='failed_unsealed', step='finished', last_error='seal or read-back failed', peak_total_rss_gib=mem['peak'] / 1024 ** 3)
    st.stop = True; print(B.utc(), 'DONE', st.d['stage'], flush=True); return 0 if ok and not failure else 1


def jd(x, n=6000):
    t = json.dumps(x, indent=1, sort_keys=True, default=str); return t if len(t) <= n else t[:n] + '\n... [truncated; full object in summary.json]'


def write_report(BASE, SM, timeline, failure, peak):
    L = []; add = L.append
    notes = B.OUT / ('worker-prelaunch-notes-smoke.md' if SM else 'worker-prelaunch-notes.md')
    if notes.exists(): add(notes.read_text().rstrip() + '\n\n---\n')
    add(f'# H0001 attempt-02 worker report{" (SMOKE TEST, non-evidential)" if SM else ""}\n')
    add(f'Generated by pipeline.py at {B.utc()}. Verdict: **{"FAILED" if failure else "completed"}**.\n')
    add('## First unresolved failure\n'); add(('```\n' + failure.get('error', '') + '\nstep: ' + str(failure.get('failed_step')) + '\n```\n') if failure else 'None.\n')
    add('## Sources\n'); add(f'- plan SHA-256 `{B.PLAN_SHA}`; launch commit `{B.LAUNCH_COMMIT}`')
    for f in ('h0001_base.py', 'build_runner.py', 'run_experiment.py', 'h0001.py', 'pipeline.py', 'seal.py', 'verify_seal.py'): add(f'- `{f}` `{B.sha(HERE / f)}`')
    add('\n## Stages\n')
    for t in timeline: add(f"- {t['step']}: {t['start_utc']} -> {t['end_utc']}, {t['seconds']:.0f} s, exit {t['exit_code']}")
    add(f'\nPeak total RSS (pipeline + children): {peak / 1024 ** 3:.2f} GiB (cap 56 GiB).\n')
    pf = BASE / 'preflight/preflight.json'
    if pf.exists(): add('## Preflight\n```\n' + jd(json.loads(pf.read_text()), 4000) + '\n```\n')
    for s in (7, 17):
        f = BASE / str(s) / 'fit/identity_checks.json'
        if f.exists(): add(f'## Fit identity checks seed {s}\n```\n' + jd(json.loads(f.read_text()), 3000) + '\n```\n')
        f = BASE / str(s) / 'fit/timing.json'
        if f.exists(): add(f'Timing seed {s}: `' + json.dumps(json.loads(f.read_text())) + '`\n')
    sa = BASE / 'sarm/sarm.json'
    if sa.exists():
        d = json.loads(sa.read_text()); add('## S arm (frozen-state re-scoring)\n'); add(f"All host grids equal the archive bitwise: **{d['all_bitwise_equal']}**\n")
        add('| state | bitwise | differing cells | max abs diff | cutoff | F1 host − archive |'); add('|---|---|---|---|---|---|')
        for k, v in d['states'].items():
            if isinstance(v, dict): add(f"| {k} | {v['bitwise_equal']} | {v['differing_cells']} | {v['max_abs_diff']:.3g} | {v['cutoff']} | {v['f1_host_minus_archive']:+.3g} |")
        add('\n```\n' + jd({k: v for k, v in d.items() if k != 'states'}, 5000) + '\n```\n')
    sp = BASE / 'summary.json'
    if sp.exists(): add('## Summary (T arm selection, contrasts, descriptive comparisons, speed)\n```\n' + jd(json.loads(sp.read_text()), 12000) + '\n```\n')
    add('## Deviations\n')
    rl = B.OUT / 'repair-log.json'
    if rl.exists(): add('`repair-log.json`:\n```\n' + rl.read_text() + '```')
    add('- Built on E0071\'s runner via build_runner.py: cross-host float equalities against arm64-archived values are recorded, not asserted (plan: not gates in this record).')
    add('- analysis/ is absent on this host; historical-shim/ holds the five historical modules, each equal to the digest in B0000\'s manifest.')
    add('- Archive attempt-02 and source folder experiments/H0001/attempt-02/ (user-approved fresh attempt; README registration).')
    add(f'- Threads: torch intra-op threads per process = {THREADS} (H0001_THREADS; E0071 used 1); scoring by grid_seq (no fork pool) so the memory poll measures a true total.')
    add('- pipeline-status.json and pipeline.log are excluded from the seal (they change after sealing).')
    (BASE / 'worker-report.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__': sys.exit(main())
