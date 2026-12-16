"""E0078 detached pipeline: average and score (seed 7 | seed 17, parallel children) -> analyse -> worker-report.md -> seal -> read back.
Usage: pipeline.py [--smoke] (smoke: same stages in the smoke directory B.smoke_dir() = OUT/smoke-test or $E0078_SMOKE_DIR, two-state average, non-evidential). Derived from E0077's committed pipeline.py (00652c5e...).
Status: BASE/pipeline-status.json (stage, pid, heartbeat_utc, step, peak RSS) refreshed every 60 s and at every stage change (the plan requires at least every 10 minutes).
Memory safeguard: total RSS of this process and all descendants polled every 15 s (the plan requires at least every 30 s); peak recorded; above 56 GiB the children are terminated
and the attempt is sealed as failed_sealed with last_error 'memory cap'. Run-stage deadline 258,600 s from pipeline start: children terminated, failed_sealed with last_error 'deadline'.
Any failed gate, exception or non-finite value: failure-record.json + worker-report.md, seal what exists (--failed), stage failed_sealed. Never retries.
The preflight ran before launch (preflight/preflight.json must say passed)."""
import argparse, json, os, pathlib, signal, subprocess, sys, threading, time, traceback
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e0078_base as B
import psutil

HERE = B.HERE; PY = str(B.PY); CAP = 56 * 1024 ** 3; POLL = 15; HEARTBEAT = 60
DEADLINE = 258600   # run-stage deadline, seconds from pipeline start (72 h cap minus 10 min; batch 15 amendment 2)
THREADS = os.environ.get('E0078_THREADS', '1')
ENV = dict(os.environ, E0078_THREADS=THREADS, OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')


class Gate(Exception): pass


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
    BASE = B.smoke_dir() if SM else B.OUT; flag = ['--smoke'] if SM else []; logs = BASE / 'logs'; logs.mkdir(parents=True, exist_ok=True)
    st = Status(BASE); st.update(stage='pipeline', pid=os.getpid(), pipeline_started_utc=B.utc(), step='start', last_error=None, smoke_non_evidential=SM, children_started=False, peak_total_rss_gib=0.0, deadline_seconds=DEADLINE)
    timeline = []; failure = {}; children = []; mem = {'peak': 0, 'cap_hit': False, 'deadline_hit': False}; T0 = time.time()
    def kill_children():
        for c in children:
            try: os.killpg(c.pid, signal.SIGTERM)
            except Exception: pass
        def _hard():
            time.sleep(30)
            for c in children:
                if c.poll() is None:
                    try: os.killpg(c.pid, signal.SIGKILL)
                    except Exception: pass
        threading.Thread(target=_hard, daemon=True).start()
    def watcher():
        last_beat = 0
        while not st.stop:
            try:
                r = total_rss()
                if r > mem['peak']: mem['peak'] = r
                if r > CAP and not mem['cap_hit']: mem['cap_hit'] = True; kill_children()
                if time.time() - T0 > DEADLINE and not mem['deadline_hit']: mem['deadline_hit'] = True; kill_children()
                if time.time() - last_beat >= HEARTBEAT: st.update(peak_total_rss_gib=mem['peak'] / 1024 ** 3, current_total_rss_gib=r / 1024 ** 3, elapsed_seconds=time.time() - T0); last_beat = time.time()
            except Exception: pass
            time.sleep(POLL)
    threading.Thread(target=watcher, daemon=True).start()
    def step(name): st.update(step=name); print(B.utc(), 'STEP', name, flush=True); return {'step': name, 'start_utc': B.utc(), 't0': time.time()}
    def done(rec, rc): rec['end_utc'] = B.utc(); rec['seconds'] = time.time() - rec.pop('t0'); rec['exit_code'] = rc; timeline.append(rec)
    def spawn(args, log):
        p = subprocess.Popen([PY, '-B', str(HERE / 'e0078.py'), *args, *flag], cwd=B.REPO, env=ENV, stdout=open(logs / log, 'wb'), stderr=subprocess.STDOUT, start_new_session=True)
        children.append(p); return p
    def check_limits():
        if mem['cap_hit']: raise Gate('memory cap')
        if mem['deadline_hit']: raise Gate('deadline')
    def run_group(name, specs):
        r = step(name); procs = {k: spawn(args, k + '.log') for k, args in specs.items()}; st.update(child_pids={k: p.pid for k, p in procs.items()}, children_started=True, children_started_utc=B.utc())
        while any(p.poll() is None for p in procs.values()): time.sleep(5)
        rcs = {k: p.returncode for k, p in procs.items()}; done(r, rcs); check_limits()
        if any(rcs.values()): raise Gate(f'child stage failed in {name}: {rcs} (see logs/)')
    try:
        pre = json.loads((BASE / 'preflight/preflight.json').read_text())
        if not pre['passed']: raise Gate('preflight not passed')
        run_group('average_and_score', {'score-7': ['--stage', 'score', '--seed', '7'], 'score-17': ['--stage', 'score', '--seed', '17']})
        run_group('analyse', {'analyse': ['--stage', 'analyse']})
        json.loads((BASE / 'summary.json').read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError('non-finite ' + c)))
    except BaseException as e:
        err = e.args[0] if isinstance(e, Gate) and e.args and e.args[0] in ('memory cap', 'deadline') else repr(e)
        failure = {'error': err, 'traceback': traceback.format_exc(), 'failed_utc': B.utc(), 'failed_step': st.d.get('step'), 'smoke_non_evidential': SM}
        (BASE / 'failure-record.json').write_text(json.dumps(failure, indent=2) + '\n'); print('FAILURE', failure['error'], flush=True)
        kill_children()
    (BASE / 'pipeline-timeline.json').write_text(json.dumps(timeline, indent=1) + '\n')
    r = step('report')
    try: write_report(BASE, SM, timeline, failure, mem['peak'])
    except BaseException:
        (BASE / 'worker-report.md').write_text('# E0078 worker report (generation failed)\n\n```\n' + traceback.format_exc() + '\n```\n' + json.dumps(failure, indent=2) + '\n')
    done(r, 0)
    r = step('seal'); so = BASE.parent / ('seal-stdout-smoke.txt' if SM else 'E0078-attempt-01-seal-stdout.txt'); vo = BASE.parent / ('verify-stdout-smoke.txt' if SM else 'E0078-attempt-01-verify-stdout.txt')
    rc = subprocess.run([PY, '-B', str(HERE / 'seal.py'), str(BASE)] + (['--failed'] if failure else []), cwd=B.REPO, env=ENV, stdout=open(so, 'wb'), stderr=subprocess.STDOUT).returncode; done(r, rc)
    ok = False
    if rc == 0:
        r = step('read_back'); rc2 = subprocess.run([PY, '-B', str(HERE / 'verify_seal.py'), str(BASE)], cwd=B.REPO, stdout=open(vo, 'wb'), stderr=subprocess.STDOUT).returncode; done(r, rc2); ok = rc2 == 0
    if failure: st.update(stage='failed_sealed' if ok else 'failed_unsealed', step='finished', last_error=failure['error'], peak_total_rss_gib=mem['peak'] / 1024 ** 3)
    elif ok: st.update(stage='sealed', step='finished', last_error=None, peak_total_rss_gib=mem['peak'] / 1024 ** 3)
    else: st.update(stage='failed_unsealed', step='finished', last_error='seal or read-back failed', peak_total_rss_gib=mem['peak'] / 1024 ** 3)
    st.stop = True; print(B.utc(), 'DONE', st.d['stage'], flush=True); return 0 if ok and not failure else 1


def jd(x, n=6000):
    t = json.dumps(x, indent=1, sort_keys=True, default=str); return t if len(t) <= n else t[:n] + '\n... [truncated; full object in the named file]'


def jl(p):
    try: return json.loads(pathlib.Path(p).read_text())
    except Exception as e: return {'unreadable': repr(e)}


def keys_line(d):
    """Every boolean key of a gate record, with its value (the report lists every gate by key)."""
    d = d.get('checks', d) if isinstance(d, dict) else {}
    return '; '.join(f"{k}={'T' if v else 'F'}" for k, v in d.items() if isinstance(v, bool))


def write_report(BASE, SM, timeline, failure, peak):
    L = []; add = L.append
    notes = B.OUT / ('worker-prelaunch-notes-smoke.md' if SM else 'worker-prelaunch-notes.md')
    if notes.exists(): add(notes.read_text().rstrip() + '\n\n---\n')
    add(f'# E0078 attempt-01 worker report{" (SMOKE TEST, non-evidential)" if SM else ""}\n')
    add(f'Generated by pipeline.py at {B.utc()}. Verdict: **{"FAILED" if failure else "completed"}**.\n')
    add('## First unresolved failure\n'); add(('```\n' + failure.get('error', '') + '\nstep: ' + str(failure.get('failed_step')) + '\n```\n') if failure else 'None.\n')
    add('## Commands and sources\n')
    add(f'- plan SHA-256 `{B.PLAN_SHA}`; launch commit `{B.LAUNCH_COMMIT}`; python `{B.PY}`; archive `{B.OUT}`')
    add('- stages: `pipeline.py` runs `e0078.py --stage score --seed 7|17` (parallel; each averages the 30 E0076 EMA states, scores, replays, checks, ablates and diagnoses), `--stage analyse`, then `seal.py` and `verify_seal.py`; threads per process = ' + THREADS)
    add('- interactive part, run before launch: `e0078.py --stage provenance`, `e0078.py --stage preflight --smoke`, `pipeline.py --smoke`, `e0078.py --stage preflight`, then `nohup pipeline.py`')
    for f in B.SOURCES: add(f'- `{f}` `{B.sha(HERE / f)}`')
    add(f'- `plan.md` `{B.sha(B.PLAN)}`')
    add('\n## Stages and runtime\n')
    for t in timeline: add(f"- {t['step']}: {t['start_utc']} -> {t['end_utc']}, {t['seconds']:.0f} s, exit {t['exit_code']}")
    tot = sum(t['seconds'] for t in timeline); add(f'\nTotal pipeline seconds (sum of stages): {tot:.0f}. Peak total RSS (pipeline + children): {peak / 1024 ** 3:.2f} GiB (cap 56 GiB; preflight failure above 48 GiB). Deadline 258,600 s.\n')
    for s in (7, 17):
        f = BASE / str(s) / 'score_seed.json'
        if f.exists(): d = jl(f); add(f"Seed {s}: child seconds `{json.dumps(d.get('timing'))}`, child peak RSS {d.get('peak_rss_mib_score_process')} MiB (bytes of run artifacts are in the sealed manifest)")
    add('\n## Provenance and digests\n')
    pv = B.OUT / 'provenance.json'
    if pv.exists(): add('```\n' + jd({k: v for k, v in jl(pv).items() if k in ('git', 'plan_sha256', 'sources', 'storage', 'manifest_digest_check', 'manifest_digest_check_rows', 'manifest_digest_check_rows_equal_E0077_record', 'passed', 'source_scan_review', 'locked_inputs_plan_table', 'runner_manifest_constants_without_recorded_digest_row', 'stage_script_manifests_recorded_in_plan')}, 16000) + '\n```\n')
    mc = B.OUT / 'manifest-digest-check.json'
    if mc.exists():
        d = jl(mc); add('Consumed manifests (name: digest, file equals constant, recorded digest; the 32 inherited rows, equal to E0077\'s manifest-digest-check.json, plus the locked-input table of the plan above):')
        for r in d.get('rows', []): add(f"- {r['name']} {r['record']} `{r['constant'][:16]}...` equal={r['file_digest_equals_constant']} recorded={r['has_recorded_digest']}")
    if pv.exists():
        used = jl(pv).get('manifest_entries_used', {})
        add('\nEntries used (every one matches the plan or its sealed manifest):')
        for k in ('E0073_checkpoints_and_grids', 'E0076_files', 'E0077_files'): add(f'- {k}:\n```\n' + jd(used.get(k), 5000) + '\n```')
        for s, v in used.get('E0076_dense_state_files', {}).items(): add(f"- E0076 dense EMA files, seed {s}: {v.get('count')} files, looks {v.get('looks_read')}, all match the manifest, the dense-archive index, epoch and arm: {v.get('all_match_manifest_and_index_and_epoch_and_arm')}")
    add('\n## Gates (every gate by key)\n')
    pf = BASE / 'preflight/preflight.json'
    if pf.exists(): add('### Preflight summary\n```\n' + jd(jl(pf), 9000) + '\n```\n')
    f = BASE / 'preflight/closure_input_gate.json'
    if f.exists(): d = jl(f); add(f"- preflight closure_input_gate: passed={d.get('passed')}; keys: {keys_line(d)}")
    for s in (7, 17):
        for g in ('cache_prefix_gate', 'nll_check', 'control_replay', 'matched_reference_replay', 'e0077_reference'):
            f = BASE / 'preflight' / str(s) / f'{g}.json'
            if f.exists(): d = jl(f); add(f"- seed {s} preflight {g}: passed={d.get('passed')}; keys: {keys_line(d)}")
        f = BASE / 'preflight' / str(s) / 'averaging.json'
        if f.exists(): d = jl(f); add(f"- seed {s} preflight input gates: passed={d['input_gates'].get('passed')}; keys: {keys_line(d['input_gates'])}; identity gate: {keys_line(d['identity_gate'])}")
        f = BASE / str(s) / 'score_seed.json'
        if f.exists():
            d = jl(f); av = d.get('averaging', {})
            add(f"- seed {s} score-stage input gates: passed={av.get('input_gates', {}).get('passed')}; keys: {keys_line(av.get('input_gates', {}))}; identity gate: {keys_line(av.get('identity_gate', {}))}; averaged checkpoint `{av.get('checkpoint')}` `{av.get('checkpoint_sha256')}`")
            for g in ('control_replay', 'matched_reference_replay', 'e0077_reference'):
                dd = d.get(g, {}); per = '; '.join(f"{e}: " + ', '.join(f"{k}={'T' if v else 'F'}" for k, v in dd[e].items() if isinstance(v, bool)) for e in ('ema', 'raw') if isinstance(dd.get(e), dict))
                add(f"- seed {s} {g} (score stage): passed={dd.get('passed')}; " + (per if per else keys_line(dd)))
            add(f"- seed {s} callback equivalence, target substitution, cyclic shuffle and cover validity (all arms): {d.get('gates')}")
    sp = BASE / 'summary.json'; summ = jl(sp) if sp.exists() else {}
    if summ:
        add('\n## Selection table\n'); add('| seed | arm | look | cutoff | F1 | checkpoint SHA-256 |'); add('|---|---|---|---|---|---|')
        for s, rows in summ.get('selection_table', {}).items():
            for arm, v in rows.items(): add(f"| {s} | {arm} | {v.get('look')} | {v.get('cutoff')} | {v.get('f1')} | {str(v.get('checkpoint_sha256'))[:16]}... |")
        add('\n## Primary and counting\n```\n' + jd({k: summ.get(k) for k in ('primary_E0078_ema_minus_E0073_ema', 'secondary_matched_minus_shuffled_averaged_state', 'qualifies', 'counting', 'all_gates_passed', 'control_mean_ema_f1', 'matched_reference_mean_ema_f1_E0076', 'E0078_minus_E0076_positive_both_seeds', 'batch16_decision_input')}, 16000) + '\n```\n')
        add('## Descriptive contrasts (graph-paired, default_rng(20261202), 10,000 resamples; never used for selection or promotion)\n```\n' + jd({k: {kk: vv for kk, vv in v.items() if kk in ('mean', 'ci95', 'se', 'called', 'by_seed', 'both_seeds_positive', 'per_graph_median_delta', 'note')} if isinstance(v, dict) else v for k, v in summ.get('descriptive_contrasts', {}).items()}, 30000) + '\n```\n')
        add('## Development NLL of the averaged state against E0076\'s EMA curve\n```\n' + jd(summ.get('development_nll'), 12000) + '\n```\n')
        add('## Distances\n```\n' + jd(summ.get('distances'), 8000) + '\n```\n')
        add('## Pooled error taxonomy counts (seeds 7 and 17)\n```\n' + jd((summ.get('diagnostics_pooled') or {}).get('pooled_taxonomy_counts_over_seeds_7_17'), 9000) + '\n```\n')
        add('## Diagnostics, threshold diagnostics, fragility\n```\n' + jd({k: summ.get(k) for k in ('diagnostics_pooled', 'threshold_diagnostics', 'fragility')}, 40000) + '\n```\n')
        add('## Ablations (descriptive, co-adaptation)\n```\n' + jd({s: {k: {kk: vv for kk, vv in v.items() if kk in ('ablated_minus_with_mean', 'graphs_ablated_better', 'graphs_ablated_worse', 'cutoff')} for k, v in (summ.get('ablations') or {}).get(s, {}).items()} for s in ('7', '17')}, 5000) + '\n```\n')
    add('## Deviations\n')
    rl = B.OUT / 'repair-log.json'
    if rl.exists(): add('`repair-log.json`:\n```\n' + rl.read_text() + '```')
    add('- Built on E0077\'s committed sources (digests equal the plan table; E0077 is itself built from E0076\'s, E0075\'s, E0073 attempt-02\'s and E0071\'s): the fit, stream, resume, rate-ratio, truncation and dense-archive parts are dropped; the runner is relabelled by build_runner.py and still defines the unused fit path (reported in the source-scan review). Cross-host float equalities are never gates.')
    add('- analysis/ is absent on this host; H0001\'s historical-shim/ (read-only, digests asserted) supplies the five historical modules.')
    add('- HEAD is a coordinator commit after the launch commit (the launch commit is an ancestor); the launch commit is recorded as base_commit and launch_commit in the manifest (see provenance.json git block).')
    add('- The inherited training-subset NLL and end-of-budget dynamics blocks are dropped (no training, not listed in the plan); the development NLL, distances, contrasts and decision flag are new.')
    add('- The NLL-consistency preflight gate (E0076\'s archived EMA states re-evaluated with C.validation equal E0076\'s sealed curve bitwise at every averaged look) is an added gate for the plan\'s "EMA-style evaluation exactly as the curve computes it".')
    add('- pipeline-status.json and pipeline.log are excluded from the seal (they change after sealing).')
    (BASE / 'worker-report.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__': sys.exit(main())
