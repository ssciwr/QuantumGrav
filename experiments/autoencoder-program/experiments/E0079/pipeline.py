"""E0079 detached pipeline: fit (seed 7 | seed 17, parallel children) -> select and score (seed 7 | seed 17, parallel children) -> analyse -> worker-report.md -> seal -> read back.
Usage: pipeline.py [--smoke] (smoke: same stages in OUT/smoke-test, non-evidential). Derived from E0076's committed pipeline.py (2092b537...).
Status: BASE/pipeline-status.json (stage, pid, heartbeat_utc, step, peak RSS) refreshed every 60 s and at every stage change (the plan requires at least every 10 minutes).
Memory safeguard: total RSS of this process and all descendants polled every 15 s (the plan requires at least every 30 s); peak recorded; above 56 GiB the children are terminated
and the attempt is sealed as failed_sealed with last_error 'memory cap'. Run-stage deadline 258,600 s from pipeline start: children terminated, failed_sealed with last_error 'deadline'.
Any failed gate, exception or non-finite value: failure-record.json + worker-report.md, seal what exists (--failed), stage failed_sealed. Never retries.
The preflight ran before launch (preflight/preflight.json must say passed)."""
import argparse, json, os, pathlib, signal, subprocess, sys, threading, time, traceback
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e0079_base as B
import psutil

HERE = B.HERE; PY = str(B.PY); CAP = 56 * 1024 ** 3; POLL = 15; HEARTBEAT = 60
DEADLINE = 258600   # run-stage deadline, seconds from pipeline start (72 h cap minus 10 min; batch 15 amendment 2)
THREADS = os.environ.get('E0079_THREADS', '1')
ENV = dict(os.environ, E0079_THREADS=THREADS, OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')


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
    BASE = B.OUT / 'smoke-test' if SM else B.OUT; flag = ['--smoke'] if SM else []; logs = BASE / 'logs'; logs.mkdir(parents=True, exist_ok=True)
    st = Status(BASE); st.update(stage='pipeline', pid=os.getpid(), pipeline_started_utc=B.utc(), step='start', last_error=None, smoke_non_evidential=SM, peak_total_rss_gib=0.0, deadline_seconds=DEADLINE)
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
        p = subprocess.Popen([PY, '-B', str(HERE / 'e0079.py'), *args, *flag], cwd=B.REPO, env=ENV, stdout=open(logs / log, 'wb'), stderr=subprocess.STDOUT, start_new_session=True)
        children.append(p); return p
    def check_limits():
        if mem['cap_hit']: raise Gate('memory cap')
        if mem['deadline_hit']: raise Gate('deadline')
    def run_group(name, specs):
        r = step(name); procs = {k: spawn(args, k + '.log') for k, args in specs.items()}; st.update(child_pids={k: p.pid for k, p in procs.items()})
        while any(p.poll() is None for p in procs.values()): time.sleep(5)
        rcs = {k: p.returncode for k, p in procs.items()}; done(r, rcs); check_limits()
        if any(rcs.values()): raise Gate(f'child stage failed in {name}: {rcs} (see logs/)')
    try:
        pre = json.loads((BASE / 'preflight/preflight.json').read_text())
        if not (pre['passed'] or (SM and all(pre[str(s)][k] is True for s in (7, 17) for k in ('stream_gate', 'loaded_state_gate', 'loaded_state_nll_equals_E0073_look_4320_bitwise', 'optimizer_gate')))): raise Gate('preflight not passed')
        run_group('fit', {'fit-7': ['--stage', 'fit', '--seed', '7'], 'fit-17': ['--stage', 'fit', '--seed', '17']})
        run_group('select_and_score', {'score-7': ['--stage', 'score', '--seed', '7'], 'score-17': ['--stage', 'score', '--seed', '17']})
        run_group('analyse', {'analyse': ['--stage', 'analyse']})
        json.loads((BASE / 'summary.json').read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError('non-finite ' + c)))
    except BaseException as e:
        err = e.args[0] if isinstance(e, Gate) and e.args and e.args[0] in ('memory cap', 'deadline') else repr(e)
        failure = {'error': err, 'traceback': traceback.format_exc(), 'failed_utc': B.utc(), 'failed_step': st.d.get('step'), 'smoke_non_evidential': SM}
        (BASE / 'failure-record.json').write_text(json.dumps(failure, indent=2) + '\n'); print('FAILURE', failure['error'], flush=True)
        kill_children()
    r = step('report')
    try: write_report(BASE, SM, timeline, failure, mem['peak'])
    except BaseException:
        (BASE / 'worker-report.md').write_text('# E0079 worker report (generation failed)\n\n```\n' + traceback.format_exc() + '\n```\n' + json.dumps(failure, indent=2) + '\n')
    done(r, 0)
    r = step('seal'); so = BASE.parent / ('seal-stdout-smoke.txt' if SM else 'E0079-attempt-01-seal-stdout.txt'); vo = BASE.parent / ('verify-stdout-smoke.txt' if SM else 'E0079-attempt-01-verify-stdout.txt')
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
    add(f'# E0079 attempt-01 worker report{" (SMOKE TEST, non-evidential)" if SM else ""}\n')
    add(f'Generated by pipeline.py at {B.utc()}. Verdict: **{"FAILED" if failure else "completed"}**.\n')
    add('## First unresolved failure\n'); add(('```\n' + failure.get('error', '') + '\nstep: ' + str(failure.get('failed_step')) + '\n```\n') if failure else 'None.\n')
    add('## Commands and sources\n')
    add(f'- plan SHA-256 `{B.PLAN_SHA}`; launch commit `{B.LAUNCH_COMMIT}`; python `{B.PY}`; archive `{B.OUT}`')
    add('- stages: `pipeline.py` runs `e0079.py --stage fit --seed 7|17` (parallel), `--stage score --seed 7|17` (parallel), `--stage analyse`, then `seal.py` and `verify_seal.py`; threads per process = ' + THREADS)
    for f in B.SOURCES: add(f'- `{f}` `{B.sha(HERE / f)}`')
    add(f'- `plan.md` `{B.sha(B.PLAN)}`')
    add('\n## Stages and runtime\n')
    for t in timeline: add(f"- {t['step']}: {t['start_utc']} -> {t['end_utc']}, {t['seconds']:.0f} s, exit {t['exit_code']}")
    tot = sum(t['seconds'] for t in timeline); add(f'\nTotal pipeline seconds (sum of stages): {tot:.0f}. Peak total RSS (pipeline + children): {peak / 1024 ** 3:.2f} GiB (cap 56 GiB; preflight failure above 48 GiB). Deadline 258,600 s.\n')
    for s in (7, 17):
        f = BASE / str(s) / 'fit/timing.json'
        if f.exists(): add(f'Fit timing seed {s}: `' + json.dumps(jl(f)) + '` (bytes of run artifacts are in the sealed manifest)')
    add('\n## Provenance and digests\n')
    pv = B.OUT / 'provenance.json'
    if pv.exists(): add('```\n' + jd({k: v for k, v in jl(pv).items() if k in ('git', 'plan_sha256', 'sources', 'storage', 'manifest_digest_check', 'manifest_digest_check_rows', 'manifest_digest_check_rows_equal_E0076_record', 'data_manifests', 'passed', 'source_scan_review', 'locked_inputs_plan_table', 'manifest_entries_used', 'runner_manifest_constants_without_recorded_digest_row', 'stage_script_manifests_recorded_in_plan')}, 14000) + '\n```\n')
    mc = B.OUT / 'manifest-digest-check.json'
    if mc.exists():
        d = jl(mc); add('Consumed manifests (name: digest, file equals constant, recorded digest; the 32 inherited rows, equal to E0076\'s manifest-digest-check.json, plus the locked-input table of the plan above):')
        for r in d.get('rows', []): add(f"- {r['name']} {r['record']} `{r['constant'][:16]}...` equal={r['file_digest_equals_constant']} recorded={r['has_recorded_digest']}")
    add('\nNew data produced by this record (sealed, read back before the fit used it; full per-check results in data-gen/*/data-checks/data_checks.json):')
    for nm in ('train-extra-04', 'train-extra-05'):
        dcj = jl(B.OUT / 'data-gen' / nm / 'data-checks/data_checks.json'); ch = dcj.get('checks', {})
        add(f"- {nm}: manifest SHA-256 `{B.sha(B.ARCHIVE / 'data' / nm / 'artifact-manifest.json') if (B.ARCHIVE / 'data' / nm / 'artifact-manifest.json').exists() else None}`; checks 1-4 passed={dcj.get('all_checks_1_to_4_passed')}; KS p-values={ {k: round(v['p_value'], 4) for k, v in ch.get('4_distribution', {}).get('tests', {}).items()} }; disjointness: {jd({k: v for k, v in ch.get('3_disjointness', {}).items() if k.startswith('new') or k.startswith('self')}, 2500)}; seed ranges: {ch.get('5_seed_range', {}).get('seed_range')}")
    add('\n## Gates (every gate by key)\n')
    pf = BASE / 'preflight/preflight.json'
    if pf.exists(): add('### Preflight summary\n```\n' + jd(jl(pf), 9000) + '\n```\n')
    for g in ('rate_checks', 'closure_input_gate'):
        f = BASE / 'preflight' / f'{g}.json'
        if f.exists(): d = jl(f); add(f"- preflight {g}: passed={d.get('passed')}; keys: {keys_line(d)}")
    for s in (7, 17):
        for g in ('stream_gate', 'loaded_state_gate', 'optimizer_gate', 'resume_gate', 'full_pool_gate', 'cache_prefix_gate', 'control_replay'):
            f = BASE / 'preflight' / str(s) / f'{g}.json'
            if f.exists(): d = jl(f); add(f"- seed {s} preflight {g}: passed={d.get('passed')}; keys: {keys_line(d)}")
        f = BASE / str(s) / 'fit/identity_checks.json'
        if f.exists(): d = jl(f); add(f"- seed {s} post-fit identity checks: all_passed={d.get('all_passed')}; keys: {keys_line(d)}; snapshots: {d.get('snapshot_checks')}")
        for g in ('truncation_arm', 'control_replay'):
            f = BASE / str(s) / f'{g}.json'
            if f.exists(): d = jl(f); add(f"- seed {s} {g} (score stage): passed={d.get('passed')}; keys: {keys_line(d)}")
    sp = BASE / 'summary.json'; summ = jl(sp) if sp.exists() else {}
    if summ:
        add('\n## Selection table\n'); add('| seed | arm | look | cutoff | F1 | checkpoint SHA-256 |'); add('|---|---|---|---|---|---|')
        for s, rows in summ.get('selection_table', {}).items():
            for arm, v in rows.items(): add(f"| {s} | {arm} | {v.get('look')} | {v.get('cutoff')} | {v.get('f1')} | {str(v.get('checkpoint_sha256'))[:16]}... |")
        add('\nDeclared rule (selection over all 5,761 looks):\n```\n' + jd(summ.get('declared_rule'), 4000) + '\n```\n')
        add('## Primary, secondaries and counting\n```\n' + jd({k: summ.get(k) for k in ('primary_ema_minus_E0073_ema', 'matched_ema_minus_E0076_ema_registered', 'q16', 'secondary_raw_minus_E0073_raw_registered', 'secondary_ema_minus_own_raw', 'secondary_raw_matched_minus_shuffled', 'qualifies', 'counting', 'all_gates_passed', 'control_mean_ema_f1', 'declared_case_minimum_in_looks_0_4320_either_seed', 'declared_case_raw_minimum_in_looks_0_4320_either_seed', 'candidate_state_scored')}, 14000) + '\n```\n')
        add('## Descriptive contrasts (graph-paired, default_rng(20261202), 10,000 resamples; never used for selection or promotion; the registered matched contrast E0079 - E0076 is above)\n```\n' + jd({k: {kk: vv for kk, vv in v.items() if kk in ('mean', 'ci95', 'se', 'called', 'by_seed', 'both_seeds_positive', 'per_graph_median_delta')} if isinstance(v, dict) else v for k, v in summ.get('descriptive_contrasts', {}).items()}, 30000) + '\n```\n')
        add('## End-of-budget dynamics (E0076 over the same looks and E0073 over looks 4,080-4,320 alongside)\n```\n' + jd(summ.get('end_of_budget_dynamics'), 20000) + '\n```\n')
        add('## NLL step over the segment (EMA and raw, per seed; E0076\'s values alongside)\n```\n' + jd(summ.get('nll_step_over_the_segment'), 12000) + '\n```\n')
        add('## Training loss by row group, against E0076 (descriptive)\n```\n' + jd(summ.get('training_loss_by_row_group_vs_E0076'), 8000) + '\n```\n')
        add('## Training-subset NLL at the selected looks\n```\n' + jd(summ.get('training_subset_nll_at_selected_looks'), 8000) + '\n```\n')
        add('## Pooled error taxonomy counts (seeds 7 and 17)\n```\n' + jd((summ.get('diagnostics_pooled') or {}).get('pooled_taxonomy_counts_over_seeds_7_17'), 9000) + '\n```\n')
        add('## Diagnostics, end states, threshold diagnostics, fragility\n```\n' + jd({k: summ.get(k) for k in ('diagnostics_pooled', 'end_state_relative_l2_vs_E0073_and_E0076', 'threshold_diagnostics', 'fragility')}, 40000) + '\n```\n')
        for s in (7, 17):
            ab = (summ.get('seeds', {}).get(str(s), {}) or {}).get('ablation_details')
            if ab: add(f'Ablations seed {s} (descriptive, co-adaptation):\n```\n' + jd({k: {kk: vv for kk, vv in v.items() if kk in ('ablated_minus_with_mean', 'graphs_ablated_better', 'graphs_ablated_worse', 'cutoff', 'look')} for k, v in ab.items()}, 3000) + '\n```\n')
    add('## Deviations\n')
    rl = B.OUT / 'repair-log.json'
    if rl.exists(): add('`repair-log.json`:\n```\n' + rl.read_text() + '```')
    add('- Built on E0076\'s committed sources (digests equal the plan table; build_runner.py builds run_experiment.py from E0076\'s): fresh per-seed stream manual_seed(20261216 + seed) replaces the loaded stream (everything else of E0073\'s end state restored exactly), 24,576-row pool (train-extra-04 and -05 appended), matched contrast against E0076, three-way training-loss split, train-extra-04 subset NLL, adapted full-pool and cache-prefix gates. Cross-host float equalities are never gates.')
    add('- CausalSets.jl commit 67c21ae2f462326e6a27aa8470f06c466da59cbe was exported read-only with git archive (tree 803a3824...) into ~/.cache/quantumgrav-e0079-julia/ instead of the named worktree path, which does not exist on this host; the clone stayed on main with no state-changing git command. Julia 1.13.2 (E0039 used 1.13.4 on arm64) with at most 6 threads; the generated data was checked and sealed before use.')
    add('- analysis/ is absent on this host; H0001\'s historical-shim/ (read-only, digests asserted) supplies the five historical modules.')
    add('- HEAD may be a coordinator commit after the launch commit; the launch commit is recorded as base_commit and launch_commit (see provenance.json git block). Untracked E0073 source copies and QuantumGrav.jl/src/test.ipynb in the working tree are not inputs.')
    add('- Hard-coded True entries of inherited gate dictionaries are moved to notes fields. The first-update gate is dropped (no schedule); the rate-ratio gate does not apply; E0076\'s stream gate against the continued 20261215 stream is dropped because the loaded stream is discarded.')
    add('- The preflight stream gate checks the first two fresh stream passes against an independent regeneration (and the loaded state against the plan constants); the adapted full-pool gate compares 1,536 trained updates to those passes; the post-fit gate covers all 360 passes. No archived update trace is a reference (none exists).')
    add('- pipeline-status.json and pipeline.log are excluded from the seal (they change after sealing).')
    (BASE / 'worker-report.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__': sys.exit(main())
