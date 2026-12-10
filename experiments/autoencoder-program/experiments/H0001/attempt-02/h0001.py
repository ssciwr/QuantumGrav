"""H0001 attempt-02 stages (plan 1cbcb79e...). Usage:
  h0001.py --stage sarm      [--smoke]            S arm: re-score frozen selected states on this host, compare with archived grids
  h0001.py --stage preflight [--smoke]            T-arm gates (inputs, stream vs E0070 archive and regeneration, resume equality, pool/dual), time
  h0001.py --stage fit --seed S [--smoke]         T arm: E0070's resumable state at update 483,840 -> updates 483,841-552,960
  h0001.py --stage score     [--smoke]            T-arm selection, scoring, contrasts, descriptive comparisons, summary.json
--smoke writes under OUT/smoke-test (non-evidential): S arm on one state per seed; T arm 768 updates.
Built on run_experiment.py (E0071's runner via build_runner.py). Threads: torch.set_num_threads(1) per process (inherited from
E0071's setup; two fit processes and the S-arm process use 3 of the 6 physical cores). Scoring uses grid_seq (no fork pool) so
summed RSS stays a true total for the memory safeguard."""
import argparse, copy, gc, json, math, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h0001_base as B
import numpy as np

SEEDS = (7, 17)
START = 483840; START_LOOK = 2520; END_FULL = 552960; EVERY = 192; PB = 384
START_GLOBAL_PASS = 1980; START_STREAM_PASS = 540; E70_SEG_FIRST_UPDATE = 276481; E70_LOOKS = 2881
STATE_SHA = {7: '55dd8567059ecdcdc38997a14135c14b7c3ba6230b2a811cefc8514c9380814b', 17: '1000199796412eb6df627a13e589c65a2ef963d7dcb56bc76e2379c0b203bd46'}
E70_CURVE_PFX = {7: '3d7c003d', 17: 'd9fcdaad'}; E70_TRACE_PFX = {7: '3263a1bf', 17: '2da6c72b'}; E70_ORIENT_PFX = {7: '098e6b5a', 17: 'f8d3ad5a'}
E70_END_PFX = {7: '6c76f5ea', 17: 'a506d69c'}
MANIFEST = {'E0065': '7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b', 'E0066': '019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f',
            'E0070': '1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2', 'E0071': '73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426'}
# selected states and locked cutoffs (each record's sealed summary / result; re-checked against the summaries below)
CK = {('E0065', 'ema'): {7: 'b8dae9c4', 17: '7fcb4816'}, ('E0065', 'raw'): {7: 'a0b4c9c3', 17: '9192a7b3'},
      ('E0066', 'ema'): {7: 'a14b38b6', 17: 'd49f7eaa'}, ('E0066', 'raw'): {7: 'c19c9542', 17: 'c5a3bb10'},
      ('E0070', 'ema'): {7: '23e7ff2e', 17: '802f8c5d'}, ('E0070', 'raw'): {7: '8be0d488', 17: '96d5e776'},
      ('E0071', 'ema'): {7: 'f2cc11a0', 17: 'dea59365'}, ('E0071', 'raw'): {7: 'd2c92d3c', 17: '7b05d43f'}}
CUT = {('E0065', 'ema'): {7: .61, 17: .60}, ('E0065', 'raw'): {7: .54, 17: .57}, ('E0066', 'ema'): {7: .61, 17: .59}, ('E0066', 'raw'): {7: .54, 17: .57},
       ('E0070', 'ema'): {7: .52, 17: .65}, ('E0070', 'raw'): {7: .59, 17: .59}, ('E0071', 'ema'): {7: .61, 17: .61}, ('E0071', 'raw'): {7: .56, 17: .56}}
BOOT_SEED = 20261202
DEADLINE = 258600   # run-stage deadline: 72 h cap minus 10 min (batch 15 amendment 2, user instruction 2026-12-10); was 42,600 s


def col(c): return int(round(c * 100)) - 1


def boot(d):
    rng = np.random.default_rng(BOOT_SEED); b = np.array([d[rng.integers(0, 64, 64)].mean() for _ in range(10000)])
    lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
    return {'mean': float(d.mean()), 'ci95': [lo, hi], 'se': float(b.std()), 'resolved': bool(lo > 0 or hi < 0)}


def paired(a, b):
    """a, b: {seed: per-graph F1 vector (64)}. Graph-paired seed-mean difference with bootstrap."""
    d = sum(a[s] - b[s] for s in SEEDS) / len(SEEDS); r = boot(d)
    r['by_seed'] = {str(s): float((a[s] - b[s]).mean()) for s in SEEDS}; r['both_seeds_positive'] = all((a[s] - b[s]).mean() > 0 for s in SEEDS)
    return r


def jdump(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, sort_keys=True, allow_nan=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x)) + '\n')


def jload(p): return json.loads(Path(p).read_text())


def ctx(smoke, label):
    base = B.OUT / 'smoke-test' if smoke else B.OUT; base.mkdir(parents=True, exist_ok=True)
    if smoke: os.environ['E0071_SMOKE'] = '1'   # inherited runner smoke flag (marks written gate files non-evidential)
    B.check_inputs(); R = B.load_runner(base, label); S = R.setup(B.runner_args(base, label))
    import torch
    if os.environ.get('H0001_THREADS'): torch.set_num_threads(int(os.environ['H0001_THREADS']))   # intra-op threads per process (setup() sets 1); same value for both seeds and the resume gate
    return base, R, S


def verify_manifest_file(rec, path):
    """Check a file against its record's sealed manifest (manifest digest asserted)."""
    root = B.ARCHIVE / rec / 'attempt-01'; mp = root / 'artifact-manifest.json'; assert B.sha(mp) == MANIFEST[rec], rec
    m = jload(mp); rel = Path(path).relative_to(root).as_posix(); row = [x for x in m['artifacts'] if x['path'] == rel]
    assert len(row) == 1, (rec, rel); d = B.sha(path); assert d == row[0]['sha256'] and Path(path).stat().st_size == row[0]['size_bytes'], (rec, rel)
    return d


def load_grid99(p):
    """Archived grids are stored either thresholds x graphs (99, 64) or graphs x thresholds (64, 99); orient by shape (as tools/recompute_primary.py)."""
    g = np.load(p); assert g.shape in ((99, 64), (64, 99)), g.shape
    return g if g.shape == (99, 64) else g.T


def residual_grid(R, S, model):
    import torch
    with torch.no_grad(): res = model.residual(S.encode(model, S.dev))
    t = time.perf_counter(); g = R.grid_seq(S, model, res, S.target); return g, time.perf_counter() - t


def grid_cmp(host, arch, cut):
    i = col(cut); diff = np.abs(host - arch)
    return {'bitwise_equal': bool(np.array_equal(host, arch)), 'differing_cells': int((host != arch).sum()), 'max_abs_diff': float(diff.max()),
            'cutoff': cut, 'f1_host': float(host[i].mean()), 'f1_archive': float(arch[i].mean()), 'f1_host_minus_archive': float(host[i].mean() - arch[i].mean())}


def load_state_model(C, path):
    import torch
    ld = torch.load(path, weights_only=True, map_location='cpu'); m = C.createB().eval(); m.load_state_dict(ld['model'], strict=True); return m, ld


# ============================================================ S arm
def stage_sarm(a):
    base, R, S = ctx(a.smoke, 'sarm'); od = base / 'sarm'; od.mkdir(exist_ok=True); rows = {}; host = {}; arch = {}
    states = [('E0066', 'ema')] if a.smoke else [(r, k) for r in ('E0065', 'E0066', 'E0070', 'E0071') for k in ('ema', 'raw')]
    for rec in ('E0065', 'E0066', 'E0070', 'E0071'):   # locked cutoffs re-checked against each sealed summary
        sm = B.ARCHIVE / rec / 'attempt-01/summary.json'; verify_manifest_file(rec, sm); st = jload(sm)['selection_table'] if 'selection_table' in jload(sm) else None
        if st:
            for s in SEEDS:
                for k in ('ema', 'raw'):
                    assert abs(st[str(s)][k]['cutoff'] - CUT[(rec, k)][s]) < 1e-9, (rec, s, k, st[str(s)][k]['cutoff'])
    for s in SEEDS:
        t0 = time.time(); C = R.seed_ctx(S, s, True); ctx_s = time.time() - t0
        for rec, k in states:
            d = B.ARCHIVE / rec / 'attempt-01' / str(s) / k; ck = d / 'checkpoint.pt'; ckd = verify_manifest_file(rec, ck); assert ckd.startswith(CK[(rec, k)][s]), (rec, k, s)
            gp = d / 'grid_f1_per_graph_99_thresholds.npy'; verify_manifest_file(rec, gp); ag = load_grid99(gp)
            m, ld = load_state_model(C, ck); g, sec = residual_grid(R, S, m)
            np.save(od / f'{rec}_{k}_{s}_host_grid.npy', g)
            rows[f'{rec}_{k}_{s}'] = {'record': rec, 'kind': k, 'seed': s, 'checkpoint_sha256': ckd, 'look': ld['epoch'], 'archive_grid': str(gp.relative_to(B.ARCHIVE)), 'grid_seconds': sec, **grid_cmp(g, ag, CUT[(rec, k)][s])}
            host[(rec, k, s)] = g; arch[(rec, k, s)] = ag
            print('S arm', rec, k, s, 'bitwise', rows[f'{rec}_{k}_{s}']['bitwise_equal'], 'cells', rows[f'{rec}_{k}_{s}']['differing_cells'], round(sec, 1), 's', flush=True)
        rows[f'seed_ctx_seconds_{s}'] = ctx_s; del C; gc.collect()
    out = {'stage': 'sarm', 'smoke_non_evidential': a.smoke, 'states': rows, 'grid_method': 'grid_seq (inherited; sequential over 99 thresholds)',
           'all_bitwise_equal': all(v['bitwise_equal'] for v in rows.values() if isinstance(v, dict)), 'xhost_seed_ctx': R.XHOST, 'peak_rss_mib': B.peak_rss_mib()}
    if not a.smoke:
        con = {}
        for nm, rec in (('E0071_ema_minus_E0066_ema', 'E0071'), ('E0070_ema_minus_E0066_ema', 'E0070')):
            for src, G in (('host', host), ('archive', arch)):
                con[f'{nm}_{src}'] = paired({s: G[(rec, 'ema', s)][col(CUT[(rec, 'ema')][s])] for s in SEEDS}, {s: G[('E0066', 'ema', s)][col(CUT[('E0066', 'ema')][s])] for s in SEEDS})
        out['contrasts'] = con
        out['rule_for_E0072_on'] = ('all 16 host grids equal the archive bitwise: keep archived E0066 control values and control-replay gates' if out['all_bitwise_equal']
                                    else 'host grids differ: from E0072 on the E0066 control is H0001 host grids (per-seed F1 at 0.61/0.59 recorded here) and control-replay gates compare to them bitwise')
        out['E0066_ema_host_f1_at_locked_cutoffs'] = {str(s): rows[f'E0066_ema_{s}']['f1_host'] for s in SEEDS}
    jdump(od / 'sarm.json', out); print('S arm done; all bitwise equal:', out['all_bitwise_equal'], flush=True)


# ============================================================ T arm common
def t_constants(R, smoke):
    seg = 768 if smoke else END_FULL - START
    R.E70_TOTAL = START; R.E70_LOOKS = START_LOOK + 1; R.E70_PASSES = START_GLOBAL_PASS; R.E70_STREAM_PASSES = START_STREAM_PASS
    R.SEG_UPDATES = seg; R.TOTAL_UPDATES = START + seg; R.NLOOK = R.TOTAL_UPDATES // EVERY + 1; R.NSEG = seg // EVERY; R.SNAP_UPDATES = ()
    R.CURVE_STEP = 2 if smoke else 6; R.SUB_EVERY = 2 if smoke else 12
    return seg


def e70_curves(S, s):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; d = verify_manifest_file('E0070', p); assert d.startswith(E70_CURVE_PFX[s])
    cv = jload(p); assert len(cv['validation_nll_by_epoch']) == E70_LOOKS
    return {'hashes': cv['raw_state_sha256_by_epoch'], 'rnll': cv['raw_validation_nll_by_epoch'], 'enll': cv['validation_nll_by_epoch'], 'cv': cv}


def e70_trace_slice(s, n):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/actual_update_trace.json'; d = verify_manifest_file('E0070', p); assert d.startswith(E70_TRACE_PFX[s])
    t = jload(p); assert t['first_update'] == E70_SEG_FIRST_UPDATE and len(t['batches']) == 276480
    i0 = START - (E70_SEG_FIRST_UPDATE - 1); return np.array(t['batches'][i0:i0 + n], dtype=np.int64)   # entries 207,361.. (1-based)


def e70_orient(s, npass):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/per_pass_orientation.json'; d = verify_manifest_file('E0070', p); assert d.startswith(E70_ORIENT_PFX[s])
    o = jload(p); assert o['first_global_pass_1based'] == 1441; i0 = START_GLOBAL_PASS + 1 - 1441
    return o['orientation_by_global_pass_1based'][i0:i0 + npass]


def load_start_state(R, S, s):
    import torch
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/resumable_state_{START}.pt'; d = verify_manifest_file('E0070', p); assert d == STATE_SHA[s]
    return torch.load(p, weights_only=True, map_location='cpu'), d


XHOST_KEYS = ('raw_nll_equals_plan_look_2880_bitwise', 'raw_nll_equals_E0070_curve_look_2880_bitwise', 'ema_nll_equals_plan_look_2880_bitwise', 'ema_nll_equals_E0070_curve_look_2880_bitwise')


def loaded_gate(R, S, C, es, s, r70):
    """Inherited loaded-state gate with this record's constants (start look 2,520). Cross-host NLL equalities vs the arm64 curve
    are recorded, not gated (plan); the hard-coded 'last_look_index_2880' key is replaced by the look-2,520 check."""
    R.E70_END_SHA = dict(STATE_SHA); S.e70_end_sha = dict(STATE_SHA)
    R.E70_RAW_HASH2880 = {x: r70[x]['hashes'][START_LOOK] for x in r70}; R.E70_NLL2880 = {x: (r70[x]['enll'][START_LOOK], r70[x]['rnll'][START_LOOK]) for x in r70}
    R.e70_ref = lambda S_, seed: r70[seed]
    g = R.loaded_state_gate(S, C, es)
    g['xhost_not_gated'] = {k: g[k] for k in XHOST_KEYS}; g['raw_nll_host_minus_E0070_look_2520'] = g['raw_nll'] - r70[s]['rnll'][START_LOOK]; g['ema_nll_host_minus_E0070_look_2520'] = g['ema_nll'] - r70[s]['enll'][START_LOOK]
    g['last_look_index_2880_key_replaced'] = g.pop('last_look_index_2880'); g['last_look_index_2520'] = int(es['looks_done']) - 1 == START_LOOK
    g['state_file_sha256_equals_plan'] = S.e70_end_sha[s] == STATE_SHA[s]
    g['note'] = 'key names are inherited from E0071 (552,960 / 2,880 / 2,160 / 720); with H0001 constants they test update 483,840, look 2,520, global pass 1,980, stream pass 540'
    gk = [k for k, v in g.items() if isinstance(v, bool) and k not in XHOST_KEYS and k not in ('passed', 'last_look_index_2880_key_replaced')]
    g['passed'] = all(g[k] for k in gk); g['gating_keys'] = gk
    return g


# ============================================================ preflight
def stage_preflight(a):
    import torch
    base, R, S = ctx(a.smoke, 'preflight'); seg = t_constants(R, a.smoke); pdir = base / 'preflight'; pdir.mkdir(exist_ok=False)
    r70 = {s: e70_curves(S, s) for s in SEEDS}; res = {'smoke_non_evidential': a.smoke, 'threads_per_process': torch.get_num_threads()}
    cg = R.closure_input_gate(S); jdump(pdir / 'closure_input_gate.json', cg); assert cg['passed'], 'closure/input gate'
    jdump(pdir / 'dual_checks.json', S.dual_checks)
    for s in SEEDS:
        t0 = time.time(); C = R.seed_ctx(S, s, True); ctx_s = time.time() - t0; es, esd = load_start_state(R, S, s)
        # stream (cross-host, integer): regenerated passes 541-720 equal E0070's archived trace entries 207,361-276,480 and orientation
        reg, perms, st540, perm540, _ = R.regen_stream(s, START_STREAM_PASS + 180, skip=START_STREAM_PASS)
        tr = e70_trace_slice(s, 180 * PB); orient = e70_orient(s, 180)
        stream = {'regenerated_passes_541_720_equal_E0070_archived_trace_entries_207361_276480': bool(np.array_equal(reg, tr)) and tr.shape == (69120, 32),
                  'E0070_orientation_passes_1981_2160_alternate_original_dual': orient == ['original' if (START_GLOBAL_PASS + 1 + i) % 2 else 'dual' for i in range(180)],
                  'loaded_order_state_equals_regenerated_after_540_passes': bool(torch.equal(es['order_state'], st540)), 'loaded_perm_equals_regenerated_pass_540': bool(torch.equal(es['perm'], perm540)),
                  'loaded_pos_end_of_pass': int(es['pos']) == PB, 'loaded_pass_idx_1980': int(es['pass_idx']) == START_GLOBAL_PASS}
        stream['passed'] = all(stream.values()); jdump(pdir / str(s) / 'stream_gate.json', stream); assert stream['passed'], ('stream gate', s, stream)
        lg = loaded_gate(R, S, C, es, s, r70); jdump(pdir / str(s) / 'loaded_state_gate.json', lg); assert lg['passed'], ('loaded-state gate', s, {k: v for k, v in lg.items() if v is False})
        rg = R.resume_gate(S, C, pdir / str(s), es); jdump(pdir / str(s) / 'resume_gate.json', rg); assert rg['passed'], ('resume gate', s, {k: v for k, v in rg.items() if v is False})
        fg = R.full_pool_gate(S, C, es); jdump(pdir / str(s) / 'full_pool_gate.json', fg); assert fg['passed'], ('full-pool gate', s)
        sec = rg['continuous_192_update_seconds_incl_one_look']; per_upd = sec / 192
        res[str(s)] = {'seed_ctx_seconds': ctx_s, 'start_state_sha256': esd, 'stream_gate': stream['passed'], 'loaded_state_gate': lg['passed'], 'resume_gate': rg['passed'], 'full_pool_gate': fg['passed'],
                       'seconds_per_update_single_process_incl_one_look': per_upd, 'full_pool_768_update_seconds': fg['seconds'], 'loaded_nll_host_minus_E0070': {'raw': lg['raw_nll_host_minus_E0070_look_2520'], 'ema': lg['ema_nll_host_minus_E0070_look_2520']}}
        del C; gc.collect()
    res['peak_rss_mib_this_process'] = B.peak_rss_mib(); per = max(max(res[str(s)]['seconds_per_update_single_process_incl_one_look'], res[str(s)]['full_pool_768_update_seconds'] / 768) for s in SEEDS)
    res['time_projection'] = {'seconds_per_update_used': per, 'T_arm_69120_seconds': per * 69120, 'T_arm_x1.2': 1.2 * per * 69120, 'E0072_69120_x1.2': 1.2 * per * 69120,
                              'segment_276480_x1.2': 1.2 * per * 276480, 'deadline_seconds': DEADLINE, 'T_arm_fits': 1.2 * per * 69120 <= DEADLINE, 'segment_276480_fits': 1.2 * per * 276480 <= DEADLINE,
                              'note': 'single-process preflight timing (max of the resume-gate and 768-update pool-gate rates); the parallel fit adds free-F1 curves and training-subset NLL; smoke timing is folded in by the pipeline report'}
    res['passed'] = all(res[str(s)][k] for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'resume_gate', 'full_pool_gate')) and res['time_projection']['T_arm_fits']
    jdump(pdir / 'preflight.json', res); print('preflight passed', res['passed'], json.dumps(res['time_projection']), flush=True)
    if not res['passed']: raise SystemExit('PREFLIGHT FAILED')


# ============================================================ fit
def stage_fit(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'fit-{s}'); seg = t_constants(R, a.smoke)
    pre = jload(base / 'preflight/preflight.json'); assert pre['passed'] or (a.smoke and all(pre[str(x)][k] for x in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'resume_gate', 'full_pool_gate')))
    fd = base / str(s) / 'fit'; fd.mkdir(parents=True, exist_ok=False); internal = fd / 'ema_selected_internal'
    C = R.seed_ctx(S, s, True); es, esd = load_start_state(R, S, s); r70 = e70_curves(S, s)
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); step_info = {}
    def at_end(opt, params, model):
        nm = [n for n, _ in model.named_parameters() if n.startswith(S.trainable)]
        steps = {n: (int(opt.state[p]['step'].item()) if p in opt.state else 0) for n, p in zip(nm, params)}
        step_info.update({'count': len(steps), 'all_equal_total': all(v == R.TOTAL_UPDATES for v in steps.values()), 'groups': len(opt.param_groups), 'lr': [g['lr'] for g in opt.param_groups], 'wd': [g['weight_decay'] for g in opt.param_groups]})
    t = time.perf_counter()
    RR = R.run_fit(S, C, C.view, R.TOTAL_UPDATES, zero, internal, log_every=60, optimizer_factory=R.adam_factory, at_end=at_end, every=EVERY,
                   curve_cut=R.LOCK_CUT2[s], curve_cut2=R.LOCK_CUT[s], sub=True, resume=es)
    fit_seconds = time.perf_counter() - t
    st = RR.st; seg_trace = RR.trace[START:]; clipn = RR.result.pop('pre_clip_grad_norms'); RR.result.pop('train_loss_split_rows')
    # ---- write outputs before any post-fit assertion
    jdump(fd / 'actual_update_trace.json', {'first_update': START + 1, 'updates': seg, 'batches': seg_trace}); np.save(fd / 'row_dual_flags.npy', RR.flags)
    jdump(fd / 'ema_validation_curve.json', {'first_look': START_LOOK + 1, 'validation_nll_by_look': st['curve'], 'raw_validation_nll_by_look': st['rcurve'], 'raw_state_sha256_by_look': st['raw_hash'],
                                             'segment_best_ema_look': st['best_epoch'], 'segment_best_ema_nll': st['best'], 'segment_best_raw_look': st['rbest_epoch'], 'segment_best_raw_nll': st['rbest']})
    jdump(fd / 'free_f1_curve.json', {'descriptive_only': True, 'cutoff_E0055': R.LOCK_CUT2[s], 'cutoff_E0058': R.LOCK_CUT[s], 'looks': st['f1_looks'], 'raw': st['f1_raw'], 'ema': st['f1_ema'], 'raw_E0058_cut': st['f1_raw2'], 'ema_E0058_cut': st['f1_ema2']})
    jdump(fd / 'training_subset_nll.json', {'descriptive_only': True, 'looks': st['sub_looks'], 'raw': st['sub_raw'], 'ema': st['sub_ema'], 'raw_new_rows': st['sub_new_raw'], 'ema_new_rows': st['sub_new_ema']})
    jdump(fd / 'pre_clip_grad_norms.json', {'clip_max_norm': R.S_CLIP, 'updates_clipped': int(sum(x > R.S_CLIP for x in clipn)), 'max': max(clipn), 'norms_by_update': clipn})
    torch.save({'model': st['best_state'], 'epoch': st['best_epoch'], 'validation_nll': st['best']}, fd / 'segment_best_ema.pt')
    torch.save({'model': st['rbest_state'], 'epoch': st['rbest_epoch'], 'validation_nll': st['rbest']}, fd / 'segment_best_raw.pt')
    torch.save(st['end_state'], fd / 'resumable_end_state.pt')
    jdump(fd / 'timing.json', {'fit_seconds_wall': fit_seconds, 'seconds_per_update': fit_seconds / seg, 'seconds_in_validation': st['t_val'], 'seconds_in_f1_curves': st['t_f1'], 'seconds_in_subset_nll': st['t_sub'], 'updates': seg, 'peak_rss_mib': B.peak_rss_mib(), 'threads': torch.get_num_threads()})
    # ---- post-fit gates (integer and same-host bitwise)
    npass = seg // PB; reg = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS)[0]; tr70 = e70_trace_slice(s, seg); o70 = e70_orient(s, npass)
    seg_arr = np.array(seg_trace, dtype=np.int64); orient = ['dual' if bool(RR.flags[p * PB:(p + 1) * PB].all()) else ('original' if not RR.flags[p * PB:(p + 1) * PB].any() else 'mixed') for p in range(npass)]
    fin = lambda v: all(math.isfinite(x) for x in v)
    ident = {'trace_equals_E0070_archived_entries': bool(np.array_equal(seg_arr, tr70)), 'trace_equals_independent_regeneration': bool(np.array_equal(seg_arr, reg)),
             'per_pass_orientation_equals_E0070': orient == o70, 'first_batch_equals_loaded_next_batch_indices': seg_trace[0] == es['next_batch_indices'],
             'restore_checks_all_true': all(RR.result['restore_checks'].values()), 'lr_constant_0.001_all_updates_one_group_zero_decay': len(RR.lrlog.lrs) == seg and all(x == [R.LR0] for x in RR.lrlog.lrs) and all(x == [0] for x in RR.lrlog.wds) and RR.lrlog.groups == {1},
             'adam_steps_all_equal_total': step_info.get('all_equal_total') is True and step_info.get('count') == R.NPARAMS, 'adam_final_lr_0.001': step_info.get('lr') == [R.LR0],
             'looks_count': len(st['curve']) == len(st['rcurve']) == len(st['raw_hash']) == seg // EVERY and bool(RR.result['looks_count_ok']),
             'decoder_bitwise_frozen': RR.result['decoder_frozen_mismatch'] == [], 'flags_shape_ok': bool(RR.flags_shape_ok), 'encoder_changed': bool(RR.result.get('encoder_changes_positive')),
             'all_values_finite': fin(st['curve']) and fin(st['rcurve']) and fin(clipn) and fin(st['f1_raw']) and fin(st['f1_ema']),
             'end_state_updates': int(st['end_state']['updates']) == R.TOTAL_UPDATES and int(st['end_state']['looks_done']) == R.NLOOK, 'clip_1000': RR.result['clip_max_norm_used'] == 1000}
    ident['all_passed'] = all(ident.values()); ident['restore_checks'] = RR.result['restore_checks']; jdump(fd / 'identity_checks.json', ident)
    jdump(fd / 'fit_result.json', {k: v for k, v in RR.result.items() if k not in ('encoder_param_changes',)} | {'start_state_sha256': esd, 'step_info': step_info})
    if not ident['all_passed']: raise SystemExit('H0001 FIT IDENTITY CHECKS FAILED ' + json.dumps({k: v for k, v in ident.items() if v is False}))
    jdump(base / str(s) / 'fit_done.json', {'seed': s, 'fit_seconds': fit_seconds}); print('fit done seed', s, round(fit_seconds, 1), flush=True)


# ============================================================ score
def stage_score(a):
    import torch
    base, R, S = ctx(a.smoke, 'score'); seg = t_constants(R, a.smoke)
    od = Path(a.score_out) if a.score_out else base / 'score'; od.mkdir(parents=True, exist_ok=False)   # --score-out: non-evidential check of the scoring path outside the sealed smoke directory
    sarm = jload(base / 'sarm/sarm.json') if (base / 'sarm/sarm.json').exists() else None
    summ = {'experiment_id': 'H0001', 'attempt': 'attempt-02', 'smoke_non_evidential': a.smoke, 'plan_sha256': B.PLAN_SHA, 'launch_commit': B.LAUNCH_COMMIT, 'runner_sha256': B.sha(B.HERE / 'run_experiment.py'), 'seeds': {}}
    G = {}; arch70 = {}; ctl66h = {}; ctl66a = {}
    for s in SEEDS:
        fd = base / str(s) / 'fit'; ident = jload(fd / 'identity_checks.json'); assert ident['all_passed']
        r70 = e70_curves(S, s); cv = jload(fd / 'ema_validation_curve.json')
        enll = list(r70['enll'][:START_LOOK + 1]) + cv['validation_nll_by_look']; rnll = list(r70['rnll'][:START_LOOK + 1]) + cv['raw_validation_nll_by_look']
        assert len(enll) == R.NLOOK
        lo = START_LOOK + 1 if a.score_out else 0   # score-check only: force selection inside the segment so the grid and contrast path runs
        sel = {'ema': min(range(lo, R.NLOOK), key=lambda i: (enll[i], i)), 'raw': min(range(lo, R.NLOOK), key=lambda i: (rnll[i], i))}
        C = R.seed_ctx(S, s, True); sd = {'selection': {}, 'xhost_seed_ctx': R.XHOST.get(s)}
        for k in ('ema', 'raw'):
            info = {'look': sel[k], 'nll': (enll if k == 'ema' else rnll)[sel[k]]}
            if sel[k] <= START_LOOK:
                info['in_E0070_looks_0_2520'] = True; info['note'] = 'minimum lies in E0070 looks 0-2,520: that state is E0070s, not rescored here (S rule)'; G[(k, s)] = None
            else:
                m, ld = load_state_model(C, fd / f'segment_best_{k}.pt'); assert ld['epoch'] == sel[k] and ld['validation_nll'] == info['nll']
                g, sec = residual_grid(R, S, m); np.save(od / f'T_{k}_{s}_grid.npy', g); mm = g.mean(1); i = int(np.argmax(mm))   # argmax, ties toward lowest cutoff
                info.update({'in_E0070_looks_0_2520': False, 'cutoff': (i + 1) / 100, 'f1': float(mm[i]), 'grid_seconds': sec, 'checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt')}); G[(k, s)] = g
            sd['selection'][k] = info
        ag = load_grid99(B.ARCHIVE / f'E0070/attempt-01/{s}/ema/grid_f1_per_graph_99_thresholds.npy'); arch70[s] = ag
        a66 = load_grid99(B.ARCHIVE / f'E0066/attempt-01/{s}/ema/grid_f1_per_graph_99_thresholds.npy'); ctl66a[s] = a66
        hp = base / f'sarm/E0066_ema_{s}_host_grid.npy'; ctl66h[s] = np.load(hp) if hp.exists() else None
        # descriptive cross-host: NLL per look vs E0070, first raw-hash mismatch, end-state distance
        e70e = np.array(r70['enll'][START_LOOK + 1:START_LOOK + 1 + seg // EVERY]); e70r = np.array(r70['rnll'][START_LOOK + 1:START_LOOK + 1 + seg // EVERY])
        de = np.array(cv['validation_nll_by_look']) - e70e; dr = np.array(cv['raw_validation_nll_by_look']) - e70r
        hm = [i for i, (x, y) in enumerate(zip(cv['raw_state_sha256_by_look'], r70['hashes'][START_LOOK + 1:])) if x != y]
        sd['nll_vs_E0070'] = {'ema_mean': float(de.mean()), 'ema_max_abs': float(np.abs(de).max()), 'ema_last': float(de[-1]), 'raw_mean': float(dr.mean()), 'raw_max_abs': float(np.abs(dr).max()), 'raw_last': float(dr[-1])}
        sd['first_raw_hash_mismatch_look'] = (START_LOOK + 1 + hm[0]) if hm else None; sd['raw_hash_matching_looks'] = seg // EVERY - len(hm)
        if not a.smoke or a.score_out:
            pe = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/resumable_end_state.pt'; assert verify_manifest_file('E0070', pe).startswith(E70_END_PFX[s])
            e70end = torch.load(pe, weights_only=True, map_location='cpu'); tend = torch.load(fd / 'resumable_end_state.pt', weights_only=True, map_location='cpu')
            def rel(x, y):
                n = sum(float(((x[k].double() - y[k].double()) ** 2).sum()) for k in y if y[k].is_floating_point()); d = sum(float((y[k].double() ** 2).sum()) for k in y if y[k].is_floating_point()); return math.sqrt(n / d)
            sd['end_state_relative_l2_vs_E0070'] = {'raw': rel(tend['raw'], e70end['raw']), 'ema': rel(tend['ema'], e70end['ema'])}
            f70 = jload(B.ARCHIVE / f'E0070/attempt-01/{s}/fit/free_f1_curve.json'); ft = jload(fd / 'free_f1_curve.json'); mp = dict(zip(f70['looks'], zip(f70['raw_mean_dev_free_f1'], f70['ema_mean_dev_free_f1'])))
            dd = [(l, r_ - mp[l][0], e_ - mp[l][1]) for l, r_, e_ in zip(ft['looks'], ft['raw'], ft['ema']) if l in mp]
            sd['free_f1_curve_vs_E0070_at_E0055_cutoff'] = {'points': len(dd), 'raw_mean_diff': float(np.mean([x[1] for x in dd])), 'ema_mean_diff': float(np.mean([x[2] for x in dd])), 'ema_max_abs_diff': float(np.max([abs(x[2]) for x in dd]))} if dd else {'points': 0}
        summ['seeds'][str(s)] = sd; del C; gc.collect()
    # ---- contrasts (descriptive, graph-paired)
    con = {}
    if all(G[('ema', s)] is not None for s in SEEDS):
        Tsel = {s: G[('ema', s)][col(summ['seeds'][str(s)]['selection']['ema']['cutoff'])] for s in SEEDS}
        con['T_ema_minus_E0070_ema_own_looks_and_cutoffs'] = paired(Tsel, {s: arch70[s][col(CUT[('E0070', 'ema')][s])] for s in SEEDS})
        con['T_ema_minus_E0070_ema_at_E0070_cutoffs'] = paired({s: G[('ema', s)][col(CUT[('E0070', 'ema')][s])] for s in SEEDS}, {s: arch70[s][col(CUT[('E0070', 'ema')][s])] for s in SEEDS})
        con['T_ema_minus_E0066_ema_archived'] = paired(Tsel, {s: ctl66a[s][col(CUT[('E0066', 'ema')][s])] for s in SEEDS})
        if all(ctl66h[s] is not None for s in SEEDS): con['T_ema_minus_E0066_ema_host'] = paired(Tsel, {s: ctl66h[s][col(CUT[('E0066', 'ema')][s])] for s in SEEDS})
        if all(G[('raw', s)] is not None for s in SEEDS):
            con['T_ema_minus_own_raw'] = paired(Tsel, {s: G[('raw', s)][col(summ['seeds'][str(s)]['selection']['raw']['cutoff'])] for s in SEEDS})
    summ['contrasts'] = con; summ['sarm'] = sarm and {k: sarm[k] for k in sarm if k != 'states'}
    tm = {s: jload(base / str(s) / 'fit/timing.json') for s in SEEDS}
    per = max(tm[s]['seconds_per_update'] for s in SEEDS)
    summ['speed_and_projections'] = {'fit_seconds_by_seed': {str(s): tm[s]['fit_seconds_wall'] for s in SEEDS}, 'seconds_per_update_parallel_max': per, 'peak_rss_mib_by_seed': {str(s): tm[s]['peak_rss_mib'] for s in SEEDS},
                                     'E0072_69120_x1.2': 1.2 * per * 69120, 'segment_276480_x1.2': 1.2 * per * 276480, 'deadline_seconds': DEADLINE, 'segment_276480_fits': 1.2 * per * 276480 <= DEADLINE,
                                     'arm64_reference': 'E0070: 276,480 updates in 15,932 s (both seeds, parallel) = 0.0576 s/update'}
    summ['all_checks_passed'] = True
    jdump((od / 'summary.json') if a.score_out else (base / 'summary.json'), summ); print('score done', json.dumps(con)[:1500], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=('sarm', 'preflight', 'fit', 'score')); ap.add_argument('--seed', type=int); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--score-out', default=None); a = ap.parse_args()
    {'sarm': stage_sarm, 'preflight': stage_preflight, 'fit': stage_fit, 'score': stage_score}[a.stage](a)
