"""E0078 stages (plan 83cb918a...): the uniform average of E0076's 30 archived EMA states at looks 5,412-5,760 (every 12th), scoring only, no training. Usage:
  e0078.py --stage provenance                    storage, source scan, launch snapshots, locked-input digests, manifest-digest check, the 60 dense input files against E0076's manifest and dense-archive index
  e0078.py --stage preflight [--smoke]           gates: closure/input, cache-prefix, inputs (60 files), distinct trainable / equal frozen tensors, averaging identity (n=1, n=2), order and arithmetic, control replay (E0073),
                                                 matched-reference replay (E0076), E0077 sealed grids, development-NLL consistency with E0076's curve; time and memory projection (full run only)
  e0078.py --stage score --seed S [--smoke]      average the 30 states (smoke: looks 5,748 and 5,760), save, score the 64 x 99 grid, calibrate the cutoff, replays, callback/target/shuffle/cover checks, ablations, diagnostics, NLL, distances
  e0078.py --stage analyse [--smoke]             primary and every descriptive contrast, the decision flag, threshold diagnostics, fragility, summary.json
--smoke writes under OUT/smoke-test (non-evidential) with the two-state average (looks 5,748 and 5,760). Derived from E0077's committed e0077.py (60d74c53...). Threads: torch.set_num_threads(1) per process (E0078_THREADS hook)."""
import argparse, copy, gc, json, math, os, re, subprocess, sys, time, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0078_base as B
import analysis_extra as AX
import numpy as np

SEEDS = (7, 17)
E76_FIRST_LOOK = 4321; E76_NLOOK = 1440   # E0076's EMA validation curve holds looks 4,321-5,760 (1,440 entries)
LOOKS_FULL = [5412 + 12 * k for k in range(30)]; LOOKS_SMOKE = [5748, 5760]
ARM_LABEL = 'ema_tail_average_5412_5760'
AVG_EPOCH = 5760
DEADLINE = 258600
MARGIN = 0.005

MANIFEST = {'E0065': '7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b', 'E0066': '019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f',
            'E0070': '1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2', 'E0071': '73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426',
            'E0073': 'f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7', 'E0075': '27fc53d19aa61ea867fa6a8fc2e24de090d7212c176d735daa67060d9a61b435', 'E0076': '326747d574481f7ea9d981e92ffc490cb716f29357d8cfdde27b3d27e7a28e4b',
            'E0077': 'c07d6cf009e6ad2f5fbad143fc67c2f18e0841fec4d5f6d0e5f1e5512ee31751', 'data/train-extra-03': '0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725'}
H1_MANIFEST = '1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810'
ATTEMPT = {'E0073': 'attempt-02'}   # every other record's sealed attempt is attempt-01
E76_INDEX_SHA = {7: '4bff3c03b97c7dcd5a5558c8fb6f9ceb4845af59ed559487e0f52bdf9246d01c', 17: '2ad8d051b749f92fce82025cd0a52e6fd67be9374730fe472e6567efc18c5cc6'}
E76_CURVE_SHA = {7: '3c69374636bf58498a1dd03c3e308b87fd090574903002b02625fea9e84b483b', 17: '12987753ad633bbae1a84eef37ac8a44770a86f50891ae8bc31033400dd0693b'}
# E0073 control (locked, plan): checkpoint (E0073's fit/segment_best_{ema,raw}.pt), look, cutoff, exact F1 and sealed host-grid digest
CONTROL = {('ema', 7): dict(ck='49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323', look=4312, cut=0.62, f1=0.9615831710398197, grid='393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f'),
           ('ema', 17): dict(ck='1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7', look=4288, cut=0.60, f1=0.9624798679724336, grid='95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c'),
           ('raw', 7): dict(ck='461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918', look=4208, cut=0.57, f1=0.9602280724793673, grid='21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3'),
           ('raw', 17): dict(ck='871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5', look=4124, cut=0.54, f1=0.9618641920387745, grid='7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b')}
CONTROL_MEAN_EMA = 0.9620315   # plan: asserted only within 1e-7 (the exact per-seed values are asserted exactly)
# E0076 matched reference (sealed, same host; plan): checkpoint (E0076's fit/segment_best_{ema,raw}.pt), look, cutoff, exact F1, sealed host-grid digest
E76_REF = {('ema', 7): dict(ck='ed638bc12d6d3b398048e9438f7d3e85fc529cac7d272c5bb333d4a04fc42a35', look=5649, cut=0.65, f1=0.962911662645638, grid='cc17927d898a9367fb9b946e046c9329adb8d80dfc3db5445e843f342da8428f'),
           ('ema', 17): dict(ck='f7b0f0fd44e583207d880a25268141dd867f202e88a464296e0739323b53097b', look=5724, cut=0.56, f1=0.9633249910548329, grid='ac589a066f592074115acc5e1214a7b470e0420a065e99c9a47203777eb11e25'),
           ('raw', 7): dict(ck='2bad15338885b692b4125cdd6443982390ebb9ccf18b487710666089c28303f7', look=5480, cut=0.53, f1=0.9630569061264396, grid='c31ba9ce0ec884066d320436c98dd0869154200eea201cfed87d20ae5b9ba62f'),
           ('raw', 17): dict(ck='e8a8aa61471a6bf40d4543f34bf7e24908b57d81b1bb9b1e8850834a6d7e1d1c', look=5710, cut=0.55, f1=0.962668870575726, grid='175e6705737dd39bc1d7ff1b748a952914af9a623b061c5cd2f921b8bcc2574a')}
E76_MEAN_EMA = 0.9631183   # plan; rounded (asserted within 1e-7)
# E0077 EMA (descriptive comparator, sealed attempt-01 grids; plan): seed 7 look 5,747 cutoff 0.51, seed 17 look 5,711 cutoff 0.55 (the exact F1 and checkpoint digests are read from E0077's sealed summary and asserted equal to the grid)
E77_REF = {7: dict(look=5747, cut=0.51), 17: dict(look=5711, cut=0.55)}
BOOT_SEED = 20261202; SPLIT_SEED = 20261204


def col(c): return int(round(c * 100)) - 1


def boot(d):
    rng = np.random.default_rng(BOOT_SEED); b = np.array([d[rng.integers(0, 64, 64)].mean() for _ in range(10000)])
    lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
    return {'mean': float(d.mean()), 'ci95': [lo, hi], 'se': float(b.std()), 'resolved': bool(lo > 0 or hi < 0)}


def paired(a, b):
    """a, b: {seed: per-graph F1 vector (64)}. Graph-paired seed-mean difference with bootstrap (default_rng(20261202), 10,000 resamples)."""
    d = sum(a[s] - b[s] for s in SEEDS) / len(SEEDS); r = boot(d)
    r['by_seed'] = {str(s): float((a[s] - b[s]).mean()) for s in SEEDS}; r['both_seeds_positive'] = all((a[s] - b[s]).mean() > 0 for s in SEEDS)
    r['called'] = 'resolved' if r['resolved'] else 'unresolved'
    r['per_graph_median_delta'] = float(np.median(d)); r['per_seed_per_graph_median_delta'] = {str(s): float(np.median(a[s] - b[s])) for s in SEEDS}
    r['graphs_favouring_first_graph_paired'] = int((d > 0).sum()); r['graphs_favouring_second_graph_paired'] = int((d < 0).sum()); r['graphs_tied_graph_paired'] = int((d == 0).sum())
    r['per_seed_graphs_favouring_first'] = {str(s): int((a[s] > b[s]).sum()) for s in SEEDS}; r['per_seed_graphs_favouring_second'] = {str(s): int((a[s] < b[s]).sum()) for s in SEEDS}
    return r


def jdump(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, sort_keys=True, allow_nan=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x)) + '\n')


def jload(p): return json.loads(Path(p).read_text())


def rec_path(rec, rel): return B.ARCHIVE / rec / ATTEMPT.get(rec, 'attempt-01') / rel


def looks_of(smoke): return LOOKS_SMOKE if smoke else LOOKS_FULL


def ctx(smoke, label):
    base = B.smoke_dir() if smoke else B.OUT; base.mkdir(parents=True, exist_ok=True)
    if smoke: os.environ['E0071_SMOKE'] = '1'   # inherited runner smoke flag (marks written gate files non-evidential)
    B.check_inputs(); R = B.load_runner(base, label); S = R.setup(B.runner_args(base, label))
    import torch
    if os.environ.get('E0078_THREADS'): torch.set_num_threads(int(os.environ['E0078_THREADS']))
    return base, R, S


def verify_manifest_file(rec, path):
    """Check a file against its record's sealed manifest (manifest digest asserted)."""
    root = B.ARCHIVE / rec / ATTEMPT.get(rec, 'attempt-01'); mp = root / 'artifact-manifest.json'; assert B.sha(mp) == MANIFEST[rec], rec
    m = jload(mp); rel = Path(path).relative_to(root).as_posix(); row = [x for x in m['artifacts'] if x['path'] == rel]
    assert len(row) == 1, (rec, rel); d = B.sha(path); assert d == row[0]['sha256'] and Path(path).stat().st_size == row[0]['size_bytes'], (rec, rel)
    return d


def load_grid99(p):
    """Grids are stored either (99, 64) or graphs x thresholds (64, 99); orient by shape to the internal (99, 64) layout."""
    g = np.load(p); assert g.shape in ((99, 64), (64, 99)), g.shape
    return g if g.shape == (99, 64) else g.T


def residual_grid(R, S, model):
    import torch
    with torch.no_grad(): res = model.residual(S.encode(model, S.dev))
    t = time.perf_counter(); g = R.grid_seq(S, model, res, S.target); return g, time.perf_counter() - t


def load_state_model(C, path):
    import torch
    ld = torch.load(path, weights_only=True, map_location='cpu'); m = C.createB().eval(); m.load_state_dict(ld['model'], strict=True); return m, ld


def teq(x, y):
    import torch
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) and x[k].dtype == y[k].dtype for k in x)


# ============================================================ the averaged state
def e76_index(s):
    """E0076's dense-archive index, verified against E0076's manifest and the plan digest; rows keyed (arm, look)."""
    p = rec_path('E0076', f'{s}/fit/dense_archive_index.json'); d = verify_manifest_file('E0076', p); assert d == E76_INDEX_SHA[s], ('dense index digest', s, d)
    j = jload(p); assert j['dense_every_looks'] == 12 and j['smoke'] is False
    return {(r['arm'], r['look']): r for r in j['files']}, d


def e76_curve(s):
    """E0076's sealed fit/ema_validation_curve.json (looks 4,321-5,760), verified against its manifest and the plan digest."""
    p = rec_path('E0076', f'{s}/fit/ema_validation_curve.json'); d = verify_manifest_file('E0076', p); assert d == E76_CURVE_SHA[s], ('E0076 curve digest', s, d)
    cv = jload(p); assert cv['first_look'] == E76_FIRST_LOOK and len(cv['validation_nll_by_look']) == E76_NLOOK, (cv['first_look'], len(cv['validation_nll_by_look']))
    return cv, d


def load_dense_states(s, looks):
    """The EMA dense files of E0076 for the given looks, in look order. Each must match E0076's manifest entry AND its dense-archive-index entry (SHA-256 and size); epoch == look and arm == 'ema'."""
    import torch
    idx, idx_digest = e76_index(s); states = []; rows = []; read = []
    for L in looks:
        p = rec_path('E0076', f'{s}/fit/dense_states/ema_look_{L}.pt'); d = verify_manifest_file('E0076', p); r = idx[('ema', L)]
        ok_index = bool(r['sha256'] == d and r['size_bytes'] == p.stat().st_size and r['file'] == f'{s}/fit/dense_states/ema_look_{L}.pt' and r['look'] == L and r['arm'] == 'ema')
        ld = torch.load(p, weights_only=True, map_location='cpu'); ok_ld = bool(ld['epoch'] == L and ld['arm'] == 'ema' and set(ld) == {'model', 'epoch', 'arm'})
        assert ok_index and ok_ld, ('dense file does not match the index or its own epoch/arm', s, L, ok_index, ok_ld)
        states.append(ld['model']); read.append(int(ld['epoch']))
        rows.append({'look': L, 'file': p.relative_to(B.ARCHIVE).as_posix(), 'sha256': d, 'size_bytes': p.stat().st_size, 'in_E0076_manifest': True, 'matches_dense_archive_index': ok_index, 'epoch_equals_look_and_arm_ema': ok_ld})
    return states, rows, read, idx_digest


def average_states(states, names):
    """The declared procedure. For each trainable tensor in `names`: convert each float32 tensor to float64, sum in look order, divide by the count, cast to float32 (round to nearest).
    Every other tensor (the frozen ones) is copied from the last state of the list (the look-5,760 state). Returns a new state dict (keys in the order of the last state)."""
    import torch
    n = len(states); out = {}
    for k, v in states[-1].items():
        if k in names:
            acc = states[0][k].to(torch.float64).clone()
            for st in states[1:]: acc = acc + st[k].to(torch.float64)
            r = (acc / n).to(torch.float32); assert r.dtype == torch.float32 and states[0][k].dtype == torch.float32; out[k] = r
        else: out[k] = v.detach().clone()
    return out


def rel_l2(x, y, only=None):
    """sqrt(sum ||x-y||^2 / sum ||y||^2) over the floating-point tensors of y (restricted to `only` if given); float64."""
    ks = [k for k in y if y[k].is_floating_point() and (only is None or k in only)]
    n = sum(float(((x[k].double() - y[k].double()) ** 2).sum()) for k in ks); d = sum(float((y[k].double() ** 2).sum()) for k in ks); return math.sqrt(n / d)


def input_gates(R, S, C, states, looks, read, avg, smoke):
    """Gates on the inputs and the averaged state (every boolean is a gating key)."""
    import torch
    names = set(C.names); keys = list(C.createB().state_dict().keys()); frozen = [k for k in keys if k not in names]
    g = {'looks_read_in_order_equal_expected': read == looks and looks == (LOOKS_SMOKE if smoke else [5412 + 12 * k for k in range(30)]) and len(looks) == (2 if smoke else 30),
         'looks_are_5412_plus_12k_k_0_to_29' if not smoke else 'smoke_looks_are_5748_and_5760': (looks == [5412 + 12 * k for k in range(30)]) if not smoke else (looks == [5748, 5760]),
         'every_state_has_exactly_the_40_model_keys': all(set(st) == set(keys) for st in states) and len(keys) == 40,
         'exactly_31_trainable_tensors': len(names) == 31 and len(C.names) == 31 and all(n in keys for n in names), 'exactly_9_frozen_tensors': len(frozen) == 9,
         'frozen_names_are_latent_and_eight_base_decoder_tensors': sum(k == 'latent' for k in frozen) == 1 and sum(k.startswith(('base.node_updater.gru.', 'base.parent_logit_mlp.')) for k in frozen) == 8,
         'all_input_tensors_float32': all(st[k].dtype == torch.float32 for st in states for k in keys),
         'trainable_tensors_differ_across_the_states': all(any(not torch.equal(states[0][n], st[n]) for st in states[1:]) for n in C.names),
         'frozen_tensors_bitwise_equal_in_all_states': all(torch.equal(st[k], states[-1][k]) for st in states for k in frozen),
         'all_input_values_finite': all(bool(torch.isfinite(st[k]).all()) for st in states for k in keys),
         'averaged_state_has_the_40_keys_float32': set(avg) == set(keys) and all(avg[k].dtype == torch.float32 for k in keys),
         'averaged_frozen_tensors_bitwise_equal_the_look_5760_state': all(torch.equal(avg[k], states[-1][k]) for k in frozen),
         'averaged_state_all_values_finite': all(bool(torch.isfinite(avg[k]).all()) for k in keys)}
    try: C.frozen_equal(avg, 'E0078_tail_average'); g['averaged_frozen_tensors_equal_E0019_start_values'] = True
    except AssertionError: g['averaged_frozen_tensors_equal_E0019_start_values'] = False
    try: C.frozen_equal(states[-1], 'E0076_look_5760'); g['look_5760_input_frozen_tensors_equal_E0019_start_values'] = True
    except AssertionError: g['look_5760_input_frozen_tensors_equal_E0019_start_values'] = False
    g['passed'] = bool(all(v for v in g.values() if isinstance(v, bool))); g['gating_keys'] = [k for k, v in g.items() if isinstance(v, bool)]
    return g


def identity_gate(states, names):
    """Averaging identity: the declared procedure applied to the single look-5,760 state (n = 1) and to two copies of it (n = 2) reproduces it bitwise on all 40 tensors."""
    last = states[-1]; a1 = average_states([last], set(names)); a2 = average_states([last, last], set(names)); a3 = average_states([last, last, last], set(names))
    g = {'n1_reproduces_look_5760_state_bitwise_all_40_tensors': teq(a1, last) and len(a1) == 40, 'n2_reproduces_look_5760_state_bitwise_all_40_tensors': teq(a2, last) and len(a2) == 40}
    g['passed'] = all(g.values()); g['notes'] = {'n3_two_hundred_percent_check_recorded_not_gating': teq(a3, last)}; return g


# ============================================================ replays
def control_replay(R, S, C, s):
    """Score E0073's EMA and raw selected checkpoints (sealed in E0073's fit/segment_best_*.pt) at their locked cutoffs on this host; the 99-threshold grids must equal E0073's sealed grids bitwise (digests from the plan)."""
    out = {}; grids = {}
    for k in ('ema', 'raw'):
        c = CONTROL[(k, s)]; ck = rec_path('E0073', f'{s}/fit/segment_best_{k}.pt'); ckd = verify_manifest_file('E0073', ck)
        m, ld = load_state_model(C, ck); g, sec = residual_grid(R, S, m); hp = rec_path('E0073', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'); hd = verify_manifest_file('E0073', hp); hg = load_grid99(hp); f1 = float(g[col(c['cut'])].mean())
        out[k] = {'checkpoint_sha256': ckd, 'checkpoint_equals_plan': ckd == c['ck'], 'checkpoint_look': ld['epoch'], 'look_equals_plan': ld['epoch'] == c['look'], 'cutoff': c['cut'], 'sealed_grid_file_sha256': hd, 'sealed_grid_digest_equals_plan': hd == c['grid'],
                  'grid_bitwise_equal_E0073_sealed_grid': bool(np.array_equal(g, hg)), 'differing_cells': int((g != hg).sum()), 'f1': f1, 'f1_equals_locked_exactly': f1 == c['f1'], 'locked_f1': c['f1'], 'grid_seconds': sec}
        grids[k] = g
    out['passed'] = all(out[k][x] for k in ('ema', 'raw') for x in ('checkpoint_equals_plan', 'look_equals_plan', 'sealed_grid_digest_equals_plan', 'grid_bitwise_equal_E0073_sealed_grid', 'f1_equals_locked_exactly'))
    return out, grids


def matched_reference_replay(R, S, C, s):
    """Score E0076's EMA and raw selected checkpoints (sealed in E0076's fit/segment_best_*.pt) at their cutoffs on this host; the 99-threshold grids must equal E0076's sealed grids bitwise (digests from the plan)."""
    out = {}; grids = {}
    for k in ('ema', 'raw'):
        c = E76_REF[(k, s)]; ck = rec_path('E0076', f'{s}/fit/segment_best_{k}.pt'); ckd = verify_manifest_file('E0076', ck)
        m, ld = load_state_model(C, ck); g, sec = residual_grid(R, S, m); hp = rec_path('E0076', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'); hd = verify_manifest_file('E0076', hp); hg = load_grid99(hp); f1 = float(g[col(c['cut'])].mean())
        out[k] = {'checkpoint_sha256': ckd, 'checkpoint_equals_plan': ckd == c['ck'], 'checkpoint_look': ld['epoch'], 'look_equals_plan': ld['epoch'] == c['look'], 'cutoff': c['cut'], 'sealed_grid_file_sha256': hd, 'sealed_grid_digest_equals_plan': hd == c['grid'],
                  'grid_bitwise_equal_E0076_sealed_grid': bool(np.array_equal(g, hg)), 'differing_cells': int((g != hg).sum()), 'f1': f1, 'f1_equals_plan_exactly': f1 == c['f1'], 'plan_f1': c['f1'], 'grid_seconds': sec}
        grids[k] = g
    out['passed'] = all(out[k][x] for k in ('ema', 'raw') for x in ('checkpoint_equals_plan', 'look_equals_plan', 'sealed_grid_digest_equals_plan', 'grid_bitwise_equal_E0076_sealed_grid', 'f1_equals_plan_exactly'))
    return out, grids


def e77_reference(s):
    """E0077's sealed EMA grid (own-segment earliest EMA minimum), its selection and exact F1 from E0077's sealed summary; every file verified against E0077's manifest (digest c07d6cf0...). Never rescored."""
    sp = rec_path('E0077', 'summary.json'); verify_manifest_file('E0077', sp); sm = jload(sp); sel = sm['selection_table'][str(s)]['ema_own_segment_minimum']; r = E77_REF[s]
    gp = rec_path('E0077', f'{s}/ema/grid_f1_per_graph_99_thresholds.npy'); gd = verify_manifest_file('E0077', gp); g = load_grid99(gp); f1 = float(np.array(g[col(r['cut'])], dtype=np.float64).mean())
    thr = sm['seeds'][str(s)]['arms']['ema']['threshold']; ckp = rec_path('E0077', f'{s}/fit/segment_best_ema.pt'); ckd = verify_manifest_file('E0077', ckp)
    out = {'grid_file_sha256': gd, 'look': sel['look'], 'cutoff': sel['cutoff'], 'summary_threshold': thr, 'plan_look': r['look'], 'plan_cutoff': r['cut'], 'f1_from_sealed_grid_at_cutoff': f1, 'f1_in_sealed_summary': sel['f1'], 'checkpoint_sha256_in_summary': sel['checkpoint_sha256'], 'checkpoint_file_sha256': ckd,
           'look_and_cutoff_equal_plan': bool(sel['look'] == r['look'] and sel['cutoff'] == r['cut'] == thr), 'f1_equals_sealed_summary_exactly': f1 == sel['f1'], 'checkpoint_digest_equals_summary': ckd == sel['checkpoint_sha256'], 'grid_shape_99x64_after_orientation': tuple(g.shape) == (99, 64)}
    out['passed'] = bool(all(v for v in out.values() if isinstance(v, bool))); return out, g


def nll_check(C, s, states, looks):
    """Development NLL of E0076's archived EMA states as the curve computes it: C.validation on a model holding the EMA state (the curve swaps the EMA tensors in and calls the same function).
    Gate: bitwise equal to E0076's sealed curve entry at that look, at every averaged look."""
    cv, _ = e76_curve(s); curve = cv['validation_nll_by_look']; out = {'looks': {}}; ok = True
    for L, st in zip(looks, states):
        m = C.createB().eval(); m.load_state_dict(st, strict=True); v = float(C.validation(m).mean().item()); c = curve[L - E76_FIRST_LOOK]
        out['looks'][str(L)] = {'nll_recomputed': v, 'curve_entry': c, 'equal_bitwise': v == c, 'difference': v - c}; ok &= (v == c)
    out['all_looks_equal_bitwise'] = bool(ok); out['passed'] = bool(ok); return out


# ============================================================ provenance
LOCKED_PLAN_ROW = re.compile(r'^\s*\| `([^`]+)` \| `([0-9a-f]{64})`[^|]*\|\s*$', re.M)


def stage_provenance(a):
    B.OUT.mkdir(parents=True, exist_ok=True); rec = {'started_utc': B.utc()}
    if (B.OUT / 'provenance.json').exists(): os.rename(B.OUT / 'provenance.json', B.OUT / f'provenance-superseded-{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}.json')   # nothing is deleted: an earlier provenance record is renamed
    git = lambda *x: subprocess.run(['git', *x], cwd=B.REPO, capture_output=True, text=True).stdout.strip()
    head = git('rev-parse', 'HEAD'); rec['git'] = {'branch': git('rev-parse', '--abbrev-ref', 'HEAD'), 'head': head, 'launch_commit': B.LAUNCH_COMMIT, 'launch_commit_exists': git('cat-file', '-t', B.LAUNCH_COMMIT) == 'commit',
                                                 'launch_commit_is_ancestor_of_head': subprocess.run(['git', 'merge-base', '--is-ancestor', B.LAUNCH_COMMIT, head], cwd=B.REPO).returncode == 0,
                                                 'files_changed_between_launch_and_head': git('diff', '--name-only', B.LAUNCH_COMMIT, head).splitlines(), 'status_short': git('status', '--short').splitlines(),
                                                 'e0077_commit_380c45c_exists': git('cat-file', '-t', '380c45c') == 'commit'}
    assert B.sha(B.PLAN) == B.PLAN_SHA; rec['plan_sha256'] = B.PLAN_SHA
    rec['e71_sources'] = B.check_inputs(); rec['e77_base_sources_digests_equal_plan'] = True; rec['h0001_sources_prefix_match'] = True
    rec['sources'] = {f: B.sha(B.HERE / f) for f in B.SOURCES if (B.HERE / f).exists()}; rec['source_snapshot_dir'] = None
    scan = {}; pats = {'stale_E0077_labels': r'E0077|e0077|E77_', 'stale_E0076_labels': r'E0076|e0076', 'stale_E0075_labels': r'E0075|e0075', 'stale_E0073_labels': r'E0073|e0073', 'tempfile_or_system_tmp': r'tempfile|gettempdir|/tmp/|/private/tmp',
                       'unlink_remove_rmtree': r'\.unlink\(|os\.remove\(|shutil\.rmtree|rmtree\(|\.rmdir\(', 'training_calls_or_optimizer_construction': r'run_fit|fit_pool|adam_factory|torch\.optim|optimizer|\.backward\(|\.step\(',
                       'rate_or_schedule': r"\['lr'\]\s*=|LR_NEW|LR_SCHED|lr_at\b|schedule"}
    for f in B.SOURCES:
        p = B.HERE / f
        if not p.exists(): continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for k, rx in pats.items():
                if re.search(rx, line): scan.setdefault(f, {}).setdefault(k, []).append((i, line.strip()[:200]))
    rec['source_scan_raw_hits'] = scan
    rec['source_scan_note'] = 'raw regex hits for the plan step-1 items; each is classified in source_scan_review (written by the worker after reading the hits)'
    rec['source_scan_review'] = SOURCE_SCAN_REVIEW
    import hashlib as _hl, shutil
    combo = _hl.sha256(''.join(B.sha(B.HERE / f) for f in B.SOURCES if (B.HERE / f).exists()).encode()).hexdigest()[:12]
    lr = B.OUT / 'launch-records' / f'sources-{combo}'; lr.mkdir(parents=True, exist_ok=True)
    for f in B.SOURCES + ('plan.md',):
        s_ = B.PLAN if f == 'plan.md' else B.HERE / f
        if not s_.exists(): continue
        t = lr / f
        if not t.exists(): shutil.copyfile(s_, t)
        assert B.sha(t) == B.sha(s_), f
    (B.OUT / f'launch-source-digests-{combo}.txt').write_text(''.join(f'{B.sha(B.PLAN if f == "plan.md" else B.HERE / f)}  experiments/autoencoder-program/experiments/E0078/{f}\n' for f in B.SOURCES + ('plan.md',)))
    import importlib.metadata as md
    env = {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(), 'executable': str(B.PY), 'packages': {n: md.version(n) for n in ('torch', 'numpy', 'torch_geometric', 'scipy', 'psutil')}, 'threads_env': {k: os.environ.get(k) for k in ('E0078_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
           'command_lines': {'provenance': 'e0078.py --stage provenance', 'smoke_preflight': 'e0078.py --stage preflight --smoke', 'smoke_pipeline': 'pipeline.py --smoke', 'preflight': 'e0078.py --stage preflight', 'pipeline': 'nohup pipeline.py (detached)'}}
    rec['source_snapshot_dir'] = str(lr); jdump(B.OUT / 'launch-records/environment.json', env)
    inputs = {}
    for m in LOCKED_PLAN_ROW.finditer(B.PLAN.read_text()):
        if '/' not in m.group(1): continue   # source-digest rows (bare file names) are verified by B.check_inputs
        pth = B.ARCHIVE / m.group(1); inputs[m.group(1)] = {'expected': m.group(2), 'actual': B.sha(pth) if pth.exists() else None}; inputs[m.group(1)]['equal'] = inputs[m.group(1)]['actual'] == m.group(2)
    rec['locked_inputs_plan_table'] = inputs
    used = {'E0073_checkpoints_and_grids': {}, 'E0076_files': {}, 'E0077_files': {}, 'E0076_dense_state_files': {}}
    for s in SEEDS:
        for k in ('ema', 'raw'):
            c = CONTROL[(k, s)]
            d = verify_manifest_file('E0073', rec_path('E0073', f'{s}/fit/segment_best_{k}.pt')); g = verify_manifest_file('E0073', rec_path('E0073', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'))
            used['E0073_checkpoints_and_grids'][f'{k}_{s}'] = {'checkpoint_digest': d, 'checkpoint_equals_plan': d == c['ck'], 'grid_digest': g, 'grid_equals_plan': g == c['grid']}
            r76 = E76_REF[(k, s)]; ck76 = verify_manifest_file('E0076', rec_path('E0076', f'{s}/fit/segment_best_{k}.pt')); gr76 = verify_manifest_file('E0076', rec_path('E0076', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'))
            used['E0076_files'][f'{k}_{s}'] = {'checkpoint_digest': ck76, 'checkpoint_equals_plan': ck76 == r76['ck'], 'grid_digest': gr76, 'grid_equals_plan': gr76 == r76['grid']}
        used['E0076_files'][f'{s}/fit/ema_validation_curve.json'] = {'digest': e76_curve(s)[1], 'equals_plan': True}; used['E0076_files'][f'{s}/fit/dense_archive_index.json'] = {'digest': e76_index(s)[1], 'equals_plan': True}
        _, rows, read, _ = load_dense_states(s, LOOKS_FULL); used['E0076_dense_state_files'][str(s)] = {'count': len(rows), 'looks_read': read, 'all_match_manifest_and_index_and_epoch_and_arm': True, 'rows': rows}
        er, _g = e77_reference(s); used['E0077_files'][str(s)] = er
    rec['manifest_entries_used'] = used
    out = B.OUT / 'manifest-digest-check.json'
    if not out.exists(): subprocess.run([str(B.PY), '-B', str(B.E71 / 'check_digests.py'), str(out)], cwd=B.REPO, check=True, capture_output=True)
    mdc = jload(out); rec['manifest_digest_check'] = {k: mdc[k] for k in mdc if k != 'rows'}; rec['manifest_digest_check_rows'] = len(mdc['rows'])
    verify_manifest_file('E0077', rec_path('E0077', 'manifest-digest-check.json')); prev = jload(rec_path('E0077', 'manifest-digest-check.json'))
    rec['manifest_digest_check_rows_equal_E0077_record'] = [(r['name'], r['constant']) for r in prev['rows']] == [(r['name'], r['constant']) for r in mdc['rows']] and len(prev['rows']) == 32 and prev['all_have_recorded_digest'] is True
    consts = set(re.findall(r"\b(E\d\d_MANIFEST)\s*=", (B.HERE / 'run_experiment.py').read_text())); names = {r['name'] for r in mdc['rows']}
    rec['runner_manifest_constants_without_recorded_digest_row'] = sorted(c for c in consts if c not in names and not any(n.startswith(c + '[') for n in names))
    plan_txt = B.PLAN.read_text(); rec['stage_script_manifests_recorded_in_plan'] = {k: (v in plan_txt) for k, v in {**{k: v for k, v in MANIFEST.items()}, 'H0001': H1_MANIFEST, 'E0066': '019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f'}.items()}
    st = os.statvfs(B.OUT); probe = B.OUT / 'write-test-ok'
    if not probe.exists(): probe.write_text('E0078 write probe ' + B.utc() + '\n')
    rec['storage'] = {'distinct_device_from_root': os.stat(B.OUT).st_dev != os.stat('/').st_dev, 'free_gib': st.f_bavail * st.f_frsize / 2 ** 30, 'write_probe_file_kept': probe.exists(), 'archive_root_mounted': str(B.ARCHIVE).startswith('/Volumes/Causal Set Silo/') and os.path.ismount('/Volumes/Causal Set Silo')}
    ok = (rec['git']['launch_commit_exists'] and rec['git']['launch_commit_is_ancestor_of_head'] and all(v['equal'] for v in inputs.values()) and len(inputs) == 14
          and all(v['checkpoint_equals_plan'] and v['grid_equals_plan'] for v in used['E0073_checkpoints_and_grids'].values())
          and all(v['checkpoint_equals_plan'] and v['grid_equals_plan'] for k_, v in used['E0076_files'].items() if 'checkpoint_equals_plan' in v) and all(v['equals_plan'] for v in used['E0076_files'].values() if v.get('equals_plan') is not None)
          and all(v['passed'] for v in used['E0077_files'].values()) and all(v['count'] == 30 for v in used['E0076_dense_state_files'].values())
          and mdc['all_file_digests_equal_constants'] and mdc['all_have_recorded_digest'] and rec['manifest_digest_check_rows_equal_E0077_record'] and not rec['runner_manifest_constants_without_recorded_digest_row'] and all(rec['stage_script_manifests_recorded_in_plan'].values())
          and rec['storage']['distinct_device_from_root'] and rec['storage']['free_gib'] >= 1 and rec['storage']['write_probe_file_kept'] and rec['storage']['archive_root_mounted'])
    rec['passed'] = bool(ok); rec['finished_utc'] = B.utc(); jdump(B.OUT / 'provenance.json', rec); print('provenance passed', ok, 'locked inputs', len(inputs))
    if not ok: raise SystemExit('PROVENANCE FAILED')


SOURCE_SCAN_REVIEW = {
    'stale_E0077_labels': 'all hits are intended: E0077 is the lineage base of the copied sources (digests asserted in e0078_base.py and build_runner.py) and a descriptive comparator (its sealed manifest c07d6cf0..., EMA grids, selection table); the only E0077 text of the runner is its docstring naming E0077 as the lineage base (build_runner.py relabels every other E0077 to E0078 and E77_ to E78_); no experiment_id, archive path, output label or summary key names E0077 as this record (OUT is E0078/attempt-01; EXPERIMENT_ID, summary and manifest say E0078)',
    'stale_E0076_labels': 'all hits are intended references: E0076 is the source of the averaged states (60 dense EMA files, dense-archive index, EMA curves), the matched reference (replayed selected checkpoints and sealed grids) and, in the inherited runner, the name of an unused full-pool-gate constant (REF_TRACE_E0076) and gate key; no experiment_id, archive path, output label or summary key names E0076 as this record',
    'stale_E0075_labels': 'all hits are in the inherited runner text and base-source comments (lineage); E0075 is a locked manifest only (the plan table and the 32-row digest check); its selections and grids are not used',
    'stale_E0073_labels': 'all hits are intended references: E0073 is the control (locked checkpoints and sealed grids, replayed) and the lineage base of the copied sources; no experiment_id, archive path, output label or summary key names E0073 as this record',
    'training_calls_or_optimizer_construction': 'the stage scripts e0078.py and pipeline.py (and analysis_extra.py, seal.py, verify_seal.py, e0078_base.py) contain no training call and no optimizer construction (their hits, if any, are this scan pattern, comments or the word "optimizer" in text). The inherited run_experiment.py still DEFINES fit_pool, run_fit, adam_factory and the old gate and main() code (a library of unused definitions, inherited from E0077 and relabelled by build_runner.py); no E0078 stage calls any of them, and no optimizer is constructed or stepped in any E0078 process',
    'rate_or_schedule': 'only in the inherited, unused fit path of run_experiment.py (LR_NEW is never set by E0078; no schedule hook exists); the stage scripts have no hit apart from this pattern and its review text',
    'tempfile_or_system_tmp': 'no tempfile or system temporary directory in any source (the hits are this scan pattern and its review text)',
    'unlink_remove_rmtree': 'no unlink, remove or rmtree in any source (hits are this scan pattern and its review text)'}


# ============================================================ preflight
def stage_preflight(a):
    import torch
    base, R, S = ctx(a.smoke, 'preflight'); pdir = base / 'preflight'; pdir.mkdir(exist_ok=False)
    prov = jload(B.OUT / 'provenance.json'); assert prov['passed'], 'provenance not passed'
    looks = looks_of(a.smoke); res = {'smoke_non_evidential': a.smoke, 'threads_per_process': torch.get_num_threads(), 'started_utc': B.utc(), 'looks': looks}
    cg = R.closure_input_gate(S); jdump(pdir / 'closure_input_gate.json', cg); assert cg['passed'], 'closure/input gate'; jdump(pdir / 'dual_checks.json', S.dual_checks); res['closure_input_gate'] = True
    peaks = []; build_seconds = {}
    for s in SEEDS:
        (pdir / str(s)).mkdir(exist_ok=True); t0 = time.time(); C = R.seed_ctx(S, s, True); ctx_s = time.time() - t0
        cp = R.cache_prefix_gate(S, C); jdump(pdir / str(s) / 'cache_prefix_gate.json', cp); assert cp['passed'], ('cache-prefix gate', s, cp)
        t0 = time.time(); states, rows, read, idx_digest = load_dense_states(s, looks); avg = average_states(states, set(C.names)); build_seconds[str(s)] = time.time() - t0
        ig = input_gates(R, S, C, states, looks, read, avg, a.smoke); idg = identity_gate(states, C.names)
        jdump(pdir / str(s) / 'averaging.json', {'input_gates': ig, 'identity_gate': idg, 'dense_index_sha256': idx_digest, 'files': rows, 'looks_read': read, 'average_state_hash_as_the_curve_computes_it': R.state_hash(avg), 'build_seconds_load_and_average': build_seconds[str(s)]})
        assert ig['passed'], ('input gates', s, {k: v for k, v in ig.items() if v is False}); assert idg['passed'], ('averaging identity', s, idg)
        nl = nll_check(C, s, states, looks); jdump(pdir / str(s) / 'nll_check.json', nl); assert nl['passed'], ('development NLL consistency with E0076 curve', s, nl)
        cr, _g = control_replay(R, S, C, s); jdump(pdir / str(s) / 'control_replay.json', cr); assert cr['passed'], ('control replay', s, cr)
        mr, _g = matched_reference_replay(R, S, C, s); jdump(pdir / str(s) / 'matched_reference_replay.json', mr); assert mr['passed'], ('matched-reference replay', s, mr)
        er, _g = e77_reference(s); jdump(pdir / str(s) / 'e0077_reference.json', er); assert er['passed'], ('E0077 sealed grid', s, er)
        res[str(s)] = {'seed_ctx_seconds': ctx_s, 'cache_prefix_gate': cp['passed'], 'input_gates': ig['passed'], 'identity_gate': idg['passed'], 'nll_consistency_gate': nl['passed'], 'control_replay': cr['passed'], 'matched_reference_replay': mr['passed'], 'e0077_reference': er['passed'],
                       'average_state_hash': R.state_hash(avg), 'build_seconds_load_and_average': build_seconds[str(s)]}
        peaks.append(B.peak_rss_mib()); del C, states, avg; gc.collect()
    res['peak_rss_mib_this_process_after_each_seed'] = peaks; res['peak_rss_mib_this_process'] = B.peak_rss_mib()
    keys = ('cache_prefix_gate', 'input_gates', 'identity_gate', 'nll_consistency_gate', 'control_replay', 'matched_reference_replay', 'e0077_reference')
    ok = bool(all(res[str(s)][k] is True for s in SEEDS for k in keys) and res['closure_input_gate'])
    if not a.smoke:
        sm = {}
        for s in SEEDS:
            p = B.smoke_dir() / str(s) / 'score_seed.json'
            if p.exists(): sm[str(s)] = jload(p)
        tl = B.smoke_dir() / 'pipeline-timeline.json'; tl = jload(tl) if tl.exists() else []
        child = [v['timing']['child_total_seconds'] for v in sm.values()]; an = [t['seconds'] for t in tl if t['step'] == 'analyse']
        proj = 1.2 * (max(child or [0.0]) + max(build_seconds.values()) + (an[0] if an else 0.0)); peaks_c = [v['peak_rss_mib_score_process'] for v in sm.values()]
        child_peak = max(peaks_c or [0.0]); proj_mem = 2 * child_peak / 1024 + 0.5
        res['time_projection'] = {'smoke_child_total_seconds_by_seed': {k: v['timing']['child_total_seconds'] for k, v in sm.items()}, 'full_load_and_average_seconds_by_seed': build_seconds, 'smoke_analyse_seconds': an, 'projection_x1.2_seconds': proj, 'deadline_seconds': DEADLINE, 'fits_within_deadline': proj <= DEADLINE,
                                  'note': 'projection = 1.2 x (slowest smoke score child + full 30-state load and average + smoke analyse); the smoke children score the same grids, replays, ablations and diagnostics as the full run'}
        res['memory_projection'] = {'smoke_score_child_peak_rss_mib_by_seed': {k: v['peak_rss_mib_score_process'] for k, v in sm.items()}, 'preflight_process_peak_rss_mib_with_caches': res['peak_rss_mib_this_process'], 'per_child_peak_used_mib': child_peak,
                                    'parallel_total_projection_gib_two_children_plus_0.5_pipeline': proj_mem, 'preflight_failure_above_gib': 48, 'cap_for_pipeline_gib': 56, 'fits_below_48_gib': proj_mem <= 48, 'E0077_score_child_peak_mib_reference': 6037.6}
        ok = bool(ok and sm and len(sm) == 2 and res['time_projection']['fits_within_deadline'] and res['memory_projection']['fits_below_48_gib'])
    res['passed'] = ok; res['finished_utc'] = B.utc(); jdump(pdir / 'preflight.json', res); print('preflight passed', res['passed'], json.dumps(res.get('time_projection', {}))[:600], json.dumps(res.get('memory_projection', {}))[:500], flush=True)
    if not res['passed']: raise SystemExit('PREFLIGHT FAILED')


# ============================================================ score (per seed)
def stage_score(a):
    import torch
    s = a.seed; assert s in SEEDS; T0 = time.time(); tm = {}
    base, R, S = ctx(a.smoke, f'score-{s}'); od = base / str(s); od.mkdir(parents=True, exist_ok=False); looks = looks_of(a.smoke); dev, target = S.dev, S.target
    pre = jload(base / 'preflight/preflight.json'); assert pre['passed'], 'preflight not passed'
    C = R.seed_ctx(S, s, False); summ = {'seed': s, 'smoke_non_evidential': a.smoke, 'looks': looks}
    fin = lambda v: all(math.isfinite(x) for x in v)
    # ---- the averaged state (declared procedure), gates, checkpoint
    t0 = time.time(); states, rows, read, idx_digest = load_dense_states(s, looks); avg = average_states(states, set(C.names)); tm['load_and_average_seconds'] = time.time() - t0
    ig = input_gates(R, S, C, states, looks, read, avg, a.smoke); idg = identity_gate(states, C.names); h = R.state_hash(avg)
    prev = jload(base / 'preflight' / str(s) / 'averaging.json'); ig['average_state_hash_equals_preflight_average'] = bool(h == prev['average_state_hash_as_the_curve_computes_it']); ig['all_looks_in_order_files_equal_preflight_files'] = bool([r['sha256'] for r in rows] == [r['sha256'] for r in prev['files']])
    ig['passed'] = bool(all(v for v in ig.values() if isinstance(v, bool))); ig['gating_keys'] = [k for k, v in ig.items() if isinstance(v, bool)]
    ckdir = od / 'tail_average'; ckdir.mkdir(); ckp = ckdir / 'checkpoint.pt'; torch.save({'model': avg, 'epoch': AVG_EPOCH, 'arm': ARM_LABEL}, ckp); ckd = B.sha(ckp)
    back = torch.load(ckp, weights_only=True, map_location='cpu'); ig['saved_checkpoint_reloads_with_weights_only_and_equals_average_bitwise'] = bool(teq(back['model'], avg) and back['epoch'] == AVG_EPOCH and back['arm'] == ARM_LABEL and set(back) == {'model', 'epoch', 'arm'})
    ig['passed'] = bool(ig['passed'] and ig['saved_checkpoint_reloads_with_weights_only_and_equals_average_bitwise']); ig['gating_keys'] = [k for k, v in ig.items() if isinstance(v, bool)]
    summ['averaging'] = {'input_gates': ig, 'identity_gate': idg, 'dense_index_sha256': idx_digest, 'files': rows, 'looks_read': read, 'checkpoint': ckp.relative_to(base).as_posix(), 'checkpoint_sha256': ckd, 'state_hash_as_the_curve_computes_it': h, 'count': len(states),
                         'procedure': 'per trainable tensor: float32 -> float64, summed in look order, divided by the count, cast to float32 (round to nearest); frozen tensors copied from the look-5,760 state'}
    jdump(od / 'averaging.json', summ['averaging']); assert ig['passed'], ('input gates', {k: v for k, v in ig.items() if v is False}); assert idg['passed'], idg
    m_avg = C.createB().eval(); m_avg.load_state_dict(avg, strict=True)
    # ---- development NLL of the averaged state (EMA-style, as the curve computes it) against E0076's EMA curve
    cv76, cvd = e76_curve(s); curve = cv76['validation_nll_by_look']; val = C.validation(m_avg); assert torch.isfinite(val).all(), 'non-finite development NLL'; nll = float(val.mean().item())
    sel_look = E76_REF[('ema', s)]['look']; at = lambda L: curve[L - E76_FIRST_LOOK]; inl = [at(L) for L in looks]
    summ['nll'] = {'average_development_nll': nll, 'E0076_ema_curve_sha256': cvd, 'E0076_curve_at_selected_look': {'look': sel_look, 'nll': at(sel_look), 'average_minus_curve': nll - at(sel_look)},
                   'E0076_curve_at_look_5412_or_first_averaged_look': {'look': looks[0], 'nll': at(looks[0]), 'average_minus_curve': nll - at(looks[0])}, 'E0076_curve_at_look_5760': {'look': 5760, 'nll': at(5760), 'average_minus_curve': nll - at(5760)},
                   'E0076_curve_mean_over_the_averaged_looks': {'looks': looks, 'mean': float(np.mean(inl)), 'min': float(np.min(inl)), 'max': float(np.max(inl)), 'average_minus_mean': nll - float(np.mean(inl)), 'average_minus_min': nll - float(np.min(inl))},
                   'average_below_every_input_look': bool(nll < min(inl)), 'definition': 'mean over the 64 development graphs of C.validation on the model holding the averaged tensors: the curve swaps the EMA tensors into the model and calls the same function (gated bitwise on the inputs in the preflight)'}
    # ---- distances
    ck76 = {k: load_state_model(C, rec_path('E0076', f'{s}/fit/segment_best_{k}.pt')) for k in ('ema', 'raw')}; ck73 = {k: load_state_model(C, rec_path('E0073', f'{s}/fit/segment_best_{k}.pt')) for k in ('ema', 'raw')}
    tr = set(C.names); sel_state = ck76['ema'][1]['model']; last = states[-1]
    dist_in = [rel_l2(st, avg) for st in states]; dist_in_tr = [rel_l2(st, avg, tr) for st in states]
    summ['distances'] = {'definition': 'sqrt(sum ||x-y||^2 / sum ||y||^2) over floating-point tensors (all 40; the 9 frozen tensors contribute zero difference and are in the denominator); the _trainable_only variants use the 31 trainable tensors only',
                         'average_vs_E0076_look_5760_ema': rel_l2(avg, last), 'average_vs_E0076_look_5760_ema_trainable_only': rel_l2(avg, last, tr), 'average_vs_E0076_selected_ema': rel_l2(avg, sel_state), 'average_vs_E0076_selected_ema_trainable_only': rel_l2(avg, sel_state, tr), 'E0076_selected_ema_look': sel_look,
                         'mean_input_vs_average': float(np.mean(dist_in)), 'mean_input_vs_average_trainable_only': float(np.mean(dist_in_tr)), 'max_input_vs_average': float(np.max(dist_in)), 'min_input_vs_average': float(np.min(dist_in)), 'per_input_vs_average': dist_in, 'per_input_vs_average_trainable_only': dist_in_tr,
                         'E0076_look_5760_vs_selected_ema': rel_l2(last, sel_state), 'inputs_looks': looks}
    tm['before_grids_seconds'] = time.time() - T0
    # ---- control replay, matched-reference replay and the averaged state's grid on this host
    cr, cgr = control_replay(R, S, C, s); jdump(od / 'control_replay.json', cr); assert cr['passed'], cr; summ['control_replay'] = cr
    mr, mgr = matched_reference_replay(R, S, C, s); jdump(od / 'matched_reference_replay.json', mr); assert mr['passed'], mr; summ['matched_reference_replay'] = mr
    er, g77 = e77_reference(s); jdump(od / 'e0077_reference.json', er); assert er['passed'], er; summ['e0077_reference'] = er
    for nm, g in (('E0073_ema', cgr['ema']), ('E0073_raw', cgr['raw']), ('E0076_ema', mgr['ema']), ('E0076_raw', mgr['raw']), ('E0077_ema', g77)):
        d = od / nm; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(g.T))
    g, sec = residual_grid(R, S, m_avg); assert np.isfinite(g).all(), 'non-finite grid'; mm = g.mean(1); i = int(np.argmax(mm)); cut_avg = (i + 1) / 100   # argmax returns the first maximum: ties go to the lowest cutoff
    np.save(od / 'tail_average' / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(g.T))
    summ['calibration'] = {'cutoff': cut_avg, 'f1': float(mm[i]), 'grid_seconds': sec, 'ties_resolved_to_lowest': True, 'cutoff_range': [0.01, 0.99], 'grid_source': 'scored this record', 'state_scored': 'the uniform average of the 30 E0076 EMA states (looks 5,412-5,760)' if not a.smoke else 'SMOKE: the uniform average of E0076 EMA looks 5,748 and 5,760'}
    summ['selection'] = {'candidate': 'tail_average', 'looks_averaged': looks, 'checkpoint_sha256': ckd, 'epoch': AVG_EPOCH, 'arm': ARM_LABEL}
    G = {'E0073_ema': cgr['ema'], 'E0073_raw': cgr['raw'], 'E0076_ema': mgr['ema'], 'E0076_raw': mgr['raw'], 'tail': g}
    cut = {'E0073_ema': CONTROL[('ema', s)]['cut'], 'E0073_raw': CONTROL[('raw', s)]['cut'], 'E0076_ema': E76_REF[('ema', s)]['cut'], 'E0076_raw': E76_REF[('raw', s)]['cut'], 'tail': cut_avg}
    allmodels = {'E0073_ema': ck73['ema'][0], 'E0073_raw': ck73['raw'][0], 'E0076_ema': ck76['ema'][0], 'E0076_raw': ck76['raw'][0], 'tail': m_avg}
    scalars = {'E0073_ema': ck73['ema'][1]['validation_nll'], 'E0073_raw': ck73['raw'][1]['validation_nll'], 'E0076_ema': ck76['ema'][1]['validation_nll'], 'E0076_raw': ck76['raw'][1]['validation_nll'], 'tail': None}
    looks_of_arm = {'E0073_ema': ck73['ema'][1]['epoch'], 'E0073_raw': ck73['raw'][1]['epoch'], 'E0076_ema': ck76['ema'][1]['epoch'], 'E0076_raw': ck76['raw'][1]['epoch'], 'tail': AVG_EPOCH}
    tm['grids_seconds'] = time.time() - T0
    cohort = S.cohort['validation']; rows_pg = [{'sample_id': r['sample_id'], 'donor_id': cohort[(i_ - 1) % 64]['sample_id']} for i_, r in enumerate(cohort)]; arms = {}
    for arm in ('E0073_ema', 'E0073_raw', 'E0076_ema', 'E0076_raw', 'tail'):
        m = allmodels[arm]; codes = S.encode(m, dev); assert codes.shape == (64, 64, 16) and codes.dtype == torch.float32; C.frozen_equal(m.state_dict(), arm + '_scored')
        v_ = C.validation(m); ov = C.original_vec(m); torch.testing.assert_close(v_, ov, rtol=1.3e-6, atol=1e-5); assert torch.isfinite(v_).all()
        cb = {'callback_vector_max_abs_error_vs_original_vec': (v_ - ov).abs().max().item(), 'callback_mean': v_.mean().item(), 'saved_checkpoint_scalar': scalars[arm], 'diff_vs_saved_scalar': (v_.mean().item() - scalars[arm]) if scalars[arm] is not None else None, 'rtol': 1.3e-6, 'atol': 1e-5}
        cb['scalar_check'] = 'recorded (descriptive: a sealed checkpoint scalar of an earlier run on this host)' if scalars[arm] is not None else 'no saved scalar for the averaged state; its development NLL is computed in this stage (nll block)'
        thr = cut[arm]; Gm = G[arm]; info = {'checkpoint_look': looks_of_arm[arm], 'threshold': thr, 'validation_free_f1': float(Gm[col(thr)].mean()), 'callback': cb, 'conditions': {}}
        for cond, cc in (('matched', codes), ('shuffled', codes[S.donor])):
            residual = m.residual(cc)
            with torch.no_grad(): pred = S.rollout(m, residual, thr)
            mt = S.metrics(pred.unsqueeze(1), target); valid = S.baseline.valid_cover(pred); assert valid.all()
            with torch.no_grad(): regen = S.rollout(m, m.residual(cc), thr)
            m_alt = S.metrics(pred.unsqueeze(1), S.altered); assert torch.equal(pred, regen) and not torch.equal(mt['f1'], m_alt['f1'])
            if cond == 'matched':
                assert abs(S.pack(mt)['f1'] - info['validation_free_f1']) <= 1e-6; assert np.array_equal(mt['f1'][:, 0].double().numpy(), Gm[col(thr)])
            nl_ = m.nll(residual, dev[-2], dev[-1])
            if cond == 'matched': torch.testing.assert_close(nl_, v_, rtol=1.3e-6, atol=1e-5)
            info['conditions'][cond] = {**S.pack(mt), 'mean_teacher_forced_link_nll': nl_.double().mean().item(), 'valid_ordered_covers': int(valid.sum()), 'target_substitution_rescore_changes_f1': True, 'altered_target_f1': S.pack(m_alt)['f1']}
            for i_, row in enumerate(rows_pg): row.setdefault(arm, {})[cond] = {**{k: v[i_, 0].item() for k, v in mt.items()}, 'eligible_teacher_forced_link_nll': nl_[i_].item(), 'valid_ordered_cover': valid[i_].item()}
        S.verify_nll(m, dev); S.verify_nll(m, tuple(p[:R.NPILOT] for p in S.train)); arms[arm] = info
    summ['arms'] = arms; summ['gates'] = {'callback_equivalence_target_substitution_cyclic_shuffle_cover_validity_all_arms': True, 'frozen_tensors_checked_each_arm': True}; jdump(od / 'per_graph.json', rows_pg)
    tm['checks_seconds'] = time.time() - T0
    # ---- descriptive ablations at the averaged state and its calibrated cutoff (co-adaptation read)
    abl = {}; abl_detail = {}; thr = cut_avg; with_f1 = np.array([rows_pg[i_]['tail']['matched']['f1'] for i_ in range(64)])
    for pname in ('second_glob2.weight', 'second_glob.weight', 'branch2_out', 'branch_out'):
        prm = dict(m_avg.named_parameters())[pname]; before = {k: v.detach().clone() for k, v in m_avg.state_dict().items()}; nb = float(prm.detach().norm())
        with torch.no_grad(): prm.zero_()
        with torch.no_grad(): pr = S.rollout(m_avg, m_avg.residual(S.encode(m_avg, dev)), thr)
        ab = S.metrics(pr.unsqueeze(1), target)['f1'][:, 0].double().numpy()
        with torch.no_grad(): prm.copy_(before[pname])
        restored = all(torch.equal(m_avg.state_dict()[k], v) for k, v in before.items()); assert restored, (s, pname)
        with torch.no_grad(): pr2 = S.rollout(m_avg, m_avg.residual(S.encode(m_avg, dev)), thr)
        re = S.metrics(pr2.unsqueeze(1), target)['f1'][:, 0].double().numpy(); assert np.abs(re - with_f1).max() <= 1e-6, (s, pname)
        abl[f'tail/{pname}'] = (ab - with_f1).tolist()
        abl_detail[f'tail/{pname}'] = {'cutoff': thr, 'look': AVG_EPOCH, 'tensor_norm_before_zeroing': nb, 'with_mean_f1': float(with_f1.mean()), 'ablated_mean_f1': float(ab.mean()), 'ablated_minus_with_mean': float((ab - with_f1).mean()), 'graphs_ablated_better': int((ab > with_f1).sum()), 'graphs_ablated_worse': int((ab < with_f1).sum()), 'restored_exactly': restored, 'rescore_after_restore_max_abs_diff': float(np.abs(re - with_f1).max())}
    summ['ablation_details'] = abl_detail; jdump(od / 'ablations.json', {'details': abl_detail, 'per_graph_f1_change_ablated_minus_with': abl})
    # ---- diagnostics (E0051 definitions): the averaged state at its own cutoff and at E0073's, E0073 EMA at its locked cutoff, E0076 EMA at its cutoff
    c73 = CONTROL[('ema', s)]['cut']; diag = {}
    for nm, (mdl, cc) in {'E0078': (m_avg, cut_avg), 'E0078_at_E0073_cutoff': (m_avg, c73), 'E0073_ema': (allmodels['E0073_ema'], c73), 'E0076_ema': (allmodels['E0076_ema'], cut['E0076_ema'])}.items():
        dg, arr = R.diagnostics(S, mdl, cc, s, od / f'diagnostics_{nm}'); jdump(od / f'diagnostics_{nm}' / f'diagnostics_{nm}.json', dg); diag[nm] = dg
    summ['diagnostics'] = diag
    tm['child_total_seconds'] = time.time() - T0; summ['timing'] = tm; summ['peak_rss_mib_score_process'] = B.peak_rss_mib()
    summ['all_checks_passed'] = True; jdump(od / 'score_seed.json', summ); print('score done seed', s, json.dumps({'cutoff': cut_avg, 'f1': float(mm[i]), 'nll': nll}), flush=True)


# ============================================================ analyse
def crossfit(G, perm):
    A, Bh = perm[:32], perm[32:]; ia = int(np.argmax(G[:, A].mean(axis=1))); ib = int(np.argmax(G[:, Bh].mean(axis=1))); cf = np.empty(64); cf[Bh] = G[ia, Bh]; cf[A] = G[ib, A]; return cf


def loo(G):
    out = np.empty(64)
    for i in range(64):
        keep = np.arange(64) != i; out[i] = G[int(np.argmax(G[:, keep].mean(axis=1))), i]
    return out


def stage_analyse(a):
    base = B.smoke_dir() if a.smoke else B.OUT; sm = a.smoke
    S1 = {s: jload(base / str(s) / 'score_seed.json') for s in SEEDS}; assert all(S1[s]['all_checks_passed'] for s in SEEDS)
    names = ('tail_average', 'E0073_ema', 'E0073_raw', 'E0076_ema', 'E0076_raw', 'E0077_ema')
    G = {(s, arm): load_grid99(base / str(s) / arm / 'grid_f1_per_graph_99_thresholds.npy') for s in SEEDS for arm in names}
    assert all(np.isfinite(g).all() for g in G.values()), 'non-finite grid'
    cut = {}
    for s in SEEDS:
        cut[(s, 'tail_average')] = S1[s]['calibration']['cutoff']
        for arm in ('E0073_ema', 'E0073_raw', 'E0076_ema', 'E0076_raw'): cut[(s, arm)] = S1[s]['arms'][arm]['threshold']
        cut[(s, 'E0077_ema')] = S1[s]['e0077_reference']['cutoff']
    row = lambda s, arm, c=None: np.array(G[(s, arm)][col(cut[(s, arm)] if c is None else c)], dtype=np.float64)
    out = {'experiment_id': 'E0078', 'attempt': 'attempt-01', 'smoke_non_evidential': sm, 'plan_sha256': B.PLAN_SHA, 'launch_commit': B.LAUNCH_COMMIT, 'runner_sha256': B.sha(B.HERE / 'run_experiment.py'), 'seeds': {str(s): S1[s] for s in SEEDS}}
    # sealed references: replayed grids equal the sealed ones bitwise (also gated in the score stage); the plan's exact values
    c73e = {s: row(s, 'E0073_ema') for s in SEEDS}; c73r = {s: row(s, 'E0073_raw') for s in SEEDS}; c76e = {s: row(s, 'E0076_ema') for s in SEEDS}; c76r = {s: row(s, 'E0076_raw') for s in SEEDS}; c77 = {s: row(s, 'E0077_ema') for s in SEEDS}
    for s in SEEDS:
        for k in ('ema', 'raw'):
            pg = rec_path('E0076', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'); assert verify_manifest_file('E0076', pg) == E76_REF[(k, s)]['grid']; assert np.array_equal(load_grid99(pg), G[(s, 'E0076_' + k)]), ('E0076 replay grid', s, k)
            pg = rec_path('E0073', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'); assert verify_manifest_file('E0073', pg) == CONTROL[(k, s)]['grid']; assert np.array_equal(load_grid99(pg), G[(s, 'E0073_' + k)]), ('E0073 replay grid', s, k)
    ref_mean = float(np.mean([c76e[s].mean() for s in SEEDS])); ctrl_mean = float(np.mean([c73e[s].mean() for s in SEEDS]))
    assert all(float(c76e[s].mean()) == E76_REF[('ema', s)]['f1'] and float(c76r[s].mean()) == E76_REF[('raw', s)]['f1'] for s in SEEDS) and abs(ref_mean - E76_MEAN_EMA) <= 1e-7, ('E0076 matched reference values', ref_mean)
    assert all(float(c73e[s].mean()) == CONTROL[('ema', s)]['f1'] and float(c73r[s].mean()) == CONTROL[('raw', s)]['f1'] for s in SEEDS) and abs(ctrl_mean - CONTROL_MEAN_EMA) <= 1e-7, ('E0073 control values', ctrl_mean)
    out['matched_reference_mean_ema_f1_E0076'] = ref_mean; out['control_mean_ema_f1'] = ctrl_mean; out['control_mean_ema_f1_within_1e-7_of_plan'] = True
    tail = {s: row(s, 'tail_average') for s in SEEDS}
    out['selection_table'] = {str(s): {'E0078_tail_average': {'look': f'average of looks {looks_of(sm)[0]}-{looks_of(sm)[-1]} ({len(looks_of(sm))} states)', 'cutoff': cut[(s, 'tail_average')], 'f1': float(tail[s].mean()), 'checkpoint_sha256': S1[s]['averaging']['checkpoint_sha256']},
                                      'E0073_ema': {'look': CONTROL[('ema', s)]['look'], 'cutoff': cut[(s, 'E0073_ema')], 'f1': float(c73e[s].mean()), 'checkpoint_sha256': CONTROL[('ema', s)]['ck']},
                                      'E0073_raw': {'look': CONTROL[('raw', s)]['look'], 'cutoff': cut[(s, 'E0073_raw')], 'f1': float(c73r[s].mean()), 'checkpoint_sha256': CONTROL[('raw', s)]['ck']},
                                      'E0076_ema': {'look': E76_REF[('ema', s)]['look'], 'cutoff': cut[(s, 'E0076_ema')], 'f1': float(c76e[s].mean()), 'checkpoint_sha256': E76_REF[('ema', s)]['ck']},
                                      'E0076_raw': {'look': E76_REF[('raw', s)]['look'], 'cutoff': cut[(s, 'E0076_raw')], 'f1': float(c76r[s].mean()), 'checkpoint_sha256': E76_REF[('raw', s)]['ck']},
                                      'E0077_ema': {'look': S1[s]['e0077_reference']['look'], 'cutoff': cut[(s, 'E0077_ema')], 'f1': float(c77[s].mean()), 'checkpoint_sha256': S1[s]['e0077_reference']['checkpoint_sha256_in_summary']}} for s in SEEDS}
    # ---- primary: tail average (EMA-primary candidate) minus E0073 EMA, host grids, each at its own cutoff
    prim = paired(tail, c73e); shuf = {}
    for s in SEEDS:
        rows = jload(base / str(s) / 'per_graph.json'); shuf[s] = np.array([r['tail']['matched']['f1'] - r['tail']['shuffled']['f1'] for r in rows])
    rms = boot((shuf[7] + shuf[17]) / 2); rms['by_seed'] = {str(s): float(shuf[s].mean()) for s in SEEDS}
    out['primary_E0078_ema_minus_E0073_ema'] = prim; out['secondary_matched_minus_shuffled_averaged_state'] = rms
    gates_ok = all(S1[s]['all_checks_passed'] and S1[s]['averaging']['input_gates']['passed'] and S1[s]['averaging']['identity_gate']['passed'] and S1[s]['control_replay']['passed'] and S1[s]['matched_reference_replay']['passed'] and S1[s]['e0077_reference']['passed'] for s in SEEDS)
    out['all_gates_passed'] = bool(gates_ok); out['qualifies'] = bool(gates_ok and not sm and prim['mean'] >= MARGIN and prim['both_seeds_positive'] and prim['ci95'][0] > 0)
    out['counting'] = {'promote': out['qualifies'], 'criteria': {'primary_gain_at_least_0.005': prim['mean'] >= MARGIN, 'both_seeds_favour_candidate': prim['both_seeds_positive'], 'paired_interval_lower_bound_positive': prim['ci95'][0] > 0},
                       'outcome': 'promotion (count reset to zero; E0078, the averaged states, becomes the incumbent)' if out['qualifies'] else 'valid non-improvement (count four to five; batch 16\'s third counted record)'}
    # ---- descriptive contrasts (never used for selection or promotion)
    D = {}
    D['E0078_ema_minus_E0076_ema_each_at_own_cutoff'] = paired(tail, c76e); D['E0078_ema_minus_E0076_ema_each_at_own_cutoff']['note'] = 'the matched contrast: the tail average at its calibrated cutoff minus E0076 EMA (looks 5649 / 5724) at its cutoff (0.65 / 0.56); same host, lineage and stream'
    D['E0078_ema_minus_E0076_ema_at_E0076_cutoffs'] = paired({s: row(s, 'tail_average', E76_REF[('ema', s)]['cut']) for s in SEEDS}, c76e)
    D['common_cutoff_primary_E0078_at_E0073_cutoffs_minus_E0073_ema'] = paired({s: row(s, 'tail_average', CONTROL[('ema', s)]['cut']) for s in SEEDS}, c73e); D['common_cutoff_primary_E0078_at_E0073_cutoffs_minus_E0073_ema']['E0078_f1_at_E0073_cutoff_by_seed'] = {str(s): float(row(s, 'tail_average', CONTROL[('ema', s)]['cut']).mean()) for s in SEEDS}
    D['E0078_minus_E0076_raw_each_at_own_cutoff'] = paired(tail, c76r); D['E0078_minus_E0073_raw_each_at_own_cutoff'] = paired(tail, c73r)
    D['E0078_ema_minus_E0077_ema_each_at_own_cutoff'] = paired(tail, c77)
    D['E0076_ema_minus_E0073_ema_recomputed_from_sealed_grids'] = paired(c76e, c73e); D['E0077_ema_minus_E0073_ema_recomputed_from_sealed_grids'] = paired(c77, c73e); D['E0076_ema_minus_own_raw_recomputed'] = paired(c76e, c76r)
    out['descriptive_contrasts'] = D
    d76 = D['E0078_ema_minus_E0076_ema_each_at_own_cutoff']; flag = bool(d76['mean'] > 0 and d76['both_seeds_positive'] and all(float((tail[s] - c76e[s]).mean()) > 0 for s in SEEDS))
    out['E0078_minus_E0076_positive_both_seeds'] = flag
    out['batch16_decision_input'] = {'E0078_minus_E0076_positive_both_seeds': flag, 'by_seed_delta': d76['by_seed'], 'mean_delta': d76['mean'], 'ci95': d76['ci95'], 'called': d76['called'],
                                     'rule': 'the tail average enters Q16 (E0080) if E0078 is not promoted and E0078 - E0076 has a positive mean with both seeds positive, each at its own cutoff; descriptive for promotion'}
    out['development_nll'] = {str(s): S1[s]['nll'] for s in SEEDS}; out['distances'] = {str(s): {k: v for k, v in S1[s]['distances'].items() if not k.startswith('per_input')} for s in SEEDS}
    # ---- threshold diagnostics (descriptive): split-half cross-fitted and leave-one-out cutoffs, both conventions
    perm = np.random.default_rng(SPLIT_SEED).permutation(64); desc = {'split_rng_seed': SPLIT_SEED, 'note': 'threshold-only; descriptive; control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    GC = {(s, 'tail'): G[(s, 'tail_average')] for s in SEEDS}; GC.update({(s, 'E0073_ema'): G[(s, 'E0073_ema')] for s in SEEDS}); GC.update({(s, 'E0076_ema'): G[(s, 'E0076_ema')] for s in SEEDS})
    arms3 = ('E0073_ema', 'E0076_ema', 'tail')
    for kind, fn in (('split_half_cross_fitted', lambda g: crossfit(g, perm)), ('leave_one_out', lambda g: loo(g))):
        per = {arm: {s: fn(GC[(s, arm)]) for s in SEEDS} for arm in arms3}
        desc[kind] = {'control_recalibrated': {**{f'{arm}_mean_f1': float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in arms3}, 'primary_E0078_minus_E0073_ema': paired(per['tail'], per['E0073_ema']), 'E0078_minus_E0076_ema': paired(per['tail'], per['E0076_ema'])},
                      'control_locked': {'E0073_ema_locked_mean_f1': float(np.mean([c73e[s].mean() for s in SEEDS])), 'E0076_ema_locked_mean_f1': float(np.mean([c76e[s].mean() for s in SEEDS])), 'E0078_mean_f1': float(np.mean([per['tail'][s].mean() for s in SEEDS])),
                                         'primary_E0078_minus_E0073_ema': paired(per['tail'], c73e), 'E0078_minus_E0076_ema': paired(per['tail'], c76e)}}
    out['threshold_diagnostics'] = desc
    # ---- fragility: the per-graph median delta always; the full block if the primary lands within 1 SE of the margin
    dlt = {s: tail[s] - c73e[s] for s in SEEDS}; within = bool(abs(prim['mean'] - MARGIN) <= prim['se'])
    fr = {'per_graph_median_delta_of_the_primary': prim['per_graph_median_delta'], 'primary_mean_delta': prim['mean'], 'bootstrap_se': prim['se'], 'margin': MARGIN, 'distance_from_margin_in_se': (prim['mean'] - MARGIN) / prim['se'] if prim['se'] > 0 else None, 'within_1_se_of_margin': within}
    if within and any(np.any(dlt[s]) for s in SEEDS): fr['full_block'] = AX.fragility(dlt)
    else: fr['full_block'] = None; fr['full_block_note'] = 'not computed: the primary is not within 1 SE of the 0.005 margin' if not within else 'not computed: all per-graph deltas are zero'
    fr['cross_fit_conventions'] = {k: desc[k]['control_recalibrated']['primary_E0078_minus_E0073_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}
    fr['cross_fit_conventions_control_locked'] = {k: desc[k]['control_locked']['primary_E0078_minus_E0073_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}; out['fragility'] = fr
    # ---- diagnostics: error taxonomy and the free versus true-prefix gap
    gp = lambda s, nm: np.array(S1[s]['diagnostics'][nm]['prefix']['gap_per_graph']); tax = {}
    for nm in S1[7]['diagnostics']:
        tax[nm] = {k: int(sum(S1[s]['diagnostics'][nm]['taxonomy']['counts'][k] for s in SEEDS)) for k in S1[7]['diagnostics'][nm]['taxonomy']['counts']}
        for k in ('missed_cover_links', 'missed_because_blocked', 'missed_because_not_proposed', 'false_proposals_spacelike', 'false_proposals_comparable_non_cover', 'false_proposals_that_blocked_a_true_parent', 'correct_accepted_cover_links', 'correct_rejections_of_non_cover_pairs'):
            tax[nm][k + '_count'] = int(sum(S1[s]['diagnostics'][nm]['taxonomy'][k]['count'] for s in SEEDS))
    out['diagnostics_pooled'] = {'gap_E0078_at_selected_cutoff_minus_E0073_ema': boot(sum(gp(s, 'E0078') - gp(s, 'E0073_ema') for s in SEEDS) / 2), 'gap_E0078_at_E0073_cutoff_minus_E0073_ema': boot(sum(gp(s, 'E0078_at_E0073_cutoff') - gp(s, 'E0073_ema') for s in SEEDS) / 2),
                                 'gap_E0078_at_selected_cutoff_minus_E0076_ema': boot(sum(gp(s, 'E0078') - gp(s, 'E0076_ema') for s in SEEDS) / 2), 'gap_E0076_ema_minus_E0073_ema': boot(sum(gp(s, 'E0076_ema') - gp(s, 'E0073_ema') for s in SEEDS) / 2),
                                 'mean_gap': {nm: float(np.mean([S1[s]['diagnostics'][nm]['prefix']['gap_true_prefix_minus_free_mean'] for s in SEEDS])) for nm in S1[7]['diagnostics']}, 'pooled_taxonomy_counts_over_seeds_7_17': tax,
                                 'note': 'the true-prefix F1 stays outside the free rollout and outside selection; gaps are true-prefix minus free per graph'}
    out['ablations'] = {str(s): S1[s]['ablation_details'] for s in SEEDS}
    out['all_checks_passed'] = bool(gates_ok); jdump(base / 'summary.json', out); print('analyse done; primary', json.dumps({k: prim[k] for k in ('mean', 'ci95', 'by_seed')}), 'qualifies', out['qualifies'], 'flag', flag, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=('provenance', 'preflight', 'score', 'analyse')); ap.add_argument('--seed', type=int); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    {'provenance': stage_provenance, 'preflight': stage_preflight, 'score': stage_score, 'analyse': stage_analyse}[a.stage](a)
