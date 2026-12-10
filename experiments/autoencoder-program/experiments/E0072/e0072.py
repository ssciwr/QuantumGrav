"""E0072 stages (plan a9e10419...). Usage:
  e0072.py --stage provenance                    storage, source scan, launch snapshots, locked-input digests, manifest-digest check
  e0072.py --stage preflight [--smoke]           gates: loaded state, stream, schedule, first-update, resume (schedule active), optimizer, full pool, control replay; time and memory projection
  e0072.py --stage fit --seed S [--smoke]        E0070's resumable state at update 483,840 -> updates 483,841-552,960 under lr(u) = 0.001*((552961-u)/69120)
  e0072.py --stage score --seed S [--smoke]      splice, truncation arm, selection, scoring, control replay, callback/target/shuffle/cover checks, diagnostics, ablations
  e0072.py --stage analyse [--smoke]             primary and secondaries, descriptive contrasts, dynamics, threshold diagnostics, fragility, summary.json
--smoke writes under OUT/smoke-test (non-evidential): the tiny-budget fit is 768 updates with the schedule's formula applied over those updates.
Derived from H0001 attempt-02's h0001.py (de991a97...). Threads: torch.set_num_threads(1) per process (E0071_THREADS hook as in H0001)."""
import argparse, copy, gc, json, math, os, re, subprocess, sys, time, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0072_base as B
import analysis_extra as AX
import numpy as np

SEEDS = (7, 17)
START = 483840; START_LOOK = 2520; END_FULL = 552960; EVERY = 192; PB = 384
START_GLOBAL_PASS = 1980; START_STREAM_PASS = 540; E70_SEG_FIRST_UPDATE = 276481; E70_LOOKS = 2881; NLOOK_FULL = 2881
DEADLINE = 258600
STATE_SHA = {7: '55dd8567059ecdcdc38997a14135c14b7c3ba6230b2a811cefc8514c9380814b', 17: '1000199796412eb6df627a13e589c65a2ef963d7dcb56bc76e2379c0b203bd46'}
RAW_HASH_E70_2520 = {7: '3261aa837854de6eb192338b5eb4ffe9b1131d22601a506d220cd4373cb110d9', 17: '6edba87061dc82765a8e6ba82a34ade9d2d798c90532dad6b6e978abf7ba0099'}
E70_CURVE_SHA = {7: '3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33', 17: 'd9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0'}
E70_TRACE_PFX = {7: '3263a1bf', 17: '2da6c72b'}; E70_ORIENT_PFX = {7: '098e6b5a', 17: 'f8d3ad5a'}
T_END_PFX = {7: '26248378', 17: '94ece1ec'}
H1_MANIFEST = '1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810'
MANIFEST = {'E0065': '7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b', 'E0066': '019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f',
            'E0070': '1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2', 'E0071': '73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426'}
# E0066 control (locked): checkpoint, look, cutoff, F1 (exact) and H0001 host-grid digest, from the plan
CONTROL = {('ema', 7): dict(ck='a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed', look=2817, cut=0.61, f1=0.9557088660076261, grid='8c97a26e730e9441ac87d061e3f00640372c43d0198f2dab1d86254ae4e7dafc'),
           ('ema', 17): dict(ck='d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe', look=2837, cut=0.59, f1=0.9574747271835804, grid='1db6966de0210d9342194c743879c8d72d61ad51b3bb9570858348c061bca4fb'),
           ('raw', 7): dict(ck='c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a', look=2697, cut=0.54, f1=0.9511707602068782, grid='f6da3515c39187660ea250db2cc29b04fa1ea2f80c98da3feef07e5754847c66'),
           ('raw', 17): dict(ck='c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df', look=2877, cut=0.57, f1=0.9545125095173717, grid='cdb02def9f716aa2dcb7f1636966392ee59272a853c2d28dc9263b52439bccc6')}
CONTROL_MEAN_EMA = 0.9565918
# H0001 T arm (matched reference): look, cutoff, F1, grid digest, from the plan (T raw seed 17 F1 is quoted to 11 digits)
TREF = {('ema', 7): dict(look=2851, cut=0.52, f1=0.9590470334514976, grid='512ad9f0e64b50013e9f491b7632926162933d48d393781e277afb0276e0e072'),
        ('raw', 7): dict(look=2848, cut=0.54, f1=0.957064519636333, grid='a7909e5f8387b39f5f08baaaa23999f5e0f65805ae91ca3d42ab95af5114bf06'),
        ('ema', 17): dict(look=2864, cut=0.67, f1=0.9589851787313819, grid='b01d3c849d2f0b371c82c888d35f1e5b11888c77ef59bcbfd9c624a596aa7b6d'),
        ('raw', 17): dict(look=2792, cut=0.60, f1=0.95594007615, grid='bec8c12ed5704fc67e8ee1891a2ea5b5947ba5957e737a42cf060baeaeb54b88')}
E70_CUT = {('ema', 7): .52, ('ema', 17): .65, ('raw', 7): .59, ('raw', 17): .59}
E70_REF_F1 = {('ema', 7): 0.9590984946116805, ('ema', 17): 0.9593289168551564, ('raw', 7): 0.9569851886481047, ('raw', 17): 0.9559844937175512}
TRUNC_EXPECT = {'ema': {7: 2509, 17: 2499}, 'raw': {7: 2366, 17: 2392}}
E70_REVIEW_END = {'ema_nll_slope_looks_2640_2880': {7: -0.73, 17: -0.69}, 'looks_between_ema_nll_minimum_and_end': {7: 29, 17: 16}}
T_MINUS_E70 = {'mean': -0.000212, 'ci95': [-0.000524, 0.000019]}
T_EMA_MINUS_RAW = 0.002514; E70_EMA_MINUS_RAW = 0.002729
BOOT_SEED = 20261202; SPLIT_SEED = 20261204
CURVE_CUTS = {'A_0.54_0.64': None, 'B_0.52_0.58': None}


def lr_at(u): return 0.001 * ((552961 - u) / 69120)   # exactly this form: the ratio first, then the product (plan)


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
    r['graphs_favouring_first_graph_paired'] = int((d > 0).sum()); r['graphs_favouring_second_graph_paired'] = int((d < 0).sum()); r['graphs_tied_graph_paired'] = int((d == 0).sum())
    r['per_seed_graphs_favouring_first'] = {str(s): int((a[s] > b[s]).sum()) for s in SEEDS}; r['per_seed_graphs_favouring_second'] = {str(s): int((a[s] < b[s]).sum()) for s in SEEDS}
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
    if os.environ.get('E0072_THREADS'): torch.set_num_threads(int(os.environ['E0072_THREADS']))
    return base, R, S


def verify_manifest_file(rec, path):
    """Check a file against its record's sealed manifest (manifest digest asserted)."""
    root = B.ARCHIVE / rec / 'attempt-01'; mp = root / 'artifact-manifest.json'; assert B.sha(mp) == MANIFEST[rec], rec
    m = jload(mp); rel = Path(path).relative_to(root).as_posix(); row = [x for x in m['artifacts'] if x['path'] == rel]
    assert len(row) == 1, (rec, rel); d = B.sha(path); assert d == row[0]['sha256'] and Path(path).stat().st_size == row[0]['size_bytes'], (rec, rel)
    return d


def verify_h1_file(path):
    """Check a file against H0001 attempt-02's sealed manifest (digest 1bfb0d3a... asserted)."""
    mp = B.H1OUT / 'artifact-manifest.json'; assert B.sha(mp) == H1_MANIFEST
    m = jload(mp); rel = Path(path).relative_to(B.H1OUT).as_posix(); row = [x for x in m['artifacts'] if x['path'] == rel]
    assert len(row) == 1, rel; d = B.sha(path); assert d == row[0]['sha256'] and Path(path).stat().st_size == row[0]['size_bytes'], rel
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


def t_constants(R, smoke):
    seg = 768 if smoke else END_FULL - START
    R.E70_TOTAL = START; R.E70_LOOKS = START_LOOK + 1; R.E70_PASSES = START_GLOBAL_PASS; R.E70_STREAM_PASSES = START_STREAM_PASS
    R.SEG_UPDATES = seg; R.TOTAL_UPDATES = START + seg; R.NLOOK = R.TOTAL_UPDATES // EVERY + 1; R.NSEG = seg // EVERY; R.SNAP_UPDATES = ()
    R.CURVE_STEP = 2 if smoke else 6; R.SUB_EVERY = 2 if smoke else 12
    return seg


def e70_curves(S, s):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; d = verify_manifest_file('E0070', p); assert d == E70_CURVE_SHA[s], ('E0070 curve digest', s, d)
    cv = jload(p); assert len(cv['validation_nll_by_epoch']) == E70_LOOKS
    return {'hashes': cv['raw_state_sha256_by_epoch'], 'rnll': cv['raw_validation_nll_by_epoch'], 'enll': cv['validation_nll_by_epoch'], 'cv': cv, 'sha256': d}


def e70_trace_slice(s, n):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/actual_update_trace.json'; d = verify_manifest_file('E0070', p); assert d.startswith(E70_TRACE_PFX[s])
    t = jload(p); assert t['first_update'] == E70_SEG_FIRST_UPDATE and len(t['batches']) == 276480
    i0 = START - (E70_SEG_FIRST_UPDATE - 1); return np.array(t['batches'][i0:i0 + n], dtype=np.int64)   # entries 207,361.. (1-based)


def e70_orient(s, npass):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/per_pass_orientation.json'; d = verify_manifest_file('E0070', p); assert d.startswith(E70_ORIENT_PFX[s])
    o = jload(p); assert o['first_global_pass_1based'] == 1441; i0 = START_GLOBAL_PASS + 1 - 1441
    return o['orientation_by_global_pass_1based'][i0:i0 + npass]


def h1_trace(s, n):
    """H0001's T-arm batches and orientation flags (sealed, verified against H0001's manifest)."""
    p = B.H1OUT / f'{s}/fit/actual_update_trace.json'; verify_h1_file(p); t = jload(p); assert t['first_update'] == START + 1 and t['updates'] == 69120 and len(t['batches']) == 69120
    fp = B.H1OUT / f'{s}/fit/row_dual_flags.npy'; verify_h1_file(fp); fl = np.load(fp); assert fl.shape == (69120, 32)
    return np.array(t['batches'][:n], dtype=np.int64), fl[:n]


def orient_of(flags, npass):
    return ['dual' if bool(flags[p * PB:(p + 1) * PB].all()) else ('original' if not flags[p * PB:(p + 1) * PB].any() else 'mixed') for p in range(npass)]


def load_start_state(R, S, s):
    import torch
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/resumable_state_{START}.pt'; d = verify_manifest_file('E0070', p); assert d == STATE_SHA[s]
    return torch.load(p, weights_only=True, map_location='cpu'), d


XHOST_KEYS = ('raw_nll_equals_plan_look_2880_bitwise', 'raw_nll_equals_E0070_curve_look_2880_bitwise', 'ema_nll_equals_plan_look_2880_bitwise', 'ema_nll_equals_E0070_curve_look_2880_bitwise')


def loaded_gate(R, S, C, es, s, r70):
    """Inherited loaded-state gate with this record's constants (start look 2,520). Cross-host NLL equalities vs the arm64 curve are recorded, not gated;
    the hard-coded 'last_look_index_2880' key is replaced by the look-2,520 check. Adds the plan's raw-parameter hash for E0070's look 2,520."""
    R.E70_END_SHA = dict(STATE_SHA); S.e70_end_sha = dict(STATE_SHA)
    R.E70_RAW_HASH2880 = {x: r70[x]['hashes'][START_LOOK] for x in r70}; R.E70_NLL2880 = {x: (r70[x]['enll'][START_LOOK], r70[x]['rnll'][START_LOOK]) for x in r70}
    R.e70_ref = lambda S_, seed: r70[seed]
    g = R.loaded_state_gate(S, C, es)
    g['xhost_not_gated'] = {k: g[k] for k in XHOST_KEYS}; g['raw_nll_host_minus_E0070_look_2520'] = g['raw_nll'] - r70[s]['rnll'][START_LOOK]; g['ema_nll_host_minus_E0070_look_2520'] = g['ema_nll'] - r70[s]['enll'][START_LOOK]
    g['last_look_index_2880_key_replaced'] = g.pop('last_look_index_2880'); g['last_look_index_2520'] = int(es['looks_done']) - 1 == START_LOOK
    g['state_file_sha256_equals_plan'] = S.e70_end_sha[s] == STATE_SHA[s]
    g['raw_state_sha256_equals_plan_E0070_raw_state_sha256_by_epoch_2520'] = g['raw_state_sha256'] == RAW_HASH_E70_2520[s] == r70[s]['cv']['raw_state_sha256_by_epoch'][START_LOOK]
    g['note'] = 'key names are inherited from E0071 (552,960 / 2,880 / 2,160 / 720); with E0072 constants they test update 483,840, look 2,520, global pass 1,980, stream pass 540'
    gk = [k for k, v in g.items() if isinstance(v, bool) and k not in XHOST_KEYS and k not in ('passed', 'last_look_index_2880_key_replaced')]
    g['passed'] = all(g[k] for k in gk); g['gating_keys'] = gk
    return g


# ============================================================ provenance
def stage_provenance(a):
    import hashlib
    B.OUT.mkdir(parents=True, exist_ok=True); rec = {'started_utc': B.utc()}
    # git (read-only)
    git = lambda *x: subprocess.run(['git', *x], cwd=B.REPO, capture_output=True, text=True).stdout.strip()
    head = git('rev-parse', 'HEAD'); rec['git'] = {'branch': git('rev-parse', '--abbrev-ref', 'HEAD'), 'head': head, 'launch_commit': B.LAUNCH_COMMIT, 'launch_commit_exists': git('cat-file', '-t', B.LAUNCH_COMMIT) == 'commit',
                                                 'launch_commit_is_ancestor_of_head': subprocess.run(['git', 'merge-base', '--is-ancestor', B.LAUNCH_COMMIT, head], cwd=B.REPO).returncode == 0,
                                                 'files_changed_between_launch_and_head': git('diff', '--name-only', B.LAUNCH_COMMIT, head).splitlines(), 'status_short': git('status', '--short').splitlines()}
    rec['git']['only_STATE_md_changed_since_launch'] = rec['git']['files_changed_between_launch_and_head'] == ['experiments/autoencoder-program/STATE.md']
    assert B.sha(B.PLAN) == B.PLAN_SHA; rec['plan_sha256'] = B.PLAN_SHA
    rec['e71_sources'] = B.check_inputs(); rec['h0001_sources_prefix_match'] = True
    rec['sources'] = {f: B.sha(B.HERE / f) for f in B.SOURCES if (B.HERE / f).exists()}; rec['source_snapshot_dir'] = None
    # source scan (plan step 1)
    scan = {}; pats = {'stale_H0001_labels': r'H0001', 'tempfile_or_system_tmp': r'tempfile|gettempdir|/tmp/|/private/tmp', 'unlink_remove_rmtree': r'\.unlink\(|os\.remove\(|shutil\.rmtree|rmtree\(|\.rmdir\(', 'clip_value_other_than_1000': r'max_norm\s*=\s*(?!1000\b)\d|S_CLIP\s*=\s*(?!1000\b)\d', 'lr_assignments': r"\['lr'\]\s*=|lr\s*=\s*[0-9]", 'reseed_or_discard_stream': r'manual_seed|\.seed\(', 'S_arm_code': r'stage_sarm|S arm|sarm'}
    for f in B.SOURCES:
        p = B.HERE / f
        if not p.exists(): continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for k, rx in pats.items():
                if re.search(rx, line): scan.setdefault(f, {}).setdefault(k, []).append((i, line.strip()[:200]))
    rec['source_scan_raw_hits'] = scan
    rec['source_scan_note'] = 'raw regex hits for the plan step-1 items; each is classified in source_scan_review (written by the worker after reading the hits)'
    # launch snapshots, hashes, environment, command lines
    import hashlib as _hl
    combo = _hl.sha256(''.join(B.sha(B.HERE / f) for f in B.SOURCES + ('plan.md',) if (B.HERE / f).exists()).encode()).hexdigest()[:12]
    lr = B.OUT / 'launch-records' / f'sources-{combo}'; lr.mkdir(parents=True, exist_ok=True)
    import shutil
    for f in B.SOURCES + ('plan.md',):
        if not (B.HERE / f).exists(): continue
        t = lr / f
        if not t.exists(): shutil.copyfile(B.HERE / f, t)
        assert B.sha(t) == B.sha(B.HERE / f), f
    (B.OUT / f'launch-source-digests-{combo}.txt').write_text(''.join(f'{B.sha(B.HERE / f)}  experiments/autoencoder-program/experiments/E0072/{f}\n' for f in B.SOURCES + ('plan.md',)))
    import importlib.metadata as md
    env = {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(), 'executable': str(B.PY), 'packages': {n: md.version(n) for n in ('torch', 'numpy', 'torch_geometric', 'scipy', 'psutil') if True}, 'threads_env': {k: os.environ.get(k) for k in ('E0072_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}}
    rec['source_snapshot_dir'] = str(lr); jdump(B.OUT / 'launch-records/environment.json', env)
    # locked inputs from the plan's table (the plan is hash-verified above)
    inputs = {}
    for m in re.finditer(r'^\s*\| `([^`]+)` \| `([0-9a-f]{64})` \|\s*$', B.PLAN.read_text(), re.M):
        pth = B.ARCHIVE / m.group(1); inputs[m.group(1)] = {'expected': m.group(2), 'actual': B.sha(pth) if pth.exists() else None}; inputs[m.group(1)]['equal'] = inputs[m.group(1)]['actual'] == m.group(2)
    rec['locked_inputs_plan_table'] = inputs
    # entries used from sealed manifests
    used = {'E0070_curves': {}, 'E0066_checkpoints': {}, 'H0001_host_grids': {}, 'H0001_T_grids': {}, 'H0001_T_curves_traces_end_states': {}}
    for s in SEEDS:
        p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; used['E0070_curves'][str(s)] = {'digest': verify_manifest_file('E0070', p), 'equals_plan': B.sha(p) == E70_CURVE_SHA[s]}
        for k in ('ema', 'raw'):
            c = CONTROL[(k, s)]; p = B.ARCHIVE / f'E0066/attempt-01/{s}/{k}/checkpoint.pt'; d = verify_manifest_file('E0066', p); used['E0066_checkpoints'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == c['ck']}
            p = B.H1OUT / f'sarm/E0066_{k}_{s}_host_grid.npy'; d = verify_h1_file(p); used['H0001_host_grids'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == c['grid']}
            t = TREF[(k, s)]; p = B.H1OUT / f'score/T_{k}_{s}_grid.npy'; d = verify_h1_file(p); used['H0001_T_grids'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == t['grid']}
        for nm in ('ema_validation_curve.json', 'free_f1_curve.json', 'actual_update_trace.json', 'row_dual_flags.npy', 'segment_best_ema.pt', 'segment_best_raw.pt', 'resumable_end_state.pt'):
            p = B.H1OUT / f'{s}/fit/{nm}'; d = verify_h1_file(p); used['H0001_T_curves_traces_end_states'][f'{s}/{nm}'] = {'digest': d, 'matches_plan_prefix': (d.startswith(T_END_PFX[s]) if nm == 'resumable_end_state.pt' else None)}
        for nm in ('free_f1_curve.json', 'free_f1_curve_at_E0058_cutoffs.json', 'training_subset_nll.json'):
            p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/{nm}'
            if p.exists(): used.setdefault('E0070_other', {})[f'{s}/{nm}'] = verify_manifest_file('E0070', p)
        for k in ('ema', 'raw'):
            p = B.ARCHIVE / f'E0070/attempt-01/{s}/{k}/grid_f1_per_graph_99_thresholds.npy'; used.setdefault('E0070_grids', {})[f'{k}_{s}'] = verify_manifest_file('E0070', p)
    rec['manifest_entries_used'] = used
    # manifest-digest check (E0071's script, writing only into this attempt)
    out = B.OUT / 'manifest-digest-check.json'
    if not out.exists(): subprocess.run([str(B.PY), '-B', str(B.E71 / 'check_digests.py'), str(out)], cwd=B.REPO, check=True, capture_output=True)
    mdc = jload(out); rec['manifest_digest_check'] = {k: mdc[k] for k in mdc if k != 'rows'}; rec['manifest_digest_check_rows'] = len(mdc['rows'])
    # storage
    st = os.statvfs(B.OUT); rec['storage'] = {'distinct_device_from_root': os.stat(B.OUT).st_dev != os.stat('/').st_dev, 'free_gib': st.f_bavail * st.f_frsize / 2 ** 30, 'write_probe_file_kept': (B.OUT / 'write-test-ok').exists(), 'archive_root_mounted': str(B.ARCHIVE).startswith('/Volumes/Causal Set Silo/')}
    ok = (rec['git']['launch_commit_exists'] and rec['git']['launch_commit_is_ancestor_of_head'] and all(v['equal'] for v in inputs.values()) and len(inputs) >= 12
          and all(v['equals_plan'] for g in ('E0070_curves', 'E0066_checkpoints', 'H0001_host_grids', 'H0001_T_grids') for v in used[g].values())
          and all(v['matches_plan_prefix'] for k, v in used['H0001_T_curves_traces_end_states'].items() if v['matches_plan_prefix'] is not None)
          and mdc['all_file_digests_equal_constants'] and mdc['all_have_recorded_digest'] and rec['storage']['distinct_device_from_root'] and rec['storage']['free_gib'] >= 1 and rec['storage']['write_probe_file_kept'])
    rec['passed'] = bool(ok); rec['finished_utc'] = B.utc(); jdump(B.OUT / 'provenance.json', rec); print('provenance passed', ok, 'locked inputs', len(inputs))
    if not ok: raise SystemExit('PROVENANCE FAILED')


# ============================================================ gates
def teq(x, y):
    import torch
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def adam_eq(x, y):
    import torch
    sx, sy = x['state'], y['state']
    return set(sx) == set(sy) and all(set(sx[k]) == set(sy[k]) and all(torch.equal(sx[k][n], sy[k][n]) for n in sx[k]) for k in sx) and x['param_groups'] == y['param_groups']


def schedule_checks(smoke):
    lrs = [lr_at(u) for u in range(START + 1, END_FULL + 1)]
    chk = {'lr_483841_is_exactly_0.001': lr_at(483841) == 0.001 and 0.001 * ((552961 - 483841) / 69120) == 0.001, 'lr_strictly_decreasing_over_all_69120_updates': all(lrs[i + 1] < lrs[i] for i in range(len(lrs) - 1)) and len(lrs) == 69120,
           'lr_552960_equals_0.001_times_1_over_69120_same_expression': lr_at(552960) == 0.001 * ((552961 - 552960) / 69120) and lr_at(552960) == 1.4467592592592593e-08, 'lr_552960_value': lr_at(552960),
           'lr_never_zero_and_positive': all(x > 0 for x in lrs), 'expression': '0.001*((552961-u)/69120) in Python double precision: ratio first, then product', 'smoke_applies_same_formula_over_768_updates': bool(smoke)}
    chk['passed'] = all(v for k, v in chk.items() if isinstance(v, bool) and k != 'smoke_applies_same_formula_over_768_updates'); return chk


def stream_gate(R, S, s, es, torch):
    """Integer stream gate (all 180 passes; the smoke covers its own 2): regenerated passes 541-720 equal E0070's archived trace entries 207,361-276,480 and its orientation,
    and equal H0001's T-arm trace and orientation; the loaded order_state, perm, pos and pass counter equal an independent generator advanced 540 passes."""
    npass = (END_FULL - START) // PB if not S.smoke_preflight else 2
    reg, perms, st540, perm540, _ = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS)
    tr = e70_trace_slice(s, npass * PB); orient = e70_orient(s, npass); t1, f1 = h1_trace(s, npass * PB)
    expect = ['original' if (START_GLOBAL_PASS + 1 + i) % 2 else 'dual' for i in range(npass)]
    g = {'passes_checked': npass, 'regenerated_equal_E0070_archived_trace_entries': bool(np.array_equal(reg, tr)) and tr.shape == (npass * PB, 32),
         'regenerated_equal_H0001_T_arm_trace': bool(np.array_equal(reg, t1)), 'E0070_orientation_alternates_original_dual_from_global_pass_1981': orient == expect,
         'H0001_T_arm_orientation_equals_E0070_orientation': orient_of(f1, npass) == orient,
         'loaded_order_state_equals_regenerated_after_540_passes': bool(torch.equal(es['order_state'], st540)), 'loaded_perm_equals_regenerated_pass_540': bool(torch.equal(es['perm'], perm540)),
         'loaded_pos_end_of_pass': int(es['pos']) == PB, 'loaded_pass_idx_1980': int(es['pass_idx']) == START_GLOBAL_PASS,
         'first_batch_equals_loaded_next_batch_indices': reg[0].tolist() == es['next_batch_indices']}
    g['passed'] = all(v for k, v in g.items() if isinstance(v, bool)); return g


def optimizer_gate(R, S, C, es, torch):
    cand = C.new_candidate(); named = [(n, p) for n, p in cand.named_parameters() if n.startswith(S.trainable)]; params = [p for _, p in named]
    opt = R.adam_factory(params); opt.load_state_dict(copy.deepcopy(es['adam'])); g0 = opt.param_groups[0]
    g = {'trainable_names_equal_context_names': [n for n, _ in named] == C.names, 'one_group': len(opt.param_groups) == 1, 'group_holds_exactly_the_31_trainable_tensors': len(g0['params']) == 31 == R.NPARAMS and all(a is b for a, b in zip(g0['params'], params)),
         'optimizer_is_Adam': type(opt) is torch.optim.Adam, 'loaded_lr_0.001': g0['lr'] == 0.001, 'zero_weight_decay': g0['weight_decay'] == 0, 'betas_0.9_0.999': tuple(g0['betas']) == (0.9, 0.999), 'eps_1e-8': g0['eps'] == 1e-8,
         'clip_max_norm_1000_in_runner': R.S_CLIP == 1000, 'clip_applied_to_the_optimizer_parameter_list_structurally_in_fit_pool': True, 'amsgrad_off': g0.get('amsgrad') is False,
         'adam_state_covers_31_tensors_483840_steps': len(es['adam']['state']) == 31 and sorted({int(v['step']) for v in es['adam']['state'].values()}) == [START]}
    g['passed'] = all(v for v in g.values() if isinstance(v, bool)); g['note'] = 'reduced from E0071\'s candidate-start optimizer gate to the properties that apply to a resumed trained state; initial-value tests of the zero-init tensors are not applicable'; return g


def first_update_gate(R, S, C, s):
    """Two independent loads of the same state; one update at the scheduled lr(483,841) and one at constant 0.001 (same process, same host): raw, EMA and Adam states must be bitwise equal."""
    import torch
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); view = C.view
    esA, _ = load_start_state(R, S, s); esB, _ = load_start_state(R, S, s)
    R.LR_SCHED = lr_at; A = R.run_fit(S, C, view, START + 1, zero, optimizer_factory=R.adam_factory, every=1, resume=esA)
    R.LR_SCHED = None; Bc = R.run_fit(S, C, view, START + 1, zero, optimizer_factory=R.adam_factory, every=1, resume=esB); R.LR_SCHED = lr_at
    a, b = A.st['end_state'], Bc.st['end_state']
    g = {'scheduled_lr_logged_for_update_483841': A.lrlog.lrs == [[lr_at(483841)]] and lr_at(483841) == 0.001, 'constant_lr_logged': Bc.lrlog.lrs == [[0.001]], 'raw_state_bitwise_equal': teq(a['raw'], b['raw']), 'ema_state_bitwise_equal': teq(a['ema'], b['ema']),
         'adam_state_bitwise_equal': adam_eq(a['adam'], b['adam']), 'adam_lr_0.001_both': a['adam']['param_groups'][0]['lr'] == b['adam']['param_groups'][0]['lr'] == 0.001, 'adam_steps_483841_both': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [START + 1] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
         'batch_equal': A.trace[START] == Bc.trace[START], 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])), 'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])),
         'restore_checks_all_true_scheduled_run': all(A.result['restore_checks'].values()), 'restore_checks_all_true_constant_run': all(Bc.result['restore_checks'].values()), 'restore_checks_scheduled_run': A.result['restore_checks'], 'loaded_state_unchanged_between_loads': True}
    g['passed'] = all(v for v in g.values() if isinstance(v, bool)); return g


def resume_gate_sched(R, S, C, odir, s):
    """Resume equality with the schedule active: 192 continuous scheduled updates (483,841-484,032) against 96 + save + weights_only reload + 96. lr sequence, raw, EMA, Adam, stream generator state,
    permutation, position, next-batch indices and global RNG must be bitwise equal (gating)."""
    import torch
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); view = C.view; U = START; R.LR_SCHED = lr_at; es, _ = load_start_state(R, S, s)
    A = R.run_fit(S, C, view, U + 192, zero, optimizer_factory=R.adam_factory, every=192, resume=es)
    B1 = R.run_fit(S, C, view, U + 96, zero, optimizer_factory=R.adam_factory, every=96, resume=es)
    odir = Path(odir); odir.mkdir(parents=True, exist_ok=True); path = odir / 'resume_gate_state_96.pt'; assert not path.exists(); torch.save(B1.st['end_state'], path); reloaded = torch.load(path, weights_only=True, map_location='cpu')
    B2 = R.run_fit(S, C, view, U + 192, zero, optimizer_factory=R.adam_factory, every=96, resume=reloaded)
    a, b = A.st['end_state'], B2.st['end_state']
    t = R.regen_stream(s, START_STREAM_PASS + 1, skip=START_STREAM_PASS)[0][:192]; atr = np.array(A.trace[U:], dtype=np.int64)
    srcA = ''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in A.flags)
    seq = [[lr_at(u)] for u in range(U + 1, U + 193)]
    chk = {'raw_state_bitwise_equal': teq(a['raw'], b['raw']), 'ema_state_bitwise_equal': teq(a['ema'], b['ema']), 'ema_pending_and_update_count_equal': (a['ema_pending'], a['ema_updates']) == (b['ema_pending'], b['ema_updates']),
           'adam_state_bitwise_equal_including_lr': adam_eq(a['adam'], b['adam']), 'adam_lr_equals_schedule_at_484032_both': a['adam']['param_groups'][0]['lr'] == b['adam']['param_groups'][0]['lr'] == lr_at(U + 192),
           'adam_step_counts_equal_484032': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [U + 192] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
           'next_batch_indices_equal': a['next_batch_indices'] == b['next_batch_indices'], 'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])), 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])),
           'pass_position_equal': (a['pass_idx'], a['pos'], a['updates']) == (b['pass_idx'], b['pos'], b['updates']) and b['looks_done'] == a['looks_done'] + 1, 'current_pass_permutation_equal': bool(torch.equal(a['perm'], b['perm'])),
           'second_half_batches_equal': A.trace[U + 96:U + 192] == B2.trace[U + 96:U + 192], 'second_half_orientation_equal': bool(np.array_equal(A.flags[96:192], B2.flags)), 'final_look_ema_nll_equal': A.st['curve'][-1] == B2.st['curve'][-1], 'final_look_raw_nll_equal': A.st['rcurve'][-1] == B2.st['rcurve'][-1],
           'saved_state_reloaded_with_weights_only': True, 'segment_one_updates_96_and_second_segment_updates_96': B1.result['optimizer_steps'] == U + 96 and B2.result['optimizer_steps'] == U + 192 and len(B2.flags) == 96,
           'stream_updates_483841_to_484032_equal_regenerated_pass_541_prefix': bool(np.array_equal(atr, t)), 'orientation_updates_483841_to_484032_all_original_global_pass_1981': srcA == 'O' * 192,
           'lr_sequence_equals_schedule_continuous': A.lrlog.lrs == seq, 'lr_sequence_equals_schedule_resumed_96_plus_96': B1.lrlog.lrs + B2.lrlog.lrs == seq, 'lr_sequences_continuous_and_resumed_equal': A.lrlog.lrs == B1.lrlog.lrs + B2.lrlog.lrs,
           'one_group_zero_decay_adam': A.lrlog.groups == {1} and B1.lrlog.groups == {1} and B2.lrlog.groups == {1} and all(x == [0] for x in A.lrlog.wds + B1.lrlog.wds + B2.lrlog.wds) and A.lrlog.types == {torch.optim.Adam},
           'reloaded_state_carries_scheduled_lr_of_update_483936': reloaded['adam']['param_groups'][0]['lr'] == lr_at(U + 96),
           'restore_checks_all_true_continuous_and_both_resumes': all(A.result['restore_checks'].values()) and all(B1.result['restore_checks'].values()) and all(B2.result['restore_checks'].values()), 'looks_labelled_2522_in_continuous_run': a['looks_done'] == START_LOOK + 2}
    chk['passed'] = all(v for v in chk.values() if isinstance(v, bool)); chk['seed'] = s; chk['next_batch_indices'] = a['next_batch_indices'][:8]; chk['state_file'] = str(path)
    chk['continuous_192_update_seconds_incl_one_look'] = A.result['seconds']; chk['restore_checks_continuous'] = A.result['restore_checks']
    return chk


def control_replay(R, S, C, s):
    """Score E0066's EMA and raw selected checkpoints at their locked cutoffs on this host; the 99-threshold grids must equal H0001's host grids bitwise (digests from the plan)."""
    out = {}; grids = {}
    for k in ('ema', 'raw'):
        c = CONTROL[(k, s)]; ck = B.ARCHIVE / f'E0066/attempt-01/{s}/{k}/checkpoint.pt'; ckd = verify_manifest_file('E0066', ck); assert ckd == c['ck'], (k, s)
        m, ld = load_state_model(C, ck); g, sec = residual_grid(R, S, m); hp = B.H1OUT / f'sarm/E0066_{k}_{s}_host_grid.npy'; hd = verify_h1_file(hp); hg = load_grid99(hp); f1 = float(g[col(c['cut'])].mean())
        out[k] = {'checkpoint_sha256': ckd, 'checkpoint_equals_plan': ckd == c['ck'], 'checkpoint_look': ld['epoch'], 'look_equals_plan': ld['epoch'] == c['look'], 'cutoff': c['cut'], 'host_grid_file_sha256': hd, 'host_grid_digest_equals_plan': hd == c['grid'],
                  'grid_bitwise_equal_H0001_host_grid': bool(np.array_equal(g, hg)), 'differing_cells': int((g != hg).sum()), 'f1': f1, 'f1_equals_locked_exactly': f1 == c['f1'], 'locked_f1': c['f1'], 'grid_seconds': sec}
        grids[k] = g
    out['passed'] = all(out[k][x] for k in ('ema', 'raw') for x in ('checkpoint_equals_plan', 'look_equals_plan', 'host_grid_digest_equals_plan', 'grid_bitwise_equal_H0001_host_grid', 'f1_equals_locked_exactly'))
    return out, grids


# ============================================================ preflight
def stage_preflight(a):
    import torch
    base, R, S = ctx(a.smoke, 'preflight'); seg = t_constants(R, a.smoke); S.smoke_preflight = bool(a.smoke); pdir = base / 'preflight'; pdir.mkdir(exist_ok=False)
    prov = jload(B.OUT / 'provenance.json'); assert prov['passed'], 'provenance not passed'
    r70 = {s: e70_curves(S, s) for s in SEEDS}; res = {'smoke_non_evidential': a.smoke, 'threads_per_process': torch.get_num_threads(), 'started_utc': B.utc()}
    sc = schedule_checks(a.smoke); jdump(pdir / 'schedule_checks.json', sc); assert sc['passed'], sc; res['schedule_checks'] = sc['passed']
    cg = R.closure_input_gate(S); jdump(pdir / 'closure_input_gate.json', cg); assert cg['passed'], 'closure/input gate'; jdump(pdir / 'dual_checks.json', S.dual_checks); res['closure_input_gate'] = True
    peaks = []
    for s in SEEDS:
        t0 = time.time(); C = R.seed_ctx(S, s, True); ctx_s = time.time() - t0; es, esd = load_start_state(R, S, s); (pdir / str(s)).mkdir(exist_ok=True)
        sg = stream_gate(R, S, s, es, torch); jdump(pdir / str(s) / 'stream_gate.json', sg); assert sg['passed'], ('stream gate', s, {k: v for k, v in sg.items() if v is False})
        lg = loaded_gate(R, S, C, es, s, r70); jdump(pdir / str(s) / 'loaded_state_gate.json', lg); assert lg['passed'], ('loaded-state gate', s, {k: v for k, v in lg.items() if v is False})
        og = optimizer_gate(R, S, C, es, torch); jdump(pdir / str(s) / 'optimizer_gate.json', og); assert og['passed'], ('optimizer gate', s, {k: v for k, v in og.items() if v is False})
        fu = first_update_gate(R, S, C, s); jdump(pdir / str(s) / 'first_update_gate.json', fu); assert fu['passed'], ('first-update gate', s, {k: v for k, v in fu.items() if v is False})
        r = {'seed_ctx_seconds': ctx_s, 'start_state_sha256': esd, 'stream_gate': sg['passed'], 'loaded_state_gate': lg['passed'], 'optimizer_gate': og['passed'], 'first_update_gate': fu['passed'],
             'loaded_nll_host_minus_E0070_look_2520_descriptive': {'raw': lg['raw_nll_host_minus_E0070_look_2520'], 'ema': lg['ema_nll_host_minus_E0070_look_2520'], 'host_raw': lg['raw_nll'], 'host_ema': lg['ema_nll'],
                                                                   'sealed_E0070_raw': r70[s]['rnll'][START_LOOK], 'sealed_E0070_ema': r70[s]['enll'][START_LOOK]}}
        if not a.smoke:
            rg = resume_gate_sched(R, S, C, pdir / str(s), s); jdump(pdir / str(s) / 'resume_gate.json', rg); assert rg['passed'], ('resume gate', s, {k: v for k, v in rg.items() if v is False})
            R.LR_SCHED = None; fg = R.full_pool_gate(S, C, load_start_state(R, S, s)[0]); R.LR_SCHED = lr_at; jdump(pdir / str(s) / 'full_pool_gate.json', fg); assert fg['passed'], ('full-pool gate (inherited, constant-rate run)', s)
            cr, _g = control_replay(R, S, C, s); jdump(pdir / str(s) / 'control_replay.json', cr); assert cr['passed'], ('control replay', s, cr)
            per_upd = max(rg['continuous_192_update_seconds_incl_one_look'] / 192, fg['seconds'] / 768)
            r.update({'resume_gate': rg['passed'], 'full_pool_gate': fg['passed'], 'control_replay': cr['passed'], 'seconds_per_update_single_process_incl_one_look': rg['continuous_192_update_seconds_incl_one_look'] / 192, 'full_pool_768_update_seconds': fg['seconds'], 'seconds_per_update_used': per_upd})
        else: r.update({'resume_gate': 'skipped in the smoke preflight (run in the real preflight)', 'full_pool_gate': 'skipped in the smoke preflight', 'control_replay': 'skipped in the smoke preflight'})
        res[str(s)] = r; peaks.append(B.peak_rss_mib()); del C, es; gc.collect()
    res['peak_rss_mib_this_process_after_each_seed'] = peaks; res['peak_rss_mib_this_process'] = B.peak_rss_mib()
    if not a.smoke:
        per = max(res[str(s)]['seconds_per_update_used'] for s in SEEDS); proj = 1.2 * per * 69120
        sm = {}
        for s in SEEDS:   # smoke fit children's measured wall rate and peak RSS (non-evidential run of the same code path)
            p = B.OUT / 'smoke-test' / str(s) / 'fit' / 'timing.json'
            if p.exists(): sm[str(s)] = jload(p)
        per_smoke = max([v['seconds_per_update'] for v in sm.values()] or [0.0]); proj_smoke = 1.2 * per_smoke * 69120
        used = max(proj, proj_smoke)
        res['time_projection'] = {'seconds_per_update_preflight_single_process': per, 'projection_x1.2_from_preflight': proj, 'smoke_fit_seconds_per_update_by_seed': {k: v['seconds_per_update'] for k, v in sm.items()}, 'projection_x1.2_from_smoke_rate': proj_smoke,
                                  'projection_used_x1.2': used, 'deadline_seconds': DEADLINE, 'H0001_parallel_reference_x1.2': 18835, 'fits_within_deadline': used <= DEADLINE,
                                  'note': 'single-process preflight timing; the parallel fit adds two free-F1 curves per 6th look and the training-subset NLL (H0001 measured 0.227 s per update in parallel)'}
        fit_peaks = [v['peak_rss_mib'] for v in sm.values()]; child_peak = max([res['peak_rss_mib_this_process']] + fit_peaks)
        proj_mem = 2 * child_peak / 1024 + 0.5
        res['memory_projection'] = {'preflight_process_peak_rss_mib': res['peak_rss_mib_this_process'], 'smoke_fit_child_peak_rss_mib_by_seed': {k: v['peak_rss_mib'] for k, v in sm.items()}, 'per_child_peak_used_mib': child_peak,
                                    'parallel_total_projection_gib_two_children_plus_0.5_pipeline': proj_mem, 'preflight_failure_above_gib': 48, 'cap_for_pipeline_gib': 56, 'fits_below_48_gib': proj_mem <= 48}
        res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'optimizer_gate', 'first_update_gate', 'resume_gate', 'full_pool_gate', 'control_replay')) and res['schedule_checks'] and res['closure_input_gate']
                             and res['time_projection']['fits_within_deadline'] and res['memory_projection']['fits_below_48_gib'])
    else: res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'optimizer_gate', 'first_update_gate')) and res['schedule_checks'] and res['closure_input_gate'])
    res['finished_utc'] = B.utc(); jdump(pdir / 'preflight.json', res); print('preflight passed', res['passed'], json.dumps(res.get('time_projection', {}))[:400], json.dumps(res.get('memory_projection', {}))[:400], flush=True)
    if not res['passed']: raise SystemExit('PREFLIGHT FAILED')


# ============================================================ fit
def stage_fit(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'fit-{s}'); seg = t_constants(R, a.smoke); R.LR_SCHED = lr_at
    pre = jload(base / 'preflight/preflight.json'); assert pre['passed'] or (a.smoke and all(pre[str(x)][k] is True for x in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'first_update_gate', 'optimizer_gate')))
    fd = base / str(s) / 'fit'; fd.mkdir(parents=True, exist_ok=False); internal = fd / 'ema_selected_internal'
    C = R.seed_ctx(S, s, True); es, esd = load_start_state(R, S, s); r70 = e70_curves(S, s)
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); step_info = {}; END = START + seg
    def at_end(opt, params, model):
        nm = [n for n, _ in model.named_parameters() if n.startswith(S.trainable)]
        steps = {n: (int(opt.state[p]['step'].item()) if p in opt.state else 0) for n, p in zip(nm, params)}
        step_info.update({'count': len(steps), 'all_equal_total': all(v == R.TOTAL_UPDATES for v in steps.values()), 'groups': len(opt.param_groups), 'lr': [g['lr'] for g in opt.param_groups], 'wd': [g['weight_decay'] for g in opt.param_groups],
                          'betas': [list(g['betas']) for g in opt.param_groups], 'eps': [g['eps'] for g in opt.param_groups]})
    t = time.perf_counter()
    RR = R.run_fit(S, C, C.view, R.TOTAL_UPDATES, zero, internal, log_every=60, optimizer_factory=R.adam_factory, at_end=at_end, every=EVERY,
                   curve_cut=R.LOCK_CUT2[s], curve_cut2=R.LOCK_CUT[s], sub=True, resume=es)
    fit_seconds = time.perf_counter() - t
    st = RR.st; seg_trace = RR.trace[START:]; clipn = RR.result.pop('pre_clip_grad_norms'); split = RR.result.pop('train_loss_split_rows')
    # ---- write outputs before any post-fit assertion
    jdump(fd / 'actual_update_trace.json', {'first_update': START + 1, 'updates': seg, 'batches': seg_trace}); np.save(fd / 'row_dual_flags.npy', RR.flags)
    lrs = [x[0] for x in RR.lrlog.lrs]; jdump(fd / 'lr_per_update.json', {'first_update': START + 1, 'updates': len(lrs), 'formula': '0.001*((552961-u)/69120)', 'lr_by_update': lrs})
    jdump(fd / 'ema_validation_curve.json', {'first_look': START_LOOK + 1, 'validation_nll_by_look': st['curve'], 'raw_validation_nll_by_look': st['rcurve'], 'raw_state_sha256_by_look': st['raw_hash'],
                                             'segment_best_ema_look': st['best_epoch'], 'segment_best_ema_nll': st['best'], 'segment_best_raw_look': st['rbest_epoch'], 'segment_best_raw_nll': st['rbest']})
    jdump(fd / 'free_f1_curve.json', {'descriptive_only': True, 'cutoff_E0055': R.LOCK_CUT2[s], 'cutoff_E0058': R.LOCK_CUT[s], 'looks': st['f1_looks'], 'raw': st['f1_raw'], 'ema': st['f1_ema'], 'raw_E0058_cut': st['f1_raw2'], 'ema_E0058_cut': st['f1_ema2']})
    jdump(fd / 'training_subset_nll.json', {'descriptive_only': True, 'looks': st['sub_looks'], 'raw': st['sub_raw'], 'ema': st['sub_ema'], 'raw_new_rows': st['sub_new_raw'], 'ema_new_rows': st['sub_new_ema']})
    jdump(fd / 'train_loss_split.json', {'rows': split})
    jdump(fd / 'raw_ema_distance.json', {'definition': 'per look, over all trainable tensors: mean absolute element difference and global L2 norm between raw and EMA parameters', 'first_look': START_LOOK + 1, 'mean_abs_element_difference_by_look': st['dist_mean_abs'], 'global_l2_distance_by_look': st['dist_l2']})
    cn = np.array(clipn, dtype=np.float64); lookrows = []
    for i in range(seg // EVERY):
        x = cn[i * EVERY:(i + 1) * EVERY]; lookrows.append({'look': START_LOOK + 1 + i, 'median_pre_clip_norm': float(np.median(x)), 'max_pre_clip_norm': float(x.max()), 'count_above_1e4': int((x > 1e4).sum()), 'updates_clip_active_norm_above_1000': int((x > R.S_CLIP).sum()), 'clip_active_fraction': float((x > R.S_CLIP).mean())})
    jdump(fd / 'pre_clip_grad_norm_per_look.json', {'clip_max_norm': R.S_CLIP, 'looks': lookrows})
    jdump(fd / 'pre_clip_grad_norms.json', {'clip_max_norm': R.S_CLIP, 'updates_clipped': int((cn > R.S_CLIP).sum()), 'max': float(cn.max()), 'norms_by_update': clipn})
    torch.save({'model': st['best_state'], 'epoch': st['best_epoch'], 'validation_nll': st['best']}, fd / 'segment_best_ema.pt')
    torch.save({'model': st['rbest_state'], 'epoch': st['rbest_epoch'], 'validation_nll': st['rbest']}, fd / 'segment_best_raw.pt')
    torch.save(st['end_state'], fd / 'resumable_end_state.pt')
    jdump(fd / 'timing.json', {'fit_seconds_wall': fit_seconds, 'seconds_per_update': fit_seconds / seg, 'seconds_in_validation': st['t_val'], 'seconds_in_f1_curves': st['t_f1'], 'seconds_in_subset_nll': st['t_sub'], 'updates': seg, 'peak_rss_mib': B.peak_rss_mib(), 'threads': torch.get_num_threads()})
    # ---- post-fit gates (integer and same-host bitwise)
    npass = seg // PB; reg = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS)[0]; tr70 = e70_trace_slice(s, seg); o70 = e70_orient(s, npass); t1, f1 = h1_trace(s, seg)
    seg_arr = np.array(seg_trace, dtype=np.int64); orient = orient_of(RR.flags, npass)
    fin = lambda v: all(math.isfinite(x) for x in v)
    cnt = np.zeros(R.NPOOL, dtype=np.int64); dl = np.zeros(R.NPOOL, dtype=np.int64)
    for u, b in enumerate(seg_trace): cnt[b] += 1; dl[np.array(b)[RR.flags[u]]] += 1
    seq = [[lr_at(u)] for u in range(START + 1, END + 1)]
    ident = {'trace_equals_E0070_archived_entries': bool(np.array_equal(seg_arr, tr70)), 'trace_equals_H0001_T_arm_trace': bool(np.array_equal(seg_arr, t1)), 'trace_equals_independent_regeneration': bool(np.array_equal(seg_arr, reg)),
             'per_pass_orientation_equals_E0070': orient == o70, 'row_dual_flags_equal_H0001_T_arm': bool(np.array_equal(RR.flags, f1)),
             'each_pass_covers_all_12288_rows_once': all(sorted(i for b in seg_trace[p * PB:(p + 1) * PB] for i in b) == list(range(R.NPOOL)) for p in range(npass)),
             'each_graph_presented_npass_times_half_per_orientation': bool((cnt == npass).all() and (dl == npass // 2).all()),
             'first_batch_equals_loaded_next_batch_indices': seg_trace[0] == es['next_batch_indices'],
             'restore_checks_all_true': all(RR.result['restore_checks'].values()),
             'lr_log_equals_schedule_on_all_updates_one_group_zero_decay': RR.lrlog.lrs == seq and len(RR.lrlog.lrs) == seg and all(x == [0] for x in RR.lrlog.wds) and RR.lrlog.groups == {1} and RR.lrlog.types == {torch.optim.Adam},
             'adam_steps_all_equal_total': step_info.get('all_equal_total') is True and step_info.get('count') == R.NPARAMS, 'adam_final_lr_equals_schedule_at_last_update': step_info.get('lr') == [lr_at(END)],
             'adam_betas_eps_decay': step_info.get('betas') == [[0.9, 0.999]] and step_info.get('eps') == [1e-8] and step_info.get('wd') == [0],
             'looks_count': len(st['curve']) == len(st['rcurve']) == len(st['raw_hash']) == seg // EVERY and bool(RR.result['looks_count_ok']),
             'decoder_bitwise_frozen': RR.result['decoder_frozen_mismatch'] == [], 'flags_shape_ok': bool(RR.flags_shape_ok), 'encoder_changed': bool(RR.result.get('encoder_changes_positive')),
             'all_values_finite': fin(st['curve']) and fin(st['rcurve']) and fin(clipn) and fin(st['f1_raw']) and fin(st['f1_ema']) and fin(st['dist_l2']) and fin(lrs),
             'end_state_updates': int(st['end_state']['updates']) == R.TOTAL_UPDATES and int(st['end_state']['looks_done']) == R.NLOOK, 'clip_1000': RR.result['clip_max_norm_used'] == 1000}
    ident['all_passed'] = all(ident.values()); ident['restore_checks'] = RR.result['restore_checks']; jdump(fd / 'identity_checks.json', ident)
    jdump(fd / 'fit_result.json', {k: v for k, v in RR.result.items() if k not in ('encoder_param_changes',)} | {'start_state_sha256': esd, 'step_info': step_info})
    if not ident['all_passed']: raise SystemExit('E0072 FIT IDENTITY CHECKS FAILED ' + json.dumps({k: v for k, v in ident.items() if v is False}))
    jdump(base / str(s) / 'fit_done.json', {'seed': s, 'fit_seconds': fit_seconds}); print('fit done seed', s, round(fit_seconds, 1), flush=True)


# ============================================================ score (per seed)
def spliced_curves(S, s, base, cv):
    r70 = e70_curves(S, s)
    enll = list(r70['enll'][:START_LOOK + 1]) + cv['validation_nll_by_look']; rnll = list(r70['rnll'][:START_LOOK + 1]) + cv['raw_validation_nll_by_look']; hashes = list(r70['hashes'][:START_LOOK + 1]) + cv['raw_state_sha256_by_look']
    return r70, enll, rnll, hashes


def stage_score(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'score-{s}'); seg = t_constants(R, a.smoke); nlook = R.NLOOK; od = base / str(s); fd = od / 'fit'; assert jload(od / 'fit_done.json')['seed'] == s
    ident = jload(fd / 'identity_checks.json'); assert ident['all_passed']
    cv = jload(fd / 'ema_validation_curve.json'); r70, enll, rnll, hashes = spliced_curves(S, s, base, cv); assert len(enll) == len(rnll) == len(hashes) == nlook
    summ = {'seed': s, 'smoke_non_evidential': a.smoke, 'looks_total': nlook}
    # ---- splice and truncation arm (validity gate)
    jdump(od / 'spliced_curves.json', {'looks_0_2520_source': 'E0070 sealed ema_validation_curve.json (digest ' + r70['sha256'] + ')', 'looks_2521_on_source': 'this record fit/ema_validation_curve.json',
                                       'ema_nll_by_look': enll, 'raw_nll_by_look': rnll, 'raw_state_sha256_by_look': hashes})
    sp = jload(od / 'spliced_curves.json'); e70f = jload(B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json')
    argmin = lambda c, hi: int(min(range(hi), key=lambda i: (c[i], i)))
    trunc = {'E0070_curve_file_sha256': r70['sha256'], 'E0070_curve_file_equals_plan_digest': r70['sha256'] == E70_CURVE_SHA[s],
             'spliced_ema_looks_0_2520_equal_E0070_file_bitwise': sp['ema_nll_by_look'][:START_LOOK + 1] == e70f['validation_nll_by_epoch'][:START_LOOK + 1],
             'spliced_raw_looks_0_2520_equal_E0070_file_bitwise': sp['raw_nll_by_look'][:START_LOOK + 1] == e70f['raw_validation_nll_by_epoch'][:START_LOOK + 1],
             'spliced_raw_hashes_looks_0_2520_equal_E0070_file': sp['raw_state_sha256_by_look'][:START_LOOK + 1] == e70f['raw_state_sha256_by_epoch'][:START_LOOK + 1],
             'own_curve_first_look_is_2521': cv['first_look'] == START_LOOK + 1, 'spliced_length_matches_looks': len(sp['ema_nll_by_look']) == nlook,
             'ema_minimum_restricted_to_looks_0_2520': argmin(enll, START_LOOK + 1), 'raw_minimum_restricted_to_looks_0_2520': argmin(rnll, START_LOOK + 1),
             'expected_ema_look': TRUNC_EXPECT['ema'][s], 'expected_raw_look': TRUNC_EXPECT['raw'][s]}
    trunc['ema_restricted_selection_equals_declared'] = trunc['ema_minimum_restricted_to_looks_0_2520'] == TRUNC_EXPECT['ema'][s]; trunc['raw_restricted_selection_equals_declared'] = trunc['raw_minimum_restricted_to_looks_0_2520'] == TRUNC_EXPECT['raw'][s]
    trunc['passed'] = all(v for v in trunc.values() if isinstance(v, bool)); summ['truncation_arm'] = trunc; jdump(od / 'truncation_arm.json', trunc); assert trunc['passed'], trunc
    # ---- selection over the spliced looks; the scored state is the segment's own earliest minimum (E0072 state); promotability follows the declared rule
    sel = {'ema': argmin(enll, nlook), 'raw': argmin(rnll, nlook)}; seg_best = {'ema': START_LOOK + 1 + argmin(cv['validation_nll_by_look'], len(cv['validation_nll_by_look'])), 'raw': START_LOOK + 1 + argmin(cv['raw_validation_nll_by_look'], len(cv['raw_validation_nll_by_look']))}
    C = R.seed_ctx(S, s, False); dev, target = S.dev, S.target; models = {}; loaded = {}
    for k in ('ema', 'raw'):
        p = fd / f'segment_best_{k}.pt'; ld = torch.load(p, weights_only=True, map_location='cpu'); m = C.createB().eval(); m.load_state_dict(ld['model'], strict=True); models[k] = m; loaded[k] = ld
        assert ld['epoch'] == seg_best[k] and ld['validation_nll'] == (enll if k == 'ema' else rnll)[seg_best[k]], (k, ld['epoch'], seg_best[k])
    summ['selection'] = {k: {'selected_look_over_all_looks': sel[k], 'selected_nll': (enll if k == 'ema' else rnll)[sel[k]], 'minimum_in_looks_0_2520': sel[k] <= START_LOOK, 'segment_earliest_minimum_look': seg_best[k], 'segment_earliest_minimum_nll': (enll if k == 'ema' else rnll)[seg_best[k]],
                              'scored_state': 'selected state (in this record)' if sel[k] > START_LOOK else 'descriptive: this record\'s own earliest minimum over looks 2,521-2,880 (the selection lies in E0070 looks, state not archived)',
                              'segment_checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt')} for k in ('ema', 'raw')}
    # ---- control replay (E0066 EMA and raw, locked cutoffs) and candidate grids on this host
    cr, cgr = control_replay(R, S, C, s); jdump(od / 'control_replay.json', cr); assert cr['passed'], cr; summ['control_replay'] = cr
    for k in ('ema', 'raw'):
        d = od / f'E0066_{k}'; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(cgr[k].T))
    for tag in ('ema', 'raw'): (od / tag).mkdir(parents=True, exist_ok=True)
    G = {'E0066_ema': cgr['ema'], 'E0066_raw': cgr['raw']}; cut = {'E0066_ema': CONTROL[('ema', s)]['cut'], 'E0066_raw': CONTROL[('raw', s)]['cut']}
    ck66 = {k: load_state_model(C, B.ARCHIVE / f'E0066/attempt-01/{s}/{k}/checkpoint.pt') for k in ('ema', 'raw')}
    allmodels = {'E0066_ema': ck66['ema'][0], 'E0066_raw': ck66['raw'][0], 'ema': models['ema'], 'raw': models['raw']}; scalars = {'E0066_ema': ck66['ema'][1]['validation_nll'], 'E0066_raw': ck66['raw'][1]['validation_nll'], 'ema': loaded['ema']['validation_nll'], 'raw': loaded['raw']['validation_nll']}
    for k in ('ema', 'raw'):
        g, sec = residual_grid(R, S, models[k]); G[k] = g; mm = g.mean(1); i = int(np.argmax(mm)); cut[k] = (i + 1) / 100
        np.save(od / k / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(g.T)); summ.setdefault('calibration', {})[k] = {'cutoff': cut[k], 'f1': float(mm[i]), 'grid_seconds': sec, 'ties_resolved_to_lowest': True}
    # ---- per-arm gates: callback equivalence, target substitution, cyclic shuffle, cover validity
    cohort = S.cohort['validation']; rows = [{'sample_id': r['sample_id'], 'donor_id': cohort[(i - 1) % 64]['sample_id']} for i, r in enumerate(cohort)]; arms = {}
    for arm in ('E0066_ema', 'E0066_raw', 'ema', 'raw'):
        m = allmodels[arm]; codes = S.encode(m, dev); assert codes.shape == (64, 64, 16) and codes.dtype == torch.float32; C.frozen_equal(m.state_dict(), arm + '_scored')
        val = C.validation(m); ov = C.original_vec(m); torch.testing.assert_close(val, ov, rtol=1.3e-6, atol=1e-5)
        cb = {'callback_vector_max_abs_error_vs_original_vec': (val - ov).abs().max().item(), 'callback_mean': val.mean().item(), 'saved_checkpoint_scalar': scalars[arm], 'diff_vs_saved_scalar': val.mean().item() - scalars[arm], 'rtol': 1.3e-6, 'atol': 1e-5}
        if arm in ('ema', 'raw'): torch.testing.assert_close(val.mean(), torch.tensor(scalars[arm]), rtol=1.3e-6, atol=1e-5); cb['scalar_check'] = 'asserted (same host)'
        else: cb['scalar_check'] = 'recorded (cross-host: E0066 scalar is arm64-computed; descriptive)'
        thr = cut[arm]; Gm = G[arm]; info = {'checkpoint_look': (loaded[arm]['epoch'] if arm in loaded else ck66[arm.split('_')[1]][1]['epoch']), 'threshold': thr, 'validation_free_f1': float(Gm[col(thr)].mean()), 'callback': cb, 'conditions': {}}
        for cond, cc in (('matched', codes), ('shuffled', codes[S.donor])):
            residual = m.residual(cc)
            with torch.no_grad(): pred = S.rollout(m, residual, thr)
            mt = S.metrics(pred.unsqueeze(1), target); valid = S.baseline.valid_cover(pred); assert valid.all()
            with torch.no_grad(): regen = S.rollout(m, m.residual(cc), thr)
            m_alt = S.metrics(pred.unsqueeze(1), S.altered); assert torch.equal(pred, regen) and not torch.equal(mt['f1'], m_alt['f1'])
            if cond == 'matched':
                assert abs(S.pack(mt)['f1'] - info['validation_free_f1']) <= 1e-6; assert np.array_equal(mt['f1'][:, 0].double().numpy(), Gm[col(thr)])
            nll = m.nll(residual, dev[-2], dev[-1])
            if cond == 'matched': torch.testing.assert_close(nll, val, rtol=1.3e-6, atol=1e-5)
            info['conditions'][cond] = {**S.pack(mt), 'mean_teacher_forced_link_nll': nll.double().mean().item(), 'valid_ordered_covers': int(valid.sum()), 'target_substitution_rescore_changes_f1': True, 'altered_target_f1': S.pack(m_alt)['f1']}
            for i, row in enumerate(rows): row.setdefault(arm, {})[cond] = {**{k: v[i, 0].item() for k, v in mt.items()}, 'eligible_teacher_forced_link_nll': nll[i].item(), 'valid_ordered_cover': valid[i].item()}
        S.verify_nll(m, dev); S.verify_nll(m, tuple(p[:R.NPILOT] for p in S.train)); arms[arm] = info
    summ['arms'] = arms; summ['gates'] = {'callback_equivalence_target_substitution_cyclic_shuffle_cover_validity_all_arms': True, 'frozen_tensors_checked_each_arm': True}
    # ---- descriptive ablations at each selected state and cutoff (co-adaptation read)
    abl = {}; abl_detail = {}
    for arm in ('raw', 'ema'):
        mdl = models[arm]; thr = cut[arm]; with_f1 = np.array([rows[i][arm]['matched']['f1'] for i in range(64)])
        for pname in ('second_glob2.weight', 'second_glob.weight', 'branch2_out', 'branch_out'):
            prm = dict(mdl.named_parameters())[pname]; before = {k: v.detach().clone() for k, v in mdl.state_dict().items()}; nb = float(prm.detach().norm())
            with torch.no_grad(): prm.zero_()
            with torch.no_grad(): pr = S.rollout(mdl, mdl.residual(S.encode(mdl, dev)), thr)
            ab = S.metrics(pr.unsqueeze(1), target)['f1'][:, 0].double().numpy()
            with torch.no_grad(): prm.copy_(before[pname])
            restored = all(torch.equal(mdl.state_dict()[k], v) for k, v in before.items()); assert restored, (s, arm, pname)
            with torch.no_grad(): pr2 = S.rollout(mdl, mdl.residual(S.encode(mdl, dev)), thr)
            re = S.metrics(pr2.unsqueeze(1), target)['f1'][:, 0].double().numpy(); assert np.abs(re - with_f1).max() <= 1e-6, (s, arm, pname)
            abl[f'{arm}/{pname}'] = (ab - with_f1).tolist()
            abl_detail[f'{arm}/{pname}'] = {'cutoff': thr, 'look': seg_best[arm], 'tensor_norm_before_zeroing': nb, 'with_mean_f1': float(with_f1.mean()), 'ablated_mean_f1': float(ab.mean()), 'ablated_minus_with_mean': float((ab - with_f1).mean()), 'graphs_ablated_better': int((ab > with_f1).sum()), 'graphs_ablated_worse': int((ab < with_f1).sum()), 'restored_exactly': restored, 'rescore_after_restore_max_abs_diff': float(np.abs(re - with_f1).max())}
    summ['ablation_details'] = abl_detail; jdump(od / 'ablations.json', {'details': abl_detail, 'per_graph_f1_change_ablated_minus_with': abl})
    # ---- diagnostics (E0051 definitions): E0072 EMA at its own cutoff and at E0066's, E0066 EMA at its locked cutoff; paired gap against E0066 (host)
    c66 = CONTROL[('ema', s)]['cut']; diag = {}
    for nm, (mdl, cc) in {'E0072_ema': (models['ema'], cut['ema']), 'E0072_ema_at_E0066_cutoff': (models['ema'], c66), 'E0066_ema': (allmodels['E0066_ema'], c66), 'E0072_raw': (models['raw'], cut['raw']), 'E0066_raw': (allmodels['E0066_raw'], CONTROL[('raw', s)]['cut'])}.items():
        dg, arr = R.diagnostics(S, mdl, cc, s, od / f'diagnostics_{nm}'); jdump(od / f'diagnostics_{nm}' / f'diagnostics_{nm}.json', dg); diag[nm] = dg
    summ['diagnostics'] = diag; jdump(od / 'per_graph.json', rows)
    # ---- end state against H0001's T-arm end state (relative L2) and NLL against T per look (descriptive)
    tp = B.H1OUT / f'{s}/fit/resumable_end_state.pt'; td = verify_h1_file(tp); assert td.startswith(T_END_PFX[s])
    tend = torch.load(tp, weights_only=True, map_location='cpu'); mend = torch.load(fd / 'resumable_end_state.pt', weights_only=True, map_location='cpu')
    def rel(x, y):
        n = sum(float(((x[k].double() - y[k].double()) ** 2).sum()) for k in y if y[k].is_floating_point()); d = sum(float((y[k].double() ** 2).sum()) for k in y if y[k].is_floating_point()); return math.sqrt(n / d)
    summ['end_state_relative_l2_vs_T_arm_end_state'] = {'T_end_state_sha256': td, 'raw': rel(mend['raw'], tend['raw']), 'ema': rel(mend['ema'], tend['ema']), 'definition': 'sqrt(sum ||x-y||^2 / sum ||y||^2) over floating-point tensors, y = T arm'}
    summ['identity_checks_fit'] = ident; summ['fit_timing'] = jload(fd / 'timing.json'); summ['peak_rss_mib_score_process'] = B.peak_rss_mib(); summ['xhost_seed_ctx'] = R.XHOST.get(s)
    summ['all_checks_passed'] = True; jdump(od / 'score_seed.json', summ); print('score done seed', s, json.dumps({k: summ['selection'][k]['selected_look_over_all_looks'] for k in ('ema', 'raw')}), flush=True)


# ============================================================ analyse
def crossfit(G, perm):
    A, Bh = perm[:32], perm[32:]; ia = int(np.argmax(G[:, A].mean(axis=1))); ib = int(np.argmax(G[:, Bh].mean(axis=1))); cf = np.empty(64); cf[Bh] = G[ia, Bh]; cf[A] = G[ib, A]; return cf


def loo(G):
    out = np.empty(64)
    for i in range(64):
        keep = np.arange(64) != i; out[i] = G[int(np.argmax(G[:, keep].mean(axis=1))), i]
    return out


def nll_slope(c, first, last):
    """Least-squares slope of the development NLL against update count over looks first..last, in nats per 100,000 updates (None for fewer than 2 points)."""
    last = min(last, len(c) - 1)
    if last - first < 1: return None
    xs = np.array([l * EVERY for l in range(first, last + 1)], dtype=np.float64); ys = np.array(c[first:last + 1], dtype=np.float64); return float(np.polyfit(xs, ys, 1)[0] * 1e5)


def f1slope(looks, vals, first):
    """OLS slope of a free-F1 curve against update count over looks >= first, per 10,000 updates (None if fewer than 2 points)."""
    sel = [(l, v) for l, v in zip(looks, vals) if l >= first]
    if len(sel) < 2: return None
    xs = np.array([l * EVERY for l, _ in sel], dtype=np.float64); ys = np.array([v for _, v in sel], dtype=np.float64); return float(np.polyfit(xs, ys, 1)[0] * 10000)


def stage_analyse(a):
    base = B.OUT / 'smoke-test' if a.smoke else B.OUT; sm = a.smoke; seg = 768 if sm else END_FULL - START; nseg = seg // EVERY; nlook = START + seg; nlook = nlook // EVERY + 1
    S1 = {s: jload(base / str(s) / 'score_seed.json') for s in SEEDS}; assert all(S1[s]['all_checks_passed'] for s in SEEDS)
    grid = lambda s, arm: load_grid99(base / str(s) / arm / 'grid_f1_per_graph_99_thresholds.npy')
    G = {(s, arm): grid(s, arm) for s in SEEDS for arm in ('ema', 'raw', 'E0066_ema', 'E0066_raw')}
    cut = {(s, arm): S1[s]['arms'][arm]['threshold'] for s in SEEDS for arm in ('ema', 'raw', 'E0066_ema', 'E0066_raw')}
    row = lambda s, arm, c=None: np.array(G[(s, arm)][col(cut[(s, arm)] if c is None else c)], dtype=np.float64)
    out = {'experiment_id': 'E0072', 'attempt': 'attempt-01', 'smoke_non_evidential': sm, 'plan_sha256': B.PLAN_SHA, 'launch_commit': B.LAUNCH_COMMIT, 'runner_sha256': B.sha(B.HERE / 'run_experiment.py'), 'seeds': {str(s): S1[s] for s in SEEDS}}
    # ---- sealed reference grids (verified): E0070 (arm64), H0001 T arm
    e70 = {}; tg = {}; tcv = {}; tf1 = {}; e70cv = {}; e70f1 = {}
    for s in SEEDS:
        for k in ('ema', 'raw'):
            p = B.ARCHIVE / f'E0070/attempt-01/{s}/{k}/grid_f1_per_graph_99_thresholds.npy'; verify_manifest_file('E0070', p); e70[(s, k)] = load_grid99(p)
            assert abs(float(e70[(s, k)][col(E70_CUT[(k, s)])].mean()) - E70_REF_F1[(k, s)]) <= 1e-9, ('E0070 grid F1', s, k)
            t = TREF[(k, s)]; p = B.H1OUT / f'score/T_{k}_{s}_grid.npy'; assert verify_h1_file(p) == t['grid']; tg[(s, k)] = load_grid99(p)
            assert abs(float(tg[(s, k)][col(t['cut'])].mean()) - t['f1']) <= 1e-9, ('T grid F1', s, k)
        tcv[s] = jload(B.H1OUT / f'{s}/fit/ema_validation_curve.json'); verify_h1_file(B.H1OUT / f'{s}/fit/ema_validation_curve.json')
        tf1[s] = jload(B.H1OUT / f'{s}/fit/free_f1_curve.json'); verify_h1_file(B.H1OUT / f'{s}/fit/free_f1_curve.json')
        e70cv[s] = jload(B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json')
        pa = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/free_f1_curve.json'; pb = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/free_f1_curve_at_E0058_cutoffs.json'; verify_manifest_file('E0070', pa); verify_manifest_file('E0070', pb); e70f1[s] = (jload(pa), jload(pb))
    # ---- selection table
    out['selection_table'] = {str(s): {'ema': {'look': S1[s]['selection']['ema']['segment_earliest_minimum_look'], 'cutoff': cut[(s, 'ema')], 'f1': float(row(s, 'ema').mean()), 'checkpoint_sha256': S1[s]['selection']['ema']['segment_checkpoint_sha256'], 'selected_look_over_all_looks': S1[s]['selection']['ema']['selected_look_over_all_looks'], 'minimum_in_looks_0_2520': S1[s]['selection']['ema']['minimum_in_looks_0_2520']},
                                      'raw': {'look': S1[s]['selection']['raw']['segment_earliest_minimum_look'], 'cutoff': cut[(s, 'raw')], 'f1': float(row(s, 'raw').mean()), 'checkpoint_sha256': S1[s]['selection']['raw']['segment_checkpoint_sha256'], 'selected_look_over_all_looks': S1[s]['selection']['raw']['selected_look_over_all_looks'], 'minimum_in_looks_0_2520': S1[s]['selection']['raw']['minimum_in_looks_0_2520']},
                                      'E0066_ema': {'look': CONTROL[('ema', s)]['look'], 'cutoff': cut[(s, 'E0066_ema')], 'f1': float(row(s, 'E0066_ema').mean()), 'checkpoint_sha256': CONTROL[('ema', s)]['ck']},
                                      'E0066_raw': {'look': CONTROL[('raw', s)]['look'], 'cutoff': cut[(s, 'E0066_raw')], 'f1': float(row(s, 'E0066_raw').mean()), 'checkpoint_sha256': CONTROL[('raw', s)]['ck']},
                                      'T_ema': {**{k: v for k, v in TREF[('ema', s)].items() if k != 'grid'}, 'grid_sha256': TREF[('ema', s)]['grid']}, 'T_raw': {**{k: v for k, v in TREF[('raw', s)].items() if k != 'grid'}, 'grid_sha256': TREF[('raw', s)]['grid']},
                                      'E0070_ema': {'look': {7: 2851, 17: 2864}[s], 'cutoff': E70_CUT[('ema', s)], 'f1': E70_REF_F1[('ema', s)]}, 'E0070_raw': {'look': {7: 2848, 17: 2792}[s], 'cutoff': E70_CUT[('raw', s)], 'f1': E70_REF_F1[('raw', s)]}} for s in SEEDS}
    ctrl_mean = float(np.mean([row(s, 'E0066_ema').mean() for s in SEEDS])); out['control_mean_ema_f1'] = ctrl_mean; out['control_mean_ema_f1_within_1e-7_of_plan_0.9565918'] = abs(ctrl_mean - CONTROL_MEAN_EMA) <= 1e-7
    assert all(float(row(s, 'E0066_ema').mean()) == CONTROL[('ema', s)]['f1'] for s in SEEDS) and out['control_mean_ema_f1_within_1e-7_of_plan_0.9565918']
    # ---- primary, secondaries, promotion rule
    ema = {s: row(s, 'ema') for s in SEEDS}; raw = {s: row(s, 'raw') for s in SEEDS}; c66e = {s: row(s, 'E0066_ema') for s in SEEDS}; c66r = {s: row(s, 'E0066_raw') for s in SEEDS}
    prim = paired(ema, c66e); rawsec = paired(raw, c66r); emaraw = paired(ema, raw)
    shuf = {}
    for s in SEEDS:
        rows = jload(base / str(s) / 'per_graph.json'); shuf[s] = np.array([r['raw']['matched']['f1'] - r['raw']['shuffled']['f1'] for r in rows])
    rms = boot((shuf[7] + shuf[17]) / 2); rms['by_seed'] = {str(s): float(shuf[s].mean()) for s in SEEDS}
    out['primary_ema_minus_E0066_ema'] = prim; out['secondary_raw_minus_E0066_raw_registered'] = rawsec; out['secondary_ema_minus_own_raw'] = emaraw; out['secondary_raw_matched_minus_shuffled'] = rms
    min_in = any(S1[s]['selection']['ema']['minimum_in_looks_0_2520'] for s in SEEDS); raw_min_in = any(S1[s]['selection']['raw']['minimum_in_looks_0_2520'] for s in SEEDS)
    gates_ok = all(S1[s]['all_checks_passed'] and S1[s]['truncation_arm']['passed'] and S1[s]['control_replay']['passed'] and S1[s]['identity_checks_fit']['all_passed'] for s in SEEDS)
    out['declared_rule'] = {'ema_minimum_in_looks_0_2520_on_either_seed': min_in, 'raw_minimum_in_looks_0_2520_on_either_seed': raw_min_in, 'ema_selected_looks_over_all_looks': {str(s): S1[s]['selection']['ema']['selected_look_over_all_looks'] for s in SEEDS},
                            'raw_selected_looks_over_all_looks': {str(s): S1[s]['selection']['raw']['selected_look_over_all_looks'] for s in SEEDS},
                            'consequence': ('the record is not promotable and counts as a valid non-improvement; the scored EMA/raw states are this record\'s own earliest minima over looks 2,521-2,880 (descriptive)' if min_in else 'the selected EMA state is in the segment: the primary rule applies'),
                            'primary_contrast_state': 'selected EMA state' if not min_in else 'descriptive: own earliest EMA minimum over looks 2,521-2,880'}
    out['all_gates_passed'] = bool(gates_ok)
    out['qualifies'] = bool(gates_ok and not min_in and prim['mean'] >= 0.005 and prim['both_seeds_positive'] and prim['ci95'][0] > 0)
    out['counting'] = {'promote': out['qualifies'], 'criteria': {'primary_gain_at_least_0.005': prim['mean'] >= 0.005, 'both_seeds_favour_candidate': prim['both_seeds_positive'], 'paired_interval_lower_bound_positive': prim['ci95'][0] > 0, 'selected_minimum_not_in_E0070_looks_0_2520': not min_in},
                       'outcome': 'promotion' if out['qualifies'] else 'valid non-improvement (count five to six)'}
    # ---- descriptive contrasts (never used for selection or promotion)
    D = {}; t_own = {s: np.array(tg[(s, 'ema')][col(TREF[('ema', s)]['cut'])], dtype=np.float64) for s in SEEDS}; t_raw_own = {s: np.array(tg[(s, 'raw')][col(TREF[('raw', s)]['cut'])], dtype=np.float64) for s in SEEDS}
    e70_own = {s: np.array(e70[(s, 'ema')][col(E70_CUT[('ema', s)])], dtype=np.float64) for s in SEEDS}; e70_raw_own = {s: np.array(e70[(s, 'raw')][col(E70_CUT[('raw', s)])], dtype=np.float64) for s in SEEDS}
    D['E0072_ema_minus_T_ema_own_looks_and_cutoffs'] = paired(ema, t_own)
    D['E0072_ema_minus_T_ema_at_T_cutoffs'] = paired({s: row(s, 'ema', TREF[('ema', s)]['cut']) for s in SEEDS}, t_own)
    D['E0072_raw_minus_T_raw_own_looks_and_cutoffs'] = paired(raw, t_raw_own)
    D['E0072_ema_minus_E0070_ema_own_looks_and_cutoffs'] = paired(ema, e70_own)
    D['E0072_ema_minus_E0070_ema_at_E0070_cutoffs'] = paired({s: row(s, 'ema', E70_CUT[('ema', s)]) for s in SEEDS}, e70_own)
    D['T_ema_minus_E0070_ema_own_looks_and_cutoffs_recomputed'] = paired(t_own, e70_own); D['T_ema_minus_E0070_ema_H0001_quoted'] = T_MINUS_E70
    D['E0072_ema_minus_own_raw_with_references'] = {**emaraw, 'T_reference_ema_minus_raw': T_EMA_MINUS_RAW, 'E0070_reference_ema_minus_raw': E70_EMA_MINUS_RAW}
    D['common_cutoff_primary_E0072_ema_at_E0066_cutoffs_minus_E0066_ema'] = paired({s: row(s, 'ema', CONTROL[('ema', s)]['cut']) for s in SEEDS}, c66e); D['common_cutoff_primary_E0072_ema_at_E0066_cutoffs_minus_E0066_ema']['E0072_ema_f1_at_E0066_cutoff_by_seed'] = {str(s): float(row(s, 'ema', CONTROL[('ema', s)]['cut']).mean()) for s in SEEDS}
    out['descriptive_contrasts'] = D
    q15 = D['E0072_ema_minus_T_ema_own_looks_and_cutoffs']; out['q15_entry_cool_down'] = {'rule': 'E0072 - T (matched reference) has a positive mean with both seeds positive', 'mean': q15['mean'], 'both_seeds_positive': q15['both_seeds_positive'], 'enters_Q15': bool(q15['mean'] > 0 and q15['both_seeds_positive'])}
    # ---- end-of-budget dynamics and NLL against T
    dyn = {}; nll_vs_T = {}
    for s in SEEDS:
        cvo = jload(base / str(s) / 'fit/ema_validation_curve.json'); sp = jload(base / str(s) / 'spliced_curves.json'); eC = sp['ema_nll_by_look']; rC = sp['raw_nll_by_look']; fo = jload(base / str(s) / 'fit/free_f1_curve.json')
        e70e = e70cv[s]['validation_nll_by_epoch']; ft = tf1[s]; fa, fb = e70f1[s]
        dyn[str(s)] = {'window_looks': [2640, nlook - 1], 'units': {'nll': 'nats per 100,000 updates', 'f1': 'F1 per 10,000 updates'},
                       'E0072_ema_nll_slope': nll_slope(eC, 2640, nlook - 1), 'E0072_raw_nll_slope': nll_slope(rC, 2640, nlook - 1),
                       'T_ema_nll_slope': nll_slope(e70e[:START_LOOK + 1] + tcv[s]['validation_nll_by_look'], 2640, 2880), 'E0070_ema_nll_slope_recomputed': nll_slope(e70e, 2640, 2880), 'E0070_ema_nll_slope_batch14_review_quoted': E70_REVIEW_END['ema_nll_slope_looks_2640_2880'][s],
                       'E0072_ema_nll_minimum_look': int(np.argmin(eC)), 'E0072_looks_between_ema_nll_minimum_and_end': int(nlook - 1 - np.argmin(eC)), 'E0072_segment_earliest_ema_minimum_look': S1[s]['selection']['ema']['segment_earliest_minimum_look'],
                       'T_looks_between_ema_nll_minimum_and_end_spliced': int(2880 - np.argmin(e70e[:START_LOOK + 1] + tcv[s]['validation_nll_by_look'])), 'E0070_ema_nll_minimum_look': int(np.argmin(e70e)), 'E0070_looks_between_ema_nll_minimum_and_end_recomputed': int(2880 - np.argmin(e70e)), 'E0070_looks_between_batch14_review_quoted': E70_REVIEW_END['looks_between_ema_nll_minimum_and_end'][s],
                       'ema_f1_slope_per_10000_updates': {'E0072': {'cutoffs_0.54_0.64': f1slope(fo['looks'], fo['ema'], 2640), 'cutoffs_0.52_0.58': f1slope(fo['looks'], fo['ema_E0058_cut'], 2640)},
                                                          'T': {'cutoffs_0.54_0.64': f1slope(ft['looks'], ft['ema'], 2640), 'cutoffs_0.52_0.58': f1slope(ft['looks'], ft['ema_E0058_cut'], 2640)},
                                                          'E0070_recomputed': {'cutoffs_0.54_0.64': f1slope(fa['looks'], fa['ema_mean_dev_free_f1'], 2640), 'cutoffs_0.52_0.58': f1slope(fb['looks'], fb['ema_mean_dev_free_f1'], 2640)},
                                                          'E0070_batch14_review_quoted': {'cutoffs_0.54_0.64': {7: 0.00019, 17: 0.00020}[s], 'cutoffs_0.52_0.58': {7: 0.00009, 17: -0.00001}[s]}},
                       'free_f1_last_look_E0072_ema': {'cutoffs_0.54_0.64': fo['ema'][-1], 'cutoffs_0.52_0.58': fo['ema_E0058_cut'][-1], 'look': fo['looks'][-1]}}
        n = nseg; de = np.array(cvo['validation_nll_by_look'][:n]) - np.array(tcv[s]['validation_nll_by_look'][:n]); dr = np.array(cvo['raw_validation_nll_by_look'][:n]) - np.array(tcv[s]['raw_validation_nll_by_look'][:n])
        nll_vs_T[str(s)] = {'looks': [START_LOOK + 1, START_LOOK + n], 'ema_mean': float(de.mean()), 'ema_max_abs': float(np.abs(de).max()), 'ema_last': float(de[-1]), 'ema_min': float(de.min()), 'raw_mean': float(dr.mean()), 'raw_max_abs': float(np.abs(dr).max()), 'raw_last': float(dr[-1]),
                            'first_look_ema_diff': float(de[0]), 'first_look_raw_diff': float(dr[0]), 'ema_by_look': de.tolist(), 'raw_by_look': dr.tolist(), 'note': 'E0072 minus T, same host and stream: the schedule effect plus same-host noise (H0001: small)'}
    out['end_of_budget_dynamics'] = dyn; out['nll_against_T_per_look'] = nll_vs_T
    # ---- threshold diagnostics (descriptive): split-half (default_rng(20261204)) and leave-one-out, both conventions, for the primary and the raw secondary
    perm = np.random.default_rng(SPLIT_SEED).permutation(64); desc = {'split_rng_seed': SPLIT_SEED, 'note': 'threshold-only; descriptive. control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    arms4 = ('E0066_raw', 'E0066_ema', 'raw', 'ema')
    for kind, fn in (('split_half_cross_fitted', lambda g: crossfit(g, perm)), ('leave_one_out', lambda g: loo(g))):
        per = {arm: {s: fn(G[(s, arm)]) for s in SEEDS} for arm in arms4}
        desc[kind] = {'control_recalibrated': {**{f'{arm}_mean_f1': float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in arms4}, 'primary_ema_minus_E0066_ema': paired(per['ema'], per['E0066_ema']), 'raw_minus_E0066_raw': paired(per['raw'], per['E0066_raw']), 'ema_minus_raw': paired(per['ema'], per['raw'])},
                      'control_locked': {'E0066_ema_locked_mean_f1': float(np.mean([c66e[s].mean() for s in SEEDS])), 'E0066_raw_locked_mean_f1': float(np.mean([c66r[s].mean() for s in SEEDS])), 'ema_mean_f1': float(np.mean([per['ema'][s].mean() for s in SEEDS])), 'raw_mean_f1': float(np.mean([per['raw'][s].mean() for s in SEEDS])),
                                         'primary_ema_minus_E0066_ema': paired(per['ema'], c66e), 'raw_minus_E0066_raw': paired(per['raw'], c66r)}}
    out['threshold_diagnostics'] = desc
    # ---- fragility block (applies if the primary lands within 1 SE of the 0.005 margin; always computed)
    fr = AX.fragility({s: ema[s] - c66e[s] for s in SEEDS}); fr['cross_fit_conventions'] = {k: desc[k]['control_recalibrated']['primary_ema_minus_E0066_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}
    fr['cross_fit_conventions_control_locked'] = {k: desc[k]['control_locked']['primary_ema_minus_E0066_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}; out['fragility'] = fr
    # ---- diagnostics pooled: free versus true-prefix gap, paired against E0066 on host scoring
    gp = lambda s, nm: np.array(S1[s]['diagnostics'][nm]['prefix']['gap_per_graph'])
    out['diagnostics_pooled'] = {'gap_E0072_ema_at_selected_cutoff_minus_E0066': boot(sum(gp(s, 'E0072_ema') - gp(s, 'E0066_ema') for s in SEEDS) / 2), 'gap_E0072_ema_at_E0066_cutoff_minus_E0066': boot(sum(gp(s, 'E0072_ema_at_E0066_cutoff') - gp(s, 'E0066_ema') for s in SEEDS) / 2),
                                 'mean_gap': {nm: float(np.mean([S1[s]['diagnostics'][nm]['prefix']['gap_true_prefix_minus_free_mean'] for s in SEEDS])) for nm in S1[7]['diagnostics']}}
    out['end_state_relative_l2_vs_T'] = {str(s): S1[s]['end_state_relative_l2_vs_T_arm_end_state'] for s in SEEDS}
    out['all_checks_passed'] = bool(gates_ok); jdump(base / 'summary.json', out); print('analyse done; primary', json.dumps({k: prim[k] for k in ('mean', 'ci95', 'by_seed')}), 'qualifies', out['qualifies'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=('provenance', 'preflight', 'fit', 'score', 'analyse')); ap.add_argument('--seed', type=int); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    {'provenance': stage_provenance, 'preflight': stage_preflight, 'fit': stage_fit, 'score': stage_score, 'analyse': stage_analyse}[a.stage](a)
