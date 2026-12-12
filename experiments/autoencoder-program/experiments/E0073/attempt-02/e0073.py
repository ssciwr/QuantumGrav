"""E0073 stages (plan d3adaddd...). Usage:
  e0073.py --stage provenance                    storage, source scan, launch snapshots, locked-input digests, manifest-digest check
  e0073.py --stage preflight [--smoke]           gates: loaded state, stream (E0071 trace + independent regeneration), rate, rate-ratio, resume (rate 0.0005), optimizer, full pool, control replay, truncation-arm grids; time and memory projection
  e0073.py --stage fit --seed S [--smoke]        E0070's resumable end state (update 552,960, look 2,880) -> updates 552,961-829,440 at the constant Adam rate 0.0005 (set once)
  e0073.py --stage score --seed S [--smoke]      splice over 4,321 looks, truncation arm, selection, scoring, control replay, callback/target/shuffle/cover checks, diagnostics, ablations, training-subset NLL at selected looks
  e0073.py --stage analyse [--smoke]             primary and secondaries, descriptive contrasts (matched reference E0071), dynamics, threshold diagnostics, fragility, summary.json
--smoke writes under OUT/smoke-test (non-evidential): the tiny-budget fit is 768 updates (two passes) at 0.0005.
Derived from E0072's e0072.py (5e2d7703...), itself H0001 attempt-02's h0001.py. Threads: torch.set_num_threads(1) per process (E0073_THREADS hook)."""
import argparse, copy, gc, json, math, os, re, subprocess, sys, time, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0073_base as B
import analysis_extra as AX
import numpy as np

SEEDS = (7, 17)
START = 552960; START_LOOK = 2880; END_FULL = 829440; EVERY = 192; PB = 384
START_GLOBAL_PASS = 2160; START_STREAM_PASS = 720; NLOOK_FULL = 4321; E70_LOOKS = 2881
NEW_LR = 0.0005
DEADLINE = 258600
STATE_SHA = {7: '6c76f5ea42f3eddefc829dd9eeb3fcfddadb24ec2c0391883d99418cfb6c5ff3', 17: 'a506d69c260be96b5239f43197bbefd636270b4e9c23b4238593f584ad4da73e'}   # E0070 resumable_end_state.pt (plan)
RAW_HASH_E70_2880 = {7: '1f4491d7e34431c2ea1266d809c38368ea5a7f3a6dc0693f2f7cf69059c11bd1', 17: '6f3e907344a7ebc013bb958e46c6763d4b95a3c8261833c7e2efc230ad50c8d3'}
E70_CURVE_SHA = {7: '3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33', 17: 'd9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0'}
E71_CURVE_SHA = {7: '8812d19f21c28f6225b3b61b5a63f35e313119330157ab90bd62c6425a26d14d', 17: 'b4108316f6281dd571fff018d6e7907c883c354ed8fde60a82cc965e7d62c0e7'}
E71_TRACE_SHA = {7: '5a8e04d9f08b50364f26caf7394d3f1f2748b2a55fd1b2bd452db2f52b9f9eb3', 17: 'b1fa3c544b4e3e41540b4b40b4bebaa4aa9e6171e3dcb95c0b447eb08881c768'}
E71_ORIENT_SHA = {7: '0a77877c0fcb6b953fbb8b8ee09291028a46666a151da625d8ae2a151f5f5261', 17: '77b5284cb31b492b4aecbb312e013fdc7a238e831bdfc7f3c8df96593678f97b'}
E71_END_PFX = {7: 'd3a895ba', 17: 'c1eb42ec'}
H1_MANIFEST = '1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810'
MANIFEST = {'E0065': '7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b', 'E0066': '019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f',
            'E0070': '1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2', 'E0071': '73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426'}
# E0066 control (locked): checkpoint, look, cutoff, F1 (exact) and H0001 host-grid digest, from the plan
CONTROL = {('ema', 7): dict(ck='a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed', look=2817, cut=0.61, f1=0.9557088660076261, grid='8c97a26e730e9441ac87d061e3f00640372c43d0198f2dab1d86254ae4e7dafc'),
           ('ema', 17): dict(ck='d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe', look=2837, cut=0.59, f1=0.9574747271835804, grid='1db6966de0210d9342194c743879c8d72d61ad51b3bb9570858348c061bca4fb'),
           ('raw', 7): dict(ck='c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a', look=2697, cut=0.54, f1=0.9511707602068782, grid='f6da3515c39187660ea250db2cc29b04fa1ea2f80c98da3feef07e5754847c66'),
           ('raw', 17): dict(ck='c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df', look=2877, cut=0.57, f1=0.9545125095173717, grid='cdb02def9f716aa2dcb7f1636966392ee59272a853c2d28dc9263b52439bccc6')}
CONTROL_MEAN_EMA = 0.9565918
# E0070's sealed selections = the truncation arm (plan): look, cutoff, exact F1, checkpoint, H0001 host-grid digest
E70SEL = {('ema', 7): dict(look=2851, cut=0.52, f1=0.9590984946116805, ck='23e7ff2e0fb84577cec640e939fb0afae377fbe414692da10cdd199f1ed80d1d', grid='cb0b06e49c71861a7cb2a3d9fbe93cd1fa764bb5e500fab6f838376c996f2d5c'),
          ('ema', 17): dict(look=2864, cut=0.65, f1=0.9593289168551564, ck='802f8c5d07fee603e7494046a6ea58d45fb805b8354cad234e8148d13b143aed', grid='b5a9b4b65a8699f2e1241dd26650296ed7669c0d114e9b2779260eb72a313812'),
          ('raw', 7): dict(look=2848, cut=0.59, f1=0.9569851886481047, ck='8be0d48895293f8f727433b7e1606071d9d65ffcba822205c52d6fa7cce747f4', grid='d6f30fd52b333c4bf5fe8cb99c15b781042a4d672652eda3cb8678551c1dda7e'),
          ('raw', 17): dict(look=2792, cut=0.59, f1=0.9559844937175512, ck='96d5e776c476a04a80dd490d116a522a6b2db3a6231eabf35e88fb5b887394e2', grid='60c9e9339e9b5633982d134354bcf64cff4184fe122d042610f7031e2a9eb400')}
# E0071 (matched reference): look, cutoff (plan) and H0001 host-grid digest (plan); exact F1 and the raw checkpoint digests are read from E0071's sealed summary.json
E71SEL = {('ema', 7): dict(look=3883, cut=0.61, ck='f2cc11a0bec31c98594821c739c4dfcd1944706b3c52a9d4db01be4ba93e1392', grid='3123ef677b1e15cfb3afeddcd9d6c81745359de9f423595c81f98111d3dc2c91'),
          ('ema', 17): dict(look=4243, cut=0.61, ck='dea5936596137992ee6871b2119a06634c88b00b1159be4ce885df4c0e76c502', grid='04373bc874ec090f8315244376c39e5e9eb1e041f74d93a06aa06537e9b8dabc'),
          ('raw', 7): dict(look=4074, cut=0.56, ck=None, grid='8483d27cf4d5d2485888bbfe7e259b51a815dbd21c4570715c35e09600a09fb1'),
          ('raw', 17): dict(look=4257, cut=0.56, ck=None, grid='918e4c9b95f72ad05c8aa809b16b178ec199ee51b5d9a4bd9c79682b87d03120')}
T_MINUS_E70 = {'mean': -0.000212, 'ci95': [-0.000524, 0.000019]}   # H0001 (quoted), constant-rate tail on this host
E71_EMA_MINUS_RAW_QUOTED = 0.001829; E71_DYN_QUOTED = {'ema_nll_slope_per_1e5_updates': (-0.26, -0.43), 'looks_between_ema_nll_min_and_end': (437, 77)}
BOOT_SEED = 20261202; SPLIT_SEED = 20261204
WIN = 4080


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
    if os.environ.get('E0073_THREADS'): torch.set_num_threads(int(os.environ['E0073_THREADS']))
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
    R.E70_TOTAL = START; R.E70_LOOKS = E70_LOOKS; R.E70_PASSES = START_GLOBAL_PASS; R.E70_STREAM_PASSES = START_STREAM_PASS   # the runner's defaults (E0071's); set explicitly
    R.SEG_UPDATES = seg; R.TOTAL_UPDATES = START + seg; R.NLOOK = R.TOTAL_UPDATES // EVERY + 1; R.NSEG = seg // EVERY
    R.SNAP_UPDATES = (START + 384, START + 576) if smoke else (622080, 725760, 760320)
    R.CURVE_STEP = 2 if smoke else 6; R.SUB_EVERY = 2 if smoke else 12
    return seg


def e70_curves(S, s):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; d = verify_manifest_file('E0070', p); assert d == E70_CURVE_SHA[s], ('E0070 curve digest', s, d)
    cv = jload(p); assert len(cv['validation_nll_by_epoch']) == E70_LOOKS
    return {'hashes': cv['raw_state_sha256_by_epoch'], 'rnll': cv['raw_validation_nll_by_epoch'], 'enll': cv['validation_nll_by_epoch'], 'cv': cv, 'sha256': d}


_CACHE = {}


def e71_trace(s):
    """E0071's archived batches of updates 552,961-829,440 (manifest-verified, plan digest)."""
    if ('t', s) not in _CACHE:
        p = B.ARCHIVE / f'E0071/attempt-01/{s}/fit/actual_update_trace.json'; d = verify_manifest_file('E0071', p); assert d == E71_TRACE_SHA[s], ('E0071 trace digest', s)
        t = jload(p); assert t['first_update'] == START + 1 and len(t['batches']) == END_FULL - START
        _CACHE[('t', s)] = np.array(t['batches'], dtype=np.int64)
    return _CACHE[('t', s)]


def e71_orient(s):
    p = B.ARCHIVE / f'E0071/attempt-01/{s}/fit/per_pass_orientation.json'; d = verify_manifest_file('E0071', p); assert d == E71_ORIENT_SHA[s], ('E0071 orientation digest', s)
    o = jload(p); assert o['first_global_pass_1based'] == START_GLOBAL_PASS + 1 and o['passes_in_segment'] == 720 and len(o['orientation_by_global_pass_1based']) == 720
    return o['orientation_by_global_pass_1based']


def e71_flags(s):
    p = B.ARCHIVE / f'E0071/attempt-01/{s}/fit/row_dual_flags.npy'; verify_manifest_file('E0071', p); fl = np.load(p); assert fl.shape == (END_FULL - START, 32); return fl


def orient_of(flags, npass):
    return ['dual' if bool(flags[p * PB:(p + 1) * PB].all()) else ('original' if not flags[p * PB:(p + 1) * PB].any() else 'mixed') for p in range(npass)]


def load_start_state(R, S, s):
    import torch
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/resumable_end_state.pt'; d = verify_manifest_file('E0070', p); assert d == STATE_SHA[s]
    return torch.load(p, weights_only=True, map_location='cpu'), d


XHOST_KEYS = ('raw_nll_equals_plan_look_2880_bitwise', 'raw_nll_equals_E0070_curve_look_2880_bitwise', 'ema_nll_equals_plan_look_2880_bitwise', 'ema_nll_equals_E0070_curve_look_2880_bitwise')


def loaded_gate(R, S, C, es, s, r70):
    """Inherited loaded-state gate (E0071's constants, which are this record's). Cross-host NLL equalities against the arm64 curve are recorded, not gated."""
    g = R.loaded_state_gate(S, C, es)
    g['xhost_not_gated'] = {k: g[k] for k in XHOST_KEYS}; g['raw_nll_host_minus_E0070_look_2880'] = g['raw_nll'] - r70[s]['rnll'][START_LOOK]; g['ema_nll_host_minus_E0070_look_2880'] = g['ema_nll'] - r70[s]['enll'][START_LOOK]
    g['state_file_sha256_equals_plan'] = S.e70_end_sha[s] == STATE_SHA[s]
    g['raw_state_sha256_equals_plan_E0070_raw_state_sha256_by_epoch_2880'] = g['raw_state_sha256'] == RAW_HASH_E70_2880[s] == r70[s]['cv']['raw_state_sha256_by_epoch'][START_LOOK]
    gk = [k for k, v in g.items() if isinstance(v, bool) and k not in XHOST_KEYS and k != 'passed']
    g['passed'] = all(g[k] for k in gk); g['gating_keys'] = gk
    return g


# ============================================================ provenance
def stage_provenance(a):
    B.OUT.mkdir(parents=True, exist_ok=True); rec = {'started_utc': B.utc()}
    git = lambda *x: subprocess.run(['git', *x], cwd=B.REPO, capture_output=True, text=True).stdout.strip()
    head = git('rev-parse', 'HEAD'); rec['git'] = {'branch': git('rev-parse', '--abbrev-ref', 'HEAD'), 'head': head, 'launch_commit': B.LAUNCH_COMMIT, 'launch_commit_exists': git('cat-file', '-t', B.LAUNCH_COMMIT) == 'commit',
                                                 'launch_commit_is_ancestor_of_head': subprocess.run(['git', 'merge-base', '--is-ancestor', B.LAUNCH_COMMIT, head], cwd=B.REPO).returncode == 0,
                                                 'files_changed_between_launch_and_head': git('diff', '--name-only', B.LAUNCH_COMMIT, head).splitlines(), 'status_short': git('status', '--short').splitlines()}
    assert B.sha(B.PLAN) == B.PLAN_SHA; rec['plan_sha256'] = B.PLAN_SHA
    rec['e71_sources'] = B.check_inputs(); rec['e72_base_sources_digests_equal_plan'] = True; rec['h0001_sources_prefix_match'] = True
    rec['sources'] = {f: B.sha(B.HERE / f) for f in B.SOURCES if (B.HERE / f).exists()}; rec['source_snapshot_dir'] = None
    scan = {}; pats = {'stale_E0072_labels': r'E0072|e0072', 'tempfile_or_system_tmp': r'tempfile|gettempdir|/tmp/|/private/tmp', 'unlink_remove_rmtree': r'\.unlink\(|os\.remove\(|shutil\.rmtree|rmtree\(|\.rmdir\(',
                       'clip_value_other_than_1000': r'max_norm\s*=\s*(?!1000\b)\d|S_CLIP\s*=\s*(?!1000\b)\d', 'lr_assignments': r"\['lr'\]\s*=|lr\s*=\s*[0-9]|LR_NEW|NEW_LR", 'schedule_left_active': r'LR_SCHED|lr_at\b|schedule',
                       'reseed_or_discard_stream': r'manual_seed|\.seed\(', 'gates_vs_E0070_483840_trace_or_H0001_T_arm': r'483840|483,840|T_END|h1_trace|TREF|e70_trace_slice|e70_orient'}
    for f in B.SOURCES:
        p = B.HERE / f
        if not p.exists(): continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for k, rx in pats.items():
                if re.search(rx, line): scan.setdefault(f, {}).setdefault(k, []).append((i, line.strip()[:200]))
    rec['source_scan_raw_hits'] = scan
    rec['source_scan_note'] = 'raw regex hits for the plan step-1 items; each is classified in source_scan_review (written by the worker after reading the hits)'
    import hashlib as _hl, shutil
    combo = _hl.sha256(''.join(B.sha(B.HERE / f) for f in B.SOURCES if (B.HERE / f).exists()).encode()).hexdigest()[:12]
    lr = B.OUT / 'launch-records' / f'sources-{combo}'; lr.mkdir(parents=True, exist_ok=True)
    for f in B.SOURCES + ('plan.md',):
        s_ = B.PLAN if f == 'plan.md' else B.HERE / f
        if not s_.exists(): continue
        t = lr / f
        if not t.exists(): shutil.copyfile(s_, t)
        assert B.sha(t) == B.sha(s_), f
    (B.OUT / f'launch-source-digests-{combo}.txt').write_text(''.join(f'{B.sha(B.PLAN if f == "plan.md" else B.HERE / f)}  experiments/autoencoder-program/experiments/E0073/' + ('' if f == 'plan.md' else 'attempt-02/') + f'{f}\n' for f in B.SOURCES + ('plan.md',)))
    import importlib.metadata as md
    env = {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(), 'executable': str(B.PY), 'packages': {n: md.version(n) for n in ('torch', 'numpy', 'torch_geometric', 'scipy', 'psutil')}, 'threads_env': {k: os.environ.get(k) for k in ('E0073_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}}
    rec['source_snapshot_dir'] = str(lr); jdump(B.OUT / 'launch-records/environment.json', env)
    inputs = {}
    for m in re.finditer(r'^\s*\| `([^`]+)` \| `([0-9a-f]{64})` \|\s*$', B.PLAN.read_text(), re.M):
        if '/' not in m.group(1): continue   # source-digest rows (bare file names) are verified by B.check_inputs
        pth = B.ARCHIVE / m.group(1); inputs[m.group(1)] = {'expected': m.group(2), 'actual': B.sha(pth) if pth.exists() else None}; inputs[m.group(1)]['equal'] = inputs[m.group(1)]['actual'] == m.group(2)
    rec['locked_inputs_plan_table'] = inputs
    used = {'E0070_curves': {}, 'E0070_selected_checkpoints': {}, 'E0066_checkpoints': {}, 'H0001_host_grids_E0066': {}, 'H0001_host_grids_E0070': {}, 'H0001_host_grids_E0071': {}, 'E0071_files': {}, 'E0070_other': {}, 'E0070_grids': {}}
    r71s = jload(B.ARCHIVE / 'E0071/attempt-01/summary.json'); verify_manifest_file('E0071', B.ARCHIVE / 'E0071/attempt-01/summary.json')
    for s in SEEDS:
        p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; used['E0070_curves'][str(s)] = {'digest': verify_manifest_file('E0070', p), 'equals_plan': B.sha(p) == E70_CURVE_SHA[s]}
        for k in ('ema', 'raw'):
            c = CONTROL[(k, s)]; p = B.ARCHIVE / f'E0066/attempt-01/{s}/{k}/checkpoint.pt'; d = verify_manifest_file('E0066', p); used['E0066_checkpoints'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == c['ck']}
            p = B.H1OUT / f'sarm/E0066_{k}_{s}_host_grid.npy'; d = verify_h1_file(p); used['H0001_host_grids_E0066'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == c['grid']}
            e = E70SEL[(k, s)]; p = B.ARCHIVE / f'E0070/attempt-01/{s}/{k}/checkpoint.pt'; d = verify_manifest_file('E0070', p); used['E0070_selected_checkpoints'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == e['ck']}
            p = B.H1OUT / f'sarm/E0070_{k}_{s}_host_grid.npy'; d = verify_h1_file(p); used['H0001_host_grids_E0070'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == e['grid']}
            f = E71SEL[(k, s)]; p = B.H1OUT / f'sarm/E0071_{k}_{s}_host_grid.npy'; d = verify_h1_file(p); used['H0001_host_grids_E0071'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == f['grid']}
            p = B.ARCHIVE / f'E0071/attempt-01/{s}/{k}/checkpoint.pt'; d = verify_manifest_file('E0071', p); sel = r71s['selection_table'][str(s)][k]
            used['E0071_files'][f'{k}_{s}_checkpoint'] = {'digest': d, 'equals_E0071_summary_selection_table': d == sel['checkpoint_sha256'], 'equals_plan': (d == f['ck']) if f['ck'] else None, 'look_cut_equal_plan': (sel['look'], sel['cutoff']) == (f['look'], f['cut'])}
            p = B.ARCHIVE / f'E0070/attempt-01/{s}/{k}/grid_f1_per_graph_99_thresholds.npy'; used['E0070_grids'][f'{k}_{s}'] = verify_manifest_file('E0070', p)
        for nm in ('actual_update_trace.json', 'per_pass_orientation.json', 'ema_validation_curve.json', 'free_f1_curve.json', 'free_f1_curve_at_E0058_cutoffs.json', 'row_dual_flags.npy', 'resumable_end_state.pt'):
            p = B.ARCHIVE / f'E0071/attempt-01/{s}/fit/{nm}'; d = verify_manifest_file('E0071', p)
            ref = {'actual_update_trace.json': E71_TRACE_SHA, 'per_pass_orientation.json': E71_ORIENT_SHA, 'ema_validation_curve.json': E71_CURVE_SHA}.get(nm)
            used['E0071_files'][f'{s}/fit/{nm}'] = {'digest': d, 'equals_plan': (d == ref[s]) if ref else ((d.startswith(E71_END_PFX[s])) if nm == 'resumable_end_state.pt' else None)}
        for nm in ('free_f1_curve.json', 'free_f1_curve_at_E0058_cutoffs.json', 'training_subset_nll.json'):
            p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/{nm}'
            if p.exists(): used['E0070_other'][f'{s}/{nm}'] = verify_manifest_file('E0070', p)
    rec['manifest_entries_used'] = used
    out = B.OUT / 'manifest-digest-check.json'
    if not out.exists(): subprocess.run([str(B.PY), '-B', str(B.E71 / 'check_digests.py'), str(out)], cwd=B.REPO, check=True, capture_output=True)
    mdc = jload(out); rec['manifest_digest_check'] = {k: mdc[k] for k in mdc if k != 'rows'}; rec['manifest_digest_check_rows'] = len(mdc['rows'])
    prev = jload(B.ARCHIVE / 'E0072/attempt-01/manifest-digest-check.json'); rec['manifest_digest_check_rows_equal_E0072_record'] = [(r['name'], r['constant']) for r in prev['rows']] == [(r['name'], r['constant']) for r in mdc['rows']] and len(prev['rows']) == 32
    # every *_MANIFEST constant the runner consumes must be among the checked rows
    consts = set(re.findall(r"\b(E\d\d_MANIFEST)\s*=", (B.HERE / 'run_experiment.py').read_text())); names = {r['name'] for r in mdc['rows']}
    rec['runner_manifest_constants_without_recorded_digest_row'] = sorted(c for c in consts if c not in names and not any(n.startswith(c + '[') for n in names))
    st = os.statvfs(B.OUT); rec['storage'] = {'distinct_device_from_root': os.stat(B.OUT).st_dev != os.stat('/').st_dev, 'free_gib': st.f_bavail * st.f_frsize / 2 ** 30, 'write_probe_file_kept': (B.OUT / 'write-test-ok').exists(), 'archive_root_mounted': str(B.ARCHIVE).startswith('/Volumes/Causal Set Silo/')}
    ok = (rec['git']['launch_commit_exists'] and rec['git']['launch_commit_is_ancestor_of_head'] and all(v['equal'] for v in inputs.values()) and len(inputs) == 13
          and all(v['equals_plan'] for g in ('E0070_curves', 'E0066_checkpoints', 'H0001_host_grids_E0066', 'H0001_host_grids_E0070', 'H0001_host_grids_E0071', 'E0070_selected_checkpoints') for v in used[g].values())
          and all(v['equals_E0071_summary_selection_table'] and v['look_cut_equal_plan'] and v['equals_plan'] is not False for k, v in used['E0071_files'].items() if k.endswith('_checkpoint'))
          and all(v['equals_plan'] for k, v in used['E0071_files'].items() if not k.endswith('_checkpoint') and v['equals_plan'] is not None)
          and mdc['all_file_digests_equal_constants'] and mdc['all_have_recorded_digest'] and rec['manifest_digest_check_rows_equal_E0072_record'] and not rec['runner_manifest_constants_without_recorded_digest_row']
          and rec['storage']['distinct_device_from_root'] and rec['storage']['free_gib'] >= 1 and rec['storage']['write_probe_file_kept'])
    rec['passed'] = bool(ok); rec['finished_utc'] = B.utc(); jdump(B.OUT / 'provenance.json', rec); print('provenance passed', ok, 'locked inputs', len(inputs))
    if not ok: raise SystemExit('PROVENANCE FAILED')


# ============================================================ gates
def teq(x, y):
    import torch
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def adam_eq(x, y):
    """Full equality of two optimizer state dicts, including every param-group field (so lr must be equal)."""
    import torch
    sx, sy = x['state'], y['state']
    return set(sx) == set(sy) and all(set(sx[k]) == set(sy[k]) and all(torch.equal(sx[k][n], sy[k][n]) for n in sx[k]) for k in sx) and x['param_groups'] == y['param_groups']


def adam_moments_eq(x, y):
    """Adam moments (exp_avg, exp_avg_sq) and step counts bitwise equal; param-group fields other than lr equal."""
    import torch
    sx, sy = x['state'], y['state']
    st = set(sx) == set(sy) and all(set(sx[k]) == set(sy[k]) and all(torch.equal(sx[k][n], sy[k][n]) for n in sx[k]) for k in sx)
    gx, gy = x['param_groups'], y['param_groups']
    return st and len(gx) == len(gy) == 1 and {k: v for k, v in gx[0].items() if k != 'lr'} == {k: v for k, v in gy[0].items() if k != 'lr'}


def rate_checks():
    chk = {'0.0005_equals_0.001_over_2_double': NEW_LR == 0.001 / 2, 'float32_0.0005_equals_float32_0.001_over_2': bool(np.float32(NEW_LR) == np.float32(0.001) / 2), 'new_lr_is_0.0005': NEW_LR == 0.0005}
    chk['passed'] = all(chk.values()); return chk


def stream_gate(R, S, s, es, torch):
    """Integer stream gate. Passes 721-1,440 regenerated from a fresh generator advanced 720 passes equal E0071's archived trace (all 720 passes; the smoke covers its first 2) and orientation;
    the loaded order_state, perm, pos and pass counter equal the independent generator after 720 passes; the first batch equals the loaded next_batch_indices; global pass 2,161 is original, 2,162 dual."""
    npass = (END_FULL - START) // PB if not S.smoke_preflight else 2
    reg, perms, st720, perm720, _ = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS)
    tr = e71_trace(s)[:npass * PB]; orient = e71_orient(s)[:npass]
    expect = ['original' if (START_GLOBAL_PASS + 1 + i) % 2 else 'dual' for i in range(npass)]
    g = {'passes_checked': npass, 'regenerated_equal_E0071_archived_trace_entries': bool(np.array_equal(reg, tr)) and tr.shape == (npass * PB, 32),
         'E0071_orientation_alternates_original_dual_from_global_pass_2161': orient == expect, 'every_regenerated_pass_is_a_permutation_of_12288': all(bool(torch.equal(p.sort().values, torch.arange(R.NPOOL))) for p in perms),
         'loaded_order_state_equals_regenerated_after_720_passes': bool(torch.equal(es['order_state'], st720)), 'loaded_perm_equals_regenerated_pass_720': bool(torch.equal(es['perm'], perm720)),
         'loaded_pos_end_of_pass': int(es['pos']) == PB, 'loaded_pass_idx_2160': int(es['pass_idx']) == START_GLOBAL_PASS,
         'first_batch_equals_loaded_next_batch_indices': reg[0].tolist() == es['next_batch_indices'], 'global_pass_2161_original_and_2162_dual': expect[0] == 'original' and expect[1] == 'dual'}
    g['passed'] = all(v for k, v in g.items() if isinstance(v, bool)); return g


def optimizer_gate(R, S, C, es, torch):
    cand = C.new_candidate(); named = [(n, p) for n, p in cand.named_parameters() if n.startswith(S.trainable)]; params = [p for _, p in named]
    opt = R.adam_factory(params); opt.load_state_dict(copy.deepcopy(es['adam'])); g0 = opt.param_groups[0]
    g = {'trainable_names_equal_context_names': [n for n, _ in named] == C.names, 'one_group': len(opt.param_groups) == 1, 'group_holds_exactly_the_31_trainable_tensors': len(g0['params']) == 31 == R.NPARAMS and all(a is b for a, b in zip(g0['params'], params)),
         'optimizer_is_Adam': type(opt) is torch.optim.Adam, 'loaded_lr_0.001': g0['lr'] == 0.001, 'zero_weight_decay': g0['weight_decay'] == 0, 'betas_0.9_0.999': tuple(g0['betas']) == (0.9, 0.999), 'eps_1e-8': g0['eps'] == 1e-8,
         'clip_max_norm_1000_in_runner': R.S_CLIP == 1000, 'clip_applied_to_the_optimizer_parameter_list_structurally_in_fit_pool': True, 'amsgrad_off': g0.get('amsgrad') is False,
         'adam_state_covers_31_tensors_552960_steps': len(es['adam']['state']) == 31 and sorted({int(v['step']) for v in es['adam']['state'].values()}) == [START]}
    g['passed'] = all(v for v in g.values() if isinstance(v, bool)); g['note'] = 'reduced from E0071\'s candidate-start optimizer gate to the properties that apply to a resumed trained state'; return g


def rate_ratio_gate(R, S, C, s):
    """Same host, two independent loads of E0070's end state, one update on the same batch: one at lr 0.0005 (set once after the 0.001 assertion), one at lr 0.001. Gate: Adam exp_avg, exp_avg_sq and step counts bitwise equal;
    for every element of the 31 trainable raw tensors, with p0 the loaded value and dh = p(0.0005) - p0, df = p(0.001) - p0 in float64 from the float32 values: |dh - 0.5 df| <= 1e-5 |df| + ulp32(p0), ulp32(p0) = np.spacing(np.float32(|p0|)).
    The largest ratio of the left side to the bound is reported."""
    import torch
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); view = C.view
    esA, _ = load_start_state(R, S, s); esB, _ = load_start_state(R, S, s); p0 = {k: v.clone() for k, v in esA['raw'].items()}
    R.LR_NEW = NEW_LR; A = R.run_fit(S, C, view, START + 1, zero, optimizer_factory=R.adam_factory, every=1, resume=esA)
    R.LR_NEW = None; Bc = R.run_fit(S, C, view, START + 1, zero, optimizer_factory=R.adam_factory, every=1, resume=esB)
    a, b = A.st['end_state'], Bc.st['end_state']; worst = 0.0; worst_name = None; viol = []; per = {}
    for n in C.names:
        x0 = p0[n]; assert x0.dtype == torch.float32 and a['raw'][n].dtype == torch.float32
        x0d = x0.double().numpy(); dh = a['raw'][n].double().numpy() - x0d; df = b['raw'][n].double().numpy() - x0d
        lhs = np.abs(dh - 0.5 * df); ulp = np.spacing(np.abs(x0.numpy()).astype(np.float32)).astype(np.float64); bound = 1e-5 * np.abs(df) + ulp
        ratio = float((lhs / bound).max()); per[n] = {'max_lhs_over_bound': ratio, 'elements': int(x0.numel()), 'violations': int((lhs > bound).sum()), 'max_abs_df': float(np.abs(df).max())}
        if ratio > worst: worst, worst_name = ratio, n
        if (lhs > bound).any(): viol.append(n)
    frozen_equal = all(torch.equal(a['raw'][n], p0[n]) and torch.equal(b['raw'][n], p0[n]) for n in a['raw'] if n not in C.names)
    g0 = a['adam']['param_groups'][0]
    g = {'adam_moments_and_steps_bitwise_equal_between_the_two_updates': adam_moments_eq(a['adam'], b['adam']), 'adam_lr_0.0005_and_0.001_respectively': a['adam']['param_groups'][0]['lr'] == NEW_LR and b['adam']['param_groups'][0]['lr'] == 0.001,
         'lr_log_0.0005_and_0.001': A.lrlog.lrs == [[NEW_LR]] and Bc.lrlog.lrs == [[0.001]], 'batch_equal': A.trace[START] == Bc.trace[START], 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])),
         'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])), 'restore_checks_all_true_both': all(A.result['restore_checks'].values()) and all(Bc.result['restore_checks'].values()),
         'adam_steps_552961_both': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [START + 1] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
         'bound_holds_for_every_element_of_the_31_raw_tensors': not viol and len(per) == 31, 'frozen_tensors_unchanged_in_both': frozen_equal, 'rate_is_exactly_0.0005_after_assertion': A.lrlog.lrs == [[0.0005]],
         'ratio_largest_lhs_over_bound': worst, 'ratio_largest_tensor': worst_name, 'ratio_at_most_1': worst <= 1.0, 'violating_tensors': viol, 'per_tensor': per,
         'adam_path': {'torch': torch.__version__, 'foreach': g0.get('foreach'), 'fused': g0.get('fused'), 'capturable': g0.get('capturable'), 'differentiable': g0.get('differentiable'), 'single_tensor_path_on_cpu': (g0.get('foreach') in (None, False)) and not g0.get('fused')}}
    g['passed'] = all(v for k, v in g.items() if isinstance(v, bool) and k != 'ratio_at_most_1') and g['ratio_at_most_1']; R.LR_NEW = None; return g


def resume_gate(R, S, C, odir, s):
    """Resume equality at the new rate: 192 continuous updates (552,961-553,152) at 0.0005 against 96 + save + weights_only reload + 96. lr sequence, raw, EMA, Adam, stream generator state,
    permutation, position, next-batch indices and global RNG must be bitwise equal (gating)."""
    import torch
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); view = C.view; U = START; R.LR_NEW = NEW_LR; es, _ = load_start_state(R, S, s)
    A = R.run_fit(S, C, view, U + 192, zero, optimizer_factory=R.adam_factory, every=192, resume=es)
    B1 = R.run_fit(S, C, view, U + 96, zero, optimizer_factory=R.adam_factory, every=96, resume=es)
    odir = Path(odir); odir.mkdir(parents=True, exist_ok=True); path = odir / 'resume_gate_state_96.pt'; assert not path.exists(); torch.save(B1.st['end_state'], path); reloaded = torch.load(path, weights_only=True, map_location='cpu')
    B2 = R.run_fit(S, C, view, U + 192, zero, optimizer_factory=R.adam_factory, every=96, resume=reloaded)
    a, b = A.st['end_state'], B2.st['end_state']
    t = R.regen_stream(s, START_STREAM_PASS + 1, skip=START_STREAM_PASS)[0][:192]; atr = np.array(A.trace[U:], dtype=np.int64)
    srcA = ''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in A.flags); seq = [[NEW_LR]] * 192
    chk = {'raw_state_bitwise_equal': teq(a['raw'], b['raw']), 'ema_state_bitwise_equal': teq(a['ema'], b['ema']), 'ema_pending_and_update_count_equal': (a['ema_pending'], a['ema_updates']) == (b['ema_pending'], b['ema_updates']),
           'adam_state_bitwise_equal_including_lr': adam_eq(a['adam'], b['adam']), 'adam_lr_0.0005_both': a['adam']['param_groups'][0]['lr'] == b['adam']['param_groups'][0]['lr'] == NEW_LR,
           'adam_step_counts_equal_553152': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [U + 192] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
           'next_batch_indices_equal': a['next_batch_indices'] == b['next_batch_indices'], 'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])), 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])),
           'pass_position_equal': (a['pass_idx'], a['pos'], a['updates']) == (b['pass_idx'], b['pos'], b['updates']) and b['looks_done'] == a['looks_done'] + 1, 'current_pass_permutation_equal': bool(torch.equal(a['perm'], b['perm'])),
           'second_half_batches_equal': A.trace[U + 96:U + 192] == B2.trace[U + 96:U + 192], 'second_half_orientation_equal': bool(np.array_equal(A.flags[96:192], B2.flags)), 'final_look_ema_nll_equal': A.st['curve'][-1] == B2.st['curve'][-1], 'final_look_raw_nll_equal': A.st['rcurve'][-1] == B2.st['rcurve'][-1],
           'saved_state_reloaded_with_weights_only': True, 'segment_one_updates_96_and_second_segment_updates_96': B1.result['optimizer_steps'] == U + 96 and B2.result['optimizer_steps'] == U + 192 and len(B2.flags) == 96,
           'stream_updates_552961_to_553152_equal_regenerated_pass_721_prefix': bool(np.array_equal(atr, t)), 'orientation_updates_552961_to_553152_all_original_global_pass_2161': srcA == 'O' * 192,
           'lr_sequence_0.0005_continuous': A.lrlog.lrs == seq, 'lr_sequence_0.0005_resumed_96_plus_96': B1.lrlog.lrs + B2.lrlog.lrs == seq, 'lr_sequences_continuous_and_resumed_equal': A.lrlog.lrs == B1.lrlog.lrs + B2.lrlog.lrs,
           'one_group_zero_decay_adam': A.lrlog.groups == {1} and B1.lrlog.groups == {1} and B2.lrlog.groups == {1} and all(x == [0] for x in A.lrlog.wds + B1.lrlog.wds + B2.lrlog.wds) and A.lrlog.types == {torch.optim.Adam},
           'reloaded_state_carries_lr_0.0005': reloaded['adam']['param_groups'][0]['lr'] == NEW_LR,
           'restore_checks_all_true_continuous_and_both_resumes': all(A.result['restore_checks'].values()) and all(B1.result['restore_checks'].values()) and all(B2.result['restore_checks'].values()), 'looks_labelled_2882_in_continuous_run': a['looks_done'] == START_LOOK + 2}
    chk['passed'] = all(v for v in chk.values() if isinstance(v, bool)); chk['seed'] = s; chk['next_batch_indices'] = a['next_batch_indices'][:8]; chk['state_file'] = str(path)
    chk['continuous_192_update_seconds_incl_one_look'] = A.result['seconds']; chk['restore_checks_continuous'] = A.result['restore_checks']; R.LR_NEW = None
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


def trunc_replay(R, S, C, s):
    """Truncation-arm grids (same host): re-score E0070's four selected checkpoints (plan digests); the grids must equal H0001's E0070 host grids bitwise (digests from the plan). Equality with E0070's arm64 grids is descriptive."""
    out = {}; grids = {}
    for k in ('ema', 'raw'):
        c = E70SEL[(k, s)]; ck = B.ARCHIVE / f'E0070/attempt-01/{s}/{k}/checkpoint.pt'; ckd = verify_manifest_file('E0070', ck)
        m, ld = load_state_model(C, ck); g, sec = residual_grid(R, S, m); hp = B.H1OUT / f'sarm/E0070_{k}_{s}_host_grid.npy'; hd = verify_h1_file(hp); hg = load_grid99(hp)
        ap = B.ARCHIVE / f'E0070/attempt-01/{s}/{k}/grid_f1_per_graph_99_thresholds.npy'; verify_manifest_file('E0070', ap); ag = load_grid99(ap); f1 = float(g[col(c['cut'])].mean())
        out[k] = {'checkpoint_sha256': ckd, 'checkpoint_equals_plan': ckd == c['ck'], 'checkpoint_look': ld['epoch'], 'look_equals_plan': ld['epoch'] == c['look'], 'cutoff': c['cut'], 'host_grid_file_sha256': hd, 'host_grid_digest_equals_plan': hd == c['grid'],
                  'grid_bitwise_equal_H0001_E0070_host_grid': bool(np.array_equal(g, hg)), 'differing_cells_vs_H0001': int((g != hg).sum()), 'f1': f1, 'f1_equals_E0070_sealed_exactly': f1 == c['f1'], 'sealed_f1': c['f1'],
                  'descriptive_not_gated_grid_equals_E0070_arm64_grid': bool(np.array_equal(g, ag)), 'grid_seconds': sec}
        grids[k] = g
    out['passed'] = all(out[k][x] for k in ('ema', 'raw') for x in ('checkpoint_equals_plan', 'look_equals_plan', 'host_grid_digest_equals_plan', 'grid_bitwise_equal_H0001_E0070_host_grid'))
    return out, grids


# ============================================================ preflight
def stage_preflight(a):
    import torch
    base, R, S = ctx(a.smoke, 'preflight'); seg = t_constants(R, a.smoke); S.smoke_preflight = bool(a.smoke); pdir = base / 'preflight'; pdir.mkdir(exist_ok=False)
    prov = jload(B.OUT / 'provenance.json'); assert prov['passed'], 'provenance not passed'
    r70 = {s: e70_curves(S, s) for s in SEEDS}; res = {'smoke_non_evidential': a.smoke, 'threads_per_process': torch.get_num_threads(), 'started_utc': B.utc()}
    sc = rate_checks(); jdump(pdir / 'rate_checks.json', sc); assert sc['passed'], sc; res['rate_checks'] = sc['passed']
    cg = R.closure_input_gate(S); jdump(pdir / 'closure_input_gate.json', cg); assert cg['passed'], 'closure/input gate'; jdump(pdir / 'dual_checks.json', S.dual_checks); res['closure_input_gate'] = True
    peaks = []
    for s in SEEDS:
        t0 = time.time(); C = R.seed_ctx(S, s, True); ctx_s = time.time() - t0; es, esd = load_start_state(R, S, s); (pdir / str(s)).mkdir(exist_ok=True)
        sg = stream_gate(R, S, s, es, torch); jdump(pdir / str(s) / 'stream_gate.json', sg); assert sg['passed'], ('stream gate', s, {k: v for k, v in sg.items() if v is False})
        lg = loaded_gate(R, S, C, es, s, r70); jdump(pdir / str(s) / 'loaded_state_gate.json', lg); assert lg['passed'], ('loaded-state gate', s, {k: v for k, v in lg.items() if v is False})
        og = optimizer_gate(R, S, C, es, torch); jdump(pdir / str(s) / 'optimizer_gate.json', og); assert og['passed'], ('optimizer gate', s, {k: v for k, v in og.items() if v is False})
        rr = rate_ratio_gate(R, S, C, s); jdump(pdir / str(s) / 'rate_ratio_gate.json', rr); assert rr['passed'], ('rate-ratio gate', s, {k: v for k, v in rr.items() if v is False})
        r = {'seed_ctx_seconds': ctx_s, 'start_state_sha256': esd, 'stream_gate': sg['passed'], 'loaded_state_gate': lg['passed'], 'optimizer_gate': og['passed'], 'rate_ratio_gate': rr['passed'], 'rate_ratio_largest_lhs_over_bound': rr['ratio_largest_lhs_over_bound'],
             'loaded_nll_host_minus_E0070_look_2880_descriptive': {'raw': lg['raw_nll_host_minus_E0070_look_2880'], 'ema': lg['ema_nll_host_minus_E0070_look_2880'], 'host_raw': lg['raw_nll'], 'host_ema': lg['ema_nll'],
                                                                   'sealed_E0070_raw': r70[s]['rnll'][START_LOOK], 'sealed_E0070_ema': r70[s]['enll'][START_LOOK]}}
        if not a.smoke:
            rg = resume_gate(R, S, C, pdir / str(s), s); jdump(pdir / str(s) / 'resume_gate.json', rg); assert rg['passed'], ('resume gate', s, {k: v for k, v in rg.items() if v is False})
            R.LR_NEW = None; fg = R.full_pool_gate(S, C, load_start_state(R, S, s)[0]); jdump(pdir / str(s) / 'full_pool_gate.json', fg); assert fg['passed'], ('full-pool gate (inherited, constant-rate-0.001 run)', s)
            cr, _g = control_replay(R, S, C, s); jdump(pdir / str(s) / 'control_replay.json', cr); assert cr['passed'], ('control replay', s, cr)
            tr, _g = trunc_replay(R, S, C, s); jdump(pdir / str(s) / 'truncation_grids_replay.json', tr); assert tr['passed'], ('truncation-arm grids', s, tr)
            per_upd = max(rg['continuous_192_update_seconds_incl_one_look'] / 192, fg['seconds'] / 768)
            r.update({'resume_gate': rg['passed'], 'full_pool_gate': fg['passed'], 'control_replay': cr['passed'], 'truncation_grids_replay': tr['passed'], 'seconds_per_update_single_process_incl_one_look': rg['continuous_192_update_seconds_incl_one_look'] / 192, 'full_pool_768_update_seconds': fg['seconds'], 'seconds_per_update_used': per_upd})
        else: r.update({'resume_gate': 'skipped in the smoke preflight (run in the real preflight)', 'full_pool_gate': 'skipped in the smoke preflight', 'control_replay': 'skipped in the smoke preflight', 'truncation_grids_replay': 'skipped in the smoke preflight'})
        res[str(s)] = r; peaks.append(B.peak_rss_mib()); del C, es; gc.collect()
    res['peak_rss_mib_this_process_after_each_seed'] = peaks; res['peak_rss_mib_this_process'] = B.peak_rss_mib()
    if not a.smoke:
        per = max(res[str(s)]['seconds_per_update_used'] for s in SEEDS); proj = 1.2 * per * (END_FULL - START)
        sm = {}
        for s in SEEDS:   # smoke fit children's measured wall rate and peak RSS (non-evidential run of the same code path)
            p = B.OUT / 'smoke-test' / str(s) / 'fit' / 'timing.json'
            if p.exists(): sm[str(s)] = jload(p)
        per_smoke = max([v['seconds_per_update'] for v in sm.values()] or [0.0]); proj_smoke = 1.2 * per_smoke * (END_FULL - START)
        used = max(proj, proj_smoke)
        res['time_projection'] = {'seconds_per_update_preflight_single_process': per, 'projection_x1.2_from_preflight': proj, 'smoke_fit_seconds_per_update_by_seed': {k: v['seconds_per_update'] for k, v in sm.items()}, 'projection_x1.2_from_smoke_rate': proj_smoke,
                                  'projection_used_x1.2': used, 'deadline_seconds': DEADLINE, 'E0072_parallel_rates_s_per_update': [0.258, 0.278], 'plan_projection_at_0.278_x1.2_seconds': 92233, 'fits_within_deadline': used <= DEADLINE,
                                  'note': 'single-process preflight timing; the parallel fit adds two free-F1 curves per 6th look and the training-subset NLL (E0072 measured 0.258 and 0.278 s per update in parallel)'}
        fit_peaks = [v['peak_rss_mib'] for v in sm.values()]; child_peak = max([res['peak_rss_mib_this_process']] + fit_peaks)
        proj_mem = 2 * child_peak / 1024 + 0.5
        res['memory_projection'] = {'preflight_process_peak_rss_mib': res['peak_rss_mib_this_process'], 'smoke_fit_child_peak_rss_mib_by_seed': {k: v['peak_rss_mib'] for k, v in sm.items()}, 'per_child_peak_used_mib': child_peak,
                                    'parallel_total_projection_gib_two_children_plus_0.5_pipeline': proj_mem, 'preflight_failure_above_gib': 48, 'cap_for_pipeline_gib': 56, 'fits_below_48_gib': proj_mem <= 48}
        res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'optimizer_gate', 'rate_ratio_gate', 'resume_gate', 'full_pool_gate', 'control_replay', 'truncation_grids_replay')) and res['rate_checks'] and res['closure_input_gate']
                             and res['time_projection']['fits_within_deadline'] and res['memory_projection']['fits_below_48_gib'])
    else: res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'rate_ratio_gate', 'optimizer_gate')) and res['rate_checks'] and res['closure_input_gate'])
    res['finished_utc'] = B.utc(); jdump(pdir / 'preflight.json', res); print('preflight passed', res['passed'], json.dumps(res.get('time_projection', {}))[:600], json.dumps(res.get('memory_projection', {}))[:400], flush=True)
    if not res['passed']: raise SystemExit('PREFLIGHT FAILED')


# ============================================================ fit
def stage_fit(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'fit-{s}'); seg = t_constants(R, a.smoke); R.LR_NEW = NEW_LR
    pre = jload(base / 'preflight/preflight.json'); assert pre['passed'] or (a.smoke and all(pre[str(x)][k] is True for x in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'rate_ratio_gate', 'optimizer_gate')))
    fd = base / str(s) / 'fit'; fd.mkdir(parents=True, exist_ok=False); internal = fd / 'ema_selected_internal'
    C = R.seed_ctx(S, s, True); es, esd = load_start_state(R, S, s)
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); step_info = {}; END = START + seg; snap_paths = {}
    def at_end(opt, params, model):
        nm = [n for n, _ in model.named_parameters() if n.startswith(S.trainable)]
        steps = {n: (int(opt.state[p]['step'].item()) if p in opt.state else 0) for n, p in zip(nm, params)}
        step_info.update({'count': len(steps), 'all_equal_total': all(v == R.TOTAL_UPDATES for v in steps.values()), 'groups': len(opt.param_groups), 'lr': [g['lr'] for g in opt.param_groups], 'wd': [g['weight_decay'] for g in opt.param_groups],
                          'betas': [list(g['betas']) for g in opt.param_groups], 'eps': [g['eps'] for g in opt.param_groups]})
    def make_snap(u_):
        def f(state):
            p_ = fd / f'resumable_state_{u_}.pt'; torch.save(state, p_); snap_paths[u_] = p_
        return f
    snap = {u_: make_snap(u_) for u_ in R.SNAP_UPDATES}
    t = time.perf_counter()
    RR = R.run_fit(S, C, C.view, R.TOTAL_UPDATES, zero, internal, log_every=60, optimizer_factory=R.adam_factory, at_end=at_end, every=EVERY,
                   curve_cut=R.LOCK_CUT2[s], curve_cut2=R.LOCK_CUT[s], sub=True, resume=es, snap=snap)
    fit_seconds = time.perf_counter() - t
    st = RR.st; seg_trace = RR.trace[START:]; clipn = RR.result.pop('pre_clip_grad_norms'); split = RR.result.pop('train_loss_split_rows')
    # ---- write outputs before any post-fit assertion
    jdump(fd / 'actual_update_trace.json', {'first_update': START + 1, 'updates': seg, 'batches': seg_trace}); np.save(fd / 'row_dual_flags.npy', RR.flags)
    lrs = [x[0] for x in RR.lrlog.lrs]; jdump(fd / 'lr_per_update.json', {'first_update': START + 1, 'updates': len(lrs), 'constant_rate': NEW_LR, 'lr_by_update': lrs})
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
    npass = seg // PB; reg = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS)[0]; tr71 = e71_trace(s)[:seg]; o71 = e71_orient(s)[:npass]; f71 = e71_flags(s)[:seg]
    seg_arr = np.array(seg_trace, dtype=np.int64); orient = orient_of(RR.flags, npass)
    expect = ['original' if (START_GLOBAL_PASS + 1 + i) % 2 else 'dual' for i in range(npass)]
    fin = lambda v: all(math.isfinite(x) for x in v)
    cnt = np.zeros(R.NPOOL, dtype=np.int64); dl = np.zeros(R.NPOOL, dtype=np.int64)
    for u, b in enumerate(seg_trace): cnt[b] += 1; dl[np.array(b)[RR.flags[u]]] += 1
    snap_ok = {}
    for u_ in R.SNAP_UPDATES:
        try:
            ss = torch.load(fd / f'resumable_state_{u_}.pt', weights_only=True, map_location='cpu')
            snap_ok[str(u_)] = bool(int(ss['updates']) == u_ and sorted({int(v['step']) for v in ss['adam']['state'].values()}) == [u_] and len(ss['adam']['state']) == R.NPARAMS and int(ss['looks_done']) == u_ // EVERY + 1 and int(ss['ema_updates']) == u_
                                    and len(ss['next_batch_indices']) == 32 and ss['adam']['param_groups'][0]['lr'] == NEW_LR and (a.smoke or ((u_ - START) % PB == 0 and int(ss['pos']) == PB)))
        except Exception: snap_ok[str(u_)] = False
    ident = {'trace_equals_E0071_archived_trace': bool(np.array_equal(seg_arr, tr71)), 'trace_equals_independent_regeneration': bool(np.array_equal(seg_arr, reg)),
             'per_pass_orientation_equals_E0071': orient == o71, 'per_pass_orientation_equals_independent_rule': orient == expect, 'row_dual_flags_equal_E0071': bool(np.array_equal(RR.flags, f71)),
             'each_pass_covers_all_12288_rows_once': all(sorted(i for b in seg_trace[p * PB:(p + 1) * PB] for i in b) == list(range(R.NPOOL)) for p in range(npass)),
             'each_graph_presented_npass_times_half_per_orientation': bool((cnt == npass).all() and (dl == npass // 2).all()),
             'first_batch_equals_loaded_next_batch_indices': seg_trace[0] == es['next_batch_indices'], 'restore_checks_all_true': all(RR.result['restore_checks'].values()),
             'lr_log_0.0005_on_all_updates_one_group_zero_decay': RR.lrlog.lrs == [[NEW_LR]] * seg and len(RR.lrlog.lrs) == seg and all(x == [0] for x in RR.lrlog.wds) and RR.lrlog.groups == {1} and RR.lrlog.types == {torch.optim.Adam},
             'adam_steps_all_equal_total': step_info.get('all_equal_total') is True and step_info.get('count') == R.NPARAMS, 'adam_final_lr_0.0005': step_info.get('lr') == [NEW_LR],
             'adam_betas_eps_decay': step_info.get('betas') == [[0.9, 0.999]] and step_info.get('eps') == [1e-8] and step_info.get('wd') == [0],
             'looks_count': len(st['curve']) == len(st['rcurve']) == len(st['raw_hash']) == seg // EVERY and bool(RR.result['looks_count_ok']),
             'decoder_bitwise_frozen': RR.result['decoder_frozen_mismatch'] == [], 'flags_shape_ok': bool(RR.flags_shape_ok), 'encoder_changed': bool(RR.result.get('encoder_changes_positive')),
             'all_values_finite': fin(st['curve']) and fin(st['rcurve']) and fin(clipn) and fin(st['f1_raw']) and fin(st['f1_ema']) and fin(st['dist_l2']) and fin(lrs),
             'end_state_updates': int(st['end_state']['updates']) == R.TOTAL_UPDATES and int(st['end_state']['looks_done']) == R.NLOOK, 'clip_1000': RR.result['clip_max_norm_used'] == 1000,
             'resumable_states_saved_and_complete': bool(snap_ok) and all(snap_ok.values()), 'end_state_lr_0.0005': st['end_state']['adam']['param_groups'][0]['lr'] == NEW_LR}
    ident['all_passed'] = all(ident.values()); ident['restore_checks'] = RR.result['restore_checks']; ident['snapshot_checks'] = snap_ok; jdump(fd / 'identity_checks.json', ident)
    jdump(fd / 'fit_result.json', {k: v for k, v in RR.result.items() if k not in ('encoder_param_changes',)} | {'start_state_sha256': esd, 'step_info': step_info})
    if not ident['all_passed']: raise SystemExit('E0073 FIT IDENTITY CHECKS FAILED ' + json.dumps({k: v for k, v in ident.items() if v is False}))
    jdump(base / str(s) / 'fit_done.json', {'seed': s, 'fit_seconds': fit_seconds}); print('fit done seed', s, round(fit_seconds, 1), flush=True)


# ============================================================ score (per seed)
def choose_state(sel, seg_best_look):
    """Candidate source rule: a selection over the 4,321 looks lying in the segment (look > 2,880) must equal the segment's earliest minimum (segment checkpoint); otherwise it is E0070's sealed selection."""
    if sel > START_LOOK:
        assert sel == seg_best_look, (sel, seg_best_look); return 'segment'
    return 'E0070'


def e71_sel(s, k):
    r = jload(B.ARCHIVE / 'E0071/attempt-01/summary.json'); verify_manifest_file('E0071', B.ARCHIVE / 'E0071/attempt-01/summary.json'); x = r['selection_table'][str(s)][k]
    assert (x['look'], x['cutoff']) == (E71SEL[(k, s)]['look'], E71SEL[(k, s)]['cut']); return x


def stage_score(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'score-{s}'); seg = t_constants(R, a.smoke); nlook = R.NLOOK; od = base / str(s); fd = od / 'fit'; assert jload(od / 'fit_done.json')['seed'] == s
    ident = jload(fd / 'identity_checks.json'); assert ident['all_passed']
    cv = jload(fd / 'ema_validation_curve.json'); r70 = e70_curves(S, s); enll = list(r70['enll']) + cv['validation_nll_by_look']; rnll = list(r70['rnll']) + cv['raw_validation_nll_by_look']; hashes = list(r70['hashes']) + cv['raw_state_sha256_by_look']
    assert len(enll) == len(rnll) == len(hashes) == nlook
    summ = {'seed': s, 'smoke_non_evidential': a.smoke, 'looks_total': nlook}
    jdump(od / 'spliced_curves.json', {'looks_0_2880_source': 'E0070 sealed ema_validation_curve.json (digest ' + r70['sha256'] + ')', 'looks_2881_on_source': 'this record fit/ema_validation_curve.json', 'ema_nll_by_look': enll, 'raw_nll_by_look': rnll, 'raw_state_sha256_by_look': hashes})
    sp = jload(od / 'spliced_curves.json'); e70f = r70['cv']
    argmin = lambda c, hi: int(min(range(hi), key=lambda i: (c[i], i)))
    trunc = {'E0070_curve_file_sha256': r70['sha256'], 'E0070_curve_file_equals_plan_digest': r70['sha256'] == E70_CURVE_SHA[s],
             'spliced_ema_looks_0_2880_equal_E0070_file_bitwise': sp['ema_nll_by_look'][:E70_LOOKS] == e70f['validation_nll_by_epoch'], 'spliced_raw_looks_0_2880_equal_E0070_file_bitwise': sp['raw_nll_by_look'][:E70_LOOKS] == e70f['raw_validation_nll_by_epoch'],
             'spliced_raw_hashes_looks_0_2880_equal_E0070_file': sp['raw_state_sha256_by_look'][:E70_LOOKS] == e70f['raw_state_sha256_by_epoch'], 'own_curve_first_look_is_2881': cv['first_look'] == START_LOOK + 1, 'spliced_length_matches_looks': len(sp['ema_nll_by_look']) == nlook,
             'ema_minimum_restricted_to_looks_0_2880': argmin(enll, E70_LOOKS), 'raw_minimum_restricted_to_looks_0_2880': argmin(rnll, E70_LOOKS), 'expected_ema_look': E70SEL[('ema', s)]['look'], 'expected_raw_look': E70SEL[('raw', s)]['look']}
    trunc['ema_restricted_selection_equals_declared'] = trunc['ema_minimum_restricted_to_looks_0_2880'] == E70SEL[('ema', s)]['look']; trunc['raw_restricted_selection_equals_declared'] = trunc['raw_minimum_restricted_to_looks_0_2880'] == E70SEL[('raw', s)]['look']
    C = R.seed_ctx(S, s, False); dev, target = S.dev, S.target
    tr_rep, tgr = trunc_replay(R, S, C, s); jdump(od / 'truncation_grids_replay.json', tr_rep)
    trunc['grids_replayed_equal_H0001_E0070_host_grids_bitwise'] = tr_rep['passed']; trunc['passed'] = all(v for v in trunc.values() if isinstance(v, bool)); summ['truncation_arm'] = trunc; jdump(od / 'truncation_arm.json', trunc); assert trunc['passed'], trunc
    for k in ('ema', 'raw'):
        d = od / f'{k}_trunc'; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(tgr[k].T))
    # ---- selection over the 4,321 spliced looks; segment checkpoints and E0070's selected checkpoints; the candidate is the selected state
    sel = {'ema': argmin(enll, nlook), 'raw': argmin(rnll, nlook)}; seg_best = {'ema': START_LOOK + 1 + argmin(cv['validation_nll_by_look'], len(cv['validation_nll_by_look'])), 'raw': START_LOOK + 1 + argmin(cv['raw_validation_nll_by_look'], len(cv['raw_validation_nll_by_look']))}
    seg_models = {}; seg_ld = {}; e70_models = {}; e70_ld = {}; src = {}; models = {}; loaded = {}
    for k in ('ema', 'raw'):
        p = fd / f'segment_best_{k}.pt'; ld = torch.load(p, weights_only=True, map_location='cpu'); m = C.createB().eval(); m.load_state_dict(ld['model'], strict=True); seg_models[k] = m; seg_ld[k] = ld
        assert ld['epoch'] == seg_best[k] and ld['validation_nll'] == (enll if k == 'ema' else rnll)[seg_best[k]], (k, ld['epoch'], seg_best[k])
        e70_models[k], e70_ld[k] = load_state_model(C, B.ARCHIVE / f'E0070/attempt-01/{s}/{k}/checkpoint.pt'); assert e70_ld[k]['epoch'] == E70SEL[(k, s)]['look']
        src[k] = choose_state(sel[k], seg_best[k]); models[k] = seg_models[k] if src[k] == 'segment' else e70_models[k]; loaded[k] = seg_ld[k] if src[k] == 'segment' else e70_ld[k]
        assert loaded[k]['epoch'] == sel[k], (k, loaded[k]['epoch'], sel[k])
    summ['selection'] = {k: {'selected_look_over_all_looks': sel[k], 'selected_nll': (enll if k == 'ema' else rnll)[sel[k]], 'selected_in_E0070_looks_0_2880': sel[k] <= START_LOOK, 'candidate_source': src[k],
                              'segment_earliest_minimum_look': seg_best[k], 'segment_earliest_minimum_nll': (enll if k == 'ema' else rnll)[seg_best[k]], 'segment_checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt'),
                              'candidate_checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt') if src[k] == 'segment' else E70SEL[(k, s)]['ck']} for k in ('ema', 'raw')}
    # ---- control replay and candidate grids on this host
    cr, cgr = control_replay(R, S, C, s); jdump(od / 'control_replay.json', cr); assert cr['passed'], cr; summ['control_replay'] = cr
    for k in ('ema', 'raw'):
        d = od / f'E0066_{k}'; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(cgr[k].T))
    for tag in ('ema', 'raw'): (od / tag).mkdir(parents=True, exist_ok=True)
    G = {'E0066_ema': cgr['ema'], 'E0066_raw': cgr['raw']}; cut = {'E0066_ema': CONTROL[('ema', s)]['cut'], 'E0066_raw': CONTROL[('raw', s)]['cut']}
    ck66 = {k: load_state_model(C, B.ARCHIVE / f'E0066/attempt-01/{s}/{k}/checkpoint.pt') for k in ('ema', 'raw')}
    allmodels = {'E0066_ema': ck66['ema'][0], 'E0066_raw': ck66['raw'][0], 'ema': models['ema'], 'raw': models['raw']}; scalars = {'E0066_ema': ck66['ema'][1]['validation_nll'], 'E0066_raw': ck66['raw'][1]['validation_nll'], 'ema': loaded['ema']['validation_nll'], 'raw': loaded['raw']['validation_nll']}
    for k in ('ema', 'raw'):
        if src[k] == 'E0070': g, sec = tgr[k], 0.0   # E0070's selected state: the truncation-arm host grid (bitwise equal H0001's E0070 host grid)
        else: g, sec = residual_grid(R, S, models[k])
        G[k] = g; mm = g.mean(1); i = int(np.argmax(mm)); cut[k] = (i + 1) / 100
        np.save(od / k / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(g.T)); summ.setdefault('calibration', {})[k] = {'cutoff': cut[k], 'f1': float(mm[i]), 'grid_seconds': sec, 'ties_resolved_to_lowest': True, 'grid_source': 'truncation-arm host grid' if src[k] == 'E0070' else 'scored this record'}
    cohort = S.cohort['validation']; rows = [{'sample_id': r['sample_id'], 'donor_id': cohort[(i - 1) % 64]['sample_id']} for i, r in enumerate(cohort)]; arms = {}
    for arm in ('E0066_ema', 'E0066_raw', 'ema', 'raw'):
        m = allmodels[arm]; codes = S.encode(m, dev); assert codes.shape == (64, 64, 16) and codes.dtype == torch.float32; C.frozen_equal(m.state_dict(), arm + '_scored')
        val = C.validation(m); ov = C.original_vec(m); torch.testing.assert_close(val, ov, rtol=1.3e-6, atol=1e-5)
        cb = {'callback_vector_max_abs_error_vs_original_vec': (val - ov).abs().max().item(), 'callback_mean': val.mean().item(), 'saved_checkpoint_scalar': scalars[arm], 'diff_vs_saved_scalar': val.mean().item() - scalars[arm], 'rtol': 1.3e-6, 'atol': 1e-5}
        if arm in ('ema', 'raw') and src[arm] == 'segment': torch.testing.assert_close(val.mean(), torch.tensor(scalars[arm]), rtol=1.3e-6, atol=1e-5); cb['scalar_check'] = 'asserted (same host)'
        else: cb['scalar_check'] = 'recorded (cross-host: the checkpoint scalar is arm64-computed; descriptive)'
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
    # ---- training-subset NLL at the selected looks (first 64 pool rows; first 64 train-extra-03 rows = pool rows 6,144-6,207), original orientation (descriptive)
    sub = {}
    def subnll(m):
        with torch.no_grad(): return {'pool_rows_0_63': float(C.pool_rows_nll(m, 0, 64).double().mean()), 'train_extra_03_pool_rows_6144_6207': float(C.pool_rows_nll(m, R.NPOOL65, 64).double().mean())}
    for k in ('ema', 'raw'):
        sub[f'E0073_{k}_selected_look_{sel[k]}'] = subnll(models[k]); sub[f'E0070_{k}_selected_look_{E70SEL[(k, s)]["look"]}'] = subnll(e70_models[k])
        x = e71_sel(s, k); m71, ld71 = load_state_model(C, B.ARCHIVE / f'E0071/attempt-01/{s}/{k}/checkpoint.pt'); assert B.sha(B.ARCHIVE / f'E0071/attempt-01/{s}/{k}/checkpoint.pt') == x['checkpoint_sha256'] and ld71['epoch'] == x['look']
        sub[f'E0071_{k}_selected_look_{x["look"]}'] = subnll(m71)
    summ['training_subset_nll_at_selected_looks'] = sub; jdump(od / 'training_subset_nll_selected_looks.json', {'descriptive_only': True, 'definition': 'mean link NLL of the selected state on pool rows 0-63 and pool rows 6,144-6,207, original orientation, C.pool_rows_nll', 'rows': sub})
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
            abl_detail[f'{arm}/{pname}'] = {'cutoff': thr, 'look': sel[arm], 'tensor_norm_before_zeroing': nb, 'with_mean_f1': float(with_f1.mean()), 'ablated_mean_f1': float(ab.mean()), 'ablated_minus_with_mean': float((ab - with_f1).mean()), 'graphs_ablated_better': int((ab > with_f1).sum()), 'graphs_ablated_worse': int((ab < with_f1).sum()), 'restored_exactly': restored, 'rescore_after_restore_max_abs_diff': float(np.abs(re - with_f1).max())}
    summ['ablation_details'] = abl_detail; jdump(od / 'ablations.json', {'details': abl_detail, 'per_graph_f1_change_ablated_minus_with': abl})
    # ---- diagnostics (E0051 definitions): E0073 EMA at its own cutoff and at E0066's, E0066 EMA at its locked cutoff; paired gap against E0066 (host)
    c66 = CONTROL[('ema', s)]['cut']; diag = {}
    for nm, (mdl, cc) in {'E0073_ema': (models['ema'], cut['ema']), 'E0073_ema_at_E0066_cutoff': (models['ema'], c66), 'E0066_ema': (allmodels['E0066_ema'], c66), 'E0073_raw': (models['raw'], cut['raw']), 'E0066_raw': (allmodels['E0066_raw'], CONTROL[('raw', s)]['cut'])}.items():
        dg, arr = R.diagnostics(S, mdl, cc, s, od / f'diagnostics_{nm}'); jdump(od / f'diagnostics_{nm}' / f'diagnostics_{nm}.json', dg); diag[nm] = dg
    summ['diagnostics'] = diag; jdump(od / 'per_graph.json', rows)
    # ---- end state against E0071's end state (relative L2)
    tp = B.ARCHIVE / f'E0071/attempt-01/{s}/fit/resumable_end_state.pt'; td = verify_manifest_file('E0071', tp); assert td.startswith(E71_END_PFX[s])
    tend = torch.load(tp, weights_only=True, map_location='cpu'); mend = torch.load(fd / 'resumable_end_state.pt', weights_only=True, map_location='cpu')
    def rel(x, y):
        n = sum(float(((x[k].double() - y[k].double()) ** 2).sum()) for k in y if y[k].is_floating_point()); d = sum(float((y[k].double() ** 2).sum()) for k in y if y[k].is_floating_point()); return math.sqrt(n / d)
    summ['end_state_relative_l2_vs_E0071_end_state'] = {'E0071_end_state_sha256': td, 'raw': rel(mend['raw'], tend['raw']), 'ema': rel(mend['ema'], tend['ema']), 'definition': 'sqrt(sum ||x-y||^2 / sum ||y||^2) over floating-point tensors, y = E0071'}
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
    base = B.OUT / 'smoke-test' if a.smoke else B.OUT; sm = a.smoke; seg = 768 if sm else END_FULL - START; nseg = seg // EVERY; nlook = (START + seg) // EVERY + 1
    S1 = {s: jload(base / str(s) / 'score_seed.json') for s in SEEDS}; assert all(S1[s]['all_checks_passed'] for s in SEEDS)
    grid = lambda s, arm: load_grid99(base / str(s) / arm / 'grid_f1_per_graph_99_thresholds.npy')
    G = {(s, arm): grid(s, arm) for s in SEEDS for arm in ('ema', 'raw', 'E0066_ema', 'E0066_raw')}
    cut = {(s, arm): S1[s]['arms'][arm]['threshold'] for s in SEEDS for arm in ('ema', 'raw', 'E0066_ema', 'E0066_raw')}
    row = lambda s, arm, c=None: np.array(G[(s, arm)][col(cut[(s, arm)] if c is None else c)], dtype=np.float64)
    out = {'experiment_id': 'E0073', 'attempt': 'attempt-02', 'smoke_non_evidential': sm, 'plan_sha256': B.PLAN_SHA, 'launch_commit': B.LAUNCH_COMMIT, 'runner_sha256': B.sha(B.HERE / 'run_experiment.py'), 'seeds': {str(s): S1[s] for s in SEEDS}}
    # ---- sealed reference grids (verified): E0070 and E0071 host grids from H0001 (plan digests), E0070 arm64 grids (descriptive)
    e70 = {}; e71 = {}; e71s = {}; e71cv = {}; e71f1 = {}; e70cv = {}; e70f1 = {}
    for s in SEEDS:
        for k in ('ema', 'raw'):
            c = E70SEL[(k, s)]; p = B.H1OUT / f'sarm/E0070_{k}_{s}_host_grid.npy'; assert verify_h1_file(p) == c['grid']; e70[(s, k)] = load_grid99(p)
            assert abs(float(e70[(s, k)][col(c['cut'])].mean()) - c['f1']) <= 1e-9, ('E0070 host grid F1', s, k)
            f = E71SEL[(k, s)]; p = B.H1OUT / f'sarm/E0071_{k}_{s}_host_grid.npy'; assert verify_h1_file(p) == f['grid']; e71[(s, k)] = load_grid99(p)
            e71s[(s, k)] = e71_sel(s, k); assert abs(float(e71[(s, k)][col(f['cut'])].mean()) - e71s[(s, k)]['f1']) <= 1e-9, ('E0071 host grid F1', s, k)
        pc = B.ARCHIVE / f'E0071/attempt-01/{s}/fit/ema_validation_curve.json'; assert verify_manifest_file('E0071', pc) == E71_CURVE_SHA[s]; e71cv[s] = jload(pc)
        pa = B.ARCHIVE / f'E0071/attempt-01/{s}/fit/free_f1_curve.json'; pb = B.ARCHIVE / f'E0071/attempt-01/{s}/fit/free_f1_curve_at_E0058_cutoffs.json'; verify_manifest_file('E0071', pa); verify_manifest_file('E0071', pb); e71f1[s] = (jload(pa), jload(pb))
        e70cv[s] = jload(B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json')
    # ---- selection table
    out['selection_table'] = {str(s): {'ema': {'look': S1[s]['selection']['ema']['selected_look_over_all_looks'], 'cutoff': cut[(s, 'ema')], 'f1': float(row(s, 'ema').mean()), 'checkpoint_sha256': S1[s]['selection']['ema']['candidate_checkpoint_sha256'], 'source': S1[s]['selection']['ema']['candidate_source'], 'selected_in_E0070_looks_0_2880': S1[s]['selection']['ema']['selected_in_E0070_looks_0_2880']},
                                      'raw': {'look': S1[s]['selection']['raw']['selected_look_over_all_looks'], 'cutoff': cut[(s, 'raw')], 'f1': float(row(s, 'raw').mean()), 'checkpoint_sha256': S1[s]['selection']['raw']['candidate_checkpoint_sha256'], 'source': S1[s]['selection']['raw']['candidate_source'], 'selected_in_E0070_looks_0_2880': S1[s]['selection']['raw']['selected_in_E0070_looks_0_2880']},
                                      'E0066_ema': {'look': CONTROL[('ema', s)]['look'], 'cutoff': cut[(s, 'E0066_ema')], 'f1': float(row(s, 'E0066_ema').mean()), 'checkpoint_sha256': CONTROL[('ema', s)]['ck']},
                                      'E0066_raw': {'look': CONTROL[('raw', s)]['look'], 'cutoff': cut[(s, 'E0066_raw')], 'f1': float(row(s, 'E0066_raw').mean()), 'checkpoint_sha256': CONTROL[('raw', s)]['ck']},
                                      'E0071_ema': {'look': e71s[(s, 'ema')]['look'], 'cutoff': e71s[(s, 'ema')]['cutoff'], 'f1': e71s[(s, 'ema')]['f1'], 'checkpoint_sha256': e71s[(s, 'ema')]['checkpoint_sha256']}, 'E0071_raw': {'look': e71s[(s, 'raw')]['look'], 'cutoff': e71s[(s, 'raw')]['cutoff'], 'f1': e71s[(s, 'raw')]['f1'], 'checkpoint_sha256': e71s[(s, 'raw')]['checkpoint_sha256']},
                                      'E0070_ema': {k: E70SEL[('ema', s)][k] for k in ('look', 'cut', 'f1', 'ck')}, 'E0070_raw': {k: E70SEL[('raw', s)][k] for k in ('look', 'cut', 'f1', 'ck')}} for s in SEEDS}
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
    gates_ok = all(S1[s]['all_checks_passed'] and S1[s]['truncation_arm']['passed'] and S1[s]['control_replay']['passed'] and S1[s]['identity_checks_fit']['all_passed'] for s in SEEDS)
    in70_ema = {str(s): S1[s]['selection']['ema']['selected_in_E0070_looks_0_2880'] for s in SEEDS}; in70_raw = {str(s): S1[s]['selection']['raw']['selected_in_E0070_looks_0_2880'] for s in SEEDS}
    out['declared_rule'] = {'ema_selected_looks_over_all_4321_looks': {str(s): S1[s]['selection']['ema']['selected_look_over_all_looks'] for s in SEEDS}, 'raw_selected_looks_over_all_4321_looks': {str(s): S1[s]['selection']['raw']['selected_look_over_all_looks'] for s in SEEDS},
                            'ema_selected_in_E0070_looks_0_2880_by_seed': in70_ema, 'raw_selected_in_E0070_looks_0_2880_by_seed': in70_raw,
                            'consequence': 'the candidate is the earliest EMA-NLL minimum over looks 0-2,880 (E0070 sealed) and 2,881-4,320 (this record); where it lies in 0-2,880 the candidate is E0070\'s selected EMA state scored by H0001\'s E0070 host grid, and E0073 - E0070 is identically zero for that seed'}
    out['E0073_minus_E0070_identically_zero_both_seeds'] = bool(all(in70_ema.values())); out['all_gates_passed'] = bool(gates_ok)
    out['qualifies'] = bool(gates_ok and prim['mean'] >= 0.005 and prim['both_seeds_positive'] and prim['ci95'][0] > 0)
    out['counting'] = {'promote': out['qualifies'], 'criteria': {'primary_gain_at_least_0.005': prim['mean'] >= 0.005, 'both_seeds_favour_candidate': prim['both_seeds_positive'], 'paired_interval_lower_bound_positive': prim['ci95'][0] > 0},
                       'outcome': 'promotion' if out['qualifies'] else 'valid non-improvement (count six to seven)'}
    # ---- descriptive contrasts (never used for selection or promotion)
    D = {}; r71 = {s: np.array(e71[(s, 'ema')][col(e71s[(s, 'ema')]['cutoff'])], dtype=np.float64) for s in SEEDS}; r71raw = {s: np.array(e71[(s, 'raw')][col(e71s[(s, 'raw')]['cutoff'])], dtype=np.float64) for s in SEEDS}
    e70_own = {s: np.array(e70[(s, 'ema')][col(E70SEL[('ema', s)]['cut'])], dtype=np.float64) for s in SEEDS}
    D['E0073_ema_minus_E0071_ema_own_looks_and_cutoffs'] = paired(ema, r71)
    D['E0073_ema_minus_E0071_ema_at_E0071_cutoffs_0.61_0.61'] = paired({s: row(s, 'ema', e71s[(s, 'ema')]['cutoff']) for s in SEEDS}, r71)
    D['E0073_raw_minus_E0071_raw_own_looks_and_cutoffs'] = paired(raw, r71raw)
    D['H0001_T_minus_E0070_quoted_constant_rate_tail_same_host_noise_reference'] = T_MINUS_E70
    D['E0073_ema_minus_E0070_ema_own_looks_and_cutoffs'] = paired(ema, e70_own)
    D['E0073_ema_minus_E0070_ema_at_E0070_cutoffs'] = paired({s: row(s, 'ema', E70SEL[('ema', s)]['cut']) for s in SEEDS}, e70_own)
    D['E0071_ema_minus_E0070_ema_own_recomputed_host_grids'] = paired(r71, e70_own)
    D['E0073_ema_minus_own_raw_with_E0071_reference'] = {**emaraw, 'E0071_ema_minus_own_raw_recomputed': paired(r71, r71raw), 'E0071_ema_minus_own_raw_quoted': E71_EMA_MINUS_RAW_QUOTED}
    D['common_cutoff_primary_E0073_ema_at_E0066_cutoffs_minus_E0066_ema'] = paired({s: row(s, 'ema', CONTROL[('ema', s)]['cut']) for s in SEEDS}, c66e); D['common_cutoff_primary_E0073_ema_at_E0066_cutoffs_minus_E0066_ema']['E0073_ema_f1_at_E0066_cutoff_by_seed'] = {str(s): float(row(s, 'ema', CONTROL[('ema', s)]['cut']).mean()) for s in SEEDS}
    D['note_E0073_minus_E0071'] = 'contains the rate effect (0.0005 against 0.001) AND cross-host drift (E0073 on this host, E0071 on arm64 re-scored by H0001 on this host); compare with H0001 T - E0070 above'
    out['descriptive_contrasts'] = D
    q = D['E0073_ema_minus_E0071_ema_own_looks_and_cutoffs']; out['q15_entry_rate_0.0005'] = {'rule': 'E0073 - E0071 (matched reference) has a positive mean with both seeds positive; the contrast includes cross-host drift', 'mean': q['mean'], 'both_seeds_positive': q['both_seeds_positive'], 'enters_Q15': bool(q['mean'] > 0 and q['both_seeds_positive'])}
    # ---- end-of-budget dynamics and NLL against E0071
    dyn = {}; nll_vs = {}
    for s in SEEDS:
        cvo = jload(base / str(s) / 'fit/ema_validation_curve.json'); sp = jload(base / str(s) / 'spliced_curves.json'); eC = sp['ema_nll_by_look']; rC = sp['raw_nll_by_look']; fo = jload(base / str(s) / 'fit/free_f1_curve.json')
        eE = e71cv[s]['validation_nll_by_epoch']; rE = e71cv[s]['raw_validation_nll_by_epoch']; fa, fb = e71f1[s]; last = nlook - 1
        dyn[str(s)] = {'window_looks': [WIN, last], 'units': {'nll': 'nats per 100,000 updates', 'f1': 'F1 per 10,000 updates'},
                       'E0073_ema_nll_slope': nll_slope(eC, WIN, last), 'E0073_raw_nll_slope': nll_slope(rC, WIN, last), 'E0071_ema_nll_slope_recomputed': nll_slope(eE, WIN, 4320), 'E0071_raw_nll_slope_recomputed': nll_slope(rE, WIN, 4320),
                       'E0071_ema_nll_slope_quoted_seed_order_7_17': E71_DYN_QUOTED['ema_nll_slope_per_1e5_updates'][SEEDS.index(s)],
                       'E0073_ema_nll_minimum_look': int(np.argmin(eC)), 'E0073_looks_between_ema_nll_minimum_and_end': int(last - np.argmin(eC)), 'E0071_ema_nll_minimum_look': int(np.argmin(eE)), 'E0071_looks_between_ema_nll_minimum_and_end': int(4320 - np.argmin(eE)),
                       'E0071_looks_between_quoted_seed_order_7_17': E71_DYN_QUOTED['looks_between_ema_nll_min_and_end'][SEEDS.index(s)],
                       'ema_f1_slope_per_10000_updates': {'E0073': {'cutoffs_0.54_0.64': f1slope(fo['looks'], fo['ema'], WIN), 'cutoffs_0.52_0.58': f1slope(fo['looks'], fo['ema_E0058_cut'], WIN)},
                                                          'E0071_recomputed': {'cutoffs_0.54_0.64': f1slope(fa['looks'], fa['ema_mean_dev_free_f1'], WIN), 'cutoffs_0.52_0.58': f1slope(fb['looks'], fb['ema_mean_dev_free_f1'], WIN)}},
                       'free_f1_last_look_E0073_ema': {'cutoffs_0.54_0.64': fo['ema'][-1], 'cutoffs_0.52_0.58': fo['ema_E0058_cut'][-1], 'look': fo['looks'][-1]}}
        n = nseg; de = np.array(cvo['validation_nll_by_look'][:n]) - np.array(eE[START_LOOK + 1:START_LOOK + 1 + n]); dr = np.array(cvo['raw_validation_nll_by_look'][:n]) - np.array(rE[START_LOOK + 1:START_LOOK + 1 + n])
        nll_vs[str(s)] = {'looks': [START_LOOK + 1, START_LOOK + n], 'ema_mean': float(de.mean()), 'ema_largest_abs': float(np.abs(de).max()), 'ema_last': float(de[-1]), 'raw_mean': float(dr.mean()), 'raw_largest_abs': float(np.abs(dr).max()), 'raw_last': float(dr[-1]),
                          'E0073_ema_min': float(min(eC)), 'E0073_ema_min_look': int(np.argmin(eC)), 'E0071_ema_min': float(min(eE[:nlook])), 'E0071_ema_min_look': int(np.argmin(eE[:nlook])), 'E0073_raw_min': float(min(rC)), 'E0073_raw_min_look': int(np.argmin(rC)), 'E0071_raw_min': float(min(rE[:nlook])), 'E0071_raw_min_look': int(np.argmin(rE[:nlook])),
                          'ema_by_look': de.tolist(), 'raw_by_look': dr.tolist(), 'note': 'E0073 (this host) minus E0071 (arm64): the rate effect mixed with cross-host drift'}
    out['end_of_budget_dynamics'] = dyn; out['nll_against_E0071_per_look'] = nll_vs
    perm = np.random.default_rng(SPLIT_SEED).permutation(64); desc = {'split_rng_seed': SPLIT_SEED, 'note': 'threshold-only; descriptive. control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    arms4 = ('E0066_raw', 'E0066_ema', 'raw', 'ema')
    for kind, fn in (('split_half_cross_fitted', lambda g: crossfit(g, perm)), ('leave_one_out', lambda g: loo(g))):
        per = {arm: {s: fn(G[(s, arm)]) for s in SEEDS} for arm in arms4}
        desc[kind] = {'control_recalibrated': {**{f'{arm}_mean_f1': float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in arms4}, 'primary_ema_minus_E0066_ema': paired(per['ema'], per['E0066_ema']), 'raw_minus_E0066_raw': paired(per['raw'], per['E0066_raw']), 'ema_minus_raw': paired(per['ema'], per['raw'])},
                      'control_locked': {'E0066_ema_locked_mean_f1': float(np.mean([c66e[s].mean() for s in SEEDS])), 'E0066_raw_locked_mean_f1': float(np.mean([c66r[s].mean() for s in SEEDS])), 'ema_mean_f1': float(np.mean([per['ema'][s].mean() for s in SEEDS])), 'raw_mean_f1': float(np.mean([per['raw'][s].mean() for s in SEEDS])),
                                         'primary_ema_minus_E0066_ema': paired(per['ema'], c66e), 'raw_minus_E0066_raw': paired(per['raw'], c66r)}}
    out['threshold_diagnostics'] = desc
    fr = AX.fragility({s: ema[s] - c66e[s] for s in SEEDS}); fr['cross_fit_conventions'] = {k: desc[k]['control_recalibrated']['primary_ema_minus_E0066_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}
    fr['cross_fit_conventions_control_locked'] = {k: desc[k]['control_locked']['primary_ema_minus_E0066_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}; out['fragility'] = fr
    gp = lambda s, nm: np.array(S1[s]['diagnostics'][nm]['prefix']['gap_per_graph'])
    tax = {}
    for nm in S1[7]['diagnostics']:
        tax[nm] = {k: int(sum(S1[s]['diagnostics'][nm]['taxonomy']['counts'][k] for s in SEEDS)) for k in S1[7]['diagnostics'][nm]['taxonomy']['counts']}
        for k in ('missed_cover_links', 'missed_because_blocked', 'missed_because_not_proposed', 'false_proposals_spacelike', 'false_proposals_comparable_non_cover', 'false_proposals_that_blocked_a_true_parent', 'correct_accepted_cover_links', 'correct_rejections_of_non_cover_pairs'):
            tax[nm][k + '_count'] = int(sum(S1[s]['diagnostics'][nm]['taxonomy'][k]['count'] for s in SEEDS))
    out['diagnostics_pooled'] = {'gap_E0073_ema_at_selected_cutoff_minus_E0066': boot(sum(gp(s, 'E0073_ema') - gp(s, 'E0066_ema') for s in SEEDS) / 2), 'gap_E0073_ema_at_E0066_cutoff_minus_E0066': boot(sum(gp(s, 'E0073_ema_at_E0066_cutoff') - gp(s, 'E0066_ema') for s in SEEDS) / 2),
                                 'mean_gap': {nm: float(np.mean([S1[s]['diagnostics'][nm]['prefix']['gap_true_prefix_minus_free_mean'] for s in SEEDS])) for nm in S1[7]['diagnostics']}, 'pooled_taxonomy_counts_over_seeds_7_17': tax}
    out['training_subset_nll_at_selected_looks'] = {str(s): S1[s]['training_subset_nll_at_selected_looks'] for s in SEEDS}
    out['end_state_relative_l2_vs_E0071'] = {str(s): S1[s]['end_state_relative_l2_vs_E0071_end_state'] for s in SEEDS}
    out['all_checks_passed'] = bool(gates_ok); jdump(base / 'summary.json', out); print('analyse done; primary', json.dumps({k: prim[k] for k in ('mean', 'ci95', 'by_seed')}), 'qualifies', out['qualifies'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=('provenance', 'preflight', 'fit', 'score', 'analyse')); ap.add_argument('--seed', type=int); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    {'provenance': stage_provenance, 'preflight': stage_preflight, 'fit': stage_fit, 'score': stage_score, 'analyse': stage_analyse}[a.stage](a)
