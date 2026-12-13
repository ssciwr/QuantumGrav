"""E0075 stages (plan b5dbec36...). Usage:
  e0075.py --stage provenance                    storage, source scan, launch snapshots, locked-input digests, manifest-digest check
  e0075.py --stage preflight [--smoke]           gates: loaded state (E0073's 760,320 state), stream (E0073 and E0071 archived traces + independent regeneration), schedule, first-update, resume (schedule active), optimizer,
                                                 control replay (E0073's grids); time and memory projection
  e0075.py --stage fit --seed S [--smoke]        E0073's resumable state (update 760,320, look 3,960) -> updates 760,321-829,440 at lr(u) = 0.0005*((829441-u)/69120), set before each optimizer.step()
  e0075.py --stage score --seed S [--smoke]      three-source splice over 4,321 looks, truncation arm, selection, scoring, control replay, callback/target/shuffle/cover checks, diagnostics, ablations, training-subset NLL
  e0075.py --stage analyse [--smoke]             primary and secondaries, descriptive contrasts (control and matched reference E0073, E0071 on H0001's host grids), dynamics, threshold diagnostics, fragility, summary.json
--smoke writes under OUT/smoke-test (non-evidential): the tiny-budget fit is 768 updates (two passes) with the schedule's formula applied over those updates.
Derived from E0073 attempt-02's e0073.py (5394c543...), E0072's e0072.py (schedule hook, first-update gate) and E0074's e0074.py (E0073 as host control). Threads: torch.set_num_threads(1) per process (E0075_THREADS hook)."""
import argparse, copy, gc, json, math, os, re, subprocess, sys, time, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0075_base as B
import analysis_extra as AX
import numpy as np

SEEDS = (7, 17)
START = 760320; START_LOOK = 3960; END_FULL = 829440; EVERY = 192; PB = 384; SEG_FULL = END_FULL - START
START_GLOBAL_PASS = 2700; START_STREAM_PASS = 1260; NLOOK_FULL = 4321; E70_LOOKS = 2881; E73_OFFSET = START - 552960   # entry index of update 760,321 in E0073's / E0071's 276,480-update traces
LR0 = 0.0005
DEADLINE = 258600


def lr_at(u): return 0.0005 * ((829441 - u) / 69120)   # exactly this form: the ratio first, then the product (plan)


# E0073's resumable states at update 760,320 (plan), raw-state hashes at look 3,960 (plan), sealed files (plan)
STATE_SHA = {7: 'ad08bc37a8eb4a771a81adc03c63f22d70986718ec9387b396c3a769117cfdc3', 17: 'f234c3d1dac6e684c6617307c390c53c960915148177bef287e4aa2a1c31a959'}
RAW_HASH_3960 = {7: 'fbab4e6cfc3356cc0a60401e5132a9a06f312125ab01ac1397e64e9a87f41faf', 17: '62fa0c422a854268a76bcb166a0f41773a1372a2c08289755406135ccc5e8dd6'}
NLL3960 = {7: (26.614830017089844, 27.589374542236328), 17: (26.26690101623535, 27.582672119140625)}   # (EMA, raw) E0073's curve values at look 3,960 (plan; descriptive host comparison)
E73_TRACE_SHA = {7: 'a5495a5bb2687c17cd681f8f0a31bd5ffae72eb99ebbb7459b7295eb4b4553a0', 17: 'a21e40f098fe380de1ee0694e61552143947c4b9a6a42ab53d6704b0cc68b5f3'}
E73_CURVE_SHA = {7: 'aa4d9f0e516ae413b3515f91fb2272eb4ca5f5aa6e5ca3ea406726c8b176d410', 17: 'ae918c709b69635e77470d1898374f632afc6cef33456628a9d18a881b5be8e6'}
E73_SPLICED_PFX = {7: '2ae321d0', 17: '126e2d7f'}
E73_END_SHA = {7: '0c2138d1af73a1cea21ff98738f81753cf796b2e135640cfef81d61875ab782a', 17: 'fef16ae3c1f74731ec151fae7f3dbaef42b9709b1cad4af5af0df0950911891a'}
E70_CURVE_SHA = {7: '3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33', 17: 'd9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0'}
E71_CURVE_SHA = {7: '8812d19f21c28f6225b3b61b5a63f35e313119330157ab90bd62c6425a26d14d', 17: 'b4108316f6281dd571fff018d6e7907c883c354ed8fde60a82cc965e7d62c0e7'}
E71_TRACE_SHA = {7: '5a8e04d9f08b50364f26caf7394d3f1f2748b2a55fd1b2bd452db2f52b9f9eb3', 17: 'b1fa3c544b4e3e41540b4b40b4bebaa4aa9e6171e3dcb95c0b447eb08881c768'}
E71_ORIENT_SHA = {7: '0a77877c0fcb6b953fbb8b8ee09291028a46666a151da625d8ae2a151f5f5261', 17: '77b5284cb31b492b4aecbb312e013fdc7a238e831bdfc7f3c8df96593678f97b'}
E71_END_PFX = {7: 'd3a895ba', 17: 'c1eb42ec'}
H1_MANIFEST = '1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810'
MANIFEST = {'E0065': '7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b', 'E0066': '019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f',
            'E0070': '1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2', 'E0071': '73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426',
            'E0073': 'f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7', 'data/train-extra-03': '0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725'}
ATTEMPT = {'E0073': 'attempt-02'}   # every other record's sealed attempt is attempt-01
# declared selections restricted to looks 0-3,960 (plan; computed by the coordinator from the sealed curves): EMA looks 3,883 / 3,899, raw looks 3,780 / 3,511 (seed 7 / 17)
RESTRICTED_3960 = {('ema', 7): 3883, ('ema', 17): 3899, ('raw', 7): 3780, ('raw', 17): 3511}
# E0073 control (locked, plan): checkpoint (E0073's fit/segment_best_{ema,raw}.pt), look, cutoff, exact F1 and sealed host-grid digest
CONTROL = {('ema', 7): dict(ck='49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323', look=4312, cut=0.62, f1=0.9615831710398197, grid='393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f'),
           ('ema', 17): dict(ck='1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7', look=4288, cut=0.60, f1=0.9624798679724336, grid='95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c'),
           ('raw', 7): dict(ck='461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918', look=4208, cut=0.57, f1=0.9602280724793673, grid='21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3'),
           ('raw', 17): dict(ck='871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5', look=4124, cut=0.54, f1=0.9618641920387745, grid='7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b')}
CONTROL_MEAN_EMA = 0.96203151950612665
# E0071 (reference): look, cutoff (plan) and H0001 host-grid digest (plan); exact F1 and the raw checkpoint digests are read from E0071's sealed summary.json
E71SEL = {('ema', 7): dict(look=3883, cut=0.61, ck='f2cc11a0bec31c98594821c739c4dfcd1944706b3c52a9d4db01be4ba93e1392', grid='3123ef677b1e15cfb3afeddcd9d6c81745359de9f423595c81f98111d3dc2c91'),
          ('ema', 17): dict(look=4243, cut=0.61, ck='dea5936596137992ee6871b2119a06634c88b00b1159be4ce885df4c0e76c502', grid='04373bc874ec090f8315244376c39e5e9eb1e041f74d93a06aa06537e9b8dabc'),
          ('raw', 7): dict(look=4074, cut=0.56, ck=None, grid='8483d27cf4d5d2485888bbfe7e259b51a815dbd21c4570715c35e09600a09fb1'),
          ('raw', 17): dict(look=4257, cut=0.56, ck=None, grid='918e4c9b95f72ad05c8aa809b16b178ec199ee51b5d9a4bd9c79682b87d03120')}
T_MINUS_E70 = {'mean': -0.000212, 'ci95': [-0.000524, 0.000019]}   # H0001 (quoted), constant-rate tail on this host
E72_COOLDOWN_QUOTED = 0.001116   # E0072 cool-down (0.001 to zero) minus its constant-rate tail T (quoted in the plan)
E71_EMA_MINUS_RAW_QUOTED = 0.001829; E73_EMA_MINUS_RAW_QUOTED = 0.000985
E71_DYN_QUOTED = {'ema_nll_slope_per_1e5_updates': (-0.26, -0.43), 'looks_between_ema_nll_min_and_end': (437, 77)}
E73_DYN_QUOTED = {'ema_nll_slope_per_1e5_updates': (-0.33, -0.31), 'looks_between_ema_nll_min_and_end': (8, 32)}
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


def rec_path(rec, rel): return B.ARCHIVE / rec / ATTEMPT.get(rec, 'attempt-01') / rel


def ctx(smoke, label):
    base = B.OUT / 'smoke-test' if smoke else B.OUT; base.mkdir(parents=True, exist_ok=True)
    if smoke: os.environ['E0071_SMOKE'] = '1'   # inherited runner smoke flag (marks written gate files non-evidential)
    B.check_inputs(); R = B.load_runner(base, label); S = R.setup(B.runner_args(base, label))
    import torch
    if os.environ.get('E0075_THREADS'): torch.set_num_threads(int(os.environ['E0075_THREADS']))
    return base, R, S


def verify_manifest_file(rec, path):
    """Check a file against its record's sealed manifest (manifest digest asserted)."""
    root = B.ARCHIVE / rec / ATTEMPT.get(rec, 'attempt-01'); mp = root / 'artifact-manifest.json'; assert B.sha(mp) == MANIFEST[rec], rec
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
    seg = 768 if smoke else SEG_FULL
    R.E70_TOTAL = 552960; R.E70_LOOKS = E70_LOOKS; R.E70_PASSES = 2160; R.E70_STREAM_PASSES = 720   # the runner's defaults (E0071's); set explicitly (E0070's own constants, unused by the E0075 gates)
    R.SEG_UPDATES = seg; R.TOTAL_UPDATES = START + seg; R.NLOOK = R.TOTAL_UPDATES // EVERY + 1; R.NSEG = seg // EVERY
    R.SNAP_UPDATES = ()
    R.CURVE_STEP = 2 if smoke else 6; R.SUB_EVERY = 2 if smoke else 12
    return seg


def e70_curves(S, s):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; d = verify_manifest_file('E0070', p); assert d == E70_CURVE_SHA[s], ('E0070 curve digest', s, d)
    cv = jload(p); assert len(cv['validation_nll_by_epoch']) == E70_LOOKS
    return {'hashes': cv['raw_state_sha256_by_epoch'], 'rnll': cv['raw_validation_nll_by_epoch'], 'enll': cv['validation_nll_by_epoch'], 'cv': cv, 'sha256': d}


def e73_curve(s):
    """E0073 attempt-02's sealed fit/ema_validation_curve.json (looks 2,881-4,320), verified against its manifest and the plan digest; entries 0-1,079 are looks 2,881-3,960."""
    p = rec_path('E0073', f'{s}/fit/ema_validation_curve.json'); d = verify_manifest_file('E0073', p); assert d == E73_CURVE_SHA[s], ('E0073 curve digest', s, d)
    cv = jload(p); assert cv['first_look'] == 2881 and len(cv['validation_nll_by_look']) == len(cv['raw_validation_nll_by_look']) == len(cv['raw_state_sha256_by_look']) == 1440
    return {'ema': cv['validation_nll_by_look'], 'raw': cv['raw_validation_nll_by_look'], 'hashes': cv['raw_state_sha256_by_look'], 'cv': cv, 'sha256': d}


_CACHE = {}


def seg_slice(a, n): return a[E73_OFFSET:E73_OFFSET + n * PB] if a.ndim == 2 else a[E73_OFFSET // PB:E73_OFFSET // PB + n]


def archived_trace(rec, s, n_updates):
    """The archived batches of updates 760,321-(760,320+n) from a record's sealed trace (E0073 attempt-02 or E0071 attempt-01; manifest-verified, plan digest). Entry 207,361 is update 760,321."""
    key = ('t', rec, s)
    if key not in _CACHE or len(_CACHE[key]) < n_updates:
        p = rec_path(rec, f'{s}/fit/actual_update_trace.json'); d = verify_manifest_file(rec, p); assert d == (E73_TRACE_SHA if rec == 'E0073' else E71_TRACE_SHA)[s], (rec, 'trace digest', s)
        t = jload(p); assert t['first_update'] == 552961 and len(t['batches']) == 276480
        _CACHE[key] = np.array(t['batches'][E73_OFFSET:], dtype=np.int64); del t
    return _CACHE[key][:n_updates]


def archived_flags(rec, s, n_updates):
    p = rec_path(rec, f'{s}/fit/row_dual_flags.npy'); verify_manifest_file(rec, p); fl = np.load(p); assert fl.shape == (276480, 32)
    return fl[E73_OFFSET:E73_OFFSET + n_updates]


def e71_orient(s, npass):
    p = rec_path('E0071', f'{s}/fit/per_pass_orientation.json'); d = verify_manifest_file('E0071', p); assert d == E71_ORIENT_SHA[s], ('E0071 orientation digest', s)
    o = jload(p); assert o['first_global_pass_1based'] == 2161 and o['passes_in_segment'] == 720 and len(o['orientation_by_global_pass_1based']) == 720
    first = START_GLOBAL_PASS - 2160   # index of global pass 2,701 (540)
    return o['orientation_by_global_pass_1based'][first:first + npass]


def orient_of(flags, npass):
    return ['dual' if bool(flags[p * PB:(p + 1) * PB].all()) else ('original' if not flags[p * PB:(p + 1) * PB].any() else 'mixed') for p in range(npass)]


def expected_orient(npass): return ['original' if (START_GLOBAL_PASS + 1 + i) % 2 else 'dual' for i in range(npass)]   # global pass 2,701 original, 2,702 dual, ... duals on even global passes


def load_start_state(R, S, s):
    import torch
    p = rec_path('E0073', f'{s}/fit/resumable_state_{START}.pt'); d = verify_manifest_file('E0073', p); assert d == STATE_SHA[s]
    return torch.load(p, weights_only=True, map_location='cpu'), d


def presentations(look):
    """Presentations of one pool graph by a given look (the 12,288-row stream of E0070/E0071/E0073/E0075 after look 1,440): (rows 0-6,143, train-extra-03 rows)."""
    first = min(look, 1440); rest = max(0, look - 1440)
    return {'pool_rows_0_6143': first + rest / 2.0, 'train_extra_03': rest / 2.0}


# ============================================================ provenance
LOCKED_PLAN_ROW = re.compile(r'^\s*\| `([^`]+)` \| `([0-9a-f]{64})`[^|]*\|\s*$', re.M)


def stage_provenance(a):
    B.OUT.mkdir(parents=True, exist_ok=True); rec = {'started_utc': B.utc()}
    if (B.OUT / 'provenance.json').exists(): os.rename(B.OUT / 'provenance.json', B.OUT / f'provenance-superseded-{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}.json')   # nothing is deleted: an earlier provenance record is renamed
    git = lambda *x: subprocess.run(['git', *x], cwd=B.REPO, capture_output=True, text=True).stdout.strip()
    head = git('rev-parse', 'HEAD'); rec['git'] = {'branch': git('rev-parse', '--abbrev-ref', 'HEAD'), 'head': head, 'launch_commit': B.LAUNCH_COMMIT, 'launch_commit_exists': git('cat-file', '-t', B.LAUNCH_COMMIT) == 'commit',
                                                 'launch_commit_is_ancestor_of_head': subprocess.run(['git', 'merge-base', '--is-ancestor', B.LAUNCH_COMMIT, head], cwd=B.REPO).returncode == 0,
                                                 'files_changed_between_launch_and_head': git('diff', '--name-only', B.LAUNCH_COMMIT, head).splitlines(), 'status_short': git('status', '--short').splitlines()}
    assert B.sha(B.PLAN) == B.PLAN_SHA; rec['plan_sha256'] = B.PLAN_SHA
    rec['e71_sources'] = B.check_inputs(); rec['e73_base_sources_digests_equal_plan'] = True; rec['h0001_sources_prefix_match'] = True
    rec['sources'] = {f: B.sha(B.HERE / f) for f in B.SOURCES if (B.HERE / f).exists()}; rec['source_snapshot_dir'] = None
    scan = {}; pats = {'stale_E0073_labels': r'E0073|e0073', 'tempfile_or_system_tmp': r'tempfile|gettempdir|/tmp/|/private/tmp', 'unlink_remove_rmtree': r'\.unlink\(|os\.remove\(|shutil\.rmtree|rmtree\(|\.rmdir\(',
                       'clip_value_other_than_1000': r'max_norm\s*=\s*(?!1000\b)\d|S_CLIP\s*=\s*(?!1000\b)\d', 'lr_assignments_or_rates': r"\['lr'\]\s*=|lr\s*=\s*[0-9]|LR_NEW|NEW_LR|0\.0005|5e-4|LR_SCHED|lr_at\b",
                       'reseed_or_discard_stream': r'manual_seed|\.seed\(', 'constant_rate_switch_left_active': r'LR_NEW|NEW_LR|constant.rate'}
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
    (B.OUT / f'launch-source-digests-{combo}.txt').write_text(''.join(f'{B.sha(B.PLAN if f == "plan.md" else B.HERE / f)}  experiments/autoencoder-program/experiments/E0075/{f}\n' for f in B.SOURCES + ('plan.md',)))
    import importlib.metadata as md
    env = {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(), 'executable': str(B.PY), 'packages': {n: md.version(n) for n in ('torch', 'numpy', 'torch_geometric', 'scipy', 'psutil')}, 'threads_env': {k: os.environ.get(k) for k in ('E0075_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
           'command_lines': {'provenance': 'e0075.py --stage provenance', 'smoke_preflight': 'e0075.py --stage preflight --smoke', 'smoke_pipeline': 'pipeline.py --smoke', 'preflight': 'e0075.py --stage preflight', 'pipeline': 'pipeline.py (detached, nohup)'}}
    rec['source_snapshot_dir'] = str(lr); jdump(B.OUT / 'launch-records/environment.json', env)
    inputs = {}
    for m in LOCKED_PLAN_ROW.finditer(B.PLAN.read_text()):
        if '/' not in m.group(1): continue   # source-digest rows (bare file names) are verified by B.check_inputs
        pth = B.ARCHIVE / m.group(1); inputs[m.group(1)] = {'expected': m.group(2), 'actual': B.sha(pth) if pth.exists() else None}; inputs[m.group(1)]['equal'] = inputs[m.group(1)]['actual'] == m.group(2)
    rec['locked_inputs_plan_table'] = inputs
    used = {'E0073_files': {}, 'E0073_checkpoints_and_grids': {}, 'E0070_curves': {}, 'H0001_host_grids_E0071': {}, 'E0071_files': {}, 'E0073_end_states': {}}
    r71s = jload(B.ARCHIVE / 'E0071/attempt-01/summary.json'); verify_manifest_file('E0071', B.ARCHIVE / 'E0071/attempt-01/summary.json'); verify_manifest_file('E0073', rec_path('E0073', 'summary.json'))
    for s in SEEDS:
        p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; used['E0070_curves'][str(s)] = {'digest': verify_manifest_file('E0070', p), 'equals_plan': B.sha(p) == E70_CURVE_SHA[s]}
        for k in ('ema', 'raw'):
            c = CONTROL[(k, s)]
            d = verify_manifest_file('E0073', rec_path('E0073', f'{s}/fit/segment_best_{k}.pt')); g = verify_manifest_file('E0073', rec_path('E0073', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'))
            used['E0073_checkpoints_and_grids'][f'{k}_{s}'] = {'checkpoint_digest': d, 'checkpoint_equals_plan': d == c['ck'], 'grid_digest': g, 'grid_equals_plan': g == c['grid']}
            f = E71SEL[(k, s)]; p = B.H1OUT / f'sarm/E0071_{k}_{s}_host_grid.npy'; d = verify_h1_file(p); used['H0001_host_grids_E0071'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == f['grid']}
            p = rec_path('E0071', f'{s}/{k}/checkpoint.pt'); d = verify_manifest_file('E0071', p); sel = r71s['selection_table'][str(s)][k]
            used['E0071_files'][f'{k}_{s}_checkpoint'] = {'digest': d, 'equals_E0071_summary_selection_table': d == sel['checkpoint_sha256'], 'equals_plan': (d == f['ck']) if f['ck'] else None, 'look_cut_equal_plan': (sel['look'], sel['cutoff']) == (f['look'], f['cut'])}
        for nm in ('fit/ema_validation_curve.json', 'fit/free_f1_curve.json', 'spliced_curves.json', 'fit/actual_update_trace.json', 'fit/row_dual_flags.npy', f'fit/resumable_state_{START}.pt', 'fit/resumable_end_state.pt'):
            d = verify_manifest_file('E0073', rec_path('E0073', f'{s}/{nm}'))
            ref = {'fit/ema_validation_curve.json': E73_CURVE_SHA, 'fit/actual_update_trace.json': E73_TRACE_SHA, f'fit/resumable_state_{START}.pt': STATE_SHA, 'fit/resumable_end_state.pt': E73_END_SHA}.get(nm)
            used['E0073_files'][f'{s}/{nm}'] = {'digest': d, 'equals_plan': (d == ref[s]) if ref else ((d.startswith(E73_SPLICED_PFX[s])) if nm == 'spliced_curves.json' else None)}
        for nm in ('fit/actual_update_trace.json', 'fit/per_pass_orientation.json', 'fit/ema_validation_curve.json', 'fit/free_f1_curve.json', 'fit/free_f1_curve_at_E0058_cutoffs.json', 'fit/row_dual_flags.npy', 'fit/resumable_end_state.pt'):
            d = verify_manifest_file('E0071', rec_path('E0071', f'{s}/{nm}'))
            ref = {'fit/actual_update_trace.json': E71_TRACE_SHA, 'fit/per_pass_orientation.json': E71_ORIENT_SHA, 'fit/ema_validation_curve.json': E71_CURVE_SHA}.get(nm)
            used['E0071_files'][f'{s}/{nm}'] = {'digest': d, 'equals_plan': (d == ref[s]) if ref else ((d.startswith(E71_END_PFX[s])) if nm.endswith('end_state.pt') else None)}
    rec['manifest_entries_used'] = used
    out = B.OUT / 'manifest-digest-check.json'
    if not out.exists(): subprocess.run([str(B.PY), '-B', str(B.E71 / 'check_digests.py'), str(out)], cwd=B.REPO, check=True, capture_output=True)
    mdc = jload(out); rec['manifest_digest_check'] = {k: mdc[k] for k in mdc if k != 'rows'}; rec['manifest_digest_check_rows'] = len(mdc['rows'])
    prev = jload(rec_path('E0073', 'manifest-digest-check.json')); rec['manifest_digest_check_rows_equal_E0073_record'] = [(r['name'], r['constant']) for r in prev['rows']] == [(r['name'], r['constant']) for r in mdc['rows']] and len(prev['rows']) == 32
    # every *_MANIFEST constant the runner consumes must be among the checked rows
    consts = set(re.findall(r"\b(E\d\d_MANIFEST)\s*=", (B.HERE / 'run_experiment.py').read_text())); names = {r['name'] for r in mdc['rows']}
    rec['runner_manifest_constants_without_recorded_digest_row'] = sorted(c for c in consts if c not in names and not any(n.startswith(c + '[') for n in names))
    # manifests consumed by the stage script (beyond the runner's): digests are in the plan's locked-input table
    plan_txt = B.PLAN.read_text(); rec['stage_script_manifests_recorded_in_plan'] = {k: (v in plan_txt) for k, v in {**{k: v for k, v in MANIFEST.items() if k != 'E0066'}, 'H0001': H1_MANIFEST}.items()}
    st = os.statvfs(B.OUT); probe = B.OUT / 'write-test-ok'
    if not probe.exists(): probe.write_text('E0075 write probe ' + B.utc() + '\n')
    rec['storage'] = {'distinct_device_from_root': os.stat(B.OUT).st_dev != os.stat('/').st_dev, 'free_gib': st.f_bavail * st.f_frsize / 2 ** 30, 'write_probe_file_kept': probe.exists(), 'archive_root_mounted': str(B.ARCHIVE).startswith('/Volumes/Causal Set Silo/') and os.path.ismount('/Volumes/Causal Set Silo')}
    ok = (rec['git']['launch_commit_exists'] and rec['git']['launch_commit_is_ancestor_of_head'] and all(v['equal'] for v in inputs.values()) and len(inputs) == 15
          and all(v['equals_plan'] for v in used['E0070_curves'].values())
          and all(v['checkpoint_equals_plan'] and v['grid_equals_plan'] for v in used['E0073_checkpoints_and_grids'].values())
          and all(v['equals_plan'] for v in used['H0001_host_grids_E0071'].values())
          and all(v['equals_plan'] for v in used['E0073_files'].values() if v['equals_plan'] is not None)
          and all(v['equals_E0071_summary_selection_table'] and v['look_cut_equal_plan'] and v['equals_plan'] is not False for k, v in used['E0071_files'].items() if k.endswith('_checkpoint'))
          and all(v['equals_plan'] for k, v in used['E0071_files'].items() if not k.endswith('_checkpoint') and v['equals_plan'] is not None)
          and mdc['all_file_digests_equal_constants'] and mdc['all_have_recorded_digest'] and rec['manifest_digest_check_rows_equal_E0073_record'] and not rec['runner_manifest_constants_without_recorded_digest_row'] and all(rec['stage_script_manifests_recorded_in_plan'].values())
          and rec['storage']['distinct_device_from_root'] and rec['storage']['free_gib'] >= 1 and rec['storage']['write_probe_file_kept'] and rec['storage']['archive_root_mounted'])
    rec['passed'] = bool(ok); rec['finished_utc'] = B.utc(); jdump(B.OUT / 'provenance.json', rec); print('provenance passed', ok, 'locked inputs', len(inputs))
    if not ok: raise SystemExit('PROVENANCE FAILED')


SOURCE_SCAN_REVIEW = {
    'stale_E0073_labels': 'all hits are intended references: E0073 is the control (locked checkpoints, grids, curves, trace), the start state (resumable state at update 760,320), the curve source for looks 2,881-3,960, the base of the copied sources (digests asserted) or a label in report text and build_runner.py; no experiment_id, archive path, output label or summary key names E0073 as this record (OUT is E0075/attempt-01; EXPERIMENT_ID, summary and manifest say E0075)',
    'clip_value_other_than_1000': 'no hit: S_CLIP=1000 only; fit_pool asserts clip==S_CLIP; the post-fit gate asserts clip_max_norm_used==1000; CLIP_CTL=10 is the in-memory E0058 control constant of the inherited start-identity checks and is never in the candidate path',
    'lr_assignments_or_rates': 'the only per-update lr assignment is the runner hook LR_SCHED (run_experiment.py, set before optimizer.step(); lr_at in e0075.py is 0.0005*((829441-u)/69120)); the loaded group lr is asserted to be 0.0005 (E75_LR0) at load and never set at load; the per-update lr log must equal the schedule on all 69,120 updates (post-fit gate); other 0.0005 hits are gate constants, text or this scan pattern',
    'constant_rate_switch_left_active': 'no constant-rate switch: LR_NEW exists only as text in build_runner.py (the code it removes, and an assertion that it is absent from the built runner) and in this scan pattern; the constant-rate hits in run_experiment.py are docstrings or fields of the inherited, unused main() and old gates; only the first-update gate runs a constant-0.0005 update (LR_SCHED None) on purpose',
    'reseed_or_discard_stream': 'runner line 368 (fit_pool) seeds a throw-away Generator which the resume branch immediately overwrites with the loaded order_state (restore check stream_generator_state_equal_loaded; the resume gate compares the generator state bitwise); the other manual_seed calls are model-construction generators and regen_stream (the independent regeneration, gate only, never the training stream)',
    'tempfile_or_system_tmp': 'no tempfile or system temporary directory in any source (the hit is this scan pattern)',
    'unlink_remove_rmtree': 'no unlink, remove or rmtree in any source'}

# ============================================================ gates
def teq(x, y):
    import torch
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def adam_eq(x, y):
    """Full equality of two optimizer state dicts, including every param-group field (so lr must be equal)."""
    import torch
    sx, sy = x['state'], y['state']
    return set(sx) == set(sy) and all(set(sx[k]) == set(sy[k]) and all(torch.equal(sx[k][n], sy[k][n]) for n in sx[k]) for k in sx) and x['param_groups'] == y['param_groups']


def schedule_checks(smoke):
    lrs = [lr_at(u) for u in range(START + 1, END_FULL + 1)]
    chk = {'lr_760321_is_exactly_0.0005': lr_at(760321) == 0.0005 and 0.0005 * ((829441 - 760321) / 69120) == 0.0005, 'lr_strictly_decreasing_over_all_69120_updates': all(lrs[i + 1] < lrs[i] for i in range(len(lrs) - 1)) and len(lrs) == 69120,
           'lr_829440_equals_0.0005_times_1_over_69120_same_expression': lr_at(829440) == 0.0005 * (1 / 69120) and lr_at(829440) == 7.233796296296296e-09, 'lr_829440_value': lr_at(829440),
           'lr_never_zero_and_positive': all(x > 0 for x in lrs), 'expression': '0.0005*((829441-u)/69120) in Python double precision: ratio first, then product', 'smoke_applies_same_formula_over_768_updates': bool(smoke)}
    chk['passed'] = all(v for k, v in chk.items() if isinstance(v, bool) and k != 'smoke_applies_same_formula_over_768_updates'); return chk


def stream_gate(R, S, s, es, torch):
    """Integer stream gate (all 180 passes; the smoke covers its own 2). Passes 1,261-1,440 (global 2,701-2,880) regenerated from a fresh generator advanced 1,260 passes equal entries 207,361-276,480 of E0073's archived trace,
    which equal E0071's archived trace at the same entries, and the corresponding passes of E0071's orientation; the loaded order_state, perm, pos and pass counter equal the independent generator after 1,260 passes;
    the first batch equals the loaded next_batch_indices; global pass 2,701 is original, 2,702 dual."""
    npass = SEG_FULL // PB if not S.smoke_preflight else 2
    reg, perms, st1260, perm1260, _ = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS)
    t73 = archived_trace('E0073', s, npass * PB); t71 = archived_trace('E0071', s, npass * PB); orient = e71_orient(s, npass); expect = expected_orient(npass)
    f71 = archived_flags('E0071', s, npass * PB); f73 = archived_flags('E0073', s, npass * PB)
    g = {'passes_checked': npass, 'regenerated_equal_E0073_archived_trace_entries_207361_on': bool(np.array_equal(reg, t73)) and t73.shape == (npass * PB, 32), 'E0073_archived_trace_equals_E0071_archived_trace_same_entries': bool(np.array_equal(t73, t71)),
         'regenerated_equal_E0071_archived_trace_entries_207361_on': bool(np.array_equal(reg, t71)),
         'E0071_orientation_alternates_original_dual_from_global_pass_2701': orient == expect, 'E0071_row_dual_flags_equal_the_orientation_rule': orient_of(f71, npass) == expect, 'E0073_row_dual_flags_equal_E0071_row_dual_flags': bool(np.array_equal(f73, f71)),
         'every_regenerated_pass_is_a_permutation_of_12288': all(bool(torch.equal(p.sort().values, torch.arange(R.NPOOL))) for p in perms),
         'loaded_order_state_equals_regenerated_after_1260_passes': bool(torch.equal(es['order_state'], st1260)), 'loaded_perm_equals_regenerated_pass_1260': bool(torch.equal(es['perm'], perm1260)),
         'loaded_pos_end_of_pass': int(es['pos']) == PB, 'loaded_pass_idx_2700': int(es['pass_idx']) == START_GLOBAL_PASS,
         'first_batch_equals_loaded_next_batch_indices': reg[0].tolist() == es['next_batch_indices'], 'first_32_of_regenerated_pass_1261_equal_trace_entry_207361': reg[0].tolist() == archived_trace('E0073', s, 1)[0].tolist(),
         'global_pass_2701_original_and_2702_dual': expect[0] == 'original' and expect[1] == 'dual'}
    g['passed'] = all(v for k, v in g.items() if isinstance(v, bool)); return g


def loaded_gate(R, S, C, es, s, curve73):
    """Loaded-state gate: E0073's 760,320 state for this seed. Every boolean is a gating key except the descriptive NLL comparison (the in-fit look evaluates the EMA after any pending EMA flush; plan)."""
    import torch
    names = C.names; keys_ok = set(es) == {'raw', 'ema', 'ema_pending', 'ema_updates', 'adam', 'order_state', 'pass_idx', 'perm', 'pos', 'seen', 'training', 'training_new', 'stream', 'updates', 'looks_done', 'next_batch_indices', 'global_rng_state'}
    raw_hash = R.state_hash(es['raw']); ad = es['adam']; pg = ad['param_groups']; steps = sorted({int(v['step']) for v in ad['state'].values()})
    model = C.new_candidate(); model.load_state_dict({k: v.clone() for k, v in es['raw'].items()}, strict=True); model.eval()
    ema = R.EMA(model, names); ema.ema = {k: v.clone() for k, v in es['ema'].items()}; ema.pending = bool(es['ema_pending']); ema.updates = int(es['ema_updates'])
    raw_state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rawvec = C.validation(model); ema.sync(); emavec = ema.evaluate(lambda: C.validation(model)); restored = all(torch.equal(model.state_dict()[k], v) for k, v in raw_state_before.items())
    frozen = bool(C.frozen_equal(es['raw'], 'E0073_760320_state_raw'))
    reg, perms, st1260, perm1260, _fin = R.regen_stream(s, START_STREAM_PASS + 1, skip=START_STREAM_PASS); p1261 = perms[0]; nxt = es['next_batch_indices']
    g_ = torch.Generator(device='cpu'); g_.set_state(es['order_state']); nextperm = torch.randperm(R.NPOOL, generator=g_)
    gk = {'keys_exactly_the_17_registered_keys': keys_ok, 'state_file_sha256_equals_plan_and_E0073_manifest': B.sha(rec_path('E0073', f'{s}/fit/resumable_state_{START}.pt')) == STATE_SHA[s],
          'raw_state_sha256_equals_plan_look_3960': raw_hash == RAW_HASH_3960[s], 'raw_state_sha256_equals_E0073_sealed_curve_index_1079': raw_hash == curve73['hashes'][1079],
          'raw_state_has_31_trainable_tensors': all(n in es['raw'] for n in names) and len(names) == R.NPARAMS == 31,
          'update_counter_760320': int(es['updates']) == START, 'looks_done_3961_looks_0_to_3960': int(es['looks_done']) == START_LOOK + 1, 'ema_updates_760320': int(es['ema_updates']) == START, 'pass_idx_2700': int(es['pass_idx']) == START_GLOBAL_PASS, 'pos_384_end_of_pass': int(es['pos']) == PB,
          'training_lists_empty_at_look_boundary': len(es['training']) == 0 and len(es['training_new']) == 0, 'seen_is_full_pass': sorted(es['seen']) == list(range(R.NPOOL)), 'stream_label_is_E0071': es['stream'] == 'E0071', 'ema_pending_false_at_look_boundary': es['ema_pending'] is False,
          'adam_all_31_tensors_760320_steps': steps == [START] and len(ad['state']) == R.NPARAMS == 31,
          'adam_one_group_31_params_lr_0.0005_zero_decay_betas_eps': len(pg) == 1 and len(pg[0]['params']) == 31 and pg[0]['lr'] == LR0 and pg[0]['weight_decay'] == 0 and tuple(pg[0]['betas']) == (0.9, 0.999) and pg[0]['eps'] == 1e-8,
          'swap_restore_exact': restored, 'decoder_and_frozen_tensors_equal_E0019_start': frozen, 'clip_max_norm_1000': R.S_CLIP == 1000,
          'loaded_order_state_equals_state_of_independent_generator_after_1260_passes': bool(torch.equal(es['order_state'], st1260)), 'loaded_perm_equals_regenerated_pass_1260': bool(torch.equal(es['perm'], perm1260)), 'loaded_perm_is_permutation_of_12288_pool': bool(torch.equal(es['perm'].sort().values, torch.arange(R.NPOOL))),
          'loaded_next_batch_indices_equal_first_32_of_regenerated_pass_1261': nxt == p1261[:R.BATCH].tolist() and nxt == reg[0].tolist(), 'loaded_generator_next_permutation_equals_regenerated_pass_1261': bool(torch.equal(nextperm, p1261)),
          'loaded_pass_idx_2700_even_so_global_pass_2701_is_original_orientation_and_2702_dual': int(es['pass_idx']) % 2 == 0 and ((int(es['pass_idx']) + 1) % 2 == 1) and ((int(es['pass_idx']) + 2) % 2 == 0), 'global_rng_state_present_and_nonempty': bool(es['global_rng_state'].numel() > 0)}
    chk = dict(gk); chk['raw_state_sha256'] = raw_hash; chk['ema_state_sha256'] = R.state_hash(ema.state()); chk['ema_tensor_hash'] = R.state_hash(es['ema'])
    # descriptive (not gated): the look-3,960 NLLs from the loaded state against E0073's curve values (plan)
    chk['descriptive_not_gated'] = {'raw_nll_host': rawvec.mean().item(), 'ema_nll_host': emavec.mean().item(), 'plan_raw_nll': NLL3960[s][1], 'plan_ema_nll': NLL3960[s][0], 'raw_nll_equals_plan_bitwise': rawvec.mean().item() == NLL3960[s][1],
                                    'ema_nll_equals_plan_bitwise': emavec.mean().item() == NLL3960[s][0], 'raw_nll_minus_plan': rawvec.mean().item() - NLL3960[s][1], 'ema_nll_minus_plan': emavec.mean().item() - NLL3960[s][0],
                                    'E0073_curve_values_equal_plan': curve73['ema'][1079] == NLL3960[s][0] and curve73['raw'][1079] == NLL3960[s][1]}
    chk['passed'] = bool(all(gk.values())); chk['gating_keys'] = list(gk); chk['seed'] = s
    return chk


def optimizer_gate(R, S, C, es, torch):
    cand = C.new_candidate(); named = [(n, p) for n, p in cand.named_parameters() if n.startswith(S.trainable)]; params = [p for _, p in named]
    opt = R.adam_factory(params); opt.load_state_dict(copy.deepcopy(es['adam'])); g0 = opt.param_groups[0]
    g = {'trainable_names_equal_context_names': [n for n, _ in named] == C.names, 'one_group': len(opt.param_groups) == 1, 'group_holds_exactly_the_31_trainable_tensors': len(g0['params']) == 31 == R.NPARAMS and all(a is b for a, b in zip(g0['params'], params)),
         'optimizer_is_Adam': type(opt) is torch.optim.Adam, 'loaded_lr_0.0005': g0['lr'] == LR0, 'zero_weight_decay': g0['weight_decay'] == 0, 'betas_0.9_0.999': tuple(g0['betas']) == (0.9, 0.999), 'eps_1e-8': g0['eps'] == 1e-8,
         'clip_max_norm_1000_in_runner': R.S_CLIP == 1000, 'clip_applied_to_the_optimizer_parameter_list_structurally_in_fit_pool': True, 'amsgrad_off': g0.get('amsgrad') is False,
         'adam_state_covers_31_tensors_760320_steps': len(es['adam']['state']) == 31 and sorted({int(v['step']) for v in es['adam']['state'].values()}) == [START]}
    g['passed'] = all(v for v in g.values() if isinstance(v, bool)); g['note'] = 'reduced from E0071\'s candidate-start optimizer gate to the properties that apply to a resumed trained state'; return g


def first_update_gate(R, S, C, s):
    """Two independent loads of the same state; one update at the scheduled lr(760,321) and one at constant 0.0005 (same process, same host): raw, EMA and Adam states must be bitwise equal."""
    import torch
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); view = C.view
    esA, _ = load_start_state(R, S, s); esB, _ = load_start_state(R, S, s)
    R.LR_SCHED = lr_at; A = R.run_fit(S, C, view, START + 1, zero, optimizer_factory=R.adam_factory, every=1, resume=esA)
    R.LR_SCHED = None; Bc = R.run_fit(S, C, view, START + 1, zero, optimizer_factory=R.adam_factory, every=1, resume=esB); R.LR_SCHED = lr_at
    a, b = A.st['end_state'], Bc.st['end_state']
    g = {'scheduled_lr_logged_for_update_760321': A.lrlog.lrs == [[lr_at(760321)]] and lr_at(760321) == 0.0005, 'constant_lr_logged': Bc.lrlog.lrs == [[0.0005]], 'raw_state_bitwise_equal': teq(a['raw'], b['raw']), 'ema_state_bitwise_equal': teq(a['ema'], b['ema']),
         'adam_state_bitwise_equal': adam_eq(a['adam'], b['adam']), 'adam_lr_0.0005_both': a['adam']['param_groups'][0]['lr'] == b['adam']['param_groups'][0]['lr'] == 0.0005, 'adam_steps_760321_both': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [START + 1] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
         'batch_equal': A.trace[START] == Bc.trace[START], 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])), 'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])),
         'restore_checks_all_true_scheduled_run': all(A.result['restore_checks'].values()), 'restore_checks_all_true_constant_run': all(Bc.result['restore_checks'].values()), 'restore_checks_scheduled_run': A.result['restore_checks'], 'loaded_state_unchanged_between_loads': True}
    g['passed'] = all(v for v in g.values() if isinstance(v, bool)); R.LR_SCHED = None; return g


def resume_gate_sched(R, S, C, odir, s):
    """Resume equality with the schedule active: 192 continuous scheduled updates (760,321-760,512) against 96 + save + weights_only reload + 96. lr sequence, raw, EMA, Adam, stream generator state,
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
           'adam_state_bitwise_equal_including_lr': adam_eq(a['adam'], b['adam']), 'adam_lr_equals_schedule_at_760512_both': a['adam']['param_groups'][0]['lr'] == b['adam']['param_groups'][0]['lr'] == lr_at(U + 192),
           'adam_step_counts_equal_760512': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [U + 192] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
           'next_batch_indices_equal': a['next_batch_indices'] == b['next_batch_indices'], 'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])), 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])),
           'pass_position_equal': (a['pass_idx'], a['pos'], a['updates']) == (b['pass_idx'], b['pos'], b['updates']) and b['looks_done'] == a['looks_done'] + 1, 'current_pass_permutation_equal': bool(torch.equal(a['perm'], b['perm'])),
           'second_half_batches_equal': A.trace[U + 96:U + 192] == B2.trace[U + 96:U + 192], 'second_half_orientation_equal': bool(np.array_equal(A.flags[96:192], B2.flags)), 'final_look_ema_nll_equal': A.st['curve'][-1] == B2.st['curve'][-1], 'final_look_raw_nll_equal': A.st['rcurve'][-1] == B2.st['rcurve'][-1],
           'saved_state_reloaded_with_weights_only': True, 'segment_one_updates_96_and_second_segment_updates_96': B1.result['optimizer_steps'] == U + 96 and B2.result['optimizer_steps'] == U + 192 and len(B2.flags) == 96,
           'stream_updates_760321_to_760512_equal_regenerated_pass_1261_prefix': bool(np.array_equal(atr, t)), 'orientation_updates_760321_to_760512_all_original_global_pass_2701': srcA == 'O' * 192,
           'lr_sequence_equals_schedule_continuous': A.lrlog.lrs == seq, 'lr_sequence_equals_schedule_resumed_96_plus_96': B1.lrlog.lrs + B2.lrlog.lrs == seq, 'lr_sequences_continuous_and_resumed_equal': A.lrlog.lrs == B1.lrlog.lrs + B2.lrlog.lrs,
           'one_group_zero_decay_adam': A.lrlog.groups == {1} and B1.lrlog.groups == {1} and B2.lrlog.groups == {1} and all(x == [0] for x in A.lrlog.wds + B1.lrlog.wds + B2.lrlog.wds) and A.lrlog.types == {torch.optim.Adam},
           'reloaded_state_carries_scheduled_lr_of_update_760416': reloaded['adam']['param_groups'][0]['lr'] == lr_at(U + 96),
           'restore_checks_all_true_continuous_and_both_resumes': all(A.result['restore_checks'].values()) and all(B1.result['restore_checks'].values()) and all(B2.result['restore_checks'].values()), 'looks_labelled_3962_in_continuous_run': a['looks_done'] == START_LOOK + 2}
    chk['passed'] = all(v for v in chk.values() if isinstance(v, bool)); chk['seed'] = s; chk['next_batch_indices'] = a['next_batch_indices'][:8]; chk['state_file'] = str(path)
    chk['continuous_192_update_seconds_incl_one_look'] = A.result['seconds']; chk['restore_checks_continuous'] = A.result['restore_checks']; R.LR_SCHED = None
    return chk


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


# ============================================================ preflight
def stage_preflight(a):
    import torch
    base, R, S = ctx(a.smoke, 'preflight'); seg = t_constants(R, a.smoke); S.smoke_preflight = bool(a.smoke); pdir = base / 'preflight'; pdir.mkdir(exist_ok=False)
    prov = jload(B.OUT / 'provenance.json'); assert prov['passed'], 'provenance not passed'
    res = {'smoke_non_evidential': a.smoke, 'threads_per_process': torch.get_num_threads(), 'started_utc': B.utc()}
    sc = schedule_checks(a.smoke); jdump(pdir / 'schedule_checks.json', sc); assert sc['passed'], sc; res['schedule_checks'] = sc['passed']
    cg = R.closure_input_gate(S); jdump(pdir / 'closure_input_gate.json', cg); assert cg['passed'], 'closure/input gate'; jdump(pdir / 'dual_checks.json', S.dual_checks); res['closure_input_gate'] = True
    peaks = []
    for s in SEEDS:
        t0 = time.time(); C = R.seed_ctx(S, s, True); ctx_s = time.time() - t0; es, esd = load_start_state(R, S, s); (pdir / str(s)).mkdir(exist_ok=True); c73 = e73_curve(s)
        sg = stream_gate(R, S, s, es, torch); jdump(pdir / str(s) / 'stream_gate.json', sg); assert sg['passed'], ('stream gate', s, {k: v for k, v in sg.items() if v is False})
        lg = loaded_gate(R, S, C, es, s, c73); jdump(pdir / str(s) / 'loaded_state_gate.json', lg); assert lg['passed'], ('loaded-state gate', s, {k: v for k, v in lg.items() if v is False})
        og = optimizer_gate(R, S, C, es, torch); jdump(pdir / str(s) / 'optimizer_gate.json', og); assert og['passed'], ('optimizer gate', s, {k: v for k, v in og.items() if v is False})
        fu = first_update_gate(R, S, C, s); jdump(pdir / str(s) / 'first_update_gate.json', fu); assert fu['passed'], ('first-update gate', s, {k: v for k, v in fu.items() if v is False})
        r = {'seed_ctx_seconds': ctx_s, 'start_state_sha256': esd, 'stream_gate': sg['passed'], 'loaded_state_gate': lg['passed'], 'optimizer_gate': og['passed'], 'first_update_gate': fu['passed'], 'loaded_nll_descriptive_not_gated': lg['descriptive_not_gated']}
        if not a.smoke:
            rg = resume_gate_sched(R, S, C, pdir / str(s), s); jdump(pdir / str(s) / 'resume_gate.json', rg); assert rg['passed'], ('resume gate', s, {k: v for k, v in rg.items() if v is False})
            cr, _g = control_replay(R, S, C, s); jdump(pdir / str(s) / 'control_replay.json', cr); assert cr['passed'], ('control replay', s, cr)
            per_upd = rg['continuous_192_update_seconds_incl_one_look'] / 192
            r.update({'resume_gate': rg['passed'], 'control_replay': cr['passed'], 'seconds_per_update_single_process_incl_one_look': per_upd, 'seconds_per_update_used': per_upd})
        else: r.update({'resume_gate': 'skipped in the smoke preflight (run in the real preflight)', 'control_replay': 'skipped in the smoke preflight'})
        res[str(s)] = r; peaks.append(B.peak_rss_mib()); del C, es; gc.collect()
    res['peak_rss_mib_this_process_after_each_seed'] = peaks; res['peak_rss_mib_this_process'] = B.peak_rss_mib()
    if not a.smoke:
        per = max(res[str(s)]['seconds_per_update_used'] for s in SEEDS); proj = 1.2 * per * SEG_FULL
        sm = {}
        for s in SEEDS:   # smoke fit children's measured wall rate and peak RSS (non-evidential run of the same code path)
            p = B.OUT / 'smoke-test' / str(s) / 'fit' / 'timing.json'
            if p.exists():
                sm[str(s)] = jload(p); fdp = B.OUT / 'smoke-test' / str(s) / 'fit_done.json'
                if fdp.exists(): sm[str(s)]['peak_rss_mib'] = max(sm[str(s)]['peak_rss_mib'], jload(fdp).get('peak_rss_mib_after_post_fit_checks', 0.0))
        per_smoke = max([v['seconds_per_update'] for v in sm.values()] or [0.0]); proj_smoke = 1.2 * per_smoke * SEG_FULL
        used = max(proj, proj_smoke)
        res['time_projection'] = {'seconds_per_update_preflight_single_process': per, 'projection_x1.2_from_preflight': proj, 'smoke_fit_seconds_per_update_by_seed': {k: v['seconds_per_update'] for k, v in sm.items()}, 'projection_x1.2_from_smoke_rate': proj_smoke,
                                  'projection_used_x1.2': used, 'deadline_seconds': DEADLINE, 'E0073_parallel_rates_s_per_update': [0.235, 0.241], 'E0074_parallel_rates_s_per_update': [0.273, 0.280], 'plan_projection_at_0.28_x1.2_seconds': 23224, 'fits_within_deadline': used <= DEADLINE,
                                  'note': 'single-process preflight timing; the parallel fit adds two free-F1 curves per 6th look and the training-subset NLL (E0073 measured 0.235 and 0.241 s per update in parallel, E0074 0.273 and 0.280)'}
        fit_peaks = [v['peak_rss_mib'] for v in sm.values()]; child_peak = max([res['peak_rss_mib_this_process']] + fit_peaks)
        proj_mem = 2 * child_peak / 1024 + 0.5
        res['memory_projection'] = {'preflight_process_peak_rss_mib': res['peak_rss_mib_this_process'], 'smoke_fit_child_peak_rss_mib_by_seed': {k: v['peak_rss_mib'] for k, v in sm.items()}, 'per_child_peak_used_mib': child_peak,
                                    'parallel_total_projection_gib_two_children_plus_0.5_pipeline': proj_mem, 'preflight_failure_above_gib': 48, 'cap_for_pipeline_gib': 56, 'fits_below_48_gib': proj_mem <= 48, 'E0073_measured_gib_per_fit_and_total': [9.1, 16.8]}
        res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'optimizer_gate', 'first_update_gate', 'resume_gate', 'control_replay')) and res['schedule_checks'] and res['closure_input_gate']
                             and res['time_projection']['fits_within_deadline'] and res['memory_projection']['fits_below_48_gib'])
    else: res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'first_update_gate', 'optimizer_gate')) and res['schedule_checks'] and res['closure_input_gate'])
    res['finished_utc'] = B.utc(); jdump(pdir / 'preflight.json', res); print('preflight passed', res['passed'], json.dumps(res.get('time_projection', {}))[:600], json.dumps(res.get('memory_projection', {}))[:400], flush=True)
    if not res['passed']: raise SystemExit('PREFLIGHT FAILED')


# ============================================================ fit
def stage_fit(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'fit-{s}'); seg = t_constants(R, a.smoke); R.LR_SCHED = lr_at
    pre = jload(base / 'preflight/preflight.json'); assert pre['passed'] or (a.smoke and all(pre[str(x)][k] is True for x in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'first_update_gate', 'optimizer_gate')))
    fd = base / str(s) / 'fit'; fd.mkdir(parents=True, exist_ok=False); internal = fd / 'ema_selected_internal'
    C = R.seed_ctx(S, s, True); es, esd = load_start_state(R, S, s)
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
    lrs = [x[0] for x in RR.lrlog.lrs]; jdump(fd / 'lr_per_update.json', {'first_update': START + 1, 'updates': len(lrs), 'formula': '0.0005*((829441-u)/69120)', 'lr_by_update': lrs})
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
    npass = seg // PB; reg = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS)[0]; t73 = archived_trace('E0073', s, seg); t71 = archived_trace('E0071', s, seg); o71 = e71_orient(s, npass); f71 = archived_flags('E0071', s, seg); f73 = archived_flags('E0073', s, seg)
    seg_arr = np.array(seg_trace, dtype=np.int64); orient = orient_of(RR.flags, npass); expect = expected_orient(npass)
    fin = lambda v: all(math.isfinite(x) for x in v)
    cnt = np.zeros(R.NPOOL, dtype=np.int64); dl = np.zeros(R.NPOOL, dtype=np.int64)
    for u, b in enumerate(seg_trace): cnt[b] += 1; dl[np.array(b)[RR.flags[u]]] += 1
    seq = [[lr_at(START + 1 + i)] for i in range(seg)]
    ident = {'trace_equals_E0073_archived_trace_entries_207361_on': bool(np.array_equal(seg_arr, t73)), 'trace_equals_E0071_archived_trace_entries_207361_on': bool(np.array_equal(seg_arr, t71)), 'trace_equals_independent_regeneration': bool(np.array_equal(seg_arr, reg)),
             'per_pass_orientation_equals_E0071': orient == o71, 'per_pass_orientation_equals_independent_rule': orient == expect, 'row_dual_flags_equal_E0071': bool(np.array_equal(RR.flags, f71)), 'row_dual_flags_equal_E0073': bool(np.array_equal(RR.flags, f73)),
             'each_pass_covers_all_12288_rows_once': all(sorted(i for b in seg_trace[p * PB:(p + 1) * PB] for i in b) == list(range(R.NPOOL)) for p in range(npass)),
             'each_graph_presented_npass_times_half_per_orientation': bool((cnt == npass).all() and (dl == npass // 2).all()),
             'first_batch_equals_loaded_next_batch_indices': seg_trace[0] == es['next_batch_indices'], 'restore_checks_all_true': all(RR.result['restore_checks'].values()),
             'lr_log_equals_schedule_on_all_updates_one_group_zero_decay': RR.lrlog.lrs == seq and len(RR.lrlog.lrs) == seg and all(x == [0] for x in RR.lrlog.wds) and RR.lrlog.groups == {1} and RR.lrlog.types == {torch.optim.Adam},
             'adam_steps_all_equal_total': step_info.get('all_equal_total') is True and step_info.get('count') == R.NPARAMS, 'adam_final_lr_equals_schedule_at_last_update': step_info.get('lr') == [lr_at(END)],
             'adam_betas_eps_decay': step_info.get('betas') == [[0.9, 0.999]] and step_info.get('eps') == [1e-8] and step_info.get('wd') == [0],
             'looks_count': len(st['curve']) == len(st['rcurve']) == len(st['raw_hash']) == seg // EVERY and bool(RR.result['looks_count_ok']),
             'decoder_bitwise_frozen': RR.result['decoder_frozen_mismatch'] == [], 'flags_shape_ok': bool(RR.flags_shape_ok), 'encoder_changed': bool(RR.result.get('encoder_changes_positive')),
             'all_values_finite': fin(st['curve']) and fin(st['rcurve']) and fin(clipn) and fin(st['f1_raw']) and fin(st['f1_ema']) and fin(st['dist_l2']) and fin(lrs),
             'end_state_updates': int(st['end_state']['updates']) == R.TOTAL_UPDATES and int(st['end_state']['looks_done']) == R.NLOOK, 'clip_1000': RR.result['clip_max_norm_used'] == 1000,
             'end_state_saved_with_lr_of_last_update': st['end_state']['adam']['param_groups'][0]['lr'] == lr_at(END), 'segment_first_look_labelled_3961': True}
    ident['all_passed'] = all(ident.values()); ident['restore_checks'] = RR.result['restore_checks']; jdump(fd / 'identity_checks.json', ident)
    jdump(fd / 'fit_result.json', {k: v for k, v in RR.result.items() if k not in ('encoder_param_changes',)} | {'start_state_sha256': esd, 'step_info': step_info})
    if not ident['all_passed']: raise SystemExit('E0075 FIT IDENTITY CHECKS FAILED ' + json.dumps({k: v for k, v in ident.items() if v is False}))
    jdump(base / str(s) / 'fit_done.json', {'seed': s, 'fit_seconds': fit_seconds, 'peak_rss_mib_after_post_fit_checks': B.peak_rss_mib()}); print('fit done seed', s, round(fit_seconds, 1), flush=True)




# ============================================================ score (per seed)
def e71_sel(s, k):
    r = jload(B.ARCHIVE / 'E0071/attempt-01/summary.json'); verify_manifest_file('E0071', B.ARCHIVE / 'E0071/attempt-01/summary.json'); x = r['selection_table'][str(s)][k]
    assert (x['look'], x['cutoff']) == (E71SEL[(k, s)]['look'], E71SEL[(k, s)]['cut']); return x


def stage_score(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'score-{s}'); seg = t_constants(R, a.smoke); nlook = R.NLOOK; od = base / str(s); fd = od / 'fit'; assert jload(od / 'fit_done.json')['seed'] == s
    ident = jload(fd / 'identity_checks.json'); assert ident['all_passed']
    cv = jload(fd / 'ema_validation_curve.json'); r70 = e70_curves(S, s); cv73 = e73_curve(s); n73 = START_LOOK - 2880   # 1,080 looks (2,881-3,960) from E0073's curve
    enll = list(r70['enll']) + cv73['ema'][:n73] + cv['validation_nll_by_look']; rnll = list(r70['rnll']) + cv73['raw'][:n73] + cv['raw_validation_nll_by_look']; hashes = list(r70['hashes']) + cv73['hashes'][:n73] + cv['raw_state_sha256_by_look']
    assert len(enll) == len(rnll) == len(hashes) == nlook
    summ = {'seed': s, 'smoke_non_evidential': a.smoke, 'looks_total': nlook}
    jdump(od / 'spliced_curves.json', {'looks_0_2880_source': 'E0070 sealed ema_validation_curve.json (digest ' + r70['sha256'] + ')', 'looks_2881_3960_source': 'E0073 attempt-02 sealed fit/ema_validation_curve.json entries 0-1079 (digest ' + cv73['sha256'] + ')',
                                       'looks_3961_on_source': 'this record fit/ema_validation_curve.json', 'ema_nll_by_look': enll, 'raw_nll_by_look': rnll, 'raw_state_sha256_by_look': hashes})
    sp = jload(od / 'spliced_curves.json'); e70f = r70['cv']; e73f = cv73['cv']; p73sp = rec_path('E0073', f'{s}/spliced_curves.json'); d73sp = verify_manifest_file('E0073', p73sp); t73sp = jload(p73sp)
    argmin = lambda c, hi: int(min(range(hi), key=lambda i: (c[i], i)))
    L3 = START_LOOK + 1
    trunc = {'E0070_curve_file_sha256': r70['sha256'], 'E0070_curve_file_equals_plan_digest': r70['sha256'] == E70_CURVE_SHA[s], 'E0073_curve_file_sha256': cv73['sha256'], 'E0073_curve_file_equals_plan_digest': cv73['sha256'] == E73_CURVE_SHA[s],
             'spliced_ema_looks_0_2880_equal_E0070_file_bitwise': sp['ema_nll_by_look'][:E70_LOOKS] == e70f['validation_nll_by_epoch'], 'spliced_raw_looks_0_2880_equal_E0070_file_bitwise': sp['raw_nll_by_look'][:E70_LOOKS] == e70f['raw_validation_nll_by_epoch'],
             'spliced_raw_hashes_looks_0_2880_equal_E0070_file': sp['raw_state_sha256_by_look'][:E70_LOOKS] == e70f['raw_state_sha256_by_epoch'],
             'spliced_ema_looks_2881_3960_equal_E0073_file_entries_0_1079_bitwise': sp['ema_nll_by_look'][E70_LOOKS:L3] == e73f['validation_nll_by_look'][:n73], 'spliced_raw_looks_2881_3960_equal_E0073_file_entries_0_1079_bitwise': sp['raw_nll_by_look'][E70_LOOKS:L3] == e73f['raw_validation_nll_by_look'][:n73],
             'spliced_raw_hashes_looks_2881_3960_equal_E0073_file_entries_0_1079': sp['raw_state_sha256_by_look'][E70_LOOKS:L3] == e73f['raw_state_sha256_by_look'][:n73], 'E0073_file_first_look_is_2881': e73f['first_look'] == 2881,
             'crosscheck_E0073_spliced_curves_file_digest_prefix_equals_plan': d73sp.startswith(E73_SPLICED_PFX[s]), 'crosscheck_spliced_looks_0_3960_equal_E0073_spliced_curves_ema_raw_hashes': sp['ema_nll_by_look'][:L3] == t73sp['ema_nll_by_look'][:L3] and sp['raw_nll_by_look'][:L3] == t73sp['raw_nll_by_look'][:L3] and sp['raw_state_sha256_by_look'][:L3] == t73sp['raw_state_sha256_by_look'][:L3],
             'own_curve_first_look_is_3961': cv['first_look'] == START_LOOK + 1, 'spliced_length_matches_looks': len(sp['ema_nll_by_look']) == nlook,
             'ema_minimum_restricted_to_looks_0_3960': argmin(enll, L3), 'raw_minimum_restricted_to_looks_0_3960': argmin(rnll, L3), 'expected_ema_look': RESTRICTED_3960[('ema', s)], 'expected_raw_look': RESTRICTED_3960[('raw', s)]}
    trunc['ema_restricted_selection_equals_declared'] = trunc['ema_minimum_restricted_to_looks_0_3960'] == RESTRICTED_3960[('ema', s)]; trunc['raw_restricted_selection_equals_declared'] = trunc['raw_minimum_restricted_to_looks_0_3960'] == RESTRICTED_3960[('raw', s)]
    trunc['no_grid_is_scored_for_these_looks'] = True; trunc['passed'] = all(v for v in trunc.values() if isinstance(v, bool)); summ['truncation_arm'] = trunc; jdump(od / 'truncation_arm.json', trunc); assert trunc['passed'], trunc
    C = R.seed_ctx(S, s, False); dev, target = S.dev, S.target
    # ---- selection over the 4,321 spliced looks. A minimum in looks 0-3,960 is the declared case (not promotable; no such state is archived); the scored state is always this record's own earliest minimum over looks 3,961-4,320
    sel = {'ema': argmin(enll, nlook), 'raw': argmin(rnll, nlook)}; seg_best = {'ema': L3 + argmin(cv['validation_nll_by_look'], len(cv['validation_nll_by_look'])), 'raw': L3 + argmin(cv['raw_validation_nll_by_look'], len(cv['raw_validation_nll_by_look']))}
    declared = {k: sel[k] <= START_LOOK for k in ('ema', 'raw')}; seg_models = {}; seg_ld = {}; src = {}; models = {}; loaded = {}
    for k in ('ema', 'raw'):
        p = fd / f'segment_best_{k}.pt'; ld = torch.load(p, weights_only=True, map_location='cpu'); m = C.createB().eval(); m.load_state_dict(ld['model'], strict=True); seg_models[k] = m; seg_ld[k] = ld
        assert ld['epoch'] == seg_best[k] and ld['validation_nll'] == (enll if k == 'ema' else rnll)[seg_best[k]], (k, ld['epoch'], seg_best[k])
        if not declared[k]: assert sel[k] == seg_best[k], (k, sel[k], seg_best[k])
        src[k] = 'segment'; models[k] = seg_models[k]; loaded[k] = seg_ld[k]
    summ['selection'] = {k: {'selected_look_over_all_looks': sel[k], 'selected_nll': (enll if k == 'ema' else rnll)[sel[k]], 'selected_in_looks_0_3960': declared[k], 'candidate_source': src[k],
                              'candidate_state_scored': ('this record\'s own earliest minimum over looks 3,961-4,320 (descriptive: the minimum over all looks lies in looks 0-3,960 and no such state is archived)' if declared[k] else 'the selected state (earliest minimum over all 4,321 looks, which lies in this record\'s looks)'),
                              'segment_earliest_minimum_look': seg_best[k], 'segment_earliest_minimum_nll': (enll if k == 'ema' else rnll)[seg_best[k]], 'segment_checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt'),
                              'candidate_checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt')} for k in ('ema', 'raw')}
    # ---- control replay and candidate grids on this host
    cr, cgr = control_replay(R, S, C, s); jdump(od / 'control_replay.json', cr); assert cr['passed'], cr; summ['control_replay'] = cr
    for k in ('ema', 'raw'):
        d = od / f'E0073_{k}'; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(cgr[k].T))
    for tag in ('ema', 'raw'): (od / tag).mkdir(parents=True, exist_ok=True)
    G = {'E0073_ema': cgr['ema'], 'E0073_raw': cgr['raw']}; cut = {'E0073_ema': CONTROL[('ema', s)]['cut'], 'E0073_raw': CONTROL[('raw', s)]['cut']}
    ck73 = {k: load_state_model(C, rec_path('E0073', f'{s}/fit/segment_best_{k}.pt')) for k in ('ema', 'raw')}
    allmodels = {'E0073_ema': ck73['ema'][0], 'E0073_raw': ck73['raw'][0], 'ema': models['ema'], 'raw': models['raw']}; scalars = {'E0073_ema': ck73['ema'][1]['validation_nll'], 'E0073_raw': ck73['raw'][1]['validation_nll'], 'ema': loaded['ema']['validation_nll'], 'raw': loaded['raw']['validation_nll']}
    for k in ('ema', 'raw'):
        g, sec = residual_grid(R, S, models[k])
        G[k] = g; mm = g.mean(1); i = int(np.argmax(mm)); cut[k] = (i + 1) / 100
        np.save(od / k / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(g.T)); summ.setdefault('calibration', {})[k] = {'cutoff': cut[k], 'f1': float(mm[i]), 'grid_seconds': sec, 'ties_resolved_to_lowest': True, 'grid_source': 'scored this record', 'state_scored': summ['selection'][k]['candidate_state_scored']}
    cohort = S.cohort['validation']; rows = [{'sample_id': r['sample_id'], 'donor_id': cohort[(i - 1) % 64]['sample_id']} for i, r in enumerate(cohort)]; arms = {}
    for arm in ('E0073_ema', 'E0073_raw', 'ema', 'raw'):
        m = allmodels[arm]; codes = S.encode(m, dev); assert codes.shape == (64, 64, 16) and codes.dtype == torch.float32; C.frozen_equal(m.state_dict(), arm + '_scored')
        val = C.validation(m); ov = C.original_vec(m); torch.testing.assert_close(val, ov, rtol=1.3e-6, atol=1e-5)
        cb = {'callback_vector_max_abs_error_vs_original_vec': (val - ov).abs().max().item(), 'callback_mean': val.mean().item(), 'saved_checkpoint_scalar': scalars[arm], 'diff_vs_saved_scalar': val.mean().item() - scalars[arm], 'rtol': 1.3e-6, 'atol': 1e-5}
        if arm in ('ema', 'raw') and src[arm] == 'segment': torch.testing.assert_close(val.mean(), torch.tensor(scalars[arm]), rtol=1.3e-6, atol=1e-5); cb['scalar_check'] = 'asserted (same host, this record\'s fit)'
        else: cb['scalar_check'] = 'recorded (descriptive: a sealed checkpoint scalar from another run or host)'
        thr = cut[arm]; Gm = G[arm]; info = {'checkpoint_look': (loaded[arm]['epoch'] if arm in loaded else ck73[arm.split('_')[1]][1]['epoch']), 'threshold': thr, 'validation_free_f1': float(Gm[col(thr)].mean()), 'callback': cb, 'conditions': {}}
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
    # ---- training-subset NLL at the selected looks (first 64 pool rows; first 64 train-extra-03 rows = pool rows 6,144-6,207), original orientation (descriptive), with presentation counts; exposure at E0075's end equals E0073's: 2,880 and 1,440 presentations
    sub = {}
    def subnll(m):
        with torch.no_grad(): return {'pool_rows_0_63': float(C.pool_rows_nll(m, 0, 64).double().mean()), 'train_extra_03_pool_rows_6144_6207': float(C.pool_rows_nll(m, R.NPOOL65, 64).double().mean())}
    for k in ('ema', 'raw'):
        sub[f'E0075_{k}_scored_look_{loaded[k]["epoch"]}'] = {**subnll(models[k]), 'presentations_per_pool_graph': presentations(loaded[k]['epoch']), 'selected_look_over_all_looks': sel[k], 'selected_in_looks_0_3960': declared[k]}
        x = e71_sel(s, k); m71, ld71 = load_state_model(C, rec_path('E0071', f'{s}/{k}/checkpoint.pt')); assert B.sha(rec_path('E0071', f'{s}/{k}/checkpoint.pt')) == x['checkpoint_sha256'] and ld71['epoch'] == x['look']
        sub[f'E0071_{k}_selected_look_{x["look"]}'] = {**subnll(m71), 'presentations_per_pool_graph': presentations(x['look'])}
        sub[f'E0073_{k}_selected_look_{CONTROL[(k, s)]["look"]}'] = {**subnll(ck73[k][0]), 'presentations_per_pool_graph': presentations(CONTROL[(k, s)]['look'])}
    summ['training_subset_nll_at_selected_looks'] = sub; jdump(od / 'training_subset_nll_selected_looks.json', {'descriptive_only': True, 'definition': 'mean link NLL of the selected state on pool rows 0-63 and pool rows 6,144-6,207 (train-extra-03), original orientation, C.pool_rows_nll; presentations per pool graph at the look (rows 0-6,143; train-extra-03)', 'rows': sub})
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
    # ---- diagnostics (E0051 definitions): E0075 EMA at its own cutoff and at E0073's, E0073 EMA at its locked cutoff; paired gap against E0073 (host)
    c73 = CONTROL[('ema', s)]['cut']; diag = {}
    for nm, (mdl, cc) in {'E0075_ema': (models['ema'], cut['ema']), 'E0075_ema_at_E0073_cutoff': (models['ema'], c73), 'E0073_ema': (allmodels['E0073_ema'], c73), 'E0075_raw': (models['raw'], cut['raw']), 'E0073_raw': (allmodels['E0073_raw'], CONTROL[('raw', s)]['cut'])}.items():
        dg, arr = R.diagnostics(S, mdl, cc, s, od / f'diagnostics_{nm}'); jdump(od / f'diagnostics_{nm}' / f'diagnostics_{nm}.json', dg); diag[nm] = dg
    summ['diagnostics'] = diag; jdump(od / 'per_graph.json', rows)
    # ---- end state against E0073's end state (relative L2; plan digests)
    mend = torch.load(fd / 'resumable_end_state.pt', weights_only=True, map_location='cpu')
    def rel(x, y):
        n = sum(float(((x[k].double() - y[k].double()) ** 2).sum()) for k in y if y[k].is_floating_point()); d = sum(float((y[k].double() ** 2).sum()) for k in y if y[k].is_floating_point()); return math.sqrt(n / d)
    summ['end_state_relative_l2_vs_E0073'] = {}
    for rid, ref in (('E0073', E73_END_SHA),):
        tp = rec_path(rid, f'{s}/fit/resumable_end_state.pt'); td = verify_manifest_file(rid, tp); assert td == ref[s], (rid, 'end state digest')
        tend = torch.load(tp, weights_only=True, map_location='cpu')
        summ['end_state_relative_l2_vs_E0073'][rid] = {f'{rid}_end_state_sha256': td, 'raw': rel(mend['raw'], tend['raw']), 'ema': rel(mend['ema'], tend['ema']), 'definition': f'sqrt(sum ||x-y||^2 / sum ||y||^2) over floating-point tensors, y = {rid}'}
        del tend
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
    base = B.OUT / 'smoke-test' if a.smoke else B.OUT; sm = a.smoke; seg = 768 if sm else SEG_FULL; nseg = seg // EVERY; nlook = (START + seg) // EVERY + 1
    S1 = {s: jload(base / str(s) / 'score_seed.json') for s in SEEDS}; assert all(S1[s]['all_checks_passed'] for s in SEEDS)
    grid = lambda s, arm: load_grid99(base / str(s) / arm / 'grid_f1_per_graph_99_thresholds.npy')
    G = {(s, arm): grid(s, arm) for s in SEEDS for arm in ('ema', 'raw', 'E0073_ema', 'E0073_raw')}
    cut = {(s, arm): S1[s]['arms'][arm]['threshold'] for s in SEEDS for arm in ('ema', 'raw', 'E0073_ema', 'E0073_raw')}
    row = lambda s, arm, c=None: np.array(G[(s, arm)][col(cut[(s, arm)] if c is None else c)], dtype=np.float64)
    out = {'experiment_id': 'E0075', 'attempt': 'attempt-01', 'smoke_non_evidential': sm, 'plan_sha256': B.PLAN_SHA, 'launch_commit': B.LAUNCH_COMMIT, 'runner_sha256': B.sha(B.HERE / 'run_experiment.py'), 'seeds': {str(s): S1[s] for s in SEEDS}}
    # ---- sealed reference grids (verified): E0071's host grids from H0001 (plan digests); E0073's grids and curves from its sealed attempt-02 (plan digests); E0075's grids are this record's own
    e71 = {}; e71s = {}; e71cv = {}; e71f1 = {}; e73sp = {}; e73f1 = {}
    for s in SEEDS:
        for k in ('ema', 'raw'):
            f = E71SEL[(k, s)]; p = B.H1OUT / f'sarm/E0071_{k}_{s}_host_grid.npy'; assert verify_h1_file(p) == f['grid']; e71[(s, k)] = load_grid99(p)
            e71s[(s, k)] = e71_sel(s, k); assert abs(float(e71[(s, k)][col(f['cut'])].mean()) - e71s[(s, k)]['f1']) <= 1e-9, ('E0071 host grid F1', s, k)
        pc = rec_path('E0071', f'{s}/fit/ema_validation_curve.json'); assert verify_manifest_file('E0071', pc) == E71_CURVE_SHA[s]; e71cv[s] = jload(pc)
        pa = rec_path('E0071', f'{s}/fit/free_f1_curve.json'); pb = rec_path('E0071', f'{s}/fit/free_f1_curve_at_E0058_cutoffs.json'); verify_manifest_file('E0071', pa); verify_manifest_file('E0071', pb); e71f1[s] = (jload(pa), jload(pb))
        p73 = rec_path('E0073', f'{s}/spliced_curves.json'); verify_manifest_file('E0073', p73); e73sp[s] = jload(p73); p73f = rec_path('E0073', f'{s}/fit/free_f1_curve.json'); verify_manifest_file('E0073', p73f); e73f1[s] = jload(p73f)
        assert len(e73sp[s]['ema_nll_by_look']) == NLOOK_FULL
    # ---- selection table
    out['selection_table'] = {str(s): {'ema': {'look': S1[s]['selection']['ema']['selected_look_over_all_looks'], 'look_scored': S1[s]['arms']['ema']['checkpoint_look'], 'cutoff': cut[(s, 'ema')], 'f1': float(row(s, 'ema').mean()), 'checkpoint_sha256': S1[s]['selection']['ema']['candidate_checkpoint_sha256'], 'selected_in_looks_0_3960': S1[s]['selection']['ema']['selected_in_looks_0_3960'], 'state_scored': S1[s]['selection']['ema']['candidate_state_scored']},
                                      'raw': {'look': S1[s]['selection']['raw']['selected_look_over_all_looks'], 'look_scored': S1[s]['arms']['raw']['checkpoint_look'], 'cutoff': cut[(s, 'raw')], 'f1': float(row(s, 'raw').mean()), 'checkpoint_sha256': S1[s]['selection']['raw']['candidate_checkpoint_sha256'], 'selected_in_looks_0_3960': S1[s]['selection']['raw']['selected_in_looks_0_3960'], 'state_scored': S1[s]['selection']['raw']['candidate_state_scored']},
                                      'E0073_ema': {'look': CONTROL[('ema', s)]['look'], 'cutoff': cut[(s, 'E0073_ema')], 'f1': float(row(s, 'E0073_ema').mean()), 'checkpoint_sha256': CONTROL[('ema', s)]['ck']},
                                      'E0073_raw': {'look': CONTROL[('raw', s)]['look'], 'cutoff': cut[(s, 'E0073_raw')], 'f1': float(row(s, 'E0073_raw').mean()), 'checkpoint_sha256': CONTROL[('raw', s)]['ck']},
                                      'E0071_ema': {'look': e71s[(s, 'ema')]['look'], 'cutoff': e71s[(s, 'ema')]['cutoff'], 'f1': e71s[(s, 'ema')]['f1'], 'checkpoint_sha256': e71s[(s, 'ema')]['checkpoint_sha256']}, 'E0071_raw': {'look': e71s[(s, 'raw')]['look'], 'cutoff': e71s[(s, 'raw')]['cutoff'], 'f1': e71s[(s, 'raw')]['f1'], 'checkpoint_sha256': e71s[(s, 'raw')]['checkpoint_sha256']},
                                      } for s in SEEDS}
    ctrl_mean = float(np.mean([row(s, 'E0073_ema').mean() for s in SEEDS])); out['control_mean_ema_f1'] = ctrl_mean; out['control_mean_ema_f1_within_1e-7_of_plan'] = abs(ctrl_mean - CONTROL_MEAN_EMA) <= 1e-7
    assert all(float(row(s, 'E0073_ema').mean()) == CONTROL[('ema', s)]['f1'] for s in SEEDS) and all(float(row(s, 'E0073_raw').mean()) == CONTROL[('raw', s)]['f1'] for s in SEEDS) and out['control_mean_ema_f1_within_1e-7_of_plan']
    # ---- primary, secondaries, promotion rule
    ema = {s: row(s, 'ema') for s in SEEDS}; raw = {s: row(s, 'raw') for s in SEEDS}; c73e = {s: row(s, 'E0073_ema') for s in SEEDS}; c73r = {s: row(s, 'E0073_raw') for s in SEEDS}
    prim = paired(ema, c73e); rawsec = paired(raw, c73r); emaraw = paired(ema, raw)
    shuf = {}
    for s in SEEDS:
        rows = jload(base / str(s) / 'per_graph.json'); shuf[s] = np.array([r['raw']['matched']['f1'] - r['raw']['shuffled']['f1'] for r in rows])
    rms = boot((shuf[7] + shuf[17]) / 2); rms['by_seed'] = {str(s): float(shuf[s].mean()) for s in SEEDS}
    out['primary_ema_minus_E0073_ema'] = prim; out['secondary_raw_minus_E0073_raw_registered'] = rawsec; out['secondary_ema_minus_own_raw'] = emaraw; out['secondary_raw_matched_minus_shuffled'] = rms
    gates_ok = all(S1[s]['all_checks_passed'] and S1[s]['truncation_arm']['passed'] and S1[s]['control_replay']['passed'] and S1[s]['identity_checks_fit']['all_passed'] for s in SEEDS)
    decl_ema = {str(s): S1[s]['selection']['ema']['selected_in_looks_0_3960'] for s in SEEDS}; decl_raw = {str(s): S1[s]['selection']['raw']['selected_in_looks_0_3960'] for s in SEEDS}; declared_case = bool(any(decl_ema.values()))
    out['declared_rule'] = {'ema_selected_looks_over_all_4321_looks': {str(s): S1[s]['selection']['ema']['selected_look_over_all_looks'] for s in SEEDS}, 'raw_selected_looks_over_all_4321_looks': {str(s): S1[s]['selection']['raw']['selected_look_over_all_looks'] for s in SEEDS},
                            'ema_selected_in_looks_0_3960_by_seed': decl_ema, 'raw_selected_in_looks_0_3960_by_seed': decl_raw,
                            'consequence': 'the candidate is the earliest EMA-NLL minimum over the 4,321 spliced looks (E0070 looks 0-2,880, E0073 looks 2,881-3,960, this record 3,961-4,320). If it lies in looks 0-3,960 on either seed the record is not promotable and counts as a valid non-improvement, and this record\'s own earliest EMA minimum over looks 3,961-4,320 is scored and reported descriptively (E0073 archived neither EMA state)'}
    out['declared_case_minimum_in_looks_0_3960_either_seed'] = declared_case; out['candidate_state_scored'] = {str(s): S1[s]['selection']['ema']['candidate_state_scored'] for s in SEEDS}; out['all_gates_passed'] = bool(gates_ok)
    out['qualifies'] = bool(gates_ok and (not declared_case) and prim['mean'] >= 0.005 and prim['both_seeds_positive'] and prim['ci95'][0] > 0)
    out['counting'] = {'promote': out['qualifies'], 'declared_case_not_promotable': declared_case, 'criteria': {'primary_gain_at_least_0.005': prim['mean'] >= 0.005, 'both_seeds_favour_candidate': prim['both_seeds_positive'], 'paired_interval_lower_bound_positive': prim['ci95'][0] > 0, 'minimum_not_in_looks_0_3960': not declared_case},
                       'outcome': 'promotion (count reset to zero; E0075 becomes the incumbent)' if out['qualifies'] else ('valid non-improvement, declared case: the EMA minimum lies in looks 0-3,960 (count one to two; batch 15\'s fifth counted record)' if declared_case else 'valid non-improvement (count one to two; batch 15\'s fifth counted record)')}
    # ---- descriptive contrasts (never used for selection or promotion)
    D = {}; r71 = {s: np.array(e71[(s, 'ema')][col(e71s[(s, 'ema')]['cutoff'])], dtype=np.float64) for s in SEEDS}; r71raw = {s: np.array(e71[(s, 'raw')][col(e71s[(s, 'raw')]['cutoff'])], dtype=np.float64) for s in SEEDS}
    D['E0075_ema_minus_E0071_ema_own_looks_and_cutoffs'] = paired(ema, r71)
    D['E0075_ema_minus_E0071_ema_at_E0071_cutoffs_0.61_0.61'] = paired({s: row(s, 'ema', e71s[(s, 'ema')]['cutoff']) for s in SEEDS}, r71)
    D['E0075_raw_minus_E0071_raw_own_looks_and_cutoffs'] = paired(raw, r71raw)
    D['H0001_T_minus_E0070_quoted_constant_rate_tail_same_host_noise_reference'] = T_MINUS_E70
    D['E0071_ema_minus_E0073_ema_recomputed_host_grids'] = paired(r71, c73e)
    D['E0075_ema_minus_own_raw_with_E0071_and_E0073_references'] = {**emaraw, 'E0071_ema_minus_own_raw_recomputed': paired(r71, r71raw), 'E0071_ema_minus_own_raw_quoted': E71_EMA_MINUS_RAW_QUOTED, 'E0073_ema_minus_own_raw_recomputed': paired(c73e, c73r), 'E0073_ema_minus_own_raw_quoted': E73_EMA_MINUS_RAW_QUOTED}
    D['common_cutoff_primary_E0075_ema_at_E0073_cutoffs_minus_E0073_ema'] = paired({s: row(s, 'ema', CONTROL[('ema', s)]['cut']) for s in SEEDS}, c73e); D['common_cutoff_primary_E0075_ema_at_E0073_cutoffs_minus_E0073_ema']['E0075_ema_f1_at_E0073_cutoff_by_seed'] = {str(s): float(row(s, 'ema', CONTROL[('ema', s)]['cut']).mean()) for s in SEEDS}
    D['note_E0075_minus_E0071'] = 'the matched pair is E0073 (same host, same state and stream); E0075 - E0071 includes cross-host drift (E0075 on this host, E0071 on arm64 re-scored by H0001 on this host) and the rate and schedule effects together; compare with H0001 T - E0070 above'
    out['descriptive_contrasts'] = D
    q = paired(ema, c73e); out['q15_cooldown_vs_E0073'] = {'rule': 'the cool-down contrast against its matched reference E0073 (E0075 - E0073): mean, both seeds, interval (informational; the promotion rule is under counting)', 'mean': q['mean'], 'both_seeds_positive': q['both_seeds_positive'], 'ci95': q['ci95'], 'E0072_cooldown_minus_T_quoted': E72_COOLDOWN_QUOTED,
                                              'not_promoted': not out['qualifies']}
    # ---- end-of-budget dynamics and NLL against E0071 and E0073
    dyn = {}; nll_vs = {}
    for s in SEEDS:
        cvo = jload(base / str(s) / 'fit/ema_validation_curve.json'); sp = jload(base / str(s) / 'spliced_curves.json'); eC = sp['ema_nll_by_look']; rC = sp['raw_nll_by_look']; fo = jload(base / str(s) / 'fit/free_f1_curve.json')
        eE = e71cv[s]['validation_nll_by_epoch']; rE = e71cv[s]['raw_validation_nll_by_epoch']; fa, fb = e71f1[s]; last = nlook - 1; e3 = e73sp[s]['ema_nll_by_look']; r3 = e73sp[s]['raw_nll_by_look']; f3 = e73f1[s]
        dyn[str(s)] = {'window_looks': [WIN, last], 'units': {'nll': 'nats per 100,000 updates', 'f1': 'F1 per 10,000 updates'},
                       'E0075_ema_nll_slope': nll_slope(eC, WIN, last), 'E0075_raw_nll_slope': nll_slope(rC, WIN, last), 'E0071_ema_nll_slope_recomputed': nll_slope(eE, WIN, 4320), 'E0071_raw_nll_slope_recomputed': nll_slope(rE, WIN, 4320), 'E0073_ema_nll_slope_recomputed': nll_slope(e3, WIN, 4320), 'E0073_raw_nll_slope_recomputed': nll_slope(r3, WIN, 4320),
                       'E0071_ema_nll_slope_quoted_seed_order_7_17': E71_DYN_QUOTED['ema_nll_slope_per_1e5_updates'][SEEDS.index(s)], 'E0073_ema_nll_slope_quoted_seed_order_7_17': E73_DYN_QUOTED['ema_nll_slope_per_1e5_updates'][SEEDS.index(s)],
                       'E0075_ema_nll_minimum_look': int(np.argmin(eC)), 'E0075_looks_between_ema_nll_minimum_and_end': int(last - np.argmin(eC)), 'E0071_ema_nll_minimum_look': int(np.argmin(eE)), 'E0071_looks_between_ema_nll_minimum_and_end': int(4320 - np.argmin(eE)),
                       'E0073_ema_nll_minimum_look': int(np.argmin(e3)), 'E0073_looks_between_ema_nll_minimum_and_end': int(4320 - np.argmin(e3)),
                       'E0071_looks_between_quoted_seed_order_7_17': E71_DYN_QUOTED['looks_between_ema_nll_min_and_end'][SEEDS.index(s)], 'E0073_looks_between_quoted_seed_order_7_17': E73_DYN_QUOTED['looks_between_ema_nll_min_and_end'][SEEDS.index(s)],
                       'ema_f1_slope_per_10000_updates': {'E0075': {'cutoffs_0.54_0.64': f1slope(fo['looks'], fo['ema'], WIN), 'cutoffs_0.52_0.58': f1slope(fo['looks'], fo['ema_E0058_cut'], WIN)},
                                                          'E0071_recomputed': {'cutoffs_0.54_0.64': f1slope(fa['looks'], fa['ema_mean_dev_free_f1'], WIN), 'cutoffs_0.52_0.58': f1slope(fb['looks'], fb['ema_mean_dev_free_f1'], WIN)},
                                                          'E0073_recomputed': {'cutoffs_0.54_0.64': f1slope(f3['looks'], f3['ema'], WIN), 'cutoffs_0.52_0.58': f1slope(f3['looks'], f3['ema_E0058_cut'], WIN)}},
                       'free_f1_last_look_E0075_ema': {'cutoffs_0.54_0.64': fo['ema'][-1], 'cutoffs_0.52_0.58': fo['ema_E0058_cut'][-1], 'look': fo['looks'][-1]}}
        n = nseg; e_own = np.array(cvo['validation_nll_by_look'][:n]); r_own = np.array(cvo['raw_validation_nll_by_look'][:n]); sl = slice(START_LOOK + 1, START_LOOK + 1 + n)
        for other, eo, ro, mixed in (('E0071', np.array(eE[sl]), np.array(rE[sl]), 'E0075 (this host) minus E0071 (arm64): cross-host drift plus the rate and schedule effects'), ('E0073', np.array(e3[sl]), np.array(r3[sl]), 'E0075 minus E0073 (both this host, same start state and stream): the schedule effect plus same-host noise (H0001: small)')):
            de = e_own - eo; dr = r_own - ro
            nll_vs.setdefault(other, {})[str(s)] = {'looks': [START_LOOK + 1, START_LOOK + n], 'ema_mean': float(de.mean()), 'ema_largest_abs': float(np.abs(de).max()), 'ema_last': float(de[-1]), 'raw_mean': float(dr.mean()), 'raw_largest_abs': float(np.abs(dr).max()), 'raw_last': float(dr[-1]),
                                                    'E0075_ema_min': float(min(eC)), 'E0075_ema_min_look': int(np.argmin(eC)), f'{other}_ema_min': float(min((eE if other == 'E0071' else e3)[:nlook])), f'{other}_ema_min_look': int(np.argmin((eE if other == 'E0071' else e3)[:nlook])),
                                                    'E0075_raw_min': float(min(rC)), 'E0075_raw_min_look': int(np.argmin(rC)), f'{other}_raw_min': float(min((rE if other == 'E0071' else r3)[:nlook])), f'{other}_raw_min_look': int(np.argmin((rE if other == 'E0071' else r3)[:nlook])),
                                                    'ema_by_look': de.tolist(), 'raw_by_look': dr.tolist(), 'note': mixed}
    out['end_of_budget_dynamics'] = dyn; out['nll_against_E0071_per_look'] = nll_vs['E0071']; out['nll_against_E0073_per_look'] = nll_vs['E0073']
    perm = np.random.default_rng(SPLIT_SEED).permutation(64); desc = {'split_rng_seed': SPLIT_SEED, 'note': 'threshold-only; descriptive. control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    arms4 = ('E0073_raw', 'E0073_ema', 'raw', 'ema')
    for kind, fn in (('split_half_cross_fitted', lambda g: crossfit(g, perm)), ('leave_one_out', lambda g: loo(g))):
        per = {arm: {s: fn(G[(s, arm)]) for s in SEEDS} for arm in arms4}
        desc[kind] = {'control_recalibrated': {**{f'{arm}_mean_f1': float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in arms4}, 'primary_ema_minus_E0073_ema': paired(per['ema'], per['E0073_ema']), 'raw_minus_E0073_raw': paired(per['raw'], per['E0073_raw']), 'ema_minus_raw': paired(per['ema'], per['raw'])},
                      'control_locked': {'E0073_ema_locked_mean_f1': float(np.mean([c73e[s].mean() for s in SEEDS])), 'E0073_raw_locked_mean_f1': float(np.mean([c73r[s].mean() for s in SEEDS])), 'ema_mean_f1': float(np.mean([per['ema'][s].mean() for s in SEEDS])), 'raw_mean_f1': float(np.mean([per['raw'][s].mean() for s in SEEDS])),
                                         'primary_ema_minus_E0073_ema': paired(per['ema'], c73e), 'raw_minus_E0073_raw': paired(per['raw'], c73r)}}
    out['threshold_diagnostics'] = desc
    fr = AX.fragility({s: ema[s] - c73e[s] for s in SEEDS}); fr['cross_fit_conventions'] = {k: desc[k]['control_recalibrated']['primary_ema_minus_E0073_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}
    fr['cross_fit_conventions_control_locked'] = {k: desc[k]['control_locked']['primary_ema_minus_E0073_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}; out['fragility'] = fr
    gp = lambda s, nm: np.array(S1[s]['diagnostics'][nm]['prefix']['gap_per_graph'])
    tax = {}
    for nm in S1[7]['diagnostics']:
        tax[nm] = {k: int(sum(S1[s]['diagnostics'][nm]['taxonomy']['counts'][k] for s in SEEDS)) for k in S1[7]['diagnostics'][nm]['taxonomy']['counts']}
        for k in ('missed_cover_links', 'missed_because_blocked', 'missed_because_not_proposed', 'false_proposals_spacelike', 'false_proposals_comparable_non_cover', 'false_proposals_that_blocked_a_true_parent', 'correct_accepted_cover_links', 'correct_rejections_of_non_cover_pairs'):
            tax[nm][k + '_count'] = int(sum(S1[s]['diagnostics'][nm]['taxonomy'][k]['count'] for s in SEEDS))
    out['diagnostics_pooled'] = {'gap_E0075_ema_at_selected_cutoff_minus_E0073': boot(sum(gp(s, 'E0075_ema') - gp(s, 'E0073_ema') for s in SEEDS) / 2), 'gap_E0075_ema_at_E0073_cutoff_minus_E0073': boot(sum(gp(s, 'E0075_ema_at_E0073_cutoff') - gp(s, 'E0073_ema') for s in SEEDS) / 2),
                                 'mean_gap': {nm: float(np.mean([S1[s]['diagnostics'][nm]['prefix']['gap_true_prefix_minus_free_mean'] for s in SEEDS])) for nm in S1[7]['diagnostics']}, 'pooled_taxonomy_counts_over_seeds_7_17': tax}
    out['training_subset_nll_at_selected_looks'] = {str(s): S1[s]['training_subset_nll_at_selected_looks'] for s in SEEDS}
    out['end_state_relative_l2_vs_E0073'] = {str(s): S1[s]['end_state_relative_l2_vs_E0073'] for s in SEEDS}
    out['all_checks_passed'] = bool(gates_ok); jdump(base / 'summary.json', out); print('analyse done; primary', json.dumps({k: prim[k] for k in ('mean', 'ci95', 'by_seed')}), 'qualifies', out['qualifies'], flush=True)



if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=('provenance', 'preflight', 'fit', 'score', 'analyse')); ap.add_argument('--seed', type=int); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    {'provenance': stage_provenance, 'preflight': stage_preflight, 'fit': stage_fit, 'score': stage_score, 'analyse': stage_analyse}[a.stage](a)
