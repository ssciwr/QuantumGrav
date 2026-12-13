"""E0074 stages (plan 26afa9b2...). Usage:
  e0074.py --stage provenance                    storage, source scan, launch snapshots, locked-input digests, manifest-digest check
  e0074.py --stage preflight [--smoke]           gates: loaded state (E0068's end state), stream (independent regeneration), rate, resume (rate 0.001), optimizer, pool, control replay (E0073), truncation-arm checks (E0068); time and memory projection
  e0074.py --stage fit --seed S [--smoke]        E0068's resumable end state (update 552,960, look 2,880, 2,880 passes of the 6,144 pool) -> updates 552,961-829,440 at the loaded Adam rate 0.001 (never set)
  e0074.py --stage score --seed S [--smoke]      splice over 4,321 looks, truncation arm, selection, scoring, control replay, callback/target/shuffle/cover checks, diagnostics, ablations, training-subset NLL at selected looks
  e0074.py --stage analyse [--smoke]             primary and secondaries, descriptive contrasts (matched reference E0071), dynamics, threshold diagnostics, fragility, summary.json
--smoke writes under OUT/smoke-test (non-evidential): the tiny-budget fit is 384 updates (two passes) at 0.001.
Derived from E0073 attempt-02's e0073.py (5394c543...), itself E0072's and H0001 attempt-02's h0001.py. Threads: torch.set_num_threads(1) per process (E0074_THREADS hook)."""
import argparse, copy, gc, json, math, os, re, subprocess, sys, time, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0074_base as B
import analysis_extra as AX
import numpy as np

SEEDS = (7, 17)
START = 552960; START_LOOK = 2880; END_FULL = 829440; EVERY = 192; PB = 192; NTRAIN = 6144; BATCH = 32
START_PASSES = 2880            # passes of the 6,144 pool consumed by the loaded state (global pass == stream pass); the segment is passes 2,881-4,320
NPASS_FULL = (END_FULL - START) // PB   # 1,440 passes of 192 batches of 32
NLOOK_FULL = 4321; E68_LOOKS = 2881
DEADLINE = 258600
LR = 0.001
# E0068's resumable end states (plan), raw-state hashes at look 2,880 (plan) and sealed curve files (plan)
STATE_SHA = {7: '321ed60bfe9b704709e388bddb27cab4e2be21075af333fef34e7f67481fac68', 17: 'f228216fd570d7dec5d8e0d8b1cd015158984eb3e78396a5658227d9dcbdeaa3'}
RAW_HASH_E68_2880 = {7: 'a84b2323308f05d0c03c7cc927112ddf81eaea0f23ffc9207e35639bdfea4fd6', 17: '758fee72343d37fb0c79b9e298f9e967d874a8c32c2b228514850afac4cd6865'}
E68_CURVE_SHA = {7: '640466bd4b52efbed39b54328c526d1498b357845d94803d67ddaa5296a2eed8', 17: '02a55448bd6c217df4af0b33e44f785526d63323b133f23a8e7e22bd4a39972a'}
E68_TRACE_SHA = {7: '0e34396b2a7baa273997994d4d2a559c76e62969ebc45067d1d0b76c99437664', 17: 'cbfe3b55d048f7fbedfd47d91d3d543897b497fd5f01186a5301085c120ec225'}
E68_ORIENT_SHA = {7: 'c0f0c657f5d1f758658a9697e079be25eb3e5256e2eb2370c2819c6b87dc2e02', 17: 'c0f0c657f5d1f758658a9697e079be25eb3e5256e2eb2370c2819c6b87dc2e02'}
E68_NLL2880 = {7: (29.367321014404297, 30.82509422302246), 17: (28.211904525756836, 31.942052841186523)}   # (EMA, raw) sealed development NLL at look 2,880 (plan; descriptive host comparison)
E71_CURVE_SHA = {7: '8812d19f21c28f6225b3b61b5a63f35e313119330157ab90bd62c6425a26d14d', 17: 'b4108316f6281dd571fff018d6e7907c883c354ed8fde60a82cc965e7d62c0e7'}
E71_END_SHA = {7: 'd3a895ba981b6bcf4b364cbf04aa0c10dacd8cabf37a7e2290e727b627299e3a', 17: 'c1eb42ecc1c2fab21e54a2da76be99331419c5d239443f073b44e825895cc1cf'}
E73_END_SHA = {7: '0c2138d1af73a1cea21ff98738f81753cf796b2e135640cfef81d61875ab782a', 17: 'fef16ae3c1f74731ec151fae7f3dbaef42b9709b1cad4af5af0df0950911891a'}
H1_MANIFEST = '1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810'
MANIFEST = {'E0065': '7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b', 'E0066': '019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f',
            'E0068': '2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b', 'E0071': '73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426',
            'E0073': 'f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7'}
ATTEMPT = {'E0073': 'attempt-02'}   # every other record's sealed attempt is attempt-01
# E0073 control (locked, plan): checkpoint (E0073's fit/segment_best_{ema,raw}.pt), look, cutoff, exact F1 and sealed host-grid digest
CONTROL = {('ema', 7): dict(ck='49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323', look=4312, cut=0.62, f1=0.9615831710398197, grid='393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f'),
           ('ema', 17): dict(ck='1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7', look=4288, cut=0.60, f1=0.9624798679724336, grid='95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c'),
           ('raw', 7): dict(ck='461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918', look=4208, cut=0.57, f1=0.9602280724793673, grid='21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3'),
           ('raw', 17): dict(ck='871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5', look=4124, cut=0.54, f1=0.9618641920387745, grid='7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b')}
CONTROL_MEAN_EMA = 0.96203151950612665
# E0068's sealed selections = the truncation arm (plan): look, cutoff, exact F1, checkpoint, arm64 grid-digest prefix
E68SEL = {('ema', 7): dict(look=2777, cut=0.65, f1=0.958536327816546, ck='ff3416c980c38bd825b1b81ae2d562bbc8ce2df50210fa592b420fd6556dea6c', grid='e7392777'),
          ('ema', 17): dict(look=2842, cut=0.63, f1=0.9597413558512926, ck='f4994bf80360994ede599165531264a811d8e4d03aafeee7c8154605ebed0a86', grid='89ac7b54'),
          ('raw', 7): dict(look=2749, cut=0.57, f1=0.9559219814836979, ck='109433cde41be28d5412278e2931b03b5ad4884a587272ed3a21817565dbb454', grid='a88fa1c6'),
          ('raw', 17): dict(look=2789, cut=0.52, f1=0.9583793487399817, ck='472d52bfe7d6c61dcd5b603c0354be8dea88e1fec3d387f1caba536fa27e7d75', grid='3c933288')}
# E0071 (matched reference): look, cutoff, checkpoint and H0001 host-grid digest (plan); exact F1 and the raw checkpoint digests are read from E0071's sealed summary.json
E71SEL = {('ema', 7): dict(look=3883, cut=0.61, ck='f2cc11a0bec31c98594821c739c4dfcd1944706b3c52a9d4db01be4ba93e1392', grid='3123ef677b1e15cfb3afeddcd9d6c81745359de9f423595c81f98111d3dc2c91'),
          ('ema', 17): dict(look=4243, cut=0.61, ck='dea5936596137992ee6871b2119a06634c88b00b1159be4ce885df4c0e76c502', grid='04373bc874ec090f8315244376c39e5e9eb1e041f74d93a06aa06537e9b8dabc'),
          ('raw', 7): dict(look=4074, cut=0.56, ck=None, grid='8483d27cf4d5d2485888bbfe7e259b51a815dbd21c4570715c35e09600a09fb1'),
          ('raw', 17): dict(look=4257, cut=0.56, ck=None, grid='918e4c9b95f72ad05c8aa809b16b178ec199ee51b5d9a4bd9c79682b87d03120')}
# E0066 EMA (previous incumbent) on H0001's host grids at its locked cutoffs (plan)
E66EMA = {7: dict(cut=0.61, grid='8c97a26e730e9441ac87d061e3f00640372c43d0198f2dab1d86254ae4e7dafc'), 17: dict(cut=0.59, grid='1db6966de0210d9342194c743879c8d72d61ad51b3bb9570858348c061bca4fb')}
T_MINUS_E70 = {'mean': -0.000212, 'ci95': [-0.000524, 0.000019]}   # H0001 (quoted), constant-rate tail on this host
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


def ctx(smoke, label):
    base = B.OUT / 'smoke-test' if smoke else B.OUT; base.mkdir(parents=True, exist_ok=True)
    if smoke: os.environ['E0074_SMOKE'] = '1'   # inherited runner smoke flag (marks written gate files non-evidential)
    B.check_inputs(); R = B.load_runner(base, label); S = R.setup(B.runner_args(base, label))
    import torch
    if os.environ.get('E0074_THREADS'): torch.set_num_threads(int(os.environ['E0074_THREADS']))
    return base, R, S


def verify_manifest_file(rec, path):
    """Check a file against its record's sealed manifest (manifest digest asserted)."""
    root = B.ARCHIVE / rec / ATTEMPT.get(rec, 'attempt-01'); mp = root / 'artifact-manifest.json'; assert B.sha(mp) == MANIFEST[rec], rec
    m = jload(mp); rel = Path(path).relative_to(root).as_posix(); row = [x for x in m['artifacts'] if x['path'] == rel]
    assert len(row) == 1, (rec, rel); d = B.sha(path); assert d == row[0]['sha256'] and Path(path).stat().st_size == row[0]['size_bytes'], (rec, rel)
    return d


def rec_path(rec, rel): return B.ARCHIVE / rec / ATTEMPT.get(rec, 'attempt-01') / rel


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
    seg = 384 if smoke else END_FULL - START
    R.SEG_UPDATES = seg; R.TOTAL_UPDATES = START + seg; R.NLOOK = R.TOTAL_UPDATES // EVERY + 1; R.NSEG = seg // EVERY
    R.SNAP_UPDATES = (START + 192,) if smoke else (622080, 725760, 760320)
    R.CURVE_STEP = 2 if smoke else 6; R.SUB_EVERY = 2 if smoke else 12
    return seg


_CACHE = {}


def e68_curves(s):
    """E0068's sealed curve file (looks 0-2,880; includes E0065's looks 0-1,440), verified against its manifest and the plan digest."""
    p = rec_path('E0068', f'{s}/fit/ema_validation_curve.json'); d = verify_manifest_file('E0068', p); assert d == E68_CURVE_SHA[s], ('E0068 curve digest', s, d)
    cv = jload(p); assert len(cv['validation_nll_by_epoch']) == len(cv['raw_validation_nll_by_epoch']) == len(cv['raw_state_sha256_by_epoch']) == E68_LOOKS
    return {'hashes': cv['raw_state_sha256_by_epoch'], 'rnll': cv['raw_validation_nll_by_epoch'], 'enll': cv['validation_nll_by_epoch'], 'cv': cv, 'sha256': d}


def e68_last_pass_batches(s):
    """The last 192 batches (updates 552,769-552,960) of E0068's archived trace (manifest-verified, plan digest) and E0068's per-pass orientation (plan digest)."""
    if ('t', s) not in _CACHE:
        p = rec_path('E0068', f'{s}/fit/actual_update_trace.json'); d = verify_manifest_file('E0068', p); assert d == E68_TRACE_SHA[s], ('E0068 trace digest', s)
        t = jload(p); assert t['first_update'] == 276481 and len(t['batches']) == 276480
        _CACHE[('t', s)] = np.array(t['batches'][-PB:], dtype=np.int64); del t
        p = rec_path('E0068', f'{s}/fit/per_pass_orientation.json'); d = verify_manifest_file('E0068', p); assert d == E68_ORIENT_SHA[s], ('E0068 orientation digest', s)
        o = jload(p); assert o['passes_total'] == START_PASSES and o['batches_per_pass'] == PB; _CACHE[('o', s)] = o
    return _CACHE[('t', s)], _CACHE[('o', s)]


def load_start_state(R, S, s):
    import torch
    p = rec_path('E0068', f'{s}/fit/resumable_end_state.pt'); d = verify_manifest_file('E0068', p); assert d == STATE_SHA[s]
    return torch.load(p, weights_only=True, map_location='cpu'), d


def regen_stream(seed, passes, skip=0):
    """Independent regeneration of E0068's stream: a fresh torch.Generator().manual_seed(seed), one randperm(6144) per pass, each cut into 192 batches of 32. `skip` passes are advanced first. Returns (batches of
    passes skip+1..passes as an int64 array, those passes' permutations, generator state after the skipped passes, the permutation of pass `skip` or None, generator state after all passes)."""
    import torch
    g = torch.Generator(device='cpu').manual_seed(seed); last = None
    for _ in range(skip): last = torch.randperm(NTRAIN, generator=g)
    st_skip = g.get_state().clone(); perms = [torch.randperm(NTRAIN, generator=g) for _ in range(passes - skip)]
    return np.array([b.tolist() for p in perms for b in p.split(BATCH)], dtype=np.int64), perms, st_skip, last, g.get_state().clone()


def orient_of(flags, npass):
    return ['dual' if bool(flags[p * PB:(p + 1) * PB].all()) else ('original' if not flags[p * PB:(p + 1) * PB].any() else 'mixed') for p in range(npass)]


def expected_orient(npass): return ['original' if (START_PASSES + 1 + i) % 2 else 'dual' for i in range(npass)]   # global pass 2,881 original, 2,882 dual, ... duals on even global passes


def presentations(lineage, look):
    """Presentations of one pool graph by a given look: (rows 0-6,143, train-extra-03 rows). E0074 and E0068 train on the 6,144 rows only (one pass of 192 batches per look); E0071 and E0073 follow E0070's 12,288-row stream after look 1,440 (half a pass per look)."""
    if lineage in ('E0074', 'E0068'): return {'pool_rows_0_6143': look, 'train_extra_03': 0}
    first = min(look, 1440); rest = max(0, look - 1440)
    return {'pool_rows_0_6143': first + rest / 2.0, 'train_extra_03': rest / 2.0}


# ============================================================ provenance
LOCKED_PLAN_ROW = re.compile(r'^\s*\| `([^`]+)` \| `([0-9a-f]{64})`[^|]*\|\s*$', re.M)   # the per_pass_orientation row carries a trailing '(both seeds)' note


def expand_braces(name):
    m = re.search(r'\{([0-9,]+)\}', name)
    if not m: return [name]
    return [name[:m.start()] + x + name[m.end():] for x in m.group(1).split(',')]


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
                       'clip_value_other_than_1000': r'max_norm\s*=\s*(?!1000\b)\d|S_CLIP\s*=\s*(?!1000\b)\d', 'lr_assignments_or_rates_other_than_0.001': r"\['lr'\]\s*=|lr\s*=\s*[0-9]|LR_NEW|NEW_LR|0\.0005|5e-4", 'schedule_left_active': r'LR_SCHED|lr_at\b|schedule',
                       'reseed_or_discard_stream': r'manual_seed|\.seed\(', 'pool_12288_or_train_extra_03_or_384_batch_pass': r'12288|12,288|NPOOL\b|train-extra-03|train_extra_03|PB\s*=\s*384|384 batches',
                       'gates_vs_E0071_trace_E0070_curves_or_H0001_E0070_grids': r'e71_trace|e71_orient|e71_flags|e70_curves|E0070.*(curve|host_grid)|TREF|483840|483,840|T_END|h1_trace|E70SEL'}
    for f in B.SOURCES:
        p = B.HERE / f
        if not p.exists(): continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for k, rx in pats.items():
                if re.search(rx, line): scan.setdefault(f, {}).setdefault(k, []).append((i, line.strip()[:200]))
    rec['source_scan_raw_hits'] = scan
    rec['source_scan_note'] = 'raw regex hits for the plan step-1 items; each is classified in source_scan_review (written by the worker after reading the hits)'
    rec['source_scan_review'] = {
        'stale_E0073_labels': 'all hits are intended references: E0073 is the control (locked checkpoints, grids, curves, end state), the base of the copied sources (digests asserted) or a label in the report text; no experiment_id, archive path or output label says E0073 (OUT is E0074/attempt-01; EXPERIMENT_ID, summary and manifest say E0074)',
        'clip_value_other_than_1000': 'no hit: S_CLIP=1000 only; fit_pool asserts clip==S_CLIP; the post-fit gate asserts clip_max_norm_used==1000; CLIP_CTL=10 is the in-memory E0058 control constant of the inherited start-identity checks and is never in the candidate path',
        'lr_assignments_or_rates_other_than_0.001': 'the runner has no lr assignment: the loaded group lr is asserted equal to LR0=0.001 (never set) and the per-update log must equal 0.001 on all 276,480 updates; 0.0005, LR_NEW and NEW_LR occur only in build_runner.py (as text it removes) and in this scan pattern',
        'schedule_left_active': 'no schedule: the hits are the text of build_runner.py and this scan pattern; the runner has no LR_SCHED hook (E0073\'s switch is removed)',
        'pool_12288_or_train_extra_03_or_384_batch_pass': 'training: fit_pool asserts N==NTRAIN=6144 (view.N=NTRAIN), PB=192, the per-pass permutation is randperm(6144), and the post-fit gate asserts max batch index < 6144. The 12,288-row constant NPOOL remains only for the loaded/cached pool arrays: train-extra-03 rows 6,144-12,287 are loaded and cached solely for the descriptive subset NLL on rows 6,144-6,207 and for the dual-check bookkeeping inherited from setup(); no batch can reach them. No 384-batch pass remains in the training path',
        'reseed_or_discard_stream': 'runner line 367 (fit_pool) seeds a throw-away Generator which the resume branch immediately overwrites with the loaded order_state (restore check stream_generator_state_equal_loaded, and the resume gate compares the generator state bitwise); the other manual_seed calls are model-construction generators. e0074.py\'s manual_seed is the independent regeneration generator (gate only, never the training stream)',
        'gates_vs_E0071_trace_E0070_curves_or_H0001_E0070_grids': 'no gate uses E0071\'s archived trace, E0070\'s curves or H0001\'s E0070 host grids: the stream gate is against the independent regeneration and E0068\'s archived trace; the hits are E0070 manifest registration inside setup() (inherited verification of the manifest chain) and docstrings',
        'tempfile_or_system_tmp': 'no tempfile or system temporary directory in any source (the hit is this scan pattern)',
        'unlink_remove_rmtree': 'no unlink, remove or rmtree in any source'}
    import hashlib as _hl, shutil
    combo = _hl.sha256(''.join(B.sha(B.HERE / f) for f in B.SOURCES if (B.HERE / f).exists()).encode()).hexdigest()[:12]
    lr = B.OUT / 'launch-records' / f'sources-{combo}'; lr.mkdir(parents=True, exist_ok=True)
    for f in B.SOURCES + ('plan.md',):
        s_ = B.PLAN if f == 'plan.md' else B.HERE / f
        if not s_.exists(): continue
        t = lr / f
        if not t.exists(): shutil.copyfile(s_, t)
        assert B.sha(t) == B.sha(s_), f
    (B.OUT / f'launch-source-digests-{combo}.txt').write_text(''.join(f'{B.sha(B.PLAN if f == "plan.md" else B.HERE / f)}  experiments/autoencoder-program/experiments/E0074/{f}\n' for f in B.SOURCES + ('plan.md',)))
    import importlib.metadata as md
    env = {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(), 'executable': str(B.PY), 'packages': {n: md.version(n) for n in ('torch', 'numpy', 'torch_geometric', 'scipy', 'psutil')}, 'threads_env': {k: os.environ.get(k) for k in ('E0074_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
           'command_lines': {'provenance': 'e0074.py --stage provenance', 'smoke_preflight': 'e0074.py --stage preflight --smoke', 'smoke_pipeline': 'pipeline.py --smoke', 'preflight': 'e0074.py --stage preflight', 'pipeline': 'pipeline.py (detached, nohup)'}}
    rec['source_snapshot_dir'] = str(lr); jdump(B.OUT / 'launch-records/environment.json', env)
    inputs = {}
    for m in LOCKED_PLAN_ROW.finditer(B.PLAN.read_text()):
        if '/' not in m.group(1): continue   # source-digest rows (bare file names) are verified by B.check_inputs
        for nm in expand_braces(m.group(1)):
            pth = B.ARCHIVE / nm; inputs[nm] = {'expected': m.group(2), 'actual': B.sha(pth) if pth.exists() else None}; inputs[nm]['equal'] = inputs[nm]['actual'] == m.group(2)
    rec['locked_inputs_plan_table'] = inputs
    used = {'E0068_files': {}, 'E0068_selected_checkpoints': {}, 'E0068_arm64_grids': {}, 'E0073_files': {}, 'E0073_checkpoints_and_grids': {}, 'H0001_host_grids_E0066': {}, 'H0001_host_grids_E0071': {}, 'E0071_files': {}}
    r71s = jload(B.ARCHIVE / 'E0071/attempt-01/summary.json'); verify_manifest_file('E0071', B.ARCHIVE / 'E0071/attempt-01/summary.json')
    r68s = jload(B.ARCHIVE / 'E0068/attempt-01/summary.json'); verify_manifest_file('E0068', B.ARCHIVE / 'E0068/attempt-01/summary.json'); verify_manifest_file('E0073', rec_path('E0073', 'summary.json'))
    for s in SEEDS:
        for nm, ref in (('fit/ema_validation_curve.json', E68_CURVE_SHA), ('fit/actual_update_trace.json', E68_TRACE_SHA), ('fit/per_pass_orientation.json', E68_ORIENT_SHA), ('fit/resumable_end_state.pt', STATE_SHA)):
            d = verify_manifest_file('E0068', rec_path('E0068', f'{s}/{nm}')); used['E0068_files'][f'{s}/{nm}'] = {'digest': d, 'equals_plan': d == ref[s]}
        for k in ('ema', 'raw'):
            e = E68SEL[(k, s)]; d = verify_manifest_file('E0068', rec_path('E0068', f'{s}/{k}/checkpoint.pt')); sel = r68s['selection_table'][str(s)][k]
            used['E0068_selected_checkpoints'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == e['ck'], 'equals_E0068_summary_selection_table': d == sel['checkpoint_sha256'], 'look_cut_f1_equal_plan': (sel['look'], sel['cutoff'], sel['f1']) == (e['look'], e['cut'], e['f1'])}
            d = verify_manifest_file('E0068', rec_path('E0068', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy')); used['E0068_arm64_grids'][f'{k}_{s}'] = {'digest': d, 'prefix_equals_plan': d.startswith(e['grid'])}
            c = CONTROL[(k, s)]
            d = verify_manifest_file('E0073', rec_path('E0073', f'{s}/fit/segment_best_{k}.pt')); g = verify_manifest_file('E0073', rec_path('E0073', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'))
            used['E0073_checkpoints_and_grids'][f'{k}_{s}'] = {'checkpoint_digest': d, 'checkpoint_equals_plan': d == c['ck'], 'grid_digest': g, 'grid_equals_plan': g == c['grid']}
            f = E71SEL[(k, s)]; p = B.H1OUT / f'sarm/E0071_{k}_{s}_host_grid.npy'; d = verify_h1_file(p); used['H0001_host_grids_E0071'][f'{k}_{s}'] = {'digest': d, 'equals_plan': d == f['grid']}
            p = rec_path('E0071', f'{s}/{k}/checkpoint.pt'); d = verify_manifest_file('E0071', p); sel = r71s['selection_table'][str(s)][k]
            used['E0071_files'][f'{k}_{s}_checkpoint'] = {'digest': d, 'equals_E0071_summary_selection_table': d == sel['checkpoint_sha256'], 'equals_plan': (d == f['ck']) if f['ck'] else None, 'look_cut_equal_plan': (sel['look'], sel['cutoff']) == (f['look'], f['cut'])}
        p = B.H1OUT / f'sarm/E0066_ema_{s}_host_grid.npy'; d = verify_h1_file(p); used['H0001_host_grids_E0066'][f'ema_{s}'] = {'digest': d, 'equals_plan': d == E66EMA[s]['grid']}
        for nm in ('fit/ema_validation_curve.json', 'fit/free_f1_curve.json', 'spliced_curves.json', 'fit/resumable_end_state.pt'):
            d = verify_manifest_file('E0073', rec_path('E0073', f'{s}/{nm}')); used['E0073_files'][f'{s}/{nm}'] = {'digest': d, 'equals_plan': (d == E73_END_SHA[s]) if nm.endswith('end_state.pt') else None}
        for nm in ('fit/actual_update_trace.json', 'fit/per_pass_orientation.json', 'fit/ema_validation_curve.json', 'fit/free_f1_curve.json', 'fit/free_f1_curve_at_E0058_cutoffs.json', 'fit/resumable_end_state.pt'):
            d = verify_manifest_file('E0071', rec_path('E0071', f'{s}/{nm}'))
            used['E0071_files'][f'{s}/{nm}'] = {'digest': d, 'equals_plan': (d == E71_CURVE_SHA[s]) if nm == 'fit/ema_validation_curve.json' else ((d == E71_END_SHA[s]) if nm.endswith('end_state.pt') else None)}
    rec['manifest_entries_used'] = used
    out = B.OUT / 'manifest-digest-check.json'
    if not out.exists(): subprocess.run([str(B.PY), '-B', str(B.E71 / 'check_digests.py'), str(out)], cwd=B.REPO, check=True, capture_output=True)
    mdc = jload(out); rec['manifest_digest_check'] = {k: mdc[k] for k in mdc if k != 'rows'}; rec['manifest_digest_check_rows'] = len(mdc['rows'])
    prev = jload(B.ARCHIVE / 'E0073/attempt-02/manifest-digest-check.json'); rec['manifest_digest_check_rows_equal_E0073_record'] = [(r['name'], r['constant']) for r in prev['rows']] == [(r['name'], r['constant']) for r in mdc['rows']] and len(prev['rows']) == 32
    # every *_MANIFEST constant the runner consumes must be among the checked rows
    consts = set(re.findall(r"\b(E\d\d_MANIFEST)\s*=", (B.HERE / 'run_experiment.py').read_text())); names = {r['name'] for r in mdc['rows']}
    rec['runner_manifest_constants_without_recorded_digest_row'] = sorted(c for c in consts if c not in names and not any(n.startswith(c + '[') for n in names))
    # manifests consumed by the stage script (beyond the runner's): digests are in the plan's locked-input table
    plan_txt = B.PLAN.read_text(); rec['stage_script_manifests_recorded_in_plan'] = {k: (v in plan_txt) for k, v in {**MANIFEST, 'H0001': H1_MANIFEST}.items()}
    st = os.statvfs(B.OUT); probe = B.OUT / 'write-test-ok'
    if not probe.exists(): probe.write_text('E0074 write probe ' + B.utc() + '\n')
    rec['storage'] = {'distinct_device_from_root': os.stat(B.OUT).st_dev != os.stat('/').st_dev, 'free_gib': st.f_bavail * st.f_frsize / 2 ** 30, 'write_probe_file_kept': probe.exists() and probe.read_text().startswith('E0074 write probe'), 'archive_root_mounted': str(B.ARCHIVE).startswith('/Volumes/Causal Set Silo/') and os.path.ismount('/Volumes/Causal Set Silo')}
    ok = (rec['git']['launch_commit_exists'] and rec['git']['launch_commit_is_ancestor_of_head'] and all(v['equal'] for v in inputs.values()) and len(inputs) == 12
          and all(v['equals_plan'] for v in used['E0068_files'].values())
          and all(v['equals_plan'] and v['equals_E0068_summary_selection_table'] and v['look_cut_f1_equal_plan'] for v in used['E0068_selected_checkpoints'].values()) and all(v['prefix_equals_plan'] for v in used['E0068_arm64_grids'].values())
          and all(v['checkpoint_equals_plan'] and v['grid_equals_plan'] for v in used['E0073_checkpoints_and_grids'].values())
          and all(v['equals_plan'] for g in ('H0001_host_grids_E0066', 'H0001_host_grids_E0071') for v in used[g].values())
          and all(v['equals_plan'] for v in used['E0073_files'].values() if v['equals_plan'] is not None)
          and all(v['equals_E0071_summary_selection_table'] and v['look_cut_equal_plan'] and v['equals_plan'] is not False for k, v in used['E0071_files'].items() if k.endswith('_checkpoint'))
          and all(v['equals_plan'] for k, v in used['E0071_files'].items() if not k.endswith('_checkpoint') and v['equals_plan'] is not None)
          and mdc['all_file_digests_equal_constants'] and mdc['all_have_recorded_digest'] and rec['manifest_digest_check_rows_equal_E0073_record'] and not rec['runner_manifest_constants_without_recorded_digest_row'] and all(rec['stage_script_manifests_recorded_in_plan'].values())
          and rec['storage']['distinct_device_from_root'] and rec['storage']['free_gib'] >= 1 and rec['storage']['write_probe_file_kept'] and rec['storage']['archive_root_mounted'])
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


def stream_gate(R, S, s, es, torch):
    """Integer stream gate. A fresh torch.Generator().manual_seed(seed) advanced 2,880 passes of randperm(6144) must equal the loaded order_state; its 2,880th permutation the loaded perm; the first 32 entries of its pass 2,881 the loaded
    next_batch_indices; the last 192 batches of E0068's archived trace (updates 552,769-552,960) must equal that 2,880th permutation cut into batches of 32. Passes 2,881-4,320 define the reference trace for updates 552,961-829,440
    (the preflight regenerates all of them; the smoke checks its first 2). Global pass 2,881 is original orientation, 2,882 dual."""
    npass = NPASS_FULL if not S.smoke_preflight else 2
    reg, perms, st2880, perm2880, _ = regen_stream(s, START_PASSES + npass, skip=START_PASSES)
    tr_last, orient68 = e68_last_pass_batches(s); expect = expected_orient(npass)
    g = {'passes_checked': npass, 'every_regenerated_pass_is_a_permutation_of_6144': all(bool(torch.equal(p.sort().values, torch.arange(NTRAIN))) for p in perms),
         'loaded_order_state_equals_independent_generator_after_2880_passes': bool(torch.equal(es['order_state'], st2880)), 'loaded_perm_equals_independent_pass_2880': bool(torch.equal(es['perm'], perm2880)),
         'loaded_pos_192_end_of_pass': int(es['pos']) == PB, 'loaded_pass_idx_2880': int(es['pass_idx']) == START_PASSES,
         'first_batch_of_pass_2881_equals_loaded_next_batch_indices': reg[0].tolist() == es['next_batch_indices'],
         'last_192_batches_of_E0068_archived_trace_equal_independent_pass_2880': bool(np.array_equal(tr_last, np.array([b.tolist() for b in perm2880.split(BATCH)], dtype=np.int64))) and tr_last.shape == (PB, BATCH),
         'E0068_orientation_last_pass_2880_is_dual': orient68['orientation_by_pass_1based'][-1] == 'dual' and len(orient68['orientation_by_pass_1based']) == 1440 and orient68['first_pass_1based'] == 1441,
         'global_pass_2881_original_and_2882_dual': expect[0] == 'original' and (npass < 2 or expect[1] == 'dual'), 'regenerated_batches_shape': list(reg.shape) == [npass * PB, BATCH]}
    g['passed'] = all(v for k, v in g.items() if isinstance(v, bool)); return g


def loaded_gate(R, S, C, es, s, r68):
    """Loaded-state gate: E0068's sealed end state is the look-2,880 state of E0068's own record and carries lr 0.001. Every boolean is a gating key; host NLL equalities against the arm64 curve are recorded, not gated."""
    import torch
    names = C.names; keys_ok = set(es) == {'raw', 'ema', 'ema_pending', 'ema_updates', 'adam', 'order_state', 'pass_idx', 'perm', 'pos', 'seen', 'training', 'updates', 'looks_done', 'next_batch_indices', 'global_rng_state'}
    raw_hash = R.state_hash(es['raw']); ad = es['adam']; pg = ad['param_groups']; steps = sorted({int(v['step']) for v in ad['state'].values()})
    model = C.new_candidate(); model.load_state_dict({k: v.clone() for k, v in es['raw'].items()}, strict=True); model.eval()
    ema = R.EMA(model, names); ema.ema = {k: v.clone() for k, v in es['ema'].items()}; ema.pending = bool(es['ema_pending']); ema.updates = int(es['ema_updates'])
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rawvec = C.validation(model); ema.sync(); emavec = ema.evaluate(lambda: C.validation(model)); restored = all(torch.equal(model.state_dict()[k], v) for k, v in before.items())
    frozen = bool(C.frozen_equal(es['raw'], 'E0068_end_state_raw'))
    chk = {'keys_exactly_the_15_keys_of_E0068_end_state': keys_ok, 'raw_state_sha256': raw_hash,
           'raw_state_sha256_equals_plan_E0068_raw_state_sha256_by_epoch_2880_and_curve_file': raw_hash == RAW_HASH_E68_2880[s] == r68['hashes'][E68_LOOKS - 1], 'raw_state_has_31_trainable_tensors': all(n in es['raw'] for n in names) and len(names) == R.NPARAMS == 31,
           'update_counter_552960': int(es['updates']) == START, 'looks_done_2881_looks_0_to_2880': int(es['looks_done']) == E68_LOOKS, 'ema_updates_552960': int(es['ema_updates']) == START, 'pass_idx_2880': int(es['pass_idx']) == START_PASSES, 'pos_192_end_of_pass': int(es['pos']) == PB,
           'training_list_empty_at_look_boundary': len(es['training']) == 0, 'seen_is_full_pass_of_6144': sorted(es['seen']) == list(range(NTRAIN)), 'ema_pending_false_at_look_boundary': es['ema_pending'] is False,
           'adam_step_counts': steps, 'adam_all_31_tensors_552960_steps': steps == [START] and len(ad['state']) == R.NPARAMS == 31,
           'adam_one_group_31_params_lr_0.001_zero_decay_betas_eps': len(pg) == 1 and len(pg[0]['params']) == 31 and pg[0]['lr'] == LR and pg[0]['weight_decay'] == 0 and tuple(pg[0]['betas']) == (0.9, 0.999) and pg[0]['eps'] == 1e-8,
           'clip_max_norm_1000_in_runner': R.S_CLIP == 1000, 'swap_restore_exact': restored, 'decoder_and_frozen_tensors_equal_E0019_start': frozen, 'global_rng_state_present_and_nonempty': bool(es['global_rng_state'].numel() > 0),
           'loaded_perm_is_permutation_of_6144_pool': bool(torch.equal(es['perm'].sort().values, torch.arange(NTRAIN))), 'state_file_sha256_equals_plan': B.sha(B.ARCHIVE / f'E0068/attempt-01/{s}/fit/resumable_end_state.pt') == STATE_SHA[s]}
    chk['xhost_not_gated'] = {'raw_nll_equals_sealed_look_2880_bitwise': rawvec.mean().item() == E68_NLL2880[s][1] == r68['rnll'][E68_LOOKS - 1], 'ema_nll_equals_sealed_look_2880_bitwise': emavec.mean().item() == E68_NLL2880[s][0] == r68['enll'][E68_LOOKS - 1]}
    chk['raw_nll'] = rawvec.mean().item(); chk['ema_nll'] = emavec.mean().item(); chk['raw_nll_host_minus_sealed_look_2880'] = chk['raw_nll'] - r68['rnll'][E68_LOOKS - 1]; chk['ema_nll_host_minus_sealed_look_2880'] = chk['ema_nll'] - r68['enll'][E68_LOOKS - 1]
    chk['ema_state_sha256'] = R.state_hash(ema.state())
    req = [k for k, v in chk.items() if isinstance(v, bool)]; chk['gating_keys'] = req; chk['passed'] = bool(all(chk[k] for k in req)); chk['seed'] = s
    return chk


def optimizer_gate(R, S, C, es, torch):
    cand = C.new_candidate(); named = [(n, p) for n, p in cand.named_parameters() if n.startswith(S.trainable)]; params = [p for _, p in named]
    opt = R.adam_factory(params); opt.load_state_dict(copy.deepcopy(es['adam'])); g0 = opt.param_groups[0]
    g = {'trainable_names_equal_context_names': [n for n, _ in named] == C.names, 'one_group': len(opt.param_groups) == 1, 'group_holds_exactly_the_31_trainable_tensors': len(g0['params']) == 31 == R.NPARAMS and all(a is b for a, b in zip(g0['params'], params)),
         'optimizer_is_Adam': type(opt) is torch.optim.Adam, 'loaded_lr_0.001': g0['lr'] == LR, 'zero_weight_decay': g0['weight_decay'] == 0, 'betas_0.9_0.999': tuple(g0['betas']) == (0.9, 0.999), 'eps_1e-8': g0['eps'] == 1e-8,
         'clip_max_norm_1000_in_runner': R.S_CLIP == 1000, 'clip_applied_to_the_optimizer_parameter_list_structurally_in_fit_pool': True, 'amsgrad_off': g0.get('amsgrad') is False,
         'adam_state_covers_31_tensors_552960_steps': len(es['adam']['state']) == 31 and sorted({int(v['step']) for v in es['adam']['state'].values()}) == [START]}
    g['passed'] = all(v for v in g.values() if isinstance(v, bool)); g['note'] = 'reduced from E0071\'s candidate-start optimizer gate to the properties that apply to a resumed trained state'; return g


def resume_gate(R, S, C, odir, s):
    """Resume equality at rate 0.001: 192 continuous updates (552,961-553,152, global pass 2,881, original orientation) against 96 + save + weights_only reload + 96. lr sequence, raw, EMA, Adam, stream generator state,
    permutation, position, next-batch indices and global RNG must be bitwise equal (gating)."""
    import torch
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); view = C.view; U = START; es, _ = load_start_state(R, S, s)
    A = R.run_fit(S, C, view, U + 192, zero, optimizer_factory=R.adam_factory, every=192, resume=es)
    B1 = R.run_fit(S, C, view, U + 96, zero, optimizer_factory=R.adam_factory, every=96, resume=es)
    odir = Path(odir); odir.mkdir(parents=True, exist_ok=True); path = odir / 'resume_gate_state_96.pt'; assert not path.exists(); torch.save(B1.st['end_state'], path); reloaded = torch.load(path, weights_only=True, map_location='cpu')
    B2 = R.run_fit(S, C, view, U + 192, zero, optimizer_factory=R.adam_factory, every=96, resume=reloaded)
    a, b = A.st['end_state'], B2.st['end_state']
    t = regen_stream(s, START_PASSES + 1, skip=START_PASSES)[0][:192]; atr = np.array(A.trace[U:], dtype=np.int64)
    srcA = ''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in A.flags); seq = [[LR]] * 192
    chk = {'raw_state_bitwise_equal': teq(a['raw'], b['raw']), 'ema_state_bitwise_equal': teq(a['ema'], b['ema']), 'ema_pending_and_update_count_equal': (a['ema_pending'], a['ema_updates']) == (b['ema_pending'], b['ema_updates']),
           'adam_state_bitwise_equal_including_lr': adam_eq(a['adam'], b['adam']), 'adam_lr_0.001_both': a['adam']['param_groups'][0]['lr'] == b['adam']['param_groups'][0]['lr'] == LR,
           'adam_step_counts_equal_553152': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [U + 192] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
           'next_batch_indices_equal': a['next_batch_indices'] == b['next_batch_indices'], 'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])), 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])),
           'pass_position_equal': (a['pass_idx'], a['pos'], a['updates']) == (b['pass_idx'], b['pos'], b['updates']) and b['looks_done'] == a['looks_done'] + 1, 'current_pass_permutation_equal': bool(torch.equal(a['perm'], b['perm'])),
           'second_half_batches_equal': A.trace[U + 96:U + 192] == B2.trace[U + 96:U + 192], 'second_half_orientation_equal': bool(np.array_equal(A.flags[96:192], B2.flags)), 'final_look_ema_nll_equal': A.st['curve'][-1] == B2.st['curve'][-1], 'final_look_raw_nll_equal': A.st['rcurve'][-1] == B2.st['rcurve'][-1],
           'saved_state_reloaded_with_weights_only': True, 'segment_one_updates_96_and_second_segment_updates_96': B1.result['optimizer_steps'] == U + 96 and B2.result['optimizer_steps'] == U + 192 and len(B2.flags) == 96,
           'stream_updates_552961_to_553152_equal_independent_pass_2881': bool(np.array_equal(atr, t)), 'orientation_updates_552961_to_553152_all_original_global_pass_2881': srcA == 'O' * 192,
           'lr_sequence_0.001_continuous': A.lrlog.lrs == seq, 'lr_sequence_0.001_resumed_96_plus_96': B1.lrlog.lrs + B2.lrlog.lrs == seq, 'lr_sequences_continuous_and_resumed_equal': A.lrlog.lrs == B1.lrlog.lrs + B2.lrlog.lrs,
           'one_group_zero_decay_adam': A.lrlog.groups == {1} and B1.lrlog.groups == {1} and B2.lrlog.groups == {1} and all(x == [0] for x in A.lrlog.wds + B1.lrlog.wds + B2.lrlog.wds) and A.lrlog.types == {torch.optim.Adam},
           'reloaded_state_carries_lr_0.001': reloaded['adam']['param_groups'][0]['lr'] == LR,
           'restore_checks_all_true_continuous_and_both_resumes': all(A.result['restore_checks'].values()) and all(B1.result['restore_checks'].values()) and all(B2.result['restore_checks'].values()), 'looks_labelled_2882_in_continuous_run': a['looks_done'] == START_LOOK + 2,
           'stream_label_E0074_in_saved_state': a['stream'] == 'E0074' and reloaded['stream'] == 'E0074'}
    chk['passed'] = all(v for v in chk.values() if isinstance(v, bool)); chk['seed'] = s; chk['next_batch_indices'] = a['next_batch_indices'][:8]; chk['state_file'] = str(path)
    chk['continuous_192_update_seconds_incl_one_look'] = A.result['seconds']; chk['restore_checks_continuous'] = A.result['restore_checks']
    return chk


def pool_gate(R, S, C):
    """Pool gate (rows 0-6,143 = E0068's pool; no train-extra-03 row can be trained): the view trains on N = 6,144 rows (192 batches per pass); the loaded pool rows 0-6,143 equal E0065's loading path and the same loader's output E0070 sealed (fingerprint-list digest);
    E0068's sealed dual checks agree; the dual of every row is its flipped, transposed original; a dual-presented batch of pool rows passes the training path with a finite loss. Rows 6,144-6,207 (train-extra-03) stay cached for the descriptive subset NLL only."""
    import torch
    view = C.view; flip = lambda x: x.flip(-1).flip(-2).transpose(-1, -2); dc = S.dual_checks; cmp68 = dc['pool_rows_0_6143_vs_E0068_sealed_dual_checks']
    m = C.new_candidate(); m.train(); m.requires_grad_(False)
    for n_, p_ in m.named_parameters():
        if n_.startswith(S.trainable): p_.requires_grad_(True)
    C.rev = torch.zeros(R.NPOOL, dtype=torch.bool); idx = torch.cat([torch.arange(0, 16), torch.arange(NTRAIN - 16, NTRAIN)]); C.flag_log = []
    loss = C.train_batch(view, m, idx, True); dual_ok = bool(torch.isfinite(loss).all()) and bool(C.flag_log[-1].all())
    e70d = S.e70dual   # E0070's sealed dual checks (manifest-verified in the runner's setup): the same loader's output for rows 0-6,143
    g = {'view_trains_on_6144_rows': view.N == NTRAIN == 6144, 'batches_per_pass_192': NTRAIN // BATCH == PB == 192, 'view_rows_0_6143_equal_pool_cover': bool(torch.equal(view.train[3][:NTRAIN], S.pool_cover[:NTRAIN])),
         'duals_equal_flipped_transposed_originals_all_loaded_rows': bool(torch.equal(view.train_d[3], flip(view.train[3]))), 'pool_rows_0_6143_fingerprint_list_sha256_equals_E0070_sealed_same_loader': dc['pool_rows_0_6143_fingerprint_list_sha256'] == e70d['pool_rows_0_6143_fingerprint_list_sha256'],
         'prepare_first_6144_rows_equal_E0065_pool_preparation': bool(dc['prepare_first_6144_rows_equal_E0065_pool_preparation']), 'pool_rows_0_6143_cover_equal_E0065_loading_path': bool(dc['pool_rows_0_6143_cover_equal_E0065_loading_path']),
         'dual_checks_all_passed': bool(dc['all_passed']), 'self_dual_count_zero': S.selfdual_count == 0, 'E0068_sealed_data_manifest_equal': bool(cmp68['data_manifest_sha256_equals_E0068_sealed']), 'E0068_sealed_labelling_equal': bool(cmp68['labelling_equals_E0068_sealed']),
         'E0068_sealed_check1_equal_except_graph_count': bool(cmp68['check1_equals_E0068_sealed_except_graph_count']), 'E0068_sealed_check2_equal': bool(cmp68['check2_equals_E0068_sealed']), 'E0068_sealed_check3_counts_equal': bool(cmp68['check3_counts_equal_E0068_sealed']),
         'E0068_sealed_dual_graph_count_6144': cmp68['E0068_dual_graph_count'] == 6144, 'dual_presented_batch_of_pool_rows_passes_training_path_and_loss_finite': dual_ok,
         'subset_rows_6144_6207_cached_for_descriptive_nll_only': len(view.cache) >= NTRAIN + 64 and R.NPOOL65 == NTRAIN, 'learning_rate_constant_0.001_in_runner': R.LR0 == LR == 1e-3}
    g['passed'] = all(v for v in g.values() if isinstance(v, bool)); g['E0068_comparison_record'] = cmp68; return g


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


def trunc_replay(R, S, C, s):
    """Truncation-arm checks: E0068's four selected checkpoints (plan digests) are re-scored on this host. Gates (file and integer equalities): checkpoint digests, looks, the arm64 grid digests (prefixes) and the arm64 F1 at the sealed cutoff equal the sealed
    values exactly. Descriptive, NOT gated: the host grid against E0068's arm64 grid (cells that differ), the host calibrated cutoff and F1 against the sealed ones."""
    out = {}; grids = {}
    for k in ('ema', 'raw'):
        c = E68SEL[(k, s)]; ck = rec_path('E0068', f'{s}/{k}/checkpoint.pt'); ckd = verify_manifest_file('E0068', ck)
        m, ld = load_state_model(C, ck); g, sec = residual_grid(R, S, m)
        ap = rec_path('E0068', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'); ad = verify_manifest_file('E0068', ap); ag = load_grid99(ap); sealed_f1 = float(ag[col(c['cut'])].mean()); mm = g.mean(1); i = int(np.argmax(mm))
        out[k] = {'checkpoint_sha256': ckd, 'checkpoint_equals_plan': ckd == c['ck'], 'checkpoint_look': ld['epoch'], 'look_equals_plan': ld['epoch'] == c['look'], 'cutoff': c['cut'], 'arm64_grid_file_sha256': ad, 'arm64_grid_digest_prefix_equals_plan': ad.startswith(c['grid']),
                  'arm64_grid_f1_at_sealed_cutoff_equals_sealed_exactly': sealed_f1 == c['f1'], 'sealed_f1': c['f1'], 'arm64_grid_argmax_cutoff_equals_sealed': (int(np.argmax(ag.mean(1))) + 1) / 100 == c['cut'],
                  'descriptive_not_gated': {'host_grid_equals_arm64_grid_bitwise': bool(np.array_equal(g, ag)), 'differing_cells_of_6336': int((g != ag).sum()), 'host_f1_at_sealed_cutoff': float(g[col(c['cut'])].mean()), 'host_f1_at_sealed_cutoff_minus_sealed': float(g[col(c['cut'])].mean()) - c['f1'],
                                            'host_calibrated_cutoff': (i + 1) / 100, 'host_calibrated_cutoff_equals_sealed': (i + 1) / 100 == c['cut'], 'host_f1_at_host_cutoff': float(mm[i]), 'host_f1_at_host_cutoff_minus_sealed': float(mm[i]) - c['f1'],
                                            'differing_graph_count': int(np.any(g != ag, axis=0).sum()), 'host_cutoff_differing_cells_at_sealed_cutoff': int((g[col(c['cut'])] != ag[col(c['cut'])]).sum())}, 'grid_seconds': sec}
        grids[k] = g
    out['passed'] = all(out[k][x] for k in ('ema', 'raw') for x in ('checkpoint_equals_plan', 'look_equals_plan', 'arm64_grid_digest_prefix_equals_plan', 'arm64_grid_f1_at_sealed_cutoff_equals_sealed_exactly', 'arm64_grid_argmax_cutoff_equals_sealed'))
    return out, grids


# ============================================================ preflight
def stage_preflight(a):
    import torch
    base, R, S = ctx(a.smoke, 'preflight'); seg = t_constants(R, a.smoke); S.smoke_preflight = bool(a.smoke); pdir = base / 'preflight'; pdir.mkdir(exist_ok=False)
    prov = jload(B.OUT / 'provenance.json'); assert prov['passed'], 'provenance not passed'
    r68 = {s: e68_curves(s) for s in SEEDS}; res = {'smoke_non_evidential': a.smoke, 'threads_per_process': torch.get_num_threads(), 'started_utc': B.utc()}
    cg = R.closure_input_gate(S); jdump(pdir / 'closure_input_gate.json', cg); assert cg['passed'], 'closure/input gate'; jdump(pdir / 'dual_checks.json', S.dual_checks); res['closure_input_gate'] = True
    peaks = []
    for s in SEEDS:
        t0 = time.time(); C = R.seed_ctx(S, s, True); ctx_s = time.time() - t0; es, esd = load_start_state(R, S, s); (pdir / str(s)).mkdir(exist_ok=True)
        sg = stream_gate(R, S, s, es, torch); jdump(pdir / str(s) / 'stream_gate.json', sg); assert sg['passed'], ('stream gate', s, {k: v for k, v in sg.items() if v is False})
        lg = loaded_gate(R, S, C, es, s, r68[s]); jdump(pdir / str(s) / 'loaded_state_gate.json', lg); assert lg['passed'], ('loaded-state gate', s, {k: v for k, v in lg.items() if v is False})
        og = optimizer_gate(R, S, C, es, torch); jdump(pdir / str(s) / 'optimizer_gate.json', og); assert og['passed'], ('optimizer gate', s, {k: v for k, v in og.items() if v is False})
        pg = pool_gate(R, S, C); jdump(pdir / str(s) / 'pool_gate.json', pg); assert pg['passed'], ('pool gate', s, {k: v for k, v in pg.items() if v is False})
        r = {'seed_ctx_seconds': ctx_s, 'start_state_sha256': esd, 'stream_gate': sg['passed'], 'loaded_state_gate': lg['passed'], 'optimizer_gate': og['passed'], 'pool_gate': pg['passed'], 'rate_gate_loaded_lr_0.001': bool(lg['adam_one_group_31_params_lr_0.001_zero_decay_betas_eps'] and og['loaded_lr_0.001']),
             'loaded_nll_host_minus_E0068_look_2880_descriptive': {'raw': lg['raw_nll_host_minus_sealed_look_2880'], 'ema': lg['ema_nll_host_minus_sealed_look_2880'], 'host_raw': lg['raw_nll'], 'host_ema': lg['ema_nll'], 'sealed_E0068_raw': r68[s]['rnll'][START_LOOK], 'sealed_E0068_ema': r68[s]['enll'][START_LOOK],
                                                                   'bitwise_equalities_not_gated': lg['xhost_not_gated']}}
        if not a.smoke:
            rg = resume_gate(R, S, C, pdir / str(s), s); jdump(pdir / str(s) / 'resume_gate.json', rg); assert rg['passed'], ('resume gate', s, {k: v for k, v in rg.items() if v is False})
            cr, _g = control_replay(R, S, C, s); jdump(pdir / str(s) / 'control_replay.json', cr); assert cr['passed'], ('control replay', s, cr)
            tr, _g = trunc_replay(R, S, C, s); jdump(pdir / str(s) / 'truncation_arm_checks.json', tr); assert tr['passed'], ('truncation-arm checks', s, tr)
            per_upd = rg['continuous_192_update_seconds_incl_one_look'] / 192
            r.update({'resume_gate': rg['passed'], 'control_replay': cr['passed'], 'truncation_arm_checks': tr['passed'], 'seconds_per_update_single_process_incl_one_look': per_upd, 'seconds_per_update_used': per_upd,
                      'truncation_descriptive_host_vs_arm64': {k: tr[k]['descriptive_not_gated'] for k in ('ema', 'raw')}})
        else: r.update({'resume_gate': 'skipped in the smoke preflight (run in the real preflight)', 'control_replay': 'skipped in the smoke preflight', 'truncation_arm_checks': 'skipped in the smoke preflight'})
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
                                  'projection_used_x1.2': used, 'deadline_seconds': DEADLINE, 'E0073_parallel_rates_s_per_update': [0.235, 0.241], 'plan_projection_at_0.241_x1.2_seconds': 79958, 'fits_within_deadline': used <= DEADLINE,
                                  'note': 'single-process preflight timing; the parallel fit adds two free-F1 curves per 6th look and the training-subset NLL (E0073 measured 0.235 and 0.241 s per update in parallel)'}
        fit_peaks = [v['peak_rss_mib'] for v in sm.values()]; child_peak = max([res['peak_rss_mib_this_process']] + fit_peaks)
        proj_mem = 2 * child_peak / 1024 + 0.5
        res['memory_projection'] = {'preflight_process_peak_rss_mib': res['peak_rss_mib_this_process'], 'smoke_fit_child_peak_rss_mib_by_seed': {k: v['peak_rss_mib'] for k, v in sm.items()}, 'per_child_peak_used_mib': child_peak,
                                    'parallel_total_projection_gib_two_children_plus_0.5_pipeline': proj_mem, 'preflight_failure_above_gib': 48, 'cap_for_pipeline_gib': 56, 'fits_below_48_gib': proj_mem <= 48, 'E0073_measured_gib_per_fit_and_total': [9.1, 16.8]}
        res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'optimizer_gate', 'pool_gate', 'rate_gate_loaded_lr_0.001', 'resume_gate', 'control_replay', 'truncation_arm_checks')) and res['closure_input_gate']
                             and res['time_projection']['fits_within_deadline'] and res['memory_projection']['fits_below_48_gib'])
    else: res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'optimizer_gate', 'pool_gate', 'rate_gate_loaded_lr_0.001')) and res['closure_input_gate'])
    res['finished_utc'] = B.utc(); jdump(pdir / 'preflight.json', res); print('preflight passed', res['passed'], json.dumps(res.get('time_projection', {}))[:600], json.dumps(res.get('memory_projection', {}))[:400], flush=True)
    if not res['passed']: raise SystemExit('PREFLIGHT FAILED')


# ============================================================ fit
def stage_fit(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'fit-{s}'); seg = t_constants(R, a.smoke)
    pre = jload(base / 'preflight/preflight.json'); assert pre['passed'] or (a.smoke and all(pre[str(x)][k] is True for x in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'optimizer_gate', 'pool_gate')))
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
    lrs = [x[0] for x in RR.lrlog.lrs]; jdump(fd / 'lr_per_update.json', {'first_update': START + 1, 'updates': len(lrs), 'constant_rate': LR, 'lr_by_update': lrs})
    jdump(fd / 'ema_validation_curve.json', {'first_look': START_LOOK + 1, 'validation_nll_by_look': st['curve'], 'raw_validation_nll_by_look': st['rcurve'], 'raw_state_sha256_by_look': st['raw_hash'],
                                             'segment_best_ema_look': st['best_epoch'], 'segment_best_ema_nll': st['best'], 'segment_best_raw_look': st['rbest_epoch'], 'segment_best_raw_nll': st['rbest']})
    jdump(fd / 'free_f1_curve.json', {'descriptive_only': True, 'cutoff_E0055': R.LOCK_CUT2[s], 'cutoff_E0058': R.LOCK_CUT[s], 'looks': st['f1_looks'], 'raw': st['f1_raw'], 'ema': st['f1_ema'], 'raw_E0058_cut': st['f1_raw2'], 'ema_E0058_cut': st['f1_ema2']})
    jdump(fd / 'training_subset_nll.json', {'descriptive_only': True, 'looks': st['sub_looks'], 'raw': st['sub_raw'], 'ema': st['sub_ema'], 'raw_new_rows': st['sub_new_raw'], 'ema_new_rows': st['sub_new_ema'],
                                            'note': 'raw/ema: first 64 pool rows (original orientation, trained); raw_new_rows/ema_new_rows: first 64 train-extra-03 rows (pool rows 6,144-6,207), never trained on by E0074'})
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
    npass = seg // PB; reg = regen_stream(s, START_PASSES + npass, skip=START_PASSES)[0]
    seg_arr = np.array(seg_trace, dtype=np.int64); orient = orient_of(RR.flags, npass); expect = expected_orient(npass)
    fin = lambda v: all(math.isfinite(x) for x in v)
    cnt = np.zeros(R.NPOOL, dtype=np.int64); dl = np.zeros(R.NPOOL, dtype=np.int64)
    for u, b in enumerate(seg_trace): cnt[b] += 1; dl[np.array(b)[RR.flags[u]]] += 1
    snap_ok = {}
    for u_ in R.SNAP_UPDATES:
        try:
            ss = torch.load(fd / f'resumable_state_{u_}.pt', weights_only=True, map_location='cpu')
            snap_ok[str(u_)] = bool(int(ss['updates']) == u_ and sorted({int(v['step']) for v in ss['adam']['state'].values()}) == [u_] and len(ss['adam']['state']) == R.NPARAMS and int(ss['looks_done']) == u_ // EVERY + 1 and int(ss['ema_updates']) == u_
                                    and len(ss['next_batch_indices']) == 32 and ss['adam']['param_groups'][0]['lr'] == LR and (u_ - START) % PB == 0 and int(ss['pos']) == PB and int(ss['pass_idx']) == START_PASSES + (u_ - START) // PB and ss['stream'] == 'E0074')
        except Exception: snap_ok[str(u_)] = False
    ident = {'trace_equals_independent_regeneration_all_passes': bool(np.array_equal(seg_arr, reg)) and seg_arr.shape == (seg, 32),
             'per_pass_orientation_equals_independent_rule_duals_on_even_global_passes': orient == expect,
             'each_pass_covers_all_6144_rows_once': all(sorted(i for b in seg_trace[p * PB:(p + 1) * PB] for i in b) == list(range(NTRAIN)) for p in range(npass)),
             'no_train_extra_03_row_in_any_batch_max_index_below_6144': int(seg_arr.max()) < NTRAIN and int(cnt[NTRAIN:].sum()) == 0 and bool((cnt[:NTRAIN] == npass).all()),
             'each_graph_presented_npass_times_half_per_orientation': bool((cnt[:NTRAIN] == npass).all() and (dl[:NTRAIN] == npass // 2).all()),
             'first_batch_equals_loaded_next_batch_indices': seg_trace[0] == es['next_batch_indices'], 'restore_checks_all_true': all(RR.result['restore_checks'].values()),
             'lr_log_0.001_on_all_updates_one_group_zero_decay': RR.lrlog.lrs == [[LR]] * seg and len(RR.lrlog.lrs) == seg and all(x == [0] for x in RR.lrlog.wds) and RR.lrlog.groups == {1} and RR.lrlog.types == {torch.optim.Adam},
             'adam_steps_all_equal_total': step_info.get('all_equal_total') is True and step_info.get('count') == R.NPARAMS, 'adam_final_lr_0.001': step_info.get('lr') == [LR],
             'adam_betas_eps_decay': step_info.get('betas') == [[0.9, 0.999]] and step_info.get('eps') == [1e-8] and step_info.get('wd') == [0],
             'looks_count': len(st['curve']) == len(st['rcurve']) == len(st['raw_hash']) == seg // EVERY and bool(RR.result['looks_count_ok']),
             'decoder_bitwise_frozen': RR.result['decoder_frozen_mismatch'] == [], 'flags_shape_ok': bool(RR.flags_shape_ok), 'encoder_changed': bool(RR.result.get('encoder_changes_positive')),
             'all_values_finite': fin(st['curve']) and fin(st['rcurve']) and fin(clipn) and fin(st['f1_raw']) and fin(st['f1_ema']) and fin(st['dist_l2']) and fin(lrs),
             'end_state_updates': int(st['end_state']['updates']) == R.TOTAL_UPDATES and int(st['end_state']['looks_done']) == R.NLOOK, 'clip_1000': RR.result['clip_max_norm_used'] == 1000,
             'resumable_states_saved_and_complete': bool(snap_ok) and all(snap_ok.values()), 'end_state_lr_0.001': st['end_state']['adam']['param_groups'][0]['lr'] == LR}
    ident['all_passed'] = all(ident.values()); ident['restore_checks'] = RR.result['restore_checks']; ident['snapshot_checks'] = snap_ok; jdump(fd / 'identity_checks.json', ident)
    jdump(fd / 'fit_result.json', {k: v for k, v in RR.result.items() if k not in ('encoder_param_changes',)} | {'start_state_sha256': esd, 'step_info': step_info})
    if not ident['all_passed']: raise SystemExit('E0074 FIT IDENTITY CHECKS FAILED ' + json.dumps({k: v for k, v in ident.items() if v is False}))
    jdump(base / str(s) / 'fit_done.json', {'seed': s, 'fit_seconds': fit_seconds}); print('fit done seed', s, round(fit_seconds, 1), flush=True)


# ============================================================ score (per seed)
def choose_state(sel, seg_best_look):
    """Candidate source rule: a selection over the 4,321 looks lying in the segment (look > 2,880) must equal the segment's earliest minimum (segment checkpoint); otherwise it is E0068's sealed selection."""
    if sel > START_LOOK:
        assert sel == seg_best_look, (sel, seg_best_look); return 'segment'
    return 'E0068'


def e71_sel(s, k):
    r = jload(B.ARCHIVE / 'E0071/attempt-01/summary.json'); verify_manifest_file('E0071', B.ARCHIVE / 'E0071/attempt-01/summary.json'); x = r['selection_table'][str(s)][k]
    assert (x['look'], x['cutoff']) == (E71SEL[(k, s)]['look'], E71SEL[(k, s)]['cut']); return x


def stage_score(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'score-{s}'); seg = t_constants(R, a.smoke); nlook = R.NLOOK; od = base / str(s); fd = od / 'fit'; assert jload(od / 'fit_done.json')['seed'] == s
    ident = jload(fd / 'identity_checks.json'); assert ident['all_passed']
    cv = jload(fd / 'ema_validation_curve.json'); r68 = e68_curves(s); enll = list(r68['enll']) + cv['validation_nll_by_look']; rnll = list(r68['rnll']) + cv['raw_validation_nll_by_look']; hashes = list(r68['hashes']) + cv['raw_state_sha256_by_look']
    assert len(enll) == len(rnll) == len(hashes) == nlook
    summ = {'seed': s, 'smoke_non_evidential': a.smoke, 'looks_total': nlook}
    jdump(od / 'spliced_curves.json', {'looks_0_2880_source': 'E0068 sealed ema_validation_curve.json (digest ' + r68['sha256'] + ')', 'looks_2881_on_source': 'this record fit/ema_validation_curve.json', 'ema_nll_by_look': enll, 'raw_nll_by_look': rnll, 'raw_state_sha256_by_look': hashes})
    sp = jload(od / 'spliced_curves.json'); e68f = r68['cv']
    argmin = lambda c, hi: int(min(range(hi), key=lambda i: (c[i], i)))
    trunc = {'E0068_curve_file_sha256': r68['sha256'], 'E0068_curve_file_equals_plan_digest': r68['sha256'] == E68_CURVE_SHA[s],
             'spliced_ema_looks_0_2880_equal_E0068_file_bitwise': sp['ema_nll_by_look'][:E68_LOOKS] == e68f['validation_nll_by_epoch'], 'spliced_raw_looks_0_2880_equal_E0068_file_bitwise': sp['raw_nll_by_look'][:E68_LOOKS] == e68f['raw_validation_nll_by_epoch'],
             'spliced_raw_hashes_looks_0_2880_equal_E0068_file': sp['raw_state_sha256_by_look'][:E68_LOOKS] == e68f['raw_state_sha256_by_epoch'], 'own_curve_first_look_is_2881': cv['first_look'] == START_LOOK + 1, 'spliced_length_matches_looks': len(sp['ema_nll_by_look']) == nlook,
             'ema_minimum_restricted_to_looks_0_2880': argmin(enll, E68_LOOKS), 'raw_minimum_restricted_to_looks_0_2880': argmin(rnll, E68_LOOKS), 'expected_ema_look': E68SEL[('ema', s)]['look'], 'expected_raw_look': E68SEL[('raw', s)]['look']}
    trunc['ema_restricted_selection_equals_declared'] = trunc['ema_minimum_restricted_to_looks_0_2880'] == E68SEL[('ema', s)]['look']; trunc['raw_restricted_selection_equals_declared'] = trunc['raw_minimum_restricted_to_looks_0_2880'] == E68SEL[('raw', s)]['look']
    C = R.seed_ctx(S, s, False); dev, target = S.dev, S.target
    tr_rep, tgr = trunc_replay(R, S, C, s); jdump(od / 'truncation_arm_checks.json', tr_rep)
    trunc['file_and_integer_checks_of_E0068_selected_checkpoints_and_arm64_grids'] = tr_rep['passed']; trunc['passed'] = all(v for v in trunc.values() if isinstance(v, bool)); summ['truncation_arm'] = trunc; jdump(od / 'truncation_arm.json', trunc); assert trunc['passed'], trunc
    summ['truncation_host_rescore_descriptive_not_gated'] = {k: tr_rep[k]['descriptive_not_gated'] for k in ('ema', 'raw')}
    for k in ('ema', 'raw'):
        d = od / f'{k}_trunc'; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(tgr[k].T))
    # ---- selection over the 4,321 spliced looks; segment checkpoints and E0068's selected checkpoints; the candidate is the selected state
    sel = {'ema': argmin(enll, nlook), 'raw': argmin(rnll, nlook)}; seg_best = {'ema': START_LOOK + 1 + argmin(cv['validation_nll_by_look'], len(cv['validation_nll_by_look'])), 'raw': START_LOOK + 1 + argmin(cv['raw_validation_nll_by_look'], len(cv['raw_validation_nll_by_look']))}
    seg_models = {}; seg_ld = {}; e68_models = {}; e68_ld = {}; src = {}; models = {}; loaded = {}
    for k in ('ema', 'raw'):
        p = fd / f'segment_best_{k}.pt'; ld = torch.load(p, weights_only=True, map_location='cpu'); m = C.createB().eval(); m.load_state_dict(ld['model'], strict=True); seg_models[k] = m; seg_ld[k] = ld
        assert ld['epoch'] == seg_best[k] and ld['validation_nll'] == (enll if k == 'ema' else rnll)[seg_best[k]], (k, ld['epoch'], seg_best[k])
        e68_models[k], e68_ld[k] = load_state_model(C, rec_path('E0068', f'{s}/{k}/checkpoint.pt')); assert e68_ld[k]['epoch'] == E68SEL[(k, s)]['look']
        src[k] = choose_state(sel[k], seg_best[k]); models[k] = seg_models[k] if src[k] == 'segment' else e68_models[k]; loaded[k] = seg_ld[k] if src[k] == 'segment' else e68_ld[k]
        assert loaded[k]['epoch'] == sel[k], (k, loaded[k]['epoch'], sel[k])
    summ['selection'] = {k: {'selected_look_over_all_looks': sel[k], 'selected_nll': (enll if k == 'ema' else rnll)[sel[k]], 'selected_in_E0068_looks_0_2880': sel[k] <= START_LOOK, 'candidate_source': src[k],
                              'segment_earliest_minimum_look': seg_best[k], 'segment_earliest_minimum_nll': (enll if k == 'ema' else rnll)[seg_best[k]], 'segment_checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt'),
                              'candidate_checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt') if src[k] == 'segment' else E68SEL[(k, s)]['ck']} for k in ('ema', 'raw')}
    # ---- control replay and candidate grids on this host
    cr, cgr = control_replay(R, S, C, s); jdump(od / 'control_replay.json', cr); assert cr['passed'], cr; summ['control_replay'] = cr
    for k in ('ema', 'raw'):
        d = od / f'E0073_{k}'; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(cgr[k].T))
    for tag in ('ema', 'raw'): (od / tag).mkdir(parents=True, exist_ok=True)
    G = {'E0073_ema': cgr['ema'], 'E0073_raw': cgr['raw']}; cut = {'E0073_ema': CONTROL[('ema', s)]['cut'], 'E0073_raw': CONTROL[('raw', s)]['cut']}
    ck73 = {k: load_state_model(C, rec_path('E0073', f'{s}/fit/segment_best_{k}.pt')) for k in ('ema', 'raw')}
    allmodels = {'E0073_ema': ck73['ema'][0], 'E0073_raw': ck73['raw'][0], 'ema': models['ema'], 'raw': models['raw']}; scalars = {'E0073_ema': ck73['ema'][1]['validation_nll'], 'E0073_raw': ck73['raw'][1]['validation_nll'], 'ema': loaded['ema']['validation_nll'], 'raw': loaded['raw']['validation_nll']}
    for k in ('ema', 'raw'):
        if src[k] == 'E0068': g, sec = tgr[k], 0.0   # E0068's selected state: this record's host re-scoring of it (the truncation-arm grid)
        else: g, sec = residual_grid(R, S, models[k])
        G[k] = g; mm = g.mean(1); i = int(np.argmax(mm)); cut[k] = (i + 1) / 100
        np.save(od / k / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(g.T)); summ.setdefault('calibration', {})[k] = {'cutoff': cut[k], 'f1': float(mm[i]), 'grid_seconds': sec, 'ties_resolved_to_lowest': True, 'grid_source': 'host re-scoring of E0068\'s selected state (truncation-arm grid)' if src[k] == 'E0068' else 'scored this record'}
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
    # ---- training-subset NLL at the selected looks (first 64 pool rows; first 64 train-extra-03 rows = pool rows 6,144-6,207, never trained on by E0074), original orientation (descriptive), with presentation counts
    sub = {}
    def subnll(m):
        with torch.no_grad(): return {'pool_rows_0_63': float(C.pool_rows_nll(m, 0, 64).double().mean()), 'train_extra_03_pool_rows_6144_6207': float(C.pool_rows_nll(m, R.NPOOL65, 64).double().mean())}
    for k in ('ema', 'raw'):
        sub[f'E0074_{k}_selected_look_{sel[k]}'] = {**subnll(models[k]), 'presentations_per_pool_graph': presentations('E0074', sel[k]), 'selected_state_source': src[k]}
        sub[f'E0068_{k}_selected_look_{E68SEL[(k, s)]["look"]}'] = {**subnll(e68_models[k]), 'presentations_per_pool_graph': presentations('E0068', E68SEL[(k, s)]['look'])}
        x = e71_sel(s, k); m71, ld71 = load_state_model(C, rec_path('E0071', f'{s}/{k}/checkpoint.pt')); assert B.sha(rec_path('E0071', f'{s}/{k}/checkpoint.pt')) == x['checkpoint_sha256'] and ld71['epoch'] == x['look']
        sub[f'E0071_{k}_selected_look_{x["look"]}'] = {**subnll(m71), 'presentations_per_pool_graph': presentations('E0071', x['look'])}
        sub[f'E0073_{k}_selected_look_{CONTROL[(k, s)]["look"]}'] = {**subnll(ck73[k][0]), 'presentations_per_pool_graph': presentations('E0073', CONTROL[(k, s)]['look'])}
    summ['training_subset_nll_at_selected_looks'] = sub; jdump(od / 'training_subset_nll_selected_looks.json', {'descriptive_only': True, 'definition': 'mean link NLL of the selected state on pool rows 0-63 (trained) and pool rows 6,144-6,207 (train-extra-03; never trained on by E0074), original orientation, C.pool_rows_nll; presentations per pool graph at the look (rows 0-6,143; train-extra-03)', 'rows': sub})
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
    # ---- diagnostics (E0051 definitions): E0074 EMA at its own cutoff and at E0073's, E0073 EMA at its locked cutoff; paired gap against E0073 (host)
    c73 = CONTROL[('ema', s)]['cut']; diag = {}
    for nm, (mdl, cc) in {'E0074_ema': (models['ema'], cut['ema']), 'E0074_ema_at_E0073_cutoff': (models['ema'], c73), 'E0073_ema': (allmodels['E0073_ema'], c73), 'E0074_raw': (models['raw'], cut['raw']), 'E0073_raw': (allmodels['E0073_raw'], CONTROL[('raw', s)]['cut'])}.items():
        dg, arr = R.diagnostics(S, mdl, cc, s, od / f'diagnostics_{nm}'); jdump(od / f'diagnostics_{nm}' / f'diagnostics_{nm}.json', dg); diag[nm] = dg
    summ['diagnostics'] = diag; jdump(od / 'per_graph.json', rows)
    # ---- end state against E0071's and E0073's end states (relative L2)
    mend = torch.load(fd / 'resumable_end_state.pt', weights_only=True, map_location='cpu')
    def rel(x, y):
        n = sum(float(((x[k].double() - y[k].double()) ** 2).sum()) for k in y if y[k].is_floating_point()); d = sum(float((y[k].double() ** 2).sum()) for k in y if y[k].is_floating_point()); return math.sqrt(n / d)
    summ['end_state_relative_l2'] = {}
    for rid, ref in (('E0071', E71_END_SHA), ('E0073', E73_END_SHA)):
        tp = rec_path(rid, f'{s}/fit/resumable_end_state.pt'); td = verify_manifest_file(rid, tp); assert td == ref[s], (rid, 'end state digest')
        tend = torch.load(tp, weights_only=True, map_location='cpu')
        summ['end_state_relative_l2'][rid] = {f'{rid}_end_state_sha256': td, 'raw': rel(mend['raw'], tend['raw']), 'ema': rel(mend['ema'], tend['ema']), 'definition': f'sqrt(sum ||x-y||^2 / sum ||y||^2) over floating-point tensors, y = {rid}'}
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
    base = B.OUT / 'smoke-test' if a.smoke else B.OUT; sm = a.smoke; seg = 384 if sm else END_FULL - START; nseg = seg // EVERY; nlook = (START + seg) // EVERY + 1
    S1 = {s: jload(base / str(s) / 'score_seed.json') for s in SEEDS}; assert all(S1[s]['all_checks_passed'] for s in SEEDS)
    grid = lambda s, arm: load_grid99(base / str(s) / arm / 'grid_f1_per_graph_99_thresholds.npy')
    G = {(s, arm): grid(s, arm) for s in SEEDS for arm in ('ema', 'raw', 'E0073_ema', 'E0073_raw', 'ema_trunc', 'raw_trunc')}
    cut = {(s, arm): S1[s]['arms'][arm]['threshold'] for s in SEEDS for arm in ('ema', 'raw', 'E0073_ema', 'E0073_raw')}
    row = lambda s, arm, c=None: np.array(G[(s, arm)][col(cut[(s, arm)] if c is None else c)], dtype=np.float64)
    out = {'experiment_id': 'E0074', 'attempt': 'attempt-01', 'smoke_non_evidential': sm, 'plan_sha256': B.PLAN_SHA, 'launch_commit': B.LAUNCH_COMMIT, 'runner_sha256': B.sha(B.HERE / 'run_experiment.py'), 'seeds': {str(s): S1[s] for s in SEEDS}}
    # ---- sealed reference grids (verified): E0071 and E0066 host grids from H0001 (plan digests); E0068's host re-scoring is this record's own (truncation arm)
    e71 = {}; e71s = {}; e71cv = {}; e71f1 = {}; e66 = {}; e73sp = {}; e73f1 = {}
    for s in SEEDS:
        for k in ('ema', 'raw'):
            f = E71SEL[(k, s)]; p = B.H1OUT / f'sarm/E0071_{k}_{s}_host_grid.npy'; assert verify_h1_file(p) == f['grid']; e71[(s, k)] = load_grid99(p)
            e71s[(s, k)] = e71_sel(s, k); assert abs(float(e71[(s, k)][col(f['cut'])].mean()) - e71s[(s, k)]['f1']) <= 1e-9, ('E0071 host grid F1', s, k)
        p = B.H1OUT / f'sarm/E0066_ema_{s}_host_grid.npy'; assert verify_h1_file(p) == E66EMA[s]['grid']; e66[s] = load_grid99(p)
        pc = rec_path('E0071', f'{s}/fit/ema_validation_curve.json'); assert verify_manifest_file('E0071', pc) == E71_CURVE_SHA[s]; e71cv[s] = jload(pc)
        pa = rec_path('E0071', f'{s}/fit/free_f1_curve.json'); pb = rec_path('E0071', f'{s}/fit/free_f1_curve_at_E0058_cutoffs.json'); verify_manifest_file('E0071', pa); verify_manifest_file('E0071', pb); e71f1[s] = (jload(pa), jload(pb))
        p73 = rec_path('E0073', f'{s}/spliced_curves.json'); verify_manifest_file('E0073', p73); e73sp[s] = jload(p73); p73f = rec_path('E0073', f'{s}/fit/free_f1_curve.json'); verify_manifest_file('E0073', p73f); e73f1[s] = jload(p73f)
        assert len(e73sp[s]['ema_nll_by_look']) == NLOOK_FULL
    # ---- selection table
    sel_e68 = {s: {k: {'look': E68SEL[(k, s)]['look'], 'cutoff_sealed': E68SEL[(k, s)]['cut'], 'f1_sealed_arm64': E68SEL[(k, s)]['f1'], 'checkpoint_sha256': E68SEL[(k, s)]['ck'], 'host_calibrated_cutoff': S1[s]['truncation_host_rescore_descriptive_not_gated'][k]['host_calibrated_cutoff'],
                                    'host_f1_at_host_cutoff': S1[s]['truncation_host_rescore_descriptive_not_gated'][k]['host_f1_at_host_cutoff'], 'host_f1_at_sealed_cutoff': S1[s]['truncation_host_rescore_descriptive_not_gated'][k]['host_f1_at_sealed_cutoff']} for k in ('ema', 'raw')} for s in SEEDS}
    out['selection_table'] = {str(s): {'ema': {'look': S1[s]['selection']['ema']['selected_look_over_all_looks'], 'cutoff': cut[(s, 'ema')], 'f1': float(row(s, 'ema').mean()), 'checkpoint_sha256': S1[s]['selection']['ema']['candidate_checkpoint_sha256'], 'source': S1[s]['selection']['ema']['candidate_source'], 'selected_in_E0068_looks_0_2880': S1[s]['selection']['ema']['selected_in_E0068_looks_0_2880']},
                                      'raw': {'look': S1[s]['selection']['raw']['selected_look_over_all_looks'], 'cutoff': cut[(s, 'raw')], 'f1': float(row(s, 'raw').mean()), 'checkpoint_sha256': S1[s]['selection']['raw']['candidate_checkpoint_sha256'], 'source': S1[s]['selection']['raw']['candidate_source'], 'selected_in_E0068_looks_0_2880': S1[s]['selection']['raw']['selected_in_E0068_looks_0_2880']},
                                      'E0073_ema': {'look': CONTROL[('ema', s)]['look'], 'cutoff': cut[(s, 'E0073_ema')], 'f1': float(row(s, 'E0073_ema').mean()), 'checkpoint_sha256': CONTROL[('ema', s)]['ck']},
                                      'E0073_raw': {'look': CONTROL[('raw', s)]['look'], 'cutoff': cut[(s, 'E0073_raw')], 'f1': float(row(s, 'E0073_raw').mean()), 'checkpoint_sha256': CONTROL[('raw', s)]['ck']},
                                      'E0071_ema': {'look': e71s[(s, 'ema')]['look'], 'cutoff': e71s[(s, 'ema')]['cutoff'], 'f1': e71s[(s, 'ema')]['f1'], 'checkpoint_sha256': e71s[(s, 'ema')]['checkpoint_sha256']}, 'E0071_raw': {'look': e71s[(s, 'raw')]['look'], 'cutoff': e71s[(s, 'raw')]['cutoff'], 'f1': e71s[(s, 'raw')]['f1'], 'checkpoint_sha256': e71s[(s, 'raw')]['checkpoint_sha256']},
                                      'E0068_ema': sel_e68[s]['ema'], 'E0068_raw': sel_e68[s]['raw'], 'E0066_ema_H0001_host': {'cutoff': E66EMA[s]['cut'], 'f1': float(e66[s][col(E66EMA[s]['cut'])].mean())}} for s in SEEDS}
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
    in68_ema = {str(s): S1[s]['selection']['ema']['selected_in_E0068_looks_0_2880'] for s in SEEDS}; in68_raw = {str(s): S1[s]['selection']['raw']['selected_in_E0068_looks_0_2880'] for s in SEEDS}
    out['declared_rule'] = {'ema_selected_looks_over_all_4321_looks': {str(s): S1[s]['selection']['ema']['selected_look_over_all_looks'] for s in SEEDS}, 'raw_selected_looks_over_all_4321_looks': {str(s): S1[s]['selection']['raw']['selected_look_over_all_looks'] for s in SEEDS},
                            'ema_selected_in_E0068_looks_0_2880_by_seed': in68_ema, 'raw_selected_in_E0068_looks_0_2880_by_seed': in68_raw,
                            'consequence': 'the candidate is the earliest EMA-NLL minimum over looks 0-2,880 (E0068 sealed) and 2,881-4,320 (this record); where it lies in 0-2,880 the candidate is E0068\'s selected EMA state, scored by this record\'s host re-scoring of it (cutoff calibrated on that grid), and the record is a valid non-improvement unless it qualifies'}
    out['E0074_ema_selection_in_E0068_looks_both_seeds'] = bool(all(in68_ema.values())); out['all_gates_passed'] = bool(gates_ok)
    out['qualifies'] = bool(gates_ok and prim['mean'] >= 0.005 and prim['both_seeds_positive'] and prim['ci95'][0] > 0)
    out['counting'] = {'promote': out['qualifies'], 'criteria': {'primary_gain_at_least_0.005': prim['mean'] >= 0.005, 'both_seeds_favour_candidate': prim['both_seeds_positive'], 'paired_interval_lower_bound_positive': prim['ci95'][0] > 0},
                       'outcome': 'promotion (count reset to zero; E0074 becomes the incumbent)' if out['qualifies'] else 'valid non-improvement (count zero to one; batch 15\'s fourth counted record)'}
    # ---- descriptive contrasts (never used for selection or promotion)
    D = {}; r71 = {s: np.array(e71[(s, 'ema')][col(e71s[(s, 'ema')]['cutoff'])], dtype=np.float64) for s in SEEDS}; r71raw = {s: np.array(e71[(s, 'raw')][col(e71s[(s, 'raw')]['cutoff'])], dtype=np.float64) for s in SEEDS}
    e68_own = {s: np.array(G[(s, 'ema_trunc')][col(S1[s]['truncation_host_rescore_descriptive_not_gated']['ema']['host_calibrated_cutoff'])], dtype=np.float64) for s in SEEDS}   # E0068 EMA on this host at its host-calibrated cutoff
    e68_sealed_cut = {s: np.array(G[(s, 'ema_trunc')][col(E68SEL[('ema', s)]['cut'])], dtype=np.float64) for s in SEEDS}
    e66_own = {s: np.array(e66[s][col(E66EMA[s]['cut'])], dtype=np.float64) for s in SEEDS}
    D['E0074_ema_minus_E0071_ema_own_looks_and_cutoffs'] = paired(ema, r71)
    D['E0074_ema_minus_E0071_ema_at_E0071_cutoffs_0.61_0.61'] = paired({s: row(s, 'ema', e71s[(s, 'ema')]['cutoff']) for s in SEEDS}, r71)
    D['E0074_raw_minus_E0071_raw_own_looks_and_cutoffs'] = paired(raw, r71raw)
    D['H0001_T_minus_E0070_quoted_constant_rate_tail_same_host_noise_reference'] = T_MINUS_E70
    D['E0074_ema_minus_E0068_ema_own_looks_and_cutoffs_E0068_host_rescoring'] = paired(ema, e68_own)
    D['E0074_ema_minus_E0068_ema_at_E0068_sealed_cutoffs_E0068_host_rescoring'] = paired({s: row(s, 'ema', E68SEL[('ema', s)]['cut']) for s in SEEDS}, e68_sealed_cut)
    D['E0074_ema_minus_E0066_ema_H0001_host_grids_own_cutoffs_vs_0.61_0.59'] = paired(ema, e66_own)
    D['E0074_ema_minus_E0066_ema_H0001_host_grids_both_at_0.61_0.59'] = paired({s: row(s, 'ema', E66EMA[s]['cut']) for s in SEEDS}, e66_own)
    D['E0071_ema_minus_E0073_ema_recomputed_host_grids'] = paired(r71, c73e)
    D['E0074_ema_minus_own_raw_with_E0071_and_E0073_references'] = {**emaraw, 'E0071_ema_minus_own_raw_recomputed': paired(r71, r71raw), 'E0071_ema_minus_own_raw_quoted': E71_EMA_MINUS_RAW_QUOTED, 'E0073_ema_minus_own_raw_recomputed': paired(c73e, c73r), 'E0073_ema_minus_own_raw_quoted': E73_EMA_MINUS_RAW_QUOTED}
    D['common_cutoff_primary_E0074_ema_at_E0073_cutoffs_minus_E0073_ema'] = paired({s: row(s, 'ema', CONTROL[('ema', s)]['cut']) for s in SEEDS}, c73e); D['common_cutoff_primary_E0074_ema_at_E0073_cutoffs_minus_E0073_ema']['E0074_ema_f1_at_E0073_cutoff_by_seed'] = {str(s): float(row(s, 'ema', CONTROL[('ema', s)]['cut']).mean()) for s in SEEDS}
    D['note_E0074_minus_E0071'] = 'matched reference: a different start state, pool (6,144 against 12,288 graphs) and stream (E0068\'s continued per-seed stream against E0070/E0071\'s), the same rate, budget and update range; includes a batch-stream redraw AND cross-host drift (E0074 on this host, E0071 on arm64 re-scored by H0001 on this host); compare with H0001 T - E0070 above'
    D['note_E0074_minus_E0068'] = 'the third segment against none on the 6,144 lineage; each at its own selected look and cutoff; E0068 is this record\'s host re-scoring (equality with E0068\'s arm64 grids is descriptive, in the truncation-arm checks)'
    out['descriptive_contrasts'] = D
    q = D['E0074_ema_minus_E0071_ema_own_looks_and_cutoffs']; out['q15_entry_6144_lineage'] = {'rule': 'E0074 is not promoted and E0074 - E0071 (matched reference) has a positive mean with both seeds positive; the contrast includes a batch-stream redraw and cross-host drift', 'mean': q['mean'], 'both_seeds_positive': q['both_seeds_positive'], 'not_promoted': not out['qualifies'],
                                              'enters_Q15': bool((not out['qualifies']) and q['mean'] > 0 and q['both_seeds_positive'])}
    # ---- end-of-budget dynamics and NLL against E0071 and E0073
    dyn = {}; nll_vs = {}
    for s in SEEDS:
        cvo = jload(base / str(s) / 'fit/ema_validation_curve.json'); sp = jload(base / str(s) / 'spliced_curves.json'); eC = sp['ema_nll_by_look']; rC = sp['raw_nll_by_look']; fo = jload(base / str(s) / 'fit/free_f1_curve.json')
        eE = e71cv[s]['validation_nll_by_epoch']; rE = e71cv[s]['raw_validation_nll_by_epoch']; fa, fb = e71f1[s]; last = nlook - 1; e3 = e73sp[s]['ema_nll_by_look']; r3 = e73sp[s]['raw_nll_by_look']; f3 = e73f1[s]
        dyn[str(s)] = {'window_looks': [WIN, last], 'units': {'nll': 'nats per 100,000 updates', 'f1': 'F1 per 10,000 updates'},
                       'E0074_ema_nll_slope': nll_slope(eC, WIN, last), 'E0074_raw_nll_slope': nll_slope(rC, WIN, last), 'E0071_ema_nll_slope_recomputed': nll_slope(eE, WIN, 4320), 'E0071_raw_nll_slope_recomputed': nll_slope(rE, WIN, 4320), 'E0073_ema_nll_slope_recomputed': nll_slope(e3, WIN, 4320), 'E0073_raw_nll_slope_recomputed': nll_slope(r3, WIN, 4320),
                       'E0071_ema_nll_slope_quoted_seed_order_7_17': E71_DYN_QUOTED['ema_nll_slope_per_1e5_updates'][SEEDS.index(s)], 'E0073_ema_nll_slope_quoted_seed_order_7_17': E73_DYN_QUOTED['ema_nll_slope_per_1e5_updates'][SEEDS.index(s)],
                       'E0074_ema_nll_minimum_look': int(np.argmin(eC)), 'E0074_looks_between_ema_nll_minimum_and_end': int(last - np.argmin(eC)), 'E0071_ema_nll_minimum_look': int(np.argmin(eE)), 'E0071_looks_between_ema_nll_minimum_and_end': int(4320 - np.argmin(eE)),
                       'E0073_ema_nll_minimum_look': int(np.argmin(e3)), 'E0073_looks_between_ema_nll_minimum_and_end': int(4320 - np.argmin(e3)),
                       'E0071_looks_between_quoted_seed_order_7_17': E71_DYN_QUOTED['looks_between_ema_nll_min_and_end'][SEEDS.index(s)], 'E0073_looks_between_quoted_seed_order_7_17': E73_DYN_QUOTED['looks_between_ema_nll_min_and_end'][SEEDS.index(s)],
                       'ema_f1_slope_per_10000_updates': {'E0074': {'cutoffs_0.54_0.64': f1slope(fo['looks'], fo['ema'], WIN), 'cutoffs_0.52_0.58': f1slope(fo['looks'], fo['ema_E0058_cut'], WIN)},
                                                          'E0071_recomputed': {'cutoffs_0.54_0.64': f1slope(fa['looks'], fa['ema_mean_dev_free_f1'], WIN), 'cutoffs_0.52_0.58': f1slope(fb['looks'], fb['ema_mean_dev_free_f1'], WIN)},
                                                          'E0073_recomputed': {'cutoffs_0.54_0.64': f1slope(f3['looks'], f3['ema'], WIN), 'cutoffs_0.52_0.58': f1slope(f3['looks'], f3['ema_E0058_cut'], WIN)}},
                       'free_f1_last_look_E0074_ema': {'cutoffs_0.54_0.64': fo['ema'][-1], 'cutoffs_0.52_0.58': fo['ema_E0058_cut'][-1], 'look': fo['looks'][-1]}}
        n = nseg; e_own = np.array(cvo['validation_nll_by_look'][:n]); r_own = np.array(cvo['raw_validation_nll_by_look'][:n]); sl = slice(START_LOOK + 1, START_LOOK + 1 + n)
        for other, eo, ro, mixed in (('E0071', np.array(eE[sl]), np.array(rE[sl]), 'E0074 (this host) minus E0071 (arm64): the lineage and pool effect, a batch-stream redraw and cross-host drift'), ('E0073', np.array(e3[sl]), np.array(r3[sl]), 'E0074 minus E0073 (both this host): differs in start state, pool, stream and rate (0.001 against 0.0005)')):
            de = e_own - eo; dr = r_own - ro
            nll_vs.setdefault(other, {})[str(s)] = {'looks': [START_LOOK + 1, START_LOOK + n], 'ema_mean': float(de.mean()), 'ema_largest_abs': float(np.abs(de).max()), 'ema_last': float(de[-1]), 'raw_mean': float(dr.mean()), 'raw_largest_abs': float(np.abs(dr).max()), 'raw_last': float(dr[-1]),
                                                    'E0074_ema_min': float(min(eC)), 'E0074_ema_min_look': int(np.argmin(eC)), f'{other}_ema_min': float(min((eE if other == 'E0071' else e3)[:nlook])), f'{other}_ema_min_look': int(np.argmin((eE if other == 'E0071' else e3)[:nlook])),
                                                    'E0074_raw_min': float(min(rC)), 'E0074_raw_min_look': int(np.argmin(rC)), f'{other}_raw_min': float(min((rE if other == 'E0071' else r3)[:nlook])), f'{other}_raw_min_look': int(np.argmin((rE if other == 'E0071' else r3)[:nlook])),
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
    out['diagnostics_pooled'] = {'gap_E0074_ema_at_selected_cutoff_minus_E0073': boot(sum(gp(s, 'E0074_ema') - gp(s, 'E0073_ema') for s in SEEDS) / 2), 'gap_E0074_ema_at_E0073_cutoff_minus_E0073': boot(sum(gp(s, 'E0074_ema_at_E0073_cutoff') - gp(s, 'E0073_ema') for s in SEEDS) / 2),
                                 'mean_gap': {nm: float(np.mean([S1[s]['diagnostics'][nm]['prefix']['gap_true_prefix_minus_free_mean'] for s in SEEDS])) for nm in S1[7]['diagnostics']}, 'pooled_taxonomy_counts_over_seeds_7_17': tax}
    out['training_subset_nll_at_selected_looks'] = {str(s): S1[s]['training_subset_nll_at_selected_looks'] for s in SEEDS}
    out['end_state_relative_l2'] = {str(s): S1[s]['end_state_relative_l2'] for s in SEEDS}
    out['truncation_host_rescore_descriptive_not_gated'] = {str(s): S1[s]['truncation_host_rescore_descriptive_not_gated'] for s in SEEDS}
    out['all_checks_passed'] = bool(gates_ok); jdump(base / 'summary.json', out); print('analyse done; primary', json.dumps({k: prim[k] for k in ('mean', 'ci95', 'by_seed')}), 'qualifies', out['qualifies'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=('provenance', 'preflight', 'fit', 'score', 'analyse')); ap.add_argument('--seed', type=int); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    {'provenance': stage_provenance, 'preflight': stage_preflight, 'fit': stage_fit, 'score': stage_score, 'analyse': stage_analyse}[a.stage](a)
