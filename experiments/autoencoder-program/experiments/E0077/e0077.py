"""E0077 stages (plan 526d9604...). Usage:
  e0077.py --stage provenance                    storage, source scan, launch snapshots, locked-input digests, manifest-digest check
  e0077.py --stage preflight [--smoke]           gates: loaded state (E0073's 829,440 end state; loaded-state NLL equality gating), stream (independent regeneration of stream passes), rate, optimizer, resume (192 vs 96+96),
                                                 full-pool (768 updates), cache-prefix, closure/input, control replay (E0073's grids); time and memory projection
  e0077.py --stage fit --seed S [--smoke]        E0073's resumable end state (update 829,440, look 4,320) -> updates 829,441-1,105,920 at lr 0.00025 (set ONCE from the loaded 0.0005, before the first step), dense state archive, 3 resumable states
  e0077.py --stage score --seed S [--smoke]      three-source splice over 5,761 looks, truncation arm, selection (declared rule), scoring, control replay, callback/target/shuffle/cover checks, diagnostics, ablations, training-subset NLL
  e0077.py --stage analyse [--smoke]             primary and secondaries, descriptive contrasts (control E0073, matched reference E0076), dynamics, NLL step, threshold diagnostics, fragility, summary.json
--smoke writes under OUT/smoke-test (non-evidential): the tiny-budget fit is 768 updates (two passes) at lr 0.00025; --force-own-segment (smoke only) forces the score and analyse stages through the non-declared own-segment candidate path; E0077_SMOKE_DIR names the smoke directory; the dense archive uses every 2nd look (looks 4,322 and 4,324) instead of every 12th.
Derived from E0076's committed e0076.py (94fe3395...). Threads: torch.set_num_threads(1) per process (E0077_THREADS hook)."""
import argparse, copy, gc, json, math, os, re, subprocess, sys, time, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0077_base as B
import analysis_extra as AX
import numpy as np

SEEDS = (7, 17)
START = 829440; START_LOOK = 4320; END_FULL = 1105920; EVERY = 192; PB = 384; SEG_FULL = END_FULL - START
START_GLOBAL_PASS = 2880; START_STREAM_PASS = 1440; NLOOK_FULL = 5761; E70_LOOKS = 2881; N73 = 1440   # E0073 attempt-02's curve holds looks 2,881-4,320 (1,440 entries)
LR0 = 0.0005   # the loaded rate (asserted before the single switch)
NEW_LR = 0.00025   # the trained rate (set once before the first step)
DEADLINE = 258600
DENSE_EVERY_FULL = 12; DENSE_FIRST_FULL = 4332

# E0073's resumable end state at update 829,440 (plan), raw-state hashes at look 4,320 (plan; = curve index 1,439), sealed files (plan)
STATE_SHA = {7: '0c2138d1af73a1cea21ff98738f81753cf796b2e135640cfef81d61875ab782a', 17: 'fef16ae3c1f74731ec151fae7f3dbaef42b9709b1cad4af5af0df0950911891a'}
RAW_HASH_4320 = {7: '6cff5157c8bbaf53de6ea49b9159e7723c16da978c1470694c840053027cc6ff', 17: '64c2007fe79afcdf4376496044ffbc2d1e19a87e3a6bfdfe279140b02979e78e'}
NLL4320 = {7: (26.37264060974121, 28.15408706665039), 17: (26.108692169189453, 27.965150833129883)}   # (EMA, raw) E0073's curve values at look 4,320 (plan; gating)
E73_CURVE_SHA = {7: 'aa4d9f0e516ae413b3515f91fb2272eb4ca5f5aa6e5ca3ea406726c8b176d410', 17: 'ae918c709b69635e77470d1898374f632afc6cef33456628a9d18a881b5be8e6'}
E73_SPLICED_SHA = {7: '2ae321d062bc4add46bc7ccf9e36641d4975ebf5dc928012a5abd69d08d07b22', 17: '126e2d7f4a1810d5b5b1ebc2c68446068e0e05a5ff75529086221f8db5c1a5b7'}
E73_END_SHA = STATE_SHA
E70_CURVE_SHA = {7: '3d7c003d0ecf2fd76070308e16ec669fd67a11d395c0824f139b70076f17cb33', 17: 'd9fcdaad9e2091f47188a0b1b791129bfa51d429fdcbb39810d96c09e8d9a1a0'}
H1_MANIFEST = '1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810'
MANIFEST = {'E0065': '7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b', 'E0066': '019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f',
            'E0070': '1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2', 'E0071': '73c0af6e378f07e84d2c232f3e10f69ac63c85f4026d699fbe43a4a2172df426',
            'E0073': 'f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7', 'E0075': '27fc53d19aa61ea867fa6a8fc2e24de090d7212c176d735daa67060d9a61b435', 'E0076': '326747d574481f7ea9d981e92ffc490cb716f29357d8cfdde27b3d27e7a28e4b',
            'data/train-extra-03': '0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725'}
ATTEMPT = {'E0073': 'attempt-02'}   # every other record's sealed attempt is attempt-01
# declared selections restricted to looks 0-4,320 (plan): E0073's own selections: EMA looks 4,312 / 4,288, raw looks 4,208 / 4,124 (seed 7 / 17)
RESTRICTED_4320 = {('ema', 7): 4312, ('ema', 17): 4288, ('raw', 7): 4208, ('raw', 17): 4124}
# E0073 control (locked, plan): checkpoint (E0073's fit/segment_best_{ema,raw}.pt), look, cutoff, exact F1 and sealed host-grid digest
CONTROL = {('ema', 7): dict(ck='49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323', look=4312, cut=0.62, f1=0.9615831710398197, grid='393a7b110350c98ab9cbfdeac6154ee97621ef42b6ab3d0f8a062c1ebcba411f'),
           ('ema', 17): dict(ck='1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7', look=4288, cut=0.60, f1=0.9624798679724336, grid='95872d69a148064332489c2009c77929573fab74aa779a5464b74971249ab97c'),
           ('raw', 7): dict(ck='461017859ab7443f7a0a7f827497cbe3e881ce6e68ffa0e381976e8ef10a2918', look=4208, cut=0.57, f1=0.9602280724793673, grid='21d979a00da60c6449d7bc98d0e572b71576ee625133bdcf77fd15a7abddb1e3'),
           ('raw', 17): dict(ck='871f9133b6fc1d09a4723a42b47e52ab15b66de7a6f9e1e85b59e29b664c11c5', look=4124, cut=0.54, f1=0.9618641920387745, grid='7cbe7a4751490722bba400fff019e6fdc63d8c193f4b858744345411d950dd1b')}
CONTROL_MEAN_EMA = 0.9620315   # plan: mean 0.9620315 (rounded); asserted only within 1e-7 (the exact per-seed values are asserted exactly)
E73_EMA_MINUS_RAW_QUOTED = 0.000985
E76_EMA_MINUS_RAW_QUOTED = 0.000255
E76_DYN_QUOTED = {'ema_nll_slope_per_1e5_updates': (-0.16, -0.38), 'raw_nll_slope_per_1e5_updates': (-0.01, -0.57), 'looks_between_ema_nll_min_and_end': (111, 36)}   # plan: seed order 7, 17
# E0076 matched reference (sealed, same host; plan): checkpoint (E0076's fit/segment_best_{ema,raw}.pt), look, cutoff, exact F1, sealed host-grid digest
E76_REF = {('ema', 7): dict(ck='ed638bc12d6d3b398048e9438f7d3e85fc529cac7d272c5bb333d4a04fc42a35', look=5649, cut=0.65, f1=0.962911662645638, grid='cc17927d898a9367fb9b946e046c9329adb8d80dfc3db5445e843f342da8428f'),
           ('ema', 17): dict(ck='f7b0f0fd44e583207d880a25268141dd867f202e88a464296e0739323b53097b', look=5724, cut=0.56, f1=0.9633249910548329, grid='ac589a066f592074115acc5e1214a7b470e0420a065e99c9a47203777eb11e25'),
           ('raw', 7): dict(ck='2bad15338885b692b4125cdd6443982390ebb9ccf18b487710666089c28303f7', look=5480, cut=0.53, f1=0.9630569061264396, grid='c31ba9ce0ec884066d320436c98dd0869154200eea201cfed87d20ae5b9ba62f'),
           ('raw', 17): dict(ck='e8a8aa61471a6bf40d4543f34bf7e24908b57d81b1bb9b1e8850834a6d7e1d1c', look=5710, cut=0.55, f1=0.962668870575726, grid='175e6705737dd39bc1d7ff1b748a952914af9a623b061c5cd2f921b8bcc2574a')}
E76_END_SHA = {7: '02a2725d7c4b77d2c6a0d481f3ee0186a7278915202f568932b6b2a61431674f', 17: '77f14e7517a03c8a0cc3eed416c26b1fccb03bdffec98295b6fd7721582e5804'}
E76_TRACE_SHA = {7: '52e8d739a6ad0bc4024138ddbf76f3c1e30024c766ea617a7f4d54d068b7b5e6', 17: '33b9e4ccd3b19a45b725094c765e92dc981daeb5a39f118129d571863c83f460'}
E76_CURVE_SHA = {7: '3c69374636bf58498a1dd03c3e308b87fd090574903002b02625fea9e84b483b', 17: '12987753ad633bbae1a84eef37ac8a44770a86f50891ae8bc31033400dd0693b'}
E76_SPLICED_SHA = {7: '99f5ca24a0cba65ecba3cf61f27299d279653b70a7deffbef8cf0ca27f9c5934', 17: 'c3f523fddb328acb51dc51cfa592aad6120e6d6310276f9556087f35fbabecd5'}
E76_MEAN_EMA = 0.9631183   # plan; rounded
E73_DYN_QUOTED = {'ema_nll_slope_per_1e5_updates': (-0.33, -0.31), 'looks_between_ema_nll_min_and_end': (8, 32)}
BOOT_SEED = 20261202; SPLIT_SEED = 20261204
WIN = 5520; WIN73 = 4080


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


def ctx(smoke, label):
    base = B.smoke_dir() if smoke else B.OUT; base.mkdir(parents=True, exist_ok=True)
    if smoke: os.environ['E0071_SMOKE'] = '1'   # inherited runner smoke flag (marks written gate files non-evidential)
    B.check_inputs(); R = B.load_runner(base, label); R.LR_NEW = NEW_LR; S = R.setup(B.runner_args(base, label))   # the single rate switch is armed for every stage (the rate-ratio gate toggles it for its 0.0005 comparison run)
    import torch
    if os.environ.get('E0077_THREADS'): torch.set_num_threads(int(os.environ['E0077_THREADS']))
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
    R.E70_TOTAL = 552960; R.E70_LOOKS = E70_LOOKS; R.E70_PASSES = 2160; R.E70_STREAM_PASSES = 720   # the runner's defaults (E0071's); set explicitly (E0070's own constants, unused by the E0077 gates)
    R.SEG_UPDATES = seg; R.TOTAL_UPDATES = START + seg; R.NLOOK = R.TOTAL_UPDATES // EVERY + 1; R.NSEG = seg // EVERY
    R.SNAP_UPDATES = (START + 384, START + 576) if smoke else (898560, 967680, 1036800)
    R.CURVE_STEP = 2 if smoke else 6; R.SUB_EVERY = 2 if smoke else 12
    return seg


def dense_every(smoke): return 2 if smoke else DENSE_EVERY_FULL   # smoke: every 2nd look of the smoke segment (looks 4,322 and 4,324); full: every 12th look (4,332, ..., 5,760)


def e70_curves(S, s):
    p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; d = verify_manifest_file('E0070', p); assert d == E70_CURVE_SHA[s], ('E0070 curve digest', s, d)
    cv = jload(p); assert len(cv['validation_nll_by_epoch']) == E70_LOOKS
    return {'hashes': cv['raw_state_sha256_by_epoch'], 'rnll': cv['raw_validation_nll_by_epoch'], 'enll': cv['validation_nll_by_epoch'], 'cv': cv, 'sha256': d}


def e73_curve(s):
    """E0073 attempt-02's sealed fit/ema_validation_curve.json (looks 2,881-4,320), verified against its manifest and the plan digest; entries 0-1,079 are looks 2,881-3,960."""
    p = rec_path('E0073', f'{s}/fit/ema_validation_curve.json'); d = verify_manifest_file('E0073', p); assert d == E73_CURVE_SHA[s], ('E0073 curve digest', s, d)
    cv = jload(p); assert cv['first_look'] == 2881 and len(cv['validation_nll_by_look']) == len(cv['raw_validation_nll_by_look']) == len(cv['raw_state_sha256_by_look']) == 1440
    return {'ema': cv['validation_nll_by_look'], 'raw': cv['raw_validation_nll_by_look'], 'hashes': cv['raw_state_sha256_by_look'], 'cv': cv, 'sha256': d}


def orient_of(flags, npass):
    return ['dual' if bool(flags[p * PB:(p + 1) * PB].all()) else ('original' if not flags[p * PB:(p + 1) * PB].any() else 'mixed') for p in range(npass)]


def expected_orient(npass): return ['original' if (START_GLOBAL_PASS + 1 + i) % 2 else 'dual' for i in range(npass)]   # global pass 2,701 original, 2,702 dual, ... duals on even global passes


def load_start_state(R, S, s):
    import torch
    p = rec_path('E0073', f'{s}/fit/resumable_end_state.pt'); d = verify_manifest_file('E0073', p); assert d == STATE_SHA[s]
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
    scan = {}; pats = {'stale_E0075_labels': r'E0075|e0075', 'stale_E0076_labels': r'E0076|e0076', 'stale_E0073_labels': r'E0073|e0073', 'tempfile_or_system_tmp': r'tempfile|gettempdir|/tmp/|/private/tmp', 'unlink_remove_rmtree': r'\.unlink\(|os\.remove\(|shutil\.rmtree|rmtree\(|\.rmdir\(',
                       'clip_value_other_than_1000': r'max_norm\s*=\s*(?!1000\b)\d|S_CLIP\s*=\s*(?!1000\b)\d', 'lr_assignments_or_rates': r"\['lr'\]\s*=|lr\s*=\s*[0-9]|LR_NEW|NEW_LR|0\.0005|0\.00025|5e-4|2\.5e-4|E77_LR",
                       'reseed_or_discard_stream': r'manual_seed|\.seed\(', 'schedule_hook': r'LR_SCHED|lr_at\b|schedule',
                       'gates_against_archived_update_traces': r'archived_trace|archived_flags|e71_orient|actual_update_trace|row_dual_flags\.npy|per_pass_orientation'}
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
    (B.OUT / f'launch-source-digests-{combo}.txt').write_text(''.join(f'{B.sha(B.PLAN if f == "plan.md" else B.HERE / f)}  experiments/autoencoder-program/experiments/E0077/{f}\n' for f in B.SOURCES + ('plan.md',)))
    import importlib.metadata as md
    env = {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(), 'executable': str(B.PY), 'packages': {n: md.version(n) for n in ('torch', 'numpy', 'torch_geometric', 'scipy', 'psutil')}, 'threads_env': {k: os.environ.get(k) for k in ('E0077_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
           'command_lines': {'provenance': 'e0077.py --stage provenance', 'smoke_preflight': 'e0077.py --stage preflight --smoke', 'smoke_pipeline': 'pipeline.py --smoke', 'preflight': 'e0077.py --stage preflight', 'pipeline': 'pipeline.py (detached, nohup)'}}
    rec['source_snapshot_dir'] = str(lr); jdump(B.OUT / 'launch-records/environment.json', env)
    inputs = {}
    for m in LOCKED_PLAN_ROW.finditer(B.PLAN.read_text()):
        if '/' not in m.group(1): continue   # source-digest rows (bare file names) are verified by B.check_inputs
        pth = B.ARCHIVE / m.group(1); inputs[m.group(1)] = {'expected': m.group(2), 'actual': B.sha(pth) if pth.exists() else None}; inputs[m.group(1)]['equal'] = inputs[m.group(1)]['actual'] == m.group(2)
    rec['locked_inputs_plan_table'] = inputs
    used = {'E0073_files': {}, 'E0073_checkpoints_and_grids': {}, 'E0070_curves': {}, 'E0076_files': {}, 'E0073_summary_selection_table': {}}
    r73s = jload(rec_path('E0073', 'summary.json')); verify_manifest_file('E0073', rec_path('E0073', 'summary.json'))
    for s in SEEDS:
        p = B.ARCHIVE / f'E0070/attempt-01/{s}/fit/ema_validation_curve.json'; used['E0070_curves'][str(s)] = {'digest': verify_manifest_file('E0070', p), 'equals_plan': B.sha(p) == E70_CURVE_SHA[s]}
        for k in ('ema', 'raw'):
            c = CONTROL[(k, s)]
            d = verify_manifest_file('E0073', rec_path('E0073', f'{s}/fit/segment_best_{k}.pt')); g = verify_manifest_file('E0073', rec_path('E0073', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'))
            used['E0073_checkpoints_and_grids'][f'{k}_{s}'] = {'checkpoint_digest': d, 'checkpoint_equals_plan': d == c['ck'], 'grid_digest': g, 'grid_equals_plan': g == c['grid']}
            sel = r73s['selection_table'][str(s)][k]
            used['E0073_summary_selection_table'][f'{k}_{s}'] = {'look': sel['look'], 'cutoff': sel['cutoff'], 'checkpoint_sha256': sel['checkpoint_sha256'], 'f1': sel['f1'], 'equals_plan': (sel['look'], sel['cutoff'], sel['checkpoint_sha256'], sel['f1']) == (c['look'], c['cut'], c['ck'], c['f1']) and sel['look'] == RESTRICTED_4320[(k, s)]}
            r76 = E76_REF[(k, s)]; ck76 = verify_manifest_file('E0076', rec_path('E0076', f'{s}/fit/segment_best_{k}.pt')); gr76 = verify_manifest_file('E0076', rec_path('E0076', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'))
            used['E0076_files'][f'{k}_{s}'] = {'checkpoint_digest': ck76, 'checkpoint_equals_plan': ck76 == r76['ck'], 'grid_digest': gr76, 'grid_equals_plan': gr76 == r76['grid']}
        for nm in ('fit/ema_validation_curve.json', 'fit/free_f1_curve.json', 'spliced_curves.json', 'fit/resumable_end_state.pt'):
            d = verify_manifest_file('E0073', rec_path('E0073', f'{s}/{nm}'))
            ref = {'fit/ema_validation_curve.json': E73_CURVE_SHA, 'fit/resumable_end_state.pt': E73_END_SHA, 'spliced_curves.json': E73_SPLICED_SHA}.get(nm)
            used['E0073_files'][f'{s}/{nm}'] = {'digest': d, 'equals_plan': (d == ref[s]) if ref else None}
        for nm, ref in (('fit/actual_update_trace.json', E76_TRACE_SHA), ('fit/ema_validation_curve.json', E76_CURVE_SHA), ('spliced_curves.json', E76_SPLICED_SHA), ('fit/resumable_end_state.pt', E76_END_SHA), ('fit/free_f1_curve.json', None), ('fit/row_dual_flags.npy', None)):
            d = verify_manifest_file('E0076', rec_path('E0076', f'{s}/{nm}')); used['E0076_files'][f'{s}/{nm}'] = {'digest': d, 'equals_plan': (d == ref[s]) if ref else None}
    rec['manifest_entries_used'] = used
    out = B.OUT / 'manifest-digest-check.json'
    if not out.exists(): subprocess.run([str(B.PY), '-B', str(B.E71 / 'check_digests.py'), str(out)], cwd=B.REPO, check=True, capture_output=True)
    mdc = jload(out); rec['manifest_digest_check'] = {k: mdc[k] for k in mdc if k != 'rows'}; rec['manifest_digest_check_rows'] = len(mdc['rows'])
    verify_manifest_file('E0076', rec_path('E0076', 'manifest-digest-check.json')); prev = jload(rec_path('E0076', 'manifest-digest-check.json')); rec['manifest_digest_check_rows_equal_E0076_record'] = [(r['name'], r['constant']) for r in prev['rows']] == [(r['name'], r['constant']) for r in mdc['rows']] and len(prev['rows']) == 32
    # every *_MANIFEST constant the runner consumes must be among the checked rows
    consts = set(re.findall(r"\b(E\d\d_MANIFEST)\s*=", (B.HERE / 'run_experiment.py').read_text())); names = {r['name'] for r in mdc['rows']}
    rec['runner_manifest_constants_without_recorded_digest_row'] = sorted(c for c in consts if c not in names and not any(n.startswith(c + '[') for n in names))
    # manifests consumed by the stage script (beyond the runner's): digests are in the plan's locked-input table
    plan_txt = B.PLAN.read_text(); rec['stage_script_manifests_recorded_in_plan'] = {k: (v in plan_txt) for k, v in {**{k: v for k, v in MANIFEST.items() if k != 'E0066'}, 'H0001': H1_MANIFEST}.items()}
    st = os.statvfs(B.OUT); probe = B.OUT / 'write-test-ok'
    if not probe.exists(): probe.write_text('E0077 write probe ' + B.utc() + '\n')
    rec['storage'] = {'distinct_device_from_root': os.stat(B.OUT).st_dev != os.stat('/').st_dev, 'free_gib': st.f_bavail * st.f_frsize / 2 ** 30, 'write_probe_file_kept': probe.exists(), 'archive_root_mounted': str(B.ARCHIVE).startswith('/Volumes/Causal Set Silo/') and os.path.ismount('/Volumes/Causal Set Silo')}
    ok = (rec['git']['launch_commit_exists'] and rec['git']['launch_commit_is_ancestor_of_head'] and all(v['equal'] for v in inputs.values()) and len(inputs) == 17
          and all(v['equals_plan'] for v in used['E0070_curves'].values())
          and all(v['checkpoint_equals_plan'] and v['grid_equals_plan'] for v in used['E0073_checkpoints_and_grids'].values())
          and all(v['equals_plan'] for v in used['E0073_summary_selection_table'].values())
          and all(v['equals_plan'] for v in used['E0073_files'].values() if v['equals_plan'] is not None)
          and all(v['checkpoint_equals_plan'] and v['grid_equals_plan'] for k_, v in used['E0076_files'].items() if 'checkpoint_equals_plan' in v) and all(v['equals_plan'] for v in used['E0076_files'].values() if v.get('equals_plan') is not None)
          and mdc['all_file_digests_equal_constants'] and mdc['all_have_recorded_digest'] and rec['manifest_digest_check_rows_equal_E0076_record'] and not rec['runner_manifest_constants_without_recorded_digest_row'] and all(rec['stage_script_manifests_recorded_in_plan'].values())
          and rec['storage']['distinct_device_from_root'] and rec['storage']['free_gib'] >= 1 and rec['storage']['write_probe_file_kept'] and rec['storage']['archive_root_mounted'])
    rec['passed'] = bool(ok); rec['finished_utc'] = B.utc(); jdump(B.OUT / 'provenance.json', rec); print('provenance passed', ok, 'locked inputs', len(inputs))
    if not ok: raise SystemExit('PROVENANCE FAILED')


SOURCE_SCAN_REVIEW = {
    'stale_E0075_labels': 'all hits are intended references: E0075 is the lineage base of the copied sources (digests asserted in e0077_base.py and build_runner.py) and its sealed manifest is one of the plan\'s locked inputs (and one of the 32 rows of the manifest-digest check); E0075\'s selections and grids are not used by E0077; no experiment_id, archive path, output label or summary key names E0075 as this record',
    'stale_E0076_labels': 'all hits are intended references: E0076 is the base of the copied sources (digests asserted in e0077_base.py and build_runner.py), the matched reference (sealed manifest 326747d5..., its EMA and raw grids, selected checkpoints, curves, free-F1 curves, archived actual_update_trace.json and row_dual_flags.npy, end states: all read through verify_manifest_file and compared with the plan digests) and the source of the 32-row manifest-digest-check comparison; its arms are labelled E0076_ema / E0076_raw as references; no experiment_id, archive path, output label or summary key names E0076 as this record (OUT is E0077/attempt-01; EXPERIMENT_ID, summary and manifest say E0077)',
    'stale_E0073_labels': 'all hits are intended references: E0073 is the control (locked checkpoints, grids, sealed selection table), the start state (resumable end state at update 829,440), the curve source for looks 2,881-4,320 (all 1,440 entries), the source of the rate-switch and rate-ratio-gate reference code and the base of the stream/segment reference code; no experiment_id, archive path, output label or summary key names E0073 as this record',
    'clip_value_other_than_1000': 'no hit: S_CLIP=1000 only; fit_pool asserts clip==S_CLIP; the post-fit gate asserts clip_max_norm_used==1000; CLIP_CTL=10 is the in-memory E0058 control constant of the inherited start-identity checks and is never in the candidate path',
    'lr_assignments_or_rates': 'the ONLY write to the optimizer lr is run_experiment.py line 403 (`g_[\'lr\']=LR_NEW`, inside fit_pool\'s resume branch, guarded by `LR_NEW is not None and resume[\'updates\']==E77_START`, executed once after the loaded lr 0.0005 is asserted (line 398) and recorded in restore_checks, before the first optimizer.step()); a state saved inside the segment (update > 829,440) is loaded with `_exp_lr=LR_NEW` asserted and never set (line 397-398). LR_NEW is armed to 0.00025 by ctx() for every stage; only the rate-ratio gate sets R.LR_NEW=None for its 0.0005 comparison run (a separate resumed run, no write) and re-arms it in a finally block. There is no schedule. All other hits are asserts, gate constants and keys (0.0005 loaded / 0.00025 trained), text, or this scan pattern; the inherited old-gate text at runner lines 1189/1214/1416 and the E0071 text are unused main() code',
    'reseed_or_discard_stream': 'runner line 370 (fit_pool) seeds a throw-away Generator which the resume branch immediately overwrites with the loaded order_state (restore check stream_generator_state_equal_loaded; the resume and full-pool gates and the post-fit end-state generator check compare the generator state bitwise); the other manual_seed calls are model-construction generators, the inherited unused main() and regen_stream (the independent regeneration, gates only, never the training stream)',
    'schedule_hook': 'no schedule hook: LR_SCHED is absent from the runner (build_runner.py starts from E0076\'s runner, which has none; rate_checks asserts the runner has no LR_SCHED attribute); the hits are the words in this review, in rate_checks, or comments',
    'gates_against_archived_update_traces': 'intended: the plan requires gating the stream also against E0076\'s archived actual_update_trace.json (and row_dual_flags.npy): e76_trace/e76_flags in e0077.py read them after verify_manifest_file and the plan digests; the stream gate, the resume gate, the full-pool gate (REF_TRACE_E0076) and the post-fit identity checks compare against them in addition to the independent regeneration; the remaining hits are the writes of this record\'s own actual_update_trace.json / row_dual_flags.npy and inherited, unused main() code and old reference loaders (e32_ref..e58_ref) that no E0077 stage calls',
    'tempfile_or_system_tmp': 'no tempfile or system temporary directory in any source (the hits are this scan pattern and its review text)',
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


def rate_checks(R):
    """The loaded group lr (0.0005) is asserted at load; the single switch to 0.00025 is the only code path that writes the rate (runner LR_NEW, applied once before the first step)."""
    chk = {'loaded_rate_value': LR0, 'trained_rate_value': NEW_LR, 'loaded_lr_is_exactly_0.0005': LR0 == 0.0005, 'trained_lr_is_exactly_0.00025': NEW_LR == 0.00025,
           '0.00025_equals_0.0005_over_2_double': NEW_LR == LR0 / 2, 'float32_0.00025_equals_float32_0.0005_over_2': bool(np.float32(NEW_LR) == np.float32(LR0) / 2),
           'no_lr_schedule_hook_in_runner': not hasattr(R, 'LR_SCHED'), 'runner_E77_LR0_is_0.0005_and_E77_LR1_is_0.00025': R.E77_LR0 == LR0 and R.E77_LR1 == NEW_LR, 'runner_LR_NEW_armed_at_0.00025': R.LR_NEW == NEW_LR,
           'note': 'the per-update lr log is gated at 0.00025 on every update; the loaded group lr (0.0005) is asserted, then set once to 0.00025'}
    chk['passed'] = bool(all(v for k, v in chk.items() if isinstance(v, bool))); return chk


_E76_TRACE = {}


def e76_trace(s):
    """E0076's archived actual_update_trace.json (first_update 829,441; 276,480 batches), verified against E0076's manifest and the plan digest; also its row_dual_flags.npy."""
    if s not in _E76_TRACE:
        p = rec_path('E0076', f'{s}/fit/actual_update_trace.json'); d = verify_manifest_file('E0076', p); assert d == E76_TRACE_SHA[s], ('E0076 trace digest', s, d)
        j = jload(p); assert j['first_update'] == START + 1 and j['updates'] == SEG_FULL and len(j['batches']) == SEG_FULL, (j['first_update'], j['updates'], len(j['batches']))
        _E76_TRACE[s] = np.array(j['batches'], dtype=np.int64); assert _E76_TRACE[s].shape == (SEG_FULL, 32)
    return _E76_TRACE[s]


def e76_flags(s):
    p = rec_path('E0076', f'{s}/fit/row_dual_flags.npy'); verify_manifest_file('E0076', p); return np.load(p)


def stream_gate(R, S, s, es, torch):
    """Integer stream gate against an independent regeneration and against E0076's archived actual_update_trace.json (first 768 updates). A fresh generator manual_seed(20261215 + seed) advanced 1,440 randperm(12288) passes
    equals the loaded order_state and perm; the first 32 entries of its pass 1,441 equal the loaded next_batch_indices; the regenerated passes are permutations; global pass 2,881 is original, 2,882 dual.
    The preflight regenerates the first two passes (the full-pool gate then compares the trained batches); the post-fit check covers all 720 passes."""
    npass = 2   # (E0077) the first two passes are also compared with E0076's archived trace
    reg, perms, st1440, perm1440, _ = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS); expect = expected_orient(npass)
    g = {'passes_checked': npass, 'regenerated_batches_shape_ok': tuple(reg.shape) == (npass * PB, 32),
         'every_regenerated_pass_is_a_permutation_of_12288': all(bool(torch.equal(p.sort().values, torch.arange(R.NPOOL))) for p in perms),
         'loaded_order_state_equals_regenerated_after_1440_passes': bool(torch.equal(es['order_state'], st1440)), 'loaded_perm_equals_regenerated_pass_1440': bool(torch.equal(es['perm'], perm1440)),
         'loaded_pos_end_of_pass': int(es['pos']) == PB, 'loaded_pass_idx_2880': int(es['pass_idx']) == START_GLOBAL_PASS,
         'first_batch_equals_loaded_next_batch_indices': reg[0].tolist() == es['next_batch_indices'], 'first_32_of_regenerated_pass_1441_equal_loaded_next_batch_indices': perms[0][:R.BATCH].tolist() == es['next_batch_indices'],
         'global_pass_2881_original_and_2882_dual': expect[0] == 'original' and expect[1] == 'dual',
         'regenerated_first_two_passes_equal_E0076_archived_trace_first_768_updates': bool(np.array_equal(np.array(reg, dtype=np.int64), e76_trace(s)[:npass * PB])),
         'E0076_archived_trace_first_batch_equals_loaded_next_batch_indices': e76_trace(s)[0].tolist() == es['next_batch_indices']}
    g['passed'] = all(v for k, v in g.items() if isinstance(v, bool)); return g


def loaded_gate(R, S, C, es, s, curve73):
    """Loaded-state gate: E0073's 829,440 end state for this seed. Every boolean is a gating key, including the loaded-state NLL equality with E0073's look-4,320 curve values (batch 16)."""
    import torch
    names = C.names; keys_ok = set(es) == {'raw', 'ema', 'ema_pending', 'ema_updates', 'adam', 'order_state', 'pass_idx', 'perm', 'pos', 'seen', 'training', 'training_new', 'stream', 'updates', 'looks_done', 'next_batch_indices', 'global_rng_state'}
    raw_hash = R.state_hash(es['raw']); ad = es['adam']; pg = ad['param_groups']; steps = sorted({int(v['step']) for v in ad['state'].values()})
    model = C.new_candidate(); model.load_state_dict({k: v.clone() for k, v in es['raw'].items()}, strict=True); model.eval()
    ema = R.EMA(model, names); ema.ema = {k: v.clone() for k, v in es['ema'].items()}; ema.pending = bool(es['ema_pending']); ema.updates = int(es['ema_updates'])
    raw_state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rawvec = C.validation(model); ema.sync(); emavec = ema.evaluate(lambda: C.validation(model)); restored = all(torch.equal(model.state_dict()[k], v) for k, v in raw_state_before.items())
    frozen = bool(C.frozen_equal(es['raw'], 'E0073_829440_end_state_raw'))
    reg, perms, st1440, perm1440, _fin = R.regen_stream(s, START_STREAM_PASS + 1, skip=START_STREAM_PASS); p1441 = perms[0]; nxt = es['next_batch_indices']
    g_ = torch.Generator(device='cpu'); g_.set_state(es['order_state']); nextperm = torch.randperm(R.NPOOL, generator=g_)
    raw_nll, ema_nll = rawvec.mean().item(), emavec.mean().item()
    gk = {'keys_exactly_the_17_registered_keys': keys_ok, 'state_file_sha256_equals_plan_and_E0073_manifest': B.sha(rec_path('E0073', f'{s}/fit/resumable_end_state.pt')) == STATE_SHA[s],
          'raw_state_sha256_equals_plan_look_4320': raw_hash == RAW_HASH_4320[s], 'raw_state_sha256_equals_E0073_sealed_curve_index_1439': raw_hash == curve73['hashes'][N73 - 1],
          'raw_state_has_31_trainable_tensors': all(n in es['raw'] for n in names) and len(names) == R.NPARAMS == 31,
          'update_counter_829440': int(es['updates']) == START, 'looks_done_4321_looks_0_to_4320': int(es['looks_done']) == START_LOOK + 1, 'ema_updates_829440': int(es['ema_updates']) == START, 'pass_idx_2880': int(es['pass_idx']) == START_GLOBAL_PASS, 'pos_384_end_of_pass': int(es['pos']) == PB,
          'training_lists_empty_at_look_boundary': len(es['training']) == 0 and len(es['training_new']) == 0, 'seen_is_full_pass': sorted(es['seen']) == list(range(R.NPOOL)), 'stream_label_is_E0071': es['stream'] == 'E0071', 'ema_pending_false_at_look_boundary': es['ema_pending'] is False,
          'adam_all_31_tensors_829440_steps': steps == [START] and len(ad['state']) == R.NPARAMS == 31,
          'adam_one_group_31_params_lr_0.0005_zero_decay_betas_eps': len(pg) == 1 and len(pg[0]['params']) == 31 and pg[0]['lr'] == LR0 and pg[0]['weight_decay'] == 0 and tuple(pg[0]['betas']) == (0.9, 0.999) and pg[0]['eps'] == 1e-8,
          'swap_restore_exact': restored, 'decoder_and_frozen_tensors_equal_E0019_start': frozen, 'clip_max_norm_1000': R.S_CLIP == 1000,
          'loaded_order_state_equals_state_of_independent_generator_after_1440_passes': bool(torch.equal(es['order_state'], st1440)), 'loaded_perm_equals_regenerated_pass_1440': bool(torch.equal(es['perm'], perm1440)), 'loaded_perm_is_permutation_of_12288_pool': bool(torch.equal(es['perm'].sort().values, torch.arange(R.NPOOL))),
          'loaded_next_batch_indices_equal_first_32_of_regenerated_pass_1441': nxt == p1441[:R.BATCH].tolist() and nxt == reg[0].tolist(), 'loaded_generator_next_permutation_equals_regenerated_pass_1441': bool(torch.equal(nextperm, p1441)),
          'loaded_pass_idx_2880_even_so_global_pass_2881_is_original_orientation_and_2882_dual': int(es['pass_idx']) % 2 == 0 and ((int(es['pass_idx']) + 1) % 2 == 1) and ((int(es['pass_idx']) + 2) % 2 == 0), 'global_rng_state_present_and_nonempty': bool(es['global_rng_state'].numel() > 0),
          'loaded_state_nll_equals_E0073_look_4320_bitwise': bool(ema_nll == NLL4320[s][0] and raw_nll == NLL4320[s][1] and curve73['ema'][N73 - 1] == NLL4320[s][0] and curve73['raw'][N73 - 1] == NLL4320[s][1])}
    chk = dict(gk); chk['raw_state_sha256'] = raw_hash; chk['ema_state_sha256'] = R.state_hash(ema.state()); chk['ema_tensor_hash'] = R.state_hash(es['ema'])
    chk['nll_values'] = {'raw_nll_host': raw_nll, 'ema_nll_host': ema_nll, 'plan_raw_nll': NLL4320[s][1], 'plan_ema_nll': NLL4320[s][0], 'raw_nll_minus_plan': raw_nll - NLL4320[s][1], 'ema_nll_minus_plan': ema_nll - NLL4320[s][0]}
    chk['passed'] = bool(all(gk.values())); chk['gating_keys'] = list(gk); chk['seed'] = s
    return chk


def optimizer_gate(R, S, C, es, torch):
    cand = C.new_candidate(); named = [(n, p) for n, p in cand.named_parameters() if n.startswith(S.trainable)]; params = [p for _, p in named]
    opt = R.adam_factory(params); opt.load_state_dict(copy.deepcopy(es['adam'])); g0 = opt.param_groups[0]
    g = {'trainable_names_equal_context_names': [n for n, _ in named] == C.names, 'one_group': len(opt.param_groups) == 1, 'group_holds_exactly_the_31_trainable_tensors': len(g0['params']) == 31 == R.NPARAMS and all(a is b for a, b in zip(g0['params'], params)),
         'optimizer_is_Adam': type(opt) is torch.optim.Adam, 'loaded_lr_0.0005': g0['lr'] == LR0, 'zero_weight_decay': g0['weight_decay'] == 0, 'betas_0.9_0.999': tuple(g0['betas']) == (0.9, 0.999), 'eps_1e-8': g0['eps'] == 1e-8,
         'clip_max_norm_1000_in_runner': R.S_CLIP == 1000, 'amsgrad_off': g0.get('amsgrad') is False,
         'adam_state_covers_31_tensors_829440_steps': len(es['adam']['state']) == 31 and sorted({int(v['step']) for v in es['adam']['state'].values()}) == [START]}
    g['passed'] = all(v for v in g.values() if isinstance(v, bool))
    g['notes'] = {'clip_applied_to_the_optimizer_parameter_list_structurally_in_fit_pool': 'structural property (fit_pool clips the same `params` list the optimizer was built from); not a gating key', 'reduced_from_E0071_candidate_start_gate': 'to the properties that apply to a resumed trained state'}
    return g


def resume_gate(R, S, C, odir, s):
    """Resume equality (same host): 192 continuous updates (829,441-829,632) against 96 + save + weights_only reload + 96. lr sequence (constant 0.00025 after the single switch from the loaded 0.0005), raw, EMA, Adam, stream generator state,
    permutation, position, next-batch indices and global RNG must be bitwise equal (gating)."""
    import torch
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); view = C.view; U = START; es, _ = load_start_state(R, S, s)
    A = R.run_fit(S, C, view, U + 192, zero, optimizer_factory=R.adam_factory, every=192, resume=es)
    B1 = R.run_fit(S, C, view, U + 96, zero, optimizer_factory=R.adam_factory, every=96, resume=es)
    odir = Path(odir); odir.mkdir(parents=True, exist_ok=True); path = odir / 'resume_gate_state_96.pt'; assert not path.exists(); torch.save(B1.st['end_state'], path); reloaded = torch.load(path, weights_only=True, map_location='cpu')
    B2 = R.run_fit(S, C, view, U + 192, zero, optimizer_factory=R.adam_factory, every=96, resume=reloaded)
    a, b = A.st['end_state'], B2.st['end_state']
    t = R.regen_stream(s, START_STREAM_PASS + 1, skip=START_STREAM_PASS)[0][:192]; atr = np.array(A.trace[U:], dtype=np.int64)
    srcA = ''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in A.flags)
    seq = [[NEW_LR]] * 192
    chk = {'raw_state_bitwise_equal': teq(a['raw'], b['raw']), 'ema_state_bitwise_equal': teq(a['ema'], b['ema']), 'ema_pending_and_update_count_equal': (a['ema_pending'], a['ema_updates']) == (b['ema_pending'], b['ema_updates']),
           'adam_state_bitwise_equal_including_lr': adam_eq(a['adam'], b['adam']), 'adam_lr_equals_0.00025_at_829632_both': a['adam']['param_groups'][0]['lr'] == b['adam']['param_groups'][0]['lr'] == NEW_LR,
           'adam_step_counts_equal_829632': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [U + 192] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
           'next_batch_indices_equal': a['next_batch_indices'] == b['next_batch_indices'], 'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])), 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])),
           'pass_position_equal': (a['pass_idx'], a['pos'], a['updates']) == (b['pass_idx'], b['pos'], b['updates']) and b['looks_done'] == a['looks_done'] + 1, 'current_pass_permutation_equal': bool(torch.equal(a['perm'], b['perm'])),
           'second_half_batches_equal': A.trace[U + 96:U + 192] == B2.trace[U + 96:U + 192], 'second_half_orientation_equal': bool(np.array_equal(A.flags[96:192], B2.flags)), 'final_look_ema_nll_equal': A.st['curve'][-1] == B2.st['curve'][-1], 'final_look_raw_nll_equal': A.st['rcurve'][-1] == B2.st['rcurve'][-1],
           'segment_one_updates_96_and_second_segment_updates_96': B1.result['optimizer_steps'] == U + 96 and B2.result['optimizer_steps'] == U + 192 and len(B2.flags) == 96,
           'stream_updates_829441_to_829632_equal_regenerated_pass_1441_prefix': bool(np.array_equal(atr, t)), 'stream_updates_829441_to_829632_equal_E0076_archived_trace_prefix': bool(np.array_equal(atr, e76_trace(s)[:192])), 'orientation_updates_829441_to_829632_all_original_global_pass_2881': srcA == 'O' * 192,
           'lr_sequence_constant_0.00025_continuous': A.lrlog.lrs == seq, 'lr_sequence_constant_0.00025_resumed_96_plus_96': B1.lrlog.lrs + B2.lrlog.lrs == seq, 'lr_sequences_continuous_and_resumed_equal': A.lrlog.lrs == B1.lrlog.lrs + B2.lrlog.lrs,
           'one_group_zero_decay_adam': A.lrlog.groups == {1} and B1.lrlog.groups == {1} and B2.lrlog.groups == {1} and all(x == [0] for x in A.lrlog.wds + B1.lrlog.wds + B2.lrlog.wds) and A.lrlog.types == {torch.optim.Adam},
           'reloaded_state_carries_lr_0.00025_asserted_at_load_never_set': reloaded['adam']['param_groups'][0]['lr'] == NEW_LR,
           'restore_checks_all_true_continuous_and_both_resumes': all(A.result['restore_checks'].values()) and all(B1.result['restore_checks'].values()) and all(B2.result['restore_checks'].values()), 'looks_labelled_4322_in_continuous_run': a['looks_done'] == START_LOOK + 2}
    chk['passed'] = all(v for v in chk.values() if isinstance(v, bool)); chk['seed'] = s; chk['next_batch_indices'] = a['next_batch_indices'][:8]; chk['state_file'] = str(path)
    chk['continuous_192_update_seconds_incl_one_look'] = A.result['seconds']; chk['restore_checks_continuous'] = A.result['restore_checks']
    chk['notes'] = {'saved_state_reloaded_with_weights_only': 'torch.load(weights_only=True) is executed above; a failure would raise'}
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
def adam_moments_eq(x, y):
    """Adam moments (exp_avg, exp_avg_sq) and step counts bitwise equal; param-group fields other than lr equal."""
    sx, sy = x['state'], y['state']
    import torch
    st = set(sx) == set(sy) and all(set(sx[k]) == set(sy[k]) and all(torch.equal(sx[k][n], sy[k][n]) for n in sx[k]) for k in sx)
    gx, gy = x['param_groups'], y['param_groups']
    return st and len(gx) == len(gy) == 1 and {k: v for k, v in gx[0].items() if k != 'lr'} == {k: v for k, v in gy[0].items() if k != 'lr'}


def rate_ratio_gate(R, S, C, s):
    """Same host, two independent loads of E0073's end state, one update (829,441) on the same batch: one at lr 0.00025 (set once after the 0.0005 assertion), one at lr 0.0005 (the loaded rate, no switch). Gate: Adam exp_avg, exp_avg_sq and step counts
    bitwise equal; for every element of the 31 trainable raw tensors, with p0 the loaded value, dq = p(0.00025) - p0 and dh = p(0.0005) - p0 in float64 from the float32 values: |dq - 0.5 dh| <= 1e-5 |dh| + ulp32(p0), ulp32(p0) = np.spacing(np.float32(|p0|)).
    The largest ratio of the left side to the bound is reported. (Adapted from E0073 attempt-02's rate_ratio_gate, 0.0005 against 0.001.)"""
    import torch
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); view = C.view
    esA, _ = load_start_state(R, S, s); esB, _ = load_start_state(R, S, s); p0 = {k: v.clone() for k, v in esA['raw'].items()}
    R.LR_NEW = NEW_LR
    try: A = R.run_fit(S, C, view, START + 1, zero, optimizer_factory=R.adam_factory, every=1, resume=esA)
    finally: R.LR_NEW = None
    try: Bc = R.run_fit(S, C, view, START + 1, zero, optimizer_factory=R.adam_factory, every=1, resume=esB)
    finally: R.LR_NEW = NEW_LR   # re-armed for every other gate and the fit
    a, b = A.st['end_state'], Bc.st['end_state']; worst = 0.0; worst_name = None; viol = []; per = {}
    for n in C.names:
        x0 = p0[n]; assert x0.dtype == torch.float32 and a['raw'][n].dtype == torch.float32
        x0d = x0.double().numpy(); dq = a['raw'][n].double().numpy() - x0d; dh = b['raw'][n].double().numpy() - x0d
        lhs = np.abs(dq - 0.5 * dh); ulp = np.spacing(np.abs(x0.numpy()).astype(np.float32)).astype(np.float64); bound = 1e-5 * np.abs(dh) + ulp
        ratio = float((lhs / bound).max()); per[n] = {'max_lhs_over_bound': ratio, 'elements': int(x0.numel()), 'violations': int((lhs > bound).sum()), 'max_abs_dh': float(np.abs(dh).max())}
        if ratio > worst: worst, worst_name = ratio, n
        if (lhs > bound).any(): viol.append(n)
    frozen_equal = all(torch.equal(a['raw'][n], p0[n]) and torch.equal(b['raw'][n], p0[n]) for n in a['raw'] if n not in C.names)
    g0 = a['adam']['param_groups'][0]
    g = {'adam_moments_and_steps_bitwise_equal_between_the_two_updates': adam_moments_eq(a['adam'], b['adam']), 'adam_lr_0.00025_and_0.0005_respectively': a['adam']['param_groups'][0]['lr'] == NEW_LR and b['adam']['param_groups'][0]['lr'] == LR0,
         'lr_log_0.00025_and_0.0005': A.lrlog.lrs == [[NEW_LR]] and Bc.lrlog.lrs == [[LR0]], 'batch_equal': A.trace[START] == Bc.trace[START], 'global_rng_state_equal_bitwise': bool(torch.equal(a['global_rng_state'], b['global_rng_state'])),
         'stream_generator_state_equal': bool(torch.equal(a['order_state'], b['order_state'])), 'restore_checks_all_true_both': all(A.result['restore_checks'].values()) and all(Bc.result['restore_checks'].values()),
         'adam_steps_829441_both': sorted({int(v['step']) for v in a['adam']['state'].values()}) == [START + 1] == sorted({int(v['step']) for v in b['adam']['state'].values()}),
         'bound_holds_for_every_element_of_the_31_raw_tensors': not viol and len(per) == 31, 'frozen_tensors_unchanged_in_both': frozen_equal, 'rate_is_exactly_0.00025_after_assertion': A.lrlog.lrs == [[0.00025]],
         'ratio_largest_lhs_over_bound': worst, 'ratio_largest_tensor': worst_name, 'ratio_at_most_1': worst <= 1.0, 'violating_tensors': viol, 'per_tensor': per,
         'adam_path': {'torch': torch.__version__, 'foreach': g0.get('foreach'), 'fused': g0.get('fused'), 'capturable': g0.get('capturable'), 'differentiable': g0.get('differentiable'), 'single_tensor_path_on_cpu': (g0.get('foreach') in (None, False)) and not g0.get('fused')}}
    g['passed'] = all(v for k, v in g.items() if isinstance(v, bool) and k != 'ratio_at_most_1') and g['ratio_at_most_1']; return g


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


def stage_preflight(a):
    import torch
    base, R, S = ctx(a.smoke, 'preflight'); seg = t_constants(R, a.smoke); S.smoke_preflight = bool(a.smoke); pdir = base / 'preflight'; pdir.mkdir(exist_ok=False)
    prov = jload(B.OUT / 'provenance.json'); assert prov['passed'], 'provenance not passed'
    res = {'smoke_non_evidential': a.smoke, 'threads_per_process': torch.get_num_threads(), 'started_utc': B.utc()}
    rc = rate_checks(R); jdump(pdir / 'rate_checks.json', rc); assert rc['passed'], rc; res['rate_checks'] = rc['passed']
    cg = R.closure_input_gate(S); jdump(pdir / 'closure_input_gate.json', cg); assert cg['passed'], 'closure/input gate'; jdump(pdir / 'dual_checks.json', S.dual_checks); res['closure_input_gate'] = True
    peaks = []
    for s in SEEDS:
        t0 = time.time(); C = R.seed_ctx(S, s, True); ctx_s = time.time() - t0; es, esd = load_start_state(R, S, s); (pdir / str(s)).mkdir(exist_ok=True); c73 = e73_curve(s)
        sg = stream_gate(R, S, s, es, torch); jdump(pdir / str(s) / 'stream_gate.json', sg); assert sg['passed'], ('stream gate', s, {k: v for k, v in sg.items() if v is False})
        lg = loaded_gate(R, S, C, es, s, c73); jdump(pdir / str(s) / 'loaded_state_gate.json', lg); assert lg['passed'], ('loaded-state gate', s, {k: v for k, v in lg.items() if v is False})
        og = optimizer_gate(R, S, C, es, torch); jdump(pdir / str(s) / 'optimizer_gate.json', og); assert og['passed'], ('optimizer gate', s, {k: v for k, v in og.items() if v is False})
        rr = rate_ratio_gate(R, S, C, s); jdump(pdir / str(s) / 'rate_ratio_gate.json', rr); assert rr['passed'], ('rate-ratio gate', s, {k: v for k, v in rr.items() if v is False and k != 'per_tensor'})
        r = {'seed_ctx_seconds': ctx_s, 'start_state_sha256': esd, 'stream_gate': sg['passed'], 'loaded_state_gate': lg['passed'], 'loaded_state_nll_equals_E0073_look_4320_bitwise': lg['loaded_state_nll_equals_E0073_look_4320_bitwise'], 'optimizer_gate': og['passed'], 'rate_ratio_gate': rr['passed'], 'rate_ratio_largest_lhs_over_bound': rr['ratio_largest_lhs_over_bound'], 'rate_ratio_largest_tensor': rr['ratio_largest_tensor'], 'rate_ratio_adam_path': rr['adam_path'], 'loaded_nll_values': lg['nll_values']}
        if not a.smoke:
            rg = resume_gate(R, S, C, pdir / str(s), s); jdump(pdir / str(s) / 'resume_gate.json', rg); assert rg['passed'], ('resume gate', s, {k: v for k, v in rg.items() if v is False})
            R.REF_TRACE_E0076 = e76_trace(s); fg = R.full_pool_gate(S, C, load_start_state(R, S, s)[0]); jdump(pdir / str(s) / 'full_pool_gate.json', fg); assert fg['passed'], ('full-pool gate (adapted to E0073\'s end state)', s, {k: v for k, v in fg['checks'].items() if v is False})
            cp = R.cache_prefix_gate(S, C); jdump(pdir / str(s) / 'cache_prefix_gate.json', cp); assert cp['passed'], ('cache-prefix gate', s, cp)
            cr, _g = control_replay(R, S, C, s); jdump(pdir / str(s) / 'control_replay.json', cr); assert cr['passed'], ('control replay', s, cr)
            mr, _g = matched_reference_replay(R, S, C, s); jdump(pdir / str(s) / 'matched_reference_replay.json', mr); assert mr['passed'], ('matched-reference replay', s, mr)
            per_upd = max(rg['continuous_192_update_seconds_incl_one_look'] / 192, fg['seconds'] / 768)
            r.update({'resume_gate': rg['passed'], 'full_pool_gate': fg['passed'], 'cache_prefix_gate': cp['passed'], 'control_replay': cr['passed'], 'matched_reference_replay': mr['passed'], 'seconds_per_update_single_process_incl_one_look': rg['continuous_192_update_seconds_incl_one_look'] / 192, 'full_pool_768_update_seconds': fg['seconds'], 'seconds_per_update_used': per_upd})
        else: r.update({'resume_gate': 'skipped in the smoke preflight (run in the real preflight)', 'full_pool_gate': 'skipped in the smoke preflight', 'cache_prefix_gate': 'skipped in the smoke preflight', 'control_replay': 'skipped in the smoke preflight', 'matched_reference_replay': 'skipped in the smoke preflight'})
        res[str(s)] = r; peaks.append(B.peak_rss_mib()); del C, es; gc.collect()
    res['peak_rss_mib_this_process_after_each_seed'] = peaks; res['peak_rss_mib_this_process'] = B.peak_rss_mib()
    keys = ('stream_gate', 'loaded_state_gate', 'loaded_state_nll_equals_E0073_look_4320_bitwise', 'optimizer_gate', 'rate_ratio_gate')
    if not a.smoke:
        per = max(res[str(s)]['seconds_per_update_used'] for s in SEEDS); proj = 1.2 * per * SEG_FULL
        sm = {}
        for s in SEEDS:   # smoke fit children's measured wall rate and peak RSS (non-evidential run of the same code path)
            p = B.smoke_dir() / str(s) / 'fit' / 'timing.json'
            if p.exists():
                sm[str(s)] = jload(p); fdp = B.smoke_dir() / str(s) / 'fit_done.json'
                if fdp.exists(): sm[str(s)]['peak_rss_mib'] = max(sm[str(s)]['peak_rss_mib'], jload(fdp).get('peak_rss_mib_after_post_fit_checks', 0.0))
        per_smoke = max([v['seconds_per_update'] for v in sm.values()] or [0.0]); proj_smoke = 1.2 * per_smoke * SEG_FULL
        used = max(proj, proj_smoke)
        res['time_projection'] = {'seconds_per_update_preflight_single_process': per, 'projection_x1.2_from_preflight': proj, 'smoke_fit_seconds_per_update_by_seed': {k: v['seconds_per_update'] for k, v in sm.items()}, 'projection_x1.2_from_smoke_rate': proj_smoke,
                                  'projection_used_x1.2': used, 'deadline_seconds': DEADLINE, 'E0073_parallel_rates_s_per_update': [0.235, 0.241], 'E0076_parallel_rates_s_per_update': [0.259, 0.260], 'plan_projection_at_0.260_x1.2_seconds': 86262, 'fits_within_deadline': used <= DEADLINE,
                                  'note': 'single-process preflight timing; the parallel fit adds two free-F1 curves per 6th look, the training-subset NLL and the dense state archive (E0073 measured 0.235 and 0.241 s per update in parallel, E0076 0.259 and 0.260 for the 72,370 s fit stage)'}
        fit_peaks = [v['peak_rss_mib'] for v in sm.values()]; child_peak = max([res['peak_rss_mib_this_process']] + fit_peaks)
        proj_mem = 2 * child_peak / 1024 + 0.5
        res['memory_projection'] = {'preflight_process_peak_rss_mib': res['peak_rss_mib_this_process'], 'smoke_fit_child_peak_rss_mib_by_seed': {k: v['peak_rss_mib'] for k, v in sm.items()}, 'per_child_peak_used_mib': child_peak,
                                    'parallel_total_projection_gib_two_children_plus_0.5_pipeline': proj_mem, 'preflight_failure_above_gib': 48, 'cap_for_pipeline_gib': 56, 'fits_below_48_gib': proj_mem <= 48, 'E0073_measured_gib_per_fit_and_total': [9.1, 16.8], 'E0076_measured_total_gib': 17.1}
        res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in keys + ('resume_gate', 'full_pool_gate', 'cache_prefix_gate', 'control_replay', 'matched_reference_replay')) and res['rate_checks'] and res['closure_input_gate']
                             and res['time_projection']['fits_within_deadline'] and res['memory_projection']['fits_below_48_gib'])
    else: res['passed'] = bool(all(res[str(s)][k] is True for s in SEEDS for k in keys) and res['rate_checks'] and res['closure_input_gate'])
    res['finished_utc'] = B.utc(); jdump(pdir / 'preflight.json', res); print('preflight passed', res['passed'], json.dumps(res.get('time_projection', {}))[:600], json.dumps(res.get('memory_projection', {}))[:400], flush=True)
    if not res['passed']: raise SystemExit('PREFLIGHT FAILED')


# ============================================================ fit
def stage_fit(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'fit-{s}'); seg = t_constants(R, a.smoke)
    pre = jload(base / 'preflight/preflight.json'); assert pre['passed'] or (a.smoke and all(pre[str(x)][k] is True for x in SEEDS for k in ('stream_gate', 'loaded_state_gate', 'optimizer_gate')))
    fd = base / str(s) / 'fit'; fd.mkdir(parents=True, exist_ok=False); internal = fd / 'ema_selected_internal'; dd = fd / 'dense_states'; dd.mkdir()
    C = R.seed_ctx(S, s, True); es, esd = load_start_state(R, S, s)
    zero = torch.zeros(R.NPOOL, dtype=torch.bool); step_info = {}; END = START + seg; snap_paths = {}; dense_index = []; every_d = dense_every(a.smoke)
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
    def dense_hook(look, raw_state, ema_state, value):
        """Dense state archive: the raw and EMA states at every `every_d`-th look of the segment (looks 4,332, 4,344, ..., 5,760; smoke: every 2nd look)."""
        if look > START_LOOK and (look - START_LOOK) % every_d == 0:
            for arm, sd in (('ema', ema_state), ('raw', raw_state)):
                p_ = dd / f'{arm}_look_{look}.pt'; torch.save({'model': {k: v.detach().clone() for k, v in sd.items()}, 'epoch': look, 'arm': arm}, p_)
                dense_index.append({'look': look, 'arm': arm, 'file': p_.relative_to(base).as_posix(), 'sha256': B.sha(p_), 'size_bytes': p_.stat().st_size, 'parameter_hash_as_the_curve_computes_it': R.state_hash(sd)})
    R.DENSE_HOOK = dense_hook
    t = time.perf_counter()
    RR = R.run_fit(S, C, C.view, R.TOTAL_UPDATES, zero, internal, log_every=60, optimizer_factory=R.adam_factory, at_end=at_end, every=EVERY,
                   curve_cut=R.LOCK_CUT2[s], curve_cut2=R.LOCK_CUT[s], sub=True, resume=es, snap=snap)
    R.DENSE_HOOK = None
    fit_seconds = time.perf_counter() - t
    st = RR.st; seg_trace = RR.trace[START:]; clipn = RR.result.pop('pre_clip_grad_norms'); split = RR.result.pop('train_loss_split_rows')
    # ---- write outputs before any post-fit assertion
    jdump(fd / 'actual_update_trace.json', {'first_update': START + 1, 'updates': seg, 'batches': seg_trace}); np.save(fd / 'row_dual_flags.npy', RR.flags)
    lrs = [x[0] for x in RR.lrlog.lrs]; jdump(fd / 'lr_per_update.json', {'first_update': START + 1, 'updates': len(lrs), 'rule': 'the single group lr set once to 0.00025 before the first step (loaded 0.0005 asserted); constant 0.00025 on every update', 'lr_by_update': lrs})
    jdump(fd / 'ema_validation_curve.json', {'first_look': START_LOOK + 1, 'validation_nll_by_look': st['curve'], 'raw_validation_nll_by_look': st['rcurve'], 'raw_state_sha256_by_look': st['raw_hash'],
                                             'segment_best_ema_look': st['best_epoch'], 'segment_best_ema_nll': st['best'], 'segment_best_raw_look': st['rbest_epoch'], 'segment_best_raw_nll': st['rbest']})
    jdump(fd / 'free_f1_curve.json', {'descriptive_only': True, 'cutoff_E0055': R.LOCK_CUT2[s], 'cutoff_E0058': R.LOCK_CUT[s], 'looks': st['f1_looks'], 'raw': st['f1_raw'], 'ema': st['f1_ema'], 'raw_E0058_cut': st['f1_raw2'], 'ema_E0058_cut': st['f1_ema2']})
    jdump(fd / 'training_subset_nll.json', {'descriptive_only': True, 'looks': st['sub_looks'], 'raw': st['sub_raw'], 'ema': st['sub_ema'], 'raw_new_rows': st['sub_new_raw'], 'ema_new_rows': st['sub_new_ema']})
    jdump(fd / 'train_loss_split.json', {'rows': split})
    jdump(fd / 'raw_ema_distance.json', {'definition': 'per look, over all trainable tensors: mean absolute element difference and global L2 norm between raw and EMA parameters', 'first_look': START_LOOK + 1, 'mean_abs_element_difference_by_look': st['dist_mean_abs'], 'global_l2_distance_by_look': st['dist_l2']})
    jdump(fd / 'dense_archive_index.json', {'dense_every_looks': every_d, 'smoke': a.smoke, 'files': dense_index})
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
    npass = seg // PB; reg, perms, _s0, _p0, fin_state = R.regen_stream(s, START_STREAM_PASS + npass, skip=START_STREAM_PASS)
    seg_arr = np.array(seg_trace, dtype=np.int64); orient = orient_of(RR.flags, npass); expect = expected_orient(npass)
    fin = lambda v: all(math.isfinite(x) for x in v)
    cnt = np.zeros(R.NPOOL, dtype=np.int64); dl = np.zeros(R.NPOOL, dtype=np.int64)
    for u, b in enumerate(seg_trace): cnt[b] += 1; dl[np.array(b)[RR.flags[u]]] += 1
    seq = [[NEW_LR]] * seg
    snap_ok = {}
    for u_ in R.SNAP_UPDATES:
        try:
            ss = torch.load(fd / f'resumable_state_{u_}.pt', weights_only=True, map_location='cpu')
            snap_ok[str(u_)] = bool(int(ss['updates']) == u_ and sorted({int(v['step']) for v in ss['adam']['state'].values()}) == [u_] and len(ss['adam']['state']) == R.NPARAMS and int(ss['looks_done']) == u_ // EVERY + 1 and int(ss['ema_updates']) == u_
                                    and len(ss['next_batch_indices']) == 32 and ss['adam']['param_groups'][0]['lr'] == NEW_LR and (a.smoke or ((u_ - START) % PB == 0 and int(ss['pos']) == PB)))
        except Exception: snap_ok[str(u_)] = False
    # dense archive: expected looks, files, raw parameter hash equal to the curve's raw_state_sha256_by_look entry at that look, EMA file equal to the evaluated EMA state (hash recorded), index digests equal the files
    exp_looks = list(range(START_LOOK + every_d, START_LOOK + seg // EVERY + 1, every_d)); dense_ok = {'looks_expected': len(exp_looks), 'per_arm_count': {}, 'raw_hash_equals_curve': True, 'index_digests_equal_files': True, 'looks_equal_expected': True}
    for arm in ('ema', 'raw'):
        rows_ = [r_ for r_ in dense_index if r_['arm'] == arm]; dense_ok['per_arm_count'][arm] = len(rows_); dense_ok['looks_equal_expected'] = dense_ok['looks_equal_expected'] and [r_['look'] for r_ in rows_] == exp_looks
        for r_ in rows_:
            p_ = base / r_['file']; dense_ok['index_digests_equal_files'] = dense_ok['index_digests_equal_files'] and B.sha(p_) == r_['sha256']
            if arm == 'raw':
                ld_ = torch.load(p_, weights_only=True, map_location='cpu'); dense_ok['raw_hash_equals_curve'] = dense_ok['raw_hash_equals_curve'] and R.state_hash(ld_['model']) == st['raw_hash'][r_['look'] - START_LOOK - 1] == r_['parameter_hash_as_the_curve_computes_it'] and ld_['epoch'] == r_['look']
            else:
                ld_ = torch.load(p_, weights_only=True, map_location='cpu'); dense_ok['ema_epoch_matches'] = dense_ok.get('ema_epoch_matches', True) and ld_['epoch'] == r_['look'] and len(ld_['model']) > 0
    t76 = e76_trace(s)[:seg]; f76 = e76_flags(s)[:seg]
    ident = {'trace_equals_independent_regeneration': bool(np.array_equal(seg_arr, reg)) and seg_arr.shape == (seg, 32),
             'trace_equals_E0076_archived_actual_update_trace': bool(np.array_equal(seg_arr, t76)) and t76.shape == (seg, 32), 'row_dual_flags_equal_E0076_archived_row_dual_flags': bool(np.array_equal(RR.flags, f76)),
             'per_pass_orientation_equals_independent_rule': orient == expect, 'row_dual_flags_equal_the_orientation_rule': bool(np.array_equal(RR.flags, np.repeat(np.array([e == 'dual' for e in expect]), PB)[:, None].repeat(32, axis=1))),
             'every_regenerated_pass_is_a_permutation_of_12288': all(bool(torch.equal(p.sort().values, torch.arange(R.NPOOL))) for p in perms),
             'each_pass_covers_all_12288_rows_once': all(sorted(i for b in seg_trace[p * PB:(p + 1) * PB] for i in b) == list(range(R.NPOOL)) for p in range(npass)),
             'each_graph_presented_npass_times_half_per_orientation': bool((cnt == npass).all() and (dl == npass // 2).all()),
             'first_batch_equals_loaded_next_batch_indices': seg_trace[0] == es['next_batch_indices'], 'restore_checks_all_true': all(RR.result['restore_checks'].values()),
             'end_state_stream_generator_equals_regenerated_final_state': bool(torch.equal(st['end_state']['order_state'], fin_state)),
             'lr_log_equals_0.00025_on_all_updates_one_group_zero_decay': RR.lrlog.lrs == seq and len(RR.lrlog.lrs) == seg and all(x == [0] for x in RR.lrlog.wds) and RR.lrlog.groups == {1} and RR.lrlog.types == {torch.optim.Adam},
             'adam_steps_all_equal_total': step_info.get('all_equal_total') is True and step_info.get('count') == R.NPARAMS, 'adam_final_lr_is_0.00025': step_info.get('lr') == [NEW_LR],
             'adam_betas_eps_decay': step_info.get('betas') == [[0.9, 0.999]] and step_info.get('eps') == [1e-8] and step_info.get('wd') == [0],
             'looks_count': len(st['curve']) == len(st['rcurve']) == len(st['raw_hash']) == seg // EVERY and bool(RR.result['looks_count_ok']),
             'decoder_bitwise_frozen': RR.result['decoder_frozen_mismatch'] == [], 'flags_shape_ok': bool(RR.flags_shape_ok), 'encoder_changed': bool(RR.result.get('encoder_changes_positive')),
             'all_values_finite': fin(st['curve']) and fin(st['rcurve']) and fin(clipn) and fin(st['f1_raw']) and fin(st['f1_ema']) and fin(st['dist_l2']) and fin(lrs),
             'end_state_updates': int(st['end_state']['updates']) == R.TOTAL_UPDATES and int(st['end_state']['looks_done']) == R.NLOOK, 'clip_1000': RR.result['clip_max_norm_used'] == 1000,
             'end_state_saved_with_lr_0.00025': st['end_state']['adam']['param_groups'][0]['lr'] == NEW_LR,
             'resumable_states_saved_and_complete': bool(snap_ok) and all(snap_ok.values()),
             'dense_archive_120_looks_per_arm_complete' if not a.smoke else 'dense_archive_smoke_looks_per_arm_complete': bool(dense_ok['looks_equal_expected'] and all(v == len(exp_looks) for v in dense_ok['per_arm_count'].values()) and (a.smoke or len(exp_looks) == 120)),
             'dense_archive_raw_parameter_hash_equals_curve_entry_at_each_look': bool(dense_ok['raw_hash_equals_curve']), 'dense_archive_index_digests_equal_files': bool(dense_ok['index_digests_equal_files']), 'dense_archive_ema_files_epoch_matches': bool(dense_ok.get('ema_epoch_matches', False))}
    ident['all_passed'] = all(ident.values()); ident['restore_checks'] = RR.result['restore_checks']; ident['snapshot_checks'] = snap_ok; ident['dense_archive_summary'] = dense_ok
    ident['notes'] = {'segment_first_look_labelled_4321': 'structural (curve first_look field and the looks_count gate)'}; jdump(fd / 'identity_checks.json', ident)
    jdump(fd / 'fit_result.json', {k: v for k, v in RR.result.items() if k not in ('encoder_param_changes',)} | {'start_state_sha256': esd, 'step_info': step_info})
    if not ident['all_passed']: raise SystemExit('E0077 FIT IDENTITY CHECKS FAILED ' + json.dumps({k: v for k, v in ident.items() if v is False}))
    jdump(base / str(s) / 'fit_done.json', {'seed': s, 'fit_seconds': fit_seconds, 'peak_rss_mib_after_post_fit_checks': B.peak_rss_mib()}); print('fit done seed', s, round(fit_seconds, 1), flush=True)




# ============================================================ score (per seed)
def stage_score(a):
    import torch
    s = a.seed; assert s in SEEDS
    base, R, S = ctx(a.smoke, f'score-{s}'); seg = t_constants(R, a.smoke); nlook = R.NLOOK; od = base / str(s); fd = od / 'fit'; assert jload(od / 'fit_done.json')['seed'] == s
    ident = jload(fd / 'identity_checks.json'); assert ident['all_passed']
    cv = jload(fd / 'ema_validation_curve.json'); r70 = e70_curves(S, s); cv73 = e73_curve(s)   # E0073's curve: all 1,440 entries (looks 2,881-4,320)
    enll = list(r70['enll']) + cv73['ema'] + cv['validation_nll_by_look']; rnll = list(r70['rnll']) + cv73['raw'] + cv['raw_validation_nll_by_look']; hashes = list(r70['hashes']) + cv73['hashes'] + cv['raw_state_sha256_by_look']
    assert len(enll) == len(rnll) == len(hashes) == nlook
    summ = {'seed': s, 'smoke_non_evidential': a.smoke, 'looks_total': nlook}
    jdump(od / 'spliced_curves.json', {'looks_0_2880_source': 'E0070 sealed ema_validation_curve.json (digest ' + r70['sha256'] + ')', 'looks_2881_4320_source': 'E0073 attempt-02 sealed fit/ema_validation_curve.json, all 1,440 entries (digest ' + cv73['sha256'] + ')',
                                       'looks_4321_on_source': 'this record fit/ema_validation_curve.json', 'ema_nll_by_look': enll, 'raw_nll_by_look': rnll, 'raw_state_sha256_by_look': hashes})
    sp = jload(od / 'spliced_curves.json'); e70f = r70['cv']; e73f = cv73['cv']; p73sp = rec_path('E0073', f'{s}/spliced_curves.json'); d73sp = verify_manifest_file('E0073', p73sp); t73sp = jload(p73sp)
    argmin = lambda c, hi: int(min(range(hi), key=lambda i: (c[i], i)))
    L3 = START_LOOK + 1   # 4,321 looks (0-4,320)
    trunc = {'E0070_curve_file_sha256': r70['sha256'], 'E0070_curve_file_equals_plan_digest': r70['sha256'] == E70_CURVE_SHA[s], 'E0073_curve_file_sha256': cv73['sha256'], 'E0073_curve_file_equals_plan_digest': cv73['sha256'] == E73_CURVE_SHA[s],
             'spliced_ema_looks_0_2880_equal_E0070_file_bitwise': sp['ema_nll_by_look'][:E70_LOOKS] == e70f['validation_nll_by_epoch'], 'spliced_raw_looks_0_2880_equal_E0070_file_bitwise': sp['raw_nll_by_look'][:E70_LOOKS] == e70f['raw_validation_nll_by_epoch'],
             'spliced_raw_hashes_looks_0_2880_equal_E0070_file': sp['raw_state_sha256_by_look'][:E70_LOOKS] == e70f['raw_state_sha256_by_epoch'],
             'spliced_ema_looks_2881_4320_equal_all_1440_E0073_file_entries_bitwise': sp['ema_nll_by_look'][E70_LOOKS:L3] == e73f['validation_nll_by_look'] and len(e73f['validation_nll_by_look']) == N73,
             'spliced_raw_looks_2881_4320_equal_all_1440_E0073_file_entries_bitwise': sp['raw_nll_by_look'][E70_LOOKS:L3] == e73f['raw_validation_nll_by_look'] and len(e73f['raw_validation_nll_by_look']) == N73,
             'spliced_raw_hashes_looks_2881_4320_equal_all_1440_E0073_file_entries': sp['raw_state_sha256_by_look'][E70_LOOKS:L3] == e73f['raw_state_sha256_by_look'] and len(e73f['raw_state_sha256_by_look']) == N73, 'E0073_file_first_look_is_2881': e73f['first_look'] == 2881,
             'crosscheck_E0073_spliced_curves_file_digest_equals_plan': d73sp == E73_SPLICED_SHA[s], 'crosscheck_spliced_looks_0_4320_equal_E0073_spliced_curves_ema_raw_hashes': sp['ema_nll_by_look'][:L3] == t73sp['ema_nll_by_look'][:L3] and sp['raw_nll_by_look'][:L3] == t73sp['raw_nll_by_look'][:L3] and sp['raw_state_sha256_by_look'][:L3] == t73sp['raw_state_sha256_by_look'][:L3],
             'own_curve_first_look_is_4321': cv['first_look'] == START_LOOK + 1, 'spliced_length_matches_looks': len(sp['ema_nll_by_look']) == nlook,
             'ema_minimum_restricted_to_looks_0_4320': argmin(enll, L3), 'raw_minimum_restricted_to_looks_0_4320': argmin(rnll, L3), 'expected_ema_look': RESTRICTED_4320[('ema', s)], 'expected_raw_look': RESTRICTED_4320[('raw', s)]}
    trunc['ema_restricted_selection_equals_E0073_sealed_selection'] = trunc['ema_minimum_restricted_to_looks_0_4320'] == RESTRICTED_4320[('ema', s)]; trunc['raw_restricted_selection_equals_E0073_sealed_selection'] = trunc['raw_minimum_restricted_to_looks_0_4320'] == RESTRICTED_4320[('raw', s)]
    trunc['passed'] = all(v for v in trunc.values() if isinstance(v, bool)); trunc['notes'] = {'grids': 'no grid is scored for these looks here; the same-host re-score of E0073\'s four archived selected states is the control replay (gating, below)', 'checkpoint_digests': 'equal to the plan table in the control replay'}
    summ['truncation_arm'] = trunc; jdump(od / 'truncation_arm.json', trunc); assert trunc['passed'], trunc
    C = R.seed_ctx(S, s, False); dev, target = S.dev, S.target
    # ---- selection over the 5,761 spliced looks (declared rule). A minimum in looks 0-4,320 is E0073's own selection: that seed's candidate is E0073's selected state scored by E0073's sealed grid (delta identically zero), not promotable.
    # This record's own earliest minimum over looks 4,321-5,760 is always scored and reported descriptively.
    sel = {'ema': argmin(enll, nlook), 'raw': argmin(rnll, nlook)}; seg_best = {'ema': L3 + argmin(cv['validation_nll_by_look'], len(cv['validation_nll_by_look'])), 'raw': L3 + argmin(cv['raw_validation_nll_by_look'], len(cv['raw_validation_nll_by_look']))}
    forced = bool(a.smoke and a.force_own_segment)   # smoke only: force the non-declared (own-segment) candidate path: the selected look is this record's own earliest minimum over looks 4,321 on, whatever the spliced minimum is
    if forced: sel = dict(seg_best)
    declared = {k: sel[k] <= START_LOOK for k in ('ema', 'raw')}; seg_models = {}; seg_ld = {}; src = {}; models = {}; loaded = {}
    for k in ('ema', 'raw'):
        p = fd / f'segment_best_{k}.pt'; ld = torch.load(p, weights_only=True, map_location='cpu'); m = C.createB().eval(); m.load_state_dict(ld['model'], strict=True); seg_models[k] = m; seg_ld[k] = ld
        assert ld['epoch'] == seg_best[k] and ld['validation_nll'] == (enll if k == 'ema' else rnll)[seg_best[k]], (k, ld['epoch'], seg_best[k])
        if not declared[k]: assert sel[k] == seg_best[k], (k, sel[k], seg_best[k])
        else: assert sel[k] == RESTRICTED_4320[(k, s)], (k, sel[k])
        src[k] = 'segment'; models[k] = seg_models[k]; loaded[k] = seg_ld[k]
    summ['smoke_forced_own_segment_path'] = forced
    summ['selection'] = {k: {'forced_non_declared_smoke_only': forced, 'selected_look_over_all_looks': sel[k], 'selected_nll': (enll if k == 'ema' else rnll)[sel[k]], 'selected_in_looks_0_4320': declared[k], 'candidate_source': ('E0073 selected state (declared rule)' if declared[k] else 'this record\'s segment'),
                              'candidate_state_scored': ('E0073\'s own selected %s state (look %d), scored by E0073\'s sealed grid at its locked cutoff: this seed\'s delta against E0073 is identically zero; this record\'s own earliest minimum over looks 4,321-5,760 is scored descriptively' % (k.upper() if k == 'ema' else k, sel[k]) if declared[k]
                                                         else 'the selected state (earliest minimum over all 5,761 looks, which lies in this record\'s looks 4,321-5,760)'),
                              'own_segment_earliest_minimum_look': seg_best[k], 'own_segment_earliest_minimum_nll': (enll if k == 'ema' else rnll)[seg_best[k]], 'own_segment_checkpoint_sha256': B.sha(fd / f'segment_best_{k}.pt'),
                              'candidate_checkpoint_sha256': (CONTROL[(k, s)]['ck'] if declared[k] else B.sha(fd / f'segment_best_{k}.pt'))} for k in ('ema', 'raw')}
    # ---- control replay and candidate grids on this host
    cr, cgr = control_replay(R, S, C, s); jdump(od / 'control_replay.json', cr); assert cr['passed'], cr; summ['control_replay'] = cr
    mr, mgr = matched_reference_replay(R, S, C, s); jdump(od / 'matched_reference_replay.json', mr); assert mr['passed'], mr; summ['matched_reference_replay'] = mr
    for k in ('ema', 'raw'):
        d = od / f'E0073_{k}'; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(cgr[k].T))
        d = od / f'E0076_{k}'; d.mkdir(parents=True, exist_ok=True); np.save(d / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(mgr[k].T))
    for tag in ('ema', 'raw'): (od / tag).mkdir(parents=True, exist_ok=True)
    G = {'E0073_ema': cgr['ema'], 'E0073_raw': cgr['raw'], 'E0076_ema': mgr['ema'], 'E0076_raw': mgr['raw']}; cut = {'E0073_ema': CONTROL[('ema', s)]['cut'], 'E0073_raw': CONTROL[('raw', s)]['cut'], 'E0076_ema': E76_REF[('ema', s)]['cut'], 'E0076_raw': E76_REF[('raw', s)]['cut']}
    ck73 = {k: load_state_model(C, rec_path('E0073', f'{s}/fit/segment_best_{k}.pt')) for k in ('ema', 'raw')}; ck76 = {k: load_state_model(C, rec_path('E0076', f'{s}/fit/segment_best_{k}.pt')) for k in ('ema', 'raw')}
    allmodels = {'E0073_ema': ck73['ema'][0], 'E0073_raw': ck73['raw'][0], 'E0076_ema': ck76['ema'][0], 'E0076_raw': ck76['raw'][0], 'ema': models['ema'], 'raw': models['raw']}; scalars = {'E0073_ema': ck73['ema'][1]['validation_nll'], 'E0073_raw': ck73['raw'][1]['validation_nll'], 'E0076_ema': ck76['ema'][1]['validation_nll'], 'E0076_raw': ck76['raw'][1]['validation_nll'], 'ema': loaded['ema']['validation_nll'], 'raw': loaded['raw']['validation_nll']}
    for k in ('ema', 'raw'):
        g, sec = residual_grid(R, S, models[k])
        G[k] = g; mm = g.mean(1); i = int(np.argmax(mm)); cut[k] = (i + 1) / 100
        np.save(od / k / 'grid_f1_per_graph_99_thresholds.npy', np.ascontiguousarray(g.T)); summ.setdefault('calibration', {})[k] = {'cutoff': cut[k], 'f1': float(mm[i]), 'grid_seconds': sec, 'ties_resolved_to_lowest': True, 'grid_source': 'scored this record', 'state_scored': summ['selection'][k]['candidate_state_scored']}
    cohort = S.cohort['validation']; rows = [{'sample_id': r['sample_id'], 'donor_id': cohort[(i - 1) % 64]['sample_id']} for i, r in enumerate(cohort)]; arms = {}
    for arm in ('E0073_ema', 'E0073_raw', 'E0076_ema', 'E0076_raw', 'ema', 'raw'):
        m = allmodels[arm]; codes = S.encode(m, dev); assert codes.shape == (64, 64, 16) and codes.dtype == torch.float32; C.frozen_equal(m.state_dict(), arm + '_scored')
        val = C.validation(m); ov = C.original_vec(m); torch.testing.assert_close(val, ov, rtol=1.3e-6, atol=1e-5)
        cb = {'callback_vector_max_abs_error_vs_original_vec': (val - ov).abs().max().item(), 'callback_mean': val.mean().item(), 'saved_checkpoint_scalar': scalars[arm], 'diff_vs_saved_scalar': val.mean().item() - scalars[arm], 'rtol': 1.3e-6, 'atol': 1e-5}
        if arm in ('ema', 'raw') and src[arm] == 'segment': torch.testing.assert_close(val.mean(), torch.tensor(scalars[arm]), rtol=1.3e-6, atol=1e-5); cb['scalar_check'] = 'asserted (same host, this record\'s fit)'
        else: cb['scalar_check'] = 'recorded (descriptive: a sealed checkpoint scalar from another run or host)'
        thr = cut[arm]; Gm = G[arm]; info = {'checkpoint_look': (loaded[arm]['epoch'] if arm in loaded else (ck73 if arm.startswith('E0073') else ck76)[arm.split('_')[1]][1]['epoch']), 'threshold': thr, 'validation_free_f1': float(Gm[col(thr)].mean()), 'callback': cb, 'conditions': {}}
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
    # ---- training-subset NLL at the selected looks (first 64 pool rows; first 64 train-extra-03 rows = pool rows 6,144-6,207), original orientation (descriptive), with presentation counts; exposure at E0077's end: 3,600 and 2,160 presentations
    sub = {}
    def subnll(m):
        with torch.no_grad(): return {'pool_rows_0_63': float(C.pool_rows_nll(m, 0, 64).double().mean()), 'train_extra_03_pool_rows_6144_6207': float(C.pool_rows_nll(m, R.NPOOL65, 64).double().mean())}
    for k in ('ema', 'raw'):
        sub[f'E0077_{k}_own_segment_minimum_look_{loaded[k]["epoch"]}'] = {**subnll(models[k]), 'presentations_per_pool_graph': presentations(loaded[k]['epoch']), 'selected_look_over_all_looks': sel[k], 'selected_in_looks_0_4320': declared[k]}
        sub[f'E0076_{k}_selected_look_{E76_REF[(k, s)]["look"]}'] = {**subnll(ck76[k][0]), 'presentations_per_pool_graph': presentations(E76_REF[(k, s)]['look']), 'is_the_matched_reference': True}
        sub[f'E0073_{k}_selected_look_{CONTROL[(k, s)]["look"]}'] = {**subnll(ck73[k][0]), 'presentations_per_pool_graph': presentations(CONTROL[(k, s)]['look']), 'is_this_records_candidate_for_the_seed': bool(declared[k])}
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
    # ---- diagnostics (E0051 definitions): E0077's own segment-minimum EMA state at its own cutoff and at E0073's, E0073 EMA at its locked cutoff (= this record's candidate for a seed whose minimum lies in looks 0-4,320); paired gap against E0073 (host)
    c73 = CONTROL[('ema', s)]['cut']; diag = {}
    for nm, (mdl, cc) in {'E0077_ema': (models['ema'], cut['ema']), 'E0077_ema_at_E0073_cutoff': (models['ema'], c73), 'E0073_ema': (allmodels['E0073_ema'], c73), 'E0077_raw': (models['raw'], cut['raw']), 'E0076_ema': (allmodels['E0076_ema'], cut['E0076_ema']), 'E0076_raw': (allmodels['E0076_raw'], cut['E0076_raw']), 'E0073_raw': (allmodels['E0073_raw'], CONTROL[('raw', s)]['cut'])}.items():
        dg, arr = R.diagnostics(S, mdl, cc, s, od / f'diagnostics_{nm}'); jdump(od / f'diagnostics_{nm}' / f'diagnostics_{nm}.json', dg); diag[nm] = dg
    summ['diagnostics'] = diag; jdump(od / 'per_graph.json', rows)
    # ---- end state against E0073's end state (relative L2; plan digests)
    mend = torch.load(fd / 'resumable_end_state.pt', weights_only=True, map_location='cpu')
    def rel(x, y):
        n = sum(float(((x[k].double() - y[k].double()) ** 2).sum()) for k in y if y[k].is_floating_point()); d = sum(float((y[k].double() ** 2).sum()) for k in y if y[k].is_floating_point()); return math.sqrt(n / d)
    summ['end_state_relative_l2_vs_E0073_and_E0076'] = {}
    for rid, ref in (('E0073', E73_END_SHA), ('E0076', E76_END_SHA)):
        tp = rec_path(rid, f'{s}/fit/resumable_end_state.pt'); td = verify_manifest_file(rid, tp); assert td == ref[s], (rid, 'end state digest')
        tend = torch.load(tp, weights_only=True, map_location='cpu')
        summ['end_state_relative_l2_vs_E0073_and_E0076'][rid] = {f'{rid}_end_state_sha256': td, 'raw': rel(mend['raw'], tend['raw']), 'ema': rel(mend['ema'], tend['ema']), 'definition': f'sqrt(sum ||x-y||^2 / sum ||y||^2) over floating-point tensors, y = {rid}'}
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
    base = B.smoke_dir() if a.smoke else B.OUT; sm = a.smoke; seg = 768 if sm else SEG_FULL; nseg = seg // EVERY; nlook = (START + seg) // EVERY + 1; last = nlook - 1; L3 = START_LOOK + 1
    S1 = {s: jload(base / str(s) / 'score_seed.json') for s in SEEDS}; assert all(S1[s]['all_checks_passed'] for s in SEEDS)
    grid = lambda s, arm: load_grid99(base / str(s) / arm / 'grid_f1_per_graph_99_thresholds.npy')
    G = {(s, arm): grid(s, arm) for s in SEEDS for arm in ('ema', 'raw', 'E0073_ema', 'E0073_raw', 'E0076_ema', 'E0076_raw')}
    cut = {(s, arm): S1[s]['arms'][arm]['threshold'] for s in SEEDS for arm in ('ema', 'raw', 'E0073_ema', 'E0073_raw', 'E0076_ema', 'E0076_raw')}
    row = lambda s, arm, c=None: np.array(G[(s, arm)][col(cut[(s, arm)] if c is None else c)], dtype=np.float64)
    out = {'experiment_id': 'E0077', 'attempt': 'attempt-01', 'smoke_non_evidential': sm, 'plan_sha256': B.PLAN_SHA, 'launch_commit': B.LAUNCH_COMMIT, 'runner_sha256': B.sha(B.HERE / 'run_experiment.py'), 'seeds': {str(s): S1[s] for s in SEEDS}}
    # ---- sealed reference data (verified against manifests): E0073's curves, spliced curves and free-F1 curves; E0076's spliced curves, free-F1 curves, grids (the matched reference)
    e73sp = {}; e73f1 = {}; e76sp = {}; e76f1 = {}; r76 = {}
    for s in SEEDS:
        p73 = rec_path('E0073', f'{s}/spliced_curves.json'); assert verify_manifest_file('E0073', p73) == E73_SPLICED_SHA[s]; e73sp[s] = jload(p73); p73f = rec_path('E0073', f'{s}/fit/free_f1_curve.json'); verify_manifest_file('E0073', p73f); e73f1[s] = jload(p73f)
        assert len(e73sp[s]['ema_nll_by_look']) == L3
        p76 = rec_path('E0076', f'{s}/spliced_curves.json'); assert verify_manifest_file('E0076', p76) == E76_SPLICED_SHA[s]; e76sp[s] = jload(p76); p76f = rec_path('E0076', f'{s}/fit/free_f1_curve.json'); verify_manifest_file('E0076', p76f); e76f1[s] = jload(p76f)
        assert len(e76sp[s]['ema_nll_by_look']) == NLOOK_FULL
        for k in ('ema', 'raw'):   # the replayed matched-reference grid (saved by the score stage) equals E0076's sealed grid bitwise (also gated there); its row at the plan cutoff equals the plan's exact F1
            pg = rec_path('E0076', f'{s}/{k}/grid_f1_per_graph_99_thresholds.npy'); assert verify_manifest_file('E0076', pg) == E76_REF[(k, s)]['grid']; g76 = load_grid99(pg); assert np.array_equal(g76, G[(s, 'E0076_' + k)]), ('E0076 replay grid', s, k)
            assert float(g76[col(E76_REF[(k, s)]['cut'])].mean()) == E76_REF[(k, s)]['f1'], ('E0076 sealed grid F1', s, k); r76[(s, k)] = np.array(g76[col(E76_REF[(k, s)]['cut'])], dtype=np.float64)
    # ---- selection table and declared rule
    decl = {k: {s: bool(S1[s]['selection'][k]['selected_in_looks_0_4320']) for s in SEEDS} for k in ('ema', 'raw')}; any_decl_ema = any(decl['ema'].values()); any_decl_raw = any(decl['raw'].values())
    pick = lambda k, s: ('E0073_' + k) if decl[k][s] else k   # the candidate arm of a seed: E0073's own selected state when the minimum lies in looks 0-4,320 (delta identically zero)
    crow = lambda k, s, c=None: row(s, pick(k, s), c)
    out['selection_table'] = {str(s): {'ema_candidate': {'look': S1[s]['selection']['ema']['selected_look_over_all_looks'], 'arm_scored': pick('ema', s), 'cutoff': cut[(s, pick('ema', s))], 'f1': float(crow('ema', s).mean()), 'checkpoint_sha256': S1[s]['selection']['ema']['candidate_checkpoint_sha256'], 'selected_in_looks_0_4320': decl['ema'][s], 'state_scored': S1[s]['selection']['ema']['candidate_state_scored']},
                                      'raw_candidate': {'look': S1[s]['selection']['raw']['selected_look_over_all_looks'], 'arm_scored': pick('raw', s), 'cutoff': cut[(s, pick('raw', s))], 'f1': float(crow('raw', s).mean()), 'checkpoint_sha256': S1[s]['selection']['raw']['candidate_checkpoint_sha256'], 'selected_in_looks_0_4320': decl['raw'][s], 'state_scored': S1[s]['selection']['raw']['candidate_state_scored']},
                                      'ema_own_segment_minimum': {'look': S1[s]['selection']['ema']['own_segment_earliest_minimum_look'], 'cutoff': cut[(s, 'ema')], 'f1': float(row(s, 'ema').mean()), 'checkpoint_sha256': S1[s]['selection']['ema']['own_segment_checkpoint_sha256']},
                                      'raw_own_segment_minimum': {'look': S1[s]['selection']['raw']['own_segment_earliest_minimum_look'], 'cutoff': cut[(s, 'raw')], 'f1': float(row(s, 'raw').mean()), 'checkpoint_sha256': S1[s]['selection']['raw']['own_segment_checkpoint_sha256']},
                                      'E0073_ema': {'look': CONTROL[('ema', s)]['look'], 'cutoff': cut[(s, 'E0073_ema')], 'f1': float(row(s, 'E0073_ema').mean()), 'checkpoint_sha256': CONTROL[('ema', s)]['ck']},
                                      'E0073_raw': {'look': CONTROL[('raw', s)]['look'], 'cutoff': cut[(s, 'E0073_raw')], 'f1': float(row(s, 'E0073_raw').mean()), 'checkpoint_sha256': CONTROL[('raw', s)]['ck']},
                                      'E0076_ema': {'look': E76_REF[('ema', s)]['look'], 'cutoff': cut[(s, 'E0076_ema')], 'f1': float(row(s, 'E0076_ema').mean()), 'checkpoint_sha256': E76_REF[('ema', s)]['ck']},
                                      'E0076_raw': {'look': E76_REF[('raw', s)]['look'], 'cutoff': cut[(s, 'E0076_raw')], 'f1': float(row(s, 'E0076_raw').mean()), 'checkpoint_sha256': E76_REF[('raw', s)]['ck']},
                                      } for s in SEEDS}
    c73e = {s: row(s, 'E0073_ema') for s in SEEDS}; c73r = {s: row(s, 'E0073_raw') for s in SEEDS}
    c76e = {s: row(s, 'E0076_ema') for s in SEEDS}; c76r = {s: row(s, 'E0076_raw') for s in SEEDS}; ref_mean = float(np.mean([c76e[s].mean() for s in SEEDS]))
    assert all(float(c76e[s].mean()) == E76_REF[('ema', s)]['f1'] and float(c76r[s].mean()) == E76_REF[('raw', s)]['f1'] for s in SEEDS) and abs(ref_mean - E76_MEAN_EMA) <= 1e-7, ('E0076 matched reference values', ref_mean)
    out['matched_reference_mean_ema_f1_E0076'] = ref_mean
    ctrl_mean = float(np.mean([c73e[s].mean() for s in SEEDS])); out['control_mean_ema_f1'] = ctrl_mean; out['control_mean_ema_f1_within_1e-7_of_plan'] = abs(ctrl_mean - CONTROL_MEAN_EMA) <= 1e-7
    assert all(float(c73e[s].mean()) == CONTROL[('ema', s)]['f1'] for s in SEEDS) and all(float(c73r[s].mean()) == CONTROL[('raw', s)]['f1'] for s in SEEDS) and out['control_mean_ema_f1_within_1e-7_of_plan']
    # ---- primary (candidate EMA minus E0073 EMA), secondaries, promotion rule
    ema = {s: crow('ema', s) for s in SEEDS}; raw = {s: crow('raw', s) for s in SEEDS}; own_ema = {s: row(s, 'ema') for s in SEEDS}; own_raw = {s: row(s, 'raw') for s in SEEDS}
    prim = paired(ema, c73e); rawsec = paired(raw, c73r); emaraw = paired(ema, raw)
    shuf = {}
    for s in SEEDS:
        rows = jload(base / str(s) / 'per_graph.json'); arm = pick('raw', s); shuf[s] = np.array([r[arm]['matched']['f1'] - r[arm]['shuffled']['f1'] for r in rows])
    rms = boot((shuf[7] + shuf[17]) / 2); rms['by_seed'] = {str(s): float(shuf[s].mean()) for s in SEEDS}
    out['primary_ema_minus_E0073_ema'] = prim; out['secondary_raw_minus_E0073_raw_registered'] = rawsec; out['secondary_ema_minus_own_raw'] = emaraw; out['secondary_raw_matched_minus_shuffled'] = rms
    gates_ok = all(S1[s]['all_checks_passed'] and S1[s]['truncation_arm']['passed'] and S1[s]['control_replay']['passed'] and S1[s]['identity_checks_fit']['all_passed'] for s in SEEDS)
    declared_case = bool(any_decl_ema)
    out['declared_rule'] = {'ema_selected_looks_over_all_looks': {str(s): S1[s]['selection']['ema']['selected_look_over_all_looks'] for s in SEEDS}, 'raw_selected_looks_over_all_looks': {str(s): S1[s]['selection']['raw']['selected_look_over_all_looks'] for s in SEEDS},
                            'ema_selected_in_looks_0_4320_by_seed': {str(s): decl['ema'][s] for s in SEEDS}, 'raw_selected_in_looks_0_4320_by_seed': {str(s): decl['raw'][s] for s in SEEDS},
                            'ema_per_seed_delta_identically_zero': {str(s): bool(decl['ema'][s]) for s in SEEDS}, 'both_seeds_in_declared_case_so_primary_E0077_minus_E0073_identically_zero': bool(all(decl['ema'].values())),
                            'consequence': 'the candidate is the earliest EMA-NLL minimum over the 5,761 spliced looks (E0070 looks 0-2,880, E0073 looks 2,881-4,320, this record 4,321-5,760). If it lies in looks 0-4,320 on a seed, that seed\'s candidate is E0073\'s own selected EMA state scored by E0073\'s sealed grid at its locked cutoff (delta identically zero); the record cannot satisfy "both seeds favour the candidate", is not promotable and counts as a valid non-improvement; this record\'s own earliest EMA minimum over looks 4,321-5,760 is scored and reported descriptively for that seed'}
    out['declared_case_minimum_in_looks_0_4320_either_seed'] = declared_case; out['declared_case_raw_minimum_in_looks_0_4320_either_seed'] = any_decl_raw; out['candidate_state_scored'] = {str(s): S1[s]['selection']['ema']['candidate_state_scored'] for s in SEEDS}; out['all_gates_passed'] = bool(gates_ok)
    out['qualifies'] = bool(gates_ok and (not declared_case) and prim['mean'] >= 0.005 and prim['both_seeds_positive'] and prim['ci95'][0] > 0)
    out['saturation_trigger'] = {'registered': False, 'note': 'no saturation trigger is registered for E0077; batch 16 continues with E0078 under the proposal\'s B16 rule (see batch16_decision_input)'}
    out['counting'] = {'promote': out['qualifies'], 'declared_case_not_promotable': declared_case, 'criteria': {'primary_gain_at_least_0.005': prim['mean'] >= 0.005, 'both_seeds_favour_candidate': prim['both_seeds_positive'], 'paired_interval_lower_bound_positive': prim['ci95'][0] > 0, 'minimum_not_in_looks_0_4320': not declared_case},
                       'outcome': 'promotion (count reset to zero; E0077 becomes the incumbent)' if out['qualifies'] else ('valid non-improvement, declared case: the EMA minimum lies in looks 0-4,320 on at least one seed (count three to four; batch 16\'s second counted record)' if declared_case else 'valid non-improvement (count three to four; batch 16\'s second counted record)')}
    # ---- descriptive contrasts (never used for selection or promotion)
    D = {}
    D['common_cutoff_primary_candidate_at_E0073_cutoffs_minus_E0073_ema'] = paired({s: crow('ema', s, CONTROL[('ema', s)]['cut']) for s in SEEDS}, c73e); D['common_cutoff_primary_candidate_at_E0073_cutoffs_minus_E0073_ema']['candidate_f1_at_E0073_cutoff_by_seed'] = {str(s): float(crow('ema', s, CONTROL[('ema', s)]['cut']).mean()) for s in SEEDS}
    D['E0077_ema_minus_own_raw_with_references'] = {**emaraw, 'E0073_ema_minus_own_raw_recomputed': paired(c73e, c73r), 'E0073_ema_minus_own_raw_quoted': E73_EMA_MINUS_RAW_QUOTED, 'E0076_ema_minus_own_raw_recomputed': paired(c76e, c76r), 'E0076_ema_minus_own_raw_quoted': E76_EMA_MINUS_RAW_QUOTED}
    # the matched rate contrast: E0077's own-segment earliest EMA minimum (the candidate where the declared case does not apply; the state used in E0077 - E0076 where it does) against E0076's sealed EMA grid, each at its own look and cutoff
    D['E0077_ema_minus_E0076_ema_each_at_own_look_and_cutoff'] = paired(own_ema, c76e); D['E0077_ema_minus_E0076_ema_each_at_own_look_and_cutoff']['note'] = 'E0077 own-segment earliest EMA minimum (looks 4,321-5,760) at its own calibrated cutoff minus E0076 EMA (looks 5649 / 5724) at its cutoff (0.65 / 0.56): the rate contrast at this budget; same host, same start state, identical stream'
    D['E0077_ema_minus_E0076_ema_at_E0076_cutoffs'] = paired({s: row(s, 'ema', E76_REF[('ema', s)]['cut']) for s in SEEDS}, c76e)
    D['E0077_raw_minus_E0076_raw_each_at_own_look_and_cutoff'] = paired(own_raw, c76r)
    D['E0076_ema_minus_E0073_ema_recomputed_from_sealed_grids'] = paired(c76e, c73e)
    D['E0076_ema_minus_own_raw_recomputed'] = {**paired(c76e, c76r), 'quoted': E76_EMA_MINUS_RAW_QUOTED}
    D['E0077_candidate_ema_minus_E0076_ema_each_at_own_look_and_cutoff'] = paired(ema, c76e)
    flag = bool(D['E0077_ema_minus_E0076_ema_each_at_own_look_and_cutoff']['both_seeds_positive'] and all(float((own_ema[s] - c76e[s]).mean()) > 0 for s in SEEDS))
    out['batch16_decision_input'] = {'E0077_minus_E0076_positive_both_seeds': flag, 'by_seed_delta': D['E0077_ema_minus_E0076_ema_each_at_own_look_and_cutoff']['by_seed'], 'mean_delta': D['E0077_ema_minus_E0076_ema_each_at_own_look_and_cutoff']['mean'], 'ci95': D['E0077_ema_minus_E0076_ema_each_at_own_look_and_cutoff']['ci95'], 'called': D['E0077_ema_minus_E0076_ema_each_at_own_look_and_cutoff']['called'],
                                     'rule': 'E0077 - E0076 positive with both seeds positive (each at its own selected look and cutoff) picks E0077\'s lineage as B16 for E0078 and the batch-64 arm for E0079 (batch 16, items 3-5); descriptive for promotion; the contrast is own-segment EMA minimum against E0076 EMA'}
    D['own_segment_earliest_ema_minimum_minus_E0073_ema_descriptive_every_seed'] = paired(own_ema, c73e)
    D['own_segment_earliest_ema_minimum_at_E0073_cutoffs_minus_E0073_ema_descriptive'] = paired({s: row(s, 'ema', CONTROL[('ema', s)]['cut']) for s in SEEDS}, c73e)
    D['own_segment_earliest_raw_minimum_minus_E0073_raw_descriptive'] = paired(own_raw, c73r)
    D['own_segment_earliest_ema_minimum_minus_own_segment_earliest_raw_minimum'] = paired(own_ema, own_raw)
    out['descriptive_contrasts'] = D
    # ---- end-of-budget dynamics and the NLL step
    dyn = {}; step = {}
    for s in SEEDS:
        sp = jload(base / str(s) / 'spliced_curves.json'); eC = sp['ema_nll_by_look']; rC = sp['raw_nll_by_look']; fo = jload(base / str(s) / 'fit/free_f1_curve.json'); e3 = e73sp[s]['ema_nll_by_look']; r3 = e73sp[s]['raw_nll_by_look']; f3 = e73f1[s]; e6 = e76sp[s]['ema_nll_by_look']; r6 = e76sp[s]['raw_nll_by_look']; f6 = e76f1[s]; last76 = NLOOK_FULL - 1
        dyn[str(s)] = {'window_looks_E0077': [WIN, last], 'window_looks_E0073': [WIN73, START_LOOK], 'units': {'nll': 'nats per 100,000 updates', 'f1': 'F1 per 10,000 updates'},
                       'E0077_ema_nll_slope': nll_slope(eC, WIN, last), 'E0077_raw_nll_slope': nll_slope(rC, WIN, last), 'E0073_ema_nll_slope_recomputed': nll_slope(e3, WIN73, START_LOOK), 'E0073_raw_nll_slope_recomputed': nll_slope(r3, WIN73, START_LOOK),
                       'E0073_ema_nll_slope_quoted_seed_order_7_17': E73_DYN_QUOTED['ema_nll_slope_per_1e5_updates'][SEEDS.index(s)],
                       'E0076_ema_nll_slope_recomputed': nll_slope(e6, WIN, last76), 'E0076_raw_nll_slope_recomputed': nll_slope(r6, WIN, last76), 'E0076_ema_nll_slope_quoted_seed_order_7_17': E76_DYN_QUOTED['ema_nll_slope_per_1e5_updates'][SEEDS.index(s)], 'E0076_raw_nll_slope_quoted_seed_order_7_17': E76_DYN_QUOTED['raw_nll_slope_per_1e5_updates'][SEEDS.index(s)],
                       'E0076_ema_nll_minimum_look': int(np.argmin(e6)), 'E0076_looks_between_ema_nll_minimum_and_end': int(last76 - np.argmin(e6)), 'E0076_looks_between_quoted_seed_order_7_17': E76_DYN_QUOTED['looks_between_ema_nll_min_and_end'][SEEDS.index(s)], 'E0076_raw_nll_minimum_look': int(np.argmin(r6)), 'E0076_looks_between_raw_nll_minimum_and_end': int(last76 - np.argmin(r6)),
                       'E0076_ema_f1_slope_per_10000_updates': {'cutoffs_0.54_0.64': f1slope(f6['looks'], f6['ema'], WIN), 'cutoffs_0.52_0.58': f1slope(f6['looks'], f6['ema_E0058_cut'], WIN)}, 'E0076_raw_f1_slope_per_10000_updates': {'cutoffs_0.54_0.64': f1slope(f6['looks'], f6['raw'], WIN), 'cutoffs_0.52_0.58': f1slope(f6['looks'], f6['raw_E0058_cut'], WIN)},
                       'E0077_ema_nll_minimum_look_over_all_looks': int(np.argmin(eC)), 'E0077_looks_between_ema_nll_minimum_and_end': int(last - np.argmin(eC)), 'E0077_raw_nll_minimum_look_over_all_looks': int(np.argmin(rC)), 'E0077_looks_between_raw_nll_minimum_and_end': int(last - np.argmin(rC)),
                       'E0073_ema_nll_minimum_look': int(np.argmin(e3)), 'E0073_looks_between_ema_nll_minimum_and_end': int(START_LOOK - np.argmin(e3)), 'E0073_looks_between_quoted_seed_order_7_17': E73_DYN_QUOTED['looks_between_ema_nll_min_and_end'][SEEDS.index(s)],
                       'ema_f1_slope_per_10000_updates': {'E0077': {'cutoffs_0.54_0.64': f1slope(fo['looks'], fo['ema'], WIN), 'cutoffs_0.52_0.58': f1slope(fo['looks'], fo['ema_E0058_cut'], WIN)},
                                                          'E0073_recomputed': {'cutoffs_0.54_0.64': f1slope(f3['looks'], f3['ema'], WIN73), 'cutoffs_0.52_0.58': f1slope(f3['looks'], f3['ema_E0058_cut'], WIN73)}},
                       'raw_f1_slope_per_10000_updates': {'E0077': {'cutoffs_0.54_0.64': f1slope(fo['looks'], fo['raw'], WIN), 'cutoffs_0.52_0.58': f1slope(fo['looks'], fo['raw_E0058_cut'], WIN)}, 'E0073_recomputed': {'cutoffs_0.54_0.64': f1slope(f3['looks'], f3['raw'], WIN73), 'cutoffs_0.52_0.58': f1slope(f3['looks'], f3['raw_E0058_cut'], WIN73)}},
                       'free_f1_last_look_E0077_ema': {'cutoffs_0.54_0.64': fo['ema'][-1], 'cutoffs_0.52_0.58': fo['ema_E0058_cut'][-1], 'look': fo['looks'][-1]}}
        step[str(s)] = {}
        for nm, c in (('ema', eC), ('raw', rC)):
            old_i = int(np.argmin(c[:L3])); new_i = L3 + int(np.argmin(c[L3:]))
            step[str(s)][nm] = {'min_over_looks_0_4320': float(c[old_i]), 'min_over_looks_0_4320_look': old_i, 'min_over_looks_4321_to_end': float(c[new_i]), 'min_over_looks_4321_to_end_look': new_i, 'minimum_step_new_minus_old': float(c[new_i] - c[old_i]),
                                'value_at_end_look': float(c[last]), 'value_at_look_4320': float(c[START_LOOK]), 'end_minus_look_4320': float(c[last] - c[START_LOOK]), 'end_look': last}
            c6 = e6 if nm == 'ema' else r6; o6 = int(np.argmin(c6[:L3])); n6 = L3 + int(np.argmin(c6[L3:])); E6 = {'min_over_looks_0_4320': float(c6[o6]), 'min_over_looks_4321_to_end': float(c6[n6]), 'min_over_looks_4321_to_end_look': n6, 'minimum_step_new_minus_old': float(c6[n6] - c6[o6]), 'end_minus_look_4320': float(c6[last76] - c6[START_LOOK]), 'value_at_end_look': float(c6[last76])}
            step[str(s)][nm]['E0076'] = E6; step[str(s)][nm]['E0077_minus_E0076'] = {'minimum_step': step[str(s)][nm]['minimum_step_new_minus_old'] - E6['minimum_step_new_minus_old'], 'end_minus_look_4320': step[str(s)][nm]['end_minus_look_4320'] - E6['end_minus_look_4320'], 'min_over_looks_4321_to_end': step[str(s)][nm]['min_over_looks_4321_to_end'] - E6['min_over_looks_4321_to_end']}
    out['end_of_budget_dynamics'] = dyn; out['nll_step_over_the_segment'] = step
    perm = np.random.default_rng(SPLIT_SEED).permutation(64); desc = {'split_rng_seed': SPLIT_SEED, 'note': 'threshold-only; descriptive; the primary candidate and the raw candidate (E0073\'s selected state on a seed in the declared case). control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    GC = {(s, 'ema'): G[(s, pick('ema', s))] for s in SEEDS}; GC.update({(s, 'raw'): G[(s, pick('raw', s))] for s in SEEDS}); GC.update({(s, 'E0073_ema'): G[(s, 'E0073_ema')] for s in SEEDS}); GC.update({(s, 'E0073_raw'): G[(s, 'E0073_raw')] for s in SEEDS})
    arms4 = ('E0073_raw', 'E0073_ema', 'raw', 'ema')
    for kind, fn in (('split_half_cross_fitted', lambda g: crossfit(g, perm)), ('leave_one_out', lambda g: loo(g))):
        per = {arm: {s: fn(GC[(s, arm)]) for s in SEEDS} for arm in arms4}
        desc[kind] = {'control_recalibrated': {**{f'{arm}_mean_f1': float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in arms4}, 'primary_ema_minus_E0073_ema': paired(per['ema'], per['E0073_ema']), 'raw_minus_E0073_raw': paired(per['raw'], per['E0073_raw']), 'ema_minus_raw': paired(per['ema'], per['raw'])},
                      'control_locked': {'E0073_ema_locked_mean_f1': float(np.mean([c73e[s].mean() for s in SEEDS])), 'E0073_raw_locked_mean_f1': float(np.mean([c73r[s].mean() for s in SEEDS])), 'ema_mean_f1': float(np.mean([per['ema'][s].mean() for s in SEEDS])), 'raw_mean_f1': float(np.mean([per['raw'][s].mean() for s in SEEDS])),
                                         'primary_ema_minus_E0073_ema': paired(per['ema'], c73e), 'raw_minus_E0073_raw': paired(per['raw'], c73r)}}
    out['threshold_diagnostics'] = desc
    dlt = {s: ema[s] - c73e[s] for s in SEEDS}
    if all(not np.any(dlt[s]) for s in SEEDS): fr = {'primary_mean_delta': 0.0, 'note': 'all per-graph deltas are identically zero (both seeds in the declared case): the fragility block is undefined (zero bootstrap SE) and is not computed', 'per_graph_median_delta': 0.0}
    else: fr = AX.fragility(dlt)
    fr['cross_fit_conventions'] = {k: desc[k]['control_recalibrated']['primary_ema_minus_E0073_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}
    fr['cross_fit_conventions_control_locked'] = {k: desc[k]['control_locked']['primary_ema_minus_E0073_ema']['mean'] for k in ('split_half_cross_fitted', 'leave_one_out')}; fr['per_graph_median_delta_of_the_primary'] = prim['per_graph_median_delta']; out['fragility'] = fr
    gname = lambda s: 'E0073_ema' if decl['ema'][s] else 'E0077_ema'; gp = lambda s, nm: np.array(S1[s]['diagnostics'][nm]['prefix']['gap_per_graph'])
    tax = {}
    for nm in S1[7]['diagnostics']:
        tax[nm] = {k: int(sum(S1[s]['diagnostics'][nm]['taxonomy']['counts'][k] for s in SEEDS)) for k in S1[7]['diagnostics'][nm]['taxonomy']['counts']}
        for k in ('missed_cover_links', 'missed_because_blocked', 'missed_because_not_proposed', 'false_proposals_spacelike', 'false_proposals_comparable_non_cover', 'false_proposals_that_blocked_a_true_parent', 'correct_accepted_cover_links', 'correct_rejections_of_non_cover_pairs'):
            tax[nm][k + '_count'] = int(sum(S1[s]['diagnostics'][nm]['taxonomy'][k]['count'] for s in SEEDS))
    out['diagnostics_pooled'] = {'gap_candidate_ema_at_selected_cutoff_minus_E0073': boot(sum(gp(s, gname(s)) - gp(s, 'E0073_ema') for s in SEEDS) / 2), 'gap_E0077_own_segment_ema_at_E0073_cutoff_minus_E0073': boot(sum(gp(s, 'E0077_ema_at_E0073_cutoff') - gp(s, 'E0073_ema') for s in SEEDS) / 2),
                                 'gap_E0077_own_segment_ema_at_own_cutoff_minus_E0073': boot(sum(gp(s, 'E0077_ema') - gp(s, 'E0073_ema') for s in SEEDS) / 2),
                                 'gap_candidate_ema_at_selected_cutoff_minus_E0076_ema': boot(sum(gp(s, gname(s)) - gp(s, 'E0076_ema') for s in SEEDS) / 2), 'gap_E0077_own_segment_ema_at_own_cutoff_minus_E0076_ema': boot(sum(gp(s, 'E0077_ema') - gp(s, 'E0076_ema') for s in SEEDS) / 2), 'gap_E0076_ema_minus_E0073_ema': boot(sum(gp(s, 'E0076_ema') - gp(s, 'E0073_ema') for s in SEEDS) / 2),
                                 'mean_gap': {nm: float(np.mean([S1[s]['diagnostics'][nm]['prefix']['gap_true_prefix_minus_free_mean'] for s in SEEDS])) for nm in S1[7]['diagnostics']}, 'pooled_taxonomy_counts_over_seeds_7_17': tax,
                                 'note': 'E0077_* diagnostics are of this record\'s own earliest segment minimum; for a seed in the declared case the candidate\'s diagnostics are E0073_ema\'s'}
    out['training_subset_nll_at_selected_looks'] = {str(s): S1[s]['training_subset_nll_at_selected_looks'] for s in SEEDS}
    out['end_state_relative_l2_vs_E0073_and_E0076'] = {str(s): S1[s]['end_state_relative_l2_vs_E0073_and_E0076'] for s in SEEDS}
    out['all_checks_passed'] = bool(gates_ok); jdump(base / 'summary.json', out); print('analyse done; primary', json.dumps({k: prim[k] for k in ('mean', 'ci95', 'by_seed')}), 'qualifies', out['qualifies'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=('provenance', 'preflight', 'fit', 'score', 'analyse')); ap.add_argument('--seed', type=int); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--force-own-segment', action='store_true', dest='force_own_segment'); a = ap.parse_args(); assert a.smoke or not a.force_own_segment, '--force-own-segment is smoke-only'
    {'provenance': stage_provenance, 'preflight': stage_preflight, 'fit': stage_fit, 'score': stage_score, 'analyse': stage_analyse}[a.stage](a)
