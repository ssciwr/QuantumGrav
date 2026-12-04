"""E0049: beam decoding (width 4) within free rollout on E0048's frozen raw states. Decoding only, no training.
Builds on E0048/run_experiment.py (sha 4fcb3d23...) for the widened three-pass model construction (19 tensors), checkpoint loading, greedy grid scoring, the bootstrap/cross-fit/leave-one-out helpers; the beam is in beam.py.
Modes (per seed, parallel processes): preflight (storage-free gates: greedy replay, width-1 bitwise gate, determinism, score gate, timing projection), score (beam grids and checks), then one analyse process."""
import argparse, hashlib, json, math, multiprocessing, os, sys, time, importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
RUNNER = "run_experiment.py"
EXPERIMENT_ID = "E0049"
PLAN_SHA = "ae26e39dceb61f9052b7d33eca8cd4e275814bc17fd91918f144e7628abae06d"
E48_RUNNER_SHA = "4fcb3d238e885729ac0cf0d3aef96bc7b933f328c0e2b8d9c3e03653e672d139"
E48_MANIFEST = "15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6"
E48_RAW_CK = {7: "ba0b929bb3e4ddcce091023e0dcb9114c39bf554243b9ab1aa4abee69935c6dd", 17: "bf2633fccdc20ecbbbc2aae5d54390914c5bb5cc42b139445985aab03cef6f1b"}
E48_EMA_CK_PREFIX = {7: "8eb85794", 17: "856e2570"}
E48_RAW_EP = {7: 1370, 17: 1320}
E48_RAW_REF = {7: (.64, .9214946776628494), 17: (.66, .9181928876787424)}
E48_EMA_REF = {7: (.58, .9243926052004099, 1427), 17: (.55, .9206711621955037, 1415)}
B0000_MANIFEST = "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036"
E19_MANIFEST = "0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
CK19 = {7: "a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c", 17: "50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
SEEDS = (7, 17)
ATOMS = 64
PERM_SEED = 20261204
GRID_LIMIT_SECONDS = 3 * 3600
SMOKE = bool(os.environ.get('E0049_SMOKE'))
GRAPHS = 4 if SMOKE else 64
ARMS = ('greedy_raw', 'greedy_ema', 'beam4_raw', 'beam4_ema', 'beam2_raw')
BEAM_ARMS = {'beam4_raw': ('raw', 4), 'beam4_ema': ('ema', 4), 'beam2_raw': ('raw', 2)}
ARCH_ROOT = Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')


def cutoffs(seed):
    return sorted({50, round(E48_RAW_REF[seed][0] * 100), round(E48_EMA_REF[seed][0] * 100)}) if SMOKE else list(range(1, 100))


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())


def wjson(path, obj):
    path = Path(path)
    if SMOKE: obj = {'non_evidential': True, **obj} if isinstance(obj, dict) else {'non_evidential': True, 'rows': obj}
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with path.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())


def suffix_of(label): return label[label.index('-retry'):] if '-retry' in label else ''


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


# ---------------- setup: dev data, verified manifests, model construction (E0048 machinery) ----------------
def setup(a):
    S = SimpleNamespace(a=a)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    out = a.output.resolve(strict=True); root = a.archive_root.resolve(strict=True); S.out = out; S.root = root
    snap = out / 'launch-records' / a.launch_label / 'source-snapshots'
    for f in (RUNNER, 'beam.py'): assert sha(HERE / f) == sha(snap / f), f
    S.runner_sha = sha(HERE / RUNNER); S.beam_sha = sha(HERE / 'beam.py')
    assert sha(HERE / 'plan.md') == PLAN_SHA
    p48 = HERE.parent / 'E0048' / 'run_experiment.py'; assert sha(p48) == E48_RUNNER_SHA
    e48 = load(p48, 'e0048_runner'); S.e48 = e48
    e19 = HERE.parent / 'E0019/run_experiment.py'; assert sha(e19) == '3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    ref = load(e19, 'e0019_reference'); S.ref = ref
    e0004 = ref.load_e0004(); e0003 = e0004.load_e0003(); e0002 = e0003.load_e0002()
    S.digest, S.encode = e0003.digest, e0003.encode
    bases = {}
    def reg(base, manifest, expected, eid):
        assert S.digest(manifest) == expected; m = read(manifest); assert m['experiment_id'] == eid; bases[base] = {x['path']: x for x in m['artifacts']}; return m
    def verify(path):
        path = Path(path)
        for base, files in bases.items():
            if path.is_relative_to(base):
                item = files[str(path.relative_to(base))]; assert path.stat().st_size == item['size_bytes'] and S.digest(path) == item['sha256'], path; return item['sha256']
        raise AssertionError(('no manifest covers', path))
    S.verify = verify
    S.r48 = root / 'E0048/attempt-01'; S.m48 = reg(S.r48, S.r48 / 'artifact-manifest.json', E48_MANIFEST, 'E0048')
    S.r19 = root / 'E0019/attempt-01'; reg(S.r19, S.r19 / 'artifact-manifest.json', E19_MANIFEST, 'E0019')
    b = root / 'B0000/attempt-01'; reg(b, b / 'artifact-manifest.json', B0000_MANIFEST, 'B0000')
    S.results = b / 'results'; cohort = read(S.results / 'cohort.json'); verify(S.results / 'cohort.json'); prov = read(S.results / 'manifest.json'); verify(S.results / 'manifest.json'); S.cohort = cohort
    hist = a.main_checkout / 'analysis/atom_tables/autoencoder'; sys.path.insert(0, str(hist))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer, cache_likelihood, collate, link_nll
    from train import AtomAutoencoder, get_loader, initialize, prepare
    import yaml
    import QuantumGrav.models.autoregressive_decoder as decoder
    S.metrics, S.pack, S.rollout, S.cache_likelihood, S.collate, S.link_nll = metrics, pack, rollout, cache_likelihood, collate, link_nll
    S.AtomAutoencoder, S.get_loader, S.initialize, S.yaml = AtomAutoencoder, get_loader, initialize, yaml
    baseline = e0003.load_baseline(); S.baseline = baseline
    assert baseline.SPLIT_SHA == '6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5'
    assert sha(AUDIT / 'experiments/autoencoder-program/baseline/run.py') == '441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    assert S.digest(Path(decoder.__file__)) == baseline.DECODER_SHA == '6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.module_digests(a.main_checkout, Path('analysis')) == prov['historical_source_sha256']
    folds, co = baseline.read_pilot(AUDIT / 'experiments/minkowski64-pilot'); assert co == cohort   # train and validation payloads only; the test fold is never read
    raw_dev_cover = folds['validation']; assert len(raw_dev_cover) == 64
    fp_dv = [e48.fingerprint(e) for e in e48.edge_lists(raw_dev_cover)]; assert fp_dv == [r['ordered_cover_sha256'] for r in cohort['validation']]
    S.dev = prepare(raw_dev_cover); S.target_full = S.dev[-2]
    torch.use_deterministic_algorithms(True)
    S.candidate_type = e0004.birth_gap_scorer(NonlinearScorer)
    n = GRAPHS; S.n = n; S.target = S.target_full[:n]
    S.donor = torch.arange(n).roll(1); S.altered = S.target[S.donor]; assert not torch.equal(S.target, S.altered)
    return S


def seed_ctx(S, seed):
    e48 = S.e48; encode = S.encode; dev = S.dev
    C = SimpleNamespace(seed=seed)
    config = S.results / str(seed) / 'decoder.yaml'; S.verify(config); parsed = S.yaml.load(config.read_text(), Loader=S.get_loader())['decoder']
    torch.manual_seed(seed); base, latent, _ = S.initialize(parsed, seed, S.baseline.ATOMS)
    def create(): return S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(S.candidate_type(S.AtomAutoencoder(base, latent, 48, birth_only=False))))
    def createW(): return e48.install_third_neighbor_residual(S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(e48.install_wide(S.candidate_type(S.AtomAutoencoder(base, latent, 48, birth_only=False)), seed))))
    reference = create(); ck19 = torch.load(S.r19 / f'{seed}/candidate/checkpoint.pt', weights_only=True, map_location='cpu'); assert S.verify(S.r19 / f'{seed}/candidate/checkpoint.pt') == CK19[seed]
    reference.load_state_dict(ck19['model'], strict=True); reference.eval()
    devbatch = S.collate(S.cache_likelihood(reference, dev, encode(reference, dev), 32), list(range(64)))
    def validation(model): return S.link_nll(model, (encode(model, dev), *devbatch[1:]))
    def original_vec(model): return model.nll(model.residual(encode(model, dev)), S.target_full, dev[-1])
    C.validation, C.original_vec = validation, original_vec
    C.models = {}; C.ck = {}; C.ck_sha = {}; C.epoch = {}
    for arm in ('raw', 'ema'):
        path = S.r48 / f'{seed}/{arm}/checkpoint.pt'; digest = S.verify(path)
        if arm == 'raw': assert digest == E48_RAW_CK[seed]
        else: assert digest.startswith(E48_EMA_CK_PREFIX[seed])
        ck = torch.load(path, weights_only=True, map_location='cpu'); m = createW(); m.load_state_dict({k: v.clone() for k, v in ck['model'].items()}, strict=True); m.eval()
        assert len([n_ for n_, _ in m.named_parameters()]) >= 19
        C.models[arm] = m; C.ck[arm] = ck; C.ck_sha[arm] = digest; C.epoch[arm] = ck['epoch']
    assert C.epoch['raw'] == E48_RAW_EP[seed] and C.epoch['ema'] == E48_EMA_REF[seed][2]
    C.residual = {}
    for arm, m in C.models.items():
        with torch.no_grad(): C.residual[arm] = m.residual(encode(m, dev))
    C.arch = {arm: np.load(S.r48 / f'{seed}/{arm}/grid_f1_per_graph_99_thresholds.npy') for arm in ('raw', 'ema')}
    for arm in ('raw', 'ema'): S.verify(S.r48 / f'{seed}/{arm}/grid_f1_per_graph_99_thresholds.npy')
    S.verify(S.r48 / f'{seed}/per_graph.json'); C.arch_rows = read(S.r48 / f'{seed}/per_graph.json')
    assert [r['sample_id'] for r in C.arch_rows] == [r['sample_id'] for r in S.cohort['validation']]
    return C


# ---------------- process pool over cutoffs ----------------
_P = {}
def _run(pc):
    torch.set_num_threads(1)
    with torch.no_grad(): return _P['fn'](pc)
def pool_map(fn, pcs, workers):
    _P['fn'] = fn
    with multiprocessing.get_context('fork').Pool(workers) as p: return p.map(_run, pcs, chunksize=1)


def greedy_f1(S, model, res, pc):
    pred = S.rollout(model, res[:S.n], pc / 100)
    return pc, S.metrics(pred.unsqueeze(1), S.target)['f1'][:, 0].double().numpy()


def beam_f1(S, model, res, pc, W):
    r = beam_rollout(model, res[:S.n], pc / 100, W)
    f1 = S.metrics(r['generated'].unsqueeze(1), S.target)['f1'][:, 0].double().numpy()
    return {'pc': pc, 'f1': f1, 'survivors_mean': r['survivors'].double().mean(1).numpy(), 'departure_fraction': (r['departures'].double() / (ATOMS - 1)).numpy()}


def grid_equal_archived(G, arch, pcs):
    A = arch[[p - 1 for p in pcs], :G.shape[1]]
    return bool(np.array_equal(G, A)) if not SMOKE else bool(np.abs(G - A).max() <= 1e-6), float(np.abs(G - A).max())


def score_gate(S, model, res, pc, W):
    r = beam_rollout(model, res[:S.n], pc / 100, W)
    replay, ok = replay_path_score(model, res[:S.n], r['generated'], r['proposed'], pc / 100)
    d = (replay - r['score']).abs().max().item()
    return {'cutoff': pc / 100, 'width': W, 'graphs': S.n, 'max_abs_diff_beam_score_vs_replayed_step_sum': d, 'columns_reproduced_by_accept_and_block': bool(ok.all()), 'passed': bool(d <= 1e-4 and ok.all()), 'tolerance': 1e-4, 'scores': r['score'].tolist(), 'replayed': replay.tolist()}


# ---------------- preflight ----------------
def preflight(S, a, own):
    seed = a.seed; pdir = S.out / ('preflight' + own) / str(seed); pdir.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter(); C = seed_ctx(S, seed); gates = {'seed': seed, 'load_seconds': time.perf_counter() - t0}
    pcs = cutoffs(seed); raw_pc = round(E48_RAW_REF[seed][0] * 100); ema_pc = round(E48_EMA_REF[seed][0] * 100)
    gates['checkpoint_sha256'] = C.ck_sha; gates['checkpoint_epochs'] = C.epoch
    # greedy callback equivalence on the selected states
    cb = {}
    for arm in ('raw', 'ema'):
        m = C.models[arm]; v = C.validation(m); o = C.original_vec(m); torch.testing.assert_close(v, o, rtol=1.3e-6, atol=1e-5)
        cb[arm] = {'vector_max_abs_error': (v - o).abs().max().item(), 'callback_mean': v.mean().item(), 'saved_checkpoint_scalar': C.ck[arm]['validation_nll'], 'passed': True}
        torch.testing.assert_close(v.mean(), torch.tensor(C.ck[arm]['validation_nll']), rtol=1.3e-6, atol=1e-5)
    gates['greedy_callback_equivalence'] = cb
    # timing projection first: one W=4 decode of 64 graphs at the locked raw cutoff
    timing = {}
    for W in (1, 2, 4):
        t = time.perf_counter(); beam_f1(S, C.models['raw'], C.residual['raw'], raw_pc, W); timing[f'beam_width_{W}_one_cutoff_seconds'] = time.perf_counter() - t
    t = time.perf_counter(); greedy_f1(S, C.models['raw'], C.residual['raw'], raw_pc); timing['greedy_one_cutoff_seconds'] = time.perf_counter() - t
    w = a.pool_workers; proj4 = 99 * timing['beam_width_4_one_cutoff_seconds'] / w; proj2 = 99 * timing['beam_width_2_one_cutoff_seconds'] / w
    timing['pool_workers'] = w; timing['projected_W4_grid_seconds_per_arm_per_seed'] = proj4; timing['projected_score_stage_seconds_per_seed'] = 2 * proj4 + proj2
    timing['projected_W4_grids_exceed_3h'] = bool(2 * proj4 > GRID_LIMIT_SECONDS) and not SMOKE
    gates['timing'] = timing; wjson(pdir / 'timing.json', timing)
    if timing['projected_W4_grids_exceed_3h']:
        wjson(pdir / 'gates.json', gates); raise SystemExit('W=4 GRID PROJECTS PAST 3 HOURS ' + json.dumps(timing))
    # greedy replay at locked cutoffs and archived grids
    rep = {}
    for arm, (pc, f) in (('raw', (raw_pc, E48_RAW_REF[seed][1])), ('ema', (ema_pc, E48_EMA_REF[seed][1]))):
        _, f1 = greedy_f1(S, C.models[arm], C.residual[arm], pc); mean = float(f1.mean()); rep[arm] = {'cutoff': pc / 100, 'f1': mean, 'locked_f1': f, 'abs_error': abs(mean - f), 'passed': bool(abs(mean - f) <= 1e-6) if not SMOKE else True}
        rows = np.array([r[arm]['matched']['f1'] for r in C.arch_rows])[:S.n]; rep[arm]['per_graph_max_abs_diff_vs_archived_rows'] = float(np.abs(f1 - rows).max()); rep[arm]['passed'] &= bool(np.abs(f1 - rows).max() <= 1e-6)
    t = time.perf_counter(); res_raw = pool_map(lambda pc: greedy_f1(S, C.models['raw'], C.residual['raw'], pc), pcs, w); res_ema = pool_map(lambda pc: greedy_f1(S, C.models['ema'], C.residual['ema'], pc), pcs, w)
    for arm, rows_ in (('raw', res_raw), ('ema', res_ema)):
        G = np.stack([r[1] for r in sorted(rows_)]); eq, diff = grid_equal_archived(G, C.arch[arm], pcs); rep[arm]['grid_equals_archived_99_thresholds'] = eq; rep[arm]['grid_max_abs_diff'] = diff; rep[arm]['passed'] &= eq
    rep['grid_seconds'] = time.perf_counter() - t; gates['greedy_replay'] = rep
    # width-1 bitwise gate over every cutoff, raw (required) and ema (extra)
    t = time.perf_counter(); w1 = {}
    for arm in ('raw', 'ema'):
        m, res = C.models[arm], C.residual[arm]
        def job(pc, m=m, res=res):
            g = S.rollout(m, res[:S.n], pc / 100); b = beam_rollout(m, res[:S.n], pc / 100, 1)
            return {'pc': pc, 'bitwise_equal': bool(torch.equal(g, b['generated'])), 'graphs_equal': int((g == b['generated']).flatten(1).all(1).sum()), 'departures': int(b['departures'].sum())}
        rows_ = pool_map(job, pcs, w)
        w1[arm] = {'cutoffs': len(rows_), 'all_bitwise_equal': all(r['bitwise_equal'] for r in rows_), 'graphs_per_cutoff': S.n, 'failures': [r for r in rows_ if not r['bitwise_equal']], 'passed': all(r['bitwise_equal'] for r in rows_) and len(rows_) == len(pcs)}
    w1['seconds'] = time.perf_counter() - t; gates['width_1_bitwise_gate'] = w1
    # determinism gate: two W=4 runs at one cutoff
    det = {}
    for arm, pc in (('raw', raw_pc), ('ema', ema_pc)):
        r1 = beam_rollout(C.models[arm], C.residual[arm][:S.n], pc / 100, 4); r2 = beam_rollout(C.models[arm], C.residual[arm][:S.n], pc / 100, 4)
        det[arm] = {'cutoff': pc / 100, 'passed': all(torch.equal(r1[k], r2[k]) for k in r1)}
    gates['determinism_gate'] = det
    # score consistency gate
    sg = {}
    for arm, pc in (('raw', raw_pc), ('ema', ema_pc)):
        for W in (4, 2): sg[f'{arm}_W{W}'] = score_gate(S, C.models[arm], C.residual[arm], pc, W)
    gates['score_gate'] = sg
    gates['all_passed'] = bool(all(v['passed'] for v in rep.values() if isinstance(v, dict)) and w1['raw']['passed'] and w1['ema']['passed'] and all(v['passed'] for v in det.values()) and all(v['passed'] for v in sg.values()))
    gates['seconds'] = time.perf_counter() - t0
    wjson(pdir / 'gates.json', gates); print('preflight seed', seed, 'all_passed', gates['all_passed'], round(gates['seconds'], 1), flush=True)
    if not gates['all_passed']: raise SystemExit('PREFLIGHT GATE FAILED ' + json.dumps({k: v for k, v in gates.items() if k != 'score_gate'}, default=str)[:4000])


# ---------------- score ----------------
def per_graph_metrics(S, pred):
    m = S.metrics(pred.unsqueeze(1), S.target); return m


def score(S, a, own):
    seed = a.seed; sdir = S.out / ('score' + own) / str(seed); sdir.mkdir(parents=True, exist_ok=False)
    pre = S.out / ('preflight' + a.pre_suffix) / str(seed) / 'gates.json'; assert json.loads(pre.read_text())['all_passed'] is True
    t0 = time.perf_counter(); C = seed_ctx(S, seed); w = a.pool_workers; pcs = cutoffs(seed); dev_target = S.target; baseline = S.baseline
    info = {'seed': seed, 'arms': {}}; rows = [{'sample_id': r['sample_id'], 'donor_id': S.cohort['validation'][(i - 1) % 64]['sample_id']} for i, r in enumerate(S.cohort['validation'])][:S.n]
    stats = {}
    # greedy arms: locked cutoffs, archived grids
    for arm, key, ref in (('greedy_raw', 'raw', E48_RAW_REF[seed]), ('greedy_ema', 'ema', E48_EMA_REF[seed])):
        m, res = C.models[key], C.residual[key]; pc = round(ref[0] * 100)
        with torch.no_grad(): pred = S.rollout(m, res[:S.n], ref[0])
        met = S.metrics(pred.unsqueeze(1), dev_target); valid = baseline.valid_cover(pred); assert valid.all()
        regenerated = S.rollout(m, res[:S.n], ref[0]); m_alt = S.metrics(pred.unsqueeze(1), S.altered)
        f1 = met['f1'][:, 0].double().numpy(); arch_row = C.arch[key][pc - 1][:S.n]
        ok = bool(np.abs(f1 - arch_row).max() <= 1e-6) and (SMOKE or abs(float(f1.mean()) - ref[1]) <= 1e-6)
        sub = bool(torch.equal(pred, regenerated)) and not torch.equal(met['f1'], m_alt['f1'])
        v = C.validation(m); o = C.original_vec(m); torch.testing.assert_close(v, o, rtol=1.3e-6, atol=1e-5); torch.testing.assert_close(v.mean(), torch.tensor(C.ck[key]['validation_nll']), rtol=1.3e-6, atol=1e-5)
        info['arms'][arm] = {'checkpoint_epoch': C.epoch[key], 'cutoff': ref[0], 'validation_free_f1': float(f1.mean()), 'locked_f1': ref[1], 'replay_matches_archive': ok, 'target_substitution_changes_f1_and_cover_unchanged': sub, 'valid_ordered_covers': int(valid.sum()), 'callback_equivalence_vector_max_abs_error': (v - o).abs().max().item(), 'callback_mean': v.mean().item(), 'saved_checkpoint_scalar': C.ck[key]['validation_nll']}
        stats[arm] = {'f1': f1, 'pred': pred, 'met': met, 'valid': valid}
        torch.save(pred, sdir / f'{arm}_cover.pt')
    # beam arms
    for arm, (key, W) in BEAM_ARMS.items():
        m, res = C.models[key], C.residual[key]; t = time.perf_counter()
        outs = sorted(pool_map(lambda pc, m=m, res=res, W=W: beam_f1(S, m, res, pc, W), pcs, w), key=lambda r: r['pc'])
        gsec = time.perf_counter() - t; Gm = np.stack([o['f1'] for o in outs]); np.save(sdir / f'grid_f1_per_graph_{arm}.npy', Gm)
        kg = int(np.argmax(Gm.mean(axis=1))); pc = pcs[kg]; cut = pc / 100   # lowest cutoff among exact ties (np.argmax returns the first maximum)
        tm = Gm.mean(axis=1); tied = [pcs[i] / 100 for i in range(len(pcs)) if tm[i] == tm[kg]]
        t = time.perf_counter(); r1 = beam_rollout(m, res[:S.n], cut, W); r2 = beam_rollout(m, res[:S.n], cut, W); dsec = time.perf_counter() - t
        pred = r1['generated']; det = all(torch.equal(r1[k], r2[k]) for k in r1)
        met = S.metrics(pred.unsqueeze(1), dev_target); valid = baseline.valid_cover(pred); m_alt = S.metrics(pred.unsqueeze(1), S.altered)
        f1 = met['f1'][:, 0].double().numpy(); assert np.array_equal(f1, Gm[kg])
        replay, okc = replay_path_score(m, res[:S.n], pred, r1['proposed'], cut); sgap = (replay - r1['score']).abs().max().item()
        d = {'checkpoint_epoch': C.epoch[key], 'width': W, 'state': key, 'cutoff': cut, 'validation_free_f1': float(f1.mean()), 'tied_cutoffs_at_max': tied, 'grid_seconds': gsec, 'decode_twice_seconds': dsec,
             'determinism_two_runs_identical': det, 'valid_ordered_covers': int(valid.sum()), 'all_valid': bool(valid.all()), 'target_substitution_changes_f1': bool(not torch.equal(met['f1'], m_alt['f1'])), 'altered_target_f1': S.pack(m_alt)['f1'],
             'score_gate_max_abs_diff': sgap, 'score_gate_columns_reproduced': bool(okc.all()), 'mean_survivors_per_step': float(r1['survivors'].double().mean()), 'departure_fraction_mean': float((r1['departures'].double() / (ATOMS - 1)).mean()),
             'grid_survivors_mean_over_cutoffs': float(np.mean([o['survivors_mean'].mean() for o in outs])), 'grid_departure_mean_over_cutoffs': float(np.mean([o['departure_fraction'].mean() for o in outs]))}
        if arm == 'beam4_raw':
            with torch.no_grad(): codes_full = S.encode(m, S.dev)
            sh_res = m.residual(codes_full[:S.n][S.donor])   # cyclic shuffle: donor residuals, decoder weights and target unchanged
            rs = beam_rollout(m, sh_res, cut, W); ms = S.metrics(rs['generated'].unsqueeze(1), dev_target); fs = ms['f1'][:, 0].double().numpy(); vs = baseline.valid_cover(rs['generated'])
            d['shuffled'] = {'cyclic_donor_offset': 1, 'validation_free_f1': float(fs.mean()), 'matched_minus_shuffled': float(f1.mean() - fs.mean()), 'valid_ordered_covers': int(vs.sum()), 'all_valid': bool(vs.all())}
            stats['shuffled'] = {'f1': fs, 'met': ms}; torch.save(rs['generated'], sdir / 'beam4_raw_shuffled_cover.pt')
        info['arms'][arm] = d; stats[arm] = {'f1': f1, 'pred': pred, 'met': met, 'valid': valid, 'survivors': r1['survivors'], 'departures': r1['departures'], 'grid_survivors': np.stack([o['survivors_mean'] for o in outs]), 'grid_departure': np.stack([o['departure_fraction'] for o in outs])}
        torch.save(pred, sdir / f'{arm}_cover.pt')
        print('seed', seed, arm, 'cutoff', cut, 'f1', round(float(f1.mean()), 6), 'grid seconds', round(gsec, 1), flush=True)
    tgt_counts = dev_target.sum((-1, -2)).tolist()
    for i, row in enumerate(rows):
        row['target_link_count'] = tgt_counts[i]
        for arm in ARMS:
            st = stats[arm]; row[arm] = {**{k: v[i, 0].item() for k, v in st['met'].items()}, 'predicted_link_count': int(st['pred'][i].sum()), 'valid_ordered_cover': bool(st['valid'][i])}
            if arm in BEAM_ARMS: row[arm]['departure_fraction'] = float(st['departures'][i]) / (ATOMS - 1); row[arm]['mean_survivors_per_step'] = float(st['survivors'][i].double().mean())
        row['beam4_raw_shuffled'] = {k: v[i, 0].item() for k, v in stats['shuffled']['met'].items()}
    wjson(sdir / 'per_graph.json', rows)
    info['score_seconds'] = time.perf_counter() - t0; info['launch_label'] = a.launch_label; wjson(sdir / 'arms.json', info)
    print('score done seed', seed, round(info['score_seconds'], 1), flush=True)


# ---------------- analyse ----------------
def analyse(S, a, own):
    e48 = S.e48; baseline = S.baseline; out = S.out; T0 = a.start_epoch or time.time()
    summary_path = out / ('summary' + own + '.json'); assert not summary_path.exists()
    n = S.n; perm = np.random.default_rng(PERM_SEED).permutation(n)
    per = {}; arms = {}; grids = {}; pre = {}
    for seed in SEEDS:
        sd = out / ('score' + a.score_suffix) / str(seed); per[seed] = read(sd / 'per_graph.json'); arms[seed] = read(sd / 'arms.json')
        if SMOKE: per[seed] = per[seed]['rows']
        pre[seed] = read(out / ('preflight' + a.pre_suffix) / str(seed) / 'gates.json')
        grids[seed] = {arm: np.load(sd / f'grid_f1_per_graph_{arm}.npy') for arm in BEAM_ARMS}
        C_arch = {k: np.load(S.r48 / f'{seed}/{k}/grid_f1_per_graph_99_thresholds.npy') for k in ('raw', 'ema')}
        S.verify(S.r48 / f'{seed}/raw/grid_f1_per_graph_99_thresholds.npy'); S.verify(S.r48 / f'{seed}/ema/grid_f1_per_graph_99_thresholds.npy')
        rows_ = [pc - 1 for pc in cutoffs(seed)]; grids[seed]['greedy_raw'] = C_arch['raw'][rows_, :n]; grids[seed]['greedy_ema'] = C_arch['ema'][rows_, :n]
    F = {seed: {arm: np.array([r[arm]['f1'] for r in per[seed]]) for arm in ARMS} for seed in SEEDS}
    for seed in SEEDS: F[seed]['shuffled'] = np.array([r['beam4_raw_shuffled']['f1'] for r in per[seed]])
    def contrast(x, y): return baseline.bootstrap([F[s][x] - F[s][y] for s in SEEDS])
    summary = {'experiment_id': EXPERIMENT_ID, 'launch_label': a.launch_label, 'preflight_suffix': a.pre_suffix, 'score_suffix': a.score_suffix, 'plan_sha256': PLAN_SHA, 'runner_sha256': S.runner_sha, 'beam_sha256': S.beam_sha, 'E0048_runner_sha256': E48_RUNNER_SHA, 'E0048_manifest_sha256': E48_MANIFEST, 'E0048_raw_checkpoint_sha256': E48_RAW_CK, 'B0000_manifest_sha256': B0000_MANIFEST, 'E0019_manifest_sha256': E19_MANIFEST}
    sel = {}
    for seed in SEEDS:
        sel[str(seed)] = {arm: {'cutoff': arms[seed]['arms'][arm]['cutoff'], 'validation_free_f1': arms[seed]['arms'][arm]['validation_free_f1'], 'checkpoint_epoch': arms[seed]['arms'][arm]['checkpoint_epoch']} for arm in ARMS}
    summary['selection_table'] = sel
    summary['primary_beam4_raw_minus_greedy_raw'] = contrast('beam4_raw', 'greedy_raw'); q = summary['primary_beam4_raw_minus_greedy_raw']
    summary['secondary'] = {'beam4_ema_minus_greedy_raw': contrast('beam4_ema', 'greedy_raw'), 'beam4_ema_minus_greedy_ema': contrast('beam4_ema', 'greedy_ema'), 'beam2_raw_minus_greedy_raw': contrast('beam2_raw', 'greedy_raw'), 'beam4_raw_matched_minus_shuffled': contrast('beam4_raw', 'shuffled'), 'beam4_raw_minus_beam2_raw_descriptive': contrast('beam4_raw', 'beam2_raw'), 'greedy_ema_minus_greedy_raw_descriptive': contrast('greedy_ema', 'greedy_raw')}
    desc = {'split_rng_seed': PERM_SEED, 'note': 'threshold-only; descriptive, never a decision input; from the 99-threshold per-graph grids of the fixed states'}
    def crossfit(G):
        A, B = perm[:n // 2], perm[n // 2:]; ia = int(np.argmax(G[:, A].mean(axis=1))); ib = int(np.argmax(G[:, B].mean(axis=1))); cf = np.empty(n); cf[B] = G[ia, B]; cf[A] = G[ib, A]; return cf
    def loo(G):
        o = np.empty(n)
        for i in range(n): keep = np.arange(n) != i; o[i] = G[int(np.argmax(G[:, keep].mean(axis=1))), i]
        return o
    if n == 64:   # the generic helpers above equal E0048's on the full cohort
        g_ = grids[SEEDS[0]]['beam4_raw']; assert np.array_equal(crossfit(g_), e48.crossfit(g_, perm)[0]) and np.array_equal(loo(g_), e48.loo(g_)[0])
    for kind, fn in (('cross_fitted', crossfit), ('leave_one_out', loo)):
        pg = {arm: {s: fn(grids[s][arm]) for s in SEEDS} for arm in ARMS}
        desc[kind] = {**{f'{arm}_mean_f1': float(np.mean([pg[arm][s].mean() for s in SEEDS])) for arm in ARMS},
                      'primary_beam4_raw_minus_greedy_raw': baseline.bootstrap([pg['beam4_raw'][s] - pg['greedy_raw'][s] for s in SEEDS]),
                      'beam4_ema_minus_greedy_raw': baseline.bootstrap([pg['beam4_ema'][s] - pg['greedy_raw'][s] for s in SEEDS]),
                      'beam4_ema_minus_greedy_ema': baseline.bootstrap([pg['beam4_ema'][s] - pg['greedy_ema'][s] for s in SEEDS]),
                      'beam2_raw_minus_greedy_raw': baseline.bootstrap([pg['beam2_raw'][s] - pg['greedy_raw'][s] for s in SEEDS])}
    summary['descriptive_selection_corrected'] = desc
    summary['departure_and_hypotheses'] = {str(s): {arm: {'mean_departure_fraction_at_selected_cutoff': float(np.mean([r[arm]['departure_fraction'] for r in per[s]])), 'mean_distinct_surviving_hypotheses_per_step_at_selected_cutoff': float(np.mean([r[arm]['mean_survivors_per_step'] for r in per[s]])),
                                                       'grid_mean_departure_fraction_over_cutoffs': arms[s]['arms'][arm]['grid_departure_mean_over_cutoffs'], 'grid_mean_surviving_hypotheses_over_cutoffs': arms[s]['arms'][arm]['grid_survivors_mean_over_cutoffs']} for arm in BEAM_ARMS} for s in SEEDS}
    summary['link_counts'] = {str(s): {'mean_target_links': float(np.mean([r['target_link_count'] for r in per[s]])), **{arm: float(np.mean([r[arm]['predicted_link_count'] for r in per[s]])) for arm in ARMS}} for s in SEEDS}
    for s in SEEDS:
        for arm in ARMS: summary['link_counts'][str(s)][arm + '_mean_abs_count_error'] = float(np.mean([abs(r[arm]['predicted_link_count'] - r['target_link_count']) for r in per[s]]))
    summary['mean_precision_recall'] = {str(s): {arm: {k: float(np.mean([r[arm][k] for r in per[s]])) for k in ('precision', 'recall', 'f1', 'exact')} for arm in ARMS} for s in SEEDS}
    checks = {}
    for s in SEEDS:
        ar = arms[s]['arms']
        checks[f'{s}_preflight_all_passed'] = bool(pre[s]['all_passed'])
        checks[f'{s}_greedy_replay_and_substitution'] = all(ar[a_]['replay_matches_archive'] and ar[a_]['target_substitution_changes_f1_and_cover_unchanged'] and ar[a_]['valid_ordered_covers'] == n for a_ in ('greedy_raw', 'greedy_ema'))
        checks[f'{s}_beam_valid_deterministic_substituted_score'] = all(ar[a_]['all_valid'] and ar[a_]['determinism_two_runs_identical'] and ar[a_]['target_substitution_changes_f1'] and ar[a_]['score_gate_columns_reproduced'] and ar[a_]['score_gate_max_abs_diff'] <= 1e-4 for a_ in BEAM_ARMS)
        checks[f'{s}_shuffle_valid'] = bool(ar['beam4_raw']['shuffled']['all_valid'])
    summary['checks'] = checks; summary['all_checks_passed'] = bool(all(checks.values()))
    summary['qualifies'] = bool(summary['all_checks_passed'] and q['mean_delta'] >= .005 and min(q['seed_deltas'].values()) > 0 and q['interval_95'][0] > 0)
    summary['total_seconds'] = time.time() - T0
    wjson(summary_path, summary); print('analyse done', round(summary['total_seconds'], 1), 'primary', q['mean_delta'], q['interval_95'], flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', required=True, choices=('preflight', 'score', 'analyse')); ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--main-checkout', required=True, type=Path); ap.add_argument('--archive-root', required=True, type=Path); ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--start-epoch', type=float, default=None); ap.add_argument('--pool-workers', type=int, default=4); ap.add_argument('--launch-label', required=True)
    ap.add_argument('--pre-suffix', default=''); ap.add_argument('--score-suffix', default=''); a = ap.parse_args()
    S = setup(a); own = suffix_of(a.launch_label)
    if a.mode != 'analyse': assert a.seed in SEEDS
    {'preflight': preflight, 'score': score, 'analyse': analyse}[a.mode](S, a, own)


from beam import beam_rollout, replay_path_score   # noqa: E402  (beam.py sits beside this runner)
if __name__ == '__main__': main()
