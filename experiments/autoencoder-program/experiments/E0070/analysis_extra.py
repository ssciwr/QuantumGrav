"""E0070 standing additions for a primary within 1 SE of the 0.005 margin (descriptive, never a decision input): jackknife minimum, leave-k-out (k = 1, 2, 3, 5), per-seed intervals, and the median-unbiased conditional estimate. Reads only the sealed scoring outputs (per_graph.json, summary.json) of an attempt directory; writes analysis-extra.json there. Usage: analysis_extra.py ATTEMPT_DIR [SUMMARY_FILENAME]."""
import json, math, pathlib, sys
import numpy as np

MARGIN = 0.005; RESAMPLES = 10000; BOOT_SEED = 20261202

def phi(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def median_unbiased_conditional(dhat, se, margin=MARGIN):
    """Normal approximation D ~ N(mu, se^2), selection rule D >= margin. Solve P_mu(D <= dhat | D >= margin) = 0.5 for mu by bisection (the conditional distribution is stochastically increasing in mu)."""
    def cdf(mu):
        a = phi((margin - mu) / se); b = phi((dhat - mu) / se)
        return (b - a) / (1 - a) if (1 - a) > 0 else 1.0
    lo, hi = dhat - 12 * se, dhat + 12 * se
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) > 0.5: lo = mid
        else: hi = mid
    return (lo + hi) / 2

def main():
    root = pathlib.Path(sys.argv[1]).resolve(strict=True); name = sys.argv[2] if len(sys.argv) > 2 else 'summary.json'
    summary = json.loads((root / name).read_text()); seeds = (7, 17)
    d = {}
    for s in seeds:
        rows = json.loads((root / str(s) / 'per_graph.json').read_text())
        if isinstance(rows, dict): rows = rows['rows']   # smoke-test files carry a non_evidential wrapper
        d[s] = np.array([r['ema']['matched']['f1'] - r['E0066_ema']['matched']['f1'] for r in rows])
    per_graph = (d[7] + d[17]) / 2   # graph-paired seed mean, 64 units
    mean = float(per_graph.mean()); rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, 64, size=(RESAMPLES, 64)); boots = per_graph[idx].mean(axis=1); se = float(boots.std(ddof=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out = {'primary_mean_delta': mean, 'summary_mean_delta': summary['paired']['primary_ema_minus_E0066_ema']['mean_delta'], 'bootstrap_se': se, 'bootstrap_interval_95_own_implementation': [float(lo), float(hi)], 'summary_interval_95': summary['paired']['primary_ema_minus_E0066_ema']['interval_95'], 'margin': MARGIN, 'distance_from_margin_in_se': (mean - MARGIN) / se, 'within_1_se_of_margin': bool(abs(mean - MARGIN) <= se), 'bootstrap': {'seed': BOOT_SEED, 'resamples': RESAMPLES, 'units': 64, 'note': 'own implementation (resample the 64 graphs, graph-paired mean of the two seed deltas); the sealed summary uses the baseline bootstrap, so interval and SE may differ slightly'}}
    order = np.sort(per_graph)[::-1]
    out['jackknife_leave_one_out_means'] = {'min': float(min((per_graph.sum() - x) / 63 for x in per_graph)), 'max': float(max((per_graph.sum() - x) / 63 for x in per_graph))}
    out['leave_k_out_most_favourable_removed'] = {str(k): float(order[k:].mean()) for k in (1, 2, 3, 5)}
    out['leave_k_out_least_favourable_removed'] = {str(k): float(np.sort(per_graph)[k:].mean()) for k in (1, 2, 3, 5)}
    out['per_seed'] = {}
    for s in seeds:
        b = d[s][rng.integers(0, 64, size=(RESAMPLES, 64))].mean(axis=1); l, h = np.percentile(b, [2.5, 97.5])
        out['per_seed'][str(s)] = {'mean_delta': float(d[s].mean()), 'interval_95': [float(l), float(h)], 'bootstrap_se': float(b.std(ddof=1)), 'graphs_favouring_candidate': int((d[s] > 0).sum()), 'graphs_favouring_control': int((d[s] < 0).sum()), 'graphs_tied': int((d[s] == 0).sum())}
    out['graphs_favouring_candidate_graph_paired_mean'] = int((per_graph > 0).sum())
    cont = {}
    for nm, (x, y) in {'raw_minus_E0066_raw': ('raw', 'E0066_raw'), 'ema_minus_raw': ('ema', 'raw')}.items():
        per = {}
        for s_ in seeds:
            rows_ = json.loads((root / str(s_) / 'per_graph.json').read_text()); rows_ = rows_['rows'] if isinstance(rows_, dict) else rows_
            dd = np.array([r[x]['matched']['f1'] - r[y]['matched']['f1'] for r in rows_]); per[s_] = dd
        pg = (per[7] + per[17]) / 2
        cont[nm] = {'graph_paired_mean': float(pg.mean()), 'graphs_favouring_first_graph_paired': int((pg > 0).sum()), 'per_seed_graphs_favouring_first': {str(s_): int((per[s_] > 0).sum()) for s_ in seeds}, 'per_seed_graphs_favouring_second': {str(s_): int((per[s_] < 0).sum()) for s_ in seeds}}
    out['other_contrasts_graphs_favouring'] = cont
    out['cross_fit_conventions_from_summary'] = summary['descriptive_selection_corrected']
    out['median_unbiased_conditional_estimate'] = {'value': float(median_unbiased_conditional(mean, se)) if mean >= MARGIN else None, 'applies_only_if_primary_at_least_margin': True, 'method': 'normal approximation with the bootstrap SE; mu solving P_mu(D <= observed | D >= 0.005) = 0.5'}
    out['median_unbiased_conditional_estimate_if_selected_at_margin_regardless'] = float(median_unbiased_conditional(mean, se)) if mean > MARGIN - 6 * se else None
    if summary.get('non_evidential'): out['non_evidential'] = True
    (root / 'analysis-extra.json').write_text(json.dumps(out, indent=2, sort_keys=True) + '\n'); print(json.dumps(out, indent=1)[:3000])

if __name__ == '__main__': main()
