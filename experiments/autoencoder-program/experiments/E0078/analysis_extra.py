"""E0078 standing additions (as in E0073 and E0077; copied from E0077's analysis_extra.py, 83b87bda...), ported from E0071's analysis_extra.py (d63b80ae...): fragility block for a primary within 1 SE of the 0.005 margin (descriptive, never a decision input):
jackknife minimum, leave-k-out (k = 1, 2, 3, 5; most and least favourable), per-seed intervals, and the median-unbiased conditional estimate. Pure functions over per-graph arrays
(no file reads): called by e0078.py's analyse stage; unlike E0071's script it takes the per-graph deltas directly."""
import math
import numpy as np

MARGIN = 0.005; RESAMPLES = 10000; BOOT_SEED = 20261202


def phi(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def median_unbiased_conditional(dhat, se, margin=MARGIN):
    """Normal approximation D ~ N(mu, se^2), selection rule D >= margin. Solve P_mu(D <= dhat | D >= margin) = 0.5 for mu by bisection."""
    def cdf(mu):
        a = phi((margin - mu) / se); b = phi((dhat - mu) / se)
        return (b - a) / (1 - a) if (1 - a) > 0 else 1.0
    lo, hi = dhat - 12 * se, dhat + 12 * se
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) > 0.5: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def fragility(d, seeds=(7, 17)):
    """d: {seed: per-graph primary delta (64,)}. Returns the fragility block."""
    per_graph = (d[seeds[0]] + d[seeds[1]]) / 2; mean = float(per_graph.mean()); rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, 64, size=(RESAMPLES, 64)); boots = per_graph[idx].mean(axis=1); se = float(boots.std(ddof=1)); lo, hi = np.percentile(boots, [2.5, 97.5])
    out = {'primary_mean_delta': mean, 'bootstrap_se': se, 'bootstrap_interval_95_own_implementation': [float(lo), float(hi)], 'margin': MARGIN, 'distance_from_margin_in_se': (mean - MARGIN) / se,
           'applies_within_1_se_of_margin': bool(abs(mean - MARGIN) <= se)}
    order = np.sort(per_graph)[::-1]
    out['jackknife_leave_one_out_means'] = {'min': float(min((per_graph.sum() - x) / 63 for x in per_graph)), 'max': float(max((per_graph.sum() - x) / 63 for x in per_graph))}
    out['leave_k_out_most_favourable_removed'] = {str(k): float(order[k:].mean()) for k in (1, 2, 3, 5)}
    out['leave_k_out_least_favourable_removed'] = {str(k): float(np.sort(per_graph)[k:].mean()) for k in (1, 2, 3, 5)}
    out['per_seed'] = {}
    for s in seeds:
        b = d[s][rng.integers(0, 64, size=(RESAMPLES, 64))].mean(axis=1); l, h = np.percentile(b, [2.5, 97.5])
        out['per_seed'][str(s)] = {'mean_delta': float(d[s].mean()), 'interval_95': [float(l), float(h)], 'bootstrap_se': float(b.std(ddof=1)), 'graphs_favouring_candidate': int((d[s] > 0).sum()), 'graphs_favouring_control': int((d[s] < 0).sum()), 'graphs_tied': int((d[s] == 0).sum())}
    out['graphs_favouring_candidate_graph_paired_mean'] = int((per_graph > 0).sum())
    out['median_unbiased_conditional_estimate'] = {'value': float(median_unbiased_conditional(mean, se)) if mean >= MARGIN else None, 'applies_only_if_primary_at_least_margin': True,
                                                   'method': 'normal approximation with the bootstrap SE; mu solving P_mu(D <= observed | D >= 0.005) = 0.5'}
    out['median_unbiased_conditional_estimate_if_selected_at_margin_regardless'] = float(median_unbiased_conditional(mean, se)) if mean > MARGIN - 6 * se else None
    return out
