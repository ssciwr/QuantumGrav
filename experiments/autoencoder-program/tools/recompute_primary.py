"""Coordinator check: verify a sealed record's manifest and recompute its EMA primary.

Usage (from the repo root):
  .venv/bin/python -B experiments/autoencoder-program/tools/recompute_primary.py RECORD \
      --control E0058 --control-cutoffs 0.52 0.58 [--extra E0061:0.65,0.61 ...]

Prints: manifest SHA-256, artifact count, bytes, bad-file count, base/launch commits;
per seed the earliest EMA development-NLL minimum look (from the record's own
fit/ema_validation_curve.json; for resumed records check the summary's combined
selection instead), the argmax cutoff (ties to the lowest) and F1; whether the
record's replayed control grid equals the control's archived grid; the
graph-paired primary with its 10,000-draw bootstrap interval (default_rng(20261202))
and seed deltas; and, for each --extra record at its given cutoffs, the
candidate-minus-extra contrast. Grids are oriented by shape (64 graphs x 99 cutoffs).
"""
import argparse, hashlib, json, os
import numpy as np

ROOT = "/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/"
SEEDS = (7, 17)


def grid(path):
    a = np.load(path)
    return a.T if a.shape == (99, 64) else a


def col(c):
    return round(c * 100) - 1


def boot(d):
    rng = np.random.default_rng(20261202)
    b = np.array([d[rng.integers(0, 64, 64)].mean() for _ in range(10000)])
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), b.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("--control", default="E0058")
    ap.add_argument("--control-cutoffs", nargs=2, type=float, default=[0.52, 0.58])
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    A = ROOT + a.record + "/attempt-01/"
    mpath = A + "artifact-manifest.json"
    raw = open(mpath, "rb").read()
    m = json.loads(raw)
    bad = tot = 0
    for e in m["artifacts"]:
        p = e["path"] if os.path.isabs(e["path"]) else A + e["path"]
        b = open(p, "rb").read()
        tot += len(b)
        bad += len(b) != e["size_bytes"] or hashlib.sha256(b).hexdigest() != e["sha256"]
    print("manifest", hashlib.sha256(raw).hexdigest(), len(m["artifacts"]), tot, "bad", bad,
          m.get("base_commit"), m.get("launch_commit"))
    cand, ctrl = {}, {}
    for s, cc in zip(SEEDS, a.control_cutoffs):
        cpath = A + f"{s}/fit/ema_validation_curve.json"
        if os.path.exists(cpath):
            v = np.array(json.load(open(cpath))["validation_nll_by_epoch"])
            print(s, "earliest EMA-NLL min look (own curve)", int(np.argmin(v)), "of", len(v))
        G = grid(A + f"{s}/ema/grid_f1_per_graph_99_thresholds.npy")
        mm = G.mean(0)
        i = int(np.argmax(mm))
        print(s, "cutoff", (i + 1) / 100, "F1", round(float(mm[i]), 7))
        cand[s] = G[:, i]
        C = grid(ROOT + a.control + f"/attempt-01/{s}/ema/grid_f1_per_graph_99_thresholds.npy")
        ctrl[s] = C[:, col(cc)]
        rp = A + f"{s}/{a.control}_ema/grid_f1_per_graph_99_thresholds.npy"
        if os.path.exists(rp):
            print(s, "control replay equals archive", np.array_equal(C, grid(rp)))
    d = sum(cand[s] - ctrl[s] for s in SEEDS) / 2
    mu, lo, hi, se = boot(d)
    print("primary %+.6f [%.6f, %.6f] SE %.6f seeds %s" % (
        mu, lo, hi, se, " / ".join("%+.6f" % (cand[s] - ctrl[s]).mean() for s in SEEDS)))
    for x in a.extra:
        r, cs = x.split(":")
        cs = [float(c) for c in cs.split(",")]
        e = {s: grid(ROOT + r + f"/attempt-01/{s}/ema/grid_f1_per_graph_99_thresholds.npy")[:, col(c)]
             for s, c in zip(SEEDS, cs)}
        mu, lo, hi, se = boot(sum(cand[s] - e[s] for s in SEEDS) / 2)
        print("%s - %s %+.6f [%.6f, %.6f]" % (a.record, r, mu, lo, hi))


if __name__ == "__main__":
    main()
