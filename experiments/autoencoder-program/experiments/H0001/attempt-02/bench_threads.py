"""Benchmark (non-evidential): seconds per update of the T-arm training loop at several torch intra-op thread counts, from
E0070's 483,840 state, 192 updates (one look) per setting. Run one process per seed at the same time to mimic the parallel fit.
Usage: bench_threads.py SEED THREADS[,THREADS...]"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h0001_base as B
import h0001 as H

s = int(sys.argv[1]); ths = [int(x) for x in sys.argv[2].split(',')]
out = B.OUT / 'bench-threads'; out.mkdir(parents=True, exist_ok=True)
B.check_inputs(); R = B.load_runner(out, f'bench-{s}'); S = R.setup(B.runner_args(out, f'bench-{s}')); H.t_constants(R, smoke=True)
import torch
C = R.seed_ctx(S, s, True); es, _ = H.load_start_state(R, S, s); zero = torch.zeros(R.NPOOL, dtype=torch.bool); rows = []
for n in ths:
    torch.set_num_threads(n); t = time.perf_counter()
    RR = R.run_fit(S, C, C.view, H.START + 192, zero, optimizer_factory=R.adam_factory, every=192, resume=es)
    sec = time.perf_counter() - t; rows.append({'threads': n, 'seconds_192_updates_incl_one_look': sec, 'seconds_per_update': sec / 192, 'ema_nll_look_2521': RR.st['curve'][-1]})
    print(json.dumps(rows[-1]), flush=True)
(out / f'bench-seed{s}.json').write_text(json.dumps({'seed': s, 'rows': rows, 'peak_rss_mib': B.peak_rss_mib(), 'utc': B.utc()}, indent=1) + '\n')
