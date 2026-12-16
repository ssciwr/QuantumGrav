"""Provenance helper (not part of the run): builds E0078's run_experiment.py from E0077's committed runner (4a76febd..., digest asserted; commit 380c45c).
E0078 is scoring only: no code of the runner's fit path is called by the E0078 stage script (the inherited definitions stay as unused library code, reported in the source-scan review).
Only the record label changes: every 'E0077' becomes 'E0078' (it names this record in the runner's text and EXPERIMENT_ID) and the E77_ constants are renamed E78_. Every replacement is counted (asserted).
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; H77 = H.parent / 'E0077'
SRC_SHA = '4a76febdd0e30cb71821d9fc31e406314e9023bc29381d2a74b0ccdffb268948'
src = (H77 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest() == SRC_SHA
t = src.decode()
n77 = t.count('E0077'); n_e77 = t.count('E77_'); assert n77 > 0 and n_e77 > 0
t = t.replace('E0077', 'E0078').replace('E77_', 'E78_')
assert 'E0077' not in t and 'E77_' not in t and t.count('EXPERIMENT_ID="E0078"') == 1
first = t.splitlines()[0]; assert first.startswith('"""E0078 runner')
t = t.replace(first + '\n', '"""E0078 runner: E0077\'s runner (4a76febd...; itself E0076\'s, E0075\'s, E0073 attempt-02\'s, E0072\'s, H0001 attempt-02\'s and E0071\'s) relabelled E0078. E0078 is scoring only; the stage script never calls the runner\'s fit path. Built by build_runner.py."""\n', 1)
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest(), 'E0077 labels replaced:', n77, 'E77_ replaced:', n_e77)
