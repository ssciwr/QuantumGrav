#!/bin/bash
set -euo pipefail

source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
output='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0010/attempt-01'
python="$main/.venv/bin/python"
started="$(date +%s)"

cp "$output/run-resume-01.log" "$output/failure-02.log"
cp "$output/commands.txt" "$output/failure-02-commands.txt"
cp "$output/provenance.json" "$output/provenance-before-repair-02.json"
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

"$python" -B - "$output" "$audit" "$source_dir" <<'PREFLIGHT'
import hashlib, json, os, subprocess, sys
from pathlib import Path
output, audit, source = map(Path, sys.argv[1:])
volume = Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and output.resolve(strict=True) == output
assert output.stat().st_dev == volume.stat().st_dev != audit.stat().st_dev
available = os.statvfs(output).f_bavail * os.statvfs(output).f_frsize
assert available >= 500 * 1024**2
mount = next(line for line in subprocess.check_output(['/sbin/mount'], text=True).splitlines()
             if ' on /Volumes/Causal Set Silo (' in line)
probe_path = output / 'storage-preflight-resume-02.log'
probe = (f'{mount}\nresolved_attempt={output}\narchive_device={output.stat().st_dev}\n'
         f'worktree_device={audit.stat().st_dev}\navailable_bytes={available}\n'
         'write_fsync_readback=passed\n').encode()
with probe_path.open('xb') as f:
    f.write(probe); f.flush(); os.fsync(f.fileno())
assert probe_path.read_bytes() == probe
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
provenance = {
  'experiment': 'E0010', 'launch_head': '57135f26682e305085b9d944d3b316d33807045b',
  'plan_sha256': sha(source / 'plan.md'), 'runner_sha256': sha(source / 'run_experiment.py'),
  'seal_sha256': sha(source / 'seal.py'), 'launch_script_sha256': sha(source / 'run_attempt.sh'),
  'resume_script_sha256': sha(source / 'resume_attempt.sh'),
  'patched_decoder_sha256': sha(audit / 'QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py'),
  'baseline_runner_sha256': sha(audit / 'experiments/autoencoder-program/baseline/run.py'),
  'E0009_runner_sha256': sha(audit / 'experiments/autoencoder-program/experiments/E0009/run_experiment.py'),
  'python': sys.version, 'python_executable': sys.executable,
  'platform': sys.platform, 'torch': __import__('torch').__version__,
  'device': 'cpu', 'threads': 1, 'deterministic': True, 'optimizer_steps': 0,
  'external_mount': mount, 'external_device': output.stat().st_dev,
  'worktree_device': audit.stat().st_dev, 'available_bytes': available,
  'resumed_after_failure': 'failure-01.log and failure-02.log retained; synthetic checks corrected',
}
(output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
PREFLIGHT

{
    printf 'resume=02\nlaunch_head=57135f26682e305085b9d944d3b316d33807045b\n'
    printf 'plan_sha256=%s\n' "$(shasum -a 256 "$source_dir/plan.md" | awk '{print $1}')"
    printf 'runner_sha256=%s\n' "$(shasum -a 256 "$source_dir/run_experiment.py" | awk '{print $1}')"
    printf 'python=%s\n' "$python"
    printf 'tmpdir=%s\ncache=%s\nPYTHONPATH=%s\n' "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
    printf 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n'
    printf '%q ' "$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output"
    printf '> %q 2>&1\n' "$output/run-resume-02.log"
    printf '%q ' "$python" -B "$source_dir/seal.py" "$output" "$started"
    printf '\n'
} > "$output/commands.txt"

"$python" -B "$source_dir/run_experiment.py" --main-checkout "$main" --output "$output" > "$output/run-resume-02.log" 2>&1
mv "$output/run-resume-02.log" "$output/run.log"
"$python" -B "$source_dir/seal.py" "$output" "$started"
