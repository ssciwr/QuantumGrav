#!/bin/bash
set -euo pipefail
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
audit="$(cd "$source_dir/../../../../.." && pwd -P)"
main='/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav'
archive='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program'
output="$archive/E0020/attempt-02"
python="$main/.venv/bin/python"
test "$(git -C "$audit" rev-parse HEAD)" = 'e3ca93a93b5ef31cf198b1365e629c913f36f6c8'
test "$(git -C "$audit" branch --show-current)" = 'autoencoder-audit-fixes'
test "$(shasum -a 256 "$audit/experiments/autoencoder-program/experiments/E0020/run_experiment.py" | awk '{print $1}')" = '997f8803899bf3d8e8319990f60a3e88925fd7ac60d047e5a1c1d2df4a6d0e00'
test -x "$python"; test -d "$output"; test ! -e "$output/artifact-manifest.json"
mkdir -p "$output/tmp" "$output/cache"
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache" TORCH_HOME="$output/cache/torch"
export PYTHONPATH="$audit/QuantumGravPy/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cp "$source_dir/diagnose.py" "$output/launch-diagnose.py"
cp "$source_dir/run_diagnostics.sh" "$output/launch-run_diagnostics.sh"
cp "$source_dir/seal.py" "$output/launch-seal.py"
{
  printf '1. archive mount/device/free-space/write-fsync-readback probe: %q -B - "$output" "$audit"\n' "$python"
  printf '2. diagnostic command: %q -B %q --main-checkout %q --archive-root %q --output %q\n' "$python" "$source_dir/diagnose.py" "$main" "$archive" "$output"
  printf '3. seal command: %q -B %q %q\n' "$python" "$source_dir/seal.py" "$output"
  printf '4. independent post-seal verification: %q -B -c <manifest size/SHA256 verifier>\n' "$python"
  printf '\nlaunch_head=%s\n' "$(git -C "$audit" rev-parse HEAD)"
  shasum -a 256 "$source_dir/diagnose.py" "$source_dir/run_diagnostics.sh" "$source_dir/seal.py" "$audit/experiments/autoencoder-program/experiments/E0020/run_experiment.py" "$audit/experiments/autoencoder-program/experiments/E0019/run_experiment.py" "$audit/QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py"
  printf '\npython=%s\npython_version=%s\nTMPDIR=%s\nXDG_CACHE_HOME=%s\nPYTHONPATH=%s\nOMP/MKL/OPENBLAS=1\n' "$python" "$("$python" -B -c 'import sys;print(sys.version)')" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPATH"
} > "$output/commands.txt"
"$python" -B - "$output" "$audit" <<'STORAGE' > "$output/storage-preflight.log" 2>&1
import os,subprocess,sys
from pathlib import Path
out,audit=map(Path,sys.argv[1:]); volume=Path('/Volumes/Causal Set Silo')
assert volume.is_mount() and out.resolve(strict=True)==out
assert out.stat().st_dev==volume.stat().st_dev!=audit.stat().st_dev
assert os.statvfs(out).f_bavail*os.statvfs(out).f_frsize>=500*1024**2
mount=next(x for x in subprocess.check_output(['/sbin/mount'],text=True).splitlines() if ' on /Volumes/Causal Set Silo (' in x)
p=out/'.review-diagnostic-probe'; data=b'E0020 attempt-02 write/fsync/read-back probe\n'
fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
try: os.write(fd,data); os.fsync(fd)
finally: os.close(fd)
assert p.read_bytes()==data; p.unlink()
print(mount); print('attempt-02',out,'device',out.stat().st_dev,'worktree device',audit.stat().st_dev,'free bytes',os.statvfs(out).f_bavail*os.statvfs(out).f_frsize); print('fsync/read-back passed')
STORAGE
"$python" -B "$source_dir/diagnose.py" --main-checkout "$main" --archive-root "$archive" --output "$output" > "$output/diagnose.log" 2>&1
"$python" -B "$source_dir/seal.py" "$output"
