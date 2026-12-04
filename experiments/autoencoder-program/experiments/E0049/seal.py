"""Seal E0049 outputs on the external archive after analysis. Usage: seal.py ATTEMPT_DIR [SUMMARY_FILENAME]; stdout is to be redirected to a file outside the attempt directory."""
import hashlib, json, os, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
ARCHIVE = pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
EXPECTED_PLAN = 'ae26e39dceb61f9052b7d33eca8cd4e275814bc17fd91918f144e7628abae06d'
EXPECTED_E48_MANIFEST = '15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6'
EXPECTED_E48_RUNNER = '4fcb3d238e885729ac0cf0d3aef96bc7b933f328c0e2b8d9c3e03653e672d139'
EXPECTED_B0000 = '542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
EXPECTED_E19 = '0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4'

def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def artifact(path, root): return {'path': path.relative_to(root).as_posix(), 'size_bytes': path.stat().st_size, 'sha256': sha(path)}

def write_json(path, obj):
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with path.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())

def main():
    root = pathlib.Path(sys.argv[1]).resolve(strict=True)
    marker = root/'artifact-manifest.json'; assert not marker.exists()
    summary_name = sys.argv[2] if len(sys.argv) > 2 else 'summary.json'
    summary = json.loads((root/summary_name).read_text())
    assert summary['experiment_id'] == 'E0049' and not summary.get('non_evidential') and summary['plan_sha256'] == EXPECTED_PLAN and summary['all_checks_passed'] is True
    assert sha(HERE/'plan.md') == EXPECTED_PLAN and sha(HERE/'run_experiment.py') == summary['runner_sha256'] and sha(HERE/'beam.py') == summary['beam_sha256']
    for rel, exp in (('E0048/attempt-01', EXPECTED_E48_MANIFEST), ('B0000/attempt-01', EXPECTED_B0000), ('E0019/attempt-01', EXPECTED_E19)): assert sha(ARCHIVE/rel/'artifact-manifest.json') == exp
    assert sha(HERE.parent/'E0048/run_experiment.py') == EXPECTED_E48_RUNNER
    pre_suffix, score_suffix = summary['preflight_suffix'], summary['score_suffix']; analyse_label = summary['launch_label']
    def launch_of(label): return json.loads((root/'launch-records'/label/'launch.json').read_text())
    write_json(root/'commands.json', {
        'launch_records': [json.loads(p.read_text()) for p in sorted((root/'launch-records').glob('*/launch.json'))],
        'preflight_commands': [launch_of(f'preflight-seed-{s}'+pre_suffix)['command_argv'] for s in (7, 17)],
        'score_commands': [launch_of(f'score-seed-{s}'+score_suffix)['command_argv'] for s in (7, 17)],
        'analyse_command': launch_of(analyse_label)['command_argv'],
        'seal_command_argv': [str(REPO/'.venv/bin/python'), '-B', str(HERE/'seal.py'), str(root), summary_name], 'seal_script_sha256': sha(HERE/'seal.py'),
        'verify_command_argv': [str(REPO/'.venv/bin/python'), '-B', str(HERE/'verify_seal.py'), str(root)], 'verification_script_sha256': sha(HERE/'verify_seal.py')})
    write_json(root/'deviations.json', {
        'scientific_protocol_deviations': json.loads((root/'protocol-deviations.json').read_text()) if (root/'protocol-deviations.json').exists() else [],
        'implementation_and_startup_repairs': json.loads((root/'repair-log.json').read_text()) if (root/'repair-log.json').exists() else [],
        'failed_launches': [{'label': p.parent.name, **json.loads(p.read_text())} for p in sorted((root/'launch-records').glob('*/exit.json')) if json.loads(p.read_text())['exit_code'] != 0],
        'launch_directories_without_exit_record': [p.name for p in sorted((root/'launch-records').iterdir()) if not (p/'exit.json').exists()],
        'smoke_test_failed_launches': [{'label': p.parent.name, **json.loads(p.read_text())} for p in sorted((root/'smoke-test/launch-records').glob('*/exit.json')) if json.loads(p.read_text())['exit_code'] != 0],
        'smoke_test_launch_directories_without_exit_record': [p.name for p in sorted((root/'smoke-test/launch-records').iterdir()) if not (p/'exit.json').exists()],
        'accepted_launch_labels': {'preflight': ['preflight-seed-7'+pre_suffix, 'preflight-seed-17'+pre_suffix], 'score': ['score-seed-7'+score_suffix, 'score-seed-17'+score_suffix], 'analyse': analyse_label},
        'training_performed': False, 'new_data_generated': False, 'julia_executed': False, 'pilot_test_payloads_or_scores_read': False, 'confirmation_work': False})
    write_json(root/'source-provenance.json', {
        'experiment_id': 'E0049', 'launch_commit': '186bd1c', 'launch_head_commit': launch_of('preflight-seed-7'+pre_suffix)['launch_head_commit'], 'plan_sha256': EXPECTED_PLAN,
        'runner': {'path': str(HERE/'run_experiment.py'), 'sha256': sha(HERE/'run_experiment.py')}, 'beam': {'path': str(HERE/'beam.py'), 'sha256': sha(HERE/'beam.py')}, 'launcher': {'path': str(HERE/'launch.py'), 'sha256': sha(HERE/'launch.py')},
        'E0048_runner_sha256': EXPECTED_E48_RUNNER, 'E0048_manifest_sha256': EXPECTED_E48_MANIFEST, 'B0000_manifest_sha256': EXPECTED_B0000, 'E0019_manifest_sha256': EXPECTED_E19,
        'evaluate_decoding_sha256': sha(REPO/'analysis/atom_tables/autoencoder/evaluate_decoding.py'), 'seal_script_sha256': sha(HERE/'seal.py'), 'verification_script_sha256': sha(HERE/'verify_seal.py')})
    arts = [artifact(p, root) for p in sorted(root.rglob('*')) if p.is_file() and p != marker]
    total = sum(x['size_bytes'] for x in arts); assert total <= 500*1024**2
    m = {'experiment_id': 'E0049', 'attempt': root.name, 'archive_directory': str(root), 'plan_sha256': EXPECTED_PLAN, 'launch_commit': '186bd1c', 'summary_file': summary_name, 'runner_sha256': summary['runner_sha256'], 'beam_sha256': summary['beam_sha256'],
         'control_experiment_manifest': str(ARCHIVE/'E0048/attempt-01/artifact-manifest.json'), 'control_experiment_manifest_sha256': EXPECTED_E48_MANIFEST, 'result': summary_name,
         'verdict': 'valid' if summary['all_checks_passed'] else 'invalid', 'qualifies': summary.get('qualifies', False), 'artifact_bytes': total, 'artifacts': arts,
         'commands': json.loads((root/'commands.json').read_text()), 'sealed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    body = (json.dumps(m, indent=2, allow_nan=False) + '\n').encode(); assert total+len(body) <= 500*1024**2
    with marker.open('xb') as f: f.write(body); f.flush(); os.fsync(f.fileno())
    fd = os.open(root, os.O_RDONLY); os.fsync(fd); os.close(fd)
    try:
        so = os.fstat(1); assert not any(p.is_file() and os.path.samestat(p.stat(), so) for p in root.rglob('*'))
    except OSError: pass
    print(f'sealed {len(arts)} artifacts, {total} bytes; manifest_sha256={sha(marker)}')

if __name__ == '__main__': main()
