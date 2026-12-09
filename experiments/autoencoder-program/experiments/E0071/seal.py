"""Seal E0071 outputs on the external archive after scoring. Usage: seal.py ATTEMPT_DIR [SUMMARY_FILENAME]; the stdout is to be redirected to a file outside the attempt directory."""
import hashlib, json, os, pathlib, sys, time

HERE=pathlib.Path(__file__).resolve().parent
REPO=HERE.parents[3]
EXPECTED_PLAN='51fc83245591c6def55a25cadf00f6ad91e8e2282650700f50b4bb2079571e7a'
BASE_COMMIT='474393aafd67b4d203d2b78ca6cc88faefcdaf7f'
EXPECTED_E70_MANIFEST='1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2'
EXPECTED_DATA3_MANIFEST='0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725'
EXPECTED_E67_MANIFEST='4757bc3d0c2e57c8c6407694fc1105c7d431b10a90feb976f7f2d545ffaf78f5'
EXPECTED_E68_MANIFEST='2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b'
EXPECTED_E66_MANIFEST='019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f'
EXPECTED_E58_MANIFEST='e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94'
EXPECTED_E55_MANIFEST='c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827'
EXPECTED_E51_MANIFEST='abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab'
EXPECTED_E52_MANIFEST='c0d26019bd69b3665da9905049b9ad2c64f33d087c0756375c5f9bca83bb4423'
EXPECTED_E50_MANIFEST='dda9805ae56ee79f5815894387d2b28200d5e8db05515006c8cd5ee18944afce'
EXPECTED_E48_MANIFEST='15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6'
EXPECTED_E47_MANIFEST='7809b71cbc88d35360687e98a9c8586e2157af3724ae73b5da9e708ffd1aab77'
EXPECTED_E44_MANIFEST='34a4902067a48ab6aa35805037032ec615f5b8b8dffda0ee338fed1c8e8548f0'
EXPECTED_E42_MANIFEST='d170d026aa7be0179da0da0da722723c759d6bdd9dc7a64a8434cee436fec169'
EXPECTED_E38_MANIFEST='41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498'
EXPECTED_E38_RUNNER='ecd4419c6ea8e98d00b53675db252dc514fe2dd0418babbbc33842103be50ae8'
EXPECTED_E33_MANIFEST='bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98'
EXPECTED_DATA_MANIFEST='b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e'
EXPECTED_DATA2_MANIFEST='4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d'

def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def artifact(path,root):
    return {'path':path.relative_to(root).as_posix(),'size_bytes':path.stat().st_size,'sha256':sha(path)}

def write_json(path,obj):
    data=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    with path.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())

UNSEALED=('pipeline-status.json','pipeline.log')   # rewritten after sealing (final status, log tail): listed in the report, outside the manifested set
LAUNCH_COMMIT='474393aafd67b4d203d2b78ca6cc88faefcdaf7f'

def seal_failed(root,error):
    """Seal whatever exists after a failed pipeline: no summary assertions; the manifest carries verdict 'failed' and the error. Never retries."""
    marker=root/'artifact-manifest.json'; assert not marker.exists()
    launches=[json.loads(p.read_text()) for p in sorted((root/'launch-records').glob('*/launch.json'))] if (root/'launch-records').exists() else []
    write_json(root/'commands.json',{'launch_records':launches,'seal_command_argv':[str(REPO/'.venv/bin/python'),'-B',str(HERE/'seal.py'),str(root),'--failed'],'seal_script_sha256':sha(HERE/'seal.py'),'verify_command_argv':[str(REPO/'.venv/bin/python'),'-B',str(HERE/'verify_seal.py'),str(root)],'verification_script_sha256':sha(HERE/'verify_seal.py')})
    write_json(root/'source-provenance.json',{'experiment_id':'E0071','base_commit':BASE_COMMIT,'launch_commit':LAUNCH_COMMIT,'plan_sha256':EXPECTED_PLAN,'runner':{'path':str(HERE/'run_experiment.py'),'sha256':sha(HERE/'run_experiment.py')},'launcher':{'path':str(HERE/'launch.py'),'sha256':sha(HERE/'launch.py')},'pipeline':{'path':str(HERE/'pipeline.py'),'sha256':sha(HERE/'pipeline.py')},'seal_script_sha256':sha(HERE/'seal.py'),'verification_script_sha256':sha(HERE/'verify_seal.py')})
    arts=[artifact(p,root) for p in sorted(root.rglob('*')) if p.is_file() and p!=marker and not (p.parent==root and p.name in UNSEALED)]
    total=sum(x['size_bytes'] for x in arts); assert total<=1024**3
    m={'experiment_id':'E0071','attempt':root.name,'archive_directory':str(root),'plan_sha256':EXPECTED_PLAN,'base_commit':BASE_COMMIT,'launch_commit':LAUNCH_COMMIT,'verdict':'failed','failure':error,'runner_sha256':sha(HERE/'run_experiment.py'),'commands':json.loads((root/'commands.json').read_text()),'artifact_bytes':total,'artifacts':arts,'sealed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    body=(json.dumps(m,indent=2,allow_nan=False)+'\n').encode(); assert total+len(body)<=1024**3
    with marker.open('xb') as f: f.write(body); f.flush(); os.fsync(f.fileno())
    fd=os.open(root,os.O_RDONLY); os.fsync(fd); os.close(fd)
    print(f'sealed (failed) {len(arts)} artifacts, {total} bytes; manifest_sha256={sha(marker)}')

def main():
    SMOKE='--smoke' in sys.argv; FAILED='--failed' in sys.argv; sys.argv=[a for a in sys.argv if a not in ('--smoke','--failed')]
    root=pathlib.Path(sys.argv[1]).resolve(strict=True)
    if FAILED: return seal_failed(root,(root/'failure-record.json').read_text() and json.loads((root/'failure-record.json').read_text()))
    marker=root/'artifact-manifest.json'; assert not marker.exists()
    summary_name=sys.argv[2] if len(sys.argv)>2 else 'summary.json'
    summary=json.loads((root/summary_name).read_text())
    assert summary['experiment_id']=='E0071' and (SMOKE or not summary.get('non_evidential')) and summary['plan_sha256']==EXPECTED_PLAN
    assert summary['all_checks_passed'] is True
    assert summary['E0033_manifest_sha256']==EXPECTED_E33_MANIFEST
    assert sha(HERE/'plan.md')==EXPECTED_PLAN and sha(HERE/'run_experiment.py')==summary['runner_sha256']
    data=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/train-extra-01')
    e33=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0033/attempt-01')
    assert sha(data/'artifact-manifest.json')==EXPECTED_DATA_MANIFEST
    em=json.loads((data/'artifact-manifest.json').read_text())
    for x in em['artifacts']:
        p=data/x['path']; assert p.stat().st_size==x['size_bytes'] and sha(p)==x['sha256']
    d2=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/train-extra-02')
    assert sha(d2/'artifact-manifest.json')==summary['data2_manifest_sha256']
    for x in json.loads((d2/'artifact-manifest.json').read_text())['artifacts']:
        p=d2/x['path']; assert p.stat().st_size==x['size_bytes'] and sha(p)==x['sha256']
    d3=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/train-extra-03')
    assert sha(d3/'artifact-manifest.json')==EXPECTED_DATA3_MANIFEST==summary['data3_manifest_sha256']
    for x in json.loads((d3/'artifact-manifest.json').read_text())['artifacts']:
        p=d3/x['path']; assert p.stat().st_size==x['size_bytes'] and sha(p)==x['sha256']
    assert sha(e33/'artifact-manifest.json')==EXPECTED_E33_MANIFEST
    e38=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0038/attempt-01'); assert sha(e38/'artifact-manifest.json')==EXPECTED_E38_MANIFEST and summary['E0038_manifest_sha256']==EXPECTED_E38_MANIFEST
    e42=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0042/attempt-01'); assert sha(e42/'artifact-manifest.json')==EXPECTED_E42_MANIFEST and summary['E0042_manifest_sha256']==EXPECTED_E42_MANIFEST
    e44=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0044/attempt-01'); assert sha(e44/'artifact-manifest.json')==EXPECTED_E44_MANIFEST and summary['E0044_manifest_sha256']==EXPECTED_E44_MANIFEST
    for nm_,exp_ in (('E0047',EXPECTED_E47_MANIFEST),('E0048',EXPECTED_E48_MANIFEST),('E0050',EXPECTED_E50_MANIFEST),('E0051',EXPECTED_E51_MANIFEST),('E0052',EXPECTED_E52_MANIFEST),('E0055',EXPECTED_E55_MANIFEST),('E0058',EXPECTED_E58_MANIFEST),('E0061','6492c7dffcd18fc41d34174600de5da1266e9e7f1804e1d68650e47b059f1e4f'),('E0062','59351f3f4cd7269f3c4a81699b787f4021e572098761bb4955777b8d2f6c17f7'),('E0063','3b6ab297d4a339ee4a54c85615a13492a7f563fc211e7f6085bd6b2ec34bedfb'),('E0059','152e13d3aab9838cd1965f9ea9a8c124e9033360a7f6ac51e3a7c8025cf61b96'),('E0065','7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b'),('E0053','2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed'),('E0056','af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961'),('E0057','d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2'),('E0066',EXPECTED_E66_MANIFEST),('E0067',EXPECTED_E67_MANIFEST),('E0068',EXPECTED_E68_MANIFEST),('E0070',EXPECTED_E70_MANIFEST),('E0054','d9ce367545e73d90015f9ffa2d20ce5a356ff4067872ada85cc9a97f06223257'),('E0039','15176a67cc3030c36963c101546ec2ee94a6b7330eedea32ee84063d1fa111db')):
        pth_=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')/nm_/'attempt-01'/'artifact-manifest.json'; assert sha(pth_)==exp_ and summary[nm_+'_manifest_sha256']==exp_
    assert summary['data2_manifest_sha256']==EXPECTED_DATA2_MANIFEST and sha(HERE.parent/'E0038/run_experiment.py')==EXPECTED_E38_RUNNER
    fsuf=summary['fit_suffixes']; score_label=summary['launch_label']; pre_label='preflight'+summary['preflight_suffix']
    def launch_of(label): return json.loads((root/'launch-records'/label/'launch.json').read_text())
    # every launch directory named in repair-log.json must exist; every launch with a nonzero exit (real or smoke) must be named there
    repair=json.loads((root/'repair-log.json').read_text()) if (root/'repair-log.json').exists() else []
    named=[d for entry in repair for d in entry.get('launch_dirs',[])]
    for d in named: assert (root/d).is_dir(),('repair-log.json names a missing launch directory',d)
    for base_ in (root/'launch-records',root/'smoke-test/launch-records'):
        if base_.exists():
            for p_ in sorted(base_.glob('*/exit.json')):
                if json.loads(p_.read_text())['exit_code']!=0: assert str(p_.parent.relative_to(root)) in named,('failed launch directory not named in repair-log.json',str(p_.parent))
    summary_sha_check=True
    write_json(root/'commands.json',{
        'launch_records':[json.loads(p.read_text()) for p in sorted((root/'launch-records').glob('*/launch.json'))],
        'startup_failures':[json.loads(p.read_text()) for p in sorted((root/'launch-records').glob('*/startup-failure-*.json'))],
        'preflight_command':launch_of(pre_label)['command_argv'],
        'fit_commands':[launch_of(f'fit-seed-{s}'+fsuf[str(s)])['command_argv'] for s in (7,17)],
        'score_command':launch_of(score_label)['command_argv'],
        'seal_command_argv':[str(REPO/'.venv/bin/python'),'-B',str(HERE/'seal.py'),str(root),summary_name],
        'seal_script_sha256':sha(HERE/'seal.py'),
        'verify_command_argv':[str(REPO/'.venv/bin/python'),'-B',str(HERE/'verify_seal.py'),str(root)],
        'verification_script_sha256':sha(HERE/'verify_seal.py'),
    })
    write_json(root/'deviations.json',{
        'scientific_protocol_deviations':json.loads((root/'protocol-deviations.json').read_text()) if (root/'protocol-deviations.json').exists() else [],
        'implementation_and_startup_repairs':json.loads((root/'repair-log.json').read_text()) if (root/'repair-log.json').exists() else [],
        'failed_launches':[{'label':p.parent.name,**json.loads(p.read_text())} for p in sorted((root/'launch-records').glob('*/exit.json')) if json.loads(p.read_text())['exit_code']!=0],
        'smoke_test_failed_launches':[{'label':p.parent.name,**json.loads(p.read_text())} for p in sorted((root/'smoke-test/launch-records').glob('*/exit.json')) if json.loads(p.read_text())['exit_code']!=0],
        'accepted_launch_labels':{'preflight':pre_label,'fit_7':'fit-seed-7'+fsuf['7'],'fit_17':'fit-seed-17'+fsuf['17'],'score':score_label},
        'fit_replacements':0,'new_data_generated':False,'julia_executed':False,'pilot_test_payloads_or_scores_read':False,'confirmation_work':False,
    })
    write_json(root/'source-provenance.json',{
        'experiment_id':'E0071','base_commit':BASE_COMMIT,'plan_sha256':EXPECTED_PLAN,'data2_manifest_sha256':summary['data2_manifest_sha256'],'data3_manifest_sha256':summary['data3_manifest_sha256'],
        'runner':{'path':str(HERE/'run_experiment.py'),'sha256':sha(HERE/'run_experiment.py'),'archive_snapshot':f'launch-records/{score_label}/source-snapshots/run_experiment.py'},
        'launcher':{'path':str(HERE/'launch.py'),'sha256':sha(HERE/'launch.py')},
        'E0038_runner_sha256':EXPECTED_E38_RUNNER,'E0038_manifest_sha256':EXPECTED_E38_MANIFEST,'E0033_runner_sha256':'d42c31b74d0e658e0f6ecb48f431944758e365e00b56c11d4400f5c5ddd9a562','E0036_runner_sha256':'2ac81b74a2d7754835ba0073ad77003e92f8f06ecc0051e255640afa2819453d','generator_sha256':'d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3',
        'E0033_generator_sha256':'d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3',
        'E0033_manifest_sha256':EXPECTED_E33_MANIFEST,'training_data_manifest_sha256':EXPECTED_DATA_MANIFEST,
        'E0034_runner_sha256':'eb67480379d9595ddf815e6e18d4c7e5d2709cbaad02eb5eea11e7cdaa870cdd','E0035_runner_sha256':'ed5ea96ea8f1e51cc4e1bce4bdd81568fbb5744d9e6dacf1f6754505fc751b1e','launch_head_commit':launch_of(pre_label)['launch_head_commit'],'launch_commit':launch_of(pre_label)['launch_commit'],'E0044_manifest_sha256':EXPECTED_E44_MANIFEST,
        'seal_script_sha256':sha(HERE/'seal.py'),'verification_script_sha256':sha(HERE/'verify_seal.py'),
    })
    arts=[artifact(p,root) for p in sorted(root.rglob('*')) if p.is_file() and p!=marker and not (p.parent==root and p.name in UNSEALED)]
    total=sum(x['size_bytes'] for x in arts); assert total<=1024**3
    m={'experiment_id':'E0071','attempt':root.name,'archive_directory':str(root),'plan_sha256':EXPECTED_PLAN,
       'base_commit':BASE_COMMIT,'launch_commit':launch_of(pre_label)['launch_commit'],'summary_file':summary_name,'runner_sha256':summary['runner_sha256'],
       'training_data_manifest':str(data/'artifact-manifest.json'),'training_data_manifest_sha256':EXPECTED_DATA_MANIFEST,'new_training_data_manifest':str(d2/'artifact-manifest.json'),'new_training_data_manifest_sha256':summary['data2_manifest_sha256'],'train_extra_03_manifest':str(d3/'artifact-manifest.json'),'train_extra_03_manifest_sha256':EXPECTED_DATA3_MANIFEST,'control_E0067_manifest_sha256':EXPECTED_E67_MANIFEST,'control_E0068_manifest_sha256':EXPECTED_E68_MANIFEST,
       'control_experiment_manifest':str(e33/'artifact-manifest.json'),'control_experiment_manifest_sha256':EXPECTED_E33_MANIFEST,'comparator_experiment_manifest':str(e38/'artifact-manifest.json'),'comparator_E0042_manifest':str(e42/'artifact-manifest.json'),'comparator_E0042_manifest_sha256':EXPECTED_E42_MANIFEST,'comparator_experiment_manifest_sha256':EXPECTED_E38_MANIFEST,
       'result':summary_name,'comparator_E0044_manifest':str(e44/'artifact-manifest.json'),'comparator_E0044_manifest_sha256':EXPECTED_E44_MANIFEST,'control_E0066_manifest_sha256':EXPECTED_E66_MANIFEST,'resumed_from_E0070_manifest_sha256':summary['E0070_manifest_sha256'],'reference_E0065_manifest_sha256':summary['E0065_manifest_sha256'],'E0058_manifest_sha256':EXPECTED_E58_MANIFEST,'checkpoint_sha256':{s:{arm:v['checkpoint_sha256'] for arm,v in tbl.items()} for s,tbl in summary['selection_table'].items()},'comparator_E0055_manifest_sha256':EXPECTED_E55_MANIFEST,'comparator_E0051_manifest_sha256':EXPECTED_E51_MANIFEST,'comparator_E0052_manifest_sha256':EXPECTED_E52_MANIFEST,'comparator_E0048_manifest_sha256':EXPECTED_E48_MANIFEST,'comparator_E0047_manifest_sha256':EXPECTED_E47_MANIFEST,'smoke_non_evidential':SMOKE,'verdict':'valid' if summary['all_checks_passed'] else 'invalid','qualifies':summary.get('qualifies',False),'artifact_bytes':total,'artifacts':arts,
       'commands':json.loads((root/'commands.json').read_text()),'sealed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    body=(json.dumps(m,indent=2,allow_nan=False)+'\n').encode(); assert total+len(body)<=1024**3
    with marker.open('xb') as f: f.write(body); f.flush(); os.fsync(f.fileno())
    fd=os.open(root,os.O_RDONLY); os.fsync(fd); os.close(fd)
    # stdout is written by the caller outside the attempt directory; refuse a stdout inside the manifested set
    import os as _os
    try:
        so=_os.fstat(1); assert not any(p.is_file() and _os.path.samestat(p.stat(),so) for p in root.rglob('*'))
    except OSError: pass
    print(f'sealed {len(arts)} artifacts, {total} bytes; manifest_sha256={sha(marker)}')

if __name__=='__main__': main()
