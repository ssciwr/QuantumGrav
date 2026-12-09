"""Cross-check every manifest digest the E0071 runner consumes: (a) the constant in run_experiment.py equals the actual file digest in the archive, (b) the digest appears in the owning record's result.md (or, for data, in E0061-E0067 reports). Usage: check_digests.py OUT.json"""
import hashlib, json, pathlib, re, sys
H=pathlib.Path(__file__).resolve().parent; X=H.parent; A=pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
src=(H/'run_experiment.py').read_text()
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
rows=[]
def results(e): 
    p=X/e/'result.md'; return p.read_text() if p.exists() else ''
reports={e:results(e) for e in ('E0061','E0062','E0063','E0064','E0065','E0066','E0067','E0068','E0070')}
for nm,dig in re.findall(r"\b(E\d\d_MANIFEST)\s*=\s*[\"']([0-9a-f]{64})[\"']",src):
    e='E00'+nm[1:3]; f=A/e/'attempt-01/artifact-manifest.json'
    actual=sha(f) if f.exists() else None; txt=results(e)
    rows.append({'name':nm,'record':e,'constant':dig,'archive_file':str(f),'file_digest_equals_constant':actual==dig,'recorded_in_own_result_md':dig in txt,'recorded_in_later_reports':[k for k,v in reports.items() if dig in v]})
for nm,dm in (('DATA01_MANIFEST','train-extra-01'),('DATA02_MANIFEST','train-extra-02'),('DATA03_MANIFEST','train-extra-03')):
    dig=re.search(nm+r'\s*=\s*["\']([0-9a-f]{64})["\']',src).group(1); f=A/'data'/dm/'artifact-manifest.json'
    rows.append({'name':nm,'record':dm,'constant':dig,'archive_file':str(f),'file_digest_equals_constant':sha(f)==dig,'recorded_in_own_result_md':None,'recorded_in_later_reports':[k for k,v in reports.items() if dig in v]})
m=re.search(r"E32_MANIFEST=\{7:\"([0-9a-f]{64})\",17:\"([0-9a-f]{64})\"\}",src); att={7:'attempt-01',17:'attempt-02'}
for s,dig in zip((7,17),m.groups()):
    f=A/'E0032'/att[s]/'artifact-manifest.json'; rows.append({'name':f'E32_MANIFEST[{s}]','record':'E0032','constant':dig,'archive_file':str(f),'file_digest_equals_constant':sha(f)==dig,'recorded_in_own_result_md':dig in results('E0032'),'recorded_in_later_reports':[k for k,v in reports.items() if dig in v]})
allmd={str(f.relative_to(X)):f.read_text() for f in X.glob('E*/*.md')}
for r in rows:
    r['has_recorded_digest']=bool(r['recorded_in_own_result_md'] or r['recorded_in_later_reports'])
    if r['record'].startswith('train-extra'): r['data_digest_recorded_in_records']=sorted(k for k,v in allmd.items() if r['constant'] in v)[:12]; r['has_recorded_digest']=bool(r['data_digest_recorded_in_records'])
out={'rows':rows,'all_file_digests_equal_constants':all(r['file_digest_equals_constant'] for r in rows),'all_have_recorded_digest':all(r['has_recorded_digest'] for r in rows),'missing_recorded':[r['name'] for r in rows if not r['has_recorded_digest']],'mismatched':[r['name'] for r in rows if not r['file_digest_equals_constant']]}
pathlib.Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
