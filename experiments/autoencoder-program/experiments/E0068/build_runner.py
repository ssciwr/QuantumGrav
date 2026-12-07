"""Provenance helper (not part of the run): builds E0068/run_experiment.py from E0066/run_experiment.py by taking the control-related hunks of E0067's runner (E0066 as control) and rejecting E0067's pool/stream hunks. Manual E0068 edits are applied afterwards (see worker-report)."""
import re, subprocess, sys, pathlib
H=pathlib.Path(__file__).resolve().parent; X=H.parent
a=(X/'E0066/run_experiment.py').read_text().split('\n'); b=(X/'E0067/run_experiment.py').read_text().split('\n')
d=subprocess.run(['diff',str(X/'E0066/run_experiment.py'),str(X/'E0067/run_experiment.py')],capture_output=True,text=True).stdout
REJECT=set('1,2c1,2 14c14 56c61 67c72 346c351 349c354 357a363,365 360c368 364,366c372,378 383,384c395,396 405c417 581a603,606 590,591c615,619 598c626 603c631 610a639 768a803,807 884c923 948c987 1046,1052c1085,1088 1071,1072c1107 1082,1084c1117,1119 1089c1124 1100c1135 1107c1142 1114,1123c1149,1156 1126,1127c1159 1131c1163 1133,1137c1165,1171 1138a1173,1179 1272c1313 1297a1339,1340 1300c1343 1310c1353 1323c1366 1339c1382 1355c1398 1357c1400 1365,1366c1408,1409 1368,1369c1411,1413 1370a1415 1390,1391c1435,1436 1403d1447 1411c1455 1416c1460 1418c1462 1421c1465'.split())
hs=[]
for ln in d.split('\n'):
    m=re.match(r'^(\d+)(?:,(\d+))?([acd])(\d+)(?:,(\d+))?$',ln)
    if m: hs.append((ln,int(m[1]),int(m[2] or m[1]),m[3],int(m[4]),int(m[5] or m[4])))
out=[]; i=0  # i: next a-line index (0-based)
for ln,a1,a2,op,b1,b2 in hs:
    take=ln not in REJECT
    if op=='a':
        out+=a[i:a1]; i=a1
        out+= b[b1-1:b2] if take else []
    else:
        out+=a[i:a1-1]; i=a2
        if take: out+=b[b1-1:b2] if op=='c' else []
        else: out+=a[a1-1:a2]
out+=a[i:]
(H/'run_experiment.py').write_text('\n'.join(out))
print(len(hs),'hunks',sum(1 for h in hs if h[0] in REJECT),'rejected; missing rejects:',REJECT-{h[0] for h in hs})
