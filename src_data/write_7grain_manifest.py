from pathlib import Path
import hashlib,json
root=Path(r'D:\lunwen'); job=root/'abaqus'/'baseline_7grain'
files=[job/'baseline_7grain_20261224.odb',job/'poly_commercial_cu_7grain.inp',job/'baseline_7grain_20261224.sta',job/'baseline_7grain_20261224.msg',job/'baseline_7grain_20261224.dat',job/'OXFORD-UMAT.f',job/'cpsolver.f',job/'innerloop.f',job/'userinputs.f',job/'useroutputs.f',job/'globalvariables.f']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
out={'baseline_id':'seven_grain_fcc_cu_c3d8_20261224','abaqus':'2024','files':[{'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in files]}
(root/'results'/'baseline_7grain'/'baseline_manifest.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('manifest_entries',len(out['files']))
