from pathlib import Path
import hashlib,json
root=Path(r'D:\lunwen')
paths=[root/'abaqus'/'compile_check'/'tuesday_compile_check_ready.odb',root/'abaqus'/'compile_check'/'single_element_tension.inp',root/'abaqus'/'compile_check'/'tuesday_compile_check_ready.sta',root/'abaqus'/'compile_check'/'tuesday_compile_check_ready.msg',root/'abaqus'/'compile_check'/'OXFORD-UMAT.f',root/'abaqus'/'compile_check'/'cpsolver.f',root/'abaqus'/'compile_check'/'innerloop.f']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while True:
   b=f.read(1024*1024)
   if not b: break
   h.update(b)
 return h.hexdigest()
out={'baseline_id':'single_fcc_cu_c3d8_20261224','abaqus':'2024','intel_fortran_classic_reported_by_compiler':'2021.13.1 (bundled with Intel oneAPI 2024.2.1)','files':[]}
for p in paths: out['files'].append({'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p)})
(root/'results'/'baseline_single'/'baseline_manifest.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
