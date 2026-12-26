from pathlib import Path
import csv,hashlib,json,re
root=Path(r'D:\lunwen'); w=root/'results'/'week4'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
# Record densified engineering dry-run (never part of formal splits).
msg=(root/'abaqus'/'formal_dryrun'/'FV1_0001'/'FV1_0001.msg').read_text(errors='ignore')
def grab(p,cast=float): return cast(re.search(p,msg).group(1))
stats={'increments':grab(r'TOTAL OF\s+(\d+)\s+INCREMENTS',int),'global_iterations':grab(r'(\d+)\s+ITERATIONS INCLUDING CONTACT',int),'cutbacks':grab(r'(\d+)\s+CUTBACKS IN AUTOMATIC INCREMENTATION',int),'errors':grab(r'(\d+)\s+ERROR MESSAGES',int),'total_cpu_time_s':grab(r'TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.]+)'),'wallclock_time_s':grab(r'WALLCLOCK TIME \(SEC\)\s*=\s*([0-9.]+)'),'memory_peak_reported_gb':grab(r'MEMORY PEAK \(GB\)\s*=\s*([0-9.]+)'),'odb_size_bytes':(root/'abaqus'/'formal_dryrun'/'FV1_0001'/'FV1_0001.odb').stat().st_size}
p=w/'formal_renderer_dryrun.json'; d=json.loads(p.read_text()); d['FV1_0001_run']=stats; d['exclusion']='formal_dryrun is engineering validation only and must not be used in formal train/validation/calibration/test splits'; p.write_text(json.dumps(d,indent=2),encoding='utf-8')
# Append engineering dry-run to the ledger.
lp=root/'runs'/'experiment_ledger.csv'
with lp.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f)); fields=rows[0].keys()
rid='FV1_0001_DRYRUN'
if not any(x['run_id']==rid for x in rows):
 rows.append({'run_id':rid,'date':'2026-12-24','purpose':'week4 densified renderer dry-run; excluded from formal data','model':'single FCC Cu C3D8','software':'Abaqus Standard 2024','compiler':'Intel Fortran Classic 2021.13.1','cpus':'1','status':'completed','increments':str(stats['increments']),'global_iterations':str(stats['global_iterations']),'cutbacks':str(stats['cutbacks']),'errors':str(stats['errors']),'total_cpu_time_s':str(stats['total_cpu_time_s']),'wallclock_time_s':str(stats['wallclock_time_s']),'memory_peak_reported_gb':str(stats['memory_peak_reported_gb']),'odb_sha256':sha(root/'abaqus'/'formal_dryrun'/'FV1_0001'/'FV1_0001.odb'),'notes':'engineering dry-run only; never formal train/validation/calibration/test'})
with lp.open('w',encoding='utf-8',newline='') as f: x=csv.DictWriter(f,fieldnames=fields); x.writeheader(); x.writerows(rows)
files=[root/'configs'/'dataset_v1_protocol.json',root/'configs'/'formal_manifest_v1.json',root/'configs'/'orientation_registry_v1.csv',root/'configs'/'normalization_policy_v1.json',root/'src_data'/'build_formal_protocol.py',root/'src_data'/'validate_formal_protocol.py',root/'src_data'/'render_formal_inputs.py',root/'src_model'/'feature_normalizer.py',w/'protocol_validation.json',w/'manifest_generation_summary.json',w/'normalizer_selftest.json',w/'formal_renderer_dryrun.json']
manifest={'week':'4','dataset_version':'formal_v1.0','status':'protocol_frozen_not_bulk_generated','files':[{'path':str(q),'size_bytes':q.stat().st_size,'sha256':sha(q)} for q in files]}
(w/'week4_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('ledger_rows',len(rows),'manifest_files',len(files),'dryrun',stats)
