from pathlib import Path
import csv,hashlib,json
root=Path(r'D:\lunwen'); out=root/'results'/'week3'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
man=json.loads((root/'configs'/'pilot_manifest.json').read_text())['cases']; rows={x['run_id']:x for x in csv.DictReader((root/'runs'/'experiment_ledger.csv').open(encoding='utf-8-sig'))}
import pandas as pd
p=pd.read_csv(out/'pilot_timing.csv')
for _,r in p.iterrows():
 c=next(x for x in man if x['id']==r.id); odb=Path(c['workdir'])/(c['job']+'.odb')
 rows[r.id]={'run_id':r.id,'date':'2026-12-24','purpose':'week3 pilot '+r.family,'model':'single FCC Cu C3D8','software':'Abaqus Standard 2024','compiler':'Intel Fortran Classic 2021.13.1','cpus':'1','status':'completed','increments':str(int(r.accepted_states)),'global_iterations':str(int(r.abaqus_global_iterations)),'cutbacks':str(int(r.abaqus_cutbacks)),'errors':str(int(r.abaqus_errors)),'total_cpu_time_s':str(float(r.abaqus_total_cpu_time_s)),'wallclock_time_s':str(float(r.abaqus_wallclock_time_s)),'memory_peak_reported_gb':str(float(r.abaqus_memory_peak_reported_gb)),'odb_sha256':sha(odb),'notes':f'{c["family"]}; orientation={c["orientation"]}; duration={c["duration_s"]} s; {c["control"]}; diagnostics off'}
fields=['run_id','date','purpose','model','software','compiler','cpus','status','increments','global_iterations','cutbacks','errors','total_cpu_time_s','wallclock_time_s','memory_peak_reported_gb','odb_sha256','notes']
with (root/'runs'/'experiment_ledger.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows.values())
files=[root/'configs'/'pilot_manifest.json',root/'src_data'/'generate_pilot.py',root/'src_data'/'extract_pilot_single.py',root/'src_data'/'run_pilot_workers.py',root/'src_model'/'summarize_pilot.py',root/'data_raw'/'pilot_v0'/'pilot_dataset_v0.h5',out/'pilot_timing.csv',out/'pilot_family_summary.csv',out/'pilot_summary.json',out/'pilot_path_examples.png']
manifest={'week':'3','date':'2026-12-24','files':[{'path':str(q),'size_bytes':q.stat().st_size,'sha256':sha(q)} for q in files]}
(out/'week3_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('ledger_rows',len(rows),'manifest_files',len(files))

