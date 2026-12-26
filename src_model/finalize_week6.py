from pathlib import Path
import csv,hashlib,json,pandas as pd
root=Path(r'D:\lunwen');out=root/'results'/'week6'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
man=json.loads((root/'configs'/'formal_manifest_v1.json').read_text())['trajectories']; lookup={x['trajectory_id']:x for x in man}
lp=root/'runs'/'experiment_ledger.csv'
with lp.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f));fields=list(rows[0].keys()); existing={x['run_id'] for x in rows}
count=0
for split in ['validation','calibration']:
 df=pd.read_csv(out/(split+'_index.csv'))
 for _,r in df.iterrows():
  rid=r.trajectory_id
  if rid in existing:continue
  c=lookup[rid];odb=root/'abaqus'/'formal_v1'/'runs'/rid/(rid+'.odb')
  rows.append({'run_id':rid,'date':'2026-12-24','purpose':'formal v1.0 '+split+' '+r.family,'model':'single FCC Cu C3D8','software':'Abaqus Standard 2024','compiler':'precompiled original Oxford UMAT shared library','cpus':'1','status':'completed quality_pass='+str(bool(r.quality_pass)),'increments':str(int(r.accepted_states)),'global_iterations':str(int(r.abaqus_global_iterations)),'cutbacks':str(int(r.abaqus_cutbacks)),'errors':str(int(r.abaqus_errors)),'total_cpu_time_s':str(float(r.abaqus_total_cpu_time_s)),'wallclock_time_s':str(float(r.abaqus_wallclock_time_s)),'memory_peak_reported_gb':str(float(r.abaqus_memory_peak_reported_gb)),'odb_sha256':sha(odb),'notes':f'{split}; orientation={r.orientation_id}; duration={r.duration_s}s; path_trace_max_abs_F_error={r.path_trace_max_abs_F_error:.3g}'});count+=1
with lp.open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
files=[root/'data_raw'/'formal_v1'/'validation'/'validation_dataset_v1.h5',root/'data_raw'/'formal_v1'/'calibration'/'calibration_dataset_v1.h5',out/'validation_index.csv',out/'calibration_index.csv',out/'validation_summary.json',out/'calibration_summary.json',out/'val_cal_quality.png',out/'normalizer_transform_check.json',out/'val_cal_worker_results.json',out/'val_cal_extraction_results.json']
manifest={'week':'6','dataset_version':'formal_v1.0','splits_generated':['validation','calibration'],'n_trajectories':320,'files':[{'path':str(q),'size_bytes':q.stat().st_size,'sha256':sha(q)} for q in files]}
(out/'week6_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print('new_ledger_rows',count,'ledger_total',len(rows),'manifest_files',len(files))
