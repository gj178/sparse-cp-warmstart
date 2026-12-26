from pathlib import Path
import csv,hashlib,json,pandas as pd
root=Path(r'D:\lunwen'); out=root/'results'/'week5'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
idx=pd.read_csv(out/'formal_train_index.csv'); man=json.loads((root/'configs'/'formal_manifest_v1.json').read_text())['trajectories']; m={x['trajectory_id']:x for x in man if x['split']=='train'}
lp=root/'runs'/'experiment_ledger.csv'
with lp.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f)); fields=list(rows[0].keys()); existing={x['run_id'] for x in rows}
count=0
for _,r in idx.iterrows():
 rid=r.trajectory_id
 if rid in existing: continue
 c=m[rid]; odb=root/'abaqus'/'formal_v1'/'runs'/rid/(rid+'.odb')
 rows.append({'run_id':rid,'date':'2026-12-24','purpose':'formal v1.0 train '+r.family,'model':'single FCC Cu C3D8','software':'Abaqus Standard 2024','compiler':'precompiled original Oxford UMAT shared library','cpus':'1','status':'completed quality_pass='+str(bool(r.quality_pass)),'increments':str(int(r.accepted_states)),'global_iterations':str(int(r.abaqus_global_iterations)),'cutbacks':str(int(r.abaqus_cutbacks)),'errors':str(int(r.abaqus_errors)),'total_cpu_time_s':str(float(r.abaqus_total_cpu_time_s)),'wallclock_time_s':str(float(r.abaqus_wallclock_time_s)),'memory_peak_reported_gb':str(float(r.abaqus_memory_peak_reported_gb)),'odb_sha256':sha(odb),'notes':f'formal train; orientation={r.orientation_id}; duration={r.duration_s}s; path_trace_max_abs_F_error={r.path_trace_max_abs_F_error:.3g}; not pilot'})
 count+=1
with lp.open('w',encoding='utf-8',newline='') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
files=[root/'abaqus'/'compiled_oracle'/'standardU.dll',root/'results'/'week5'/'library_check'/'comparison.json',root/'data_raw'/'formal_v1'/'train'/'training_dataset_v1.h5',root/'data_processed'/'formal_v1'/'train_only_normalizer_v1.json',root/'data_processed'/'formal_v1'/'train_only_normalizer_v1_report.json',out/'formal_train_index.csv',out/'formal_train_family_summary.csv',out/'formal_train_summary.json',out/'formal_train_quality.png',out/'train_worker_results.json']
manifest={'week':'5','dataset_version':'formal_v1.0','split_generated':'train','n_trajectories':640,'files':[{'path':str(q),'size_bytes':q.stat().st_size,'sha256':sha(q)} for q in files]}
(out/'week5_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('ledger_new_rows',count,'ledger_total',len(rows),'manifest_files',len(files))
