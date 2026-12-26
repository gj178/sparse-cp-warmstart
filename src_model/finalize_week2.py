from pathlib import Path
import csv,hashlib,json
root=Path(r'D:\lunwen'); r=root/'results'/'week2'; job=root/'abaqus'/'shadow_diagnostics_on'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
config={'diagnostic_enabled':True,'diagnostic_mode':'shadow: observe only; sigma0 and all constitutive equations unchanged','changed_files':['diagnostics.f added','OXFORD-UMAT.f call timer and accepted-increment flush','cpsolver.f branch/convergence and local iteration counters'],'counters':{'calls':'UMAT solve calls recorded for initialized material points','elastic_calls':'pure elastic branch','plastic_calls':'CP_Dunne branch','inner_iter_total':'sum of iter returned by Dunne_innerloop (and Hardie backup if enabled) per UMAT call','outer_iter_total':'CP_Dunne outer loop counter','failed_calls':'cpconv==0','cutback_requests':'pnewdt==cutback'},'outputs':['shadow_diagnostics_by_increment.csv','shadow_diagnostics_inner_iter_histogram.csv'],'timer':{'implementation':'Fortran system_clock around solve','resolution_limit':'about 1 ms; zeros for sub-resolution calls; lower-bound only','authoritative_overhead':'Abaqus .msg total CPU and wallclock'}}
(root/'configs'/'shadow_diagnostics.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
ledger=root/'runs'/'experiment_ledger.csv'
with ledger.open('r',encoding='utf-8-sig',newline='') as f:
 reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
existing={x['run_id'] for x in rows}
new=[{'run_id':'shadow_single_on_v6','date':'2026-12-24','purpose':'single-element shadow diagnostics','model':'single FCC Cu C3D8','software':'Abaqus Standard 2024','compiler':'Intel Fortran Classic 2021.13.1','cpus':'1','status':'completed','increments':'25','global_iterations':'27','cutbacks':'1','errors':'0','total_cpu_time_s':'0.60','wallclock_time_s':'0','memory_peak_reported_gb':'1','odb_sha256':sha(job/'shadow_single_on_v6.odb'),'notes':'Diagnostics on; all 26 frames exactly equal first-week single baseline; wallclock reported 0 due rounding'}, {'run_id':'shadow_7grain_on_20261224','date':'2026-12-24','purpose':'seven-grain shadow diagnostics','model':'poly FCC Cu 1000 C3D8 / 7 grains','software':'Abaqus Standard 2024','compiler':'Intel Fortran Classic 2021.13.1','cpus':'1','status':'completed','increments':'22','global_iterations':'79','cutbacks':'4','errors':'0','total_cpu_time_s':'24','wallclock_time_s':'26','memory_peak_reported_gb':'1','odb_sha256':sha(job/'shadow_7grain_on_20261224.odb'),'notes':'Diagnostics on; all arrays exactly equal first-week baseline; 824000 calls and 5268992 local iterations'}]
for x in new:
 if x['run_id'] not in existing: rows.append(x)
with ledger.open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
files=[root/'docs'/'umat_code_map.md',job/'diagnostics.f',job/'OXFORD-UMAT.f',job/'cpsolver.f',r/'single_shadow_diagnostics_by_increment.csv',r/'seven_shadow_diagnostics_by_increment.csv',r/'shadow_diagnostics_summary.json',r/'shadow_diagnostics_summary.png']
manifest={'week':'2','date':'2026-12-24','files':[{'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in files]}
(r/'week2_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('ledger_rows',len(rows),'manifest_files',len(files))
