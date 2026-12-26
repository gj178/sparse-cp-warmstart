from pathlib import Path
import json,hashlib
root=Path(r'D:\lunwen');out=root/'results'/'week7'
m=json.loads((out/'baseline_metrics.json').read_text());rows=[]
for name,r in m['models'].items():
 v=r['validation_full_rollout'];rows.append({'model':name,'kind':r['kind'],'parameters':r['parameters'],'best_epoch':r['best_epoch'],'train_elapsed_s':round(r['elapsed_s'],3),'val_component_rmse_MPa':v['overall_component_rmse_MPa'],'val_component_mae_MPa':v['overall_component_mae_MPa'],'val_mises_rmse_MPa':v['mises_rmse_MPa'],'val_mises_r2':v['mises_r2'],'seed':m['seed'],'selection_split':'validation','train_split':'train','calibration_used':False,'test_used':False})
import csv
with (out/'model_runs.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[root/'src_model'/'train_baselines_week7.py',root/'src_model'/'analyze_week7_baselines.py',root/'models'/'week7'/'mlp_baseline.pt',root/'models'/'week7'/'gru_baseline.pt',out/'baseline_metrics.json',out/'baseline_by_family.csv',out/'model_runs.csv',out/'baseline_learning_and_errors.png',out/'small_sample_overfit_smoke.json']
manifest={'week':'7','files':[{'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in files]};(out/'week7_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(rows)
