# -*- coding: utf-8 -*-
"""Extract the verified seven-grain CPFE baseline using Abaqus Python."""
from __future__ import print_function
import argparse, csv, hashlib, json, os
import numpy as np
from odbAccess import openOdb

DEFAULT_ODB=r'D:\lunwen\abaqus\baseline_7grain\baseline_7grain_20261224.odb'
DEFAULT_OUT=r'D:\lunwen\results\baseline_7grain'

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  while True:
   b=f.read(1024*1024)
   if not b: break
   h.update(b)
 return h.hexdigest()

def mises(s):
 s11,s22,s33,s12,s13,s23=s.T
 return np.sqrt(0.5*((s11-s22)**2+(s22-s33)**2+(s33-s11)**2)+3.0*(s12**2+s13**2+s23**2))

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--odb',default=DEFAULT_ODB); ap.add_argument('--out',default=DEFAULT_OUT); args=ap.parse_args()
 if not os.path.isdir(args.out): os.makedirs(args.out)
 odb=openOdb(path=args.odb,readOnly=True)
 try:
  step=odb.steps['Loading']; frames=step.frames; nfr=len(frames)
  inst=odb.rootAssembly.instances['DREAM3D-1']; nel=len(inst.elements); nip=8; npt=nel*nip
  grain_names=['GRAIN-%d'%i for i in range(1,8)]
  elements_by_grain={g:[int(e.label) for e in inst.elementSets[g].elements] for g in grain_names}
  time=np.empty(nfr,float); stress_mean=np.empty((nfr,6),np.float32); le_mean=np.empty((nfr,6),np.float32)
  pe_mean=np.empty((nfr,6),np.float32); peeq_max=np.empty(nfr,np.float32)
  point_mises=np.empty((nfr,npt),np.float32); sdv_points=np.empty((nfr,npt,12),np.float32)
  macro_sdv_mean=np.empty((nfr,12),np.float32); local_stats=[]
  grain_s11=np.empty((nfr,7),np.float32); grain_mises=np.empty((nfr,7),np.float32); grain_abs_slip=np.empty((nfr,7),np.float32)
  labels=None; last_stress=None; last_le=None; last_pe=None
  for j,frame in enumerate(frames):
   time[j]=float(frame.frameValue); fo=frame.fieldOutputs
   bs=fo['S'].bulkDataBlocks[0]; b=bs.data
   if b.shape!=(npt,6): raise RuntimeError('Unexpected S shape %s'%(b.shape,))
   if labels is None:
    labels=np.asarray(bs.elementLabels,dtype=np.int32)
    if len(labels)!=npt: raise RuntimeError('Unexpected element label count %d'%len(labels))
    grain_masks={g:np.isin(labels,np.asarray(elements_by_grain[g],dtype=np.int32)) for g in grain_names}
   stress_mean[j]=b.mean(axis=0); pm=mises(b); point_mises[j]=pm
   b_le=fo['LE'].bulkDataBlocks[0].data; le_mean[j]=b_le.mean(axis=0)
   b_pe=fo['PE'].bulkDataBlocks[0].data; pe_mean[j]=b_pe.mean(axis=0)
   last_stress=b.copy(); last_le=b_le.copy(); last_pe=b_pe.copy()
   peeq=fo['PEEQ'].bulkDataBlocks[0].data.reshape(-1); peeq_max[j]=float(peeq.max())
   for k in range(12): sdv_points[j,:,k]=fo['SDV%d'%(k+1)].bulkDataBlocks[0].data.reshape(-1)
   abs_slip=np.abs(sdv_points[j]); macro_sdv_mean[j]=sdv_points[j].mean(axis=0)
   for gi,g in enumerate(grain_names):
    m=grain_masks[g]; grain_s11[j,gi]=float(b[m,0].mean()); grain_mises[j,gi]=float(pm[m].mean()); grain_abs_slip[j,gi]=float(abs_slip[m].mean())
   q=np.percentile(pm,[1,5,50,95,99]); local_stats.append([j,time[j],float(pm.mean()),float(pm.std()),float(pm.min()),*map(float,q),float(pm.max()),float(b[:,0].mean()),float(b[:,0].min()),float(b[:,0].max()),float(abs_slip.mean(axis=1).mean()),float(abs_slip.max())])
  # Reaction histories: all requested loaded-face nodes.
  rf=[]; u=[]
  for rk in sorted(step.historyRegions.keys()):
   outs=step.historyRegions[rk].historyOutputs
   if 'RF1' in outs and 'U1' in outs:
    rf.append([float(x[1]) for x in outs['RF1'].data]); u.append([float(x[1]) for x in outs['U1'].data])
  rf=np.asarray(rf,float); u=np.asarray(u,float)
  if rf.shape[1]!=nfr: raise RuntimeError('History length mismatch')
  rf_sum=rf.sum(axis=0); u_mean=u.mean(axis=0); u_spread=u.max(axis=0)-u.min(axis=0)
  mises_macro=mises(stress_mean.astype(float)); mises_mean_point=point_mises.mean(axis=1)
  np.savez_compressed(os.path.join(args.out,'field_history.npz'),time=time,stress_mean=stress_mean,log_strain_mean=le_mean,plastic_strain_mean=pe_mean,peeq_max=peeq_max,pointwise_mises=point_mises,sdv_point_values=sdv_points,macro_sdv_mean=macro_sdv_mean,grain_names=np.asarray(grain_names),grain_mean_S11=grain_s11,grain_mean_mises=grain_mises,grain_mean_abs_slip=grain_abs_slip,rf1_by_region=rf,u1_by_region=u,rf1_sum=rf_sum,u1_mean=u_mean,element_labels=labels)
  # Save compact final snapshot separately for convenient local-field analysis.
  np.savez_compressed(os.path.join(args.out,'final_point_fields.npz'),element_labels=labels,final_stress=last_stress,final_log_strain=last_le,final_plastic_strain=last_pe,final_pointwise_mises=point_mises[-1],final_sdv=sdv_points[-1],grain_names=np.asarray(grain_names),grain_mean_S11=grain_s11[-1],grain_mean_mises=grain_mises[-1],grain_mean_abs_slip=grain_abs_slip[-1])
  with open(os.path.join(args.out,'macro_response.csv'),'w',newline='') as f:
   w=csv.writer(f); cols=['frame','time','U1_mean','RF1_sum']+['S_mean_%d'%i for i in range(1,7)]+['Mises_from_mean_stress','Mises_mean_over_points']+['LE_mean_%d'%i for i in range(1,7)]+['SDV%d_mean'%i for i in range(1,13)]
   w.writerow(cols)
   for j in range(nfr): w.writerow(['%.10g'%x for x in [j,time[j],u_mean[j],rf_sum[j]]+list(stress_mean[j])+[mises_macro[j],mises_mean_point[j]]+list(le_mean[j])+list(macro_sdv_mean[j])])
  with open(os.path.join(args.out,'local_field_stats.csv'),'w',newline='') as f:
   w=csv.writer(f); w.writerow(['frame','time','mises_mean','mises_std','mises_min','mises_p01','mises_p05','mises_p50','mises_p95','mises_p99','mises_max','S11_mean','S11_min','S11_max','mean_pointwise_max_abs_slip','max_pointwise_max_abs_slip']); w.writerows([['%.10g'%x for x in row] for row in local_stats])
  with open(os.path.join(args.out,'grain_evolution.csv'),'w',newline='') as f:
   w=csv.writer(f); w.writerow(['frame','time']+['%s_S11_mean'%g for g in grain_names]+['%s_mises_mean'%g for g in grain_names]+['%s_abs_slip_mean'%g for g in grain_names])
   for j in range(nfr): w.writerow(['%.10g'%x for x in [j,time[j]]+list(grain_s11[j])+list(grain_mises[j])+list(grain_abs_slip[j])])
  meta={'source_odb':args.odb,'source_odb_sha256':sha256(args.odb),'step':'Loading','frames':nfr,'elements':nel,'nodes':len(inst.nodes),'integration_points':npt,'element_type':'C3D8','grains':{g:len(elements_by_grain[g]) for g in grain_names},'time_first':float(time[0]),'time_last':float(time[-1]),'history_region_count':len(rf),'all_finite':bool(np.isfinite(stress_mean).all() and np.isfinite(le_mean).all() and np.isfinite(point_mises).all() and np.isfinite(sdv_points).all() and np.isfinite(rf_sum).all()),'builtin_PE_max_abs':float(np.abs(pe_mean).max()),'builtin_PEEQ_max':float(peeq_max.max()),'final':{'U1_mean':float(u_mean[-1]),'U1_spread_across_regions':float(u_spread[-1]),'RF1_sum':float(rf_sum[-1]),'S_mean':[float(x) for x in stress_mean[-1]],'LE_mean':[float(x) for x in le_mean[-1]],'Mises_mean_from_mean_stress':float(mises_macro[-1]),'Mises_mean_pointwise':float(mises_mean_point[-1]),'pointwise_Mises_min':float(point_mises[-1].min()),'pointwise_Mises_p50':float(np.percentile(point_mises[-1],50)),'pointwise_Mises_p95':float(np.percentile(point_mises[-1],95)),'pointwise_Mises_p99':float(np.percentile(point_mises[-1],99)),'pointwise_Mises_max':float(point_mises[-1].max()),'max_abs_SDV_any_point':float(np.abs(sdv_points[-1]).max()),'mean_abs_SDV':float(np.abs(sdv_points[-1]).mean()),'grain_S11_mean':dict(zip(grain_names,map(float,grain_s11[-1]))),'grain_mises_mean':dict(zip(grain_names,map(float,grain_mises[-1]))),'grain_abs_slip_mean':dict(zip(grain_names,map(float,grain_abs_slip[-1])))},'units_note':'Stress unit follows UMAT MPa constants; strain and SDV dimensionless; RF uses model force unit.'}
  with open(os.path.join(args.out,'extraction_metadata.json'),'w') as f: json.dump(meta,f,indent=2,sort_keys=True)
  print(json.dumps(meta,indent=2,sort_keys=True))
 finally: odb.close()
if __name__=='__main__': main()

