from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(r'D:\lunwen')
OUT=ROOT/'results'/'baseline_single'
df=pd.read_csv(OUT/'stress_strain.csv')
z=np.load(OUT/'sdv_history.npz')
eps=df['LE11'].to_numpy(float); stress=df['S11'].to_numpy(float); mises=df['S_Mises_from_mean'].to_numpy(float)
E1=float(stress[1]/eps[1]); E2=float((stress[2]-stress[1])/(eps[2]-eps[1]))
C11,C12=170000.0,124000.0
E001=float((C11-C12)*(C11+2*C12)/(C11+C12))
elastic=E2*eps
positive=elastic>0
rel_dev=np.full_like(elastic,np.nan)
rel_dev[positive]=(elastic[positive]-stress[positive])/elastic[positive]
slip_threshold=1e-8
mac_yield_idx=int(np.nanargmax(rel_dev>0.05)); first_slip_idx=int(np.argmax(np.max(np.abs(z['sdv_mean']),axis=1)>slip_threshold))
slope,intercept=np.polyfit(eps[8:],stress[8:],1); pred=slope*eps[8:]+intercept
r2=float(1-np.sum((stress[8:]-pred)**2)/np.sum((stress[8:]-stress[8:].mean())**2))
area=np.exp(df['LE22'].to_numpy(float)+df['LE33'].to_numpy(float))
force_pred=stress*area; rf=df['RF1_history_sum'].to_numpy(float)
mask=rf>1e-9
force_rel=np.abs(force_pred[mask]-rf[mask])/rf[mask]
sdv=z['sdv_mean']; active=[i+1 for i in range(12) if abs(sdv[-1,i])>slip_threshold]
metrics={
 'frames':int(len(df)),'significant_slip_threshold':slip_threshold,'time_first':float(df.time.iloc[0]),'time_last':float(df.time.iloc[-1]),
 'strain_LE11_first':float(eps[0]),'strain_LE11_last':float(eps[-1]),
 'initial_increment_modulus_frame1_MPa':E1,'initial_increment_modulus_frame2_MPa':E2,
 'fcc_Cu_theoretical_E001_MPa':E001,'relative_difference_from_theory':float((E2-E001)/E001),
 'first_detectable_slip_frame':int(first_slip_idx),'first_detectable_slip_strain_LE11':float(eps[first_slip_idx]),
 'first_detectable_slip_stress_S11_MPa':float(stress[first_slip_idx]),'first_detectable_max_abs_SDV':float(np.max(np.abs(sdv[first_slip_idx]))),
 'macroscopic_yield_criterion':'first frame with stress more than 5% below initial elastic predictor E2*LE11',
 'apparent_yield_frame':mac_yield_idx,'apparent_yield_strain_LE11':float(eps[mac_yield_idx]),
 'apparent_yield_stress_S11_MPa':float(stress[mac_yield_idx]),'apparent_yield_deviation_fraction':float(rel_dev[mac_yield_idx]),
 'final_S11_MPa':float(stress[-1]),'final_S_Mises_MPa':float(mises[-1]),'final_LE11':float(eps[-1]),
 'final_LE22':float(df.LE22.iloc[-1]),'final_LE33':float(df.LE33.iloc[-1]),
 'stress_increase_from_apparent_yield_to_final_MPa':float(stress[-1]-stress[mac_yield_idx]),
 'hardening_slope_frames_8_to_25_MPa':float(slope),'hardening_linear_intercept_MPa':float(intercept),'hardening_linear_R2':r2,
 'active_slip_systems_final':active,'final_abs_SDV_active':float(abs(sdv[-1,active[0]-1])),'inactive_slip_systems_final':[i for i in range(1,13) if i not in active],
 'max_SDV_variation_across_integration_points':float(z['sdv_ip_std'].max()),'max_stress_S11_range_across_integration_points_MPa':float(np.ptp(z['stress_all'][:,:,0],axis=1).max()),
 'max_relative_reaction_force_consistency_error':float(force_rel.max()),'final_reaction_force_sum':float(rf[-1]),'final_cauchy_stress_times_current_area':float(force_pred[-1]),
 'builtin_PE_max_abs':float(np.abs(df[[c for c in df.columns if c.startswith('PE') and c not in ('PEEQ',)]].to_numpy()).max()),
 'builtin_PEEQ_max':float(df.PEEQ.max()),'all_finite':bool(np.isfinite(df.select_dtypes(include=[np.number]).to_numpy()).all()),
}
(OUT/'baseline_metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')

plt.rcParams.update({'font.size':10,'axes.linewidth':0.9})
fig,axs=plt.subplots(2,1,figsize=(7.2,7.4),gridspec_kw={'height_ratios':[1.35,1]},sharex=True)
ax=axs[0]
ax.plot(eps*100,stress,color='#1f4e79',lw=2.2,marker='o',ms=3.4,label=r'Cauchy stress $S_{11}$')
ax.plot(eps*100,mises,color='#d97706',lw=1.3,ls='--',label='von Mises from mean stress')
ax.axvspan(eps[first_slip_idx]*100,eps[mac_yield_idx]*100,color='#9ca3af',alpha=.22,label='elastic–viscoplastic transition')
ax.axhline(stress[mac_yield_idx],color='gray',lw=.8,ls=':')
ax.annotate('Apparent yielding\n%.1f–%.1f MPa'%(stress[first_slip_idx],stress[mac_yield_idx]),xy=(eps[mac_yield_idx]*100,stress[mac_yield_idx]),xytext=(3.7,105),arrowprops={'arrowstyle':'->','lw':.8},fontsize=9)
ax.set_ylabel('Stress (MPa)'); ax.grid(alpha=.22); ax.legend(frameon=False,loc='lower right')
ax.set_title('FCC Cu single element: verified crystal-plasticity baseline')
ax.text(.015,.95,'Initial modulus = %.2f GPa\nTheory along [001] = %.2f GPa'%(E2/1000,E001/1000),transform=ax.transAxes,va='top',fontsize=9,bbox={'boxstyle':'round,pad=.35','fc':'white','ec':'#bbbbbb','alpha':.9})
ax=axs[1]
abs_sdv=np.abs(sdv)
for i in range(12):
 if i+1 in active:
  ax.plot(eps*100,abs_sdv[:,i],lw=1.6,label='SDV%d'%(i+1))
 else:
  ax.plot(eps*100,abs_sdv[:,i],lw=.8,ls=':',alpha=.55)
ax.set_xlabel(r'Axial logarithmic strain $LE_{11}$ (%)'); ax.set_ylabel('Cumulative slip magnitude')
ax.grid(alpha=.22); ax.legend(frameon=False,ncol=4,fontsize=8,loc='upper left')
ax.text(.98,.06,'Active systems: '+', '.join(map(str,active)),transform=ax.transAxes,ha='right',fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT/'stress_strain.png',dpi=300); fig.savefig(OUT/'stress_strain.pdf')
print(json.dumps(metrics,indent=2,ensure_ascii=False))

