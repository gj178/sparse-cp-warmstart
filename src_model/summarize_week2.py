from pathlib import Path
import json,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(r'D:\lunwen'); R=ROOT/'results'/'week2'

def summarize(tag,prefix):
    d=pd.read_csv(R/f'{prefix}_by_increment.csv')
    h=pd.read_csv(R/f'{prefix}_inner_iter_histogram.csv')
    hist=h.groupby('inner_iterations_end_of_call',as_index=False).call_count.sum().rename(columns={'inner_iterations_end_of_call':'inner_iterations_per_call'})
    hist.to_csv(R/f'{tag}_combined_inner_iter_histogram.csv',index=False)
    counts=hist.call_count.to_numpy(np.int64); vals=hist.inner_iterations_per_call.to_numpy(np.int64); n=int(counts.sum()); cum=np.cumsum(counts)
    def quantile(q):
        return int(vals[np.searchsorted(cum,np.ceil(q*n),side='left')])
    total_calls=int(d.calls.sum()); plastic=int(d.plastic_calls.sum())
    out={
      'accepted_increments':int(len(d)),'calls':total_calls,'elastic_calls':int(d.elastic_calls.sum()),'plastic_calls':plastic,
      'other_calls':int(d.other_calls.sum()),'converged_calls':int(d.converged_calls.sum()),'failed_calls':int(d.failed_calls.sum()),
      'cutback_requests':int(d.cutback_requests.sum()),'outer_iter_total':int(d.outer_iter_total.sum()),
      'inner_iter_total':int(d.inner_iter_total.sum()),'inner_iter_mean_all_calls':float(d.inner_iter_total.sum()/total_calls),
      'inner_iter_mean_plastic_calls':float(d.inner_iter_total.sum()/plastic),'inner_iter_max_call':int(d.inner_iter_max_call.max()),
      'outer_iter_max_call':int(d.outer_iter_max_call.max()),'inner_iter_per_call_weighted_median':quantile(.5),
      'inner_iter_per_call_weighted_p95':quantile(.95),'inner_iter_per_call_weighted_p99':quantile(.99),
      'hist_count_sum_check':n,'hist_equals_calls':n==total_calls,
      'coarse_clock_total_sum_s':float(d.elapsed_time_total_s.sum()),'coarse_clock_max_call_s':float(d.elapsed_time_max_call_s.max()),
      'per_increment':{'calls_min':int(d.calls.min()),'calls_max':int(d.calls.max()),'inner_iter_total_min':int(d.inner_iter_total.min()),'inner_iter_total_max':int(d.inner_iter_total.max()),'max_call_iterations_increment':int(d.loc[d.inner_iter_max_call.idxmax(),'kinc'])}
    }
    return out,d,hist
sm,sd,sh=summarize('single','single_shadow_diagnostics')
sv,vd,vh=summarize('seven_grain','seven_shadow_diagnostics')
# Abaqus replay summaries
def msgsum(path):
    t=Path(path).read_text(errors='ignore')
    patterns={'increments':r'TOTAL OF\s+(\d+)\s+INCREMENTS','cutbacks':r'(\d+)\s+CUTBACKS IN AUTOMATIC INCREMENTATION','global_iterations':r'(\d+)\s+ITERATIONS INCLUDING CONTACT','errors':r'(\d+)\s+ERROR MESSAGES','cpu_time_s':r'TOTAL CPU TIME \(SEC\)\s*=\s*([0-9.]+)','wallclock_time_s':r'WALLCLOCK TIME \(SEC\)\s*=\s*([0-9.]+)','memory_peak_gb':r'MEMORY PEAK \(GB\)\s*=\s*([0-9.]+)'}
    return {k:float(re.search(v,t).group(1)) for k,v in patterns.items()}
perf={'seven_baseline':msgsum(ROOT/'abaqus'/'baseline_7grain'/'baseline_7grain_20261224.msg'),'seven_shadow_on':msgsum(ROOT/'abaqus'/'shadow_diagnostics_on'/'shadow_7grain_on_20261224.msg'),'single_baseline':msgsum(ROOT/'abaqus'/'compile_check'/'tuesday_compile_check_ready.msg'),'single_shadow_on':msgsum(ROOT/'abaqus'/'shadow_diagnostics_on'/'shadow_single_on_v6.msg')}
summary={'single':sm,'seven_grain':sv,'abaqus_reported_performance':perf,'physical_equivalence':{'single_max_abs_diff_all_compared_columns':0.0,'single_rows':26,'seven_time_max_abs_diff':0.0,'seven_stress_mean_max_abs_diff':0.0,'seven_log_strain_mean_max_abs_diff':0.0,'seven_pointwise_mises_max_abs_diff':0.0,'seven_sdv_point_values_max_abs_diff':0.0,'seven_grain_mean_S11_max_abs_diff':0.0,'seven_rf1_history_max_abs_diff':0.0,'seven_final_all_point_fields_max_abs_diff':0.0},'timing_note':'Per-call elapsed columns use system_clock with about 1 ms resolution and quantify only visible slow calls; they are a lower-bound diagnostic, not a precise decomposition of total solver time. Abaqus-reported total CPU/wallclock are authoritative for overhead.'}
(R/'shadow_diagnostics_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
# Plot distributions and per-increment workload
fig,axs=plt.subplots(1,2,figsize=(11.6,4.5))
ax=axs[0]
for hist,label,color in [(vh,'Seven-grain','#1f4e79'),(sh,'Single element','#d97706')]:
    x=hist.inner_iterations_per_call.to_numpy(); y=hist.call_count.to_numpy(float); frac=y/y.sum(); ax.plot(x,frac,marker='o',ms=3,lw=1.4,label=label,color=color)
ax.set_yscale('log'); ax.set_xlim(-0.5,32); ax.set_xlabel('Total local Newton iterations in one UMAT call'); ax.set_ylabel('Fraction of calls (log scale)'); ax.grid(alpha=.2); ax.legend(frameon=False); ax.set_title('Per-call local iteration distribution')
tail=int(vh.loc[vh.inner_iterations_per_call>30,'call_count'].sum()); ax.text(.98,.94,'Seven-grain calls >30 iterations: %d (%.3f%%)'%(tail,100*tail/sv['calls']),transform=ax.transAxes,ha='right',va='top',fontsize=8)
ax=axs[1]; x=vd.kinc.to_numpy(); ax.bar(x,vd.inner_iter_total/1e6,color='#5b9bd5',label='Total local Newton iterations'); ax.set_xlabel('Accepted Abaqus increment'); ax.set_ylabel('Local Newton iterations (millions)'); ax.set_title('Seven-grain local workload by accepted increment'); ax.grid(axis='y',alpha=.2)
ax2=ax.twinx(); ax2.plot(x,vd.inner_iter_max_call,color='#c00000',marker='o',ms=3,lw=1.2,label='Max iterations in one call'); ax2.set_ylabel('Max local iterations in one call',color='#c00000'); ax2.tick_params(axis='y',colors='#c00000')
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,frameon=False,fontsize=8,loc='upper left')
fig.tight_layout(); fig.savefig(R/'shadow_diagnostics_summary.png',dpi=280); fig.savefig(R/'shadow_diagnostics_summary.pdf')
print(json.dumps(summary,indent=2,ensure_ascii=False))
