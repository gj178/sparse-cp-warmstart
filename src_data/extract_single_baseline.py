# -*- coding: utf-8 -*-
"""Extract the verified single-element CPFE baseline using Abaqus Python."""
from __future__ import print_function
import argparse, csv, hashlib, json, os
import numpy as np
from odbAccess import openOdb

DEFAULT_ODB = r"D:\lunwen\abaqus\compile_check\tuesday_compile_check_ready.odb"
DEFAULT_OUT = r"D:\lunwen\results\baseline_single"

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--odb', default=DEFAULT_ODB)
    ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()
    if not os.path.isdir(args.out): os.makedirs(args.out)
    odb = openOdb(path=args.odb, readOnly=True)
    try:
        step = odb.steps['UNIAXIAL-TENSION']
        frames = step.frames
        nfr = len(frames)
        stress_all = np.empty((nfr, 8, 6), dtype=np.float32)
        le_all = np.empty((nfr, 8, 6), dtype=np.float32)
        pe_all = np.empty((nfr, 8, 6), dtype=np.float32)
        peeq_all = np.empty((nfr, 8), dtype=np.float32)
        sdv_all = np.empty((nfr, 8, 12), dtype=np.float32)
        time = np.empty(nfr, dtype=np.float64)

        def ip_array(fo, ncomp=None, name=''):
            vals = list(fo.values)
            if len(vals) != 8:
                raise RuntimeError('%s: expected 8 integration points, got %d' % (name, len(vals)))
            paired = []
            for v in vals:
                ip = v.integrationPoint
                if isinstance(ip, (tuple, list)): ip = int(ip[0])
                paired.append((int(ip), v))
            paired.sort(key=lambda x: x[0])
            if [x[0] for x in paired] != list(range(1, 9)):
                raise RuntimeError('%s: integration point labels are %s' % (name, [x[0] for x in paired]))
            if ncomp is None:
                return np.asarray([float(x[1].data) for x in paired], dtype=np.float64)
            return np.asarray([list(map(float, x[1].data)) for x in paired], dtype=np.float64)

        for j, frame in enumerate(frames):
            time[j] = float(frame.frameValue)
            fo = frame.fieldOutputs
            stress_all[j] = ip_array(fo['S'], 6, 'S')
            le_all[j] = ip_array(fo['LE'], 6, 'LE')
            pe_all[j] = ip_array(fo['PE'], 6, 'PE')
            peeq_all[j] = ip_array(fo['PEEQ'], None, 'PEEQ')
            for k in range(12):
                sdv_all[j, :, k] = ip_array(fo['SDV%d' % (k + 1)], None, 'SDV%d' % (k + 1))

        stress_avg = stress_all.mean(axis=1)
        le_avg = le_all.mean(axis=1)
        pe_avg = pe_all.mean(axis=1)
        peeq_avg = peeq_all.mean(axis=1)
        sdv_avg = sdv_all.mean(axis=1)
        sdv_std_ip = sdv_all.std(axis=1)

        # All requested history regions are constrained/loaded right-face nodes.
        rf_regions, u_regions = [], []
        for rk in sorted(step.historyRegions.keys()):
            region = step.historyRegions[rk]
            outs = region.historyOutputs
            if 'RF1' in outs and 'U1' in outs:
                rf_regions.append(np.asarray([float(x[1]) for x in outs['RF1'].data], dtype=np.float64))
                u_regions.append(np.asarray([float(x[1]) for x in outs['U1'].data], dtype=np.float64))
        if not rf_regions: raise RuntimeError('No RF1/U1 history regions found')
        rf_regions = np.vstack(rf_regions)
        u_regions = np.vstack(u_regions)
        if rf_regions.shape[1] != nfr: raise RuntimeError('History length differs from frame count')
        rf1_sum = rf_regions.sum(axis=0)
        u1_mean = u_regions.mean(axis=0)
        rf1_node_spread = rf_regions.max(axis=0) - rf_regions.min(axis=0)

        stress_names = ['S11','S22','S33','S12','S13','S23']
        strain_names = ['LE11','LE22','LE33','LE12','LE13','LE23']
        # von Mises from volume/integration-point-averaged stress tensor.
        s11,s22,s33,s12,s13,s23 = stress_avg.T
        mises_avg = np.sqrt(0.5*((s11-s22)**2+(s22-s33)**2+(s33-s11)**2) + 3.0*(s12**2+s13**2+s23**2))

        np.savez_compressed(os.path.join(args.out, 'sdv_history.npz'),
            time=time, sdv_mean=sdv_avg, sdv_all=sdv_all, sdv_ip_std=sdv_std_ip,
            stress_mean=stress_avg, stress_all=stress_all, log_strain_mean=le_avg,
            log_strain_all=le_all, plastic_strain_mean=pe_avg, peeq_mean=peeq_avg,
            mises_from_mean_stress=mises_avg, rf1_history_sum=rf1_sum,
            u1_history_mean=u1_mean)

        cols = ['frame','time']
        cols += stress_names + ['S_Mises_from_mean']
        cols += strain_names
        cols += ['PE11','PE22','PE33','PE12','PE13','PE23','PEEQ']
        cols += ['SDV%d' % i for i in range(1,13)]
        cols += ['RF1_history_sum','U1_history_mean']
        with open(os.path.join(args.out, 'stress_strain.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(cols)
            for j in range(nfr):
                row = [j, time[j]] + list(stress_avg[j]) + [mises_avg[j]] + list(le_avg[j]) + list(pe_avg[j]) + [peeq_avg[j]] + list(sdv_avg[j]) + [rf1_sum[j],u1_mean[j]]
                w.writerow(['%.10g' % x for x in row])

        legend_src = r'D:\lunwen\temp\STATEV_legend.txt'
        legend_lines = []
        if os.path.isfile(legend_src):
            with open(legend_src, 'r') as f: legend_lines = [x.strip() for x in f if x.strip()]
            with open(os.path.join(args.out, 'STATEV_legend.txt'), 'w') as f: f.write('\n'.join(legend_lines) + '\n')

        finite_arrays = ['stress_mean','log_strain_mean','plastic_strain_mean','peeq_mean','sdv_mean','mises_from_mean_stress','rf1_history_sum','u1_history_mean']
        finite = {'stress_mean': bool(np.isfinite(stress_avg).all()), 'log_strain_mean': bool(np.isfinite(le_avg).all()), 'plastic_strain_mean': bool(np.isfinite(pe_avg).all()), 'peeq_mean': bool(np.isfinite(peeq_avg).all()), 'sdv_mean': bool(np.isfinite(sdv_avg).all()), 'mises_from_mean_stress': bool(np.isfinite(mises_avg).all()), 'rf1_history_sum': bool(np.isfinite(rf1_sum).all()), 'u1_history_mean': bool(np.isfinite(u1_mean).all())}
        meta = {
            'source_odb': args.odb, 'source_odb_sha256': sha256(args.odb), 'abaqus_version': str(odb._version) if hasattr(odb, '_version') else 'unknown',
            'step': 'UNIAXIAL-TENSION', 'frames': nfr, 'elements': 1, 'nodes': 8, 'element_type': 'C3D8', 'integration_points': 8,
            'time': {'first': float(time[0]), 'last': float(time[-1])},
            'outputs_available': sorted(list(frames[-1].fieldOutputs.keys())),
            'stress_components': stress_names, 'strain_components': strain_names,
            'sdv_mapping': {('SDV%d' % i): (legend_lines[i-1] if i <= len(legend_lines) else 'unknown') for i in range(1,13)},
            'all_finite': finite, 'history_regions': sorted(list(step.historyRegions.keys())),
            'max_history_rf1_node_spread': float(rf1_node_spread.max()),
            'final': {
                'stress_mean_MPa': dict(zip(stress_names, map(float, stress_avg[-1]))),
                'mises_from_mean_stress_MPa': float(mises_avg[-1]), 'log_strain_mean': dict(zip(strain_names, map(float, le_avg[-1]))),
                'sdv_mean': dict(('SDV%d' % (i+1), float(sdv_avg[-1,i])) for i in range(12)),
                'rf1_history_sum': float(rf1_sum[-1]), 'u1_history_mean': float(u1_mean[-1]),
                'builtin_PE_max_abs': float(np.abs(pe_avg).max()), 'builtin_PEEQ_max': float(peeq_avg.max()),
            },
            'units_note': 'Stress is in the model stress unit consistent with the UMAT MPa elastic constants; strain and cumulative slip are dimensionless. Reaction force uses the Abaqus model force unit.'
        }
        with open(os.path.join(args.out, 'extraction_metadata.json'), 'w') as f: json.dump(meta, f, indent=2, sort_keys=True)
        print(json.dumps(meta, indent=2, sort_keys=True))
    finally:
        odb.close()

if __name__ == '__main__':
    main()



