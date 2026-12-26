# -*- coding: utf-8 -*-
"""Extract a general single-C3D8 pilot ODB using Abaqus Python."""
from __future__ import print_function
import argparse, hashlib, json, os, sys
import numpy as np
from odbAccess import openOdb

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def ip_array(fo, ncomp=None, name=''):
    vals = list(fo.values)
    if len(vals) != 8:
        raise RuntimeError('%s expected 8 IPs got %d' % (name, len(vals)))
    paired = []
    for v in vals:
        ip = v.integrationPoint
        if isinstance(ip, (tuple, list)): ip = int(ip[0])
        paired.append((int(ip), v))
    paired.sort(key=lambda x: x[0])
    if [x[0] for x in paired] != list(range(1, 9)):
        raise RuntimeError('%s unexpected IP labels' % name)
    if ncomp is None:
        return np.asarray([float(x[1].data) for x in paired], dtype=np.float64)
    return np.asarray([list(map(float, x[1].data)) for x in paired], dtype=np.float64)

def mises(s):
    s11,s22,s33,s12,s13,s23=s.T
    return np.sqrt(0.5*((s11-s22)**2+(s22-s33)**2+(s33-s11)**2)+3.0*(s12**2+s13**2+s23**2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--odb', required=True)
    ap.add_argument('--out-npz', required=True)
    ap.add_argument('--out-json', required=True)
    args=ap.parse_args()
    odb=openOdb(path=args.odb, readOnly=True)
    try:
        step_name=list(odb.steps.keys())[0]
        step=odb.steps[step_name]; frames=step.frames; nfr=len(frames)
        inst=list(odb.rootAssembly.instances.values())[0]
        if len(inst.elements)!=1 or inst.elements[0].type!='C3D8':
            raise RuntimeError('expected one C3D8, got %d %s' % (len(inst.elements), inst.elements[0].type))
        stress=np.empty((nfr,8,6),np.float32); le=np.empty((nfr,8,6),np.float32)
        pe=np.empty((nfr,8,6),np.float32); peeq=np.empty((nfr,8),np.float32)
        sdv=np.empty((nfr,8,12),np.float32); time=np.empty(nfr,float)
        for j,frame in enumerate(frames):
            time[j]=float(frame.frameValue); fo=frame.fieldOutputs
            stress[j]=ip_array(fo['S'],6,'S'); le[j]=ip_array(fo['LE'],6,'LE')
            pe[j]=ip_array(fo['PE'],6,'PE'); peeq[j]=ip_array(fo['PEEQ'],None,'PEEQ')
            for k in range(12): sdv[j,:,k]=ip_array(fo['SDV%d'%(k+1)],None,'SDV%d'%(k+1))
        mises_ip=mises(stress.reshape(-1,6)).reshape(nfr,8)
        regions=[]
        for rk in sorted(step.historyRegions.keys()):
            outs=step.historyRegions[rk].historyOutputs
            if 'RF1' in outs and 'U1' in outs:
                d={}
                for key in ['RF1','U1','RF2','U2','RF3','U3']:
                    if key in outs:
                        d[key]=np.asarray([float(x[1]) for x in outs[key].data],float)
                if len(d)!=6 or any(len(v)!=nfr for v in d.values()):
                    raise RuntimeError('incomplete history for %s'%rk)
                regions.append((rk,d))
        if len(regions)!=8: raise RuntimeError('expected 8 node history regions got %d'%len(regions))
        rf=np.stack([np.stack([d['RF1'],d['RF2'],d['RF3']],axis=1) for _,d in regions],axis=1)
        u=np.stack([np.stack([d['U1'],d['U2'],d['U3']],axis=1) for _,d in regions],axis=1)
        out=args.out_npz
        if not os.path.isdir(os.path.dirname(out)): os.makedirs(os.path.dirname(out))
        np.savez_compressed(out,time=time.astype(np.float64),stress_ip=stress,stress_mean=stress.mean(axis=1),
            log_strain_ip=le,log_strain_mean=le.mean(axis=1),plastic_strain_ip=pe,
            plastic_strain_mean=pe.mean(axis=1),peeq_ip=peeq,peeq_mean=peeq.mean(axis=1),
            sdv_ip=sdv,sdv_mean=sdv.mean(axis=1),mises_ip=mises_ip,mises_mean_ip=mises_ip.mean(axis=1),
            RF_node=rf,U_node=u,RF_sum=rf.sum(axis=1),U_mean=u.mean(axis=1),
            region_names=np.asarray([rk for rk,_ in regions]))
        finite=all(np.isfinite(a).all() for a in [stress,le,pe,peeq,sdv,rf,u])
        meta={'source_odb':args.odb,'source_odb_sha256':sha256(args.odb),'step':step_name,'frames':nfr,
              'nodes':8,'elements':1,'element_type':'C3D8','integration_points':8,
              'time_first':float(time[0]),'time_last':float(time[-1]),'all_finite':bool(finite),
              'final':{'stress_mean':[float(x) for x in stress[-1].mean(axis=0)],
                       'log_strain_mean':[float(x) for x in le[-1].mean(axis=0)],
                       'mises_mean_ip':float(mises_ip[-1].mean()),'mises_max_ip':float(mises_ip[-1].max()),
                       'max_abs_sdv':float(np.abs(sdv[-1]).max()),'mean_abs_sdv':float(np.abs(sdv[-1]).mean()),
                       'RF_sum':[float(x) for x in rf.sum(axis=1)[-1]],
                       'U_mean':[float(x) for x in u.mean(axis=1)[-1]],
                       'max_abs_builtin_PE':float(np.abs(pe).max()),'max_builtin_PEEQ':float(peeq.max())},
              'units_note':'Stress follows UMAT MPa elastic constants; strain and SDV are dimensionless; forces use Abaqus model units.'}
        if not os.path.isdir(os.path.dirname(args.out_json)): os.makedirs(os.path.dirname(args.out_json))
        with open(args.out_json,'w') as f: json.dump(meta,f,indent=2,sort_keys=True)
        print(json.dumps(meta,indent=2,sort_keys=True))
    finally:
        odb.close()

if __name__=='__main__':
    main()

