from __future__ import annotations
import csv, hashlib, json, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import qmc

ROOT=Path(r"D:\lunwen")
SEED=20261224
VERSION="formal_v1.0"

OUT={}
OUT["train"]={"M_tension":120,"M_compression":96,"C_symmetric":128,"B_variable":128,"S_shear":96,"R_rate":72}
OUT["validation"]={"M_tension":30,"M_compression":24,"C_symmetric":32,"B_variable":32,"S_shear":24,"R_rate":18}
OUT["calibration"]={"M_tension":30,"M_compression":24,"C_symmetric":32,"B_variable":32,"S_shear":24,"R_rate":18}
OUT["test_interpolation"]={"M_tension":24,"M_compression":18,"C_symmetric":24,"B_variable":24,"S_shear":18,"R_rate":12}
OUT["test_unseen_orientation"]={"M_tension":24,"M_compression":18,"C_symmetric":24,"B_variable":24,"S_shear":18,"R_rate":12}
OUT["test_unseen_path"]={"N_nonprop":120}
OUT["test_combined_ood"]={"N_nonprop":120}
SPLIT_ROLE={
 "train":"training only","validation":"hyperparameter and early-stopping selection",
 "calibration":"uncertainty/gate calibration only","test_interpolation":"test: new trajectories on training orientation pool and seen family distribution",
 "test_unseen_orientation":"test: four held-out orientation pools not used in training","test_unseen_path":"test: held-out non-proportional family on training orientations",
 "test_combined_ood":"test: held-out orientation pool plus held-out non-proportional family"}
POOL_BY_SPLIT={"train":"train","validation":"validation","calibration":"calibration","test_interpolation":"train","test_unseen_orientation":"test","test_unseen_path":"train","test_combined_ood":"test"}
POOL_SIZES={"train":80,"validation":20,"calibration":20,"test":24}
EXPECTED_SPLITS={"train":640,"validation":160,"calibration":160,"test_interpolation":120,"test_unseen_orientation":120,"test_unseen_path":120,"test_combined_ood":120}

def orientations():
    rows=[]
    def add(euler,source):
        rows.append({"orientation_id":f"OR{len(rows)+1:03d}","phi1_deg":float(euler[0]),"Phi_deg":float(euler[1]),"phi2_deg":float(euler[2]),"sampling_source":source})
    add((0.0,0.0,0.0),"fixed high-symmetry cube start")
    add((0.0,54.7356,45.0),"fixed high-symmetry 111-type candidate")
    sob=qmc.Sobol(d=3,scramble=True,seed=SEED)
    u=sob.random(256)
    # x-z-x Euler parameterization of Haar measure: phi1,phi2 uniform; cos(Phi) uniform.
    for i in range(142):
        add((360*u[i,0],math.degrees(math.acos(1-2*u[i,1])),360*u[i,2]),"scrambled Sobol, Haar-measure Euler parameterization")
    ids=np.array([r["orientation_id"] for r in rows])
    perm=np.random.default_rng(SEED).permutation(len(rows))
    pools={}
    k=0
    for pool,n in POOL_SIZES.items():
        sel=[str(ids[j]) for j in perm[k:k+n]]; k+=n
        for oid in sel: pools[oid]=pool
    for r in rows: r["pool"]=pools[r["orientation_id"]]
    assert Counter(r["pool"] for r in rows)==Counter(POOL_SIZES)
    return rows

def uniaxial(family,rng):
    if family=="M_tension":
        peak=float(rng.uniform(.05,.11)); duration=float(rng.uniform(.5,2.0)); return duration,[0.,1.],[0.,peak]
    if family=="M_compression":
        peak=float(-rng.uniform(.04,.09)); duration=float(rng.uniform(.5,2.0)); return duration,[0.,1.],[0.,peak]
    if family=="C_symmetric":
        n=int(rng.choice([1,2,3])); a=float(rng.uniform(.012,.028)); duration=float(n*rng.uniform(1.5,2.5))
        vals=[]
        for _ in range(n): vals += [0.0,a,0.0,-a,0.0] if not vals else [a,0.0,-a,0.0]
        frac=[i/(len(vals)-1) for i in range(len(vals))]
        return duration,frac,vals
    if family=="B_variable":
        duration=float(rng.uniform(3.0,6.0))
        p1=float(rng.uniform(.025,.05)); p2=float(rng.uniform(.028,.055)); pl=float(rng.uniform(.003,.015))
        nm=float(-rng.uniform(.005,.02)); nd=float(-rng.uniform(.015,.04)); ph=float(rng.uniform(.035,.055))
        vals=[0.,p1,p1,pl,p2,p2,nm,nd,ph,ph,0.]
        steps=rng.uniform(.6,1.4,len(vals)-1); cum=np.cumsum(steps); frac=[0.0]+list(cum/cum[-1])
        return duration,frac,vals
    if family=="R_rate":
        peak=float(rng.uniform(.06,.10)); duration=float(10**rng.uniform(math.log10(.3),math.log10(5.0)))
        return duration,[0.,1.],[0.,peak]
    raise KeyError(family)

def make_path(family,rng):
    if family in ["M_tension","M_compression","C_symmetric","B_variable","R_rate"]:
        duration,frac,vals=uniaxial(family,rng)
        target={"M_tension":120,"M_compression":120,"C_symmetric":200,"B_variable":220,"R_rate":120}[family]
        return {"type":"uniaxial","duration_s":duration,"fraction":frac,"ux_right":vals,"target_increments":target,"max_increment_s":duration/target}
    if family=="S_shear":
        duration=float(rng.uniform(1.0,3.0)); gamma=float(rng.uniform(.045,.09)); target=180
        return {"type":"simple_shear","duration_s":duration,"fraction":[0.,1.],"gamma":[0.,gamma],"target_increments":target,"max_increment_s":duration/target}
    if family=="N_nonprop":
        duration=float(rng.uniform(3.0,6.0))
        lam=[1.0,1.0+float(rng.uniform(.025,.06)),1.0+float(rng.uniform(.02,.055)),1.0+float(rng.uniform(.05,.085)),1.0+float(rng.uniform(.03,.075))]
        g3=float(rng.uniform(.025,.05)); g5=float(rng.uniform(.06,.10)); gamma=[0.,0.,g3,g3,g5]; target=180
        return {"type":"affine_nonprop","duration_s":duration,"fraction":[0.,.25,.5,.75,1.],"lambda_x":lam,"gamma":gamma,"target_increments":target,"max_increment_s":duration/target}
    raise KeyError(family)

def main():
    ori=orientations()
    by_pool=defaultdict(list)
    for r in ori: by_pool[r["pool"]].append(r)
    master=np.random.default_rng(SEED+1)
    manifest=[]
    for split in ["train","validation","calibration","test_interpolation","test_unseen_orientation","test_unseen_path","test_combined_ood"]:
        pool=POOL_BY_SPLIT[split]; olist=by_pool[pool]; family_index=Counter()
        for family,count in OUT[split].items():
            for j in range(count):
                o=olist[family_index[family]%len(olist)]; family_index[family]+=1
                seed=int(master.integers(0,2**32-1,dtype=np.uint64)); rng=np.random.default_rng(seed)
                path=make_path(family,rng)
                canonical=json.dumps(path,sort_keys=True,separators=(",",":"))
                manifest.append({"trajectory_id":f"FV1_{len(manifest)+1:04d}","split":split,"split_role":SPLIT_ROLE[split],
                  "orientation_pool":pool,"orientation_id":o["orientation_id"],"euler_deg":[o["phi1_deg"],o["Phi_deg"],o["phi2_deg"]],
                  "family":family,"path_seen_in_training":family!="N_nonprop","path":path,"parameter_seed":seed,
                  "path_definition_sha256":hashlib.sha256(canonical.encode()).hexdigest()})
    assert len(manifest)==1440
    assert Counter(x["split"] for x in manifest)==Counter(EXPECTED_SPLITS)
    assert len({x["trajectory_id"] for x in manifest})==len(manifest)
    # No held-out family can occur outside the two designated OOD tests.
    bad=[x["trajectory_id"] for x in manifest if x["family"]=="N_nonprop" and x["split"] not in ("test_unseen_path","test_combined_ood")]
    assert not bad
    # Path-family counts by split must match the frozen table.
    cnt=Counter((x["split"],x["family"]) for x in manifest)
    for split,d in OUT.items():
        for fam,n in d.items(): assert cnt[(split,fam)]==n
    # No exact duplicate orientation/family/continuous-parameter realization.
    keys={(x["orientation_id"],x["family"],x["path_definition_sha256"]) for x in manifest}
    assert len(keys)==len(manifest)
    protocol={
      "dataset_version":VERSION,"status":"frozen_protocol_not_yet_generated","seed":SEED,"created":"2026-12-24",
      "orientation_registry":{"n":144,"method":"2 fixed high-symmetry anchors + 142 scrambled Sobol samples; x-z-x Haar-measure Bunge parameterization","symmetry_reduction":"not reduced to cubic fundamental zone; cubic-equivalent duplicates are allowed and must be handled by symmetry augmentation/canonicalization rather than treated as independent material evidence"},
      "orientation_pools":POOL_SIZES,
      "splits":{s:{"count":EXPECTED_SPLITS[s],"role":SPLIT_ROLE[s],"orientation_pool":POOL_BY_SPLIT[s],"families":OUT[s]} for s in EXPECTED_SPLITS},
      "seen_families":sorted(set().union(*[set(v) for k,v in OUT.items() if k not in ("test_unseen_path","test_combined_ood")])),
      "held_out_path_family":"N_nonprop",
      "excluded_from_formal_splits":["all 27 week-3 pilot trajectories: engineering smoke tests only"],
      "sampling_density":{"target_accepted_increments":{"M_tension":120,"M_compression":120,"C_symmetric":200,"B_variable":220,"R_rate":120,"S_shear":180,"N_nonprop":180},"note":"target values set max increment; actual accepted frames are recorded from ODB and must not be assumed equal to target"},
      "normalization_policy":"fit feature scale/statistics on split=train only; validation selects hyperparameters; calibration sets uncertainty/gate thresholds; no test or pilot statistics",
      "extraction_policy":"only Abaqus-accepted ODB frames; SDV1-12 cumulative slip; PE/PEEQ not used; failed/rejected increments excluded from physical state history",
      "total_planned_trajectories":1440}
    (ROOT/"configs"/"dataset_v1_protocol.json").write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding="utf-8")
    (ROOT/"configs"/"formal_manifest_v1.json").write_text(json.dumps({"dataset_version":VERSION,"n_trajectories":len(manifest),"trajectories":manifest},indent=2),encoding="utf-8")
    csvp=ROOT/"configs"/"orientation_registry_v1.csv"
    with csvp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(ori[0].keys())); w.writeheader(); w.writerows(ori)
    sums={"planned":len(manifest),"splits":dict(Counter(x["split"] for x in manifest)),"orientations":dict(Counter(r["pool"] for r in ori)),
          "families":dict(Counter(x["family"] for x in manifest)),"heldout_family":"N_nonprop","unique_ids":len({x["trajectory_id"] for x in manifest})}
    (ROOT/"results"/"week4").mkdir(parents=True,exist_ok=True)
    (ROOT/"results"/"week4"/"manifest_generation_summary.json").write_text(json.dumps(sums,indent=2),encoding="utf-8")
    print(json.dumps(sums,indent=2))

if __name__=="__main__":
    main()



