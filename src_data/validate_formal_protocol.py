from __future__ import annotations
import json, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(r"D:\lunwen")
protocol=json.loads((ROOT/"configs"/"dataset_v1_protocol.json").read_text())
manifest=json.loads((ROOT/"configs"/"formal_manifest_v1.json").read_text())["trajectories"]
ori=list(__import__("csv").DictReader((ROOT/"configs"/"orientation_registry_v1.csv").open(encoding="utf-8")))
checks={}
checks["manifest_count_1440"]=len(manifest)==1440
checks["orientation_count_144"]=len(ori)==144
checks["unique_orientation_ids"]=len({x["orientation_id"] for x in ori})==144
checks["unique_trajectory_ids"]=len({x["trajectory_id"] for x in manifest})==1440
checks["split_counts_exact"]=dict(Counter(x["split"] for x in manifest))=={k:v["count"] for k,v in protocol["splits"].items()}
pool=defaultdict(set)
for x in manifest: pool[x["split"]].add(x["orientation_id"])
checks["train_pool_80"]=len(pool["train"])==80
checks["validation_pool_20"]=len(pool["validation"])==20
checks["calibration_pool_20"]=len(pool["calibration"])==20
checks["test_pool_24"]=len(pool["test_unseen_orientation"])==24
checks["test_pool_combined_same_24"]=pool["test_unseen_orientation"]==pool["test_combined_ood"]
checks["interpolation_uses_train_pool_subset"]=len(pool["test_interpolation"])==24 and pool["test_interpolation"].issubset(pool["train"])
checks["unseen_path_uses_train_pool_only"]=len(pool["test_unseen_path"])==80 and pool["test_unseen_path"]==(pool["train"]|pool["test_unseen_path"])
core=[pool[s] for s in ["train","validation","calibration","test_unseen_orientation"]]
checks["four_core_orientation_pools_pairwise_disjoint"]=all(core[i].isdisjoint(core[j]) for i in range(4) for j in range(i+1,4))
checks["orientation_registry_pool_counts"]=Counter(x["pool"] for x in ori)==Counter({"train":80,"validation":20,"calibration":20,"test":24})
seen=set(protocol["seen_families"]); held=protocol["held_out_path_family"]
checks["heldout_only_in_two_ood_tests"]=all((x["family"]==held)==(x["split"] in ("test_unseen_path","test_combined_ood")) for x in manifest)
checks["non_ood_splits_only_seen_families"]=all(x["family"] in seen for x in manifest if x["split"] not in ("test_unseen_path","test_combined_ood"))
checks["pilot_ids_absent"]=all(not x["trajectory_id"].startswith("p") for x in manifest)
checks["pilot_protocol_excluded"]=any("27" in s and "pilot" in s.lower() for s in protocol["excluded_from_formal_splits"])
checks["unique_orientation_family_path"]=len({(x["orientation_id"],x["family"],x["path_definition_sha256"]) for x in manifest})==1440
checks["unique_path_definitions"]=len({x["path_definition_sha256"] for x in manifest})==1440
bad=[]
targets=protocol["sampling_density"]["target_accepted_increments"]
for x in manifest:
    p=x["path"]; d=p["duration_s"]; fr=p["fraction"]
    if not (math.isfinite(d) and d>0): bad.append((x["trajectory_id"],"duration"))
    if any(not math.isfinite(v) for v in fr) or fr[0]!=0 or fr[-1]!=1 or any(b<=a for a,b in zip(fr,fr[1:])): bad.append((x["trajectory_id"],"fraction"))
    if p["target_increments"]!=targets[x["family"]]: bad.append((x["trajectory_id"],"target"))
    if abs(p["max_increment_s"]-d/p["target_increments"])>1e-12: bad.append((x["trajectory_id"],"max_increment"))
    if p["type"]=="uniaxial":
        u=np.asarray(p["ux_right"],float)
        if len(u)!=len(fr) or not np.isfinite(u).all() or np.max(np.abs(u))>.12: bad.append((x["trajectory_id"],"ux"))
        if x["family"]=="C_symmetric" and not (u.max()>0 and u.min()<0): bad.append((x["trajectory_id"],"cycle_sign"))
        if x["family"]=="B_variable" and not (u.max()>0 and u.min()<0): bad.append((x["trajectory_id"],"variable_sign"))
    elif p["type"]=="simple_shear":
        g=p["gamma"]
        if len(g)!=2 or abs(g[0])>1e-14 or not(.04<=g[1]<=.10): bad.append((x["trajectory_id"],"shear"))
    elif p["type"]=="affine_nonprop":
        lam=p["lambda_x"]; g=p["gamma"]
        if len(lam)!=5 or len(g)!=5 or min(lam)<1 or max(lam)>1.10 or min(g)<-1e-14 or max(g)>.105: bad.append((x["trajectory_id"],"nonprop"))
    else: bad.append((x["trajectory_id"],"type"))
checks["all_path_parameters_valid"]=not bad
report={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"failed_parameter_examples":bad[:20],
        "split_counts":dict(Counter(x["split"] for x in manifest)),
        "orientation_sets":{"train":len(pool["train"]),"validation":len(pool["validation"]),"calibration":len(pool["calibration"]),"test":len(pool["test_unseen_orientation"])},
        "heldout_family_occurrences":dict(Counter(x["split"] for x in manifest if x["family"]==held)),
        "normalization_policy":protocol["normalization_policy"]}
(ROOT/"results"/"week4"/"protocol_validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps(report,indent=2))
if not all(checks.values()): raise SystemExit(1)

