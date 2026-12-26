"""Render aggressive-increment versions of frozen independent calibration cohort."""
from __future__ import annotations
import json,re
from pathlib import Path
ROOT=Path(r"D:\lunwen"); base=ROOT/"experiments"/"large_increment_v3"/"cohort_inputs"; cfg=json.loads((ROOT/"configs"/"independent_online_v3_calibration.json").read_text())
Ns=[40,60]
for rec in cfg["trajectories"]:
 pid=rec["trajectory_id"]; src=(ROOT/"abaqus"/"formal_v1"/"runs"/pid/f"{pid}.inp").read_text(); m=re.search(r"\*Static\n([^\n]+)",src); vals=[float(x) for x in m.group(1).split(",")]; duration=vals[1]
 for n in Ns:
  out=base/f"N{n}"/pid; out.mkdir(parents=True,exist_ok=True); new=[duration/n,duration,vals[2],duration/n]; text=src[:m.start(1)]+", ".join(f"{x:.12g}" for x in new)+src[m.end(1):]; (out/f"{pid}.inp").write_text(text,encoding="ascii")
print("rendered",len(cfg["trajectories"])*len(Ns))
