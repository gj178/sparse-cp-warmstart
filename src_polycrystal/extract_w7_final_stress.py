# -*- coding: utf-8 -*-
"""Extract final accepted stress per element/IP from W7 development ODB."""
from __future__ import print_function
import argparse
import csv
from odbAccess import openOdb

parser = argparse.ArgumentParser()
parser.add_argument("--odb", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()
odb = openOdb(path=args.odb, readOnly=True)
try:
    step = odb.steps[list(odb.steps.keys())[0]]
    frame = step.frames[-1]
    vals = list(frame.fieldOutputs["S"].values)
    rows = []
    for v in vals:
        ip = v.integrationPoint
        if isinstance(ip, (tuple, list)):
            ip = ip[0]
        rows.append((int(v.elementLabel), int(ip), [float(x) for x in v.data]))
    rows.sort(key=lambda r: (r[0], r[1]))
    with open(args.out, "w") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["element", "ip", "s1", "s2", "s3", "s4", "s5", "s6"])
        for e, ip, data in rows:
            writer.writerow([e, ip] + data)
    print("W7_FINAL_STRESS_ROWS", len(rows), "TIME", float(frame.frameValue))
finally:
    odb.close()
