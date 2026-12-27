# -*- coding: utf-8 -*-
"""Abaqus-Python extractor for final accepted stress in a W8 capture ODB."""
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
    rows = []
    for value in frame.fieldOutputs["S"].values:
        ip = value.integrationPoint
        if isinstance(ip, (tuple, list)):
            ip = ip[0]
        rows.append((int(value.elementLabel), int(ip), [float(x) for x in value.data]))
    rows.sort(key=lambda row: (row[0], row[1]))
    with open(args.out, "w") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["element", "ip", "s1", "s2", "s3", "s4", "s5", "s6"])
        for element, ip, data in rows:
            writer.writerow([element, ip] + data)
    print("W8_FINAL_STRESS_ROWS", len(rows), "TIME", float(frame.frameValue))
finally:
    odb.close()
