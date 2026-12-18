"""Dump Bradley-Terry card strengths per (players, age, lane) to JSON for the playbook bot."""
from paths import DATA
import json
import math
import sys

import pb
from rep_cards import bradley_terry

out = {}
for n in map(int, sys.argv[1:]):
    S = pb.load(n)
    for age in pb.AGES:
        for lane in ("all", "science", "military"):
            decs = []
            for s in S:
                if lane != "all" and pb.lane(s) != lane:
                    continue
                for d in s["decisions"]:
                    if d["age"] == age and d["kind"] == "build":
                        decs.append((pb.NAME[d["card"]], [pb.NAME[c] for c in d["builds"] if c != d["card"]]))
            strength, _ = bradley_terry(decs)
            out[f"{n}|{age}|{lane}"] = {c: math.log(v) for c, v in strength.items()}
    del S
    print(n, flush=True)
json.dump(out, open(DATA / "bt.json", "w"), indent=0)
