"""Check the aggregated entries of Table S7 using Python 3.9+ (standard library)."""
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math

folder = Path(__file__).resolve().parent
def records(name):
    with (folder/name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))

def check(value, stored):
    if f"{value:.2f}" != f"{float(stored):.2f}":
        raise ValueError((value, stored))

cat = records("22_S7_512px_categories.csv")
if len(cat) != 285 or len({(x["dataset"], x["category"], x["seed"]) for x in cat}) != 285:
    raise ValueError("Unexpected 512 px record count or duplicated category and seed")
for r in records("21a_S7_benchmarks.csv"):
    key = r["metric"].replace("-", "_") + "_fraction"
    values = []
    for seed in range(5):
        obs = [100 * float(x[key]) for x in cat if x["dataset"] == r["dataset"] and int(x["seed"]) == seed]
        if len(obs) != int(r["categories"]):
            raise ValueError("Incomplete category set")
        values.append(mean(obs))
    check(mean(values), r["ours512_5_mean"])
    check(stdev(values), r["ours512_5_sd"])
print("512 px: 9 means and 9 sample SDs verified.")

data = json.loads((folder/"option_b_768_results.json").read_text(encoding="utf-8-sig"))
names = ["DPLM-AD (M=12, 768px)", "LSAD K=128 (last_only, 768px)",
         "LSAD K=128 (last_only) + Deb + Diff", "LSAD K=128 (all_false, 768px)",
         "LSAD K=128 (all_false) + Deb + Diff"]
cats = data["cats"]
summary = records("21b_S7_transfer.csv")
metrics = ["I-AUROC", "P-AUROC", "P-AUPR", "PRO", "Composite"]
if len(cats) != 12 or len(set(cats)) != 12 or len(summary) != 5:
    raise ValueError("Unexpected VisA input")
for name, row in zip(names, summary):
    scores = data["results"][name]
    if not all(len(data[key][name]) == 12 for key in ("results", "fits", "mems")):
        raise ValueError(name)
    for x in scores:
        if not math.isclose((x["I-AUROC"] + x["P-AUROC"] + x["PRO"])/3, x["Composite"]):
            raise ValueError("Composite mismatch")
    for k in metrics:
        check(100*mean(x[k] for x in scores), row["AUPRO" if k == "PRO" else k.replace("-", "_")])
    check(mean(data["fits"][name]), row["fit_s"])
    check(mean(data["mems"][name]), row["state_MB_as_recorded"])
print("768 px: 25 accuracy means, 5 fit times and 5 storage means verified.")
for j, setting in [(1, "Last"), (3, "None")]:
    before, after = [data["results"][name] for name in names[j:j+2]]
    for k in metrics:
        diff = [100*(y[k]-x[k]) for x,y in zip(before,after)]
        if mean(diff) <= 0:
            raise ValueError((setting,k))
        print(setting, k, f"{mean(diff):+.6f} pp", sum(d > 0 for d in diff), "wins")
        if k == "P-AUPR":
            check(mean(diff), 2.02 if j == 1 else 1.90)
            if sum(d > 0 for d in diff) != int(summary[j+1]["P_AUPR_wins"]):
                raise ValueError("Incorrect win count")
            print("Declines:", [c for c,v in zip(cats,diff) if v<0])
    for r in records("21a_S7_resolution.csv"):
        if r["dataset"] == "VisA":
            check(100*mean(x[r["metric"]] for x in before), r["px768_"+setting.lower()])
print("No cross-resolution AUPRO gain was calculated.")
