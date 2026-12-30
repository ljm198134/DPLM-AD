"""Recompute category means and Table 1 from paired runs using only Python."""
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
import csv
import hashlib
import math
import subprocess
import sys

DATA = Path(__file__).resolve().parents[1] / "results_paper"
NAMES = {
    "SubspaceAD": "Global",
    "DPLM-AD (Ours)": "DPLM",
    "Ours (LRM-AD)": "DPLM",
    "LocalSubspaceAD (K=128, official)": "LSAD_crop2_reimpl",
    "LocalSubspaceAD (K=128, no-crop)": "LSAD_uncropped_reimpl",
}
METRICS = ("I-AUROC", "P-AUROC", "PRO", "P-AUPR", "Composite")
DEV = {"visa", "mvtec_ad"}


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def verify_loco():
    by_key = defaultdict(dict)
    for row in rows("runs/tip_rev_expD_loco_split_5seed_raw.csv"):
        key = (row["category"], row["k_shot"], row["anomaly_subset"], row["method"])
        seed = row["seed"]
        if seed in by_key[key]:
            raise ValueError(f"Duplicate LOCO entry {key}, seed {seed}")
        by_key[key][seed] = row
    count = 0
    for row in rows("tables/03_LOCO.csv"):
        for method in ("SubspaceAD", "DPLM-AD"):
            key = (row["category"], row["k_shot"], row["anomaly_subset"], method)
            draws = by_key.pop(key)
            if sorted(draws) != list("01234"):
                raise ValueError(f"Missing LOCO draws {key}")
            for metric in ("I-AUROC", "P-AUROC", "PRO", "Composite"):
                value = mean(float(v[metric]) for v in draws.values()) * 100
                column = ("AUPRO" if metric == "PRO" else metric) + "_" + method
                if abs(value - float(row[column])) > 0.00000051 or not math.isfinite(value):
                    raise ValueError(f"LOCO {key}/{metric}: {value} vs {row[column]}")
                count += 1
    if by_key or count != 360:
        raise ValueError("Incomplete LOCO coverage")
    print(f"Verified {count} MVTec LOCO AD means across the pooled, structural and logical splits.")


def verify():
    manifest = DATA / "SHA256SUMS"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed file: {name}")

    runs = defaultdict(dict)
    for file in ("vs_localsubspace_5seed_raw", "realiad_c1_5seed_raw", "extra_benchmarks_5seed_raw"):
        for row in rows(f"runs/{file}.csv"):
            if row["dataset"] == "mvtec_loco" or row["method"] not in NAMES:
                continue
            key = (row["dataset"], row["category"], row["k_shot"], NAMES[row["method"]])
            seed = int(row["seed"])
            if seed in runs[key]:
                raise ValueError(f"Duplicate {key}, seed {seed}")
            runs[key][seed] = row

    reported = list(rows("tables/01_structural66.csv"))
    index = {(r["dataset"], r["category"], r["k_shot"]): r for r in reported}
    if len(index) != 198 or len(reported) != 198 or len(runs) != 738:
        raise ValueError("Unexpected number of category, shot or method combinations")
    checked = 0
    for (dataset, cat, shot, model), seeds in runs.items():
        if sorted(seeds) != list(range(5)):
            raise ValueError(f"Missing reference draws for {dataset}/{cat}/{shot}/{model}")
        row = index[dataset, cat, shot]
        for metric in METRICS:
            col = ("AUPRO" if metric == "PRO" else metric) + "_" + model
            if not row[col] and metric == "P-AUPR" and dataset in {"mpdd", "btad"}:
                continue
            value = 100 * mean(float(record[metric]) for record in seeds.values())
            if not math.isclose(value, float(row[col]), abs_tol=0.00000051, rel_tol=0):
                raise ValueError(f"{dataset}/{cat}/{shot}/{col}: {value} vs {row[col]}")
            checked += 1
    print(f"Verified {checked} reported means across 66 structural categories.")
    print("All-27, mean +/- sample SD across five paired draws (%)")
    print("shot  method                 " + "  ".join(f"{m:>12}" for m in ("I-AUROC","P-AUROC","AUPRO","P-AUPR","Composite")))
    for shot in ("1", "2", "4"):
        for model in dict.fromkeys(NAMES.values()):
            cells = [v for (d, c, k, m), v in runs.items() if d in DEV and k == shot and m == model]
            if len(cells) != 27:
                raise ValueError("Incomplete All-27 coverage")
            result = []
            for metric in METRICS:
                scores = [100 * mean(float(cell[s][metric]) for cell in cells) for s in range(5)]
                result.append(f"{mean(scores):5.2f} +/- {stdev(scores):4.2f}")
            print(f"{shot:>4}  {model:<22} " + "  ".join(result))
    ext = [float(r["Composite_DPLM"]) - float(r["Composite_Global"]) for r in reported
           if r["dataset"] not in DEV and r["k_shot"] == "1"]
    print(f"External Composite, 1 shot: {mean(ext):+.2f} pp, {sum(v > 0 for v in ext)}/{len(ext)} wins.")
    verify_loco()
    sys.stdout.flush()
    subprocess.run([sys.executable, str(DATA / "tables/verify_S7.py")], check=True)


if __name__ == "__main__":
    verify()
