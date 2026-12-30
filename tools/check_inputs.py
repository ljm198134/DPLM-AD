"""Check the default dataset folders and DINOv3 assets without loading weights."""
import argparse
import csv
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "datasets"
DIRS = dict(mvtec_ad="mvtec-ad", visa="VisA_pytorch/1cls", mpdd="MPDD",
            btad="BTAD", realiad="Real-IAD", mvtec_loco="mvtec-loco")


def expected():
    groups = {name: set() for name in DIRS}
    for file in ("01_structural66.csv", "03_LOCO.csv"):
        with (BASE / "results_paper/tables" / file).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                groups[row.get("dataset", "mvtec_loco")].add(row["category"])
    return groups


def check_dataset(name, cats):
    folder = DATA / DIRS[name]
    if not folder.is_dir():
        return [f"Missing {folder}"]
    errors = []
    for cat in sorted(cats):
        if name == "realiad":
            meta = folder / "realiad_jsons" / (cat + ".json")
            if not meta.is_file():
                errors.append(str(meta))
                continue
            data = json.loads(meta.read_text(encoding="utf-8-sig"))
            prefix = data.get("meta", {}).get("prefix", cat + "/")
            for split in ("train", "test"):
                sample = next((r for r in data[split] if "_C1_" in r["image_path"]), None)
                if not sample or not (folder / "realiad_1024_c1" / (prefix + sample["image_path"])).is_file():
                    errors.append(f"{cat}: no first C1 {split} image at expected path")
        else:
            for sub in ("train/ok" if name == "btad" else "train/good", "test", "ground_truth"):
                where = folder / cat / sub
                if not where.is_dir() or not any(where.iterdir()):
                    errors.append(str(where))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", choices=sorted(DIRS), nargs="+")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    issues = []
    if not args.data_only:
        repo = Path(os.getenv("DINOV3_REPO_DIR", BASE / "third_party/dinov3"))
        ckpt = Path(os.getenv("DINOV3_WEIGHTS", BASE / "checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"))
        for file in (repo / "dinov3/hub/backbones.py", ckpt):
            if not file.is_file():
                issues.append(f"Missing {file}")
    groups = expected()
    for name in args.datasets:
        errors = check_dataset(name, groups[name])
        issues.extend(errors)
        print(name, len(groups[name]), "expected categories,", len(errors), "layout issues")
    if issues:
        raise SystemExit("\n".join(issues[:12]) + "\nSee docs/DATASETS.md")
    print("Basic layout checks passed. Validate individual files before a full run.")


if __name__ == "__main__":
    main()
