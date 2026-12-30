"""Run the archived rank and variance analyses without touching input records."""
from pathlib import Path
import csv
import math
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results_paper"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-7)
    except (ValueError, TypeError):
        return False


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        stage = base / "experiments/rank_variance"
        (stage / "scripts").mkdir(parents=True)
        (base / "results").mkdir()
        script = Path("experiments/rank_variance/scripts/analyze_expA_and_expB.py")
        shutil.copyfile(ROOT / script, base / script)
        for file in ("small_k_collapse_raw.csv", "p0_decoupling_randproj_raw.csv"):
            shutil.copyfile(DATA / "runs" / file, base / "results" / file)
        for file in ("A_cells.csv", "A_rank_audit.csv", "B_cells.csv", "B_subspace_diagnostics.csv"):
            shutil.copyfile(DATA / "rank_variance" / file, stage / file)
        subprocess.run([sys.executable, str(base / script)], cwd=base, check=True)
        for name in ("A_interactions.csv", "B_contrasts.csv"):
            expected = read_csv(DATA / "rank_variance" / name)
            actual = read_csv(stage / name)
            if len(actual) != len(expected):
                raise ValueError(f"Wrong row count in {name}")
            for line, (old, new) in enumerate(zip(expected, actual), 2):
                if old.keys() != new.keys():
                    raise ValueError(f"Wrong columns in {name}")
                for col in old:
                    if not check(old[col], new[col]):
                        raise ValueError(f"{name}:{line} {col}: {old[col]} vs {new[col]}")
            print(f"Verified {len(expected)} rows in {name}")


if __name__ == "__main__":
    main()
