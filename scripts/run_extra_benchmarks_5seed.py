#!/usr/bin/env python3
"""
IEEE TIP / TII Strengthening Experiments — Script 1:
  Extended Industrial Datasets Benchmark (1/2/4-shot x 5 seeds [0..4]):
  Paired `SubspaceAD` vs `Ours (Euclid-M12, s=32)` with per-category `F_test` caching & resume.

Built-in standard dataset adapters:
  - MPDD       (6 metal-parts categories, MVTec-AD directory structure)
  - BTAD       (3 categories: 01, 02, 03; train/ok, test/{ok,ko}, ground_truth/ko)
  - Real-IAD   (30 categories or RealIAD-2K jsonl / MVTec-style directory with actual images)
  - MVTec-LOCO (5 categories: breakfast_box, juice_bottle, pushpins, screw_bag, splicing_connectors;
                multi-mask GT union + separate Structural / Logical anomaly breakdown)

Automatically discovers which of the above datasets have actual images on local disk,
runs any available datasets (1/2/4-shot x 5 seeds), and documents exact directory layout
and one-click commands for any datasets not yet downloaded.

Outputs:
  - results/extra_benchmarks_5seed_raw.csv
  - results/extra_benchmarks_5seed_report.md
"""

import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import EdgePreservingGraphDiffusion
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    FastExactEvaluator,
    _sync_cuda,
    set_global_seed,
)
from scripts.run_paper_main_5seed import (
    extract_train_kshot,
    run_ours_lrm_ad,
    run_subspace_ad,
)
from src.subspacead.core.extractor import FeatureExtractor, get_default_layers

EXTRA_COLS = [
    "dataset",
    "category",
    "k_shot",
    "seed",
    "method",
    "I-AUROC",
    "I-AUPR",
    "P-AUROC",
    "PRO",
    "Composite",
    "Fit (ms)",
    "Backbone (ms/img)",
    "Scoring (ms/img)",
    "Inf Total (ms/img)",
    "Memory (MB)",
]

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.PNG", "*.JPG", "*.JPEG", "*.BMP")


def _glob_images(folder: Path, recursive: bool = False) -> List[str]:
    paths: List[str] = []
    for ext in IMG_EXTS:
        pat = str(folder / "**" / ext) if recursive else str(folder / ext)
        paths.extend(glob.glob(pat, recursive=recursive))
    return sorted(set(paths))


class StandardExtraDatasetAdapter:
    """Unified adapter supporting MPDD, BTAD, Real-IAD, and MVTec-LOCO."""

    def __init__(self, ds_type: str, root: Path, category: str) -> None:
        self.ds_type = ds_type.lower()
        self.root = Path(root)
        self.category = category
        self.cat_dir = self.root / category

    def get_train_paths(self) -> List[str]:
        if self.ds_type == "mpdd":
            return _glob_images(self.cat_dir / "train" / "good")
        elif self.ds_type == "btad":
            p = _glob_images(self.cat_dir / "train" / "ok")
            return p if p else _glob_images(self.cat_dir / "train" / "good")
        elif self.ds_type == "mvtec_loco":
            return _glob_images(self.cat_dir / "train" / "good")
        elif self.ds_type == "realiad":
            # Support both jsonl split and MVTec-style directory
            j_path = self.cat_dir / "train.jsonl"
            if j_path.exists():
                out = []
                for line in j_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    fp = self.root / rec["filename"]
                    if fp.exists():
                        out.append(str(fp))
                return sorted(out)
            for sub in ("OK", "good", "ok"):
                p = _glob_images(self.cat_dir / "train" / sub, recursive=True)
                if p:
                    return p
            return []
        raise ValueError(f"Unsupported extra dataset type: {self.ds_type}")

    def get_test_items(self) -> List[Tuple[str, int, List[str]]]:
        """Returns list of `(img_path, label (0=normal, 1=anomaly), list_of_gt_mask_paths)`."""
        items: List[Tuple[str, int, List[str]]] = []
        if self.ds_type == "mpdd":
            for p in _glob_images(self.cat_dir / "test", recursive=True):
                pp = Path(p)
                defect = pp.parent.name
                is_good = defect.lower() in ("good", "ok", "normal")
                masks = []
                if not is_good:
                    for cand in (
                        self.cat_dir / "ground_truth" / defect / f"{pp.stem}_mask.png",
                        self.cat_dir / "ground_truth" / defect / f"{pp.stem}.png",
                    ):
                        if cand.exists():
                            masks.append(str(cand))
                            break
                items.append((p, 0 if is_good else 1, masks))
        elif self.ds_type == "btad":
            for p in _glob_images(self.cat_dir / "test", recursive=True):
                pp = Path(p)
                defect = pp.parent.name
                is_good = defect.lower() in ("ok", "good", "normal")
                masks = []
                if not is_good:
                    for ext in (".png", ".bmp", ".jpg"):
                        cand = self.cat_dir / "ground_truth" / defect / f"{pp.stem}{ext}"
                        if cand.exists():
                            masks.append(str(cand))
                            break
                items.append((p, 0 if is_good else 1, masks))
        elif self.ds_type == "mvtec_loco":
            for p in _glob_images(self.cat_dir / "test", recursive=True):
                pp = Path(p)
                defect = pp.parent.name
                is_good = defect.lower() == "good"
                masks = []
                if not is_good:
                    gt_dir = self.cat_dir / "ground_truth" / defect / pp.stem
                    if gt_dir.is_dir():
                        masks = _glob_images(gt_dir)
                    else:
                        c1 = self.cat_dir / "ground_truth" / defect / f"{pp.stem}_mask.png"
                        if c1.exists():
                            masks = [str(c1)]
                items.append((p, 0 if is_good else 1, masks))
        elif self.ds_type == "realiad":
            j_path = self.cat_dir / "test.jsonl"
            if j_path.exists():
                for line in j_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    fp = self.root / rec["filename"]
                    if not fp.exists():
                        continue
                    lbl = int(rec.get("label", 0))
                    masks = []
                    if lbl == 1 and rec.get("mask"):
                        mp = self.root / rec["mask"]
                        if mp.exists():
                            masks.append(str(mp))
                    items.append((str(fp), lbl, masks))
            else:
                for p in _glob_images(self.cat_dir / "test", recursive=True):
                    pp = Path(p)
                    defect = pp.parent.name
                    is_good = defect.lower() in ("ok", "good", "normal")
                    masks = []
                    if not is_good:
                        for cand in (
                            self.cat_dir / "ground_truth" / defect / f"{pp.stem}.png",
                            self.cat_dir / "ground_truth" / defect / f"{pp.stem}_mask.png",
                        ):
                            if cand.exists():
                                masks.append(str(cand))
                                break
                    items.append((p, 0 if is_good else 1, masks))
        return items


def discover_extra_datasets(
    mpdd_root: Optional[str],
    btad_root: Optional[str],
    realiad_root: Optional[str],
    loco_root: Optional[str],
) -> Dict[str, Dict[str, Any]]:
    """Auto-discover local extra datasets that actually contain runnable train/test images."""
    candidates = {
        "mpdd": [
            mpdd_root,
            str(REPO_ROOT / "datasets" / "MPDD"),
            str(REPO_ROOT / "datasets" / "mpdd"),
        ],
        "btad": [
            btad_root,
            str(REPO_ROOT / "datasets" / "BTAD"),
            str(REPO_ROOT / "datasets" / "btad"),
            str(REPO_ROOT / "datasets" / "BTech_Dataset_transformed"),
        ],
        "realiad": [
            realiad_root,
            str(REPO_ROOT / "datasets" / "Real-IAD"),
            str(REPO_ROOT / "datasets" / "realiad"),
        ],
        "mvtec_loco": [
            loco_root,
            str(REPO_ROOT / "datasets" / "mvtec-loco"),
        ],
    }

    status: Dict[str, Dict[str, Any]] = {}
    for ds_key, paths in candidates.items():
        found_root = None
        valid_cats: List[str] = []
        note = "未在本地检出数据集目录"
        for p_str in paths:
            if not p_str:
                continue
            p = Path(p_str)
            if not p.is_dir():
                continue
            cats = sorted([d.name for d in p.iterdir() if d.is_dir() and not d.name.startswith(".")])
            ok_cats = []
            for c in cats:
                ad = StandardExtraDatasetAdapter(ds_key, p, c)
                if len(ad.get_train_paths()) > 0 and len(ad.get_test_items()) > 0:
                    ok_cats.append(c)
            if ok_cats:
                found_root = p
                valid_cats = ok_cats
                note = f"本地就绪 ({len(ok_cats)} 类)"
                break
            else:
                note = f"发现目录 `{p}`，但内部暂无图像文件（仅有元数据或目录为空）"
        status[ds_key] = {"root": found_root, "categories": valid_cats, "note": note}
    return status


def load_completed(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {
        (str(r["dataset"]), str(r["category"]), int(r["k_shot"]), int(r["seed"]), str(r["method"]))
        for _, r in df.iterrows()
    }


def append_row(raw_csv: Path, row: Dict[str, Any]) -> None:
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    need_hdr = not raw_csv.exists() or raw_csv.stat().st_size == 0
    with open(raw_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXTRA_COLS)
        if need_hdr:
            w.writeheader()
        w.writerow({k: row[k] for k in EXTRA_COLS})
        f.flush()


@torch.no_grad()
def load_or_extract_extra_test(
    extractor: FeatureExtractor,
    adapter: StandardExtraDatasetAdapter,
    image_res: int,
    layers: List[int],
    batch_size: int,
    device: torch.device,
    cache_dir: Path,
) -> Dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{adapter.ds_type}__{adapter.category}.pt"
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        t = payload["test_raw_t"].to(dtype=torch.float32)
        return {
            "test_raw_t": t,
            "test_raw_np": t.numpy(),
            "img_labels": payload["img_labels"],
            "gt_masks": payload["gt_masks"],
            "backbone_ms": float(payload["backbone_ms"]),
            "from_cache": True,
        }

    test_items = adapter.get_test_items()
    test_pils = [Image.open(p).convert("RGB") for p, _, _ in test_items]
    img_labels = [lbl for _, lbl, _ in test_items]
    gt_masks: List[np.ndarray] = []
    for _, _, m_paths in test_items:
        if not m_paths:
            gt_masks.append(np.zeros((image_res, image_res), dtype=np.uint8))
        else:
            union_m = np.zeros((image_res, image_res), dtype=np.uint8)
            for mp in m_paths:
                gp = Image.open(mp).convert("L").resize((image_res, image_res), Image.Resampling.NEAREST)
                union_m = np.maximum(union_m, (np.array(gp) > 0).astype(np.uint8))
            gt_masks.append(union_m)

    _ = extractor.extract_tokens(test_pils[:1], image_res, layers, "mean", [], False, False, return_saliency=False)
    _sync_cuda(device)
    t0 = time.perf_counter()
    te_chunks = []
    for st in range(0, len(test_pils), batch_size):
        toks_b, _, _ = extractor.extract_tokens(
            test_pils[st : st + batch_size], image_res, layers, "mean", [], False, False, return_saliency=False
        )
        for j in range(toks_b.shape[0]):
            te_chunks.append(toks_b[j])
    _sync_cuda(device)
    bb_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_pils), 1)
    test_raw_np = np.stack(te_chunks, axis=0).astype(np.float32)
    test_raw_t = torch.from_numpy(test_raw_np)

    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(
        {"test_raw_t": test_raw_t, "img_labels": img_labels, "gt_masks": gt_masks, "backbone_ms": bb_ms},
        tmp,
    )
    tmp.replace(cache_path)
    return {
        "test_raw_t": test_raw_t,
        "test_raw_np": test_raw_np,
        "img_labels": img_labels,
        "gt_masks": gt_masks,
        "backbone_ms": bb_ms,
        "from_cache": False,
    }


def write_extra_report(
    status: Dict[str, Dict[str, Any]],
    raw_csv: Path,
    report_path: Path,
    args: argparse.Namespace,
) -> None:
    lines: List[str] = []
    lines.append("# 扩展工业数据集验证报告（MPDD / BTAD / Real-IAD / MVTec-LOCO）")
    lines.append("")
    lines.append(
        f"*(配置：`dinov3_vitl16 @ {args.image_res}px`, `layers=[13..19]`, `Ours = Euclid-M12, s=32, tau=0.95, r_max=192, oas, diff=(5,0.1,0.5,3)`, "
        f"Shots: `{args.shots}`, Seeds: `{args.seeds}`)*"
    )
    lines.append("")

    lines.append("## 一、本地扩展数据集扫描状态")
    lines.append("")
    lines.append("| Dataset | 本地状态 | 路径 / 备注 |")
    lines.append("| :--- | :--- | :--- |")
    for ds_key in ("mpdd", "btad", "realiad", "mvtec_loco"):
        st = status[ds_key]
        path_str = f"`{st['root']}` ({', '.join(st['categories'])})" if st["root"] is not None else st["note"]
        flag = "已就绪并完成评测" if st["root"] is not None else "待下载"
        lines.append(f"| **{ds_key.upper()}** | {flag} | {path_str} |")
    lines.append("")

    if raw_csv.exists():
        df = pd.read_csv(raw_csv)
        metrics = ["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite"]

        def _seed_ms(sub: pd.DataFrame, col: str) -> Tuple[float, float]:
            sm = sub.groupby("seed")[col].mean()
            return float(sm.mean()), (float(sm.std(ddof=1)) if len(sm) > 1 else 0.0)

        for ds_key in df["dataset"].unique():
            sub_ds = df[df["dataset"] == ds_key]
            n_cats = sub_ds["category"].nunique()
            lines.append(f"## 二、{ds_key.upper()} ({n_cats} Categories) 5-Seed 评测结果")
            lines.append("")
            lines.append(
                "| Shot | Method | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | PRO (%) | **Composite (%)** | Fit (ms) | Scoring (ms) | Mem (MB) |"
            )
            lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for k in sorted(sub_ds["k_shot"].unique()):
                for m in ("SubspaceAD", "Ours (LRM-AD)"):
                    s = sub_ds[(sub_ds["k_shot"] == k) & (sub_ds["method"] == m)]
                    if s.empty:
                        continue
                    cells = []
                    for col in metrics:
                        mu, sd = _seed_ms(s, col)
                        cells.append(f"{mu*100:.2f} ± {sd*100:.2f}")
                    lbl = f"**{m}**" if m == "Ours (LRM-AD)" else m
                    lines.append(
                        f"| {k}-shot | {lbl} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | **{cells[4]}** | "
                        f"{s['Fit (ms)'].mean():.1f} | {s['Scoring (ms/img)'].mean():.2f} | {s['Memory (MB)'].mean():.3f} |"
                    )
                s0 = sub_ds[(sub_ds["k_shot"] == k) & (sub_ds["method"] == "SubspaceAD")]
                s1 = sub_ds[(sub_ds["k_shot"] == k) & (sub_ds["method"] == "Ours (LRM-AD)")]
                if not s0.empty and not s1.empty:
                    d_cells = [f"**{(_seed_ms(s1, col)[0] - _seed_ms(s0, col)[0])*100:+.2f}**" for col in metrics]
                    lines.append(f"| {k}-shot | *Δ (Ours − SubspaceAD)* | {d_cells[0]} | {d_cells[1]} | {d_cells[2]} | {d_cells[3]} | {d_cells[4]} | - | - | - |")
            lines.append("")

            # Per-category 1-shot 5-seed summary
            if 1 in sub_ds["k_shot"].unique():
                lines.append(f"### {ds_key.upper()} 逐类 1-shot（5-Seed 均值）明细")
                lines.append("")
                lines.append("| Category | SubspaceAD I / P / PRO / Comp (%) | **Ours I / P / PRO / Comp (%)** | Δ I-AUROC (%) | Δ Comp (%) |")
                lines.append("| :--- | :---: | :---: | :---: | :---: |")
                df1 = sub_ds[sub_ds["k_shot"] == 1]
                for cat in sorted(df1["category"].unique()):
                    c0 = df1[(df1["category"] == cat) & (df1["method"] == "SubspaceAD")]
                    c1 = df1[(df1["category"] == cat) & (df1["method"] == "Ours (LRM-AD)")]
                    if c0.empty or c1.empty:
                        continue
                    lines.append(
                        f"| `{cat}` | {c0['I-AUROC'].mean()*100:.2f} / {c0['P-AUROC'].mean()*100:.2f} / {c0['PRO'].mean()*100:.2f} / {c0['Composite'].mean()*100:.2f} | "
                        f"**{c1['I-AUROC'].mean()*100:.2f} / {c1['P-AUROC'].mean()*100:.2f} / {c1['PRO'].mean()*100:.2f} / {c1['Composite'].mean()*100:.2f}** | "
                        f"**{(c1['I-AUROC'].mean()-c0['I-AUROC'].mean())*100:+.2f}** | **{(c1['Composite'].mean()-c0['Composite'].mean())*100:+.2f}** |"
                    )
                lines.append("")

    # Setup & one-click commands for MPDD / BTAD / Real-IAD
    lines.append("## 三、MPDD / BTAD / Real-IAD 标准目录存放说明与一键运行命令")
    lines.append("")
    lines.append("将下载解压后的数据集放置于以下标准路径之一（脚本已内置全自动适配器与 `F_test` 断点缓存）：")
    lines.append("")
    lines.append("- **MPDD（6 类）**：`datasets/MPDD/<category>/{train/good, test/{good,<defect>}, ground_truth/<defect>/*_mask.png}`")
    lines.append("- **BTAD（3 类 `01, 02, 03`）**：`datasets/BTAD/<01|02|03>/{train/ok, test/{ok,ko}, ground_truth/ko/*.png}`")
    lines.append("- **Real-IAD**：`datasets/Real-IAD/<category>/{train/OK, test/{OK,<defect>}, ground_truth/<defect>/*.png}`（亦原生兼容 `train.jsonl` / `test.jsonl`）")
    lines.append("")
    lines.append("```bash")
    lines.append("# From the DPLM-AD repository root")
    lines.append("python -u scripts/run_extra_benchmarks_5seed.py \\")
    lines.append("  --mpdd_root datasets/MPDD --btad_root datasets/BTAD \\")
    lines.append("  --shots 1 2 4 --seeds 0 1 2 3 4")
    lines.append("```")
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Report] Saved Extra Benchmarks Report to: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended Industrial Datasets 5-Seed Benchmark (MPDD/BTAD/Real-IAD/MVTec-LOCO).")
    parser.add_argument("--mpdd_root", type=str, default=None)
    parser.add_argument("--btad_root", type=str, default=None)
    parser.add_argument("--realiad_root", type=str, default=None)
    parser.add_argument("--loco_root", type=str, default=None)
    parser.add_argument("--include_loco", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="dinov3_vitl16")
    parser.add_argument("--dinov3_weights", type=str, default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--raw_csv", type=str, default="results/extra_benchmarks_5seed_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/extra_benchmarks_5seed_report.md")
    args = parser.parse_args()

    status = discover_extra_datasets(args.mpdd_root, args.btad_root, args.realiad_root, args.loco_root)
    print("[Extra Datasets Discovery]")
    for k, st in status.items():
        print(f"  - {k:10s}: {st['note']} ({st['root']})")

    # Real-IAD C1 uses its dedicated JSON reader in run_realiad_c1_5seed.py.
    run_keys = [k for k in ("mpdd", "btad") if status[k]["root"] is not None]
    if args.realiad_root and status["realiad"]["root"] is not None:
        run_keys.append("realiad")
    if args.include_loco and status["mvtec_loco"]["root"] is not None:
        run_keys.append("mvtec_loco")

    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path

    if not run_keys:
        print("[Info] No runnable extra datasets found locally; writing setup report.")
        write_extra_report(status, raw_csv, report_path, args)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = get_default_layers(args.backbone) or [13, 14, 15, 16, 17, 18, 19]
    extractor = FeatureExtractor(
        args.backbone,
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )
    deb_s32 = OrthogonalPositionDebiaser(
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=args.image_res, layers=layers, agg_method="mean")
    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "paper_test_cache_extra_dinov3_vitl16_512"

    completed = load_completed(raw_csv)
    t_all = time.perf_counter()

    for ds_key in run_keys:
        ds_root = status[ds_key]["root"]
        cats = status[ds_key]["categories"]
        print(f"\n==================== Extra Benchmark: {ds_key.upper()} ({len(cats)} cats) ====================")
        for idx_c, cat in enumerate(cats, 1):
            needed_jobs = [
                (k, sd)
                for k in args.shots
                for sd in args.seeds
                if (
                    (ds_key, cat, k, sd, "SubspaceAD") not in completed
                    or (ds_key, cat, k, sd, "Ours (LRM-AD)") not in completed
                )
            ]
            if not needed_jobs:
                print(f"  [{idx_c}/{len(cats)}] {ds_key}/{cat}: completed, skipping.")
                continue

            t_cat = time.perf_counter()
            adapter = StandardExtraDatasetAdapter(ds_key, ds_root, cat)
            all_train_paths = adapter.get_train_paths()
            te_data = load_or_extract_extra_test(
                extractor, adapter, args.image_res, layers, args.extract_batch_size, device, cache_dir
            )
            evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)
            bb_ms = te_data["backbone_ms"]
            print(
                f"\n  [{idx_c}/{len(cats)}] {ds_key}/{cat} "
                f"(N_test={len(te_data['img_labels'])}, F_test={'CACHE' if te_data['from_cache'] else 'EXTRACTED'}, bb={bb_ms:.2f}ms)"
            )

            for k_shot, sd in needed_jobs:
                need_b = (ds_key, cat, k_shot, sd, "SubspaceAD") not in completed
                need_o = (ds_key, cat, k_shot, sd, "Ours (LRM-AD)") not in completed
                tr_np, _ = extract_train_kshot(
                    extractor, all_train_paths, cat, k_shot, sd, args.image_res, layers, args.aug_count, args.extract_batch_size
                )
                met0 = met1 = None
                if need_b:
                    m0, sc0, fit0, sc_ms0, mem0 = run_subspace_ad(tr_np, te_data["test_raw_np"], args.image_res)
                    met0 = evaluator.evaluate(m0, sc0)
                    append_row(
                        raw_csv,
                        {
                            "dataset": ds_key,
                            "category": cat,
                            "k_shot": k_shot,
                            "seed": sd,
                            "method": "SubspaceAD",
                            **met0,
                            "Fit (ms)": fit0,
                            "Backbone (ms/img)": bb_ms,
                            "Scoring (ms/img)": sc_ms0,
                            "Inf Total (ms/img)": bb_ms + sc_ms0,
                            "Memory (MB)": mem0,
                        },
                    )
                    completed.add((ds_key, cat, k_shot, sd, "SubspaceAD"))

                if need_o:
                    m1, sc1, fit1, sc_ms1, mem1 = run_ours_lrm_ad(
                        tr_np, te_data["test_raw_t"], deb_s32, diffuser, 12, 0.95, 192, sd, args.image_res, device
                    )
                    met1 = evaluator.evaluate(m1, sc1)
                    append_row(
                        raw_csv,
                        {
                            "dataset": ds_key,
                            "category": cat,
                            "k_shot": k_shot,
                            "seed": sd,
                            "method": "Ours (LRM-AD)",
                            **met1,
                            "Fit (ms)": fit1,
                            "Backbone (ms/img)": bb_ms,
                            "Scoring (ms/img)": sc_ms1,
                            "Inf Total (ms/img)": bb_ms + sc_ms1,
                            "Memory (MB)": mem1,
                        },
                    )
                    completed.add((ds_key, cat, k_shot, sd, "Ours (LRM-AD)"))

                if met0 is not None and met1 is not None:
                    print(
                        f"    k={k_shot} s={sd} | SubspaceAD: I={met0['I-AUROC']:.4f} Comp={met0['Composite']:.4f} "
                        f"| Ours: I={met1['I-AUROC']:.4f} ({met1['I-AUROC']-met0['I-AUROC']:+.4f}) "
                        f"Comp={met1['Composite']:.4f} ({met1['Composite']-met0['Composite']:+.4f})"
                    )
            print(f"  --> {ds_key}/{cat} finished in {time.perf_counter()-t_cat:.1f}s")
            write_extra_report(status, raw_csv, report_path, args)

    print(f"\n[Extra Benchmarks Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    write_extra_report(status, raw_csv, report_path, args)


if __name__ == "__main__":
    main()
