"""Paired DPLM-AD candidate-set ablation using the paper's frozen test features."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import EdgePreservingGraphDiffusion, tvar_image_score, upsample_anomaly_map
from lrm_ad.manifold import LocalRiemannianManifold, normalize_sphere
from scripts.run_paper_main_5seed import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    DEFAULT_TEST_CACHE_DIR,
    FastExactEvaluator,
    FeatureExtractor,
    extract_train_kshot,
    get_dataset_handler,
    get_default_layers,
    load_or_extract_test_features,
)

METRICS = ["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite"]
KEYS = ["dataset", "category", "k_shot", "seed"]
RAW = ROOT / "results/candidate_filter_paired_raw.csv"
MAIN = ROOT / "results/paper_main_5seed_raw.csv"
SUMMARY = ROOT / "results/candidate_filter_paired_summary.csv"


@torch.no_grad()
def paired_patch_scores(fitted, query):
    """Score each cluster once. A strict increase means no tied best cluster survived."""
    flat = query.reshape(-1, query.shape[-1])
    similarities = normalize_sphere(flat) @ fitted.centroids_.T
    keep = similarities > 0
    keep.scatter_(1, similarities.argmax(dim=1, keepdim=True), True)
    distances = []
    for cluster in fitted.clusters_:
        score, *_ = fitted._score_dual_metric_cluster(
            flat,
            cluster,
            alpha=0.0,
            sigma_min2=1e-6,
            sigma_power=0.0,
            dof_norm=False,
            use_sigma_norm=False,
        )
        distances.append(score)
    distances = torch.stack(distances, dim=1)
    full = distances.amin(dim=1)
    guarded = distances.masked_fill(~keep, float("inf")).amin(dim=1)
    shape = query.shape[:-1]
    return guarded.reshape(shape), full.reshape(shape), (~keep).sum()


@torch.no_grad()
def evaluate_pair(fitted, raw, projected, evaluator, diffuser):
    maps = {"on": [], "off": []}
    image_scores = {"on": [], "off": []}
    excluded, pruned = 0, 0
    max_check_error = 0.0
    for st in range(0, len(raw), 4):
        batch = raw[st : st + 4]
        query = projected[st : st + 4]
        on, off, removed = paired_patch_scores(fitted, query)
        if st == 0:
            production = fitted.score(
                query[0], k_c=12, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False
            )
            torch.testing.assert_close(on[0], production, atol=2e-5, rtol=2e-5)
            max_check_error = (on[0] - production).abs().max().item()
        num_changed = int((on > off).sum().item())
        excluded += num_changed
        pruned += int(removed.item())
        for name, patches in (("on", on), ("off", off)):
            if name == "off" and num_changed == 0:
                maps[name].extend(maps["on"][-len(batch) :])
                image_scores[name].extend(image_scores["on"][-len(batch) :])
                continue
            pixels = upsample_anomaly_map(diffuser.diffuse(batch, patches), (512, 512)).cpu().numpy()
            maps[name].extend(pixels)
            image_scores[name].extend(tvar_image_score(pixels, rho=1.0).tolist())
    metrics_on = evaluator.evaluate(maps["on"], image_scores["on"])
    metrics_off = evaluator.evaluate(maps["off"], image_scores["off"]) if excluded else metrics_on
    counts = {
        "test_images": len(raw),
        "patches": raw.shape[0] * raw.shape[1] * raw.shape[2],
        "clusters": len(fitted.clusters_),
        "pruned_candidates": pruned,
        "excluded_optima": excluded,
        "first_image_max_abs_check": max_check_error,
    }
    for name in METRICS:
        counts["on_" + name] = metrics_on[name]
        counts["off_" + name] = metrics_off[name]
    return counts


def summarize(rows):
    data = pd.DataFrame(rows)
    records = []
    for shot, shot_data in data.groupby("k_shot"):
        groups = list(shot_data.groupby("dataset")) + [("All-27", shot_data)]
        for group, frame in groups:
            patches = int(frame.patches.sum())
            candidates = int((frame.patches * frame.clusters).sum())
            pruned = int(frame.pruned_candidates.sum())
            excluded = int(frame.excluded_optima.sum())
            for name in METRICS:
                means = frame.groupby("seed")[["on_" + name, "off_" + name]].mean() * 100.0
                delta = means.iloc[:, 0] - means.iloc[:, 1]
                avg = delta.mean()
                if delta.std() == 0:
                    ci, p = (np.nan, np.nan), np.nan
                else:
                    ci = stats.t.interval(0.95, len(delta) - 1, loc=avg, scale=delta.sem())
                    p = stats.ttest_1samp(delta, 0.0).pvalue
                records.append(
                    dict(
                        dataset=group,
                        k_shot=shot,
                        metric=name,
                        pairs=len(frame),
                        on_pct=means.iloc[:, 0].mean(),
                        off_pct=means.iloc[:, 1].mean(),
                        on_minus_off_pp=avg,
                        max_abs_pair_pp=100 * (frame["on_" + name] - frame["off_" + name]).abs().max(),
                        ci95_low_pp=ci[0],
                        ci95_high_pp=ci[1],
                        p_paired_t=p,
                        patches=patches,
                        excluded_optima=excluded,
                        excluded_optima_pct=100 * excluded / patches,
                        candidates=candidates,
                        pruned_candidates=pruned,
                        pruned_candidates_pct=100 * pruned / candidates,
                    )
                )
    pd.DataFrame(records).to_csv(SUMMARY, index=False)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", nargs="+", type=int, choices=[1, 2, 4], default=[1, 2, 4])
    parser.add_argument("--weights", default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3-repo", default=DEFAULT_DINOV3_REPO)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    paper = pd.read_csv(MAIN)
    paper = paper[paper.method.eq("Ours (LRM-AD)")].set_index(KEYS).sort_index()
    if not paper.index.is_unique or len(paper) != 405:
        raise ValueError("Expected 405 distinct DPLM-AD pairs in the reference main table")
    rows = pd.read_csv(RAW).to_dict("records") if RAW.exists() else []
    done = {tuple(r[key] for key in KEYS) for r in rows}
    if len(done) != len(rows) or not done.issubset(set(paper.index)):
        raise ValueError("Unexpected or duplicate results in the resume file")
    if len(done) == len(paper):
        summarize(rows)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("The paper benchmark requires CUDA.")
    backbone = "dinov3_vitl16"
    layers = get_default_layers(backbone)
    extractor = FeatureExtractor(
        backbone,
        backend="torch_hub",
        weights_path=args.weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )
    debias = OrthogonalPositionDebiaser(
        position_rank=32,
        cache_dir=ROOT / ".cache/lrm_ad/debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=512, layers=layers, agg_method="mean")
    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    roots = {"mvtec_ad": ROOT / "datasets/mvtec-ad", "visa": ROOT / "datasets/VisA_pytorch/1cls"}
    for (ds, cat), original in paper.groupby(level=["dataset", "category"]):
        jobs = [key for key in original.index if key not in done and key[2] in args.shots]
        if not jobs:
            continue
        paths = get_dataset_handler(ds, str(roots[ds]), cat).get_train_paths()
        td = load_or_extract_test_features(
            None, ds, str(roots[ds]), cat, 512, layers, 8, device, DEFAULT_TEST_CACHE_DIR
        )
        assert td["from_cache"]
        evaluator = FastExactEvaluator(td["img_labels"], td["gt_masks"], device)
        raw = td["test_raw_t"].to(device)
        projected = torch.cat([debias.transform(block)[0] for block in raw.split(8)])
        del td
        for key in jobs:
            _, _, shot, seed = key
            train, _ = extract_train_kshot(extractor, paths, cat, shot, seed, 512, layers, 30, 8)
            features, _ = debias.transform(torch.from_numpy(train).to(device))
            fitted = LocalRiemannianManifold(
                n_clusters=12,
                tau=0.95,
                r_max=192,
                shrinkage="oas",
                metric="cone_euclidean",
                seed=seed,
                device=device,
            ).fit(features)
            del features, train
            result = evaluate_pair(fitted, raw, projected, evaluator, diffuser)
            row = dict(zip(KEYS, key))
            row.update(result)
            row["main_max_abs_pp"] = max(
                abs(result["on_" + m] - paper.loc[key, m]) * 100 for m in METRICS
            )
            assert np.isfinite(list(result.values())).all()
            rows.append(row)
            tmp = RAW.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            os.replace(tmp, RAW)
            print(
                f"{len(rows)}/{len(paper)} {key}: excluded {row['excluded_optima']}/{row['patches']}; main max diff {row['main_max_abs_pp']:.6g} pp",
                flush=True,
            )
            del fitted
        del raw, projected, evaluator
    if len(rows) == len(paper):
        summarize(rows)


if __name__ == "__main__":
    main()
