# DPLM-AD

**Position-Debiased Piecewise-Linear Manifolds for Training-Free Few-Shot Anomaly Detection**

[Preprint](https://arxiv.org/abs/2611.35541) · [Datasets and checkpoints](docs/DATASETS.md) · [Reproduction guide](docs/REPRODUCE.md) · [Results and provenance](results_paper/README.md) · [中文说明](docs/README_CN.md)

This repository accompanies manuscript revision **v043**. The linked preprint has an earlier title and experimental scope. DPLM-AD fits a normal model from a few reference images without updating the backbone. It removes probe-derived positional directions before clustering and local PCA. The original test features guide graph diffusion, so the model can use spatial cues within an image while comparing appearances across images.

## Check the results first

Run from the repository root with Python 3.11 or 3.12. The first command uses only the Python standard library and does not need images, model weights, network access or a GPU.

```bash
python tools/verify_results.py
```

It checks file hashes, recomputes **3,636 structural and 360 LOCO category-level means** from five-seed runs, prints the All-27 results and runs the LSAD checks for Supplementary Table S7. To audit the fixed-rank and variance controls, install the smaller analysis environment.

```bash
python -m pip install -r requirements-analysis.txt
python results_paper/tables/verify_stage.py
python tools/verify_rank_variance.py
```

### One-shot results on All-27

Mean scores (%) on MVTec AD and VisA, averaged over 27 categories and five reference draws. The common backbone is DINOv3-L/16 at 512 px. LSAD denotes our reimplementation. The two-patch crop affects image scoring only.

| Method | I-AUROC | P-AUROC | AUPRO | P-AUPR | Composite |
|---|---:|---:|---:|---:|---:|
| SubspaceAD | 94.05 | 97.48 | 93.96 | 50.62 | 95.17 |
| LSAD, full | 94.40 | 98.15 | 94.32 | **58.19** | 95.63 |
| LSAD, crop-2 | 95.13 | 98.15 | 94.32 | **58.19** | 95.87 |
| DPLM-AD | **95.41** | 98.15 | **95.24** | 55.88 | **96.27** |

Composite is the arithmetic mean of I-AUROC, P-AUROC and AUPRO. The [paired results](results_paper/tables/01_structural66.csv) cover one, two and four references. [MVTec LOCO AD](results_paper/tables/03_LOCO.csv) is evaluated separately.

## Run DPLM-AD

Install a matching [PyTorch and torchvision build](https://pytorch.org/get-started/locally/) for your platform in a fresh environment. Then run

```bash
python -m pip install -r requirements.txt
python -m tools.smoke_test
python -m pytest -q tests
```

The CPU smoke test uses synthetic patch features and exercises positional projection, local OAS PCA, residual scoring, diffusion and top-1% pooling. For an image benchmark, [prepare the data and DINOv3 checkpoint](docs/DATASETS.md), then run the paired benchmark.

```bash
python tools/check_inputs.py mvtec_ad visa
python -m scripts.run_vs_localsubspace_5seed
```

Use a GPU with adequate memory and space for feature caches. The [experiment guide](docs/REPRODUCE.md) gives a smaller run, the external benchmarks and the order of the mechanism experiments.

## Repository map

| Path | Purpose |
|---|---|
| [lrm_ad/](lrm_ad/) | Projection, manifold fitting and graph diffusion. Historical module names are retained for compatibility. |
| [src/](src/) | Feature extraction, datasets, global baseline and our local baseline implementation |
| [scripts/](scripts/) | Matched experiments, ablations, pose controls and transfer |
| [experiments/rank_variance/](experiments/rank_variance/) | Fixed-rank stage interaction and variance-matched controls |
| [results_paper/](results_paper/) | Frozen numeric evidence for v043, separate from new outputs |
| [tools/](tools/) and [tests/](tests/) | Data preparation, validation, smoke test and unit tests |

For the paper configuration, start from the benchmark scripts. The general-purpose `main.py` and individual class defaults also expose earlier model variants. The paper uses the Euclidean local model, OAS shrinkage and a shared positional complement.

## Licenses

| Material | License |
|---|---|
| DPLM-AD source code, experiment scripts and verification tools | [Apache License 2.0](LICENSE) |
| Experimental measurements and summaries produced by the DPLM-AD authors under `results_paper/` | [Creative Commons Attribution 4.0 International (CC BY 4.0)](results_paper/LICENSE.txt) |

The [results index](results_paper/README.md#license-and-attribution) identifies the licensed data and gives the attribution for reuse. Upstream code notices are listed in [THIRD_PARTY.md](THIRD_PARTY.md). The six benchmark datasets are available from their original providers under their respective terms. See the [official download links and setup instructions](docs/DATASETS.md#official-downloads).

## Attribution

This work builds on [SubspaceAD](https://github.com/CLendering/SubspaceAD). The included LSAD implementation was developed for these comparisons.
If you find this code or our work helpful in your research, please consider citing our paper:

> **DPLM-AD** by Jianming Liu, Fanhong Zeng, Fan Xu, Weihuang Nie ([arXiv:2611.35541](https://arxiv.org))

```bibtex
@article{liu2026dplm,
  title={Position-Debiased Piecewise-Linear Manifolds for Training-Free Few-Shot Anomaly Detection},
  author={Liu, Jianming and Xu, Fan},
  journal={arXiv preprint arXiv:2611.35541},
  year={2026}
}
