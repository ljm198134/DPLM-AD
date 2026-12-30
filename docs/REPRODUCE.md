# Reproducing the experiments

Start in the repository root. For an offline audit see [results](../results_paper/README.md). For new runs, follow the [environment setup](../README.md) and [dataset guide](DATASETS.md). Create a fresh output folder. Several research scripts resume from previous rows, and their keys may omit configuration changes. Use independent output paths or fresh worktrees when changing a backbone, resolution or normalization.

## Matched runs

```bash
python -c "from pathlib import Path; Path('results').mkdir(exist_ok=True)"
python -m scripts.run_vs_localsubspace_5seed --datasets mvtec_ad --shots 1 --seeds 0 --raw_csv results/quick.csv --report_path results/quick.md
```

This smaller run still covers all 15 MVTec AD categories. For the full paired comparison, use

```bash
python -m scripts.run_vs_localsubspace_5seed
python -m scripts.run_realiad_c1_5seed
python -m scripts.run_extra_benchmarks_5seed
```

The first command covers MVTec AD and VisA. Defaults use one, two and four normal references, seeds 0 through 4, 512 px and 30 augmentations per reference. MVTec AD transistor keeps its orientation. The second command reads Real-IAD C1 JSON metadata. The last discovers available MPDD, BTAD and LOCO datasets. Check the reported coverage. The optional `--realiad_root` in the last command is for a converted directory layout only.

## Controls and mechanism studies

Run the relevant groups in order. Inspect each runner with `--help` for paths and options. The backbone comparison uses additional weights.

```bash
python -m scripts.run_paper_main_5seed
python -m scripts.run_paper_ablation_5seed
python -m scripts.run_paper_backbones_5seed

python -m scripts.run_tip_mechanism_study
python -m scripts.run_tip_reviewer_verifications

python -m scripts.run_small_k_collapse_study
python -m scripts.run_fixed_rank_control
python -m scripts.run_p0_decoupling_and_randproj

python experiments/rank_variance/scripts/run_expA_fixed128_stage.py
python experiments/rank_variance/scripts/run_expB_highvar_varmatched.py
python experiments/rank_variance/scripts/analyze_expA_and_expB.py
```

The two-method main run supplies timing and backbone controls. Use the paired LSAD runner for the All-27 scores in table file 01. Historical names such as `LRM-AD` occur in scripts and logs. Candidate filtering, pose and geometry studies have separate entry points under [scripts](../scripts/).

New runs write under `results/` or the rank study folder. The offline verifiers always read the frozen `results_paper/` snapshot. They do not automatically compare newly trained fits. The archive includes measurements for the 768 px LSAD diagnostics and an offline check, without a complete regeneration pipeline for every diagnostic or manuscript figure.

## Validation environment

CPU checks used Python 3.12, PyTorch 2.13 CPU, torchvision 0.28, NumPy 2.4, pandas 3.0, SciPy 1.17 and scikit-learn 1.8. These describe the packaging checks only. GPU timings depend on hardware, caching and precision. The paper benchmarks used an RTX 4090.
