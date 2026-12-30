# Numeric evidence for v043

[Table dictionary](tables/README.txt) · [Structural categories](tables/01_structural66.csv) · [LOCO](tables/03_LOCO.csv) · [LSAD diagnostics](tables/21a_S7_resolution.csv)

| Directory | Origin | Contents |
|---|---|---|
| tables | v043 results archive | 25 CSV files, the 768 px JSON, table dictionary and two verification scripts |
| runs | Selected experiment outputs | 29 CSV files with paired runs, ablations, sensitivity and external evaluations |
| rank_variance | Fixed-rank and variance study | Eight CSV files with experiment A and B measurements and analyses |

The 66 structural categories comprise 27 development and 39 external categories. LOCO adds five categories. Read BTAD category IDs as strings. Blank cells indicate missing comparisons. Check individual headers for units before combining percentages and fractions. Keep full precision until reporting.

The paired All-27 source is `runs/vs_localsubspace_5seed_raw.csv`. The earlier two-method main run is retained for timing and controls. Small score differences exist between these runs. The tag `official` denotes our LSAD crop-2 configuration. Resolution and LayerNorm diagnostics use their own seeds and subsets. Do not substitute their seed-0 baseline for the five-seed series.

Run from the parent directory of `results_paper`.

```bash
python tools/verify_results.py
python -m pip install -r requirements-analysis.txt
python results_paper/tables/verify_stage.py
python tools/verify_rank_variance.py
```

The first command checks the [66 file digests](SHA256SUMS), recomputes 3,636 structural and 360 LOCO means, and invokes the S7 checks. The second verifier checks stage contrasts and Holm adjustments. The last recomputes 144 fixed-rank and 534 variance-control rows in a temporary directory. These checks operate on recorded measurements. They do not run a backbone or certify every figure from raw images.

## License and attribution

The DPLM-AD authors license the experimental measurements and result summaries they produced in this archive under Creative Commons Attribution 4.0 International (CC BY 4.0). The license text is included with the results. [License text](LICENSE.txt) · [License deed](https://creativecommons.org/licenses/by/4.0/)

Please credit **Jianming Liu, Fanhong Zeng, Fan Xu, and Weihuang Nie, DPLM-AD experimental results (v043)**, link to the release and the license, and indicate any changes when sharing adapted results. The [DPLM-AD preprint](https://arxiv.org/abs/2611.35541) provides the paper citation.

Third-party material retains its original terms. This includes published reference values identified in the comparison tables, such as the `reported10_*` fields in `21a_S7_benchmarks.csv`. Obtain the source datasets from the [original providers](../docs/DATASETS.md). The accompanying analysis and verification code is covered by the [Apache License 2.0](../LICENSE).
