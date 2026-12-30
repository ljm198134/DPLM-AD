# Attribution and redistribution

## Upstream code

This project builds on [SubspaceAD by Lendering et al.](https://github.com/CLendering/SubspaceAD), CVPR 2026. See [the original paper](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html), [upstream license](https://github.com/CLendering/SubspaceAD/blob/main/LICENSE) and the [included Apache License 2.0](LICENSES/Apache-2.0.txt).

The shared driver `main.py`, `src/subspacead/` and VisA preparation utility derive from that distribution. This research version adds or adapts DINOv3 extraction, local fitting, feature projection, diffusion, evaluation, path handling and experiment entry points. The VisA preparation utility preserves Amazon’s Apache-2.0 notice and credits the PromptAD version from which it was adapted. [SPot-the-Difference](https://github.com/amazon-science/spot-diff) · [Bundled SpotDiff notice](LICENSES/SpotDiff-NOTICE.txt) · [PromptAD VisA script](https://github.com/FuNz-0/PromptAD/blob/master/datasets/prepare_visa_public.py)

The LocalSubspaceAD baseline is our reimplementation following [Pröll and Hegenbart](https://arxiv.org/abs/2611.32424v1). The legacy tag `official` in run logs identifies a configuration with border cropping and does not indicate code supplied by those authors.

## License scope

The DPLM-AD code, including the analysis and verification tools, is released under the [Apache License 2.0](LICENSE). The authors’ experimental results are released under [CC BY 4.0](results_paper/LICENSE.txt). The [results index](results_paper/README.md#license-and-attribution) describes attribution and identifies material from other sources. External datasets and weights remain under their respective terms. [Official access links](docs/DATASETS.md)
