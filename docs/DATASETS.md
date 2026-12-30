# Datasets and checkpoints

Download each dataset from its provider, accept the applicable terms and retain the original train/test split. Put the data under `datasets/` at the project root. Keep class names and case unchanged. No images, masks or model weights are included.

## Official downloads

| Dataset | Categories | Expected layout under `datasets/` | Access |
|---|---:|---|---|
| [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | 15 | `mvtec-ad/<class>/{train/good,test,ground_truth}` | CC BY-NC-SA 4.0 |
| [VisA](https://registry.opendata.aws/visa/) | 12 | `VisA_pytorch/1cls/<class>/{train/good,test,ground_truth/bad}` | CC BY 4.0. Use the [one-class split](https://github.com/amazon-science/spot-diff). |
| [Real-IAD](https://realiad4ad.github.io/Real-IAD/) | 30 | `Real-IAD/realiad_jsons/` and `Real-IAD/realiad_1024_c1/` | Follow provider access instructions. Use camera C1. |
| [MPDD](https://github.com/stepanje/MPDD) | 6 | `MPDD/<class>/{train/good,test,ground_truth}` | [License](https://github.com/stepanje/MPDD/blob/main/LICENSE) |
| [BTAD](https://github.com/pankajmishra000/VT-ADL#beantech-anomaly-detection-dataset---btad) | 3 | `BTAD/{01,02,03}/{train/ok,test/ok,test/ko,ground_truth/ko}` | CC BY-SA 4.0 per the authors. Preserve leading zeros. [University of Udine download](https://avires.dimi.uniud.it/papers/btad/btad.zip) |
| [MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad) | 5 | `mvtec-loco/<class>/{train/good,test,ground_truth}` | CC BY-NC-SA 4.0. Keep logical and structural anomalies separate. |

## Prepare VisA

Extract the original archive under `datasets/VisA_20220922`, with paths in `split_csv/1cls.csv` relative to that folder. Use a fresh destination.

```bash
python -m tools.prepare_visa --split-type 1cls --data-folder datasets/VisA_20220922 --save-folder datasets/VisA_pytorch --split-file datasets/VisA_20220922/split_csv/1cls.csv
```

## External benchmarks

For Real-IAD use one `<category>.json` per category. Preserve the JSON prefix and relative image and mask paths under `realiad_1024_c1/`. Keep the `_C1_` files and associated masks. Use the dedicated C1 runner. For LOCO preserve `ground_truth/<anomaly_type>/<image_stem>/000.png` and any additional masks.

## Backbone

Obtain [DINOv3](https://github.com/facebookresearch/dinov3) and request the ViT-L/16 LVD-1689M checkpoint through the provider. Install the backbone dependencies as required. The default locations are

- `third_party/dinov3/dinov3/hub/backbones.py` inside the official checkout
- `checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`

Alternatively set `DINOV3_REPO_DIR` to the checkout root and `DINOV3_WEIGHTS` to the checkpoint file. Load only trusted code, weights and caches. The optional [DINOv2](https://github.com/facebookresearch/dinov2) comparisons use `checkpoints/dinov2_vitl14_pretrain.pth` and the Hugging Face model `facebook/dinov2-with-registers-giant`.

```bash
python tools/check_inputs.py mvtec_ad visa mpdd btad realiad mvtec_loco
```

Pass only the datasets you plan to use. Add `--data-only` to skip checkpoint checks. The tool checks layout and expected categories. It cannot validate every annotation or the contents of a checkpoint.
