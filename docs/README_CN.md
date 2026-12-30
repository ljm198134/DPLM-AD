# DPLM-AD 使用说明

本仓库对应论文 v043。核对论文数值无需下载图像、模型或配置 GPU。在仓库根目录运行

```bash
python tools/verify_results.py
python -m pip install -r requirements-analysis.txt
python results_paper/tables/verify_stage.py
python tools/verify_rank_variance.py
```

[结果索引](../results_paper/README.md)说明原始运行记录、论文汇总表与复算范围。LSAD 为本文团队重新实现的对照方法。768 px 结果用于分析分辨率和归一化的影响，与 512 px 主实验分开报告。

重新运行图像实验时，按[数据集与权重说明](DATASETS.md)从各提供方下载文件，再按[复现指南](REPRODUCE.md)准备环境、测试和运行。建议先完成一个随机种子、单样本的 MVTec AD 实验。请保留 `results_paper/` 原始文件，避免将不同配置的续跑记录混合。

## 许可和下载

DPLM-AD 代码及核验脚本采用 [Apache-2.0](../LICENSE)。作者生成的实验数值和汇总采用 [CC BY 4.0](../results_paper/LICENSE.txt)。复用实验结果时，请按[结果索引](../results_paper/README.md#license-and-attribution)署名并标明改动。六个公开数据集由各自提供方分发。[官方下载入口](DATASETS.md#official-downloads)
