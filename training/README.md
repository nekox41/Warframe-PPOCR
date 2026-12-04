# 训练与导出

> 当前清理版数据：正式rec训练22481 / 验证1311，复核rec训练26217 / 验证1311；det训练2163 / 验证218。下表记载已发布权重的历史训练划分，原模型训练时尚未移除这些坏数据。

v0.2.1 已发布训练配置直接引用的全部训练 / 验证图片、字典、标签和检查点。先在仓库运行：

```bash
python scripts/download_data.py --all
python scripts/verify_data.py --decode-images
```

数据在 `dataset/warframe/`，检查点在 `training-checkpoints/`，大文件不进入Git提交。数据包和逐文件SHA256见 [数据清单](../datasets/manifest.json)。`--all`另包含原生文字块来源和完整图基准测试；只做训练可不下载这两组。

## 环境与来源

- 实际训练源码：PaddleOCR Git commit `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`，`ppocr/`、`tools/train.py`、`tools/eval.py` 无本地差异。
- GPU训练环境：Python3.13、Paddle GPU3.4.0、CUDA12.9、RTX5060。请按 [PaddlePaddle 安装指南](https://www.paddlepaddle.org.cn/install/quick) 安装适合自己平台的GPU版本，再安装该PaddleOCR提交的训练依赖。
- 训练和推理环境独立；仓库根目录 `requirements.txt` 是 RapidOCR 推理依赖。
- ONNX转换使用独立Python3.12 / Paddle CPU3.1.1 / Paddle2ONNX2.1.0环境，避免此前遇到的PIR兼容问题。最小转换依赖见 `requirements-export.txt`，并需满足PaddleOCR模型源码的导入依赖。

```bash
git clone https://github.com/PaddlePaddle/PaddleOCR.git
git -C PaddleOCR checkout dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf
```

## 数据与训练方式

| 版本 | 识别训练 / 验证 | 检测训练 / 验证 | 初始化与轮次 |
| --- | ---: | ---: | --- |
| 正式模型 | 22481 / 1313 | 2165 / 218 | 旧紫卡适配权重继续微调，rec25轮、det35轮 |
| 复核实验 | 26217 / 1313 | 不重训检测 | 正式rec best继续6轮，小学习率0.00001 |

原正式识别训练包含紫卡10214条（369真实、9845合成）、奖励4054条、仓库8213条。新数据按去空白后的完整名称分组，检测图按连续8帧分组；旧紫卡划分保留。多行名称按真实字形像素拆分/展开；不会重新绘制字体。

复核实验保守隔离124条质量候选、增补3860条真实单行。新行来自原训练划分，标签取原标注的连续子串；验证图片不加入训练。候选没有胜过正式权重加裁剪修复，因此正式ONNX仍采用原25轮/35轮版本，实验权重单独提供。

标签、字典顺序、已知遮挡/截字问题都保留，见 [数据核验](../docs/DATA_REVIEW.md)。检测ROI内有背景与额外UI，自动几何GT仍有待逐框修订，不能把现有F1当成全屏文字检测完整性结论。

## 训练与评估

在已经安装GPU Paddle的解释器中执行以下命令。脚本从本仓库读取数据和检查点，将临时绝对路径配置写到 `local/training-configs/`；模型保存到指定PaddleOCR目录的 `output/warframe_public_<版本>_<任务>/`，不覆盖原始检查点。

```bash
python scripts/train.py --paddle-root /path/to/PaddleOCR --task rec
python scripts/train.py --paddle-root /path/to/PaddleOCR --task det

# 单独复现六轮识别候选
python scripts/train.py --paddle-root /path/to/PaddleOCR --task rec --variant review

# 评估发布的正式 Paddle 检查点
python scripts/train.py --paddle-root /path/to/PaddleOCR --task rec --mode eval
```

支持 `--dry-run` 仅生成配置，以及 `--epochs N` 用于环境检查。完全复现训练过程还会受GPU、库版本和随机算子影响，不承诺跨硬件逐字节相同。

## 检查点内容

`training-checkpoints.zip` 提供以下初始化和最终参数，均包含训练所需的NRTR辅助头：

```text
pretrain_models/warframe_game_rec_init.pdparams
output/warframe_det_finetune/best_accuracy.pdparams
output/warframe_game_rec/best_accuracy.pdparams
output/warframe_game_det/best_accuracy.pdparams
output/warframe_review_rec/best_accuracy.pdparams
```

正式初始化已完成3495→3497字的参数迁移，保留原字符与空格权重，仅追加`[`和`]`。因此直接从发布的初始化权重训练即可，无需重做此前紫卡训练。

## 导出 RapidOCR ONNX

在转换环境中使用 `training/export_onnx.py`。脚本重建同一tiny推理网络、加载完整检查点、导出动态FP32 ONNX，并对Paddle与ONNX Runtime的输出做数值校验。rec只输出CTC分支，并嵌入字符表；NRTR不进入最终ONNX。

```bash
python training/export_onnx.py --paddle-root /path/to/PaddleOCR --task rec --weights training-checkpoints/output/warframe_game_rec/best_accuracy.pdparams --output local/export-rec
python training/export_onnx.py --paddle-root /path/to/PaddleOCR --task det --weights training-checkpoints/output/warframe_game_det/best_accuracy.pdparams --output local/export-det
```

导出为opset17，检测动态高宽、识别动态批次与宽度且高度48。数值误差必须小于0.001，否则脚本失败。实际公开脚本已用这两个正式检查点跑通，结果见 `export-validation.json`。转换工具和序列化元数据可能改变ONNX文件哈希；最终发布的原始推理权重SHA仍以 `models/manifest.json` 为准。

## 清理版划分

当前发布数据已移除两条截字/字幕遮挡识别验证样本及对应的两张检测训练ROI：rec训练22481（复核版26217）、验证1311；det训练2163、验证218。上表25/35轮模型的训练历史仍是原始划分，不能用清理后的输入精确重现旧权重。正式推理权重没有因此改动，当前基准在清理版数据上重跑。
