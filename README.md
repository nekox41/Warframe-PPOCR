<p align="center"><img src="docs/assets/hero.png" alt="Warframe-PPOCR OC 项目图" width="100%" /></p>

<h1 align="center">Warframe-PPOCR</h1>
<p align="center">轻量、高效、精准的Warframe OCR模型</p>
<p align="center">
  <a href="https://github.com/nekox41/Warframe-PPOCR/releases"><img alt="Release" src="https://img.shields.io/github/v/release/nekox41/Warframe-PPOCR?style=flat-square&color=d885ad" /></a>
  <img alt="ONNX FP32" src="https://img.shields.io/badge/ONNX-FP32-7c92bc?style=flat-square" />
  <img alt="4.92 MiB" src="https://img.shields.io/badge/tiny_models-4.92_MiB-d885ad?style=flat-square" />
  <a href="https://github.com/nekox41/Warframe-PPOCR/actions/workflows/smoke.yml"><img alt="Tests" src="https://github.com/nekox41/Warframe-PPOCR/actions/workflows/smoke.yml/badge.svg" /></a>
</p>
<p align="center"><a href="#快速启动">快速启动</a> · <a href="#基准测试">基准测试</a> · <a href="#模型与数据集">模型与数据集</a> · <a href="#训练与复现">训练与复现</a></p>

Warframe-PPOCR 基于 **PaddleOCR 的 PP-OCRv6 tiny**，针对 Warframe 简体中文界面微调文本检测与识别模型。训练覆盖紫卡、虚空遗物奖励，以及仓库中的遗物和 Prime 部件；新增素材直接取自游戏渲染，保留金色字、透明背景和自动换行等真实细节。多行名称使用原始像素拆分或展开，不重新绘制字体。

使用 RTX 5060 分别进行 **25 轮识别微调、35 轮检测微调**，并针对识别裁剪边界做回归修复。最终两个 FP32 ONNX 文件合计 **4.92 MiB**，可通过 RapidOCR 在 CPU 上运行。在相同的 1,311 条验证文字上，忽略空白后的整条匹配率由通用 tiny 的 **93.59%** 提升至 **100.00%**。下面同时提供原始裁剪和当前网页方案的完整截图结果，方便区分训练与推理设置的影响。

## 快速启动

建议使用 Python 3.12。推理只需要 RapidOCR 与 ONNX Runtime，无需安装 PaddlePaddle。最终模型和字典已包含在仓库中。

```bash
git clone https://github.com/nekox41/Warframe-PPOCR.git
cd Warframe-PPOCR
python -m venv .venv
```

激活虚拟环境：Windows 使用 `.venv\Scripts\activate`；Linux/macOS 使用 `source .venv/bin/activate`。

```bash
pip install -r requirements.txt
python ocr.py examples/riven.png --crop-scale 1.1
```

### 通过 RapidOCR 调用

`load_engine` 返回 RapidOCR 实例，配置好检测模型、识别模型和对应字典。`crop_scale=1.1` 给识别裁剪增加上下文，返回的检测框坐标保持不变。

```python
from warframe_ocr import load_engine

ocr = load_engine(threads=4, crop_scale=1.1)
result = ocr("examples/relic-rewards.png")

if result.txts is not None:
    for text, score, box in zip(result.txts, result.scores, result.boxes):
        print(text, float(score), box.tolist())
```

已有 RapidOCR 项目可以直接替换 `Det.model_path`、`Rec.model_path` 和 `Rec.rec_keys_path`。完整参数见 [加载代码](warframe_ocr/__init__.py)；模型、字典应成套使用。识别建议输入为 `[3,48,480]`，CTC 输出为 3499 通道。

### 使用网页快速体验

```bash
python web/server.py
```

打开 **http://127.0.0.1:8765**，拖入图片、选择文件或 `Ctrl+V` 粘贴截图。右侧显示识别文本、置信度、检测耗时、识别耗时和总耗时；鼠标指向结果时，原图高亮对应框，并显示局部切片。支持多图历史和复制文本 / JSON。

<p align="center"><img src="docs/assets/web-demo.jpg" alt="本地网页识别示例" width="100%" /></p>

默认使用 CPU 4 线程和 1.1 倍识别上下文，可在网页调整线程数、检测边长和过滤阈值。设置环境变量 `WF_OCR_CROP_SCALE=1.0` 可回退原始裁剪。

## 基准测试

对照使用 **RapidOCR 3.10.0 发布的通用 PP-OCRv6 tiny ONNX 权重**，保留其原始 6904 字字典，SHA256 与上游清单一致；本项目字典为 3497 字。两者均是 tiny 架构，输出字典规模不同，模型大小和延时也会受此影响。来源见 [RapidOCR 模型清单](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml) 与 [本次模型记录](benchmarks/comparison-20261204/generic-tight/benchmark.json)。

测试环境：**Ryzen 5 5500X3D · Windows 11 · ONNX Runtime 1.32.0 · FP32 · CPU 4 线程**。统一检测最大边长 2560、识别输入 `[3,48,480]`、阈值与图片，单请求顺序运行。四组原始输出全部公开，未用训练 FPS 换算推理延时。

### 文字识别：相同的 1311 条验证裁剪

| 模型 | 整条匹配（忽略空白） | 字符错误率（忽略空白，越低越好） | 严格整条匹配 | 单条识别中位延时 |
| --- | ---: | ---: | ---: | ---: |
| 通用 PP-OCRv6 tiny | 1227/1311 · **93.59%** | 0.6968% | 6.64% | 3.31 ms |
| Warframe-PPOCR | 1311/1311 · **100.00%** | 0.0000% | 99.69% | 2.85 ms |

通用模型经常省略 `Prime` 与中文之间的空格，因此严格匹配与去空白匹配差距较大。这里把两者一起公开；**主指标对两个模型应用相同的去空白规则**，保留大小写、数字和标点，不使用物品词典纠错。

### 场景测试：检测 → 裁剪 → 识别

紫卡和仓库保持原输入；遗物奖励按示例的固定相对位置截取奖励文字条，再送入 OCR。这个裁剪只在评测内存中进行，数据集图片、标签、划分和下载包均未改动。两个模型使用相同区域与 1.1 倍识别上下文。

**实际 OCR 输入分辨率（宽×高）：**

| 场景 | 原图分辨率 | 实际送入 OCR 的图片 | 图片数 |
| --- | --- | --- | ---: |
| 紫卡 | 352×489 | 352×489 | 5 |
| 遗物奖励 | 2560×1440 | **1306×102** 奖励条 | 26 |
| 遗物奖励 | 1920×1009 | **980×71** 奖励条 | 4 |
| 仓库 | 1920×1009 | 1920×1009 整屏 | 30 |

奖励区域固定为相对坐标 `(0.245, 0.36, 0.755, 0.43)`，在示例范围外预留少量边缘，保持原生像素，不缩放或重绘。30张奖励截图包含2人7张、3人11张、4人12张。准确率仍统计原有43条紫卡文字、32个奖励名称、68个仓库名称，未增加或改写标注；默认框裁剪对照保留在 [附录](docs/COMPARISON.md)。

| 场景 | 通用 PP-OCRv6 tiny | Warframe-PPOCR |
| --- | ---: | ---: |
| 紫卡 | 39/43 · 90.70% | 43/43 · 100.00% |
| 遗物奖励 | 31/32 · 96.88% | 32/32 · 100.00% |
| 仓库 | 49/68 · 72.06% | 68/68 · 100.00% |

<p align="center"><img src="docs/assets/comparison.svg" alt="清理数据后的通用 tiny 与本项目对照" width="100%" /></p>

### 完整管线延时：中位数 / P95

每个场景输入重复3次：奖励为90次固定区域请求，紫卡15次、仓库90次保持原图口径。计时从已经截好的内存图片进入OCR到结果返回，不含截屏、文件解码、ROI切片、HTTP上传和网页绘制。紫卡/仓库沿用原记录，奖励使用新固定区域实测，原整屏奖励耗时移至历史附录。

| 场景 | 通用 PP-OCRv6 tiny | Warframe-PPOCR |
| --- | ---: | ---: |
| 紫卡 | 54.1 / 58.0 ms | 51.9 / 72.0 ms |
| 遗物奖励（固定区域） | 57.8 / 80.1 ms | 56.6 / 77.0 ms |
| 仓库 | 486.3 / 549.3 ms | 462.9 / 541.0 ms |

四人奖励子集（12张、36次）：本项目中位延时 **64.4 ms**，P95 **87.5 ms**。奖励全体的原有32个留出名称仍为32/32。短条图片会由RapidOCR内部补边并对齐；实际检测张量尺寸及逐图记录见 [奖励区域评测](docs/REWARD_REGION_BENCHMARK.md)。

按相同区域运行：

```bash
python ocr.py examples/relic-rewards.png --scene rewards --players 4 --crop-scale 1.1
python scripts/benchmark_reward_region.py --threads 4 --repeats 3
```

`rewards` 模式用于完整截图；已经截好的奖励条直接使用默认 `full` 模式即可。`rewards` 模式只将奖励条送入模型，并把识别框映射回原截图坐标；四个奖励按列分别输出。网页默认仍处理拖入的整张图片，想体验这一口径可先裁出奖励条再拖入。

已确认的两条截字/遮挡识别样本及其对应检测训练ROI已从实际文件、标签和发布包中移除，两个模型使用同一份清理后的数据。排除清单见 [exclusions.json](datasets/exclusions.json)，原始取证图见 [核验报告](docs/DATA_REVIEW.md)。

**这些是已见验证集结果。** 识别的100%指1311条有效文字在去空白后全部匹配；完整图只评估标注目标，不代表整屏HUD或所有游戏画面。检测几何标注尚未全部逐框修订，现有F1仅作附录参考。

## 模型与数据集

小型模型和脚本直接放在 Git 中，完整训练 / 验证图片通过 [v0.2.1 Release](https://github.com/nekox41/Warframe-PPOCR/releases/tag/v0.2.1) 分发。每个数据包都有 SHA256；训练与验证包还包含逐文件校验索引。

| 下载 | 内容 |
| --- | --- |
| [正式 ONNX 模型](https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/warframe-ppocr-tiny-onnx.zip) | 检测 + 识别 + 3497 字字典 + 元数据；与仓库 `models/` 一致 |
| [通用 tiny 对照模型](https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/generic-ppocrv6-tiny-onnx.zip) | 上游原始 FP32 ONNX、原始字典与来源 SHA256 |
| [完整训练数据](https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/training-data.zip) | 清理后识别 22481 条、检测 2163 张；复核版识别 26217 条所引用的全部图片与标签 |
| [完整验证数据](https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/validation-data.zip) | 识别 1311 条、检测 218 张，含标签与字典 |
| [原生文字块来源](https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/source-crops.zip) | 13546 个原生文字块，供核验拆行、裁剪和遮挡 |
| [完整图评测数据](https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/benchmark-data.zip) | 1311 条识别裁剪、218 张检测图、65 张完整截图及目标索引 |
| [训练检查点](https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/training-checkpoints.zip) | 初始化权重、正式训练的 rec/det best、六轮实验候选 rec best |
| [数据清单](datasets/manifest.json) | 文件数量、标签索引数量、下载地址与 SHA256 |

下载训练、验证与检查点：

```bash
python scripts/download_data.py
python scripts/verify_data.py --decode-images
```

也可以只下载验证包：`python scripts/download_data.py --groups validation`。`--all` 会加上原生文字块与完整图评测包。从旧数据包升级时先运行 `python scripts/cleanup_dataset.py` 清除已确认问题项及更新索引。已有其他本地文件如果与发布版本不一致，下载器会停止，避免覆盖修改。

## 训练与复现

当前可下载的训练标签保留两套：清理版 **22481 / 1311** 识别样本与 **2163 / 218** 检测图片；复核实验隔离 124 条质量候选，增补 3860 条真实单行，形成 **26217 / 1311** 识别划分。六轮候选未优于“正式权重 + 裁剪修复”，因此单独提供。正式权重的历史训练曾使用2165张检测图；本次仅清理数据和重测，不更换模型权重。

新识别数据按去空白名称分组，检测图按连续 8 帧分组；旧紫卡划分保留。紫卡包含已有真实与合成训练样本，新增奖励和仓库来自游戏原生渲染。具体处理、配置、PaddleOCR 版本和 GPU 环境见 [训练说明](training/README.md)。

在安装好 Paddle GPU 环境的独立 PaddleOCR 源码目录上训练：

```bash
python scripts/train.py --paddle-root /path/to/PaddleOCR --task rec
python scripts/train.py --paddle-root /path/to/PaddleOCR --task det
```

复现完整基准测试：

```bash
python scripts/download_benchmark.py
python scripts/compare_models.py --threads 4 --repeats 3
python scripts/benchmark_reward_region.py --threads 4 --repeats 3
python scripts/render_comparison.py
```

整图历史基线仍可用 `python scripts/benchmark.py --crop-scale 1.1 --output local/my-benchmark`；当前奖励速度使用独立的固定区域脚本。对照脚本自动下载并核验通用 tiny 权重，依次运行两组权重 × 两种裁剪上下文，保存每张图的文字、坐标和耗时。图表可用 `python scripts/render_comparison.py` 重建。

## 许可与致谢

感谢 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)、[RapidOCR](https://github.com/RapidAI/RapidOCR) 和 [ONNX Runtime](https://github.com/microsoft/onnxruntime)。项目代码使用 MIT 许可，上游实现、模型来源和游戏图片另见 [第三方说明](THIRD_PARTY_NOTICES.md)；游戏图片不因上传而变成 MIT 素材。

项目图使用作者提供的 OC 参考，由 imagegen 绘制，[提示词](docs/assets/image-prompt.txt) 随仓库保留。Warframe 为 Digital Extremes 的作品，本项目为非官方工具。
