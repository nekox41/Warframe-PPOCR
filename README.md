<p align="center">
  <img src="docs/assets/hero.png" alt="Warframe-PPOCR — 粉色猫耳 OC 与文字识别面板" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/nekox41/Warframe-PPOCR/releases"><img alt="Release" src="https://img.shields.io/github/v/release/nekox41/Warframe-PPOCR?style=flat-square&color=d885ad" /></a>
  <img alt="ONNX FP32" src="https://img.shields.io/badge/ONNX-FP32-7c92bc?style=flat-square" />
  <img alt="Models size" src="https://img.shields.io/badge/tiny_models-4.92_MiB-d885ad?style=flat-square" />
  <a href="https://github.com/nekox41/Warframe-PPOCR/actions/workflows/smoke.yml"><img alt="Model smoke test" src="https://github.com/nekox41/Warframe-PPOCR/actions/workflows/smoke.yml/badge.svg" /></a>
</p>

<h3 align="center">把游戏里的字，变成可以使用的文本。</h3>
<p align="center">面向 Warframe 简体中文界面的轻量 OCR · PP-OCRv6 tiny 微调 · RapidOCR 直接加载</p>
<p align="center"><a href="#三分钟上手">快速开始</a> · <a href="#实测表现">Benchmark</a> · <a href="#在网页里检查识别结果">网页演示</a> · <a href="docs/BENCHMARK.md">评测方法</a> · <a href="models/MODEL_CARD.md">模型说明</a></p>

## 这个项目做什么

最初只是想读准紫卡上的武器名和属性。后来加入了遗物奖励、仓库里的遗物和 Prime 部件：金色字、透明背景、自动换行，都是游戏里很常见、也很值得认真处理的细节。

这里提供的是一套**已经训练好的小模型**，而不是需要先跑一遍训练的 PaddleOCR 源码。检测和识别两个 ONNX 文件合计 **4.92 MiB**，用 RapidOCR + ONNX Runtime 就能在 CPU 上运行。识别结果带坐标，可以接进工具，也可以直接在网页里对照原图检查。

- **能直接用**：模型、字典、命令行和网页都在仓库里，推理无需安装 PaddlePaddle。
- **能看得清**：鼠标指向右侧文字，原图会高亮对应识别框，并显示局部切片。
- **结果有依据**：公开验证集索引、逐条预测、评测脚本与可下载的测试图片。

## 三分钟上手

建议使用 Python 3.12。当前公开测试环境是 Windows 11、Python 3.13.1、RapidOCR 3.10.0、ONNX Runtime 1.32.0。

```bash
git clone https://github.com/nekox41/Warframe-PPOCR.git
cd Warframe-PPOCR
python -m venv .venv
```

激活虚拟环境：Windows 用 `.venv\Scripts\activate`，Linux/macOS 用 `source .venv/bin/activate`。然后：

```bash
pip install -r requirements.txt
python ocr.py examples/riven.png --crop-scale 1.1
```

也可以从 Python 调用：

```python
from warframe_ocr import load_engine

ocr = load_engine(threads=4, crop_scale=1.1)
result = ocr("examples/relic-rewards.png")

if result.txts is not None:
    for text, score, box in zip(result.txts, result.scores, result.boxes):
        print(text, round(float(score), 4), box.tolist())
```

> `score` 是单条结果的置信度，不是这个模型在所有图片上的准确率。需要确认识别位置时，先看框，再看文字。

## 在网页里检查识别结果

```bash
python web/server.py
```

打开 **http://127.0.0.1:8765**。拖入截图、选择图片或 `Ctrl+V` 粘贴，右侧会显示文本、置信度、检测耗时、识别耗时和总耗时。悬停结果即可定位原图；还支持多图历史和复制文本 / JSON。

<p align="center"><img src="docs/assets/web-demo.jpg" alt="真实网页演示：右侧识别结果与左侧原图识别框联动" width="100%" /></p>

默认是 **ONNX CPU，4 线程**。可以调整线程数、最大检测边长与过滤阈值。训练时使用过 GPU，不代表网页推理也必须占用显卡。

> **2026-12-04 核验更新**：失败样例中发现了首字母被裁掉、对白字幕遮挡和识别框过紧的问题。原始 v0.1.0 数字与下载包保留；当前网页采用旧权重 + 1.1 倍识别上下文；同批指定目标匹配为紫卡 43/43、奖励 32/32、仓库 68/68（已见验证集调参结果，非盲测）。以下表格保留 v0.1.0 原始基线；修复与训练候选的完整对比见 [数据与边界核验](docs/DATA_REVIEW.md)。

## 实测表现

以下均为仓库中这两个 **最终 ONNX** 通过 RapidOCR 跑出的结果。测试机器为 **AMD Ryzen 5 5500X3D（6 核 12 线程）**，单请求顺序执行，ONNX Runtime CPU 4 线程、FP32；检测最大边长 2560，识别高度 48。

### 先看真实用法：完整截图 → 目标文字

这一步没有给模型预先裁好的文字。输入原始截图，经过检测、裁剪和识别后，再对照截图中的留出目标。

| 场景 | 原图数 | 正确目标 / 全部目标 | 目标文字完全匹配率¹ | 总耗时中位数 | 总耗时 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 紫卡 | 5 | 41/43 | **95.35%** | **84.7 ms** | 96.8 ms |
| 遗物奖励 | 30 | 32/32 | **100.00%** | **640.8 ms** | 684.8 ms |
| 仓库 | 30 | 66/68 | **97.06%** | **589.8 ms** | 691.6 ms |

¹ 忽略自动换行和空白差异，大小写、数字和标点仍须正确。紫卡按有完整标注的文字行匹配；遗物与仓库按原生名称文本块匹配。**这是已标注目标的准确率，不是整屏所有 HUD 文字的准确率。** 65 张原图中的目标同时满足检测图像留出和识别名称留出，按固定种子抽样；每图计时 3 次。

P95 的意思是：本次测试中，95% 的请求在这个时间以内完成。计时从内存图片进入 OCR 开始，到结果返回为止，**不含磁盘解码、上传和浏览器绘制**。桌面环境未做锁频或独占负载隔离，所以它是这台机器的实测值，不是对所有设备的承诺。

<p align="center"><img src="docs/assets/benchmark.svg" alt="完整截图的目标文字准确率和 CPU 延时" width="100%" /></p>

### 再拆开看：文字本身能读多准

给识别器正确裁剪好的文字，能够更清楚地看出问题出在“找框”还是“读字”。原生多行名称保留真实截图像素，只把各行按顺序展开为单行输入；不会重绘字体。

| 场景 | 文字样本 | 严格匹配 | 严格准确率 | 忽略空白准确率 | 字符错误率 CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| 紫卡 | 41 | 41/41 | 100.00% | 100.00% | 0.0000% |
| 遗物奖励 | 394 | 393/394 | 99.75% | 99.75% | 0.0186% |
| 仓库 | 878 | 873/878 | 99.43% | 99.89% | 0.0466% |
| **合计** | **1313** | **1307/1313** | **99.54%** | **99.85%** | **0.0366%** |

严格匹配要求大小写、空格、数字、标点全部相同。CER 则按编辑距离统计字的增删改，越低越好。识别器单个文字裁剪的耗时中位数为 **4.16 ms**，这不等于整张截图的 OCR 耗时。

### 检测框能找多全

在 218 张留出图上，以多边形 **IoU > 0.5** 一对一匹配，再汇总所有框。原生游戏界面使用有完整名称行标注的区域，紫卡使用完整卡片。

| 场景 | 图片数 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| 紫卡 | 5 | 100.00% | 100.00% | 100.00% |
| 遗物奖励 | 143 | 95.98% | 95.98% | 95.98% |
| 仓库 | 70 | 96.96% | 99.24% | 98.09% |
| **合计** | **218** | **96.83%** | **98.68%** | **97.74%** |

### 好看的数字，也需要看分母

- 遗物奖励的 **32/32** 表示这次抽中的 32 个留出名称都读对了，不能据此推出任意奖励画面都能 100% 识别。
- 紫卡留出集较小：41 个识别裁剪、5 张卡片。它很适合发现回归，不足以覆盖所有随机词缀、主题和分辨率。
- 这些留出集在训练中用于选优，因此公布的是**验证表现，不是新的第三方盲测**。当前覆盖紫卡、遗物奖励和仓库，聊天、任务 HUD、其他语言等还需要另做验证。

更完整的定义、置信区间、设置与结果见 [评测说明](docs/BENCHMARK.md)，原始机器可读结果见 [benchmark.json](benchmarks/results/benchmark.json)。

## 失败样例也留着

| 场景 | 标注 | 实际输出 |
| --- | --- | --- |
| 奖励文字裁剪 | `Mesa Prime 机体 蓝图` | `lesa Prime 机体 蓝图` |
| 完整紫卡 | `鳄神 Crita-visican` | `鳄神 Crita-visicar` |
| 完整仓库 | `Ember Prime 机体 蓝图` | `FEmber Prime 机 体 蓝图` |

这也是网页保留识别框和局部预览的原因：有时是某个字没读准，有时是边界或背景干扰。先把位置看清楚，比只盯着一个置信度分数更有帮助。全部逐条输出都在 [`benchmarks/results`](benchmarks/results)。

## 复现 Benchmark

```bash
# 从 v0.1.0 Release 下载测试图片，并校验 SHA256
python scripts/download_benchmark.py

# 使用相同的留出索引、阈值和随机种子
python scripts/benchmark.py --data benchmark-data --threads 4 --repeats 3
```

测试集通过 [GitHub Releases](https://github.com/nekox41/Warframe-PPOCR/releases/tag/v0.1.0) 单独分发，不让日常克隆仓库带上几百 MB 截图。默认命令会重新运行模型；`--summarize` 仅重新汇总已有逐条结果。

## 模型与目录

| 文件 | 用途 | 大小 |
| --- | --- | ---: |
| [`models/det.onnx`](models/det.onnx) | PP-OCRv6 tiny 文本检测 | 1.71 MiB |
| [`models/rec.onnx`](models/rec.onnx) | PP-OCRv6 tiny CTC 文字识别 | 3.21 MiB |
| [`models/keys.txt`](models/keys.txt) | 3497 字符的固定顺序字典 | UTF-8 |
| [`models/manifest.json`](models/manifest.json) | 模型来源、SHA256、输入形状 | JSON |

识别输入为动态批次和宽度的 `[N,3,48,W]`；推荐预处理形状 `[3,48,480]`。CTC 输出 **3499** 通道，包含 blank 和空格。模型内也嵌入了字符表，**请把检测模型、识别模型和字典作为一套使用**。

```text
models/             最终 ONNX、字典与校验信息
warframe_ocr/       RapidOCR 加载入口与检测评测器
web/                本地网页与服务端
examples/           三类真实示例截图
scripts/            命令行测试、评测与图表生成
benchmarks/         数据索引信息和逐条结果
training/           训练配置与数据处理记录
docs/               评测定义、模型说明和项目图
```

## 训练记录

本轮训练把紫卡、遗物奖励和仓库合并：识别 **22,481** 条训练 / **1,313** 条验证，检测 **2,165** 张训练 / **218** 张验证；新增原始截图 **1,949** 张。紫卡训练中保留了原有合成样本；新增奖励和仓库来自游戏实时渲染。9 个带私用区 UI 图标字符的识别样本被隔离。

新识别样本按去空白后的名称分组，检测图按连续 8 帧分组，避免相邻截图直接跨训练和验证。使用 RTX 5060 继续微调旧紫卡权重：识别 25 轮、检测 35 轮。字典扩展保留了旧字符与空格权重。

详细配置与约束见 [`training`](training) 和 [模型卡](models/MODEL_CARD.md)。这里提供推理权重和可下载的评测集；完整训练集与训练检查点未随仓库分发。

## 致谢与许可

感谢 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)、[RapidOCR](https://github.com/RapidAI/RapidOCR) 和 [ONNX Runtime](https://github.com/microsoft/onnxruntime)。项目代码沿用仓库的 MIT 许可；上游实现、模型来源与游戏素材另见 [第三方说明](THIRD_PARTY_NOTICES.md)。

横幅采用作者提供的 OC 参考，由内置 imagegen 绘制；[提示词](docs/assets/image-prompt.txt) 随项目保留。Warframe 与游戏素材归 Digital Extremes 等权利人所有，本项目为非官方工具。
