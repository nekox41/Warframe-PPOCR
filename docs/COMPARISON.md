# 通用 PP-OCRv6 tiny 与 Warframe-PPOCR 对照

> 本页遗物奖励延时是历史整屏输入口径。当前README改用固定奖励区域，实际输入分辨率、延时和数据不变证明见 [奖励区域评测](REWARD_REGION_BENCHMARK.md)。紫卡和仓库输入口径保持不变。

清理版：识别验证输入1311条；2条独立确认的损坏样本与2张对应检测训练ROI已移除。排除清单见 [exclusions.json](../datasets/exclusions.json)。

2026-12-04 在同一台电脑按固定顺序重新测试：`generic-tight` → `warframe-tight` → `generic-context` → `warframe-context`。训练已退出，数据包压缩安排在全部计时结束后。普通桌面后台负载未隔离，未锁频，不把几毫秒的变化当成确定的速度提升。

## 权重、字典与预处理

通用模型使用 [RapidAI/RapidOCR v3.10.0 的模型登记清单](https://github.com/RapidAI/RapidOCR/blob/v3.10.0/python/rapidocr/default_models.yaml) 中的原始 FP32 tiny ONNX。下载器核对两个上游 SHA256，提取识别 ONNX 内置的 6904 字字典并检查 6906 个 CTC 通道，没有套用项目字典或重新训练。正式 Warframe 模型为此前选定的 3497 字 / 3499 通道模型。

| 模型 | 检测 SHA256 | 识别 SHA256 |
| --- | --- | --- |
| 通用 tiny | `f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5` | `e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b` |
| Warframe | `7104c7f5ba36f51d73e3a2bb1e19d22bb8b8fe8756e7f9db17618e64d85a0494` | `34d768d89c62b8c8a09b007594c05bdf90692d549126ba77f21d4774ee9b5d8a` |

两者统一使用 RapidOCR 3.10.0 / ONNX Runtime 1.32.0、CPU 4 个 intra-op 线程和 1 个 inter-op 线程、FP32、关闭方向分类、最大检测边长 2560、识别预处理 `[3,48,480]`、DB阈值0.2、框阈值0.4、unclip1.4、文字过滤0.5。**这是同一游戏数据协议下的通用权重表现，不是上游公布的通用场景成绩或完全默认参数成绩。** 字典缩小也是项目适配的一部分，模型大小与速度不能全部归因于微调。

`tight` 为原始识别裁剪；`context` 在框中心按宽高各扩大到1.1倍，只改变识别输入，不改变检测坐标。通用模型也完整测试了两个值，避免只给项目模型额外的推理条件。

## 准确率

| 方案 | 识别严格匹配 | 识别去空白匹配 | 紫卡目标 | 奖励目标 | 仓库目标 |
| --- | ---: | ---: | ---: | ---: | ---: |
| generic-tight | 87/1311 | 1227/1311 | 40/43 | 29/32 | 49/68 |
| warframe-tight | 1307/1311 | 1311/1311 | 41/43 | 32/32 | 66/68 |
| generic-context | 87/1311 | 1227/1311 | 39/43 | 31/32 | 49/68 |
| warframe-context | 1307/1311 | 1311/1311 | 43/43 | 32/32 | 68/68 |

通用模型倾向省略中英文之间的空白，例如 `Lavos Prime蓝图` 对标注 `Lavos Prime 蓝图`。这使严格整条匹配只有87/1311，不能解释为绝大部分文字内容都读错。README将去空白匹配作为主指标，并保留严格指标和逐条原始输出。两个模型应用同一规范化，不删标点，不改大小写，不用物品词典纠错。

识别提供真实像素裁剪，多行名称展开为单行；完整图使用65张未预裁剪原图，只评估留出的指定目标。分母和匹配方式继承[原始协议](BENCHMARK.md)。验证集已用于选优和裁剪参数诊断，不能视为新盲测。原来的两条截字、字幕遮挡输入已物理删除，取证与历史记录保留，见[核验报告](DATA_REVIEW.md)。

## 检测阶段附录

| 方案 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| generic-tight | 89.27% | 95.12% | 92.10% |
| warframe-tight | 96.83% | 98.68% | 97.74% |
| generic-context | 89.27% | 95.12% | 92.10% |
| warframe-context | 96.83% | 98.68% | 97.74% |

这些是原自动名称行标注上的数值。部分GT受金色背景干扰，ROI内的字幕和图标也没有完整标注，因此不把F1当成全屏检测完整性结论；同一权重的上下文设置不会影响检测，重复分数也是回归检查。

## 时间

完整图每张重复3次，每方案195次顺序请求。记录内存BGR图片进入OCR到结果返回的时间，不含磁盘、PNG解码、上传和前端。识别/检测阶段各保存逐样本计时；完整时间不能用单个文字裁剪时间替代。P95由NumPy线性分位数给出。

## 下载与复现

```bash
python scripts/download_benchmark.py
python scripts/compare_models.py --threads 4 --repeats 3
```

对照模型会自动下载到 `local/upstream-tiny`，保留原始字典并验证SHA256。也可从v0.2.0 Release下载同一通用模型包。默认生成目录为 `benchmarks/comparison-20261204`；可通过 `--output local/my-comparison` 避免覆盖仓库内参考结果。

机器可读[四组汇总](../benchmarks/comparison-20261204/comparison.json)，各子目录保存识别裁剪、检测框、完整图、指定目标的全部逐条预测及延时。图表脚本为 `scripts/render_comparison.py`，图表直接读取这些测量值。
