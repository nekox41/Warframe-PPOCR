# 数据包

[v0.2.0 Release](https://github.com/nekox41/Warframe-PPOCR/releases/tag/v0.2.0) 提供图片文件，不是只有标签或路径清单。`manifest.json`记录数据包SHA256和索引数量。每个ZIP内的 `package-index/<文件名>.json`还记录每个文件的SHA256。

- `training-data.zip`：原版rec/det与复核版rec训练索引引用的全部图片，以及原始标签、字典和数据处理元数据。
- `validation-data.zip`：对应验证索引引用的全部图片与同一份元数据。
- `source-crops.zip`：13548个原生文字块，用于追查多行展开、遮挡和裁剪；`source-regions.jsonl`为它们的原生文本字段与位置。
- `benchmark-data.zip`：1313条文字裁剪、218张检测图与65张完整截图，含评测目标标注，与此前验证图片保持相同SHA256。
- `training-checkpoints.zip`：训练初始化、正式rec/det best以及六轮rec候选，包含辅助头参数。

训练/验证ZIP解压到仓库后共用 `dataset/warframe/`，相对路径与PaddleOCR标签一致；只下载训练或验证包也会得到其所需字典与元数据。图像数量是文件数量，不能把原版与复核版共享图像相加当作独立样本。

这些包包含训练配置实际使用的裁剪、检测ROI和紫卡图片；完整屏幕评测使用另外65张原图。采集档案中其他未直接作为训练输入的完整屏幕不包含在训练ZIP里。

旧索引、已知有问题的验证图片保持原样，复核候选在独立目录。请同时阅读[数据核验](../docs/DATA_REVIEW.md)，不要把原生文本字段等同于每个像素都无遮挡可见。

游戏画面属于相应权利人，不适用本项目MIT代码许可；参考[第三方说明](../THIRD_PARTY_NOTICES.md)。
