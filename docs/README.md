# 文档索引

项目包含模型实现、实验复现与学习记录。推荐按以下顺序阅读：

1. [架构说明](architecture.md)：从输入输出理解模块如何组合。
2. [数据流水线](data-pipeline.md)：理解文本如何变成模型输入。
3. [单步调试指南](debugging.md)：观察一次真实的前向、反向和参数更新。
4. [服务器训练指南](server-training.md)：准备完整数据、训练、恢复与评估。
5. [WMT14 实验报告](../experiments/wmt14-en-de/transformer-base/README.md)：检查配置、曲线、评分和具体译文。
6. [核心问题梳理](questions.md)：整理汇报与面试中常见的追问。

## 学习记录与汇报材料

- [源码目录与实现顺序](../src/transformer/README.md)
- [注意力与 FFN 的阶段代码快照](logs/2026-11-05-attention-and-ffn.md)：保留当时的实现与讲解，当前实现以 `src/` 为准。
- [历史随手记录](log.md)
- [Transformer 汇报 PPT](../slides/Transformer%20梳理.pptx)
- [整体架构图](../slides/assets/transformer-overview.png)
- [原论文 PDF](1706.03762v7.pdf)

## 记录约定

数学公式先说明符号和张量形状；原理说明尽量对应实际实现。新增问答记录来源，引用框架实现时注明版本或链接。实验结论附配置、数据划分、指标定义和可核查的产物，后续实验按独立名称归档。
