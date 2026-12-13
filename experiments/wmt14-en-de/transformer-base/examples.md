# 翻译案例分析

以下样例来自 step 99,000 的完整测试输出，采用人工选择，分别展示参考一致、词汇选择问题和原文复制。行号从 1 开始，对应 [hypotheses.de](hypotheses.de) 与 [references.de](references.de)；JSON 中同时保留从 0 开始的数据集索引。

## 1. 与参考译文一致：第 2,096 句

| 内容 | 文本 |
| --- | --- |
| 英文输入 | Is Europe's elite ready to do business with Britain? |
| 模型译文 | Ist Europas Elite bereit, mit Großbritannien Geschäfte zu machen? |
| 参考译文 | Ist Europas Elite bereit, mit Großbritannien Geschäfte zu machen? |

该句输出与参考完全一致，保留了疑问句形式和主要语义，可用于展示一次完整的英德翻译。

## 2. 局部词汇问题：第 699 句

| 内容 | 文本 |
| --- | --- |
| 英文输入 | Time is recorded and water quantity measured in a vat at the end. |
| 模型译文 | Die Zeit wird aufgezeichnet und die Wassermenge am Ende in einem Vat gemessen. |
| 参考译文 | Zeit und Wassermenge in einem Bottich werden am Ende gemessen. |

输出表达了时间记录、水量测量等主要内容，但将 `vat` 输出为 `Vat`；参考使用 `Bottich` 表达容器。该句适合说明：句子整体通顺程度和局部词汇准确性需要结合原文逐项观察。

## 3. 原文复制：第 1,612 句

| 内容 | 文本 |
| --- | --- |
| 英文输入 | This and another bedroom were completely burnt out. |
| 模型译文 | This and another bedroom were completely burnt out. |
| 参考译文 | Dieses und ein weiteres Zimmer brannten vollständig aus. |

模型输出完整保留了英文输入，出现目标语言生成失败。共享英德词表允许模型生成两种语言的子词；这一现象的成因还可结合训练语料、样本重复和解码分数进一步分析。

## 如何用于汇报

先展示整体测试集 SacreBLEU / chrF，再用这些具体句子解释模型的能力和仍存在的问题。后续可以统计原文复制比例、按长度分组评估，以及分析词汇频次与错误的关系。当前材料仅记录上述人工选择案例。

样例机器可读记录见 [examples.json](examples.json)，完整评分设置和指标签名见 [实验报告](README.md)。
