# transformer-all-in-one

围绕 Transformer 的实现、原理理解、汇报展示与题目，持续积累代码和学习记录。

不止是手搓 Transformer，也用于整理论文阅读笔记、制作汇报 PPT，以及收集和梳理网上与 Transformer 有关的问题。

## 服务器训练

完整环境配置、数据处理、训练恢复和 BLEU 评估见 [服务器训练指南](docs/server-training.md)。

在已配置好 CUDA 版 PyTorch 的环境和项目根目录运行：

```bash
python -m pip install -e .
python -m transformer.data --workers 8
python train.py --config configs/transformer-base.toml --device cuda
```

数据准备包含完整训练、验证、测试划分的 Moses 预处理、英德共享 BPE、词表和磁盘编号索引。默认训练支持按长度组批、梯度累积、混合精度、验证、检查点保存与恢复。

## 学习内容

- **手搓实现**：逐步实现 Transformer 的核心模块，结合张量形状、运行结果与实验理解模型。
- **论文与原理**：阅读论文，记录关键概念、公式推导、设计动机和待解决的问题。
- **汇报 PPT**：把学习成果整理成适合讲解的结构、图示和演示材料。
- **面试题整理**：检索相关面试题，记录来源、常见回答、深入追问，以及自己的理解和验证。
- **学习记录**：记录每次学习的收获、疑问、实验结论和下一步计划。

## 目录规划

以下目录按实际进度逐步创建：

```text
transformer-all-in-one/
├── README.md
├── docs/                 # 论文与参考资料
├── src/                  # Transformer 实现
├── experiments/          # 实验与结果记录
├── notes/                # 原理笔记与推导
├── slides/               # 汇报大纲、PPT 与配套素材
├── interview/            # 面试题、回答与追问
└── learning-log/         # 阶段性学习记录
```

代码目录采用函数式计算与模块类分离的结构，详见
[代码结构与实现顺序](src/transformer/README.md)。

## 记录约定

- 涉及数学公式时，先解释符号的含义，必要时注明张量形状，再展开公式与推导。
- 示例尽量贴近实际模型、实现细节或实验场景，避免过于幼稚的类比。
- 网上收集的面试题和回答保留来源链接与检索日期；涉及具体模型或框架时注明版本或适用条件。
- 区分原文观点、常见面试回答、个人理解和实验结论；尚未验证的内容明确标记为待核实。
- 面试笔记除简短回答外，也记录原理、适用边界和可能的追问，便于复习与深入理解。

## 参考资料

- [Attention Is All You Need（在线论文）](https://arxiv.org/html/1706.03762v7)
- [Attention Is All You Need（本地 PDF）](docs/1706.03762v7.pdf)

## 看到的一些问题（随手记的）

- Attention 的复杂度怎么算
