# 代码结构与实现顺序

完整模型的输入输出与掩码传递见 [架构说明](../../docs/architecture.md)，数据流程见 [数据流水线](../../docs/data-pipeline.md)，逐行观察训练见 [单步调试指南](../../docs/debugging.md)。

参考 PyTorch 将函数式计算与模块类分开的组织方式；这里保留独立的
`FeedForward` 类，便于学习和检查。

```text
src/transformer/
├── __init__.py
├── functional.py            # 核心注意力函数和掩码构造
├── config.py                # TOML、路径与元数据读写
├── data.py                  # 预处理、BPE、词表、磁盘数据和组批
├── training.py              # 参数更新、验证、混合精度和检查点
├── generation.py            # 自回归束搜索和译文还原
├── model.py                 # 完整序列到序列模型
└── modules/
    ├── __init__.py
    ├── attention.py         # 多头注意力类
    ├── feedforward.py       # 逐位置前馈网络
    ├── embeddings.py        # 词嵌入、位置编码
    └── transformer.py       # 单层、堆叠与 Transformer 主体
```

两个 `__init__.py` 保持空白，用于明确包边界。
根目录 `train.py` 读取配置并启动训练，`evaluate.py` 负责翻译和指标输出。

## 当前进度

- 模型模块、Post-LN Encoder–Decoder、Embedding 与位置编码已经接通。
- 数据准备覆盖 WMT14 三个划分、共享 BPE、共享词表和磁盘索引。
- 训练支持单 GPU、按长度组批、梯度累积、混合精度、验证和恢复。
- 生成支持贪心与束搜索，评估保存 SacreBLEU、chrF 及评分签名。

## 实现顺序

1. 缩放点积注意力函数。
2. 掩码构造与屏蔽行为检查。
3. 多头注意力类。
4. Encoder 单层、Decoder 单层。
5. Encoder/Decoder 堆叠与 Transformer 主体。
6. 词嵌入、位置编码和词表投影接入完整模型。
7. 训练、验证与生成流程。

词嵌入和位置编码也可以独立提前实现。

## 运行入口

在项目根目录执行：

```bash
python -m transformer.data --workers 8
python train.py --config configs/transformer-base.toml --device cuda
python evaluate.py --checkpoint runs/transformer-base/best.pt --device cuda
```

环境安装、数据缓存、参数和恢复方法见 [服务器训练指南](../../docs/server-training.md)。

## 依赖关系

```mermaid
flowchart TD
    A["缩放点积注意力"] --> B["多头注意力"]
    M["掩码构造"] --> B
    B --> E["EncoderLayer"]
    B --> D["DecoderLayer"]
    F["逐位置前馈网络"] --> E
    F --> D
    R["残差连接、LayerNorm、Dropout"] --> E
    R --> D
    E --> ES["Encoder：堆叠多层"]
    D --> DS["Decoder：堆叠多层"]
    ES --> T["完整 Transformer"]
    DS --> T
    P["Embedding 与位置编码"] --> T
    O["词表输出投影"] --> T
    T --> TRAIN["训练流程"]
    T --> INFER["生成流程"]
```
