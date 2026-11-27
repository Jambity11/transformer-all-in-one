"""WMT14 英语到德语翻译任务的数据准备。

当前阶段：
    1. 加载 WMT14 英德平行语料。
    2. 保留数据集已有的训练、验证和测试划分。
    3. 从训练集中抽取固定的小规模子集。
    4. 查看样本，理解原始数据的组织形式。
    5. 导出文本、学习共享 BPE、建立词表、编码为磁盘索引数据。
    6. 为训练提供按长度分组的批次和动态 PAD 补齐。
"""

import argparse
import os
import struct
from collections import Counter
from contextlib import ExitStack
from multiprocessing import Pool
from pathlib import Path

from .config import fingerprint, project_path, read_json, write_json


# 从当前文件的位置定位项目根目录：
# data.py -> transformer -> src -> 项目根目录。
# 这样从不同的工作目录启动程序，也会使用同一个项目缓存目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "huggingface"


# Hugging Face 的库在导入时读取缓存环境变量。
# 因此先指定项目内的路径，再导入 datasets。
# 显式设置各个目录，使已有的用户级缓存配置也指向本项目。
os.environ["HF_HOME"] = str(DEFAULT_CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(DEFAULT_CACHE_DIR / "hub")
os.environ["HF_DATASETS_CACHE"] = str(DEFAULT_CACHE_DIR / "datasets")
os.environ["HF_XET_CACHE"] = str(DEFAULT_CACHE_DIR / "xet")

from datasets import Dataset as HFDataset
from datasets import DatasetDict, DownloadConfig, load_dataset
from sacremoses import MosesPunctNormalizer, MosesTokenizer
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm


SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = range(4)
SPLITS = ("train", "validation", "test")


class TextPreprocessor:
    """按指定语言的规则，规范化文本并进行初步分词。

    输入：
        一条原始文本，类型为 str。

    输出：
        用空格分隔各个词和标点的字符串，类型为 str。
        后续 BPE 会继续对其中的词进行子词切分。

    语言：
        "en"：英语。
        "de"：德语。

    处理约定：
        保留大小写。
        保留德语变音字符等语言信息。
        使用同一套处理规则处理训练、验证、测试及推理输入。
    """

    def __init__(self, language: str):
        # 标点规范化器：
        # 将不同形式的引号、破折号等，按规则统一。
        self.normalizer = MosesPunctNormalizer(lang=language)

        # 初步分词器：
        # 根据语言规则，处理词、标点、缩写等的切分。
        #
        # 这些对象创建后可以反复使用，
        # 因此放在初始化中，供后续每条文本复用。
        self.tokenizer = MosesTokenizer(lang=language)

    def preprocess(self, text: str) -> str:
        """返回完成规范化和初步分词的文本。"""
        # 1. 清理整条文本首尾的空白。
        text = text.strip()

        # 2. 规范化标点及相关空白。
        text = self.normalizer.normalize(text)

        # 3. 按当前语言的规则分词。
        #
        # return_str=True：
        #     返回用空格分隔的字符串，方便后续写入 BPE 训练文件。
        #
        # escape=False：
        #     保留 &、引号等字符的文本形式。
        text = self.tokenizer.tokenize(
            text,
            return_str=True,
            escape=False,
        )

        return text


def load_wmt14(cache_dir: str | None = None, revision: str = "main") -> DatasetDict:
    """加载 WMT14 英德数据集，返回完整的数据划分。

    参数：
        cache_dir：
            数据缓存根目录。
            使用 None 时，保存到项目根目录的 .cache/huggingface/。
            datasets/ 保存处理后的数据，downloads/ 用于外部 URL 下载。
            Hub 源文件默认保存在项目缓存根目录下的 hub/。

    返回：
        一个 DatasetDict，可以按名称访问各个划分：

            raw_data["train"]
            raw_data["validation"]
            raw_data["test"]

        每个划分中的单条样本包含 translation 字段：

            {
                "translation": {
                    "en": 英文文本,
                    "de": 德文文本,
                }
            }

    翻译方向约定：
        en：源语言，输入 Encoder。
        de：目标语言，供 Decoder 学习预测。
    """
    # 先确定本次加载使用的缓存目录。
    # 调用者可以传入其他目录；默认使用项目内部的缓存位置。
    cache_root = (
        DEFAULT_CACHE_DIR if cache_dir is None else Path(cache_dir)
    ).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    # 为外部 URL 下载指定缓存；Hub 源文件使用上面配置的 HF_HUB_CACHE。
    download_config = DownloadConfig(
        cache_dir=str(cache_root / "downloads"),
    )

    # 第一个参数指定 Hugging Face 上的数据集仓库。
    #
    # "de-en" 是仓库提供的语言对配置名称。
    # 我们在取样本时，通过 "en" 和 "de" 决定翻译方向。
    #
    # 首次调用会下载数据并建立缓存。
    # 后续调用通常可以复用已缓存的数据。
    raw_data = load_dataset(
        "wmt/wmt14",
        "de-en",
        revision=revision,
        cache_dir=str(cache_root / "datasets"),
        download_config=download_config,
    )

    return raw_data


def select_train_subset(
    train_data: HFDataset,
    num_samples: int | None = 512,
    seed: int = 42,
) -> HFDataset:
    """从训练集中抽取可重复的小规模子集。

    参数：
        train_data：
            完整训练集，即 raw_data["train"]。

        num_samples：
            希望使用的训练样本数。
            例如 512 用于跑通训练，100_000 用于初步实验。
            使用 None 时，返回完整训练集。

        seed：
            随机种子。
            数据版本、种子与样本数一致时，可以重复抽取同一子集。

    返回：
        抽取后的训练集，样本字段和原训练集一致。
    """
    # 正式训练时，可以通过 num_samples=None 使用完整训练集。
    if num_samples is None:
        return train_data

    if not 1 <= num_samples <= len(train_data):
        raise ValueError(
            f"num_samples 应在 1 到 {len(train_data)} 之间"
        )

    # 原始语料可能按来源排列。
    # 先打乱再选取，让子集能够覆盖不同位置的样本。
    #
    # shuffle 返回新的数据集对象，train_data 继续保留原有顺序。
    shuffled_data = train_data.shuffle(seed=seed)

    # select 按索引选择样本。
    # range(num_samples) 对应打乱后的前 num_samples 条。
    subset = shuffled_data.select(range(num_samples))

    return subset


def stage_ready(marker: Path, settings: dict, outputs: list[Path]) -> bool:
    """仅复用带完成标记、参数一致且输出文件齐全的阶段。"""
    return (
        marker.exists()
        and read_json(marker).get("settings") == settings
        and all(path.exists() for path in outputs)
    )


def _init_preprocessors():
    # 每个工作进程各自持有两个处理器，避免每句话重复初始化。
    global _SRC_PROCESSOR, _TGT_PROCESSOR
    _SRC_PROCESSOR = TextPreprocessor("en")
    _TGT_PROCESSOR = TextPreprocessor("de")


def _preprocess_chunk(pairs):
    result = []
    for pair in pairs:
        src = _SRC_PROCESSOR.preprocess(pair["en"])
        tgt = _TGT_PROCESSOR.preprocess(pair["de"])
        # 保留参考译文，评估时直接与原始文本对照。
        result.append((src, tgt, " ".join(pair["en"].split()), " ".join(pair["de"].split())))
    return result


def write_tokenized_parallel_data(
    dataset: HFDataset, output_dir: Path, split_name: str,
    workers: int = 1, force: bool = False,
):
    """逐行导出对齐的 .tok 与 .raw 文件；按块并行，控制内存占用。

    .tok 供 BPE 学习和应用；.raw 保留原文供翻译评估。
    完成后才替换正式文件并写入标记，中断后可以重新执行该阶段。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{split_name}.{lang}.{kind}"
             for kind in ("tok", "raw") for lang in ("en", "de")]
    marker = output_dir / f"{split_name}.json"
    settings = {"version": 2, "dataset": dataset._fingerprint, "rows": len(dataset)}
    if not force and stage_ready(marker, settings, paths):
        print(f"复用分词结果：{split_name}", flush=True)
        return paths[0], paths[1]

    written = 0
    with ExitStack() as stack:
        files = [stack.enter_context(p.with_name(p.name + ".part").open(
            "w", encoding="utf-8", newline="\n")) for p in paths]
        pool = stack.enter_context(Pool(workers, initializer=_init_preprocessors)) if workers > 1 else None
        if pool is None:
            _init_preprocessors()
        progress = stack.enter_context(tqdm(total=len(dataset), desc=f"Moses {split_name}", mininterval=5))
        # 每次最多提交 workers 个块，避免预先把百万条文本排进任务队列。
        chunk_size = 1000
        for start in range(0, len(dataset), chunk_size * workers):
            chunks = [dataset[i:min(i + chunk_size, len(dataset))]["translation"]
                      for i in range(start, min(start + chunk_size * workers, len(dataset)), chunk_size)]
            results = pool.map(_preprocess_chunk, chunks) if pool else map(_preprocess_chunk, chunks)
            for rows in results:
                for row in rows:
                    if row[0] and row[1]:
                        for file, text in zip(files, row):
                            file.write(text + "\n")
                        written += 1
                progress.update(len(rows))
    for path in paths:
        path.with_name(path.name + ".part").replace(path)
    write_json(marker, {"settings": settings, "rows": written, "skipped": len(dataset) - written})
    print(f"{split_name} 导出完成：保留 {written:,} 对，跳过 {len(dataset) - written:,} 对", flush=True)
    return paths[0], paths[1]


def train_joint_bpe(data_dir: Path, merges: int, force: bool = False) -> Path:
    """合并统计训练集的两种语言，学习共享 BPE；统计结果以词频文件输入。"""
    from subword_nmt.learn_bpe import learn_bpe

    directory = data_dir / "bpe"
    directory.mkdir(parents=True, exist_ok=True)
    codes_path = directory / "bpe.codes"
    marker = directory / "codes.json"
    settings = {"version": 1, "merges": merges,
                "train": read_json(data_dir / "tokenized" / "train.json")}
    if not force and stage_ready(marker, settings, [codes_path]):
        print("复用共享 BPE 合并规则", flush=True)
        return codes_path

    counts = Counter()
    for language in ("en", "de"):
        path = data_dir / "tokenized" / f"train.{language}.tok"
        with path.open(encoding="utf-8") as file:
            for line in tqdm(file, desc=f"统计词频 {language}", mininterval=5):
                counts.update(line.split())
    # 直接输入词频，避免额外拼接一份庞大的英德联合文本。
    counts_path = directory / "joint.wordcounts"
    with counts_path.open("w", encoding="utf-8", newline="\n") as file:
        for token in sorted(counts):
            file.write(f"{token} {counts[token]}\n")
    del counts
    temporary = codes_path.with_suffix(".codes.part")
    with counts_path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as target:
        learn_bpe(source, target, num_symbols=merges, min_frequency=2, is_dict=True)
    temporary.replace(codes_path)
    write_json(marker, {"settings": settings})
    return codes_path


def load_bpe(path: Path):
    from subword_nmt.apply_bpe import BPE
    with path.open(encoding="utf-8") as file:
        return BPE(file)


class Vocabulary:
    """英德共享的 token ↔ 编号表，特殊编号固定为 0、1、2、3。"""

    def __init__(self, tokens: list[str]):
        if tokens[:4] != SPECIAL_TOKENS or len(tokens) != len(set(tokens)):
            raise ValueError("词表需要以 PAD、UNK、BOS、EOS 开头，且各 token 唯一")
        self.tokens = tokens
        self.token_to_id = {token: index for index, token in enumerate(tokens)}

    def __len__(self):
        return len(self.tokens)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.token_to_id.get(token, UNK_ID) for token in tokens]

    def decode(self, ids) -> list[str]:
        result = []
        for index in ids:
            if int(index) == EOS_ID:
                break
            if int(index) not in (PAD_ID, BOS_ID):
                result.append(self.tokens[int(index)])
        return result

    @classmethod
    def load(cls, path: Path):
        return cls(read_json(path)["tokens"])


def apply_bpe_and_build_vocab(data_dir: Path, vocab_size: int, force: bool = False):
    """同一套 BPE 应用于三个划分；只用训练集统计共享子词词表。"""
    codes = read_json(data_dir / "bpe" / "codes.json")
    bpe = load_bpe(data_dir / "bpe" / "bpe.codes")
    counts = Counter()
    for split in SPLITS:
        marker = data_dir / "bpe" / f"{split}.json"
        outputs = [data_dir / "bpe" / f"{split}.{lang}.bpe" for lang in ("en", "de")]
        settings = {"version": 1, "codes": fingerprint(codes),
                    "input": read_json(data_dir / "tokenized" / f"{split}.json")}
        reuse = not force and stage_ready(marker, settings, outputs)
        for lang, output in zip(("en", "de"), outputs):
            if not reuse:
                source = data_dir / "tokenized" / f"{split}.{lang}.tok"
                temporary = output.with_name(output.name + ".part")
                with source.open(encoding="utf-8") as src, temporary.open("w", encoding="utf-8", newline="\n") as dst:
                    for line in tqdm(src, desc=f"BPE {split}.{lang}", mininterval=5):
                        segmented = bpe.process_line(line.strip())
                        dst.write(segmented + "\n")
                temporary.replace(output)
            if split == "train":
                with output.open(encoding="utf-8") as file:
                    for line in file:
                        counts.update(line.split())
        write_json(marker, {"settings": settings})
    # 频率相同的子词按字符串排序，保证编号可重复生成。
    ordered = sorted(counts, key=lambda token: (-counts[token], token))
    tokens = SPECIAL_TOKENS + [token for token in ordered if token not in SPECIAL_TOKENS][:vocab_size - 4]
    write_json(data_dir / "bpe" / "vocab.json", {
        "tokens": tokens, "requested_size": vocab_size,
        "observed_subwords": len(counts), "special_tokens": SPECIAL_TOKENS,
    })
    print(f"共享词表：{len(tokens):,} 个 token", flush=True)


def encode_split(data_dir: Path, split: str, max_train_length: int, force: bool = False) -> dict:
    """将编号和偏移量写成可内存映射的二进制文件。

    src/tgt.bin：连续存储的 int32 编号。
    src/tgt.idx：每条序列的起始偏移，最后多存一个终点，使用 int64。
    rows.idx：对应文本文件的原始行号，供评估查找参考译文。
    训练集按子词长度过滤；验证、测试保留完整长度。
    """
    vocabulary_data = read_json(data_dir / "bpe" / "vocab.json")
    vocab = Vocabulary(vocabulary_data["tokens"])
    settings = {"version": 1, "vocab": fingerprint(vocabulary_data),
                "input": read_json(data_dir / "bpe" / f"{split}.json"),
                "max_length": max_train_length if split == "train" else None}
    directory = data_dir / "encoded" / split
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "meta.json"
    names = ("src.bin", "tgt.bin", "src.idx", "tgt.idx", "rows.idx")
    paths = [directory / name for name in names]
    if not force and stage_ready(marker, settings, paths):
        print(f"复用编号数据：{split}", flush=True)
        return read_json(marker)

    stats = {"rows": 0, "skipped": 0, "src_tokens": 0, "tgt_tokens": 0,
             "src_unk": 0, "tgt_unk": 0, "max_src_length": 0, "max_tgt_length": 0}
    with ExitStack() as stack:
        outputs = [stack.enter_context(p.with_name(p.name + ".part").open("wb")) for p in paths]
        src_bin, tgt_bin, src_idx, tgt_idx, row_idx = outputs
        src_idx.write(struct.pack("<q", 0))
        tgt_idx.write(struct.pack("<q", 0))
        source = stack.enter_context((data_dir / "bpe" / f"{split}.en.bpe").open(encoding="utf-8"))
        target = stack.enter_context((data_dir / "bpe" / f"{split}.de.bpe").open(encoding="utf-8"))
        for row, (src_line, tgt_line) in enumerate(tqdm(zip(source, target, strict=True), desc=f"编码 {split}", mininterval=5)):
            # Encoder 使用源侧 EOS；Decoder 使用 BOS 和 EOS，供训练错位。
            src = vocab.encode(src_line.split()) + [EOS_ID]
            tgt = [BOS_ID] + vocab.encode(tgt_line.split()) + [EOS_ID]
            if split == "train" and max(len(src), len(tgt)) > max_train_length:
                stats["skipped"] += 1
                continue
            src_bin.write(np.asarray(src, dtype="<i4").tobytes())
            tgt_bin.write(np.asarray(tgt, dtype="<i4").tobytes())
            stats["src_tokens"] += len(src)
            stats["tgt_tokens"] += len(tgt)
            src_idx.write(struct.pack("<q", stats["src_tokens"]))
            tgt_idx.write(struct.pack("<q", stats["tgt_tokens"]))
            row_idx.write(struct.pack("<q", row))
            stats["rows"] += 1
            stats["src_unk"] += src.count(UNK_ID)
            stats["tgt_unk"] += tgt.count(UNK_ID)
            stats["max_src_length"] = max(stats["max_src_length"], len(src))
            stats["max_tgt_length"] = max(stats["max_tgt_length"], len(tgt))
    if stats["rows"] == 0:
        raise ValueError(f"{split} 编码后为空，请检查输入与长度设置")
    for path in paths:
        path.with_name(path.name + ".part").replace(path)
    metadata = {"settings": settings, **stats}
    write_json(marker, metadata)
    return metadata


def prepare_encoded_data(data_dir: Path, max_train_length: int, force: bool = False):
    vocab_data = read_json(data_dir / "bpe" / "vocab.json")
    splits = {split: encode_split(data_dir, split, max_train_length, force) for split in SPLITS}
    metadata = {"version": 1, "vocab_size": len(vocab_data["tokens"]),
                "vocab_fingerprint": fingerprint(vocab_data), "splits": splits}
    metadata["fingerprint"] = fingerprint(metadata)
    write_json(data_dir / "prepared.json", metadata)
    print(f"数据准备完成：{data_dir / 'prepared.json'}", flush=True)


class ParallelDataset(Dataset):
    """从磁盘按索引读取一对序列；百万级数据通过 memmap 按需访问。"""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.metadata = read_json(self.directory / "meta.json")
        self._arrays = None
        self.lengths = self._read_lengths()

    def _read_lengths(self):
        source = np.memmap(self.directory / "src.idx", dtype="<i8", mode="r")
        target = np.memmap(self.directory / "tgt.idx", dtype="<i8", mode="r")
        return np.maximum(np.diff(source), np.diff(target))

    def _open(self):
        if self._arrays is None:
            self._arrays = {name: np.memmap(self.directory / name, dtype=dtype, mode="r")
                            for name, dtype in (("src.bin", "<i4"), ("tgt.bin", "<i4"),
                                                ("src.idx", "<i8"), ("tgt.idx", "<i8"), ("rows.idx", "<i8"))}

    def __getstate__(self):
        # Windows 的 DataLoader 工作进程重新打开映射，保持轻量序列化。
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def __len__(self):
        return self.metadata["rows"]

    def __getitem__(self, index):
        self._open()
        arrays = self._arrays
        a, b = arrays["src.idx"][index:index + 2]
        c, d = arrays["tgt.idx"][index:index + 2]
        return (torch.tensor(arrays["src.bin"][a:b], dtype=torch.long),
                torch.tensor(arrays["tgt.bin"][c:d], dtype=torch.long))

    def row_id(self, index):
        self._open()
        return int(self._arrays["rows.idx"][index])


class TokenBatchSampler(Sampler):
    """先分桶再按长度组批，约束补齐后每侧的最大 token 数。

    B 为批大小，L 为本批两侧最长序列的较大长度。
    每批尽量满足 B * L <= max_tokens，减少 PAD 和注意力显存开销。
    epoch 与 seed 决定顺序，start_batch 记录恢复训练的位置。
    """

    def __init__(self, lengths, max_tokens: int, shuffle: bool, seed: int = 42, bucket_size: int = 10000):
        if max_tokens < int(np.max(lengths)):
            raise ValueError(f"tokens_per_batch 至少需要 {int(np.max(lengths))}")
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.bucket_size = bucket_size
        self.epoch = 0
        self.start_batch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = rng.permutation(len(self.lengths)) if self.shuffle else np.arange(len(self.lengths))
        number = 0
        for start in range(0, len(indices), self.bucket_size):
            bucket = indices[start:start + self.bucket_size]
            bucket = bucket[np.argsort(self.lengths[bucket], kind="stable")]
            batches, batch, longest = [], [], 0
            for index in bucket:
                candidate = max(longest, int(self.lengths[index]))
                if batch and candidate * (len(batch) + 1) > self.max_tokens:
                    batches.append(batch)
                    batch, longest = [], 0
                batch.append(int(index))
                longest = max(longest, int(self.lengths[index]))
            if batch:
                batches.append(batch)
            if self.shuffle:
                rng.shuffle(batches)
            for batch in batches:
                if number >= self.start_batch:
                    yield batch
                number += 1


def collate_parallel_batch(batch):
    """将不同长度的编号序列右侧补 PAD，输出两个 batch-first 张量。"""
    source, target = zip(*batch)
    return (pad_sequence(source, batch_first=True, padding_value=PAD_ID),
            pad_sequence(target, batch_first=True, padding_value=PAD_ID))


def main():
    """命令行入口：完整准备，或单独执行某个阶段。"""
    parser = argparse.ArgumentParser(description="WMT14 英德数据准备")
    parser.add_argument("--data-dir", default="data/wmt14")
    parser.add_argument("--stage", choices=("all", "tokenize", "bpe", "encode", "preview"), default="all")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--bpe-merges", type=int, default=32000)
    parser.add_argument("--vocab-size", type=int, default=37000)
    parser.add_argument("--max-train-length", type=int, default=256)
    parser.add_argument("--train-limit", type=int, default=0, help="0 使用完整训练集")
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default="main", help="可填写数据仓库的 commit 固定版本")
    parser.add_argument("--force", action="store_true", help="重新生成当前阶段及其后续产物")
    args = parser.parse_args()
    if min(args.workers, args.bpe_merges, args.max_train_length) < 1 or args.vocab_size < 5:
        parser.error("workers、bpe-merges、max-train-length 应为正数，vocab-size 至少为 5")
    if min(args.train_limit, args.validation_limit, args.test_limit) < 0:
        parser.error("样本数量上限应为非负数")
    directory = project_path(args.data_dir)
    print(f"数据缓存目录：{DEFAULT_CACHE_DIR}", flush=True)
    print(f"预处理输出目录：{directory}", flush=True)

    if args.stage in ("all", "tokenize", "preview"):
        raw_data = load_wmt14(revision=args.revision)
        if args.stage == "preview":
            for split, dataset in raw_data.items():
                print(f"{split}: {len(dataset):,} 对句子")
            for sample in raw_data["train"].select(range(3)):
                print(sample["translation"])
            return
        limits = dict(zip(SPLITS, (args.train_limit, args.validation_limit, args.test_limit)))
        for split in SPLITS:
            dataset = raw_data[split]
            limit = limits[split]
            if limit and limit < len(dataset):
                dataset = (select_train_subset(dataset, limit, args.seed) if split == "train"
                           else dataset.select(range(limit)))
            write_tokenized_parallel_data(dataset, directory / "tokenized", split, args.workers, args.force)
    if args.stage in ("all", "bpe"):
        train_joint_bpe(directory, args.bpe_merges, args.force)
        apply_bpe_and_build_vocab(directory, args.vocab_size, args.force)
    if args.stage in ("all", "encode"):
        prepare_encoded_data(directory, args.max_train_length, args.force)


# 使用 python -m transformer.data 运行时，执行 main()。
# train.py 导入这个模块时，可以直接使用上面定义的数据处理函数。
if __name__ == "__main__":
    main()
