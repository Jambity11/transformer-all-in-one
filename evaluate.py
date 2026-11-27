"""翻译单条英文，或在验证/测试集上生成译文并报告 SacreBLEU。"""

import argparse
import io

import torch
from sacrebleu.metrics import BLEU, CHRF
from sacremoses import MosesDetokenizer
from subword_nmt.apply_bpe import BPE
from tqdm import tqdm

from transformer.config import fingerprint, project_path, read_json, write_json
from transformer.data import EOS_ID, ParallelDataset, TextPreprocessor, Vocabulary
from transformer.generation import beam_search, detokenize_prediction
from transformer.training import build_model, select_device, select_precision


def main():
    parser = argparse.ArgumentParser(description="Transformer 翻译与评估")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", help="默认沿用检查点中的数据目录")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--text", help="只翻译这一条英文")
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--limit", type=int, default=0, help="0 评估整个划分")
    parser.add_argument("--output-dir", help="保存译文、参考文本和指标")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit 应为非负数")
    checkpoint_path = project_path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    device = select_device(args.device)
    precision = select_precision(args.precision, device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    vocabulary = Vocabulary(checkpoint["tokenizer"]["tokens"])
    model = build_model(checkpoint["config"]["model"], len(vocabulary)).to(device)
    model.load_state_dict(checkpoint["model"])
    detokenizer = MosesDetokenizer(lang="de")

    def translate(source):
        ids = beam_search(model, source.to(device), args.beam_size, args.max_new_tokens,
                          args.length_penalty, precision)
        return detokenize_prediction(ids, vocabulary, detokenizer)

    if args.text:
        bpe = BPE(io.StringIO(checkpoint["tokenizer"]["bpe_codes"]))
        text = TextPreprocessor("en").preprocess(args.text)
        source = torch.tensor(vocabulary.encode(bpe.process_line(text).split()) + [EOS_ID])
        print(translate(source))
        return

    data_dir = project_path(args.data_dir or checkpoint["config"]["data"]["directory"])
    metadata = read_json(data_dir / "prepared.json")
    if metadata["fingerprint"] != checkpoint["data_fingerprint"]:
        raise ValueError("评估数据与训练检查点不匹配，请使用对应的数据目录")
    if fingerprint(read_json(data_dir / "bpe" / "vocab.json")) != metadata["vocab_fingerprint"]:
        raise ValueError("词表与已编码数据不匹配")
    dataset = ParallelDataset(data_dir / "encoded" / args.split)
    if dataset.metadata != metadata["splits"][args.split]:
        raise ValueError("评估划分与 prepared.json 中的元数据不匹配")
    raw_references = (data_dir / "tokenized" / f"{args.split}.de.raw").read_text(encoding="utf-8").splitlines()
    count = min(args.limit, len(dataset)) if args.limit else len(dataset)
    hypotheses, references = [], []
    for index in tqdm(range(count), desc=f"生成 {args.split}"):
        source, _ = dataset[index]
        hypotheses.append(translate(source))
        references.append(raw_references[dataset.row_id(index)])

    bleu, chrf = BLEU(tokenize="13a"), CHRF()
    bleu_score = bleu.corpus_score(hypotheses, [references])
    chrf_score = chrf.corpus_score(hypotheses, [references])
    result = {"checkpoint": str(checkpoint_path), "step": checkpoint["step"], "split": args.split,
              "sentences": count, "bleu": bleu_score.score, "bleu_signature": str(bleu.get_signature()),
              "chrf": chrf_score.score, "chrf_signature": str(chrf.get_signature()),
              "beam_size": args.beam_size, "length_penalty": args.length_penalty,
              "max_new_tokens": args.max_new_tokens, "precision": precision,
              "data_fingerprint": metadata["fingerprint"]}
    directory = project_path(args.output_dir) if args.output_dir else checkpoint_path.parent / f"evaluation-{args.split}-step{checkpoint['step']}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "hypotheses.de").write_text("\n".join(hypotheses) + "\n", encoding="utf-8")
    (directory / "references.de").write_text("\n".join(references) + "\n", encoding="utf-8")
    write_json(directory / "metrics.json", result)
    print(result)


if __name__ == "__main__":
    main()
