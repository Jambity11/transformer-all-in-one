"""训练、验证和检查点：把模型计算与命令行入口分开。"""

import math
import random
import signal
import time
from contextlib import nullcontext
from importlib.metadata import version
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .config import fingerprint, project_path, read_json, write_json
from .data import PAD_ID, ParallelDataset, TokenBatchSampler, Vocabulary, collate_parallel_batch
from .model import Seq2SeqTransformer
from .tracking import ExperimentTracker


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 环境未检测到 CUDA，请检查服务器 GPU 与 PyTorch 安装")
    return device


def select_precision(name: str, device: torch.device) -> str:
    if name == "auto":
        return ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device.type == "cuda" else "float32"
    if name not in ("float32", "float16", "bfloat16"):
        raise ValueError("precision 应为 auto、float32、float16 或 bfloat16")
    if name == "float16" and device.type != "cuda":
        raise ValueError("float16 训练需要 CUDA；CPU 可使用 float32")
    return name


def autocast_context(device, precision):
    if precision == "float32":
        return nullcontext()
    dtype = torch.float16 if precision == "float16" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def build_model(model_config: dict, vocab_size: int) -> Seq2SeqTransformer:
    model = Seq2SeqTransformer(
        src_vocab_size=vocab_size, tgt_vocab_size=vocab_size,
        src_pad_id=PAD_ID, tgt_pad_id=PAD_ID, **model_config,
    )
    # parameters() 会去重共享 Parameter，确保共享矩阵只初始化一次。
    for parameter in model.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)
    with torch.no_grad():
        model.src_embedding.embedding.weight[PAD_ID].zero_()
        model.tgt_embedding.embedding.weight[PAD_ID].zero_()
    return model


def transformer_learning_rate(step: int, d_model: int, warmup_steps: int, factor: float) -> float:
    """论文的预热与衰减策略。

    step：已经开始的参数更新步数，从 1 开始。
    d_model：模型表示维度；warmup_steps：预热更新步数；factor：整体倍率。
    预热阶段随步数线性增长，随后按步数的平方根倒数衰减。
    """
    return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup_steps ** -1.5)


def make_loader(dataset, settings, epoch=0, start_batch=0, training=True, device=None):
    budget = settings["tokens_per_batch"]
    if not training:
        # 验证集保留长句，至少为最长的一条序列提供独立批次。
        budget = max(budget, int(dataset.lengths.max()))
    sampler = TokenBatchSampler(dataset.lengths, budget, training, settings["seed"], settings["bucket_size"])
    sampler.epoch, sampler.start_batch = epoch, start_batch
    # DataLoader 使用独立随机数发生器，避免工作进程启动影响模型 Dropout。
    generator = torch.Generator().manual_seed(settings["seed"] + epoch)
    loader = DataLoader(
        dataset, batch_sampler=sampler, collate_fn=collate_parallel_batch,
        num_workers=settings["num_workers"],
        pin_memory=device is not None and device.type == "cuda", generator=generator,
    )
    return loader


@torch.inference_mode()
def evaluate_loss(model, loader, device, precision) -> dict:
    """统计非 PAD 目标的 NLL 与困惑度，验证时关闭 Dropout。"""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for source, target in loader:
        source, target = source.to(device), target.to(device)
        labels = target[:, 1:]
        with autocast_context(device, precision):
            logits = model(source, target[:, :-1])
            # 验证报告普通 NLL；训练目标另外包含标签平滑。
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                   labels.reshape(-1), ignore_index=PAD_ID, reduction="sum")
        total_loss += loss.item()
        total_tokens += (labels != PAD_ID).sum().item()
    model.train()
    if total_tokens == 0:
        raise ValueError("验证集没有有效目标 token")
    nll = total_loss / total_tokens
    return {"val_nll": nll, "val_ppl": math.exp(min(nll, 80)), "val_tokens": total_tokens}


def capture_rng() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, payload: dict):
    """写完临时文件后替换，保留上一次完整检查点直到保存成功。"""
    temporary = path.with_name(path.name + ".part")
    torch.save(payload, temporary)
    temporary.replace(path)


def run_training(config: dict, resume: str | None = None):
    settings = config["training"]
    positive = ("max_steps", "tokens_per_batch", "accumulation_steps", "bucket_size",
                "warmup_steps", "log_every", "validate_every", "checkpoint_every")
    if any(settings[key] < 1 for key in positive) or settings["num_workers"] < 0:
        raise ValueError("训练步数、批次与间隔设置应为正数，num_workers 应为非负数")
    if not 0 <= settings["label_smoothing"] < 1:
        raise ValueError("label_smoothing 应位于 [0, 1)")
    if settings["learning_rate_factor"] <= 0 or settings["grad_clip"] < 0:
        raise ValueError("learning_rate_factor 应为正数，grad_clip 应为非负数")
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = select_device(settings["device"])
    precision = select_precision(settings["precision"], device)
    if device.type == "cpu":
        torch.set_num_threads(settings.get("cpu_threads", 4))

    data_dir = project_path(config["data"]["directory"])
    metadata = read_json(data_dir / "prepared.json")
    vocabulary_data = read_json(data_dir / "bpe" / "vocab.json")
    if metadata["vocab_fingerprint"] != fingerprint(vocabulary_data):
        raise ValueError("词表与编号数据不匹配，请重新运行数据编码阶段")
    vocabulary = Vocabulary(vocabulary_data["tokens"])
    train_data = ParallelDataset(data_dir / "encoded" / "train")
    validation_data = ParallelDataset(data_dir / "encoded" / "validation")
    for split, dataset in (("train", train_data), ("validation", validation_data)):
        if dataset.metadata != metadata["splits"][split]:
            raise ValueError(f"{split} 元数据与 prepared.json 不匹配，请重新编码")
        maximum = max(dataset.metadata["max_src_length"], dataset.metadata["max_tgt_length"])
        if maximum > config["model"]["max_len"]:
            raise ValueError(f"{split} 最长序列为 {maximum}，请增大 model.max_len")

    output_dir = project_path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume is None and (output_dir / "latest.pt").exists():
        raise FileExistsError("输出目录已有 latest.pt，请使用 --resume auto 或指定新的输出目录")
    model = build_model(config["model"], len(vocabulary)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0,
                                 betas=(settings["beta1"], settings["beta2"]), eps=settings["epsilon"])
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "float16")
    step, epoch, batch_position, best_nll = 0, 0, 0, float("inf")

    # 这些设置决定恢复后的样本顺序和参数更新语义。
    resume_signature = fingerprint({"model": config["model"], "data": metadata["fingerprint"],
        "training": {key: settings[key] for key in (
            "seed", "tokens_per_batch", "accumulation_steps", "bucket_size", "warmup_steps",
            "learning_rate_factor", "beta1", "beta2", "epsilon", "label_smoothing", "grad_clip")}})
    if resume:
        path = output_dir / "latest.pt" if resume == "auto" else project_path(resume)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["resume_signature"] != resume_signature:
            raise ValueError("恢复训练配置或数据发生变化，请沿用原配置或开始新的实验")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
        step, epoch, batch_position = checkpoint["step"], checkpoint["epoch"], checkpoint["batch_position"]
        best_nll = checkpoint["best_nll"]
        restore_rng(checkpoint["rng"])
        print(f"恢复：step={step}, epoch={epoch}, batch={batch_position}", flush=True)

    environment = {name: version(name) for name in ("torch", "datasets", "numpy", "subword-nmt", "sacremoses", "sacrebleu")}
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "environment.json", {"packages": environment, "device": str(device), "precision": precision})
    tokenizer = {"tokens": vocabulary.tokens,
                 "bpe_codes": (data_dir / "bpe" / "bpe.codes").read_text(encoding="utf-8")}
    print(f"设备：{device}；精度：{precision}；参数：{sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"训练样本：{len(train_data):,}；验证样本：{len(validation_data):,}；输出：{output_dir}", flush=True)

    # 监控工具初始化可能使用随机数；保存并还原训练随机数状态。
    rng_state = capture_rng()
    tracker = ExperimentTracker(config, output_dir, environment, resume=bool(resume))
    restore_rng(rng_state)

    stop = {"requested": False}
    def request_stop(signum, frame):
        stop["requested"] = True
        print("收到停止信号，将在本次参数更新后保存检查点。", flush=True)
    previous_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}

    def payload():
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "config": config, "tokenizer": tokenizer,
                "data_fingerprint": metadata["fingerprint"], "resume_signature": resume_signature,
                "step": step, "epoch": epoch, "batch_position": batch_position,
                "best_nll": best_nll, "rng": capture_rng(), "environment": environment}

    def log(record):
        import json
        record = {"step": step, "epoch": epoch, **record}
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(record, flush=True)
        tracker.log(record)

    def validate():
        nonlocal best_nll
        loader = make_loader(validation_data, settings, training=False, device=device)
        metrics = evaluate_loss(model, loader, device, precision)
        log(metrics)
        if metrics["val_nll"] < best_nll:
            best_nll = metrics["val_nll"]
            save_checkpoint(output_dir / "best.pt", payload())

    window_loss, window_tokens, window_steps = 0.0, 0, 0
    started = time.monotonic()
    last_validation = -1
    model.train()
    try:
        while step < settings["max_steps"] and not stop["requested"]:
            loader = make_loader(train_data, settings, epoch, batch_position, device=device)
            iterator = iter(loader)
            while step < settings["max_steps"] and not stop["requested"]:
                # 先取出一组微批，统计这一整次更新的有效目标 token 数。
                # 每个微批的损失和都除以同一个分母，使长短句获得正确权重。
                group = list(islice(iterator, settings["accumulation_steps"]))
                if not group:
                    epoch += 1
                    batch_position = 0
                    break
                tokens = sum(int((target[:, 1:] != PAD_ID).sum()) for _, target in group)
                optimizer.zero_grad(set_to_none=True)
                lr = transformer_learning_rate(step + 1, config["model"]["d_model"],
                                               settings["warmup_steps"], settings["learning_rate_factor"])
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                loss_sum_value = 0.0
                for source, target in group:
                    source = source.to(device, non_blocking=True)
                    target = target.to(device, non_blocking=True)
                    labels = target[:, 1:]
                    with autocast_context(device, precision):
                        logits = model(source, target[:, :-1])
                        loss_sum = F.cross_entropy(
                            logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                            ignore_index=PAD_ID, reduction="sum", label_smoothing=settings["label_smoothing"],
                        )
                    if not torch.isfinite(loss_sum):
                        raise FloatingPointError(f"训练损失出现非有限值，step={step + 1}")
                    scaler.scale(loss_sum / tokens).backward()
                    loss_sum_value += loss_sum.item()
                # 先还原 FP16 梯度，再裁剪；最后一次性更新共享的参数。
                scaler.unscale_(optimizer)
                norm = nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"] or float("inf"),
                                               error_if_nonfinite=precision != "float16")
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                batch_position += len(group)
                if scaler.get_scale() < old_scale:
                    log({"fp16_overflow": True})
                    continue
                step += 1
                window_loss += loss_sum_value
                window_tokens += tokens
                window_steps += 1
                if step % settings["log_every"] == 0 or step == settings["max_steps"]:
                    elapsed = time.monotonic() - started
                    log({"train_loss": window_loss / window_tokens, "lr": lr, "grad_norm": float(norm),
                         "target_tokens_per_update": window_tokens / window_steps,
                         "target_tokens_per_second": window_tokens / max(elapsed, 1e-9)})
                    window_loss, window_tokens, window_steps = 0.0, 0, 0
                    started = time.monotonic()
                if step % settings["validate_every"] == 0 and not stop["requested"]:
                    validate()
                    last_validation = step
                if step % settings["checkpoint_every"] == 0 or stop["requested"]:
                    save_checkpoint(output_dir / "latest.pt", payload())
        if not stop["requested"] and last_validation != step:
            validate()
        save_checkpoint(output_dir / "latest.pt", payload())
        print(f"已保存：{output_dir / 'latest.pt'}（step={step}）", flush=True)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        tracker.finish()
