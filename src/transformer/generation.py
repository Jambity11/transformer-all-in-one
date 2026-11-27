"""自回归束搜索：Encoder 计算一次，Decoder 逐步扩展目标前缀。"""

import re

import torch

from .data import BOS_ID, EOS_ID, PAD_ID
from .functional import make_causal_mask
from .training import autocast_context


@torch.inference_mode()
def beam_search(model, source, beam_size=4, max_new_tokens=256, length_penalty=0.6, precision="float32"):
    """输入一条源序列，返回预测编号。

    beam_size：每一步保留的候选前缀数；1 对应贪心生成。
    max_new_tokens：最多预测的 token 数，包含可能生成的 EOS。
    length_penalty：最终候选分数的长度惩罚指数。
    """
    model.eval()
    if source.ndim == 1:
        source = source.unsqueeze(0)
    device = source.device
    model_limit = model.tgt_position.pe.size(1)
    if beam_size < 1 or max_new_tokens < 1 or length_penalty < 0:
        raise ValueError("beam_size、max_new_tokens 应为正数，length_penalty 应为非负数")
    max_new_tokens = min(max_new_tokens, model_limit)
    with autocast_context(device, precision):
        embedded = model.src_position(model.src_embedding(source))
        memory = model.transformer.encoder(embedded, key_padding_mask=source == PAD_ID)
        sequences = torch.full((1, 1), BOS_ID, dtype=torch.long, device=device)
        scores = torch.zeros(1, device=device)
        lengths = torch.zeros(1, dtype=torch.long, device=device)
        finished = torch.zeros(1, dtype=torch.bool, device=device)
        for _ in range(max_new_tokens):
            width = sequences.size(0)
            target = model.tgt_position(model.tgt_embedding(sequences))
            hidden = model.transformer.decoder(
                target, memory.expand(width, -1, -1),
                tgt_mask=make_causal_mask(sequences.size(1), device=device),
                memory_key_padding_mask=(source == PAD_ID).expand(width, -1),
            )
            logits = model.output_projection(hidden[:, -1]).float()
            log_probs = torch.log_softmax(logits, dim=-1)
            log_probs[:, PAD_ID] = -torch.inf
            log_probs[:, BOS_ID] = -torch.inf
            # 已结束的候选保持分数与有效长度，只继续携带 EOS。
            log_probs[finished] = -torch.inf
            log_probs[finished, EOS_ID] = 0.0
            candidates = scores[:, None] + log_probs
            count = min(beam_size, log_probs.size(-1) - 2)
            scores, indices = candidates.flatten().topk(count)
            parents = indices // log_probs.size(-1)
            tokens = indices % log_probs.size(-1)
            lengths = lengths[parents] + (~finished[parents]).long()
            finished = finished[parents] | (tokens == EOS_ID)
            sequences = torch.cat((sequences[parents], tokens[:, None]), dim=1)
            if finished.all():
                break
    penalties = ((5.0 + lengths.float()) / 6.0).pow(length_penalty)
    best = (scores / penalties).argmax()
    return sequences[best].tolist()


def detokenize_prediction(ids, vocabulary, detokenizer) -> str:
    # @@ 表示一个词内部的子词连接位置；移除后再还原词级标点与空格。
    text = " ".join(vocabulary.decode(ids))
    text = re.sub(r"@@(?: |$)", "", text)
    return detokenizer.detokenize(text.split(), unescape=False)
