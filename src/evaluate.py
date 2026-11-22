import math

import torch
from torch.nn import functional as F


def evaluate(model, dataloader, device, max_batches=None, use_bf16=False):
    """이미 한 칸 이동한 targets를 사용해 토큰당 평균 loss를 계산한다."""
    if max_batches is not None:
        if not isinstance(max_batches, int) or max_batches <= 0:
            raise ValueError("max_batches must be a positive integer or None.")

    previous_training = model.training
    total_loss = 0.0
    total_tokens = 0
    num_batches = 0

    model.eval()

    try:
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                targets = batch["targets"].to(device)

                if input_ids.ndim != 2 or input_ids.shape != targets.shape:
                    raise ValueError(
                        "input_ids and targets must have the same [batch, sequence] shape."
                    )

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):

                    logits = model(input_ids)

                    # 배치 평균 대신 토큰별 손실의 합을 누적한다.
                    loss_sum = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                        reduction="sum",
                        ignore_index=-100,
                    )

                value = loss_sum.item()
                if not math.isfinite(value):
                    raise ValueError("Evaluation loss is not finite.")

                total_loss += value
                total_tokens += (targets != -100).sum().item()
                num_batches += 1

                if max_batches is not None and num_batches >= max_batches:
                    break
    finally:
        model.train(previous_training)

    if total_tokens == 0:
        raise ValueError("No valid target tokens were evaluated.")

    return {
        "loss": total_loss / total_tokens,
        "num_tokens": total_tokens,
        "num_batches": num_batches,
    }