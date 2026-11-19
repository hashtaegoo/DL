"""Transformers의 linear warmup + cosine decay 스케줄러."""
import math
from transformers import get_cosine_with_min_lr_schedule_with_warmup_lr_rate


def build_scheduler(optimizer, name, total_updates, warmup_ratio, min_lr_ratio):
    if name not in ("none", "cosine"):
        raise ValueError("Unknown scheduler.")
    if total_updates < 1 or not 0 <= warmup_ratio < 1 or not 0 <= min_lr_ratio <= 1:
        raise ValueError("Invalid scheduler settings.")
    if name == "none":
        return None, {"name": "none"}

    # 최소 한 번의 cosine 구간을 남긴다. 한 번만 갱신하면 warmup은 없다.
    warmup_updates = min(math.ceil(total_updates * warmup_ratio), total_updates - 1)
    settings = {
        "name": name,
        "implementation": "transformers_cosine_warmup_lr_rate",
        "total_updates": total_updates,
        "warmup_ratio": warmup_ratio,
        "warmup_updates": warmup_updates,
        "min_lr_ratio": min_lr_ratio,
        "num_cycles": 0.5,
        "warmup_lr_rate": None,
        "base_lrs": [group["lr"] for group in optimizer.param_groups],
    }
    scheduler = get_cosine_with_min_lr_schedule_with_warmup_lr_rate(
        optimizer=optimizer,
        num_warmup_steps=warmup_updates,
        num_training_steps=total_updates,
        num_cycles=settings["num_cycles"],
        min_lr_rate=min_lr_ratio,
        warmup_lr_rate=None,
        last_epoch=-1,
    )
    return scheduler, settings
