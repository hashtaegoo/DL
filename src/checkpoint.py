import torch
from dataclasses import asdict


def save_checkpoint(path, model, optimizer, step, epoch, batch_index, device, meta, data_sha256, seed, batch_size, seq_len, data_mode, min_eval_loss, scheduler=None, scheduler_config=None):
    """갱신이 끝난 step의 상태를 저장. 임시 파일을 완성한 뒤 교체."""
    rng_state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        rng_state["cuda"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        rng_state["mps"] = torch.mps.get_rng_state()

    checkpoint = {
        "format_version": 2,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
        "batch_index": batch_index,  # 현재 epoch에서 완료한 배치 수
        "seed": seed,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "rng_state": rng_state,
        "device_type": device.type,
        "tokenizer_sha256": meta["tokenizer_sha256"],
        "data_mode": data_mode,
        "data_sha256": data_sha256,
        "scheduler_config": scheduler_config or {"name": "none"},
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": min_eval_loss
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    print(f"Saved checkpoint: {path} (step {step})")


def restore_rng_state(checkpoint, device):
    # 모델 생성이 난수를 소비하므로 모든 객체를 복원한 다음 호출한다.
    rng = checkpoint["rng_state"]
    torch.set_rng_state(rng["cpu"])
    assert checkpoint["device_type"] == device.type, "Device type changed; RNG state may not be restored correctly."
    if device.type == "cuda" and "cuda" in rng:
        if len(rng["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(rng["cuda"])
        else:
            print("CUDA device count changed: GPU RNG states were not restored.")
    elif device.type == "mps" and "mps" in rng:
        torch.mps.set_rng_state(rng["mps"])