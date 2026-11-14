"""작은 고정 배치로 학습 루프를 확인한다. 실제 사전학습용 데이터는 사용하지 않는다."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

# VS Code에서 파일을 직접 실행해도 src를 찾을 수 있게 한다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ModelConfig
from src.model import TeamLanguageModel


def train_step(model, batch, optimizer, device):
    """targets = input_ids[:, 1:]이라고 가정."""
    model.train()
    input_ids = batch["input_ids"].to(device)
    targets = batch["targets"].to(device)
    if input_ids.ndim != 2 or input_ids.shape != targets.shape:
        raise ValueError("input_ids and targets must have matching [batch, sequence] shapes.")

    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)
    # targets는 이미 이동되어 있으므로 여기서 다시 이동하지 않는다.
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
    )
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Loss is NaN or infinity.")

    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return loss.detach().item()



def save_checkpoint(path, model, optimizer, step, batch, first_loss, device):
    """갱신이 끝난 step의 상태를 저장. 임시 파일을 완성한 뒤 교체."""
    rng_state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        rng_state["cuda"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        rng_state["mps"] = torch.mps.get_rng_state()

    checkpoint = {
        "format_version": 1,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "first_loss": first_loss,
        # 실제 데이터 연결 전이므로 동일한 임시 배치 자체를 보관한다.
        "batch": {key: value.detach().cpu() for key, value in batch.items()},
        "rng_state": rng_state,
        "device_type": device.type,
        "tokenizer_id": None,  # 임시 토큰에는 실제 토크나이저가 없다.
        "data_mode": "synthetic_fixed_batch",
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
    if checkpoint["device_type"] != device.type:
        print("Device changed: exact numerical reproduction is not guaranteed.")
    if device.type == "cuda" and "cuda" in rng:
        if len(rng["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(rng["cuda"])
        else:
            print("CUDA device count changed: GPU RNG states were not restored.")
    elif device.type == "mps" and "mps" in rng:
        torch.mps.set_rng_state(rng["mps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100, help="Total target steps, including completed steps.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume from.")
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT_ROOT / "checkpoints" / "smoke_test.pt",
                        help="Output checkpoint (overwritten at each save).")
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()
    if args.save_every < 1:
        parser.error("save-every must be positive.")
    if args.steps < 1 or not 0 < args.lr < float("inf"):
        parser.error("steps and lr must be positive and finite.")

    torch.manual_seed(42)
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)

    checkpoint = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 1 or checkpoint.get("data_mode") != "synthetic_fixed_batch":
            parser.error("Unsupported checkpoint format or data mode.")
        config = ModelConfig(**checkpoint["model_config"])
        start_step = checkpoint["step"]
        if args.steps <= start_step:
            parser.error(f"steps must exceed the saved step ({start_step}).")
    else:
        baseline = ModelConfig.from_json(PROJECT_ROOT / "configs" / "baseline.json")
        # 학습 동작 확인용으로 크기를 줄인다. baseline.json은 변경하지 않는다.
        config = replace(
            baseline, vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_seq_len=32, attention_dropout=0.0,
        )
        start_step = 0

    model = TeamLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        # optimizer 복원 시 저장된 학습률도 복원된다. --lr은 새 학습에만 적용된다.
        batch = checkpoint["batch"]
        first_loss = checkpoint["first_loss"]
        restore_rng_state(checkpoint, device)
        print(f"Resumed step {start_step}; lr={optimizer.param_groups[0]['lr']}")
    else:
        # 실제 데이터 연결 시 이 부분을 데이터 담당자의 DataLoader로 교체한다.
        tokens = torch.randint(0, config.vocab_size, (2, 17))
        batch = {
            "input_ids": tokens[:, :-1].contiguous(),
            "targets": tokens[:, 1:].contiguous(),
        }
        first_loss = None

    print(f"Device: {device} | Parameters: {model.count_parameters():,}")
    print("Smoke test: repeated synthetic batch; this is not pretraining.")
    for step in range(start_step + 1, args.steps + 1):
        loss = train_step(model, batch, optimizer, device)
        if first_loss is None:
            first_loss = loss
        print(f"step {step:03d}/{args.steps} | loss {loss:.4f}")
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(args.checkpoint, model, optimizer, step, batch, first_loss, device)

    # 마지막 optimizer 갱신 이후 같은 배치의 손실을 확인한다.
    model.eval()
    with torch.no_grad():
        logits = model(batch["input_ids"].to(device))
        final_loss = F.cross_entropy(
            logits.reshape(-1, config.vocab_size),
            batch["targets"].to(device).reshape(-1),
        ).item()
    print(f"Same-batch loss: {first_loss:.4f} -> {final_loss:.4f}")


if __name__ == "__main__":
    main()

