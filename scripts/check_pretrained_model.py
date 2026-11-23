from src.finetuning import load_pretrained_model

import torch
import argparse
from pathlib import Path

def check_pretrained_model(model, checkpoint_path):
    checkpoint_path = Path(checkpoint_path).expanduser()
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # 1. 로딩된 파라미터·버퍼가 저장된 값과 정확히 같은지 확인
    loaded_state = model.state_dict()
    saved_state = checkpoint["model_state_dict"]

    if loaded_state.keys() != saved_state.keys():
        raise AssertionError("체크포인트와 모델의 state_dict 키가 다릅니다.")

    for name, tensor in loaded_state.items():
        actual = tensor.detach().cpu()
        expected = saved_state[name]

        if actual.dtype != expected.dtype:
            raise AssertionError(f"dtype 불일치: {name}")

        if not torch.equal(actual, expected):
            raise AssertionError(f"가중치 불일치: {name}")

    print("[PASS] 모든 가중치가 체크포인트와 정확히 일치")

    # 2. 짧은 입력으로 forward 동작 검사
    # 실제 문장 평가가 아니라 연산이 정상 동작하는지 확인하는 테스트
    device = next(model.parameters()).device
    seq_len = min(16, model.config.max_seq_len)

    input_ids = (
        torch.arange(seq_len, device=device)
        .remainder(model.config.vocab_size)
        .unsqueeze(0)
    )

    previous_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            logits = model(input_ids)

        expected_shape = (1, seq_len, model.config.vocab_size)

        if tuple(logits.shape) != expected_shape:
            raise AssertionError(
                f"출력 shape 오류: {tuple(logits.shape)} != {expected_shape}"
            )

        if not torch.isfinite(logits).all().item():
            raise AssertionError("출력에 NaN 또는 Inf가 있습니다.")

        print(f"[PASS] Forward 출력 shape: {tuple(logits.shape)}")
        print("[PASS] 출력에 NaN/Inf 없음")
    finally:
        model.train(previous_training)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default = "~/models/pretrained.pt")
    parser.add_argument("--device", default = "auto")
    args = parser.parse_args()

    if args.device == "auto" or "cuda":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(
            args.device
        )



    model = load_pretrained_model(args.checkpoint, device)
    check_pretrained_model(model, args.checkpoint)

if __name__ == "__main__":
    main()