
from src.config import ModelConfig
from src.model import TeamLanguageModel


from pathlib import Path

import torch

def load_pretrained_model(
    checkpoint_path,
    device,
):
    checkpoint_path = Path(checkpoint_path).expanduser()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # 사전학습 때와 동일한 구조로 모델 생성
    config = ModelConfig(**checkpoint["model_config"])
    model = TeamLanguageModel(config)

    # 누락되거나 예상하지 못한 가중치가 있으면 오류 발생
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.train()

    print(f"Loaded pretrained model: {checkpoint_path}")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Pretraining step: {checkpoint.get('step', 'unknown')}")
    print(f"Device: {device}")

    return model