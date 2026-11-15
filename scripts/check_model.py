from dataclasses import replace

import torch
from torch.nn import functional as F

from src.config import ModelConfig
from src.model import TeamLanguageModel


def main():
    torch.manual_seed(42)

    baseline = ModelConfig.from_json("configs/baseline.json")
    small_config = replace(
        baseline,
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_seq_len=32,
    )

    model = TeamLanguageModel(small_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    assert model.embedding.weight is model.lm_head.weight

    # 9개 토큰으로 길이 8의 입력과 정답을 만든다.
    tokens = torch.randint(0, small_config.vocab_size, (2, 9))
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]

    logits = model(inputs)
    assert logits.shape == (2, 8, small_config.vocab_size)

    loss = F.cross_entropy(
        logits.reshape(-1, small_config.vocab_size),
        targets.reshape(-1),
    )
    assert torch.isfinite(loss)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    before = model.embedding.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.embedding.weight.detach())

    print("PASS: logits shape and shared embedding")
    print("PASS: loss, gradients and weight update")
    print(f"Test loss: {loss.item():.4f}")

    # 실제 메모리를 할당하지 않고 기준 모델의 파라미터 수만 확인한다.
    with torch.device("meta"):
        baseline_model = TeamLanguageModel(baseline)

    parameter_count = baseline_model.count_parameters()
    assert 100_000_000 <= parameter_count <= 400_000_000

    print(f"Baseline parameters: {parameter_count:,}")
    print("PASS: baseline is within the 100M–400M range")


if __name__ == "__main__":
    main()