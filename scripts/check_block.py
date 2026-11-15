from dataclasses import replace

import torch

from src.config import ModelConfig
from src.block import TransformerBlock


def main():
    torch.manual_seed(42)

    baseline = ModelConfig.from_json("configs/baseline.json")

    # 로컬 검사에만 작은 크기를 사용한다. 원본 JSON은 바뀌지 않는다.
    config = replace(
        baseline,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_seq_len=32,
    )

    block = TransformerBlock(config)
    x = torch.randn(2, 8, config.hidden_size, requires_grad=True)

    output = block(x)
    assert output.shape == x.shape
    output.square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in block.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    print("PASS: block shape and gradients")

    block.eval()
    original = x.detach()
    modified = original.clone()
    modified[:, 4:] = torch.randn_like(modified[:, 4:])

    with torch.no_grad():
        original_output = block(original)
        modified_output = block(modified)

    torch.testing.assert_close(
        original_output[:, :4],
        modified_output[:, :4],
        rtol=1e-5,
        atol=1e-6,
    )

    print("PASS: future tokens do not affect earlier outputs")


if __name__ == "__main__":
    main()