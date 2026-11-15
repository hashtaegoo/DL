import torch

from src.layers import RMSNorm, RotaryEmbedding, SwiGLU


def main():
    torch.manual_seed(42)

    x = torch.randn(2, 8, 64, requires_grad=True)
    norm = RMSNorm(hidden_size=64, eps=1e-5)
    ffn = SwiGLU(hidden_size=64, intermediate_size=128)

    output = ffn(norm(x))
    assert output.shape == x.shape
    output.square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for module in (norm, ffn):
        for parameter in module.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()

    rope = RotaryEmbedding(head_dim=16, max_seq_len=32, theta=100000.0)
    q = torch.randn(2, 4, 8, 16, requires_grad=True)
    rotated = rope(q)

    assert rotated.shape == q.shape

    # 위치 0에서는 회전각이 0이므로 원래 값과 같아야 한다.
    torch.testing.assert_close(rotated[:, :, 0], q[:, :, 0])

    # 회전은 각 토큰 벡터의 길이를 보존해야 한다.
    torch.testing.assert_close(
        rotated.square().sum(dim=-1),
        q.square().sum(dim=-1),
    )

    rotated.sum().backward()
    assert q.grad is not None
    assert torch.isfinite(q.grad).all()

    print("PASS: RMSNorm / SwiGLU shapes and gradients")
    print("PASS: RoPE rotation and gradients")


if __name__ == "__main__":
    main()