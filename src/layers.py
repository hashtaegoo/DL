import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        # 제곱과 평균 계산은 float32로 수행해 수치 오차를 줄인다.
        values = x.float()
        mean_square = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(mean_square + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len, theta):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even.")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        dimensions = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = theta ** (-dimensions / head_dim)
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)

        # 벡터의 앞 절반과 뒤 절반을 짝지어 회전하는 방식이다.
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos_table", angles.cos(), persistent=False)
        self.register_buffer("sin_table", angles.sin(), persistent=False)

    def forward(self, x):
        # 입력: [batch, heads, sequence, head_dim]
        if x.ndim != 4 or x.shape[-1] != self.head_dim:
            raise ValueError("Expected [batch, heads, sequence, head_dim].")

        seq_len = x.shape[-2]
        if seq_len > self.max_seq_len:
            raise ValueError("Sequence exceeds max_seq_len.")

        cos = self.cos_table[:seq_len].to(dtype=x.dtype)[None, None, :, :]
        sin = self.sin_table[:seq_len].to(dtype=x.dtype)[None, None, :, :]

        first_half, second_half = x.chunk(2, dim=-1)
        rotated = torch.cat((-second_half, first_half), dim=-1)
        return x * cos + rotated * sin


class SwiGLU(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(
            hidden_size, intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            hidden_size, intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=False
        )

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        values = self.up_proj(x)
        return self.down_proj(gate * values)