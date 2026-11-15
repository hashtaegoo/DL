from torch import nn
from torch.nn import functional as F

from src.layers import RMSNorm, RotaryEmbedding, SwiGLU


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.groups = self.num_heads // self.num_kv_heads
        self.dropout = config.attention_dropout

        query_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(
            config.hidden_size, query_size, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, kv_size, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, kv_size, bias=False
        )
        self.out_proj = nn.Linear(
            query_size, config.hidden_size, bias=False
        )

        self.rope = RotaryEmbedding(
            self.head_dim,
            config.max_seq_len,
            config.rope_theta,
        )

    def split_heads(self, x, num_heads):
        batch_size, seq_len, _ = x.shape
        return x.reshape(
            batch_size, seq_len, num_heads, self.head_dim
        ).transpose(1, 2)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        q = self.split_heads(self.q_proj(x), self.num_heads)
        k = self.split_heads(self.k_proj(x), self.num_kv_heads)
        v = self.split_heads(self.v_proj(x), self.num_kv_heads)

        q = self.rope(q)
        k = self.rope(k)

        # 같은 KV 헤드를 공유하는 Query 헤드들에 값을 대응시킨다.
        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        merged = attended.transpose(1, 2).reshape(
            batch_size, seq_len, self.num_heads * self.head_dim
        )
        return self.out_proj(merged)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.ffn = SwiGLU(
            config.hidden_size, config.intermediate_size
        )

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x