import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_seq_len: int
    rms_norm_eps: float
    rope_theta: float
    initializer_range: float
    attention_dropout: float
    tie_word_embeddings: bool

    def __post_init__(self):
        positive_integer_fields = (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "max_seq_len",
        )
        for name in positive_integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_attention_heads."
            )

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads."
            )

        if self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim.")

        for name in ("rms_norm_eps", "rope_theta", "initializer_range"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive.")

        if not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError("attention_dropout must be in [0, 1).")

        if type(self.tie_word_embeddings) is not bool:
            raise ValueError("tie_word_embeddings must be a boolean.")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path):
        with Path(path).open("r", encoding="utf-8") as file:
            return cls(**json.load(file))

@dataclass
class TrainConfig:
    train_seed: int
    batch_size: int
    small_model_seq_len: int
    full_model_seq_len: int
    save_every: int
    eval_every: int
    warmup_ratio: float = 0.03
    min_lr_ratio: float = 0.1

    def __post_init__(self):
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1).")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1].")
        positive_integer_fields = (
            "train_seed",
            "batch_size",
            "small_model_seq_len",
            "full_model_seq_len",
            "save_every",
            "eval_every"
        )

        for name in positive_integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

    @classmethod
    def from_json(cls, path):
        with Path(path).open("r", encoding="utf-8") as file:
            return cls(**json.load(file))