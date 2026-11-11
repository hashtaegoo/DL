import torch
from torch import nn

from src.block import TransformerBlock
from src.layers import RMSNorm


class TeamLanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(
            config.vocab_size, config.hidden_size
        )

        self.blocks = nn.ModuleList(
            TransformerBlock(config)
            for _ in range(config.num_hidden_layers)
        )

        self.final_norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )

        # 모델의 Linear와 Embedding을 지정한 표준편차로 초기화한다.
        self.apply(self._initialize_weights)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight

    def _initialize_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.config.initializer_range,
            )
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids):
        # 입력: [batch, sequence]
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence].")

        seq_len = input_ids.shape[1]
        if not 1 <= seq_len <= self.config.max_seq_len:
            raise ValueError("Sequence length is outside the allowed range.")

        hidden = self.embedding(input_ids)

        for block in self.blocks:
            hidden = block(hidden)

        hidden = self.final_norm(hidden)

        # 출력: [batch, sequence, vocab_size]
        return self.lm_head(hidden)

    def count_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())