import math

import torch
from torch import nn

from src.evaluate import evaluate


class FixedModel(nn.Module):
    """각 위치에서 동일한 확률을 출력하는 검사용 모델."""

    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(
            torch.tensor([0.75, 0.25]).log()
        )

    def forward(self, input_ids):
        return self.logits.expand(*input_ids.shape, -1)


def main():
    model = FixedModel()
    model.train()

    # 첫 배치는 2개, 마지막 배치는 1개 샘플.
    # -100 위치는 손실과 토큰 수 계산에서 제외된다.
    batches = [
        {
            "input_ids": torch.zeros((2, 2), dtype=torch.long),
            "targets": torch.tensor([[0, 0], [0, -100]]),
        },
        {
            "input_ids": torch.zeros((1, 2), dtype=torch.long),
            "targets": torch.tensor([[1, 1]]),
        },
    ]

    before = model.logits.detach().clone()
    model.logits.grad = torch.tensor([0.1, -0.1])
    grad_before = model.logits.grad.clone()

    result = evaluate(model, batches, device="cpu")

    # 정답 0의 확률은 0.75, 정답 1의 확률은 0.25.
    expected = (-3 * math.log(0.75) - 2 * math.log(0.25)) / 5
    assert math.isclose(result["loss"], expected, rel_tol=1e-6)
    assert result["num_tokens"] == 5
    assert result["num_batches"] == 2
    print("PASS: token-weighted loss and ignored targets")

    assert torch.equal(model.logits, before)
    assert torch.equal(model.logits.grad, grad_before)
    assert model.training
    print("PASS: weights, existing gradients and training mode preserved")

    model.zero_grad(set_to_none=True)
    evaluate(model, batches, device="cpu")
    assert model.logits.grad is None
    print("PASS: evaluation creates no parameter gradients")

    model.eval()
    limited = evaluate(model, batches, device="cpu", max_batches=1)
    assert limited["num_batches"] == 1
    assert limited["num_tokens"] == 3
    assert math.isclose(limited["loss"], -math.log(0.75), rel_tol=1e-6)
    assert not model.training
    print("PASS: batch limit and evaluation mode preserved")

    model.train()
    invalid_batch = {
        "input_ids": torch.zeros((1, 2), dtype=torch.long),
        "targets": torch.zeros((1, 1), dtype=torch.long),
    }
    try:
        evaluate(model, [invalid_batch], device="cpu")
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid shapes should raise ValueError.")
    assert model.training
    print("PASS: training mode restored after an error")

    try:
        evaluate(model, [], device="cpu")
    except ValueError:
        pass
    else:
        raise AssertionError("Empty evaluation should raise ValueError.")
    assert model.training
    print("PASS: empty evaluation rejected")


if __name__ == "__main__":
    main()