import argparse
from pathlib import Path

import torch


def summarize(path):
    checkpoint = torch.load(
        Path(path).expanduser(),
        map_location="cpu",
        weights_only=True,
    )
    stats = {}

    for name, tensor in checkpoint["model_state_dict"].items():
        if not tensor.is_floating_point():
            continue

        values = tensor.detach().float()
        finite = torch.isfinite(values)

        stats[name] = {
            "finite": finite.all().item(),
            "rms": values.square().mean().sqrt().item(),
            "absmax": values.abs().max().item(),
        }

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", help="기준 체크포인트")
    parser.add_argument("target", help="비교 체크포인트")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    reference = summarize(args.reference)
    target = summarize(args.target)

    nonfinite = [name for name, s in target.items() if not s["finite"]]
    print("NaN/Inf 포함:", nonfinite or "없음")

    rows = []
    for name, current in target.items():
        if name not in reference:
            continue
        before = reference[name]
        if not before["finite"] or not current["finite"]:
            continue

        ratio = current["rms"] / max(before["rms"], 1e-12)
        rows.append((ratio, name, before, current))

    rows.sort(key=lambda row: row[0], reverse=True)

    print("\nRMS 증가 비율이 큰 순서")
    for ratio, name, before, current in rows[:args.top]:
        print(
            f"{name}\n"
            f"  RMS: {before['rms']:.6g} -> {current['rms']:.6g}"
            f" ({ratio:.3f}x)\n"
            f"  absmax: {before['absmax']:.6g}"
            f" -> {current['absmax']:.6g}"
        )


if __name__ == "__main__":
    main()