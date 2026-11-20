"""학습한 토크나이저가 팀에서 쓰기에 문제가 없는지 검사한다.

실행 예 (먼저 scripts.train_tokenizer로 토크나이저를 학습해 둔다):
    python -m scripts.check_tokenizer
"""

import argparse
import tempfile
from pathlib import Path

from src.config import ModelConfig
from src.tokenizer import DEFAULT_TOKENIZER_PATH, TeamTokenizer

SAMPLES = [
    "Hello, students!",
    "In 2026, a 134,515,008-parameter model was trained.",
    "딥러닝 팀 프로젝트 한글 테스트",
    "Emoji 😭😂🤣🥲",
    "Line one\nLine two\n\n    indented line",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default = DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--config", default = "configs/baseline.json")
    args = parser.parse_args()

    tok = TeamTokenizer.from_file(args.tokenizer)
    config = ModelConfig.from_json(args.config)

    #모델 config와 어휘 수가 같아야 임베딩 표와 번호가 맞는다
    assert tok.vocab_size == config.vocab_size, (tok.vocab_size, config.vocab_size)
    print(f"PASS: vocab size matches model config ({tok.vocab_size :,})")

    #데이터 코드는 [EOS] = 2를 전제로 함
    assert(tok.pad_id, tok.bos_id, tok.eos_id) == (0, 1, 2)
    print("PASS: special token IDs [PAD]=0, [BOS]=1, [EOS]=2")

    #encode 후 decode하면 원래 글과 똑같아야 함
    for text in SAMPLES:
        assert tok.decode(tok.encode(text)) == text, text
    print(f"PASS: encode/decode round trip ({len(SAMPLES)} samples)")

    #add_eos는 끝에 [EOS]만 붙이고, encode_batch는 하나씩 encode한 결과와 같아야 한다
    ids = tok.encode(SAMPLES[0], add_eos = True)
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids) == SAMPLES[0]
    assert tok.encode_batch(SAMPLES) == [tok.encode(text) for text in SAMPLES]
    print("PASS: add_eos and encode_batch")

    #저장했다가 다시 불러와도 같은 번호 나와야함
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tokenizer.json"
        tok.save(path)
        reloaded = TeamTokenizer.from_file(path)
        assert reloaded.encode_batch(SAMPLES) == tok.encode_batch(SAMPLES)
    print("PASS: save and reload give the same IDs")

    #데이터 uint16(.bin)으로 저장하므로 모든 번호가 65,535 이하여야 함
    all_ids = [i for ids in tok.encode_batch(SAMPLES) for i in ids]
    assert 0 <= min(all_ids) and max(all_ids) < tok.vocab_size <= 65536
    print("PASS: all IDs fit in uint16")

if __name__ == "__main__":
    main()