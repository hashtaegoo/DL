"""fineweb-edu 학습용 문서로 byte-level BPE 토크나이저를 학습해 저장한다.

실행 예:
    python -m scripts.train_tokenizer --data <데이터 폴더> --num-docs 100000
"""

import argparse
import time
from pathlib import Path

from datasets import load_from_disk
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Digits, Sequence
from tokenizers.processors import ByteLevel as ByteLevelProcess
from tokenizers.trainers import BpeTrainer

from src.tokenizer import DEFAULT_TOKENIZER_PATH, SPECIAL_TOKENS, TeamTokenizer

def build_tokenizer():
    #바이트 단위로 자르고, 숫자는 한 자리씩 분리
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = Sequence(
        [ByteLevel(add_prefix_space = False), Digits(individual_digits = True)]
    )
    tokenizer.post_processor = ByteLevelProcess(trim_offsets = False)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer

def train(texts, vocab_size):
    tokenizer = build_tokenizer()
    trainer = BpeTrainer(
        vocab_size = vocab_size,
        initial_alphabet = ByteLevel.alphabet(),
        max_token_length = 10,
        #특수 토큰은 이 순서대로 0번부터 [PAD] = 0, [BOS] = 1, [EOS] = 2
        special_tokens = [
            AddedToken(token, special = True, normalized = False)
            for token in SPECIAL_TOKENS
        ],
        show_progress = True,
    )

    def batches(size = 1000):
        for start in range(0, len(texts), size):
            yield texts[start : start + size]

    tokenizer.train_from_iterator(batches(), trainer = trainer, length = len(texts))
    return tokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="dataset folder for load_from_disk")
    parser.add_argument("--num-docs", type=int, default=100000, help="number of leading documents to train on")
    parser.add_argument("--vocab-size", type=int, default=49152)
    parser.add_argument("--out", default=DEFAULT_TOKENIZER_PATH)
    args = parser.parse_args()

    dataset = load_from_disk(args.data)
    num_docs = min(args.num_docs, len(dataset))
    #학습, 검증 분할이 정해지기 전까지는 앞쪽 문서만 사용
    #분할 확정시 학습용 분할만 넣도록 바꿔야 함
    texts = dataset.select(range(num_docs))["text"]
    print(f"Training docs: {num_docs:,} / target vocab: {args.vocab_size:,}")

    start = time.time()
    tokenizer = train(texts, args.vocab_size)
    print(f"Training time: {time.time() - start:.1f}s")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    tokenizer.save(str(out_path))

    #저장한 파일을 팀 공통 방식으로 다시 불러와 확인
    tok = TeamTokenizer.from_file(out_path)
    print(f"Saved: {out_path}")
    print(f"Actual vocab size: {tok.vocab_size:,}")
    print(f"Special token IDs: [PAD]={tok.pad_id}, [BOS]={tok.bos_id}, [EOS]={tok.eos_id}")

if __name__ == "__main__":
    main()