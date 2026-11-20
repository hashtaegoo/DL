"""팀 공통 토크나이저.

학습된 tokenizer.json을 불러와 글 <-> 토큰 번호 변환과 특수 토큰 번호를 제공한다.
데이터·학습·평가 코드는 이 파일의 TeamTokenizer만 사용한다.

사용 예:
    tok = TeamTokenizer.from_file("tokenizer/tokenizer.json")
    ids = tok.encode("Hello", add_eos=True)
    text = tok.decode(ids)
"""

from pathlib import Path
from tokenizers import Tokenizer

# 특수 토큰 이름. 데이터 담당과 합의한 값이며, 바뀌면 이 부분만 수정하면 된다.
# 토크나이저 학습 시 이 순서대로 추가되어 [PAD]=0, [BOS]=1, [EOS]=2 번호를 갖는다.
PAD_TOKEN = "[PAD]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]

# 학습한 토크나이저 파일의 기본 위치
DEFAULT_TOKENIZER_PATH = "tokenizer/tokenizer.json"

class TeamTokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.pad_id = self._token_id(PAD_TOKEN)
        self.bos_id = self._token_id(BOS_TOKEN)
        self.eos_id = self._token_id(EOS_TOKEN)

    @classmethod
    def from_file(cls, path = DEFAULT_TOKENIZER_PATH):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        return cls(Tokenizer.from_file(str(path)))

    def _token_id(self, token):
        # 특수 토큰이 없으면 None을 그대로 쓰지 않고 바로 에러를 낸다.
        # 잘못 학습된 토크나이저를 토큰화 단계에서 일찍 발견하기 위함이다.
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Special token {token} is missing from the tokenizer.")
        return token_id

    # 특수 토큰을 포함한 실제 어휘 수. 모델 설정의 vocab_size와 같아야 한다.
    @property
    def vocab_size(self):
        return self._tokenizer.get_vocab_size()

    def encode(self, text, add_eos = False):
        ids = self._tokenizer.encode(text).ids
        # 여러 문서를 이어 붙여 학습할 때 문서 경계를 알리기 위해 끝에 [EOS]를 붙인다.
        if add_eos:
            ids.append(self.eos_id)
        return ids

    # 문서 여러 개를 한 번에 처리한다. 하나씩 encode하는 것보다 훨씬 빠르다.
    def encode_batch(self, texts, add_eos = False):
        encodings = self._tokenizer.encode_batch(texts)
        batch = [encoding.ids for encoding in encodings]
        if add_eos:
            for ids in batch:
                ids.append(self.eos_id)

        return batch

    # skip_special_tokens=True이면 [EOS] 같은 표시용 토큰은 빼고 글만 돌려준다.
    def decode(self, ids, skip_special_tokens = True):
        return self._tokenizer.decode(ids, skip_special_tokens = skip_special_tokens)

    # 토크나이저를 파일로 저장한다. 폴더가 없으면 만든다.
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents = True, exist_ok = True)
        self._tokenizer.save(str(path))
        
