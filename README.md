# DL — 딥러닝프로그래밍 팀 프로젝트

SmolLM2-135M의 공개 구조와 설정을 참고하여, 지정 데이터로 토크나이저와 언어 모델을 처음부터 학습하는 프로젝트입니다.

현재 저장소에는 초기 모델 구현과 기본 동작 검사 코드가 있습니다.
실제 데이터로 사전학습한 모델은 아직 없습니다.

## 1. 프로젝트 원칙

- 모델 크기: 100M~400M 파라미터
- 사전학습 데이터: `HuggingFaceFW/fineweb-edu`의 `sample-10BT`
- 모델 가중치: 무작위 초기화 후 직접 학습
- 토크나이저: 지정 데이터의 학습용 분할로 직접 학습
- 외부 사전학습 가중치와 이미 학습된 토크나이저는 사용하지 않음
- 참고한 논문·코드·문서의 출처와 적용 내용을 기록
- 구현 내용을 이해하고 설명할 수 있도록 검토
- 실험 결과는 실제 실행 결과에 근거하여 기록

## 2. 현재 구현 상태

### 완료

- JSON 기반 모델 설정 및 설정값 검사
- RMSNorm, RoPE, SwiGLU
- Grouped Query Attention(GQA)
- 인과적 어텐션과 잔차 연결을 포함한 트랜스포머 블록
- 입력 임베딩부터 출력 예측층까지 전체 언어 모델
- 입력 임베딩과 출력층의 가중치 공유
- 기본 동작 검사 스크립트

### 이후 구현

- 지정 데이터 준비 및 학습·검증 분할
- 자체 토크나이저 학습
- 토큰화 및 학습 데이터 구성
- 실제 사전학습·검증 루프
- 체크포인트 저장과 학습 재개
- 실험 설정 및 결과 기록
- 공개될 downstream task에 대한 미세조정·평가

현재 모델은 패딩 없는 연속 토큰 입력을 기준으로 구현했습니다.
패딩 마스크와 추론용 KV 캐시는 아직 지원하지 않습니다.

## 3. 초기 모델 설정

설정 파일: `configs/baseline.json`

| 항목 | 설정 |
|---|---:|
| 목표 어휘 수 | 49,152 |
| Hidden size | 576 |
| FFN intermediate size | 1,536 |
| 트랜스포머 블록 수 | 30 |
| Query 헤드 수 | 9 |
| Key·Value 헤드 수 | 3 |
| 헤드당 차원 | 64 |
| 초기 최대 입력 길이 | 1,024 |
| Attention dropout | 0.0 |
| 입력·출력 가중치 공유 | 사용 |
| 전체 파라미터 수 | 134,515,008 |

SmolLM2-135M의 공개 설정을 기준으로 구성했습니다.
공개 설정의 최대 문맥 길이는 8,192이며, 현재 프로젝트에서는 초기 실행 부담을 줄이기 위해 최대 입력 길이를 1,024로 설정했습니다.

어휘 수는 자체 토크나이저 학습 시 사용할 목표값입니다.
기존 SmolLM2의 어휘나 토크나이저를 가져온 것이 아닙니다.
토크나이저 학습 후 실제 어휘 수와 특수 토큰 ID를 모델 설정에 맞춰 확인해야 합니다.

초기 설정은 공통 비교 기준이며, 이후 팀 실험에 따라 변경할 수 있습니다.

## 4. 파일 구성

- `configs/baseline.json`
  - 초기 모델의 크기와 구조 설정
- `src/config.py`
  - 설정 로딩 및 유효성 검사
- `src/layers.py`
  - RMSNorm, RoPE, SwiGLU
- `src/block.py`
  - GQA 및 트랜스포머 블록
- `src/model.py`
  - 전체 언어 모델과 파라미터 수 계산
- `scripts/check_layers.py`
  - 기본 구성 요소 검사
- `scripts/check_block.py`
  - 블록의 역전파 및 미래 토큰 차단 검사
- `scripts/check_model.py`
  - 전체 모델의 출력, 손실, 가중치 갱신 검사

`docs/`와 `tests/`는 로컬에서 준비한 폴더이며, 아직 파일이 없어 Git에는 포함되지 않습니다.

## 5. 로컬 환경 설정

초기 동작 확인 환경:

- Windows / PowerShell
- Python 3.14.6
- 프로젝트 전용 `.venv`
- CPU용 PyTorch 및 NumPy

아래 명령은 저장소 최상위 폴더에서 실행합니다.

### 가상환경 생성

```powershell
py -3.14 -m venv .venv
```

VS Code에서 `Python: Select Interpreter`를 실행하고
`.venv\Scripts\python.exe`를 선택합니다.

### 라이브러리 설치

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy
```

위 설치는 로컬 CPU 검사 용도입니다.
본 학습 서버에서는 GPU와 드라이버에 맞는 PyTorch 환경을 별도로 구성합니다.

패키지 버전은 아직 저장소에서 고정하지 않았습니다.
공통 학습 환경을 확정할 때 버전을 기록하고 고정할 예정입니다.

## 6. 기본 동작 검사

저장소 최상위 폴더에서 순서대로 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m scripts.check_layers
.\.venv\Scripts\python.exe -m scripts.check_block
.\.venv\Scripts\python.exe -m scripts.check_model
```

검사 항목:

- RMSNorm·SwiGLU의 출력 크기와 역전파
- RoPE의 위치 0 동작, 벡터 길이 보존, 역전파
- 트랜스포머 블록의 출력 크기와 역전파
- 뒤쪽 토큰 변경이 앞쪽 출력에 영향을 주지 않는지 확인
- 전체 모델의 출력 크기와 가중치 공유
- 손실 계산, 역전파, optimizer의 가중치 갱신
- 기준 모델의 파라미터 수

초기 로컬 실행에서 위 검사를 통과했습니다.
기준 모델의 파라미터 수는 `134,515,008`개입니다.

검사는 작은 모델과 무작위 입력으로 수행합니다.
출력되는 `Test loss`는 실제 언어 모델 성능이나 사전학습 결과가 아닙니다.
기준 모델의 파라미터 수는 `meta` 장치를 이용해 실제 가중치 메모리를 할당하지 않고 계산합니다.

## 7. 모델 사용 방식

```python
import torch

from src.config import ModelConfig
from src.model import TeamLanguageModel

config = ModelConfig.from_json("configs/baseline.json")
model = TeamLanguageModel(config)

# 토크나이저 연결 전의 입력 형식 예시
input_ids = torch.randint(0, config.vocab_size, (1, 8))

with torch.no_grad():
    logits = model(input_ids)

print(logits.shape)  # [1, 8, 49152]
```

위 예시는 실제 크기의 기준 모델을 CPU 메모리에 생성합니다.
간단한 동작 확인에는 앞의 검사 스크립트를 사용하면 됩니다.

- 입력: `[batch, sequence]` 형태의 정수 토큰 ID
- 출력: `[batch, sequence, vocab_size]` 형태의 logits
- 모델 내부에서 정답 이동이나 손실 계산을 수행하지 않음

다음 토큰 예측 학습에서는 다음과 같이 입력과 정답을 구성합니다.

```python
inputs = tokens[:, :-1]
targets = tokens[:, 1:]
logits = model(inputs)
```

출력 logits와 targets로 cross-entropy를 계산합니다.
현재는 토크나이저가 연결되지 않아 문자열 입력 및 텍스트 생성 기능은 제공하지 않습니다.

## 8. 팀 협업 방식

- `main`: 팀이 함께 사용하는 통합 코드
- 개인 브랜치: 각자의 구현 및 실험
- 개인 브랜치에서 작업 후 커밋·푸시
- Pull Request(PR)로 변경 내용과 검사 결과 공유
- 검토 후 `main`에 병합

초기 코드가 `main`에 병합된 후, 각자 자신의 브랜치에서 다음 명령으로 공통 코드를 반영합니다.
커밋하지 않은 변경 사항이 있다면 먼저 정리합니다.

```powershell
git fetch origin
git merge origin/main
```

개인 브랜치에 푸시한 내용은 `main`에 자동 반영되지 않습니다.
팀원의 변경 사항이 병합되면 최신 `main`을 다시 반영합니다.

실험 결과를 공유할 때는 다음 내용을 함께 기록합니다.

- 변경 목적과 구현 내용
- 사용한 설정 및 코드 커밋
- 데이터 범위와 학습 토큰 수
- 학습 시간, 처리량, 검증 결과
- 한계와 다음 실험 방향

## 9. 데이터·학습 결과 관리

다음 경로는 `.gitignore`로 제외합니다.

- `data/`
- `checkpoints/`
- `outputs/`
- `runs/`
- `*.parquet`
- `.venv/`

대용량 데이터와 체크포인트는 별도 저장소로 공유합니다.
재현에 필요한 설정, 실행 방법, 요약 결과는 Git에 기록합니다.

## 10. 참고 자료

- [SmolLM2 논문](https://arxiv.org/abs/2502.02737)
- [SmolLM2-135M 공개 설정](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json)
- [PyTorch SDPA 문서](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [FineWeb-Edu 데이터셋](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

SmolLM2의 공개 설정을 구조 기준으로 참고하고, PyTorch의 기본 연산과 SDPA를 이용해 프로젝트 모델을 구성했습니다.
사전학습 가중치와 학습된 토크나이저는 불러오지 않습니다.

초기 코드 작성에는 ChatGPT의 도움을 받았습니다.
팀원들이 코드를 검토하고 동작 원리를 이해한 뒤 수정·확장하며, 추가로 참고한 자료와 변경 이유를 기록합니다.