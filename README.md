# 댄스와 체조 영상의 동작 분류

MediaPipe로 추출한 관절 33개의 3차원 좌표와 화면 좌표를 이용해 **양팔 벌리기, 다리 찢기, 점프하기**를 구별합니다. 한 구간에 여러 동작이 이어지면 이륙 순간은 점프하기로, 두 다리를 최대로 벌린 순간은 다리 찢기로 나눕니다.

> **전체 실행 순서**　p1_2 → p2 → p3 → p4  
> 저장된 모델로 데모만 보려면 1번에서 설치를 마친 뒤 3번으로 이동하세요.

## 1. Python 버전과 설치 방법

**실험 환경**　Python 3.12.16 · PyTorch 2.5.1 CPU · MediaPipe 0.10.21

저장소를 내려받아 압축을 풀고, `README.md`와 `requirements.txt`가 있는 폴더에서 명령 프롬프트를 엽니다. 운영체제에 맞는 명령을 한 줄씩 실행합니다.

### Windows 명령 프롬프트

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

### Linux 터미널

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

한글 자막에는 Windows의 맑은 고딕 또는 Linux의 Noto Sans CJK를 사용합니다. 다른 글꼴을 쓰려면 환경 변수 `KOFONT`에 한글 TTF 파일 경로를 지정하세요.

## 2. 모델 학습 명령

저장소의 `poses/`에 추출된 키포인트가 있어 원본 영상 없이 재학습할 수 있습니다.

```bash
python p1_2.py
python p2.py
python p3.py replay01
```

1. **전처리**　`p1_2.py`가 원본 중복과 학습·테스트 분리를 검사하고 각 구간을 30개 시점으로 맞춥니다.
2. **데이터 결합**　`p2.py`가 다섯 가지 입력을 `dataset/motion.npz`에 저장합니다.
3. **학습과 평가**　`p3.py`가 원본별 교차 검증으로 모델을 선택하고 학습용 5편 전체로 재학습합니다. 결과는 `replay01/model.pt`와 `replay01/metrics.json`에 저장됩니다.

이미 `replay01`이 있다면 학습과 데모 명령에 같은 새 폴더명(예: `replay02`)을 사용하세요.

## 3. 데모 실행 방법

아래에서 사용할 모델에 맞는 명령 하나를 선택하세요. 두 명령 모두 현재 폴더에 **Motion_Demo_Kya.mp4**를 생성하며 기존 동명 파일을 덮어씁니다.

### 저장된 모델로 바로 실행

```bash
python p4.py results
```

### 2번에서 새로 학습한 모델로 실행

```bash
python p4.py replay01
```

기본 데모는 화면 좌표와 3D 골격을 보여 줍니다. 제출 영상처럼 원본에 관절을 겹쳐 보려면 아래 경로를 보유한 Kya 원본 경로로 바꾸세요. 원본 파일의 해시가 일치해야 합니다.

```bat
python p4.py results --video "C:\videos\Kya.mp4"
```

| 재생 구간 | 정답 | 모델 예측 | 최고 점수 |
|---|---|---|---:|
| 00:00–00:21 | 양팔 벌리기 | 양팔 벌리기 | 87.2% |
| 00:21–00:42 | 점프하기 | **양팔 벌리기 (오분류)** | 40.0% |
| 00:42–01:03 | 다리 찢기 | 다리 찢기 | 99.2% |

## 4. 실험 결과 요약

**최종 모델 M4는 테스트 7구간 중 6개를 맞혔습니다.** 정확도는 85.7%, 세 클래스의 F1 점수를 평균한 Macro-F1은 0.778입니다. Kya 시연은 이 중 3구간을 보여 주며 2개를 맞혔습니다.

| 평가 단계 | 정답 수 | 정확도 | Macro-F1 |
|---|---:|---:|---:|
| 기준 MLP (M0) 교차 검증 | 8/12 | 66.7% | 0.641 |
| 최종 MLP (M4) 교차 검증 | 11/12 | 91.7% | 0.915 |
| 최종 MLP (M4) 테스트 | 6/7 | 85.7% | 0.778 |

**학습과 테스트 분리**　Paisley, Alina, Nikita, Amy, Kirstin의 12구간으로 학습했습니다. 검증용 원본을 한 편씩 바꿔 총 5회 비교했습니다. Kya, Marilu, Malani는 테스트에만 사용했습니다.

**실패 분석**　Kya의 점프에서 골반 상승량은 화면 높이의 7.6%로 학습 점프 4개보다 작았습니다. 모델은 양팔 벌리기 40.0%, 다리 찢기 30.5%, 점프하기 29.6%를 출력했습니다. 상승 폭이 작은 점프를 추가 수집해 이 가설을 확인할 필요가 있습니다.

### 결과 확인과 데이터 출처

`python verify.py`로 저장된 예측을 검증합니다. 구간별 점수는 `results/test_predictions.csv`, 혼동 행렬은 `results/metrics.json`의 `cm`에 있습니다. 행은 정답, 열은 예측이며 순서는 양팔 벌리기, 다리 찢기, 점프하기입니다.

[Sharkcookie Photography](https://www.youtube.com/@sharkcookie.photography/shorts)의 영상 8편에서 19구간을 사용했습니다. 원본 파일명과 해시는 `poses/sources.csv`, 구간과 라벨은 `clips.csv`에 기록했습니다. 원본과 데모 영상은 저장소에서 제외했습니다.
