# Watermark Masking & Removal ML Pipeline (`watermark-masking-removal-ml`)

- **수행 시기(YYYY.MM)**: 2024.11 ~ 2024.12 *(후속 DIP 추론 파라미터 실험 `2025.01`)*
- **출처/맥락**: 서울과학기술대학교 3학년 2학기(`2024 2학기`) `기계학습` 3인 팀 프로젝트 — *「워터마크 이미지 마스킹 및 제거를 위한 머신러닝 모델 구축」* *(팀원 전원 사전 GitHub 공개 동의 완료; 선행 탐색: 2024 1학기 정보보호론·컴퓨터비전)*
- **한 줄 요약**: COCO 기반 합성 워터마크 데이터셋 생성, 경량 U-Net 워터마크 마스크 분할(Stage 1), Deep Image Prior 비지도 인페인팅 제거(Stage 2), PSNR/SSIM 정량 평가를 통합한 2-Stage 딥러닝 워터마크 제거 파이프라인
- **기술 스택**: Python 3, PyTorch, TensorFlow/Keras (Stage 1 U-Net), OpenCV, Pillow, scikit-image, scikit-learn, NumPy, Matplotlib, tqdm
- **주요 구조 및 실행 방법**: `src/{data_gen, extractor_unet, remover_dip, eval}`, `third_party/watermark_removal_pytorch/`(MIT), `data/samples/`(즉시 체험용 COCO 기반 6쌍 샘플, ~1.8 MB), `assets/`(학습 곡선·보고서 비교·샘플 복원 시각 자료), `docs/`. Step 0(`watermark_maker.py`, `watermarked.py`, `watermark_gen_masklabel.py`), Step 2(`inference.py` PyTorch DIP), Step 3(`model_eval.py`)은 동봉 샘플로 **로컬 실행 검증 완료**; Step 1 TensorFlow U-Net 재학습/추론은 로컬 `tensorflow` 미설치 및 19.2 GB 학습셋 미동봉으로 **`미확인`**

---

## 1. 프로젝트 배경 및 문제 정의

워터마크는 디지털 이미지의 저작권 보호를 위해 널리 쓰이지만, 연구·복원·데이터셋 정제 과정에서는 시각적 품질 저하와 재사용성 제약을 유발합니다. 기존 상용 워터마크 제거 도구나 단일 End-to-End 회귀 CNN은 특정 워터마크 패턴과 제한된 학습 데이터 분포에 과도하게 의존하여, **새로운 텍스트/로고 워터마크나 복잡한 배경 환경에서 일반화 성능이 급격히 하락**하는 한계를 보입니다.

본 프로젝트는 이 문제를 **두 개의 독립적인 하위 문제**로 분해하여 해결했습니다:
1. **Stage 1 (Watermark Masking)**: 경량 U-Net 분할 모델로 워터마크 픽셀 영역만 정밀하게 이진 마스크로 추출
2. **Stage 2 (Zero-Shot Blind Inpainting)**: 대규모 제거 데이터셋 사전 학습 없이 **Deep Image Prior(DIP)** 로 단일 이미지의 자연스러운 구조 통계만으로 마스크 영역을 복원

---

## 2. 팀원 구성 및 본인 역할 (My Role / Contribution)

- **팀 구성**: 3인 팀 프로젝트 (서울과학기술대학교 컴퓨터공학과 3학년 2학기 `기계학습`)
- **본인 담당 파트 (My Role / Contribution)**: `미확인 — 직접 기입 필요` *(최종 보고서 및 기획안 원문에 공동 저자 3인만 기재되어 있고 모듈별 상세 역할 분담 표가 없어 임의 추정하지 않았습니다. 스테이징 정제 및 크로스 플랫폼 실행 파이프라인 패키지화는 본인이 수행했습니다.)*

---

## 3. 이론적 배경 및 아키텍처·알고리즘 설계 의도

```mermaid
flowchart LR
    A["Clean Images\n(COCO unlabeled2017 / data/samples)"] --> B["Step 0: Synthetic Data Gen\n(512x512, 50% White Bias,\nAlpha > 0.5, Geo+Color Aug)"]
    B --> C["Watermarked Image\n+ GT Binary Mask"]
    C --> D["Step 1: Lightweight U-Net\n(TF/Keras 16->32->64,\nDice + Focal Loss)"]
    D --> E["Predicted Binary Mask"]
    E --> F["Step 2: Deep Image Prior\n(PyTorch SkipEncoderDecoder,\nDepthwise Separable Conv)"]
    C --> F
    F --> G["Restored Output Image"]
    A --> H["Step 3: Evaluation\n(PSNR & SSIM)"]
    G --> H
```

### Step 0 — COCO 기반 대규모 합성 데이터셋 설계 (`src/data_gen/`)
- **원본 데이터셋**: [COCO (`unlabeled2017`)](https://cocodataset.org/#home)에서 약 **12만 장**을 수집해 `512 × 512`로 정규화(Train 80% / Validation 20%).
- **도메인 맞춤 합성 휴리스틱**:
  - 실제 웹 워터마크 다수가 흰색 계열임을 반영해 **약 50% 확률로 흰색 워터마크**를 생성하도록 분포 조정.
  - 투명도(Alpha)가 `0.5` 이하인 흰색 워터마크에서 초기 U-Net의 마스크 추출 실패가 관찰되어, **투명도 하한을 조정**해 학습 안정성 확보.
  - **데이터 증강**: 기하학적 변환(좌우/상하 반전, 위치 이동, 크기 변화) + 색상 변환(밝기·색조·채도 조정).

### Stage 1 — 경량 U-Net 워터마크 마스크 분할기 (`src/extractor_unet/`)
- **구조 선택 근거**: 표준 U-Net의 연산량과 과적합 문제를 완화하기 위해 필터 채널을 **`16 → 32 → 64` (Encoder) → Bottleneck → `64 → 32 → 16` (Decoder)** 로 경량화하고, `Concatenate` Skip Connection으로 저수준 경계/텍스처 정보를 복원 경로에 직접 전달했습니다(`512 × 512 × 3` 입력 → `1-ch Sigmoid` 출력).
- **복합 손실 함수 (`Dice Loss + Focal Loss`)**:
  - 전체 이미지 대비 워터마크 픽셀 비중이 극히 작은 **심각한 클래스 불균형** 때문에 단순 Accuracy는 ~98~99%로 과대평가되는 문제가 있습니다.
  - 픽셀 영역 겹침을 직접 최적화하는 **Dice Loss**와 오분류하기 쉬운 경계 픽셀에 가중치를 집중하는 **Focal Loss**(`gamma=2.0, alpha=0.25`)를 결합해 불균형 분할 성능을 개선했습니다.
- **학습 스케줄**: `batch_size = 32`, `epochs = 30`, `ReduceLROnPlateau`(`patience = 3`, `factor = 0.5`, `min_lr = 1e-6`).

### Stage 2 — Deep Image Prior(DIP) 워터마크 제거기 (`src/remover_dip/` + `third_party/`)
- **수학적 정식화 (Ulyanov et al., CVPR 2018)**:
  일반적인 이미지 복원 문제 $x^* = \arg\min_x [E(x; x_0) + R(x)]$ 에서 명시적 정규화 항 $R(x)$ 대신 **무작위 초기화된 CNN 구조 자체의 암묵적 사전 지식(Implicit Prior)** 을 사용합니다:
  $$\theta^* = \arg\min_\theta E\big(f_\theta(z) \odot (1 - m);\; x_0 \odot (1 - m)\big), \qquad x^* = f_{\theta^*}(z)$$
  여기서 $z$는 고정 랜덤 노이즈 입력(`scale = 1/10`), $x_0$는 워터마크 포함 이미지, $m$은 워터마크 이진 마스크입니다. 마스크 외부 영역($1-m$)만 원본과 일치하도록 반복 최적화하면 CNN의 공간 구조 선호 특성으로 인해 마스크 내부($m$)가 자연스럽게 인페인팅됩니다.
- **네트워크 구조 (`SkipEncoderDecoder`)**: 5단계 인코더-디코더(`num_channels = [128]*5`), `Concat` Skip Connection, `DepthwiseSeperableConv2d`(연산량 절감), `ReflectionPad2d`, `BatchNorm2d`, `LeakyReLU(0.2)`, `Nearest Upsample(×2)`. (MIT 라이선스 `braindotai/Watermark-Removal-Pytorch` 기반 확장)

---

## 4. 실험 결과 요약 및 시각 자료

### 4-1. Stage 1 (U-Net) 학습 곡선 (30 Epochs)

![U-Net 30 Epoch 학습 및 검증 곡선](./assets/unet_training_curves.png)
*그림 1. 30 Epoch 기준 Training/Validation Loss, Accuracy(~0.99), IoU(~0.60 수렴; 최종 보고서 본문에서는 별도 평가 기준 IoU > 0.8 언급), F1 Score(>0.73) 변화. Train/Val 곡선이 밀착 수렴하여 경량화 이후 과적합이 억제됨을 확인.*

### 4-2. Stage 2 (DIP) 정량 및 정성 복원 결과

> **데이터셋 출처 고지**: 아래 비교 이미지 및 동봉 샘플(`data/samples/`)은 모두 **[COCO (Common Objects in Context, `unlabeled2017`)](https://cocodataset.org/)** 공개 이미지에 합성 워터마크를 적용해 실험한 결과입니다.

| 평가 구분 | 케이스 / 샘플 ID | PSNR (dB) | SSIM | 비고 |
| :--- | :--- | :---: | :---: | :--- |
| **최종 보고서 결과** | Case 2 (Surfer / `"The Wall Street Journal"`) | **35.86** | **0.9570** | COCO 이미지 기반, 배경 파도 텍스처 자연 복원 |
| **최종 보고서 결과** | Case 3 (Dog on couch / `"Bloomberg"`) | **34.56** | **0.8113** | 복잡한 털 질감 위 일부 잔상 관찰 |
| **스테이징 샘플 실측** | `000000000008` (`src/eval/model_eval.py` 검증) | **34.03** | **0.9570** | COCO `unlabeled2017` 동봉 샘플 |
| **스테이징 샘플 실측** | `000000000032` (`src/eval/model_eval.py` 검증) | **27.86** | **0.9298** | COCO `unlabeled2017` 동봉 샘플 |

![보고서 Case 2 워터마크 제거 전후 비교](./assets/report_case2_surfer_comparison.png)
*그림 2. 최종 보고서 Case 2 (COCO 이미지 기반): 워터마크 입력(좌) → DIP 복원 결과(우), PSNR 35.86 dB / SSIM 0.9570.*

![보고서 Case 3 입력-마스크-복원 3단 비교](./assets/report_case3_dog_mask_comparison.png)
*그림 3. 최종 보고서 Case 3 (COCO 이미지 기반): 워터마크 입력(좌) → U-Net 추출 마스크(중) → DIP 복원 결과(우), PSNR 34.56 dB / SSIM 0.8113.*

#### 동봉 체험 샘플(`data/samples/`, COCO `unlabeled2017`) 실측 비교

| 샘플 ID (COCO) | 원본 (`data/samples/original`) | 워터마크 입력 (`data/samples/watermarked`) | 마스크 (`data/samples/masks`) | DIP 복원 (`./assets/`) | 실측 PSNR / SSIM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `000000000008` | ![orig-8](./data/samples/original/000000000008.jpg) | ![wm-8](./data/samples/watermarked/watermarked_000000000008.jpg) | ![mask-8](./data/samples/masks/mask_000000000008.jpg) | ![out-8](./assets/sample_0008_dip_output.jpg) | **34.03 dB / 0.9570** |
| `000000000032` | ![orig-32](./data/samples/original/000000000032.jpg) | ![wm-32](./data/samples/watermarked/watermarked_000000000032.jpg) | ![mask-32](./data/samples/masks/mask_000000000032.jpg) | ![out-32](./assets/sample_0032_dip_output.jpg) | **27.86 dB / 0.9298** |

---

## 5. 빌드 및 실행 방법 (Clone-Build-Run)

### 1. 환경 설치
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Step 0 — 합성 워터마크·마스크 생성 *(동봉 샘플 로컬 실행 검증 완료)*
```bash
# OpenCV 기반 합성 (기본값: data/samples/original -> outputs/generated/)
python src/data_gen/watermark_maker.py

# Pillow RGBA 512x512 기반 합성 (크로스 플랫폼 폰트 폴백 지원)
python src/data_gen/watermark_gen_masklabel.py
```

### 3. Step 2 — Deep Image Prior 워터마크 제거 체험 *(PyTorch CPU 로컬 실행 검증 완료)*
```bash
# 빠른 체험 스모크 실행 (CPU 5~50 steps, 헤드리스 저장)
python src/remover_dip/inference.py \
  --image-path data/samples/watermarked/watermarked_000000000008.jpg \
  --mask-path data/samples/masks/mask_000000000008.jpg \
  --training-steps 50 --max-dim 128 --no-show --output-dir outputs/dip_demo

# 고품질 복원 (GPU/MPS 권장, 보고서 설정: lr=0.005, steps=2000, max_dim=256)
python src/remover_dip/inference.py --training-steps 2000 --max-dim 256 --no-show
```

### 4. Step 3 — PSNR / SSIM 정량 평가 *(로컬 실행 검증 완료)*
```bash
python src/eval/model_eval.py
python src/eval/model_eval.py \
  --original data/samples/original/000000000032.jpg \
  --removed assets/sample_0032_dip_output.jpg
```

### 5. Step 1 — U-Net 마스크 추출기 학습/추론 *(실행 재검증 `미확인`)*
> `src/extractor_unet/*.py`는 Python AST 정적 문법 검증을 통과했으나, 로컬 환경에 `tensorflow` 및 학습 가중치(`.keras`)가 없어 실행 재검증은 **`미확인`** 입니다.

전체 데이터셋 재학습 시 [COCO 2017](https://cocodataset.org/#download) `unlabeled2017`(~19 GB)을 `data/unlabeled2017/`에 배치합니다(`.gitignore` 차단):
```bash
pip install tensorflow
python src/data_gen/watermark_gen_masklabel.py \
  --input-dir data/unlabeled2017 \
  --output-dir outputs/train_set/watermarked_images \
  --mask-dir outputs/train_set/mask
WM_IMAGE_DIR=outputs/train_set/watermarked_images \
WM_MASK_DIR=outputs/train_set/mask \
python src/extractor_unet/watermark_extractor_train.py
```

---

## 6. 저장소 구조 및 한계·서드파티 고지

```text
watermark-masking-removal-ml/
├── README.md
├── THIRD_PARTY_NOTICES.md
├── .gitignore
├── requirements.txt
├── assets/                                  # 보고서 학습 곡선·비교 결과·샘플 복원 이미지
├── data/
│   ├── watermark_texts.txt                  # 합성 워터마크 텍스트 사전
│   └── samples/                             # 즉시 체험용 COCO 6쌍 샘플 (~1.8 MB)
├── src/
│   ├── data_gen/                            # 합성 워터마크·마스크 생성 (OpenCV / Pillow)
│   ├── extractor_unet/                      # Stage 1 경량 U-Net 학습·추론 (TensorFlow/Keras)
│   ├── remover_dip/                         # Stage 2 DIP 인페인팅 추론 + ROI 마스크 선택기
│   └── eval/                                # PSNR / SSIM 정량 평가
├── third_party/watermark_removal_pytorch/   # MIT 베이스라인 (LICENSE, api.py, helper.py, model/)
└── docs/                                    # 보고서 요약 및 사전 샘플 출력
```

- **한계점 (최종 보고서 고찰)**: ① 모델 복잡도 증가 시 과적합(Dropout/L2로 해결 미흡 → 경량 모델 채택), ② 불완전 마스크 상태에서 DIP 장기 반복 시 보간에 의한 워터마크 잔상 재생성(마스크 확장·노이즈 추가로 완화), ③ 수동 하이퍼파라미터 튜닝 의존성 및 단일 이미지 반복 최적화에 따른 실시간 처리 한계.
- **서드파티 및 데이터셋 출처**: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), `third_party/watermark_removal_pytorch/LICENSE` (MIT, `braindotai/Watermark-Removal-Pytorch`), 이미지 샘플 출처 [COCO Dataset (`unlabeled2017`)](https://cocodataset.org/).
