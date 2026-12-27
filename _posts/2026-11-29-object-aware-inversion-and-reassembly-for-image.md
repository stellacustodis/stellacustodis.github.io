---
title: "OBJECT-AWARE INVERSION AND REASSEMBLY FOR IMAGE EDITING"
seo_title: "OIR 논문 리뷰: 객체별 역변환과 재조립으로 이미지 편집"
date: 2026-11-29 02:27:26 +0900
permalink: /posts/object-aware-inversion-and-reassembly-for-image/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-editing, diffusion, ddim, clip]
description: "OIR은 편집 쌍마다 DDIM 역전 스텝을 탐색하고, 같은 스텝에서 객체별 잠재와 원본의 비편집 영역을 합친다. 탐색 점수와 재역전의 역할을 살펴보고, OIRBench에서 측정한 편집 품질과 실행 비용을 비교한다."
related: [ddim]
paper:
  authors: "Zhen Yang, Ganggui Ding, Wen Wang, Hao Chen, Bohan Zhuang, Chunhua Shen"
  venue: "ICLR 2024"
  presentation: "Poster"
  institutions: ["Zhejiang University", "Monash University"]
  notable_authors: ["Chunhua Shen"]
---

## 앵무새와 나뭇가지에 같은 역전 스텝을 쓰면

사진 속 앵무새를 코바늘 인형으로 바꾸고 나뭇가지를 금색으로 바꿀 때, 두 편집에 적합한 노이즈 수준은 서로 다를 수 있다. 객체 인식 역전 및 재조립(Object-aware Inversion and Reassembly, OIR)은 각 편집에 적합한 출발점을 찾아 객체를 따로 편집하고, 같은 샘플링 스텝에서 결과를 합친다.

텍스트 기반 이미지 편집의 입력은 원본 이미지 $I_o$, 원본 프롬프트 $P_o$, 목표 프롬프트 $P_t$다. OIR은 Stable Diffusion에서 $P_o$를 조건으로 [DDIM](/posts/ddim/) 역전(inversion)을 수행해 원본의 잠재 표현(latent representation)을 점차 더 높은 노이즈 수준으로 옮긴다. 역전 경로의 어느 지점에서 디노이징(denoising)을 시작하느냐에 따라 원본을 유지하는 정도와 목표 프롬프트를 반영할 여지가 달라진다.

SDEdit은 노이즈를 더해 편집 여지를 만들고, DiffEdit은 마스크로 편집 영역을 제한하면서 역전 정도를 하이퍼파라미터로 둔다. Plug-and-Play(PnP)는 논문에서 예로 든 50스텝 설정에서 마지막 역전 잠재로 시작해 원본 특징을 주입함으로써 디노이징 중 구조를 유지한다. OIR은 추가 학습 없이 편집 쌍마다 출발 잠재를 탐색한다.

편집 쌍 $(O_o,O_t)$는 $P_o$에 나온 원본 객체 $O_o$와 $P_t$에 나온 대응 목표 $O_t$를 묶은 것이다. 그림 1에서는 역전 스텝별로 편집 결과를 생성하고 사람이 개별 편집의 최적 결과를 골랐다. 앵무새를 코바늘 인형으로 바꾸는 편집은 25스텝, 나뭇가지를 금색으로 바꾸는 편집은 35스텝의 결과가 선택됐다. 두 편집을 40스텝에서 동시에 요청하자 금색이어야 할 가지에 앵무새의 코바늘 속성이 나타났다. 논문은 이런 속성 혼선을 개념 불일치(concept mismatch)라고 부른다.

![앵무새와 나뭇가지의 개별 편집 및 동시 편집 결과를 역전 스텝별로 비교한 그림](/assets/img/posts/object-aware-inversion-and-reassembly-for-image/figure1.jpg){: w="800" }
_그림 1. 첫 두 행의 검은 테두리는 사람이 고른 개별 편집 결과다. 셋째 행은 두 변경을 한 프롬프트로 요청한 결과다._

## 편집 영역의 CLIP 점수와 비편집 영역의 보존 점수

한 편집 쌍을 평가할 때는 역전 스텝 $i$의 잠재를 해당 목표 프롬프트로 끝까지 디노이징해 후보 이미지 $I_t^i$를 얻는다. 점수 계산에는 원본 이미지에서 구한 편집 영역 마스크 $M_e$와 비편집 영역 마스크 $M_{ne}$를 사용한다. 기본 마스크 생성기는 Grounded-SAM이다. 부록 A.5의 방법은 객체 마스크를 CLIP의 이미지 패치 격자에 맞춘 뒤 자기 어텐션(self-attention) 마스크로 변환해 시각 특징 추출을 관심 영역으로 제한한다.

식 (1)은 후보 이미지 $I_t$의 편집 영역과 목표 프롬프트 사이의 CLIP 코사인 유사도를 정규화한다. 분자는 두 특징의 내적이고, 분모는 각 특징의 L2 노름을 곱한 값이다. 역전이 얕아 원본 객체가 거의 그대로 남은 후보는 이 항에서 낮은 점수를 받을 수 있다.

$$
S_e(I_t,P_t,M_e)=
\operatorname{normalize}\left(
\frac{
  \mathrm{CLIP}_{\mathrm{image}}(I_t,M_e)
  \cdot
  \mathrm{CLIP}_{\mathrm{text}}(P_t)
}{
  \|\mathrm{CLIP}_{\mathrm{image}}(I_t,M_e)\|_2
  \cdot
  \|\mathrm{CLIP}_{\mathrm{text}}(P_t)\|_2
}
\right).
\tag{1}
$$

식 (2)는 후보와 원본의 차이에 비편집 영역 마스크를 원소별로 곱한 뒤, 제곱 노름에 음수를 붙인다. $\odot$는 원소별 곱이다. 마스크가 0인 위치는 이 항에 기여하지 않으며, 비편집 영역의 오차가 작을수록 점수가 높다.

$$
S_{ne}(I_t,I_o,M_{ne})=
\operatorname{normalize}\left(
-\|(I_t-I_o)\odot M_{ne}\|_2^2
\right).
\tag{2}
$$

논문은 식 (2)의 기준을 음의 평균제곱오차로 설명하고 수식에는 제곱 노름을 쓴다. 후보에 같은 마스크를 사용하고 원점수 범위가 양수라면, 제곱 오차를 같은 양의 상수로 나눠도 그 상수가 최소–최대 정규화에서 소거된다.

두 원점수는 편집 쌍의 전체 후보 집합에서 각각 최소–최대 정규화한다. 한 지표의 후보별 원점수가 $q_i$라면 정규화 값은 $(q_i-q_{\min})/(q_{\max}-q_{\min})$이다. 구현에서는 모든 후보의 원점수가 같아 분모가 0이 되는 경우를 처리해야 한다. 식 (3)은 이렇게 구한 두 점수를 평균하며, 탐색은 $S$가 가장 큰 후보의 역전 스텝을 선택한다.

$$
S = 0.5\,(S_e+S_{ne}).
\tag{3}
$$

![역전 잠재에서 후보를 생성하고 두 영역의 점수를 계산하는 탐색 절차](/assets/img/posts/object-aware-inversion-and-reassembly-for-image/figure2.jpg){: w="800" }
_그림 2. 왼쪽은 고양이를 호랑이로 바꾸는 후보의 생성 경로다. 오른쪽은 편집 영역과 비편집 영역의 점수를 계산해 후보를 고르는 과정이다._

그림 6에서 탐색은 등대를 이륙하는 로켓으로 바꾸는 데 25스텝, 푸른 하늘을 노을이 진 하늘로 바꾸는 데 41스텝, 바다를 초원으로 바꾸는 데 48스텝을 골랐다. 저자들은 이 사례들의 점수가 대체로 오르다가 내리는 양상을 관찰했다. 얕은 역전에서는 배경 변화가 작아 목표 정합성의 개선이 점수를 주로 끌어올렸고, 편집 목표가 반영된 뒤에는 배경 보존의 영향이 더 커졌다. 등대 사례에서는 35스텝 이후 배경이 크게 훼손됐다.

![등대, 하늘, 바다의 편집 후보와 스텝별 탐색 점수](/assets/img/posts/object-aware-inversion-and-reassembly-for-image/figure6.jpg){: w="800" }
_그림 6. 왼쪽 아래 그래프의 가로축은 역전 스텝, 세로축은 탐색 점수 $S$다. 오른쪽의 각 행은 한 편집 쌍에 해당한다._

부록 A.9에서 이미지 100장의 편집 쌍 200개를 조사한 결과, 배경이나 객체의 형태를 크게 바꿀 때 더 깊은 스텝이 선택되는 경향이 있었다. 편집 쌍의 점수는 해당 원본에서 생성한 후보로 계산하므로 스텝 선택에는 원본 이미지도 영향을 준다.

## 객체별 유도 프롬프트와 잠재 재조립

여러 편집을 요청하면 OIR은 $P_o$에서 편집 쌍 $k$의 원본 표현 $O_o^k$만 목표 표현 $O_t^k$로 바꿔 유도 프롬프트(guided prompt) $P_t^k$를 만든다. 그림 3에서 개를 고양이로 바꾸는 분기의 프롬프트에는 선물이 그대로 등장하고, 선물을 케이크로 바꾸는 분기의 프롬프트에는 개가 그대로 등장한다. 각 분기는 자기 프롬프트로 후보를 평가해 최적 스텝 $i_k^\ast$를 찾는다.

재조립 스텝 $i_r$은 객체별 잠재와 원본의 비편집 영역을 합치는 시점이다. 탐색에서는 완성된 후보 이미지를 평가하고, 재조립에서는 각 분기를 $i_k^\ast$에서 $i_r$까지 $i_k^\ast-i_r$회 디노이징한 중간 잠재를 사용한다. 이 연산에는 $i_k^\ast\ge i_r$가 필요하다. 같은 스텝에 맞춘 뒤 객체별 마스크로 각 잠재의 편집 영역을 취해 원본을 $i_r$까지 역전한 잠재에 붙인다.

```text
for each edit pair k:
    edited_latent[k] = denoise(
        source_latent[i_best[k]], from=i_best[k], to=i_r, prompt=guided_prompt[k]
    )

merged = splice_edit_regions(source_latent[i_r], edited_latent, masks)
re_noised = reinvert(merged, from=i_r, to=i_r + i_re)
result = denoise(re_noised, from=i_r + i_re, to=0, prompt=target_prompt)
```

접합 뒤에는 재역전(re-inversion)으로 노이즈를 다시 더하고, 모든 변경을 담은 전체 목표 프롬프트 $P_t$로 디노이징한다. 이 단계에서 모델은 접합 경계와 영역 사이의 관계를 함께 처리한다. 저자들은 재조립 스텝 $i_r$과 추가 역전 횟수 $i_{\mathrm{re}}$를 각각 전체 역전 스텝의 20%로 설정했다. 50스텝 설정에서는 스텝 10에서 합성해 스텝 20까지 재역전한 뒤 최종 디노이징을 시작한다.

![개와 선물을 별도 프롬프트로 편집한 뒤 같은 샘플링 스텝에서 합치는 절차](/assets/img/posts/object-aware-inversion-and-reassembly-for-image/figure3.jpg){: w="800" }
_그림 3. 개→고양이와 선물→케이크 분기의 시작점은 각각 24스텝과 30스텝이다. 두 분기는 스텝 10에서 원본의 비편집 영역과 합쳐진다._

## 이른 재조립과 재역전 생략에서 나타난 실패

재조립 스텝을 크게 잡은 절제 실험에서는 객체별 잠재가 디노이징 도중 더 일찍 합쳐졌다. 저자들은 그림 7(d)에서 원래 집이 있던 영역을 배경의 나무가 차지한 사례를 보고했다. 재역전을 생략한 그림 7(b)에서는 경계가 거칠고 노이즈가 남았다. 별도의 재조립 스텝과 재역전을 모두 생략한 그림 7(c)에서는 개념 불일치와 경계 문제가 함께 나타났다.

![재조립 시점과 재역전 유무에 따른 개념 불일치 및 경계 품질 비교](/assets/img/posts/object-aware-inversion-and-reassembly-for-image/figure7.jpg){: w="700" }
_그림 7. 재조립 시점과 재역전 유무를 바꾼 결과. 빨간 상자는 편집 문제가 나타난 영역이다._

재조립한 전체 잠재를 디노이징하면 편집 영역 바깥에도 변화가 생길 수 있다. 그림 4(a)에서는 잎을 풍선으로 바꾸면서 벽에 드리운 그림자도 함께 달라졌다.

## OIRBench에서 목표 정합성과 원본 유사도가 갈린 지점

OIRBench는 단일 객체 편집용 텍스트–이미지 쌍 208개와 다중 객체 편집용 100개로 구성된다. 다중 객체 데이터의 사진에는 편집 대상이 두 개씩 있다. 저자들은 인터넷에서 수집한 이미지를 $512\times512$ 픽셀로 조정하고, Diffusers의 Stable Diffusion v1.4 구현과 50스텝 DDIM 역전을 사용했다. OIR의 디노이징에는 원본 프롬프트를 부정 프롬프트(negative prompt)로 넣었다. 후보 탐색에는 CLIP Base, 결과의 정량 평가에는 CLIP Large를 사용했으며 실험 시드는 1이었다.

다중 객체 편집의 표 1에서 CLIP 점수는 목표 프롬프트와 결과의 정합성을 나타낸다. MS-SSIM(다중 스케일 구조 유사도)과 LPIPS(학습된 지각 거리)는 원본과 편집 결과의 유사도를 측정한다.

_표 1. 다중 객체 편집 정량 평가._

| 방법 | CLIP 점수 ↑ | MS-SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| OIR | 30.28 | 0.653 | 0.329 |
| Plug-and-Play | 28.45 | 0.658 | 0.359 |
| Stable Diffusion Inpainting | 26.87 | 0.575 | 0.398 |
| DiffEdit | 20.98 | 0.736 | 0.195 |
| Null-text Inversion | 28.02 | 0.651 | 0.357 |

OIR은 이 비교에서 CLIP 점수가 가장 높았고, DiffEdit은 MS-SSIM이 가장 높고 LPIPS가 가장 낮았다. 원본에 가까운 결과에는 배경을 잘 보존한 경우와 바꿔야 할 객체가 남은 경우가 함께 포함될 수 있다. 그림 4에서는 일부 비교 방법이 바꿔야 할 모니터나 물을 남겼다. 고양이를 호랑이로 바꾸고 밀짚모자에 색을 더하는 예에서는 호랑이의 색과 질감이 모자에 섞인 결과도 나타났다.

![동일한 편집 쌍을 OIR과 네 비교 방법으로 처리한 다중 객체 편집 결과](/assets/img/posts/object-aware-inversion-and-reassembly-for-image/figure4.jpg){: w="800" }
_그림 4. 각 열 위에 두 편집 쌍이 적혀 있다. (c)는 고양이와 밀짚모자, (f)는 모니터와 키보드, (h)는 월-E와 물을 편집한 사례다._

사용자 평가에는 다중 객체 이미지 15장과 참가자 58명이 포함됐다. 참가자는 무작위 순서로 제시된 다섯 결과에서 목표 프롬프트 반영과 원본 세부 보존을 함께 고려해 가장 적합한 결과를 골랐다. OIR 결과가 가장 많이 선택됐으며, 선호 비율은 논문 본문에 66.7%, 그림 5에 67.70%로 표기돼 있다.

![다섯 이미지 편집 방법의 사용자 선택 비율을 비교한 원형 차트](/assets/img/posts/object-aware-inversion-and-reassembly-for-image/figure5.jpg){: w="600" }
_그림 5. 사용자 평가에서 편집 방법별로 선택된 비율._

단일 객체 편집에서는 역전 스텝 탐색 자체를 평가했다. 표 3에서 탐색 방식의 CLIP 점수는 Plug-and-Play 및 Stable Diffusion Inpainting과 가까웠다. MS-SSIM은 DiffEdit이 가장 높았고 LPIPS는 Stable Diffusion Inpainting이 가장 낮았다.

_표 3. 단일 객체 편집에서 역전 스텝 탐색과 비교 방법의 정량 평가._

| 방법 | CLIP 점수 ↑ | MS-SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| 역전 스텝 탐색 | 27.49 | 0.719 | 0.215 |
| Plug-and-Play | 27.39 | 0.680 | 0.293 |
| Stable Diffusion Inpainting | 27.36 | 0.706 | 0.180 |
| DiffEdit | 21.23 | 0.726 | 0.200 |

부록의 표 4는 다중 객체 편집에서 Stable Diffusion Inpainting의 마스크 범위와 프롬프트 구성을 바꿔 비교했다. OIR은 이 표의 세 설정보다 CLIP 점수와 MS-SSIM이 높았고 LPIPS가 낮았다. 표 1과 표 4의 CLIP 보고값이 서로 다르므로 순위는 각 표의 비교군 안에서 해석한다.

_표 4. 다중 객체 편집에서 OIR과 Stable Diffusion Inpainting의 세 설정 비교._

| 방법 | CLIP 점수 ↑ | MS-SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| OIR | 34.98 | 0.653 | 0.329 |
| 방법 1 (전체 편집 영역 마스크와 전체 목표 프롬프트) | 32.97 | 0.516 | 0.420 |
| 방법 2 (객체별 마스크와 유도 프롬프트) | 32.02 | 0.581 | 0.386 |
| 방법 3 (객체별 마스크와 해당 객체의 목표 표현) | 32.16 | 0.575 | 0.398 |

## 후보 탐색의 실행 비용과 마스크 교체 범위

후보 하나의 디노이징은 순차적으로 진행되지만, 서로 다른 출발 스텝의 후보는 독립적으로 생성할 수 있다. 부록 A.4의 병렬화는 길이가 다른 디노이징 경로를 조합해 실행 길이를 맞춘다. 한 후보의 경로가 끝나면 다음 후보의 시작 잠재와 타임스텝으로 전환한다. 이렇게 길이를 맞춘 여러 경로 묶음을 동시에 실행할 수 있다. 편집 쌍별 탐색도 독립적이어서 여러 GPU에 나눌 수 있다.

표 2는 후보 생성 가속을 적용한 OIR과 비교 방법의 다중 객체 편집 비용을 GeForce RTX 3090에서 측정한 결과다. 시간은 이미지 한 장을 편집하는 데 걸린 시간의 평균이며, 모델 로딩이나 파일 읽기 같은 전후 처리 시간은 제외한다. 메모리는 실행 중 GPU 한 장의 최대 사용량이다.

_표 2. 다중 객체 편집의 이미지당 평균 시간과 GPU당 최대 메모리 사용량._

| 방법 | 이미지당 평균 시간 (초) | GPU 한 장의 최대 사용량 (GB) |
|---|---:|---:|
| OIR, GPU 2장 | 155 | 19.75 |
| OIR, GPU 1장 | 298 | 19.75 |
| Null-text Inversion | 173 | 22.06 |
| Plug-and-Play | 224 | 7.31 |
| Stable Diffusion Inpainting | 6 | 10.76 |
| DiffEdit | 15 | 13.51 |

GPU 한 장에서 객체별 탐색을 순차 실행한 OIR은 표의 비교 방법보다 오래 걸렸다. GPU 두 장에 객체별 탐색을 나누자 이미지당 평균 시간이 298초에서 155초로 줄어 Null-text Inversion과 Plug-and-Play보다 짧아졌다. 두 OIR 설정의 GPU 한 장당 최대 메모리 사용량은 같았다.

부록 A.7은 Grounded-SAM을 DiffEdit 방식의 어텐션 맵 마스크로 바꿔도 편집이 성립한 정성 사례를 제시한다. 부록 A.10에서는 Null-text Inversion과 Prompt-to-Prompt를 결합한 방법에 Grounded-SAM을 적용한 뒤에도 일부 예시에서 원본 배치 손실, 개념 불일치 또는 편집 누락이 남았다.

부록 A.8에서는 역전 스텝을 고정하고, 탐색 점수로 Null-text Inversion의 특징 주입 비율을 조절하는 `cross replace step`을 골랐다. 기본값 0.8에서는 나무집이 유리집으로 바뀌지 않았고, 탐색한 설정에서는 요청한 재질이 반영됐다. 저자들은 최적 스텝 탐색에 드는 추가 추론 시간을 한계로 들었으며, 영상 편집에서의 효과는 후속 검증 과제로 남겼다.
