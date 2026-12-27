---
title: "StyleDrop: Text-to-Image Generation in Any Style"
seo_title: "StyleDrop 논문 리뷰: 원하는 스타일로 이미지 생성하기"
date: 2026-11-29 21:20:09 +0900
permalink: /posts/styledrop-text-to-image-synthesis-of-any-style/
categories:
  - AI
  - Paper Review
tags: [paper-review, text-to-image, style-tuning, adapter-tuning, muse]
description: "StyleDrop은 기준 이미지의 시각적 특징을 Muse의 어댑터에 학습하고, 선별한 생성물로 재학습해 기준 이미지의 내용이 따라오는 현상을 줄인다. 로짓 유도와 어댑터 결합 방식, 텍스트 충실도와 스타일 충실도의 절충을 살펴본다."
related: [dreambooth, vqgan]
paper:
  authors: "Kihyuk Sohn, Nataniel Ruiz, Kimin Lee, Daniel Castro Chin, Irina Blok, Huiwen Chang, Jarred Barber, Lu Jiang, Glenn Entis, Yuanzhen Li, Yuan Hao, Irfan Essa, Michael Rubinstein, Dilip Krishnan"
  venue: "NeurIPS 2023"
  presentation: "Poster"
  institutions: ["Google Research"]
  url: "https://styledrop.github.io/"
---

## 기준 이미지의 스타일을 새로운 대상에 적용하기

텍스트로 수채화나 3D 렌더링을 요청할 수는 있어도 기준 이미지의 색 배합과 음영, 재질 표현까지 같은 말로 지정하기는 어렵다. StyleDrop은 기준 이미지에서 이런 시각적 특징을 Muse의 어댑터(adapter)에 학습하고, 프롬프트로 생성할 내용의 조건을 제공한다. 신경 스타일 전이(neural style transfer)는 콘텐츠 이미지의 공간 구조를 활용한다. StyleDrop에서 기준 이미지의 역할은 어댑터에 스타일 학습 신호를 제공하는 것이다.

논문의 첫 시연에서는 스타일마다 기준 이미지 한 장을 출발점으로 삼고, 같은 나무늘보 장면 프롬프트에 각 스타일 설명을 붙인다. 이렇게 생성한 18가지 결과에서 질감, 음영, 입체감처럼 스타일 이름만으로 지정하기 어려운 차이를 비교할 수 있다.

![같은 나무늘보 장면을 18가지 스타일로 생성한 결과와 각 기준 이미지](/assets/img/posts/styledrop-text-to-image-synthesis-of-any-style/figure1.jpg){: w="800" }
_그림 1. 각 삽입 이미지는 해당 스타일의 학습에 사용한 기준 예시다._

텍스추얼 인버전(Textual Inversion)은 생성 모델을 고정한 채 이미지를 가리키는 텍스트 표현을 학습한다. [DreamBooth](/posts/dreambooth/)는 소수의 이미지에서 특정 대상의 정체성을 학습하기 위해 생성 모델을 미세조정하며, 저랭크 적응(low-rank adaptation, LoRA) 같은 방법으로 학습 범위를 줄일 수도 있다. StyleDrop은 이 개인화 문제를 스타일에 적용한다. 기준 이미지가 수채화로 그린 고양이라면, 고양이를 그릴 때 사용한 색과 붓 표현을 다른 대상에도 적용하는 것이 목표다.

## Muse의 시각 토큰 손실로 어댑터 학습하기

Muse는 [VQGAN](/posts/vqgan/) 인코더 $E$로 이미지 $x$를 이산 시각 토큰(discrete visual token) 시퀀스 $E(x)$로 바꾼다. T5-XXL 텍스트 인코더 $T$는 프롬프트 $t$를 임베딩 $T(t)$로 바꾼다. 트랜스포머 $G$는 현재 시각 토큰과 텍스트 임베딩을 받아 각 토큰 위치의 후보별 로짓(logit)을 계산한다. 생성 시 샘플러 $S$는 이 로짓으로 토큰을 갱신하는 반복 디코딩(iterative decoding)을 수행하고, VQGAN 디코더 $D$는 완성된 토큰 시퀀스를 픽셀로 변환한다. 기본 생성 모듈의 해상도는 $256\times256$이며, Muse에는 이를 $512\times512$ 또는 $1024\times1024$로 높이는 초해상도 모듈이 있다.

사전학습에서 $(x,t)$는 이미지·텍스트 데이터 $\mathcal D$에서, 토큰 마스크 $\mathbf m$은 마스크 분포 $\mathcal M$에서 뽑는다. 마스킹 연산 $M$은 이미지 토큰에 $\mathbf m$을 적용하며, 가중 교차 엔트로피(weighted cross-entropy) $\mathrm{CE}_{\mathbf m}$는 트랜스포머의 예측을 원래 이미지 토큰과 비교한다.

$$
L=\mathbb E_{(x,t)\sim\mathcal D,\,\mathbf m\sim\mathcal M}
\left[
\mathrm{CE}_{\mathbf m}
\left(G(M(E(x),\mathbf m),T(t)),E(x)\right)
\right].
\tag{2}
$$

StyleDrop은 기준 이미지와 텍스트를 짝지은 데이터 $\mathcal D_{\mathrm{tr}}$와 어댑터가 달린 트랜스포머 $\widehat G$를 사용한다. $E$, $D$, $T$와 기존 $G$의 가중치를 고정한 상태에서 새 어댑터의 파라미터 $\boldsymbol\theta$를 최적화한다. 이때 스타일 학습 신호는 기준 이미지의 시각 토큰을 예측하는 손실에서 들어온다.

$$
\begin{aligned}
\boldsymbol\theta &= \underset{\boldsymbol\theta\in\Theta}{\arg\min}\,L_{\boldsymbol\theta},\\
L_{\boldsymbol\theta}
&=\mathbb E_{(x,t)\sim\mathcal D_{\mathrm{tr}},\,\mathbf m\sim\mathcal M}
\left[
\mathrm{CE}_{\mathbf m}
\left(\widehat G(M(E(x),\mathbf m),T(t),\boldsymbol\theta),E(x)\right)
\right].
\end{aligned}
\tag{3}
$$

학습 프롬프트에는 각 이미지에 해당하는 대상과 스타일 설명을 함께 적는다. 이미지마다 대상을 구체적으로 적으면 어떤 내용이 각 이미지에 해당하는지 텍스트 조건으로 전달할 수 있다. 이후 생성에서는 스타일 설명을 유지하면서 대상을 바꿀 수 있다.

| 기준 이미지 | 학습 프롬프트 |
|---|---|
| 수채화로 그린 고양이 | `A cat in watercolor painting style` |

_표 1. 대상과 스타일을 함께 적은 학습 프롬프트 예시다._

Muse의 각 트랜스포머 층에는 교차 어텐션(cross-attention) 뒤와 다층 퍼셉트론(MLP) 뒤에 어댑터가 하나씩 붙는다. 부록 그림 S1의 잔차 연산을 계산 순서로 풀어쓰면 다음과 같다. `B`는 배치 크기, `S`는 토큰 위치 수, `D`는 임베딩 폭, `H`는 중간 투영 폭이다.

```python
# 의사코드
# embedding: [B, S, D], down_weight: [D, H], up_weight: [H, D]
projected = embedding @ down_weight      # [B, S, H]
projected = gelu(projected)
residual = projected @ up_weight        # [B, S, D]
output = embedding + residual            # [B, S, D]
```

논문은 다운 투영 가중치에 표준편차 설정값이 0.02인 절단 정규분포를 사용하고, 업 투영 가중치는 0으로 초기화한다. 따라서 초기에는 잔차가 0이어서 어댑터 출력이 입력과 같다. 층간 공유를 켜면 다운·업 투영마다 공통 행렬을 두고, 각 층에서 별도의 보정 벡터를 행렬의 모든 행에 더한다. 공통 행렬을 한 번만 저장하면서 층마다 다른 가중치를 만들 수 있다.

논문이 보고한 학습 가능 파라미터는 전체 모델의 1% 미만이다. 부록 표 S3의 R1과 R2는 기본 생성 모듈의 첫 번째와 두 번째 학습 라운드다. 세 설정 모두 배치 크기 8에서 Adam으로 어댑터를 1,000스텝 학습했다.

| 설정 | 기본 생성 R1 | 기본 생성 R2 | 초해상도 |
|---|---:|---:|---:|
| 중간 투영 폭 $H$ | 4 | 32 | 32 |
| 층간 가중치 공유 | 사용 | 미사용 | 미사용 |
| 어댑터 파라미터 수 | 23만 | 1,260만 | 630만 |
| 학습률 | 0.00003 | 0.00003 | 0.0001 |
| 디코딩 스텝 수 | 36 | 36 | 12 |
| 스타일 적응 강도 $\lambda_{\mathrm A}$ | 0.0–2.0 | 2.0 | 1.0 |
| 텍스트 조건 강도 $\lambda_{\mathrm B}$ | 5.0 | 5.0 | 0.0 |

_표 S3. 기본 생성 라운드와 초해상도 모듈의 주요 설정이다._

R2에서 어댑터 파라미터가 늘어난 것은 중간 투영 폭을 넓히고 층간 공유를 끈 구성과 관련된다. 저자들은 기본 생성 모듈의 학습률을 0.00003보다 높였을 때 기준 이미지의 내용에 과적합하는 경우를 관찰했다. 더 낮은 학습률에서는 수렴이 느려져 학습 스텝을 늘리는 방안을 제시했다.

## 디코딩에서 스타일과 텍스트의 유도 강도 조절하기

디코딩 스텝 $k$에서 $v_k$는 현재 시각 토큰 시퀀스다. Muse는 양의 프롬프트 $t$에 대한 로짓을 기준으로, 양의 조건과 음의 프롬프트 $n$에 대한 조건의 로짓 차에 유도 계수 $\lambda$를 곱해 더한다. 샘플러 $S$는 스텝마다 이 로짓으로 다음 시퀀스 $v_{k+1}$을 갱신하며, 디코더 $D$는 완성된 시퀀스를 이미지 $I$로 바꾼다.

$$
\begin{aligned}
I &= D(S(G,T(t))),\\
l_k &= G(v_k,T(t)) + \lambda\bigl(G(v_k,T(t))-G(v_k,T(n))\bigr).
\end{aligned}
\tag{1}
$$

StyleDrop의 식 (4)는 어댑터를 적용한 로짓을 기준으로 삼고, 스타일 적응과 텍스트 조건에 각각 다른 로짓 차와 계수를 사용한다.

$$
\begin{aligned}
l_k={}&\widehat G(v_k,T(t),\boldsymbol\theta)\\
&+\lambda_{\mathrm A}\bigl(\widehat G(v_k,T(t),\boldsymbol\theta)-G(v_k,T(t))\bigr)\\
&+\lambda_{\mathrm B}\bigl(G(v_k,T(t))-G(v_k,T(n))\bigr).
\end{aligned}
\tag{4}
$$

$\lambda_{\mathrm A}$는 텍스트를 고정했을 때 어댑터 적용 전후의 로짓 차에 곱한다. 이 값을 0으로 놓아도 첫 항에 어댑터가 적용된다. $\lambda_{\mathrm B}$는 동결된 기본 모델에서 양의 프롬프트와 음의 프롬프트가 만드는 로짓 차에 곱한다. 같은 토큰 위치와 후보에 대응하는 로짓을 합친 뒤 그 결과를 샘플러에 넘긴다.

부록의 분류기 없는 유도(classifier-free guidance, CFG) 실험에서는 기준 이미지 한 장으로 학습한 R1이 두 계수에 민감했다. $\lambda_{\mathrm B}=5.0$에서 $\lambda_{\mathrm A}$를 키우자 스타일이 기준 이미지에 가까워졌다. $\lambda_{\mathrm A}=5.0$에 이르자 기준 이미지의 내용까지 반복돼 프롬프트를 따르기 어려워졌다. $\lambda_{\mathrm A}=2.0$을 고정한 실험에서는 $\lambda_{\mathrm B}=0$일 때 기준 이미지의 내용이 따라왔고, 값이 매우 커지면 Muse의 프롬프트가 유도하는 일반적인 스타일이 강해졌다. 사람 피드백으로 재학습한 모델은 같은 계수 변화에 덜 민감했고 내용과 스타일을 더 안정적으로 분리했다.

## 내용 누출을 줄이는 생성물 선별과 재학습

한 장으로 학습한 R1은 목표 스타일을 재현하면서 기준 이미지 속 배경까지 되풀이할 수 있다. 논문의 그림 3에서는 치와와나 사원을 요청한 생성물에 기준 이미지와 비슷한 집이 나타났다. 같은 어댑터가 생성한 고양이와 접시 위 사과에는 스타일을 살리면서 요청한 대상을 표현한 사례도 있었다. 반복 학습(iterative training, IT)은 이렇게 선별한 이미지와 생성에 사용한 프롬프트를 새 학습 쌍으로 모으고, 식 (3)으로 새 어댑터를 학습한다.

피드백 비교 실험에서는 R1에 프롬프트 30개를 입력하고 프롬프트마다 64장씩, 총 1,920장의 후보를 생성했다. CLIP 피드백(CLIP feedback, CF)은 프롬프트마다 이미지와 텍스트의 CLIP 임베딩 사이 코사인 유사도가 가장 높은 결과를 한 장씩 골랐다. 무작위 조건도 프롬프트마다 한 장씩 골라 두 조건 모두 30장의 학습 이미지를 사용했다. 사람 피드백(human feedback, HF)은 같은 후보 풀에서 10장을 골랐다. 논문이 보고한 스타일당 약 3분은 이 선별에 걸린 시간이다. 별도 표기가 없을 때 논문의 StyleDrop은 사람이 고른 합성 이미지 최대 10장으로 학습한 R2를 가리킨다.

그림 8의 3D 렌더링 사례에서는 R1이 바나나와 병에 인물의 특징을 섞었고, 무작위 선별로 재학습한 뒤에도 팔다리가 달린 바나나가 남았다. CF와 HF로 재학습한 결과에서는 바나나와 병 모두에 인물의 팔다리가 나타나지 않아 내용 누출이 줄었다. 이 사례에서 무작위 조건의 CLIP Style 점수는 0.567로 R1의 0.560보다 높았다. 기준 이미지와의 시각적 유사도가 높아지는 데에는 스타일과 함께 따라온 내용도 영향을 줄 수 있다. 사람은 CLIP이 놓치기 쉬운 스타일 속성을 선별에 반영할 수 있으며, 선별자의 선호에 따라 다음 라운드가 학습하는 스타일도 달라질 수 있다.

![R1과 무작위·CLIP·사람 피드백으로 재학습한 3D 렌더링 결과](/assets/img/posts/styledrop-text-to-image-synthesis-of-any-style/figure8.png){: w="800" }
_그림 8. 바나나와 병의 형태에 기준 이미지의 인물 특징이 남는지 비교한 사례다._

## 여섯 스타일에서 엇갈린 프롬프트 충실도와 스타일 충실도

정량 평가는 녹아내리는 금색 3D 렌더링, 3D 렌더링, 유화, 수채화, 나무 조각, 평면 카툰 일러스트레이션의 여섯 스타일을 대상으로 했다. Parti 프롬프트에서 기본적인 내용 구성을 담은 문장 190개를 골랐으며, 추상·예술·사람·세계 지식 같은 일부 범주는 제외했다. CLIP 평가의 생성 구성은 프롬프트당 8장씩 1,520장이다. **Text**는 생성 이미지와 프롬프트의 CLIP 임베딩 사이 코사인 유사도, **Style**은 생성 이미지와 스타일 기준 이미지의 CLIP 임베딩 사이 코사인 유사도다.

| 모델 | CLIP Text ↑ | CLIP Style ↑ |
|---|---:|---:|
| Imagen, 텍스트 프롬프트 | 0.337 ± 0.001 | 0.569 ± 0.002 |
| DreamBooth on Imagen | 0.335 ± 0.001 | 0.644 ± 0.002 |
| Muse, 텍스트 프롬프트 | 0.323 ± 0.001 | 0.556 ± 0.001 |
| StyleDrop on Muse, R1 | 0.313 ± 0.001 | 0.705 ± 0.002 |
| StyleDrop on Muse, HF | 0.322 ± 0.001 | 0.694 ± 0.001 |
| StyleDrop on Muse, CF | 0.329 ± 0.001 | 0.673 ± 0.001 |
| StyleDrop on Muse, 무작위 | 0.316 ± 0.001 | 0.678 ± 0.001 |

_표 2 하단. 값은 평균 ± 표준오차다._

HF의 Text는 텍스트 프롬프트만 사용한 Muse에 가까웠고, Style은 Muse보다 높았다. 반복 학습 세 조건 중에서는 CF의 Text가, HF의 Style이 가장 높았다. 저자들은 Style 점수가 가장 높은 R1에서 가벼운 모드 붕괴(mode collapse)를 관찰했다. 기준 이미지와 동일한 임베딩을 내는 결과만 반복해도 Style이 1에 도달할 수 있으므로, 이 지표는 텍스트 충실도와 함께 읽어야 한다. R1과 R2의 차이에는 학습 데이터와 어댑터의 투영 폭, 층간 공유 설정이 함께 반영돼 있다.

사람 평가에서는 기준 이미지와 프롬프트를 보여주고, 두 생성 결과 중 스타일과 텍스트에 각각 더 잘 맞는 쪽을 물었다. 모델 쌍마다 스타일당 50개 질의를 사용했고, 각 질의에 평가자 5명이 독립적으로 답했다. 개별 평가자는 두 이미지가 동등하거나 판단하기 어렵다고 응답할 수 있었다. 표 2는 질의별 다수결을 집계했으며, 두 모델의 득표수가 같을 때 그 질의를 동률로 처리했다.

| 비교 | 평가 항목 | 왼쪽 모델 선호 | 동률 | 오른쪽 모델 선호 |
|---|---|---:|---:|---:|
| R1 / DreamBooth on Imagen | Text | 31.7% | 45.0% | 23.3% |
| R1 / DreamBooth on Imagen | Style | 86.0% | 4.3% | 9.7% |
| R1 / HF | Text | 20.7% | 56.0% | 23.3% |
| R1 / HF | Style | 62.3% | 7.4% | 30.3% |
| HF / CF | Text | 19.4% | 58.2% | 22.4% |
| HF / CF | Style | 60.9% | 8.4% | 30.8% |

_표 2 상단. 왼쪽·오른쪽은 비교 열에 적힌 모델 순서를 따른다._

스타일 비교에서는 R1이 DreamBooth on Imagen보다 더 많은 질의에서 선택됐고, HF와 CF 사이에서는 HF가 더 자주 선택됐다. CF의 평균 CLIP Text 점수는 HF보다 높았다. 사람의 텍스트 충실도 평가에서는 두 조건을 비교한 질의의 과반이 동률이었다. 별도의 부록 실험에서 선별자 5명이 여섯 스타일에 대해 각각 HF를 수행했을 때 Style은 평균 0.687에 표준편차 0.011, Text는 평균 0.325에 표준편차 0.003이었다.

정성 비교에는 Stable Diffusion의 LoRA DreamBooth와 텍스추얼 인버전도 포함됐다. 논문은 스타일 설명을 사용하는 조건에서 Imagen의 DreamBooth를 탐색을 거쳐 300스텝, Stable Diffusion의 LoRA DreamBooth를 400스텝 학습했다. 그림 4에서 StyleDrop은 HF로 재학습한 모델을 사용했고 비교 기준선에는 반복 학습을 적용하지 않았다. 저자들은 이 설정에서 StyleDrop이 금색 렌더링의 녹아내리는 표현처럼 기준 이미지의 세부 특징을 더 일관되게 반영했다고 보고했다.

![같은 대상 프롬프트에 대한 StyleDrop, Imagen DreamBooth, Stable Diffusion 기반 방법의 스타일 비교](/assets/img/posts/styledrop-text-to-image-synthesis-of-any-style/figure4.jpg){: w="800" }
_그림 4. 맨 위 행에서는 금색 표면이 녹아내리는 표현을 비교할 수 있다._

## 녹아내리는 스타일을 학습하고 생성 단계에서 조절하기

Muse와 Imagen은 같은 이미지·텍스트 쌍과 T5-XXL 인코더를 사용했다. 스타일 미세조정 비교에서 Imagen의 DreamBooth는 한 장으로 학습했을 때 스타일 설명을 사용한 일부 출력에서 녹아내리는 표현을 재현했다. Muse의 StyleDrop에서 생성하고 사람이 고른 이미지 10장으로 학습하자 설명형 프롬프트 조건의 녹아내림과 금색 표현이 더 일관됐다. 희귀 토큰 조건에서는 뚜렷한 개선이 관찰되지 않았다. 한 장 조건과 10장 조건은 이미지의 수와 출처가 함께 달라진다.

![Imagen에서 희귀 토큰과 스타일 설명, 기준 이미지 한 장과 합성 이미지 열 장을 비교한 결과](/assets/img/posts/styledrop-text-to-image-synthesis-of-any-style/figure6.jpg){: w="800" }
_그림 6. Imagen에서 녹아내림과 금색 표현이 함께 개선된 조건은 설명형 프롬프트와 사람 선별 합성 이미지 10장을 사용했다._

그림 7의 Muse 정성 비교에서는 각 조건의 어댑터를 StyleDrop이 생성한 합성 이미지 10장으로 학습했다. 저자들은 희귀 토큰과 설명형 프롬프트를 사용한 모델이 목표 스타일을 비슷하게 재현했다고 보고했다. 한 장으로 학습한 별도의 부록 비교에서는 설명형 프롬프트가 희귀 토큰보다 CLIP Text에서 0.313 대 0.308, Style에서 0.705 대 0.654로 높았다.

설명형 프롬프트의 개별 표현은 생성 시 편집할 수 있다. `melting golden 3d rendering`으로 학습한 뒤 양의 조건을 `golden 3d rendering`으로 바꾸고 `melting`을 음의 조건으로 주면, 금색 3D 표현을 유지하면서 녹아내리는 효과를 줄일 수 있었다. 스타일 전체를 희귀 토큰 하나로 가리킨 경우에는 같은 속성을 덜어내기 어려웠다.

![Muse에서 희귀 토큰 또는 설명형 프롬프트로 학습한 뒤 녹아내리는 효과를 편집한 결과](/assets/img/posts/styledrop-text-to-image-synthesis-of-any-style/figure7.png){: w="800" }
_그림 7. 오른쪽은 학습 때 기술한 녹아내림 속성을 생성 시 음의 조건으로 옮긴 결과다._

스타일 설명에 적기 어려운 차이는 기준 이미지와 피드백으로 전달할 수 있다. 그림 9에서는 같은 디자이너가 만든 네 가지 기준 이미지에 모두 `minimal flat illustration style`을 사용하고, 사람 피드백으로 두 라운드를 더 학습했다. 저자들은 생성 결과에서 색 면의 오프셋, 그라데이션, 뾰족한 모서리 같은 차이가 각 기준 이미지에 맞게 나타났다고 보고했다.

![같은 스타일 설명으로 색 면 오프셋, 그라데이션, 뾰족한 모서리를 재현한 일러스트레이션](/assets/img/posts/styledrop-text-to-image-synthesis-of-any-style/figure9.jpg){: w="800" }
_그림 9. 네 기준 이미지에 같은 스타일 문구를 적용한 세부 표현 비교다._

## 대상과 스타일을 각각 학습하고 스텝마다 로짓 합치기

특정 찻주전자와 특정 수채화 스타일을 함께 재현하는 실험에서는 대상 어댑터 $\boldsymbol\theta_{\mathrm c}$와 스타일 어댑터 $\boldsymbol\theta_{\mathrm s}$를 독립적으로 학습한다. 대상 어댑터에는 대상당 5~6장의 이미지를 사용했고, 스타일 어댑터는 앞선 실험의 것을 재사용했다. 식 (5)의 스타일 분기에는 스타일 설명이 포함된 전체 프롬프트 $t$를, 식 (6)의 대상 분기에는 스타일 설명을 뺀 프롬프트 $c$를 넣는다. 예를 들어 $t$는 `A teapot in watercolor painting style`, $c$는 `A teapot`이다.

식 (4)의 우변을 프롬프트 $q$와 어댑터 $\boldsymbol\theta$에 대한 함수 $F_k(q,\boldsymbol\theta)$로 쓰면 두 분기의 계산과 결합을 아래처럼 나타낼 수 있다. 두 분기는 같은 현재 시각 토큰 $v_k$를 사용하며, 샘플러는 결합한 로짓에서 다음 토큰을 갱신한다.

$$
\begin{aligned}
l_k^{s} &= F_k(t,\boldsymbol\theta_{\mathrm s}),\\
l_k^{c} &= F_k(c,\boldsymbol\theta_{\mathrm c}),\\
l_k &= (1-\gamma)l_k^{s}+\gamma l_k^{c}.
\end{aligned}
$$

$\gamma=0$에서는 스타일 분기만, $\gamma=1$에서는 대상 분기만 사용한다. 식 (5)와 (6)을 이 가중합에 대입하면 두 분기에 공통으로 들어 있는 $-\lambda_{\mathrm B}G(v_k,T(n))$은 $(1-\gamma)+\gamma=1$의 가중치를 받는다. 따라서 동일한 $v_k$와 음의 프롬프트 $n$을 쓰는 한 스텝 안에서 음의 조건 로짓을 재사용할 수 있다.

논문은 $\gamma$를 0.5~0.7 범위에서 골라 찻주전자, 꽃병, 개의 특징을 수채화나 3D 렌더링 스타일과 결합했다. 대상 어댑터만 쓴 결과는 기준 스타일의 세부 표현을 놓쳤고, 스타일 어댑터만 쓴 결과는 기준 대상의 정체성을 놓쳤다. 두 어댑터를 결합한 결과에서는 별도로 학습한 대상과 스타일의 특징이 함께 나타났다.

![대상 어댑터, 스타일 어댑터, 두 어댑터 결합으로 생성한 찻주전자·꽃병·개 비교](/assets/img/posts/styledrop-text-to-image-synthesis-of-any-style/figure5.jpg){: w="800" }
_그림 5. 결합 조건의 삽입 이미지는 파란색이 스타일, 빨간색이 대상의 기준 이미지다._

## Muse의 소량 스타일 학습이 검증된 범위

한 장에서 출발해 반복 학습을 적용할 경우 전체 작업량에는 후보 생성과 선별, 새 어댑터 학습이 포함된다. 여섯 스타일의 평가에서 반복 학습 세 조건은 모두 R1보다 CLIP Text가 높고 CLIP Style이 낮았다. 프롬프트 충실도와 기준 스타일의 세부 표현을 함께 중시한다면 재학습 후보를 고를 때 두 요소를 함께 살펴야 한다.

저자들은 색·구도·음영 같은 형식적 속성부터 매체, 시대, 미술 사조까지 포괄하는 체계적인 검증을 후속 과제로 남겼다. 생성형 비전 트랜스포머와 확산 모델의 비교도 논문에서 평가한 모델과 소량의 스타일 학습 조건에 한정된다. 저자들은 적은 수의 기준 이미지로 스타일을 재현하는 기술이 작가의 동의 없는 스타일 복제에도 쓰일 수 있다고 지적한다. [StyleDrop 프로젝트 페이지](https://styledrop.github.io/)
