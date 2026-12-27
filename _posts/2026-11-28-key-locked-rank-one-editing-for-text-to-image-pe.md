---
title: "Key-Locked Rank One Editing for Text-to-Image Personalization"
seo_title: "Perfusion 논문 리뷰: 키를 고정한 랭크 1 편집으로 이미지 개인화"
date: 2026-11-28 17:23:43 +0900
permalink: /posts/key-locked-rank-one-editing-for-text-to-image-pe/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, personalization, cross-attention, model-editing]
description: "Perfusion은 교차 어텐션의 키 목표를 상위 범주에 고정하고 개체별 값 목표를 학습한다. 게이트가 있는 랭크 1 편집으로 개체 재현과 프롬프트 반영 사이의 균형을 추론 시점에 조절한다."
related: [ldm, dreambooth]
paper:
  authors: "Yoad Tewel, Rinon Gal, Gal Chechik, and Yuval Atzmon"
  venue: "SIGGRAPH 2023"
  institutions: ["NVIDIA", "Tel Aviv University", "Bar-Ilan University"]
  arxiv: "https://arxiv.org/abs/2305.01644v2"
---

## 개체 토큰이 장면 전체의 어텐션을 차지할 때

소수의 사진으로 특정 인형을 학습시키면 원래 모습은 잘 재현하면서도 새 옷을 입히거나 자세를 바꾸라는 지시에는 둔감해질 수 있다. Perfusion은 텍스트-이미지 확산 모델의 교차 어텐션(cross-attention)에서 키(Key)의 목표 출력을 상위 범주에 고정하고, 값(Value)의 목표 출력에 개체 고유의 특징을 학습한다. 추론 시 입력 인코딩마다 개체 편집의 강도를 조절할 수 있으며, 따로 학습한 개체를 한 장면에 합성하는 데도 이 편집을 사용한다.

[Textual Inversion](/posts/image-is-worth-one-word-personalizing-text-to-im/)은 단어 임베딩을 최적화하고, [DreamBooth](/posts/dreambooth/)는 디노이저의 U-Net 전체를 미세 조정한다. [Custom Diffusion](/posts/multi-concept-customization-of-text-to-image-dif/)은 단어 임베딩과 교차 어텐션의 키·값 투영을 학습하고 별도의 최적화로 여러 개념을 결합한다. Perfusion의 출발점은 Textual Inversion에서 관찰한 어텐션 과적합이다. 개가 스노보드 위에 서거나 가로등 아래 빗속에 앉는 예에서 개인화 토큰 `dog*`의 어텐션이 개의 영역을 넘어 장면 전체에 퍼졌다. 저자들은 이런 분포 때문에 프롬프트의 나머지 단어가 이미지에 반영되기 어려워진다고 설명한다.

![개인화된 개 토큰에 대한 Perfusion과 Textual Inversion의 어텐션 비교](/assets/img/posts/key-locked-rank-one-editing-for-text-to-image-pe/fig2.jpg){: w="700" }
_그림 2. 위는 가로등 아래 빗속의 개, 아래는 스노보드 위의 개를 요청한 결과다. 각 생성 이미지 옆에 `dog*`의 어텐션 맵이 표시되어 있다._

길이 $M$인 프롬프트에서 위치 $m$의 텍스트 인코딩을 $e_m\in\mathbb R^{d_e}$라 하자. 키 투영은 $K_m=W_Ke_m\in\mathbb R^{d_k}$를, 값 투영은 $V_m=W_Ve_m$을 만든다. 이미지의 공간 위치 $s$에서 나온 질의(Query) $q_s$와 키의 내적 $q_s^\top K_m/\sqrt{d_k}$가 어텐션 가중치 $A_{s,m}$ 계산에 들어간다. 논문의 $A\cdot V$를 한 위치에서 풀어 쓰면, 위치 $s$에 전달되는 특징은 $\sum_{m=1}^{M} A_{s,m}V_m$이다. 키는 어느 위치가 어떤 단어에 반응하는지에 관여하고, 값은 그 위치로 전달할 특징을 담는다.

Perfusion의 키 잠금(key locking)은 각 교차 어텐션 층에서 개인화 개체의 키 목표를 상위 범주에 맞춘다. 곰인형 `Hugsy*`를 학습한다면 `A photo of a teddy`를 인코딩해 `teddy` 위치의 출력 $e_{\mathrm{superclass}}$를 얻는다. 층 $\ell$의 사전학습 키 투영을 적용한 $o_*^{K:\ell}=W_K^\ell e_{\mathrm{superclass}}$를 키 목표로 고정하고, 같은 층의 값 목표 $o_*^{V:\ell}$는 단어 임베딩과 함께 학습한다. 값 목표가 U-Net의 여러 해상도에 걸쳐 있으므로 각 층에서 개체 특징을 전달할 수 있다. 어텐션 맵은 이미지 특징에서 나온 질의에도 의존하므로 같은 키 목표를 쓰더라도 장면에 따라 달라질 수 있다.

![U-Net의 교차 어텐션에서 상위 범주 키를 고정하고 개체별 값을 학습하는 구조](/assets/img/posts/key-locked-rank-one-editing-for-text-to-image-pe/fig3.png){: w="800" }
_그림 3. 왼쪽은 U-Net으로 들어가는 텍스트 인코딩의 경로다. 오른쪽은 `Hugsy*`의 키 목표를 `teddy`에 맞추고 값 목표를 개체별로 학습하는 편집을 보여 준다._

## 랭크 1 편집은 개체 방향의 출력을 바꾼다

텍스트 인코더를 거친 뒤에는 `Hugsy*`의 정보가 해당 토큰뿐 아니라 문맥을 공유하는 다른 토큰의 인코딩에도 들어갈 수 있다. Perfusion은 여러 위치에 걸쳐 나타나는 개체 방향을 다루기 위해 언어 모델의 사실 연관을 수정하는 랭크 1 모델 편집(Rank-One Model Editing, ROME)을 활용한다.

한 층의 사전학습 투영을 $W$라 하자. 목표 입력 $i_*$는 개인화 개체의 대표 인코딩이고, 목표 출력 $o_*$는 그 방향에 배정할 키 또는 값이다. $C$는 LAION 이미지 캡션 10만 개 표본에서 입력의 비중심 공분산을 추정해 미리 계산한 행렬이다. 논문은 $C$와 $C^{-1}$을 대칭 양의 정부호 행렬로 둔다. 이때 입력 벡터 $a$와 $b$의 내적과 개체 방향의 투영 계수는 다음과 같다.

$$
\operatorname{sim}(a,b)=a^\top(C^{-1})^\top b,\qquad
r_m=\frac{\operatorname{sim}(i_*,e_m)}{\operatorname{sim}(i_*,i_*)}.
$$

$i_*\ne 0$이면 분모는 양수다. $r_m$은 $C^{-1}$이 정의하는 내적에서 $e_m$을 $i_*$ 방향으로 투영한 계수이며, $e_m=i_*$일 때는 1이다.

ROME은 목표 입력에서 기존 출력 $Wi_*$를 $o_*$로 바꾸도록 제약한 최소제곱 문제의 해를 쓴다. 식 (1)의 갱신은 출력 방향을 담은 열벡터 $\Lambda$와 입력 방향을 판별하는 행벡터 $(C^{-1}i_*)^\top$의 외적이므로 갱신 행렬의 랭크는 최대 1이다.

$$
\widehat W=W+\Lambda(C^{-1}i_*)^\top,\qquad
\Lambda=\frac{o_*-Wi_*}{\operatorname{sim}(i_*,i_*)}.
$$

식 (1)을 $e_m$에 적용하고 $r_m$을 대입하면 본문의 식 (2)와 부록 A의 식 (5)를 다음과 같이 쓸 수 있다.

$$
\begin{aligned}
\widehat W e_m
&=We_m+(o_*-Wi_*)r_m \\
&=W\underbrace{(e_m-r_m i_*)}_{e_m^\perp}+r_m o_*.
\end{aligned}
$$

잔차 $e_m^\perp$와 $i_*$의 내적은 $\operatorname{sim}(i_*,e_m)-r_m\operatorname{sim}(i_*,i_*)=0$이다. 첫 항은 직교 잔차를 기존 투영으로 보내고, 두 번째 항은 개체 방향의 투영 계수만큼 목표 출력을 더한다. $e_m=i_*$를 대입하면 잔차가 사라져 출력은 $o_*$가 된다. 프롬프트의 다른 위치에도 $r_m\ne 0$인 인코딩이 있으면 그 위치의 출력도 달라진다.

기존 ROME의 절차에서는 단일 토큰 위치에서 목표 출력을 최적화한 뒤 행렬을 갱신한다. 갱신된 행렬이 여러 위치에 작용하므로 학습 중에 본 출력과 최종 추론에 쓰는 출력이 달라질 수 있다. 부록 그림 A.1은 이 절차로 학습한 고양이가 학습 중에는 재현됐지만 최종 추론에서는 이미지가 훼손된 사례를 보여 준다. Perfusion은 학습 단계부터 편집된 순전파를 프롬프트 전체에 적용해 주변 토큰의 투영 변화까지 목표 출력의 최적화에 반영한다.

## 시그모이드가 개체 방향의 출력을 조절한다

Perfusion은 식 (2)의 목표 출력 계수에 시그모이드 $\sigma$를 적용한다. 식 (3)에서 바이어스 $\beta$는 게이트가 $1/2$이 되는 $r_m$의 위치이고, 양의 온도 $\tau$는 그 주변의 전환 폭을 정한다.

$$
h=We_m^\perp+o_*\sigma\!\left(\frac{r_m-\beta}{\tau}\right).
$$

같은 $r_m$에서는 $\beta$가 높을수록 목표 출력의 기여가 작고, $\tau$가 낮을수록 문턱 주변의 전환이 가팔라진다. 유한한 $\beta$와 양의 $\tau$에서 $r_m=0$이어도 게이트는 양수다. 이 게이트는 관련도가 낮은 인코딩에 들어가는 개체 특징을 연속적으로 줄인다. 키 경로에서 고정하는 것은 목표 벡터 $o_*$이며, 각 토큰 위치의 실제 출력에는 잔차와 게이트가 함께 반영된다.

알고리즘 1의 순전파를 식 (3)에 따라 토큰 위치별로 풀어 쓸 수 있다. 학습 중에는 개체 토큰 위치의 인코딩을 뽑아 목표 입력을 지수 이동 평균(exponential moving average)으로 갱신한다. 추론에서는 학습한 목표 입력을 사용한다. `o_star`는 해당 층의 키 또는 값 목표 벡터다.

```text
if training:
    i_star ← 0.99 * i_star + 0.01 * encodings[concept_index]

direction ← C_inverse · i_star
energy ← dot(direction, i_star)

for each position m and encoding e_m:
    r ← dot(direction, e_m) / energy
    residual ← e_m - r * i_star
    output[m] ← W · residual + sigmoid((r - beta) / tau) * o_star
```

학습에서는 상위 범주 단어로 개체의 단어 임베딩을 초기화하고 U-Net의 모든 교차 어텐션 층에 편집을 적용한다. 개체와 배경의 우연한 상관관계를 줄이기 위해 제로샷 분할(zero-shot segmentation) 모델이 낸 소프트 마스크를 최댓값으로 정규화한 뒤 조건부 확산 손실의 가중치로 쓴다. 값 목표 출력의 학습률은 0.03, 단어 임베딩의 학습률은 0.006이다. 배치 크기는 16이며 [FlashAttention](/posts/flashattention-fast-and-memory-efficient-exact-a/)을 사용한다. 좌우 반전은 비대칭 개체를 제외하고 50% 확률로 적용한다. 25스텝마다 검증 프롬프트 8개를 평가하고 [CLIP](/posts/transferable-visual-models-from-natural-language/) 이미지·텍스트 유사도의 조화평균이 가장 높은 체크포인트를 선택한다.

## 다중 개체 편집의 부분공간 투영과 개별 게이트

개체마다 구한 랭크 1 행렬 갱신을 그대로 더했을 때, 저자들은 프롬프트에 개인화 개체가 하나만 등장하는 경우에도 시각적 훼손을 관찰했다. 서로 관련된 개체의 목표 입력 방향이 겹치면서 편집이 간섭할 수 있다는 것이 저자들의 가설이다. 식 (4)는 개체 방향들이 만드는 부분공간을 기준으로 잔차를 한 번 구해 기존 투영에 전달한다. 각 개체의 목표 출력은 자기 목표 입력 $i_*^j$에 대한 유사도와 개별 바이어스 $\beta_j$를 쓰는 게이트를 거쳐 더해지며, 게이트의 온도 $\tau$는 공유한다.

부록 B는 촐레스키 분해(Cholesky decomposition) $C^{-1}=LL^\top$를 이용한다. 식 (6)에서 입력 $e_m$과 개체 $j$의 목표 입력 $i_*^j$를 다음 좌표로 옮기면 $C^{-1}$ 기준의 내적을 일반적인 점곱으로 계산할 수 있다.

$$
\widetilde{e}_m=L^\top e_m,\qquad \widetilde{i}_*^j=L^\top i_*^j.
$$

변환된 목표 입력들이 만드는 부분공간의 정규직교 기저 $\widetilde{u}_j$를 QR 분해로 구한다. 아래 전개에서 $k$는 실제 기저 벡터의 수다. $J$개 목표 입력이 선형 독립이면 $k=J$로 논문의 합 범위와 일치한다. 식 (7)의 잔차는 변환된 입력에서 이 부분공간에 대한 투영을 뺀 값이다. 공동 기저를 사용하면 서로 겹치는 개체 방향의 성분을 중복해서 빼는 일을 피할 수 있다.

$$
\widetilde{e}_m^{\perp J}=\widetilde{e}_m-\sum_{j=1}^{k}\widetilde{u}_j\langle\widetilde{u}_j,\widetilde{e}_m\rangle.
$$

$(L^\top)^{-1}$으로 텍스트 인코더 좌표에 돌아오면 $u_j=(L^\top)^{-1}\widetilde{u}_j$가 된다. 식 (8)은 변환 좌표에서 계산한 투영 계수를 그대로 사용한다.

$$
e_m^{\perp J}=e_m-\sum_{j=1}^{k}u_j\langle\widetilde{u}_j,\widetilde{e}_m\rangle.
$$

식 (9)의 내적을 열벡터 표기로 전개하면 다음과 같다.

$$
\langle\widetilde{u}_j,\widetilde{e}_m\rangle=u_j^\top LL^\top e_m=\operatorname{sim}(u_j,e_m).
$$

따라서 식 (10)의 잔차는 $e_m^{\perp J}=e_m-\sum_{j=1}^{k}u_j\operatorname{sim}(u_j,e_m)$이다. 부록 B.1은 개체가 하나일 때 $\|L^\top i_*\|_2^2=i_*^\top C^{-1}i_*$를 써서 이 잔차가 단일 개체의 $e_m^\perp$로 환원됨을 보인다.

## 프롬프트 전체의 키를 교체하는 전역 키 잠금

국소 키 잠금(local key locking)은 개인화 토큰을 포함한 프롬프트를 인코딩한 뒤 교차 어텐션 층에서 편집한다. 이때 주변 단어에는 텍스트 인코더가 개인화 토큰과 주고받은 문맥 정보가 이미 들어 있다. 전역 키 잠금(global key locking)은 프롬프트 속 개인화 단어를 상위 범주 단어로 바꿔 텍스트 인코더를 한 번 더 실행한다. 이미지 샘플링에는 두 번째 프롬프트에서 구한 키 시퀀스 전체와 첫 번째 개인화 프롬프트에서 구한 값 시퀀스를 사용한다.

기본 학습 설정의 시그모이드 바이어스는 0.75, 온도는 0.1이다. 논문이 제시한 전형적인 추론 설정은 온도 0.15에서 국소 잠금의 바이어스 0.6~0.75, 전역 잠금의 바이어스 0.4~0.6이다. 그림 7의 앱 아이콘 예에서는 바이어스를 높였을 때 개의 외형이 단순화되고 아이콘 양식이 더 두드러진다. 개체 정보가 여러 인코딩에 퍼져 있으므로 같은 바이어스 조정이 개체 토큰과 관련 문맥 위치의 게이트에 함께 작용한다.

## 추론 설정에 따른 CLIP 이미지·텍스트 유사도

정량 비교는 사전학습된 Stable Diffusion v1.5에서 개념 11개를 대상으로 했다. 모든 개념에 공통인 형태 보존 프롬프트 19개는 장면을 바꾸는 데 초점을 두며, 개념 그룹별 프롬프트는 깨진 화분처럼 외형 변형도 요구한다. 고유 프롬프트는 총 86개였고, 개념당 평균 43개를 평가했다. 개념별로 프롬프트마다 이미지 8장을 [DDIM](/posts/ddim/) 50스텝과 가이던스 스케일(guidance scale) 6으로 생성했다.

이미지 유사도는 형태 보존 프롬프트로 생성한 이미지와 개체 예제 사이의 쌍별 CLIP 코사인 유사도 평균이다. 텍스트 유사도는 모든 생성 이미지를 개인화 자리표시자를 뺀 프롬프트와 비교하고, 상위 범주 단어로 생성한 이미지의 점수를 기준으로 정규화한다. 두 지표 모두 개념별 평균을 먼저 구한 뒤 개념 간에 같은 비중으로 평균한다.

![바이어스와 키 잠금 방식에 따른 CLIP 이미지·텍스트 유사도 비교](/assets/img/posts/key-locked-rank-one-editing-for-text-to-image-pe/fig6.png){: w="700" }
_그림 6. 가로축은 정규화한 텍스트 유사도, 세로축은 이미지 유사도다. 파란색 국소 잠금과 청록색 전역 잠금의 점들은 개념당 같은 학습 체크포인트에서 얻었다. 오차 막대는 95% 신뢰구간이다._

그림 6에서 Textual Inversion은 비교군 가운데 텍스트 유사도가 가장 낮았다. 기본 Custom Diffusion은 DreamBooth보다 이미지 유사도가 높고 텍스트 유사도는 낮았다. Custom Diffusion을 200스텝 학습한 Better-HP와 Perfusion Best H는 모두 DreamBooth보다 두 유사도의 점 추정치가 높았다. Perfusion은 국소·전역 잠금과 바이어스를 추론 시점에 바꿔 두 지표 사이의 여러 작동점을 얻었고, 저자들은 이 결과가 비교군의 파레토 경계(Pareto frontier)를 확장했다고 보고한다. `Perfusion Best H`는 개념마다 두 점수의 조화평균이 가장 높은 추론 설정을 고른 결과다.

개인화에 필요한 추가 저장량은 Perfusion이 개념당 약 100KB, 비교에 사용한 Custom Diffusion이 약 100MB, DreamBooth가 수 GB였다. Perfusion의 학습은 A100 한 장에서 평균 210스텝에 약 4분, 최대 400스텝에 약 7분이 걸렸다. 논문은 이 학습에 RAM 27GB를 사용했고, Custom Diffusion 대비 계산 자원 사용량은 약 3분의 1에서 2분의 1이었다고 보고한다.

### 키 잠금·손실 마스크·원샷 학습의 영향

키 목표까지 학습한 `Trained K`와 비교하면 국소 키 잠금의 곡선은 텍스트 유사도가 높은 쪽으로 이동했다. 제로샷 마스크를 적용한 설정도 마스크를 뺀 설정보다 텍스트 유사도가 높아지는 경향을 보였다. 개념당 평균 6.5장의 전체 예제로 학습한 설정과 예제 한 장을 쓰는 원샷(one-shot) 설정을 비교했을 때, 저자들은 원샷에서 경미한 과적합을 관찰했다.

그림 9에서 비교한 학습 바이어스 0.55, 0.65, 0.75 중 저자들은 높은 값을 사용한 쪽에서 두 지표의 균형이 개선됐다고 보고한다. 추론 온도도 학습과 같은 0.1을 쓴 경우보다 0.15를 쓴 경우가 대체로 더 좋은 균형을 보였다.

![예제 수, 키 잠금, 손실 마스크와 시그모이드 설정을 비교한 절제 실험](/assets/img/posts/key-locked-rank-one-editing-for-text-to-image-pe/fig9.png){: w="700" }
_그림 9. 각 패널은 하나의 실험 조건을 바꾸고 추론 바이어스별로 두 유사도를 비교한다._

### 사용자 평가에서의 개체 재현과 사실감

첫 사용자 평가에서는 개념의 학습 예제 두 장과 그룹별 프롬프트를 보여 주고, 프롬프트에 맞게 개체를 묘사한 정도에 따라 세 방법의 생성 이미지에 서로 다른 순위를 매기게 했다. 가장 높은 순위는 3점이다. 개념 11개에서 개념당 평균 24개 프롬프트를 사용했으며, 프롬프트당 8회씩 총 2,104건을 평가했다. 이 평가에 사용한 Perfusion 이미지는 프롬프트별로 이미지·텍스트 유사도의 조화평균이 가장 높은 추론 설정에서 골랐다. 개념별로 같은 비중을 준 평균 순위는 Perfusion $2.18\pm0.02$, Custom Diffusion $2.06\pm0.02$, DreamBooth $1.75\pm0.02$였다. 오차는 평균의 표준오차(SEM)다.

두 번째 평가에서는 같은 Perfusion 이미지와 기본 Stable Diffusion의 이미지를 프롬프트와 함께 보여 줬다. 평가자는 각 이미지의 사실감에 1~3점을 부여했고 두 이미지에 같은 점수를 줄 수 있었다. 평균과 표준오차는 Perfusion $1.885\pm0.017$, 기본 Stable Diffusion $1.894\pm0.017$이었으며, 저자들은 이 평가에서 두 점수를 통계적으로 구별하기 어렵다고 보고했다.

## 책을 읽는 개와 선글라스를 쓴 곰인형

그림 4에서 깨진 화분을 요청하자 Perfusion은 화분의 무늬를 유지하면서 입구와 몸통이 깨진 모습을 생성했다. DreamBooth 열에는 파손이 두드러지지 않고 학습 예제와 비슷한 배경이 남은 결과가 있다. 책을 읽는 개의 예에서는 Perfusion 결과의 시선과 자세가 읽는 동작을 드러낸다. 부록 H에 기록된 이 두 Perfusion 예시에는 전역 잠금, 추론 바이어스 0.45, 온도 0.15가 쓰였다.

![개와 화분을 비롯한 단일 개체의 생성 결과를 Custom Diffusion 및 DreamBooth와 비교한 예시](/assets/img/posts/key-locked-rank-one-editing-for-text-to-image-pe/fig4.jpg){: w="700" }
_그림 4. 왼쪽에는 개체별 학습 예제가 있고, 오른쪽 세 열에는 같은 프롬프트에 대한 Perfusion, Custom Diffusion, DreamBooth의 생성 결과가 있다._

두 개체를 조합한 비교에서는 Perfusion이 곰인형에 따로 학습한 선글라스를 씌웠다. 고양이가 의자에 앉은 수채화 예에서는 저자들이 Custom Diffusion 결과보다 의자 형태가 잘 유지됐다고 평가했다. 그림 5에서 곰인형과 선글라스 조합을 제외한 프롬프트는 Custom Diffusion 논문에서 가져왔다. 저자들은 여러 개체를 합성하려면 프롬프트를 많이 조정해야 했으며, 직접 만든 프롬프트에서 성공적인 조합을 얻기가 더 어려웠다고 보고한다.

![고양이와 의자, 곰인형과 선글라스 등 두 개체를 합성한 비교](/assets/img/posts/key-locked-rank-one-editing-for-text-to-image-pe/fig5.jpg){: w="800" }
_그림 5. 개체 두 개를 한 장면에 배치하고, 앉기나 착용 같은 관계를 표현한 Perfusion과 Custom Diffusion의 결과._

## 상위 범주의 특징이 개체의 세부를 덮을 때

그림 11에서 `Trained K`는 학습이 진행되면서 예제 이미지에 더 가까워지고 텍스트 유사도는 낮아지는 경향을 보였다. `toy`에 국소 잠금한 고양이 장난감에서는 새 장면을 요청할 때 장난감 범주의 특징이 점차 두드러졌고, 텍스트 정렬이 좋아지는 구간에서 개체의 외형 재현은 약해졌다. 저자들은 한 디노이징 스텝에서 값으로 전달된 특징이 다음 스텝의 질의에 반영되고, 질의가 상위 범주의 키와 정렬되는 과정에서 값 경로도 범주 특징을 학습할 수 있다고 해석한다. 고양이 장난감 사례에서는 이렇게 학습한 범주 특징이 개체의 세부 특징을 충분히 재현하기 전에 두드러졌다.

![학습 스텝에 따른 Trained K와 국소 키 잠금의 유사도 변화 및 장난감 생성 사례](/assets/img/posts/key-locked-rank-one-editing-for-text-to-image-pe/fig11.jpg){: w="800" }
_그림 11. 왼쪽은 학습 스텝별 유사도다. 오른쪽은 국소 잠금으로 학습한 고양이 장난감을 새 장면과 재현 프롬프트로 생성한 결과다._

상위 범주를 의도적으로 바꾼 사례에서는 화분이 신발이나 시계의 윤곽을 띠었다. 전역 잠금은 책을 읽는 고양이처럼 활동이나 자세를 섬세하게 바꾸는 예에서 효과적이었고, 부록 F의 거북이 봉제인형처럼 형태가 독특한 개체에서는 어려움을 보였다. 기본 모델에서 학습한 편집의 제로샷 전이는 Stable Diffusion 파생 체크포인트인 InkPunk-v2와 Protogen-v3.4에서 정성 사례로 제시됐다.
