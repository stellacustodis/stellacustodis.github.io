---
title: "Toward Fast, Flexible, and Robust Low-Light Image Enhancement"
seo_title: "SCI 논문 리뷰: 빠르고 가벼운 비지도 저조도 영상 개선"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/fast-flexible-and-robust-low-light-image-enhance/
categories:
  - AI
  - Paper Review
tags: [paper-review, low-light-enhancement, retinex, unsupervised-learning, efficient-inference]
description: "가중치를 공유하는 조명 추정 단계들에 학습 전용 자기 보정 모듈을 붙여 단계 출력을 한 값으로 모으고, 추론에서는 3×3 합성곱 세 층짜리 첫 단계만 실행하는 비지도 저조도 영상 향상 방법 SCI를 정리한다. 식 (1)~(5)의 구조, MIT·LSRW 화질, 연산 비용, RUAS 적용, 검출·분할 결과와 각 근거의 범위를 함께 본다."
related: [retinexformer-one-stage-retinex-based-transforme, global-structure-aware-diffusion-process-for-low]
paper:
  authors: "Long Ma, Tengyu Ma, Risheng Liu, Xin Fan, Zhongxuan Luo"
  venue: "CVPR 2022"
  presentation: "Oral"
  institutions: ["Dalian University of Technology", "Peng Cheng Laboratory"]
  code: "https://github.com/vis-opt-group/SCI"
---

SCI(Self-Calibrated Illumination)는 저조도 영상 향상을 Retinex 분해의 조명(illumination) 추정 문제로 다룬다. 같은 가중치를 공유하는 조명 추정 단계를 여러 개 이어 붙이고, 정답 영상 없이(비지도, unsupervised) 학습한다. 학습 중에는 자기 보정 모듈(self-calibrated module)이 각 단계의 입력을 "저조도 관측 + 보정 맵"으로 다시 만들어 단계별 출력이 같은 값으로 모이게 한다. 추론에서는 기본 설정 기준으로 3×3 합성곱(convolution)과 ReLU 세 층으로 된 첫 단계 하나만 실행한다. 논문은 이 구성으로 MIT·LSRW 화질 지표, 모델 크기·FLOPs·GPU 시간, 어두운 얼굴 검출과 야간 의미 분할(semantic segmentation)을 비교한다.

## 정규화 기반 Retinex 분해와 조명 추정 네트워크가 남긴 문제

Retinex 이론은 저조도 관측 $\mathbf{y}$를 원하는 깨끗한 영상 $\mathbf{z}$와 조명 $\mathbf{x}$의 원소별 곱 $\mathbf{y}=\mathbf{z}\otimes\mathbf{x}$로 본다. 조명을 추정하면 관측에서 조명을 나눠 없애서 향상 결과를 얻는다. 모델 기반 방법은 이 분해를 조명에 대한 정규화(regularization)로 푼다. Fu 등은 해를 구하기 편한 ℓ2 노름으로 조명을 제약했고, Guo 등은 relative total variation을 썼다. 논문은 후자의 문제로 과노출을 지적한다. 잡음 제거와 저조도 향상을 하나의 최적화 목표로 묶은 방법, 반분리(semi-decoupled) 분해로 밝기 개선과 잡음 억제를 함께 하는 SDD, 카메라 응답 특성을 쓰는 LECARM도 같은 계열에 속한다. 저자들은 이 방법들이 정의된 정규화에 묶여 대체로 만족스럽지 않은 결과를 내고, 실제 장면에 맞추려면 많은 파라미터를 손으로 조정해야 한다고 정리한다.

논문은 네트워크 기반 방법을 노출 시간을 바꿔 만든 LOL 데이터셋과 RetinexNet부터 정리한다. 논문 서술에 따르면 RetinexNet은 부자연스러운 결과를 내는 경향이 있었고, KinD는 학습 손실과 구조를 손봐 이를 개선했다. 이후 조명 추정 네트워크인 DeepUPE, 반지도(semi-supervised) 방식으로 학습하는 재귀 대역 네트워크 DRBN, 비쌍(unpaired) 지도 학습과 어텐션(attention) 생성기를 쓴 EnGAN, 조명과 반사율(reflectance)을 함께 추정하는 SSIENet, 학습 파라미터로 2차 곡선을 만드는 ZeroDCE, 구조 탐색(architecture search)을 결합한 Retinex 기반 언롤링(unrolling) 방법 RUAS가 이어졌다. 저자들의 진단은 두 가지다. 이 네트워크들은 알려지지 않은 실제 장면에서 안정적이지 않아 세부가 흐려지고 노출이 부적절해진다. 또 화질과 계산 효율을 함께 만족시키기 어렵다. SCI의 단계별 조명 추정은 Guo 등의 방법과 RUAS의 단계적 조명 최적화에서 착안했다고 밝힌다. RUAS는 이 논문의 저자 일부가 참여한 선행 연구다.

## 조명을 잔차로 쌓는 가중치 공유 단계

조명 추정은 단계 $t=0,\dots,T-1$마다 같은 연산자 $\mathcal{H}_{\boldsymbol{\theta}}$가 잔차(residual)를 내고, 그 잔차를 현재 조명에 더하는 과정으로 정의된다.

$$
\mathcal{F}(\mathbf{x}^t):\begin{cases}\mathbf{u}^t=\mathcal{H}_{\boldsymbol{\theta}}(\mathbf{x}^t),\quad \mathbf{x}^0=\mathbf{y},\\ \mathbf{x}^{t+1}=\mathbf{x}^t+\mathbf{u}^t\end{cases}\tag{1}
$$

$\mathbf{x}^t$는 $t$번째 단계의 조명, $\mathbf{u}^t$는 그 단계의 잔차 항, $T$는 전체 단계 수다. 가중치 공유(weight sharing) 때문에 모든 단계가 같은 구조 $\mathcal{H}$와 같은 가중치 $\boldsymbol{\theta}$를 쓰고, 그래서 $\mathcal{H}$에 단계 번호를 붙이지 않는다. 첫 단계의 입력은 관측 $\mathbf{y}$ 자체다. 따라서 첫 단계의 $\mathcal{H}_{\boldsymbol{\theta}}$가 배우는 것은 관측과 조명 사이의 차이다.

잔차 형태를 택한 근거로 논문은 조명과 저조도 관측이 대부분의 영역에서 비슷하거나 선형 관계에 있다는 이 분야의 공통 전제를 든다. RUAS나 DeepUPE처럼 관측에서 조명으로 곧바로 사상하는 형태와 비교하면, 잔차를 배우는 쪽이 계산상 난도를 낮추고 노출 제어를 안정시킨다는 것이 저자들의 주장이다. 이 주장의 근거로는 4.6절의 조명 학습 방식 절제 실험(ablation, Fig. 13)을 지목한다. 이 실험은 시각 비교다. 조명을 직접 학습하면 영상이 과노출되고, 잔차 학습은 과노출을 억제하지만 세부 표현이 부족하다. 전체 방법(Ours)은 과노출 억제와 구조 표현을 함께 얻는다고 저자들은 보고한다.

단계를 쌓을수록 추론 비용도 커진다. 저자들이 세운 목표는 첫 단계가 이미 원하는 결과를 내고, 뒤 단계들도 첫 단계와 같은 결과를 내는 상태다. 이 상태라면 테스트에서 단계 하나만 돌려도 된다. 논문은 이 상태를 만들기 위해 다음의 보정 모듈을 도입한다.

## 향상 추정치를 다음 단계 입력으로 되돌리는 자기 보정 모듈

각 단계의 입력은 앞 단계에서 오고, 첫 단계의 입력은 관측 $\mathbf{y}$로 고정되어 있다. 자기 보정 모듈은 둘째 단계부터의 입력을 $\mathbf{y}$에 보정 맵을 더한 값으로 다시 쓴다. 이렇게 하면 모든 단계의 입력이 첫 단계 입력과의 차이로 표현된다. $t\ge1$에서 모듈은 다음과 같다.

$$
\mathcal{G}(\mathbf{x}^t):\begin{cases}\mathbf{z}^t=\mathbf{y}\oslash\mathbf{x}^t,\\ \mathbf{s}^t=\mathcal{K}_{\boldsymbol{\vartheta}}(\mathbf{z}^t),\\ \mathbf{v}^t=\mathbf{y}+\mathbf{s}^t\end{cases}\tag{2}
$$

$$
\mathcal{F}(\mathbf{x}^t)\to\mathcal{F}(\mathcal{G}(\mathbf{x}^t))\tag{3}
$$

첫 줄은 Retinex 관계를 뒤집어 현재 조명으로 향상 영상 추정치 $\mathbf{z}^t$를 구한다($\oslash$는 원소별 나눗셈). 둘째 줄의 $\mathcal{K}_{\boldsymbol{\vartheta}}$는 학습 파라미터 $\boldsymbol{\vartheta}$를 갖는 연산자로, 이 추정치를 보정 맵 $\mathbf{s}^t$로 바꾼다. 셋째 줄은 원래 관측에 보정 맵을 더해 변환된 입력 $\mathbf{v}^t$를 만든다. 식 (3)은 $t\ge1$ 단계의 기본 단위가 $\mathbf{x}^t$ 대신 $\mathcal{G}(\mathbf{x}^t)=\mathbf{v}^t$를 입력으로 받는다는 뜻이다. Fig. 2의 캡션도 보정 맵을 원래 저조도 입력에 더한 값이 다음 단계 조명 추정의 입력이 된다고 설명한다. 저자들은 이 모듈이 원소별 나눗셈이라는 물리 원리를 끌어들여 각 단계의 입력을 점진적으로 고치고, 그 결과 각 단계의 출력에 간접적으로 영향을 준다고 쓴다. $\mathcal{H}_{\boldsymbol{\theta}}$와 $\mathcal{K}_{\boldsymbol{\vartheta}}$는 학습 내내 각각 모든 단계에서 파라미터를 공유한다.

식 (1)의 인자 자리에 $\mathbf{v}^t$를 넣으면 $t\ge1$ 단계의 출력은 다음과 같이 풀어쓸 수 있다.

$$
\mathbf{u}^t=\mathcal{H}_{\boldsymbol{\theta}}(\mathbf{v}^t),\qquad \mathbf{x}^{t+1}=\mathbf{v}^t+\mathbf{u}^t=\mathbf{y}+\mathbf{s}^t+\mathbf{u}^t\quad(t\ge1)
$$

첫 단계는 보정 없이 $\mathbf{x}^1=\mathbf{y}+\mathbf{u}^0$이다. 양변에서 $\mathbf{y}$를 소거하면, "뒤 단계가 첫 단계와 같은 결과를 낸다"는 목표 $\mathbf{x}^{t+1}=\mathbf{x}^1$은 $\mathbf{s}^t+\mathbf{u}^t=\mathbf{u}^0$과 같은 조건이다. 보정 맵과 그 단계의 잔차를 합친 값이 첫 단계의 잔차를 재현해야 한다는 뜻이다. 본문은 이 조건을 식으로 다루지 않고, 단계별 출력의 t-SNE 분포로 수렴을 보인다.

![학습 단계에서 조명 추정 모듈과 자기 보정 모듈이 번갈아 쌓이고 테스트 단계에서는 조명 추정 모듈 하나만 남는 SCI 구성도](/assets/img/posts/fast-flexible-and-robust-low-light-image-enhance/figure2.png){: w="700" }
_그림 1. (원문 Fig. 2) 보정 맵은 원래 저조도 입력에 더해져 다음 단계 조명 추정의 입력이 된다. 테스트에서는 조명 추정 모듈 하나만 쓴다._

Fig. 3은 1·100·500 에폭에서 세 단계 출력의 t-SNE 분포를 자기 보정 모듈 유무로 비교한다. 저자들은 모듈이 있을 때 세 단계 출력이 빠르게 같은 값으로 모이고, 모듈이 없으면 항상 그렇게 되지는 않는다고 관찰한다. 이 결과를 "가중치 공유로 여러 단계를 학습하고 테스트에서는 한 단계만 쓴다"는 설계의 근거로 든다.

![자기 보정 모듈 유무에 따른 1·2·3단계 출력의 t-SNE 분포를 에폭별로 비교한 그림](/assets/img/posts/fast-flexible-and-robust-low-light-image-enhance/figure3.png){: w="600" }
_그림 2. (원문 Fig. 3) 모듈이 있을 때 단계 출력의 분포가 겹친다는 관찰이 단일 단계 추론의 근거로 쓰인다._

## 정답 영상 없이 조명을 묶는 충실도 항과 YUV 가중 평활 항

논문은 기존 쌍 데이터(paired data)가 부정확하다는 판단에서 비지도 손실을 쓴다. 전체 손실은 $\mathcal{L}_{total}=\alpha\mathcal{L}_f+\beta\mathcal{L}_s$이고, $\alpha,\beta$는 양의 균형 계수다. 계수 분석은 보충자료로 넘긴다.

충실도(fidelity) 항은 각 단계의 추정 조명이 그 단계 입력과 픽셀 단위로 일치하도록 요구한다.

$$
\mathcal{L}_f=\sum_{t=1}^{T}\left\|\mathbf{x}^t-(\mathbf{y}+\mathbf{s}^{t-1})\right\|^2\tag{4}
$$

논문의 표현으로는 손으로 만든 정답이나 원래 저조도 입력 대신, 재정의된 입력 $\mathbf{y}+\mathbf{s}^{t-1}$로 출력 조명 $\mathbf{x}^t$를 묶는다. $t\ge2$에서 $\mathbf{y}+\mathbf{s}^{t-1}=\mathbf{v}^{t-1}$은 $\mathbf{x}^t$를 출력한 단계의 입력이므로, 앞 절의 식을 대입하면 이 항은 다음처럼 정리된다.

$$
\mathbf{x}^t-(\mathbf{y}+\mathbf{s}^{t-1})=\mathbf{u}^{t-1}=\mathcal{H}_{\boldsymbol{\theta}}(\mathbf{v}^{t-1})\quad(t\ge2)
$$

따라서 $t\ge2$인 항은 각 단계 잔차의 크기에 매기는 벌점이다. $t=1$ 항에 나오는 $\mathbf{s}^0$는 식 (2)가 $t\ge1$에서만 정의되므로 본문 식으로 정해지지 않는다. 첫 단계 입력이 $\mathbf{y}$라는 점에 맞춰 $\mathbf{s}^0=\mathbf{0}$으로 읽으면 이 항도 $\|\mathbf{u}^0\|^2$이 되는데, 이는 식의 정합성에서 끌어낸 해석이다.

평활(smoothness) 항은 조명이 매끄럽다는 이 분야의 공통 전제를, 공간적으로 변하는 ℓ1 노름으로 표현한다.

$$
\mathcal{L}_s=\sum_{i=1}^{N}\sum_{j\in\mathcal{N}(i)}w_{i,j}\,\left|\mathbf{x}_i^t-\mathbf{x}_j^t\right|\tag{5}
$$

$N$은 전체 픽셀 수, $\mathcal{N}(i)$는 픽셀 $i$의 5×5 창 안에 있는 이웃 픽셀이다. 가중치는 다음과 같다.

$$
w_{i,j}=\exp\!\left(-\frac{\sum_c\big((y_{i,c}+s^{t-1}_{i,c})-(y_{j,c}+s^{t-1}_{j,c})\big)^2}{2\sigma^2}\right)
$$

$c$는 YUV 색 공간의 채널이고, $\sigma=0.1$은 가우시안 커널의 표준편차다. 가중치는 단계 입력 $\mathbf{y}+\mathbf{s}^{t-1}$에서 계산된다. 입력에서 이웃 픽셀의 색이 같으면 $w_{i,j}=1$이 되어 조명 차이가 그대로 벌점을 받는다. 색 차이가 커질수록 가중치가 가우시안 꼴로 줄어 그 경계에서는 조명이 끊어지는 것이 허용된다. 식 (5)는 특정 단계 $t$의 조명만 쓰며, 식 (4)와 달리 단계 합 기호가 없다.

두 항을 따로 보면 각자 자명한 해를 갖고, 다른 항이 그 해를 막는다. 아래는 식 (4)·(5)의 최소화 조건에서 끌어낸 해석이다. $\mathcal{L}_f$는 모든 잔차가 0일 때, 즉 각 단계 출력이 자기 입력과 같을 때 최소다. $\mathbf{s}^0=\mathbf{0}$으로 읽으면 첫 단계에서 그 해는 $\mathbf{x}^1=\mathbf{y}$이고, 이때 $\mathbf{z}=\mathbf{y}\oslash\mathbf{y}$는 모든 값이 1인 균일한 영상이 된다. 반대로 $\mathcal{L}_s$는 상수 조명에서 0이 되고, 이때 $\mathbf{z}$는 $\mathbf{y}$ 전체에 같은 배율을 곱한 영상에 그친다. 두 항이 맞서는 지점에서 조명은 입력을 따라가되 입력의 색 경계 안쪽에서는 매끄러워지고, 조명으로 흡수되지 않은 세부는 비율 $\mathbf{y}\oslash\mathbf{x}$에 남는다. 출력의 증폭률은 원소별로 $1/\mathbf{x}$이므로 조명이 작게 추정된 어두운 영역일수록 더 크게 밝아진다. 4.6절의 Fig. 12는 RetinexNet·KinD·SSIENet과 분해 성분을 비교한다. 저자들은 SCI가 추정한 조명이 매끄러운 성질을 유지하고, 그 덕분에 반사율이 시각적으로 더 낫다고 보고한다.

## T단계로 학습하고 첫 단계만 남기는 추론 경로

식 (1)~(5)를 두 연산자를 공유하는 $T$단계 학습 손실과 첫 단계만 쓰는 추론으로 옮기면 다음과 같다.

```python
# 의사코드. y: 저조도 입력, H: 조명 추정기 H_θ, K: 자기 보정 모듈 K_ϑ (두 모듈 모두 단계 간 공유)
def sci_loss(y, H, K, T, alpha, beta):
    inp = y                                # 첫 단계 입력: x^0 = y
    L_f, L_s = 0.0, 0.0
    for t in range(T):                     # 단계 t = 0, ..., T-1
        x = inp + H(inp)                   # 식 (1)·(3): x^{t+1} = 입력 + u^t
        L_f += sq_norm(x - inp)            # 식 (4)의 (t+1)번째 항, inp = y + s^t
        L_s += weighted_tv(x, guide=inp)   # 식 (5): w_ij는 guide의 YUV 채널에서 계산
        if t < T - 1:
            z = y / x                      # 식 (2): z^{t+1} = y ⊘ x^{t+1}
            inp = y + K(z)                 # 식 (2): v^{t+1} = y + s^{t+1}
    return alpha * L_f + beta * L_s        # L_total = α L_f + β L_s

def sci_enhance(y, H):
    x = y + H(y)                           # 첫 단계만 실행: x^1 = y + u^0
    return y / x                           # y = z ⊗ x 에서 z = y ⊘ x
```

이 의사코드는 본문 식이 정하지 않은 두 지점에서 앞 절의 해석을 택했다. 첫 단계의 충실도 목표를 $\mathbf{y}$로 둔 것($\mathbf{s}^0=\mathbf{0}$)과, 평활 항을 단계마다 더한 것이다. 재현할 때는 두 지점을 명시적으로 정해야 한다. `weighted_tv`의 가중치는 단계 입력을 YUV로 바꾼 뒤 계산한다. $\sigma=0.1$은 입력 값 단위로 잰 색 차이의 척도이므로, 픽셀 값 범위를 바꾸면 가중치의 민감도도 바뀐다. 추론에서 남는 것은 학습된 $\mathcal{H}_{\boldsymbol{\theta}}$ 하나이고, $\mathcal{K}_{\boldsymbol{\vartheta}}$는 학습에만 쓰인다.

> 학습 중의 $\mathbf{z}^t$와 추론 출력은 모두 원소별 나눗셈 $\mathbf{y}\oslash\mathbf{x}$로 계산되므로, $\mathbf{x}$가 0에 가까운 픽셀에서 값이 커진다. 식 (1)~(5)는 $\mathbf{x}$나 $\mathbf{z}$의 값 범위를 제한하는 방법을 정하지 않으므로 구현에서 범위 처리를 명시해야 한다.
{: .prompt-warning }

4.1절의 학습 설정은 다음과 같다. ADAM 옵티마이저($\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$), 미니배치 8, 초기 학습률 $10^{-4}$, 1000 에폭이다. Adam의 $\beta_1,\beta_2$는 손실 계수 $\beta$와 다른 값이다. $\mathcal{H}_{\boldsymbol{\theta}}$의 기본값은 3채널 3×3 합성곱+ReLU 세 층이다. $\mathcal{K}_{\boldsymbol{\vartheta}}$는 합성곱 네 층이며, 저자들은 이 구성이 학습 과정을 가볍게 유지한다고 쓴다. $\mathcal{K}_{\boldsymbol{\vartheta}}$의 형태를 바꾼 실험은 보충자료에 있다고 밝힌다. 모든 실험은 TITAN X GPU 한 장에서 수행했다. 반면 학습 단계 수 $T$, $\alpha$·$\beta$의 값, 학습에 쓴 영상 구성은 4.1절에 나오지 않는다. Fig. 3은 세 단계 출력을 비교하지만, 세 단계가 학습 기본값인지는 본문에 적혀 있지 않다.

## 3×3 합성곱 블록 수·채널 폭을 바꾼 조명 추정기 다섯 가지

3.1절은 $\mathcal{H}_{\boldsymbol{\theta}}$의 구성을 바꿔 MIT 테스트셋에서 비교한다. 기본 블록은 3×3 합성곱 한 층과 ReLU 한 층이다. "채널"은 블록을 거치며 채널 수가 어떻게 바뀌는지를 나타낸다.

| 블록 수 | 채널 | PSNR | NIQE | FLOPs (G) | TIME (S) |
|---:|---|---:|---:|---:|---:|
| 1 | 3-3 | 20.6074 | 4.0091 | 0.0202 | 0.0015 |
| 2 | 3-3-3 | 20.5809 | 4.0075 | 0.0410 | 0.0016 |
| 3 | 3-3-3-3 | 20.4459 | 3.9630 | 0.0619 | 0.0017 |
| 3 | 3-8-8-3 | 20.5776 | 3.9711 | 0.2503 | 0.0018 |
| 3 | 3-16-16-3 | 20.5215 | 4.0031 | 0.7764 | 0.0022 |

FLOPs가 0.0202 G에서 0.7764 G까지 바뀌는 동안 PSNR은 20.4459~20.6074, NIQE는 3.9630~4.0091 범위에 머문다. Fig. 4에서도 다섯 설정이 모두 영상을 밝히고 비슷한 결과를 낸다고 저자들은 보고한다. 저자들은 이 안정성의 원인으로 잔차 학습이라는 조명에 관한 공통 전제와, 원소별 나눗셈이라는 물리 원리를 함께 쓴 점을 든다. 이 표가 바꾼 것은 3×3 합성곱+ReLU 블록의 개수와 채널 폭이며, 본문에서 "연산에 둔감한 적응성(operation-insensitive adaptability)"이 가리키는 범위도 이 변형에 해당한다.

기본값인 3블록·3-3-3-3 행의 PSNR 20.4459와 NIQE 3.9630은 뒤의 표 3에 나오는 MIT의 SCI 값과 같다. FLOPs 0.0619 G와 시간 0.0017 s도 표 4의 SCI 값과 같다. 이 행은 다섯 설정 가운데 PSNR이 가장 낮고 NIQE도 가장 낮다. 1블록 설정은 PSNR 20.6074로 가장 높으면서 FLOPs도 0.0202 G로 가장 작다. 논문은 기본값을 3.1절의 결론에 따랐다고만 적는다. 시간은 FLOPs 변화 폭에 비해 0.0015 s에서 0.0022 s로 조금만 변하므로, 이 규모에서는 GPU 시간이 FLOPs에 비례하지 않는다.

## MIT·LSRW 화질 지표: 무참조 지표 우세와 LSRW 참조 지표 열세

화질 평가는 MIT 데이터셋에서 무작위로 뽑은 100장과 LSRW 테스트 영상 50장으로 한다. 참조(full-reference) 지표는 PSNR·SSIM, 무참조(no-reference) 지표는 DE·EME·LOE·NIQE다. 비교 대상은 세 그룹이다. 모델 기반 방법 LECARM·SDD·STAR, 지도 학습 방법 RetinexNet·KinD·FIDE·DRBN, 비지도 학습 방법 EnGAN·SSIENet·ZeroDCE·RUAS다. 아래 표는 표 3에서 SCI 값과, SCI를 제외한 11개 방법 중 각 지표의 최고값만 옮긴 것이다. ↑는 클수록, ↓는 작을수록 좋다.

| 데이터셋 | 지표 | SCI | SCI를 제외한 최고값 (방법) |
|---|---|---:|---|
| MIT | PSNR ↑ | 20.4459 | 19.5241 (SDD) |
| MIT | SSIM ↑ | 0.8934 | 0.8690 (SDD) |
| MIT | DE ↑ | 7.0429 | 7.0382 (EnGAN) |
| MIT | EME ↑ | 10.9627 | 10.6396 (RUAS) |
| MIT | LOE ↓ | 273.3409 | 70.5651 (STAR) |
| MIT | NIQE ↓ | 3.9630 | 3.9997 (EnGAN) |
| LSRW | PSNR ↑ | 15.0168 | 17.6694 (FIDE) |
| LSRW | SSIM ↑ | 0.4846 | 0.5485 (FIDE) |
| LSRW | DE ↑ | 6.5524 | 7.2051 (DRBN) |
| LSRW | EME ↑ | 24.9625 | 24.4089 (LECARM) |
| LSRW | LOE ↓ | 280.8935 | 34.1438 (LECARM) |
| LSRW | NIQE ↓ | 3.6590 | 3.6636 (KinD) |

MIT에서 SCI는 LOE를 뺀 다섯 지표에서 가장 좋다. LOE는 273.3409로, STAR의 70.5651과 FIDE의 264.4661보다 높다. LSRW에서는 결과가 갈린다. 무참조 지표인 EME와 NIQE에서는 가장 좋다. 그러나 참조 지표인 PSNR과 SSIM은 FIDE에 미치지 못하고, PSNR은 12개 방법 가운데 SDD·STAR·RUAS보다만 높다. DE와 LOE도 최고값과 거리가 있다. 저자들도 표 3을 "경쟁력 있는 성능, 특히 무참조 지표에서"로 요약한다.

시각 비교에서는 Fig. 6·7을 근거로 든다. 저자들은 다른 심층 네트워크가 알 수 없는 베일(veil)을 만들어 세부가 흐리고 색이 부자연스러운 반면, SCI는 색이 선명하고 질감이 뚜렷하다고 본다. DARK FACE·ExDark의 실제 촬영 영상(Fig. 8)에서도 노출 수준, 구조 묘사, 색 표현이 더 낫다고 보고하지만, 이 비교는 정성적이다.

## 모델 크기·FLOPs·GPU 시간 비교와 측정 조건

| 구분 | 방법 | SIZE (M) | FLOPs (G) | TIME (S) |
|---|---|---:|---:|---:|
| 지도 | RetinexNet | 0.8383 | 136.0151 | 0.1192 |
| 지도 | FIDE | 8.6213 | 57.2401 | 0.5936 |
| 지도 | DRBN | 0.5770 | 37.7902 | 0.0533 |
| 지도 | KinD | 8.5402 | 29.1303 | 0.1814 |
| 비지도 | EnGAN | 8.6360 | 61.0102 | 0.0097 |
| 비지도 | SSIENet | 0.6824 | 34.6070 | 0.0272 |
| 비지도 | ZeroDCE | 0.0789 | 5.2112 | 0.0042 |
| 비지도 | RUAS | 0.0014 | 0.2813 | 0.0063 |
| 비지도 | SCI (Ours) | 0.0003 | 0.0619 | 0.0017 |

표 4의 시간은 추론의 GPU-seconds다. SCI는 세 항목 모두 가장 작다. 크기와 FLOPs에서 가장 가까운 RUAS는 0.0014 M, 0.2813 G이고, 시간에서 가장 가까운 ZeroDCE는 0.0042 s다. 방법 사이에서 FLOPs와 시간은 비례하지 않는다. EnGAN은 61.0102 G에 0.0097 s인데, KinD는 29.1303 G에 0.1814 s다. 따라서 시간 열은 해당 GPU와 각 구현에서 잰 측정값으로 읽어야 한다. 4절의 실험 설정과 표 4 캡션에는 측정 입력 해상도가 나오지 않는다. 다른 해상도나 장치에서 비교하려면 같은 조건에서 다시 측정해야 한다.

## RUAS를 한 블록으로 줄여 SCI 방식으로 학습한 결과

3.2절은 SCI가 특정 모델에 묶이지 않는 학습 방식이라는 주장(model-irrelevant generality)을 RUAS로 시험한다. RUAS($d$)는 RUAS의 언롤링 과정에 반복 블록 $d$개를 쓴 모델이고, 평가는 LSRW에서 한다.

| 모델 | PSNR | EME | NIQE | FLOPs (G) | TIME (S) |
|---|---:|---:|---:|---:|---:|
| RUAS (3) | 14.4372 | 23.5139 | 4.1684 | 0.2813 | 0.0063 |
| RUAS (1) + SCI | 14.7352 | 24.4884 | 3.8588 | 0.0936 | 0.0022 |

SCI 방식으로 학습한 1블록 모델은 원래의 3블록 RUAS보다 모든 열에서 좋다. PSNR은 14.4372에서 14.7352로, EME는 23.5139에서 24.4884로 오르고, NIQE는 4.1684에서 3.8588로 내려간다. FLOPs와 시간은 0.2813 G·0.0063 s에서 0.0936 G·0.0022 s로 줄었다. Fig. 5를 근거로 저자들은 원래 RUAS에서 보이던 과노출이 억제된다고 본다.

![RUAS 3블록과 SCI 방식으로 학습한 RUAS 1블록의 LSRW 결과 시각 비교](/assets/img/posts/fast-flexible-and-robust-low-light-image-enhance/figure5.jpg){: w="700" }
_그림 3. (원문 Fig. 5) 표 2의 두 설정을 시각적으로 비교한 그림이다. 저자들은 SCI로 학습한 1블록 모델에서 과노출이 줄었다고 본다._

표 2에는 SCI 없이 1블록만 쓴 RUAS 행이 없다. 그래서 블록 수를 줄여서 생기는 화질 변화와 SCI 학습의 효과가 이 표에서 분리되지 않는다. RUAS에 보정 모듈을 어떤 구조로 붙였는지, 학습 단계를 몇 개로 했는지도 3.2절에 나오지 않는다. 저자들도 다른 조명 기반 저조도 향상 방법 전반으로의 이전은 가능성으로만 언급하고, 향후 시도할 일로 남긴다.

## DARK FACE 얼굴 검출과 ACDC 야간 분할의 전처리 비교

얼굴 검출에는 S3FD를 쓴다. S3FD 원 논문의 방식대로 WIDER FACE로 학습한 모델을, 각 향상 방법의 결과 영상으로 미세조정(fine-tuning)한다. 평가는 CVPR 2021 UG2+ PRIZE CHALLENGE의 하위 과제에서 무작위로 뽑은 DARK FACE 1000장으로 하고, 지표는 정밀도와 재현율이다. 비교 대상에는 향상 방법들 외에 저조도 얼굴 검출 전용 방법인 HLA도 들어간다. SCI+는 SCI를 S3FD 앞단에 기본 모듈로 넣고, 검출 손실과 향상 손실을 합쳐 함께 학습한 변형이다. 저자들은 Fig. 9의 PR 곡선에서 SCI와 SCI+가 비교 방법 중 가장 좋은 점수를 얻었고, 공동 학습한 SCI+가 미세조정만 한 SCI보다 높다고 보고한다. 범례에 적힌 값은 SCI+ 0.680, SCI 0.663이고, 비교 방법 가운데서는 ZeroDCE가 0.645로 가장 높으며 HLA는 0.607이다. 캡션은 이 값이 어떤 지표인지 밝히지 않는다. Fig. 10에서는 SCI를 썼을 때 다른 방법이 놓친 작은 얼굴도 검출된다고 저자들은 본다.

![DARK FACE 데이터셋에서 향상 방법별로 미세조정한 검출기의 Precision-Recall 곡선](/assets/img/posts/fast-flexible-and-robust-low-light-image-enhance/figure9.png){: w="600" }
_그림 4. (원문 Fig. 9) 모든 비교 방법과 SCI는 향상 결과로 검출기를 미세조정했고, SCI+는 검출기와 SCI를 함께 학습했다._

야간 의미 분할은 PSPNet을 기준 모델로 쓰고, 검출 실험의 SCI와 비슷한 "사전학습 + 미세조정" 방식을 모든 방법에 적용한다. 분할 모델은 각 방법의 향상 결과로 다시 학습했다. ACDC 영상 400장으로 학습하고 나머지 106장으로 평가하며, 지표는 IoU와 mIoU다. 표 5의 mIoU는 SCI 46.3, DRBN 45.6, ZeroDCE 45.2, FIDE·RUAS 44.8, KinD·EnGAN 44.5, SSIENet 43.6, RetinexNet 42.1이다. SCI는 DRBN의 45.6보다 0.7 높다.

클래스별로 보면 SCI가 가장 높은 클래스는 도로(92.1)·인도(70.0)·건물(78.3)·펜스(39.8)·신호등(46.6)·표지판(44.2)·식생(69.9)이다. 반대로 사람(38.7)·라이더(6.5)·오토바이(9.0)·자전거(42.4)에서는 여러 비교 방법보다 낮으며, 이 클래스들의 최고값은 각각 KinD 40.4, KinD 10.5, RUAS 13.5, ZeroDCE 47.3이다. 표 5에는 향상을 거치지 않은 야간 영상으로 학습한 PSPNet 행이 없으므로, 이 표는 향상 단계 자체가 분할에 주는 이득이 아니라 향상 방법 사이의 비교로 읽어야 한다. Fig. 11에 대해 저자들은 비교 방법들이 분할 맵의 품질을 해치는 아티팩트를 만든다고 본다.

## 학습 전용 보조 모듈 설계와 그 근거의 범위

2.4절에서 저자들은 SCI의 핵심을 다음과 같이 정리한다. 자기 보정 모듈은 가중치 공유 단계 안에서 더 나은 기본 블록을 학습하도록 돕는 보조 장치이고, 학습에만 쓰며 테스트에는 쓰지 않는다. 저자들은 "가중치 공유 + 과제에 맞춘 자기 보정 모듈"이라는 구성이 다른 과제의 가속으로 이전될 수 있다고 쓰고, 결론의 Broader Impacts에서도 다른 저수준 비전 문제로의 확장 가능성을 언급한다. 본문 실험은 저조도 향상과, 그 결과를 입력으로 쓰는 얼굴 검출·야간 분할에 한정된다.

주장마다 근거의 성격이 다르다. 추론 비용이 작다는 주장은 표 1·4의 측정값이 직접 뒷받침한다. 단계 출력이 하나로 수렴한다는 주장은 Fig. 3의 t-SNE 분포로, 조명 학습 방식별 효과는 Fig. 13의 시각 비교로 제시된다. 본문의 표에는 자기 보정 모듈 없이 학습한 단일 블록의 화질 지표나 단계 출력 사이의 거리 수치가 없어서, 모듈의 기여를 표 1·3과 같은 지표로 비교할 수는 없다. 모델 무관 일반성은 RUAS 한 모델을 LSRW 한 데이터셋에서 비교한 표 2에 기대므로, 다른 조명 기반 네트워크나 다른 과제로의 이전은 이 논문의 실험이 다루는 범위 밖이다.
