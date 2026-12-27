---
title: "Data-Constrained Language Model Pretraining: Improved Regularization and Scaling Laws"
seo_title: "MIR 논문 리뷰: 데이터가 부족한 사전학습과 스케일링 법칙"
date: 2026-12-25 10:00:00 +0900
permalink: /posts/data-constrained-language-model-pretraining-impr/
categories:
  - AI
  - Paper Review
tags: [paper-review, scaling-laws, pretraining, regularization, data-efficiency]
description: "고유 데이터가 고정된 다중 에폭 사전학습에서, 마스킹한 입력에 보조 next-token 손실을 거는 MIR이 강한 weight decay 위에서도 검증 손실을 낮춘다. 모델 크기와 고유 데이터 크기를 결합한 SoftQ 법칙은 Chinchilla보다 잘 맞고, MIR의 이득을 200M~400M 고유 토큰에서 고유 데이터 약 1.3배로 환산한다."
related: [scaling-laws-for-neural-language-models, bert-pre-training-of-deep-bidirectional-transfor, llada]
paper:
  authors: "Zhiwei Xu, Shihao Wu, Hanseul Cho, Wei Hu, Yixin Wang"
  venue: "NeurIPS 2026"
  presentation: "Poster"
  institutions: ["University of Michigan", "KAIST"]
  arxiv: "https://arxiv.org/abs/2606.06888"
  code: "https://github.com/yixinw-lab/dc_pretrain"
---

언어모델 학습 연산은 자연어 데이터 공급보다 빠르게 늘고 있다. 그래서 유한한 말뭉치를 여러 에폭 반복하는 데이터 제약·연산 과잉(data-constrained, compute-rich) 영역의 사전학습이 점점 중요해지고 있다. 이 논문은 이 영역을 정규화와 스케일링 법칙 두 축에서 다룬다. 정규화 축에서는 마스킹 확산 언어모델(masked diffusion language model, dLLM)의 무작위 마스킹을 자기회귀(autoregressive, AR) 학습의 보조 손실로만 붙이는 masked-input regularization(MIR)을 제안하고, 강한 weight decay 위에서도 검증 손실이 더 내려가는지 확인한다. 스케일링 축에서는 모델 크기와 고유 데이터 크기를 결합한 SoftQ 법칙을 제안하고, 이 법칙으로 MIR의 이득을 200M~400M 고유 토큰 구간에서 고유 데이터 약 1.3배로 환산한다.

## 고유 토큰 수가 고정되고 연산만 늘어나는 사전학습

고전적 스케일링 법칙([Kaplan et al., 2020](/posts/scaling-laws-for-neural-language-models/); Hoffmann et al., 2022)은 고정된 학습 연산 $C$를 파라미터 수 $N$과 학습 토큰 수 $D$에 어떻게 나눌지를 다룬다. 밀집 decoder-only transformer의 학습 연산은 $C(N,D)\approx 6ND$이다. Chinchilla식 접근은 $\hat L(N,D)=E+AN^{-\alpha}+BD^{-\beta}$ 위에서 이 제약을 만족하는 최소 손실 지점을 고른다. 이 틀은 처리한 토큰을 매번 새 표본으로 취급하므로, 새 토큰 $D$개와 유한한 말뭉치를 반복해서 채운 $D$개를 구별하지 않는다.

논문은 고유 토큰 수 $U$와 에폭 수 $N_E$를 분리해 $D=UN_E$로 쓴다. 이 영역에서는 $U$가 고정되거나 상한을 갖고 $C$에는 제한이 없다. 따라서 늘어난 연산은 에폭 증가, 모델 확대, 정규화 변경에 쓰인다. 저자들은 모델링 대상을 하이퍼파라미터에 대한 하한(infimum)으로 정의한다.

$$
L^\star(N,U)=\inf_{h\in\mathcal H} L_{\mathrm{eval}}(N,U;h)
$$

$h$는 에폭 수, 학습률 스케줄, weight decay, 기타 정규화 선택을 포함한다. $D=UN_E(h)$는 개별 실행의 연산량을 정할 뿐, $L^\star$를 정의하는 제약은 아니다. 따라서 모델링 대상은 $(N,U)$ 평면 위의 최적 손실 곡면이며, 곡면의 점 하나를 얻으려면 그 칸에서 하이퍼파라미터를 다시 탐색해야 한다. 뒤의 실험 격자에서 셀마다 (에폭, weight decay, 학습률)을 따로 고르는 절차가 이 정의를 근사하는 방법이다.

선행 연구는 이 영역을 두 갈래로 다뤘다. Muennighoff et al. [2023]은 weight decay를 0.1로 고정한 채 데이터 반복 횟수를 조정하고, 반복 횟수와 초과 파라미터에 따라 포화하는 유효 자원(effective resources)으로 스케일링 법칙을 세웠다. Kim et al. [2026a]는 이 영역에서 과적합을 막는 데 큰 weight decay가 결정적이라는 점을 보였다. 한편 Ni et al. [2025]와 Prabhudesai et al. [2025]는 두 모델 모두 weight decay 0.1을 쓴 동일 하이퍼파라미터에서 dLLM이 AR보다 낮은 검증 손실을 낸다고 보고했다. 이 결과는 무작위 마스킹 자체가 정규화로 작동할 수 있음을 시사하지만, 그 비교는 마스킹 효과와 정규화 강도를 분리하지 않았다. 논문의 두 질문은 여기서 나온다. 마스킹과 weight decay는 서로 어떻게 상호작용하는가. 그리고 고유 데이터가 묶인 영역의 손실 곡면은 어떤 법칙으로 기술되는가.

## weight decay를 dLLM에 옮기면 좁혀지는 AR–dLLM 격차

학습 데이터 $\{x_i\}_{i=1}^n$의 각 표본은 길이 $T$의 수열 $x_i=[x_{i,0},\dots,x_{i,T-1}]$이다. AR 목적은 $\mathcal L_{\mathrm{NTP}}=-\frac{1}{nT}\sum_{i=1}^n\sum_{t=0}^{T-1}\log p_\theta(x_{i,t}\mid x_{i,<t})$이다. dLLM은 수열마다 마스크 비율 $r_i\sim\mathrm{Unif}(0,1]$을 뽑는다. 위치 $t$마다 $\mathrm{Bern}(r_i)$로 마스킹 여부를 정하고, 마스킹된 위치의 원래 토큰만 예측한다.

$$
-\frac{1}{nT}\sum_{i=1}^{n}\Big[\frac{1}{r_i}\sum_{t=0}^{T-1}\mathbb I(\tilde x_{i,t}=\mathrm{MASK})\log p_\theta(x_{i,t}\mid \tilde x_i)\Big]
$$

AR은 접두사 $x_{i,<t}$만 보고 다음 토큰을 맞히고, dLLM은 마스킹된 수열 $\tilde x_i$ 전체를 보고 가려진 토큰을 맞힌다. 마스킹되는 위치 수의 기댓값은 $r_iT$이다. 따라서 $1/r_i$는 마스크 비율과 무관하게 수열마다 합산되는 항 수의 기댓값을 $T$로 맞추는 가중치로 읽을 수 있다. 저자들은 dLLM의 검증 손실이 음의 증거 하한(negative ELBO), 곧 음의 로그우도(NLL)의 상한이고 AR의 검증 손실은 정확한 NLL이라는 점도 짚는다. 같은 축에 놓았을 때 dLLM 수치가 약간 높더라도 더 나쁜 모델이라고 결론 내릴 수 없다.

실험은 DCLM 고유 토큰 100M에서 140M·257M·664M 세 크기에 다음 네 레시피를 비교한다.

- Multi-epoch AR: weight decay 0.1에서 에폭만 조정한다. 최적 에폭은 140M 16, 257M 8, 664M 32다.
- Multi-epoch dLLM: Prabhudesai et al. [2025] 설정을 따른다. weight decay 0.1, 140M은 800 에폭, 257M·664M은 500 에폭이다.
- Strongly Regularized AR: Kim et al. [2026a]를 따라 에폭·학습률·weight decay를 함께 조정한다.
- Strongly Regularized dLLM: AR에서 조정한 weight decay만 가져오고, 나머지는 Prabhudesai et al. [2025] 기본값을 유지한다.

AR은 마지막 스텝의 검증 손실을, dLLM은 에폭별 검증 손실 중 최솟값을 보고한다.

| 레시피 | 140M | 257M | 664M |
|---|---|---|---|
| Multi-Epoch dLLM | 3.646694 | 3.602763 | 3.680272 |
| Multi-Epoch AR | 3.945268 | 3.879782 | 3.821800 |
| Strongly Regularized dLLM | 3.579445 | 3.483598 | 3.387994 |
| Strongly Regularized AR | 3.471395 | 3.422107 | 3.367138 |

_DCLM 100M 검증 손실(논문 Table 4에서 네 레시피 행만 옮겼다). AR 계열은 마지막 스텝, dLLM 계열은 에폭별 최솟값이다._

weight decay 0.1에서는 257M 기준 dLLM 3.60이 multi-epoch AR 3.88보다 낮아 선행 보고가 재현된다. 큰 weight decay를 쓰면 AR은 3.42로, 같은 weight decay를 옮긴 dLLM은 3.48로 둘 다 크게 내려간다. 저자들은 세 크기 모두에서 두 강한 정규화 레시피의 손실이 비슷하다고 본다. weight decay 0.1의 dLLM은 664M에서 3.680272로 257M의 3.602763보다 오히려 높다. 이와 달리 weight decay를 키운 dLLM은 3.579445, 3.483598, 3.387994로 크기를 따라 내려간다. 저자들은 이 결과를 근거로, 앞서 보고된 AR–dLLM 격차의 상당 부분이 AR 쪽 정규화 부족으로 설명된다고 해석한다.

이 해석에는 비교 조건이 함께 걸려 있다. dLLM은 에폭별 최솟값을 보고하므로 선택 규칙은 dLLM에 유리하다. 반대로 앞서 본 대로 dLLM 검증 손실은 NLL의 상한이라, 수치는 dLLM에 불리한 쪽으로 기운다. 강한 정규화 dLLM은 weight decay 외의 하이퍼파라미터를 다시 조정하지 않았다. 따라서 "격차의 상당 부분이 AR 정규화 부족으로 설명된다"는 결론은 이 조건 아래의 해석이다. 저자들은 약하게 정규화된 AR이 반복 에폭에서 무너지는 것과 달리 dLLM은 그렇지 않다는 점에 주목해, 무작위 입력 마스킹이 그 자체로 암묵적 정규화라는 가설을 세운다. 그리고 이 신호가 강한 weight decay 위의 AR 학습에서도 추가 이득을 주는지 묻는다.

![DCLM 100M, 257M 모델에서 네 레시피의 스텝별 검증 손실](/assets/img/posts/data-constrained-language-model-pretraining-impr/figure2.png){: w="450" }
_그림 1. 257M 모델의 스텝별 검증 손실(논문 Figure 2). 큰 weight decay가 다중 에폭 AR과 dLLM을 모두 개선하고, 둘 다 강하게 정규화하면 손실이 비슷해진다._

## 마스킹한 복사본에 next-token 손실을 한 번 더 거는 MIR

MIR은 dLLM의 무작위 마스킹을 가져오되 아키텍처와 디코딩은 AR 그대로 둔다. 입력 수열 $x$마다 마스크 비율 $r\sim\mathrm{Unif}(r_{\min},r_{\max})$을 뽑는다. 각 위치 $t\in[0,T-1]$에서는 성공 확률 $r$인 Bernoulli 변수로 $x_t$를 특수 토큰 [MASK]로 바꿀지 정한다. 이렇게 얻은 수열을 $\tilde x$라 하면 학습 손실은 다음과 같다.

$$
\mathcal L=\mathcal L_{\mathrm{NTP}}(x)+\lambda\,\mathcal L_{\mathrm{NTP}}(\tilde x)
$$

첫 항은 표준 AR 목적 그대로다. 둘째 항은 같은 인과적(causal) 모델이 일부 토큰이 가려진 접두사로 next-token 예측을 하게 만든다. $\lambda$는 보조 손실의 세기다. 청정 손실의 가중치를 줄이지 않고 보조 항을 더하는 형태이므로 $\lambda\to0$이면 기준선 AR로 돌아간다. 저자들은 청정 항의 가중치를 함께 줄이는 볼록 결합 $(1-\lambda)\mathcal L_{\mathrm{NTP}}(x)+\lambda\mathcal L_{\mathrm{NTP}}(\tilde x)$도 시험했지만, 덧셈형보다 성능이 약간 나빴다고 보고한다. 선택된 값은 $r_{\min}=0$, $r_{\max}=0.5$, $\lambda=0.4$이다. 이 값은 1.4B 모델과 DCLM 100M에서 마스크 비율 구간(0–0.25, 0–0.5, 0–0.75, 0–0.99, 0.25–0.5)과 보조 계수(0.1~1)의 조합을 비교해 얻었다. 논문 Figure 5의 히트맵에는 5×6 격자 중 18개 조합이 채워져 있다. 가장 낮은 검증 손실은 0–0.5 구간·$\lambda=0.4$의 3.308이고 0.25–0.5 구간·$\lambda=0.4$가 3.309로 뒤를 이으며, 가장 높은 값은 0–0.99 구간·$\lambda=1$의 3.353이다. 저자들은 이 조합을 기준선 AR의 셀별로 조정된 (에폭, weight decay, 학습률)과 dropout 0.1 위에 얹는다.

| | dLLM | MIR |
|---|---|---|
| 마스크 비율 | $r_i\sim\mathrm{Unif}(0,1]$ | $r\sim\mathrm{Unif}(r_{\min},r_{\max})$, 선택값 $(0,0.5)$ |
| 예측 방식 | 마스킹된 위치의 원래 토큰을 $\tilde x_i$ 전체로 예측 | 인과적 접두사로 next-token 예측 |
| 비율 가중 | $1/r_i$ | 식에 없음 |
| 청정 입력 손실 | 목적식에 없음 | $\mathcal L_{\mathrm{NTP}}(x)$를 그대로 유지 |

비용은 학습 쪽에만 붙는다. 배치마다 청정 수열과 마스킹 수열에 대해 두 번 순전파해야 하므로 스텝당 학습 연산이 늘어난다. 저자들은 MIR을 연산 효율 기법이 아닌 데이터 효율 기법으로 위치시킨다. 고정된 고유 데이터에서 추가 연산으로 손실을 낮추는 방법이라는 뜻이다. 아키텍처는 바뀌지 않고 추론은 표준 AR 디코딩 그대로다. 어휘에는 [MASK] 토큰 하나만 추가된다(GPT-2 토크나이저에 하나를 더해 어휘 크기 50258).

정의를 그대로 학습 스텝으로 옮기면 다음 의사코드가 된다.

```python
# x: [B, T] 토큰 id (본 실험의 수열 길이 T = 2048)
# MASK_ID: GPT-2 어휘에 추가한 [MASK] 토큰 id
def mir_loss(model, x, r_min=0.0, r_max=0.5, lam=0.4):
    B, T = x.shape
    r = uniform(r_min, r_max, shape=(B, 1))      # 수열마다 마스크 비율 하나
    m = bernoulli(prob=r, shape=(B, T))          # 위치마다 독립, 성공 확률 r
    x_tilde = where(m, MASK_ID, x)
    loss_clean = ntp_loss(model, x)              # 순전파 1: 표준 next-token 손실
    loss_masked = ntp_loss(model, x_tilde)       # 순전파 2: 마스킹된 입력
    return loss_clean + lam * loss_masked
```

구현에서 정해야 할 지점은 `ntp_loss(model, x_tilde)`의 정답 토큰을 $x$와 $\tilde x$ 중 어디서 가져오느냐다. $\mathcal L_{\mathrm{NTP}}(\tilde x)$라는 표기만으로는 둘이 구분되지 않는다. 논문은 MIR을 "randomly masked inputs"에 대한 next-token 손실, 곧 마스킹을 학습 중 입력 교란으로만 쓰는 방법으로 설명하고, 뒤의 토이 모델에서도 마스킹은 입력 점수에만 걸리고 정답 $Y$는 그대로 남는다. 이 서술은 정답을 원래 $x$에서 가져오는 쪽에 가깝지만, 확정하려면 공개 코드를 확인해야 한다.

계보로 보면 MIR은 마스킹·노이즈 목적의 오래된 흐름 위에 있다. [BERT](/posts/bert-pre-training-of-deep-bidirectional-transfor/)는 양방향 표현 학습에 masked language modeling을 썼고, BART와 T5는 span 복원과 span corruption을 주 사전학습 과제로 삼았다. 이들은 decoder-only AR과 비교해 아키텍처나 추론 인터페이스를 바꾸는 경우가 많다. MIR은 인과적 목적과 AR 디코딩을 유지하고 마스킹을 보조 입력 교란으로만 쓴다. 이 점에서 시퀀스 모델링의 token dropout [Zhang et al., 2020], 입력 일부를 가린 뒤 next-token 예측을 하는 Mask-Enhanced Autoregressive Prediction [Zhuang et al., 2025], 저엔트로피 토큰을 가려 제한된 도메인 데이터의 다중 에폭 학습을 정규화한 연구 [Wang et al., 2025]에 가깝다. 가장 가까운 Gao et al. [2025]는 0.6B 모델에서 강한 정규화(weight decay 0.5, MLP dropout 0.1)와 dLLM식 입력이 각각 따로 AR을 dLLM 수준으로 끌어올린다고 보고했다. 이 논문은 두 요인을 서로 대체하는 선택지로 보지 않고, weight decay를 강하게 건 상태에서 마스킹이 추가 이득을 주는지를 묻는다.

## 기억 용량이 커질수록 일반화 계수가 0으로 꺼지는 토이 모델

학습 표본을 맥락 고유 성분만으로 외울 수 있다면, 모델이 일반화 가능한 특징을 배울 이유가 사라진다. 부록 C는 이 상황만 떼어 낸 토이 모델을 세우고, 마스킹이 그 퇴화를 막는다는 것을 보인다. 저자들은 이 모델이 transformer 사전학습 전체를 모사하려는 것이 아니라고 밝힌다.

| 기호 | 의미 |
|---|---|
| $C_i$ | 표본을 식별하는 맥락 고유 성분. 기억(memorization)을 가능하게 하며, 검증 표본에서는 보지 못한 값이다 |
| $S_i\in\mathbb R^d$, $\lVert S_i\rVert_2\le B$ | 검증 분포와 공유되는 일반화 가능 성분 |
| $Y_i\in\{-1,+1\}$ | 예측할 출력 토큰(단순화를 위한 이진 출력) |
| $\phi_i=\phi_m(C_i)\in\mathbb R^m$ | 크기 $m$ 모델의 기억 특징. $\Phi_m\in\mathbb R^{n\times m}$, $G_m=\Phi_m\Phi_m^\top$ |
| $w\in\mathbb R^m$, $b\in\mathbb R^d$ | 기억 성분 계수, 일반화 성분 계수 |
| $\mu=\mathbb E[YS]$, $\Sigma=\mathbb E[SS^\top]$ | 모집단 신호($\mu\ne0$). $\hat\mu,\hat\Sigma$는 학습 집합 평균 |
| $\mathbf S\in\mathbb R^{n\times d}$, $Y\in\mathbb R^n$ | $i$번째 행이 $S_i^\top$인 행렬, 출력 벡터 |
| $V_{C,i},V_{S,i}\in\{0,1\}$ | $r$이 주어졌을 때 서로 독립이고 보일 확률이 $1-r$인 가시성 지표 |

예측 점수는 $\theta_i=\phi_i^\top w+b^\top S_i$이고, 마스킹을 거친 점수는 $V_{C,i}\phi_i^\top w+V_{S,i}b^\top S_i$다. 마스킹은 기억 성분이나 일반화 성분 중 하나만 가릴 수도, 둘 다 가릴 수도, 아무것도 가리지 않을 수도 있다. 손실 $\ell$은 제곱 손실 $\ell_{\mathrm{sq}}(y,\theta)=\frac12(y-\theta)^2$과 로지스틱 손실 $\ell_{\log}(y,\theta)=\log(1+e^{-y\theta})$ 두 가지를 다룬다.

$$
\hat J^{(m)}_{\ell,\mathrm{clean}}(w,b)=\frac1n\sum_{i=1}^n\ell\big(Y_i,\phi_i^\top w+b^\top S_i\big)+\frac{\rho_w}{2n}\|w\|_2^2+\frac{\rho_b}{2}\|b\|_2^2
$$

$$
\hat J^{(m)}_{\ell,\mathrm{MIR}}(w,b)=\hat J^{(m)}_{\ell,\mathrm{clean}}(w,b)+\frac{\lambda}{n}\sum_{i=1}^n\mathbb E_M\Big[\ell\big(Y_i,V_{C,i}\phi_i^\top w+V_{S,i}b^\top S_i\big)\Big]
$$

MIR 목적은 실제 MIR의 $\mathcal L_{\mathrm{NTP}}(x)+\lambda\mathcal L_{\mathrm{NTP}}(\tilde x)$ 구조를 그대로 옮긴 꼴이다. 가정 C.3은 모든 $m$에서 $G_m\succ0$이고 $a_m:=\lambda_{\min}(G_m)\to\infty$라고 둔다. 표본 수 $n$은 고정된 채 기억 성분의 용량만 커지는 상황, 곧 데이터 제약·연산 과잉 영역을 이렇게 옮긴 것이다.

> 이 절의 $\alpha,\beta$는 마스킹 기대 가중치, $B$는 $\|S_i\|_2$의 상한, $\rho_w,\rho_b$는 ridge 계수, $\lambda_j$는 $\Sigma$의 고윳값이다. 스케일링 법칙에 나오는 $\alpha,\beta,B,\rho$와는 관계가 없다.
{: .prompt-info }

증명 전체를 끌고 가는 치환은 $u:=\Phi_m w\in\mathbb R^n$이다. $G_m\succ0$이면 모든 $u$를 표현할 수 있다. 같은 $u$를 만드는 $w$ 중 노름이 가장 작은 것은 $w^\star=\Phi_m^\top G_m^{-1}u$이고, $\min_{w:\Phi_m w=u}\|w\|_2^2=u^\top G_m^{-1}u$다. 따라서 $(w,b)$ 최적화는 $(u,b)$ 최적화와 같아지고, 벌점은 $\frac{\rho_w}{2n}u^\top G_m^{-1}u$가 된다. $m$차원 계수를 학습 표본 $n$개 위의 점수 벡터로 바꾸면 모델 크기는 $G_m$의 고윳값으로만 남는다. 가정 C.3에서 $\|G_m^{-1}\|_{\mathrm{op}}\le1/a_m\to0$이므로, 어떤 학습 점수 벡터든 거의 공짜로 만들 수 있게 된다.

청정 제곱 손실에서 $b$를 고정하고 $u$에 대한 1계 조건을 풀면 $u^\star(b)=(G_m+\rho_wI_n)^{-1}G_m(Y-\mathbf Sb)$를 얻는다. 이를 대입하면 다음 목적이 남는다.

$$
\frac{1}{2n}(Y-\mathbf Sb)^\top T_m(Y-\mathbf Sb)+\frac{\rho_b}{2}\|b\|_2^2,\qquad T_m:=\rho_w(G_m+\rho_wI_n)^{-1}
$$

$T_m$의 고윳값은 $\rho_w/(\lambda_j(G_m)+\rho_w)$이므로 $\|T_m\|_{\mathrm{op}}\le\rho_w/(a_m+\rho_w)\to0$이다. 학습 데이터가 $b$를 당기는 항이 사라지고 ridge 항만 남으므로 $b^{(m)}_{\mathrm{clean,sq}}\to0$이다. 로지스틱 손실에서도 $\tau_m\to\infty$, $\tau_m^2/a_m\to0$인 $\tau_m$을 골라 $u=\tau_mY$로 두면 같은 결론이 나온다. 모든 마진이 커지는 동안 벌점은 0으로 가므로 청정 목적의 최솟값이 0으로 수렴하기 때문이다.

MIR은 네 가지 가시성 경우의 기댓값을 더한다. 정의 C.2에서 $V_{C,i}$와 $V_{S,i}$는 $r$이 주어졌을 때 독립이고 보일 확률이 $1-r$이다. 따라서 $r$에 대해 평균한 각 경우의 확률과 그 경우의 잔차는 다음과 같다.

| $V_C$ | $V_S$ | 확률 | 잔차 |
|---|---|---|---|
| 1 | 1 | $h=\mathbb E[(1-r)^2]$ | $Y-u-\mathbf Sb$ |
| 0 | 1 | $q=\mathbb E[r(1-r)]$ | $Y-\mathbf Sb$ |
| 1 | 0 | $q$ | $Y-u$ |
| 0 | 0 | $s_0=\mathbb E[r^2]$ | $Y$ (상수) |

청정 항(가중치 1)은 첫 행과 잔차가 같다. 그래서 $\alpha:=1+\lambda h$, $\beta:=\lambda q$, $\delta:=\alpha+\beta$로 묶으면, 상수 $\lambda s_0(2n)^{-1}\|Y\|_2^2$를 제외한 MIR 제곱 손실 목적은 다음과 같다.

$$
\frac{\alpha}{2n}\|Y-u-\mathbf Sb\|_2^2+\frac{\beta}{2n}\|Y-\mathbf Sb\|_2^2+\frac{\beta}{2n}\|Y-u\|_2^2+\frac{\rho_w}{2n}u^\top G_m^{-1}u+\frac{\rho_b}{2}\|b\|_2^2
$$

위 표의 확률은 정의에서 바로 계산한 값이고, 논문이 적은 네 경우 목적식의 가중치와 일치한다. 정리 C.4는 $\beta>0$일 때 $m\to\infty$에서 다음이 성립한다고 말한다.

$$
b^{(m)}_{\mathrm{MIR,sq}}\to\bar b_{\mathrm{sq}}:=\beta\big(\rho_bI_d+\eta\hat\Sigma\big)^{-1}\hat\mu,\qquad \eta:=\delta-\frac{\alpha^2}{\delta}=\frac{\beta(\delta+\alpha)}{\delta}
$$

또 $\hat\mu\ne0$이면 $\hat\mu^\top\bar b_{\mathrm{sq}}>0$이다. 논문은 $M_m:=(\delta I_n+\rho_wG_m^{-1})^{-1}\to\delta^{-1}I_n$을 써서 이를 증명한다.

같은 극한을 더 직접 읽는 계산도 가능하다. 극한에서 $u$의 벌점이 사라진다고 보고, 위 목적에서 $u$를 벌점 없이 먼저 최소화해 보자. 이는 증명이 아니라 결과의 구조를 보기 위한 계산이다. $\alpha\|Y-u-\mathbf Sb\|^2+\beta\|Y-u\|^2$의 최소점은 $u=Y-\frac{\alpha}{\delta}\mathbf Sb$이고, 남는 값은 $\frac{\alpha\beta}{\delta}\|\mathbf Sb\|^2$이다. 따라서 $b$에 대한 목적은 다음이 된다.

$$
\frac{1}{2n}\Big[\frac{\alpha\beta}{\delta}\|\mathbf Sb\|_2^2+\beta\|Y-\mathbf Sb\|_2^2\Big]+\frac{\rho_b}{2}\|b\|_2^2
$$

기울기를 0으로 두면 $\big(\rho_bI_d+(\beta+\alpha\beta/\delta)\hat\Sigma\big)b=\beta\hat\mu$이고, $\beta+\alpha\beta/\delta=\beta(\delta+\alpha)/\delta=\eta$이므로 $\bar b_{\mathrm{sq}}$와 같다. 이 계산은 각 항의 역할을 분명히 보여 준다. '둘 다 보이는' 경우와 '기억 성분만 보이는' 경우에서는 $u$가 잔차를 흡수하고, $b$에는 $\frac{\alpha\beta}{\delta}\|\mathbf Sb\|^2$라는 수축 항만 남는다. $b$를 $\hat\mu$ 쪽으로 당기는 항은 '기억 성분은 가려지고 일반화 성분은 보이는' 경우의 $\beta\|Y-\mathbf Sb\|^2$뿐이다. 그 가중치 $\beta=\lambda\,\mathbb E[r(1-r)]$는 마스크 비율이 항상 0이거나 항상 1이면 사라진다. 로지스틱 손실에서도 MIR 계수는 $\beta\frac1n\sum_i\log(1+\exp(-Y_ib^\top S_i))+\frac{\rho_b}{2}\|b\|_2^2$의 유일한 최소점 $\bar b_{\log}$로 수렴하고, $\|\bar b_{\log}\|_2\le\beta B/\rho_b$다. 이 극한 목적에도 기억 성분이 가려진 경우의 손실만 가중치 $\beta$로 남는다.

검증 쪽에서는 가정 C.5가 $\phi_m(C_{\mathrm{val}})=0$으로 둔다. 학습 집합에서 배운 기억 특징이 보지 못한 검증 표본으로는 넘어가지 않는다는 뜻이다. 저자들은 이 가정이 검증 텍스트에 학습 텍스트와 관련된 패턴이 없다는 뜻이 아니라고 덧붙인다. 검증 예측은 $b^\top S$에만 의존하고, $Y^2=1$이므로 제곱 위험은 $R_{\mathrm{sq}}(b)=1-2\mu^\top b+b^\top\Sigma b$다. 청정 계수는 0으로 가므로 MIR이 이기려면 $2\mu^\top\bar b_{\mathrm{sq}}-\bar b_{\mathrm{sq}}^\top\Sigma\bar b_{\mathrm{sq}}>0$이면 된다. 정리 C.6은 이 조건에서 충분히 큰 $m$일 때 MIR의 검증 위험이 더 낮다고 말한다. $\hat\mu=\mu$, $\hat\Sigma=\Sigma$이면 $\bar b_{\mathrm{sq}}^\top\Sigma\bar b_{\mathrm{sq}}\le(\beta/\eta)\mu^\top\bar b_{\mathrm{sq}}$이고 $\eta>\beta$이므로 조건이 자동으로 성립한다. 로지스틱 손실의 조건은 $\mu^\top\bar b_{\log}>\frac{B^2}{4}\|\bar b_{\log}\|_2^2$이며, $\mu^\top\hat\mu>0$이면 $\beta/\rho_b$가 충분히 작을 때 성립한다. 따름정리 C.7은 Hoeffding 부등식으로 $P(\mu^\top\hat\mu>0)\ge1-\exp(-n\|\mu\|_2^2/(2B^2))$를 보여, 이 정렬 조건이 높은 확률로 성립함을 뒷받침한다.

모델 크기에 따른 이득의 증가는 정리 C.8이 단순화된 목적에서 다룬다. 이 목적은 청정 목적에 '기억 성분만 가려진' 항 $\frac{\beta}{2n}\|Y-\mathbf Sb\|_2^2$만 더한 것이다. $G_m=mI_n$, $\hat\mu=\mu$, $\hat\Sigma=\Sigma$로 두면 $T_m=t_mI_n$, $t_m=\rho_w/(m+\rho_w)$이고, 두 해는 다음과 같다.

$$
b^{(m)}_{\mathrm{clean,sq}}=t_m(\rho_bI_d+t_m\Sigma)^{-1}\mu,\qquad b^{(m)}_{\mathrm{key,sq}}=(t_m+\beta)\big(\rho_bI_d+(t_m+\beta)\Sigma\big)^{-1}\mu
$$

두 해는 같은 꼴이고 데이터 적합 가중치만 다르다. 청정 학습에서 학습 데이터가 $b$를 당기는 가중치 $t_m$은 기억 용량 $m$이 커질수록 0으로 간다. 마스킹 항은 여기에 $m$과 무관한 바닥 $\beta$를 더한다. 정리 C.8은 두 해의 위험 차이 $\Delta_{\mathrm{key},m}$이 $m$에 대해 순증가함을 보이고, 극한을 다음과 같이 준다. 여기서 $\mu_j$는 $\Sigma$의 $j$번째 고유벡터 방향의 $\mu$ 성분이다.

$$
\lim_{m\to\infty}\Delta_{\mathrm{key},m}=\sum_{\lambda_j>0}\frac{\mu_j^2}{\lambda_j}\,\frac{\kappa_j(\kappa_j+2)}{(1+\kappa_j)^2}>0,\qquad \kappa_j:=\frac{\beta\lambda_j}{\rho_b}
$$

이 극한은 더 풀어 읽을 수 있다. $\frac{\kappa(\kappa+2)}{(1+\kappa)^2}=1-\frac{1}{(1+\kappa)^2}$이다. 또 $R_{\mathrm{sq}}(0)-\min_bR_{\mathrm{sq}}(b)=\sum_{\lambda_j>0}\mu_j^2/\lambda_j$이다($\lambda_j=0$이면 $\mu_j=0$이라는 논문의 관찰을 쓴다). 따라서 극한 이득은 각 고유 방향에서 얻을 수 있는 최대 위험 감소의 $1-(1+\kappa_j)^{-2}$배다. $\beta/\rho_b$가 크거나 고윳값 $\lambda_j$가 큰 방향일수록 $\kappa_j$가 커져 최적에 가까워진다.

결론의 범위는 가정에 묶여 있다. 정리 C.6의 개선은 조건을 만족할 때 충분히 큰 $m$에서만 성립한다. 크기에 따른 단조 증가는 전체 MIR 목적이 아니라 단순화 목적에서 증명되며, 저자들도 이 점을 명시한다. 저자들은 $G_m=mI_n$이 필요 이상으로 강한 등방성 이상화라고 밝힌다. 고윳값이 커지는 일반 Gram 행렬에서도 비슷한 결론이 나온다는 점은 서술로 언급된다. 청정 계수가 정확히 0으로 가는 극단도 기억 메커니즘을 분리하기 위한 장치로 보는 편이 맞다.

## DCLM과 Stack-V2의 100M 고유 토큰에서 MIR이 낮춘 검증 손실

모델은 QK norm과 전역·지역 self-attention을 번갈아 쓰는 Llama 계열 decoder-only transformer다. 크기는 $\mathrm{ScalingLadder}(k)=(kW_1,kL_1,S_1,B_1)$로 정한다. $W_1=1024$와 $L_1=12$는 $k=1$일 때의 임베딩 차원과 층 수, $S_1=2048$은 수열 길이, $B_1=128$은 전체 배치 크기이며, $k\in\{0.5,0.75,1,1.5,2\}$다. head 차원은 64로 고정되고, 층은 6~24개, 임베딩 차원은 512~2048로 커진다. 파라미터 수는 71,965,952에서 1,439,273,984까지이며, 본문에서는 72M~1.4B로 부른다.

최적화는 AdamW($\beta_1=0.9$, $\beta_2=0.95$, $\epsilon=10^{-8}$)다. 학습률 스케줄은 전체 스텝의 1% 선형 warmup과 10% warmdown을 쓰는 WSD(warmup-stable-decay)이고, dropout은 0.1이다. 저자들은 표준 AR에서 WSD가 cosine annealing보다 시험한 모든 크기에서 나았다고 보고한다. 두 데이터 모두 고유 사전학습 토큰은 100M이고 검증용으로 10M을 따로 둔다. 하이퍼파라미터는 DCLM에서만 조정하고 Stack-V2에는 그대로 옮겨, 코드 위주 데이터에서도 MIR 이득이 남는지 본다. 두 레시피의 차이는 보조 손실 하나뿐이고, 아키텍처·옵티마이저·셀별로 조정한 (에폭, weight decay, 학습률)은 같다.

DCLM 100M에서 MIR은 72M부터 1.4B까지 모든 크기, 대응하는 모든 시드(다섯 개)에서 검증 손실을 낮췄다. 1.4B에서는 평균 검증 손실이 3.347에서 3.317로 내려갔다. 평균 이득은 72M에서 약 0.006, 가장 큰 두 모델에서 약 0.03으로 커진다. 저자들은 이 추세가 과대 파라미터화된 모델일수록 마스킹 정규화의 이득이 크다는 토이 모델의 예측과 정성적으로 맞는다고 해석한다.

![DCLM 100M에서 기준선과 MIR의 검증 손실, 그리고 고유 데이터 예산 간 손실 격차](/assets/img/posts/data-constrained-language-model-pretraining-impr/figure1.png){: w="700" }
_그림 2. 왼쪽은 DCLM 100M에서 강한 정규화 기준선과 MIR의 검증 손실(다섯 시드 평균 ± 1 표준편차), 오른쪽은 고유 데이터 100M·200M·300M과 400M 사이의 손실 격차를 모델 크기에 따라 그린 것이다(논문 Figure 1). 오른쪽은 스케일링 법칙 절에서 다시 읽는다._

| 데이터 | 레시피 | 72M | 140M | 257M | 664M | 1.4B |
|---|---|---|---|---|---|---|
| DCLM (seed 42) | Single-epoch | 4.866105 | 4.960820 | 5.025738 | 5.019738 | 5.302995 |
| DCLM (seed 42) | 강한 정규화 기준선 | 3.615903 | 3.471395 | 3.422107 | 3.367138 | 3.339578 |
| DCLM (seed 42) | MIR | 3.613621 | 3.468458 | 3.404833 | 3.332668 | 3.308170 |
| Stack-V2 | 강한 정규화 기준선 | 1.064 | 1.020 | 1.005 | 0.996 | 0.983 |
| Stack-V2 | MIR | 1.054 | 1.012 | 0.985 | 0.988 | 0.967 |

_100M 고유 토큰에서의 검증 손실(논문 Table 7·8). DCLM 행은 seed 42 단일 실행의 최저 평가 손실이며, 위 문단의 다섯 시드 평균과는 다른 값이다._

단일 에폭 학습은 모든 크기에서 4.866105~5.302995에 머물러, 같은 고유 데이터를 여러 에폭 반복하고 강하게 정규화한 기준선(3.339578~3.615903)과 큰 차이가 난다. 이 설정에서는 반복 학습과 정규화 조정에서 오는 차이가 MIR이 더하는 차이보다 훨씬 크다. Stack-V2에서는 MIR이 다섯 크기 모두에서 손실을 낮췄고, 절대 이득은 0.008에서 0.020 사이다. 다만 257M에서는 1.005에서 0.985로, 664M에서는 0.996에서 0.988로 내려가, DCLM 다섯 시드 평균에서 보인 것처럼 이득이 크기를 따라 커지는 추세는 Stack-V2에서 뚜렷하지 않다.

## 흔한 토큰 앞의 낯선 접두사에서 생긴 이득과 1.4B zero-shot 결과

저자들은 검증 손실 이득이 어디서 나오는지 보기 위해 1.4B 기준선과 1.4B MIR을 10M 토큰 DCLM 평가 집합에서 위치별로 비교한다. 위치 $t$의 정답 $y_t=x_{t+1}$에 대한 NLL로 $\Delta\ell_t=\ell_{\mathrm{base}}(t)-\ell_{\mathrm{MIR}}(t)$를 정의하면, 양수는 MIR이 우세한 위치다. $|\Delta\ell_t|<1$인 중앙 영역을 빼면 $\Delta\ell_t\ge1$인 토큰이 6.61%, $\Delta\ell_t\le-1$인 토큰이 5.41%다. 기준선이 크게 이기는 위치도 적지 않다. 저자들은 전체 손실 이득이 소수 이상치에서 오지 않고 넓은 범위의 어려운 검증 토큰에서 나타난다고 정리한다.

MIR이 가장 크게 이긴 상위 0.1% 위치를 디코딩하면 62.6%가 단어·서브워드 이어 쓰기, 16.3%가 비영어 또는 음역 텍스트, 11.6%가 구두점이다. 정답 토큰은 "and", "to", "of", "is", 쉼표, 닫는 괄호처럼 흔한 토큰인 경우가 많다. 예측을 어렵게 만드는 것은 접두사 쪽이다. 비영어, 드문 이름, 혼합 문자, 깨진 단어 조각, 잡음이 많은 웹·마크업 텍스트가 여기에 해당한다. 한 예에서는 혼합 문자 고유명사 뒤의 일본어 괄호 주석 다음에 닫는 괄호 ")"가 와야 한다. MIR은 이 토큰에 0.3328을, 기준선은 $1.6\times10^{-6}$을 부여하며, 기준선은 일본어 문자열을 계속 이어 가는 쪽을 택한다. 저자들은 이 패턴이 접두사의 무관한 세부에 대한 의존을 마스킹이 줄인다는 토이 모델의 직관과 맞는다고 본다. 다만 토큰 분석은 어느 위치에서 손실이 줄었는지를 보여 줄 뿐, 맥락 고유 성분에 대한 의존이 줄었는지를 직접 측정하지는 않는다.

![1.4B 모델의 토큰별 손실 격차 꼬리 분포와 MIR이 크게 이긴 예시](/assets/img/posts/data-constrained-language-model-pretraining-impr/figure3.png){: w="700" }
_그림 3. 왼쪽은 $|\Delta\ell|<1$ 영역을 뺀 토큰별 손실 격차의 양쪽 꼬리, 오른쪽은 상위 0.1% 양의 격차 위치의 예시와 두 모델이 정답 토큰에 준 확률이다(논문 Figure 3)._

하류 과제 평가는 DCLM $U=100\mathrm{M}$으로 학습한 두 1.4B 모델을 lm-evaluation-harness로 zero-shot 평가한 것이다.

| 과제 (지표) | 무작위 추측 | 강한 정규화 기준선 | + MIR |
|---|---|---|---|
| ARC-Easy (acc_norm) | 0.2500 | 0.3805 ± 0.0100 | 0.3893 ± 0.0100 |
| BoolQ (acc) | 0.5000 | 0.4511 ± 0.0087 | 0.5529 ± 0.0087 |
| HellaSwag (acc_norm) | 0.2500 | 0.2833 ± 0.0045 | 0.2855 ± 0.0045 |
| PiQA (acc_norm) | 0.5000 | 0.5996 ± 0.0114 | 0.5985 ± 0.0114 |
| RACE (acc) | 0.2500 | 0.2689 ± 0.0137 | 0.2766 ± 0.0138 |
| SciQ (acc_norm) | 0.2500 | 0.5780 ± 0.0156 | 0.6000 ± 0.0155 |
| Lambada (acc) | ∼0.0000 | 0.2271 ± 0.0058 | 0.2261 ± 0.0058 |
| Lambada (perplexity) | N/A | 112.8966 ± 4.9091 | 106.7115 ± 4.5752 |

_1.4B, DCLM $U=100\mathrm{M}$ 모델의 zero-shot 평가(논문 Table 1). perplexity는 낮을수록 좋다._

MIR은 여덟 지표 중 여섯에서 앞선다. PiQA와 Lambada 정확도에서는 기준선이 약간 높다. BoolQ는 0.4511에서 0.5529로 10.18%p, SciQ는 0.5780에서 0.6000으로 2.20%p 올랐다. 그런데 기준선의 BoolQ 0.4511은 무작위 추측 0.5000보다 낮으므로, 이 차이를 추론 능력의 향상 폭으로 그대로 읽기는 어렵다. ARC-Easy, HellaSwag, PiQA, RACE, Lambada(acc)에서 두 모델의 차이는 각 칸에 병기된 ± 값보다 작다. 저자들도 학술 규모(1.4B, 고유 토큰 100M)라는 점에서 이 평가를 거친 능력 점검으로 본다. 그리고 BoolQ의 큰 이득과 나머지 과제의 작고 혼재된 변화를 합친 전체 패턴이 검증 손실 개선과 방향상 일치한다고 정리한다.

## 덧셈형 Chinchilla가 그리지 못하는 데이터 격차의 부채꼴

스케일링 분석을 위해 저자들은 100M에 200M, 300M, 400M 예산을 더해 $\{72\mathrm{M},140\mathrm{M},257\mathrm{M},664\mathrm{M},1.4\mathrm{B}\}\times\{100\mathrm{M},200\mathrm{M},300\mathrm{M},400\mathrm{M}\}$ 격자를 만든다. 셀마다 에폭, weight decay, 학습률을 조정해 기준선 점 20개 $\{(N,U,L)\}$을 얻는다. 작은 예산의 데이터는 큰 예산 데이터의 부분집합이고, 평가 집합은 항상 같은 DCLM 10M 토큰이다. 저자들은 최적 weight decay가 일관되게 표준값 0.1보다 훨씬 크다고 보고, Kim et al. [2026a]를 따라 이 설정을 강한 정규화 레시피로 부른다. 다만 선택된 설정표에서 72M의 300M·400M 칸은 weight decay가 0.1 그대로다. 저자들은 큰 모델일수록 적은 에폭과 강한 weight decay를 선호한다고 보고하며, 같은 모델에서는 고유 데이터가 늘수록 선택된 weight decay가 같거나 작아진다. 예컨대 1.4B는 100M에서 3.2, 200M과 300M에서 1.6, 400M에서 0.8이다. 300M 예산은 독립 탐색 없이 200M과 400M에서 선택된 설정을 후보로 물려받아 평가했다.

Chinchilla 법칙은 손실을 비환원 엔트로피, 유한 파라미터 오차, 유한 데이터 오차의 합으로 쓴다.

$$
L_{\mathrm{Ch}}(N,U)=E+\frac{A}{N^\alpha}+\frac{B}{U^\beta}\qquad(1)
$$

덧셈 구조에서는 두 예산의 격차 $L_{\mathrm{Ch}}(N,U_1)-L_{\mathrm{Ch}}(N,U_2)=B/U_1^\beta-B/U_2^\beta$가 $N$과 무관하다. 저자들의 논증은 이렇다. 모델이 충분히 작으면 두 예산 모두 모델이 활용할 수 있는 정보보다 많으므로 격차가 0에 가까워야 한다. 모델이 충분히 크면 용량이 더는 병목이 아니므로 두 예산의 정보량 차이가 손실에 드러나야 한다. 그림 2 오른쪽이 이를 직접 진단한다. 각 예산과 400M 사이의 격차는 모델 크기를 따라 대체로 부채꼴로 벌어지지만, Chinchilla는 예산마다 일정한 격차를 예측한다.

이 방향으로 먼저 나아간 법칙이 Muennighoff et al. [2023]이다. 식 (2)와 (9)는 Chinchilla의 원시 자원을 유효 크기 $N'$, $D'$로 바꾼다. 식 (10)의 $D'=U+UR_D^\star(1-\exp[-R_D/R_D^\star])$에서 반복 횟수 $R_D$(에폭 수 −1)가 커지면 유효 데이터는 $U(1+R_D^\star)$로 포화한다. 식 (11)은 식 (12)의 단일 에폭 최적 크기 $N_{\mathrm{opt}}(U)=(\alpha A/\beta B)^{1/\alpha}U^{\beta/\alpha}$를 넘는 초과 파라미터에 같은 포화를 건다. 적합할 상수는 $\{A,B,E,\alpha,\beta,R_N^\star,R_D^\star\}$ 일곱 개다. 주 비교에서는 같은 분할로 Chinchilla 상수를 먼저 적합한 뒤 고정하고, $R_N^\star$와 $R_D^\star$만 적합하는 2단계 절차를 쓴다.

## Zipf 꼬리의 기술 수에서 출발한 Quanta와 병목 경도 ρ를 더한 SoftQ

Quanta 법칙(Michaud [2026])은 next-token 예측에 이산적인 기술(quanta)이 많이 필요하고, 모델이 유용한 순서대로 기술을 익힌다고 가정한다. 부록 D가 이 유도를 정리한다. $k$번째 기술이 무작위 토큰에 필요할 확률을 Zipf 꼬리 $p_k=\frac1Zk^{-(1+\alpha)}$로 둔다(식 (15)). 토큰 하나가 주로 기술 하나에 의존하고, 기술을 익히면 그 토큰들의 손실이 일정량 줄어든다고 하자. 그러면 앞의 $n$개를 익힌 모델의 손실은 남은 꼬리 확률 $\sum_{k>n}p_k$에 비례해 줄어든다. 꼬리 합을 $\int_n^\infty x^{-(1+\alpha)}dx=n^{-\alpha}/\alpha$로 근사하면 다음을 얻는다.

$$
L(n)\approx E+Cn^{-\alpha}\qquad(17)
$$

이제 두 자원 각각이 익힐 수 있는 기술 수를 정한다. 데이터가 충분하고 기술 하나에 약 $c_N$개 파라미터가 든다면 $n_N\approx N/c_N$이고, $L(N,\infty)\approx E+A_NN^{-\alpha}$다(식 (19)). 데이터가 제한된 다중 에폭 영역에서는 같은 말뭉치를 반복해도 새로운 희귀 기술이 생기지 않는다고 본다. $k$번째 기술을 익히는 데 그 기술을 쓰는 고유 토큰이 최소 $\tau$개 필요하다고 하면, 마지막으로 익힐 수 있는 기술은 $Up_{n_U}\approx\tau$를 만족한다(식 (21)). 이로부터 $n_U\approx(U/Z\tau)^{1/(1+\alpha)}$이고 $L(\infty,U)\approx E+A_UU^{-\alpha/(1+\alpha)}$다(식 (22)~(23)). 데이터 지수 $\alpha/(1+\alpha)$는 파라미터 지수 $\alpha$보다 작다.

두 축을 합치는 방법은 이 유도만으로 하나로 정해지지 않는다. 엄격한 병목은 $n(N,U)\lesssim\min\{\gamma_NN,\gamma_UU^{1/(1+\alpha)}\}$이다(식 (25)). 적합에 쓰기 위해 이를 역기술 공간의 매끄러운 합 $n^{-1}\approx A'/N+B'/U^{1/(1+\alpha)}$로 바꾸고(식 (27)), $L-E\propto n^{-\alpha}$에 대입하면 Quanta 법칙이 된다.

$$
L_{\mathrm{Q}}(N,U)=E+\left(\frac{A}{N}+\frac{B}{U^{1/(1+\alpha)}}\right)^{\alpha}\qquad(3)
$$

SoftQ는 여기에 병목의 경도를 조절하는 $\rho$를 하나 더한다.

$$
L_{\mathrm{SoftQ}}(N,U)=E+\left(\frac{A}{N^\rho}+\frac{B}{U^{\rho/(1+\alpha)}}\right)^{\alpha/\rho}\qquad(4)
$$

$\nu_N:=A^{1/\rho}N^{-1}$, $\nu_U:=B^{1/\rho}U^{-1/(1+\alpha)}$로 두고 식 (4)를 다시 쓰면 $L-E=(\nu_N^\rho+\nu_U^\rho)^{\alpha/\rho}=\|(\nu_N,\nu_U)\|_\rho^{\,\alpha}$이다. 두 자원의 역기술 수를 $\ell_\rho$ 노름으로 합치는 꼴이다. $\rho=1$이면 식 (27)의 합, 곧 Quanta가 되고, $\rho\to\infty$이면 식 (26)의 엄격한 최댓값 병목에 가까워진다. $\rho<1$은 합보다도 완만한 전이에 해당한다. 극한도 바로 나온다. $U\to\infty$이면 $L-E=A^{\alpha/\rho}N^{-\alpha}$, $N\to\infty$이면 $L-E=B^{\alpha/\rho}U^{-\alpha/(1+\alpha)}$이다.

적합 상수는 $\{A,B,E,\alpha,\rho\}$ 다섯 개로 Chinchilla와 개수가 같다. 다만 SoftQ는 데이터 지수를 $\alpha$로부터 $\alpha/(1+\alpha)$로 고정하고, Chinchilla에서 독립 지수 $\beta$가 차지하던 자리를 결합 경도 $\rho$에 쓴다.

결합이 그림 2 오른쪽의 부채꼴을 만드는 방향은 식 (4)에서 직접 확인할 수 있다. 두 예산 $U_1<U_2$에 대해 $x=AN^{-\rho}$, $c_k=BU_k^{-\rho/(1+\alpha)}$, $p=\alpha/\rho$로 두면 격차는 $(x+c_1)^p-(x+c_2)^p$이고, $c_1>c_2$다. 이를 $x$로 미분하면 $p[(x+c_1)^{p-1}-(x+c_2)^{p-1}]$이며, $0<p<1$이면 음수다. $x$는 $N$에 대해 감소하므로 격차는 $N$이 커질수록 커진다. $N\to\infty$에서는 $B^{\alpha/\rho}(U_1^{-\alpha/(1+\alpha)}-U_2^{-\alpha/(1+\alpha)})$로 수렴하고, 작은 $N$에서는 0으로 줄어든다. 전체 격자에 적합한 식 (14)의 바깥 지수 0.17906은 이 조건을 만족한다.

## 20개 기준선 점과 외부 격자에서 SoftQ가 남긴 잔차

적합에서 $N$과 $U$는 billion 단위다. Chinchilla, Quanta, SoftQ는 Hoffmann et al. [2022]의 Approach 3 방식을 따라 로그 손실 잔차에 임계값 $10^{-3}$의 Huber 손실을 최소화한다.

$$
\min_\theta\sum_i\mathrm{Huber}_{10^{-3}}\big(\log\hat L_\theta(N_i,U_i)-\log L_i\big)\qquad(5)
$$

RMSE, MAE, RSS는 적합 후 원래 손실 척도에서 계산한다. AIC는 $n\log(\mathrm{RSS}/n)+2k$(식 (6))다. 저자들은 적합 목적이 로그 잔차의 Huber 손실이므로, 이 AIC를 정확한 가능도가 아닌 공통 요약 기준으로 읽어야 한다고 밝힌다. 비교는 세 가지 진단으로 이뤄진다. 기준선 20점 전체 적합, 100M/200M/300M으로 적합해 400M 다섯 점을 예측하는 홀드아웃, 그리고 Kim et al. [2026a]가 제공한 독립 격자의 전체 적합이다.

| 법칙 | 상수 수 $k$ | 전체 RMSE | 전체 MAE | 전체 AIC | 400M 홀드아웃 RMSE | 400M 홀드아웃 MAE | Kim et al. 격자 RMSE | Kim et al. 격자 AIC |
|---|---|---|---|---|---|---|---|---|
| Chinchilla | 5 | 0.02653 | 0.01802 | -135.18 | 0.03106 | 0.02540 | 0.04041 | -92.68 |
| Quanta | 4 | 0.01252 | 0.00889 | -167.23 | 0.01497 | 0.01207 | 0.02375 | -111.69 |
| Muennighoff | 7 | 0.02335 | 0.01713 | -136.29 | 0.03252 | 0.02711 | 0.03299 | -95.17 |
| SoftQ | 5 | 0.00801 | 0.00520 | -183.06 | 0.00595 | 0.00471 | 0.00785 | -145.10 |

_스케일링 법칙 비교(논문 Table 2). $k$를 제외한 모든 열은 낮을수록 좋다._

세 진단 모두에서 SoftQ의 오차가 가장 낮다. 400M 홀드아웃 RMSE는 Chinchilla 0.03106 대비 0.00595, 외부 격자 RMSE는 Chinchilla 0.04041 대비 0.00785다. 상수가 4개로 가장 적은 Quanta도 Chinchilla(5개)와 Muennighoff(7개)보다 낮은 오차를 낸다. 이 격자에서는 결합 형태가 상수 개수보다 큰 차이를 만든다는 해석과 양립한다. 저자들은 데이터 축 외삽을 보는 홀드아웃이 다음 절의 데이터 효율 추정에 특히 중요하다고 강조한다. 그 추정이 기준선이 MIR 점근선에 닿으려면 고유 데이터가 얼마나 더 필요한지를 묻기 때문이다.

홀드아웃 잔차(예측 − 관측)를 보면 덧셈형이 어떻게 틀리는지 드러난다. Chinchilla는 72M에서 −0.060050, 140M에서 −0.024451, 257M에서 −0.011210, 664M에서 +0.017412, 1.4B에서 +0.013857이다. 작은 모델의 손실은 낮게, 큰 모델의 손실은 높게 예측하며, Muennighoff도 같은 부호 패턴을 보인다. 잡음보다는 $N$과 무관한 격차를 강제한 데서 오는 구조적 오차로 읽힌다. SoftQ 잔차의 절댓값은 가장 큰 것이 1.4B의 0.009308이다. 다섯 크기 중 넷에서 SoftQ가 0에 가장 가깝고, 1.4B에서는 Quanta(−0.005744)가 약간 더 가깝다.

적합 상수는 데이터와 분할에 따라 크게 달라진다. DCLM 전체 격자에서 SoftQ는 $\alpha=0.1425$, $\rho=0.7961$, $E=0.3056$이다. Kim et al. 격자에서는 $\alpha=0.5905$, $\rho=1.4468$, $E=2.4360$으로, $\rho$가 1의 양쪽에 나뉜다. 100M~300M만으로 적합한 홀드아웃에서는 SoftQ의 $E$가 $1.9\times10^{-6}$, Quanta의 $E$가 $5.4\times10^{-8}$로 사실상 0이 된다. Chinchilla의 $E$도 전체 적합 2.1116에서 1.6310으로 바뀐다. 따라서 이 격자 범위는 비환원 손실 $E$를 안정적으로 묶지 못한다고 해석할 수 있다. 같은 함수 형태가 잘 맞더라도 상수를 다른 데이터나 범위로 옮겨 쓰기는 어렵다. 한편 C4에서 보정된 Muennighoff 상수를 그대로 고정한 원형 변형은 DCLM 전체 적합 RMSE 0.060257, Kim et al. 격자 RMSE 0.120231로 훨씬 나쁘다. 저자들은 기준 상수가 다른 말뭉치와 손실 척도에서 나왔기 때문에 이를 주 비교에서 제외하고 참고로만 보고한다.

![20개 기준선 점에 대한 Chinchilla와 SoftQ 적합 곡선](/assets/img/posts/data-constrained-language-model-pretraining-impr/figure6.png){: w="700" }
_그림 4. 강한 정규화 기준선 20점(점)과 적합 곡선(선). 왼쪽이 Chinchilla, 오른쪽이 SoftQ다(논문 Figure 6)._

## 무한 모델 점근선끼리 맞춘 MIR의 고유 데이터 1.3배

"MIR이 고유 데이터 몇 배의 가치인가"는 세 단계로 계산된다. 첫째, MIR도 같은 격자에서 학습하고, 예산 $U$마다 다섯 크기에 $L_{\mathrm{MIR},U}(N)=E_U+A_U/N^{\alpha_U}$를 적합해 MIR의 무한 모델 점근선 $E_U$를 얻는다. 둘째, 식 (14)의 기준선 SoftQ 법칙에서 $N\to\infty$를 취한다.

$$
L_{\mathrm{SoftQ}}(N,U)=0.30565+\big(39.2962\,N^{-0.79608}+92.4362\,U^{-0.69676}\big)^{0.17906}\qquad(14)
$$

$N$ 항이 사라지면 $E+B^{\alpha/\rho}U^{-\alpha/(1+\alpha)}$ 꼴이 남는다. 지수 $0.69676\times0.17906$이 $\alpha/(1+\alpha)$에 해당하며, 논문은 이 곡선을 $L_{\mathrm{Reg},\infty}(U)=0.30565+2.24905\,U^{-0.12476}$으로 보고한다. 셋째, $L_{\mathrm{Reg},\infty}(U_{\mathrm{eq}})=E_U$를 풀고 $U_{\mathrm{eq}}/U_{\mathrm{MIR}}$를 데이터 효율로 정의한다. 곡선이 거듭제곱 꼴이므로 해는 닫힌 형태다.

$$
U_{\mathrm{eq}}=\left(\frac{E_U-0.30565}{2.24905}\right)^{-1/0.12476}\quad(\text{billion 단위})
$$

이 식에 아래 표의 $E_U$를 넣으면 $U_{\mathrm{eq}}$를 다시 계산할 수 있다.

| MIR 고유 데이터 | MIR 점근선 $E_U$ | SoftQ $U_{\mathrm{eq}}$ | SoftQ 효율 | Chinchilla 효율 | Quanta 효율 | Muennighoff 효율 |
|---|---|---|---|---|---|---|
| 100M | 3.27997 | 106.4M | 1.06× | 0.70× | 1.15× | 0.92× |
| 200M | 2.95596 | 268.2M | 1.34× | 1.06× | 1.47× | 1.40× |
| 300M | 2.83953 | 384.5M | 1.28× | 1.17× | 1.42× | 1.55× |
| 400M | 2.74826 | 515.9M | 1.29× | 1.39× | 1.43× | 1.84× |

_MIR의 고유 데이터 효율(논문 Table 17·18·20). 기준선 법칙만 바꾸고 같은 20개 DCLM 점에 적합했다._

SoftQ를 기준선으로 쓰면 200M~400M에서 기준선이 MIR의 무한 모델 점근선에 닿으려면 고유 데이터가 약 1.28~1.34배 필요하다. 이것이 초록의 "약 1.3배"이며, 100M에서는 1.06배다. 기준선 법칙을 바꾸면 값이 크게 흔들린다. Chinchilla는 100M에서 0.70배로 1 미만이 나온다. 저자들은 Chinchilla의 무한 모델 곡선이 100M에서 이미 MIR 점근선보다 낮은 손실을 예측하기 때문이며, 이것이 덧셈형 오지정의 또 다른 증상이라고 설명한다. Quanta와 Muennighoff는 200M~400M에서 대체로 SoftQ보다 큰 배율을 준다. 400M에서 SoftQ의 1.29배는 네 법칙 중 가장 작다. 저자들은 전체 적합 AIC, 홀드아웃 예측, 외부 격자 점검에서 모두 선택된 SoftQ의 배율을 본문 추정으로 쓰고, 나머지 법칙의 값은 민감도 분석으로만 보고한다. 또 법칙 간 차이가 고유 데이터가 늘수록 대체로 줄어든다고 적는데, 표에서 이 경향은 Chinchilla·Quanta·SoftQ 사이에서 보이고 Muennighoff는 400M에서 1.84배로 가장 멀리 떨어진다.

이 배율이 무엇을 비교하는지도 정확히 짚어야 한다. 이 값은 유한 크기 모델끼리의 비교가 아니다. 예컨대 "1.4B MIR이 1.4B 기준선에 데이터 1.3배를 준 것과 같다"는 뜻이 아니다. 비교 대상은 두 무한 모델 점근선이다. MIR 쪽 $E_U$는 예산마다 다섯 점에 상수 세 개의 거듭제곱 곡선을 맞춰 외삽한 값이고, 기준선 쪽은 SoftQ의 $N\to\infty$ 극한이므로, 결과는 서로 다른 두 함수 형태의 외삽에 의존한다. 앞 절에서 보았듯 바닥 상수 $E$는 적합 범위에 민감하고, 같은 $E_U$를 두고 기준선 법칙만 바꿔도 400M 배율이 1.29배에서 1.84배까지 달라진다.

개선이 확인된 범위도 예산에 따라 구분해 읽어야 한다. '모든 크기, 대응하는 모든 시드'에서의 개선은 DCLM 100M에서 확인된 결과다. 네 예산 전체를 그린 아래 그림 5(논문 Figure 8)의 캡션은 MIR이 '대부분의' 모델 크기·데이터 예산 조합에서 손실을 낮춘다고 쓴다.

![네 고유 데이터 예산에서 기준선과 MIR의 스케일링 곡선](/assets/img/posts/data-constrained-language-model-pretraining-impr/figure8.png){: w="550" }
_그림 5. 네 고유 데이터 예산에서 강한 정규화 기준선과 MIR의 모델 크기별 검증 손실. 무한 모델 극한은 위 표의 $E_U$ 적합으로 정량화된다(논문 Figure 8)._

## 1.4B·400M 토큰 범위와 셀마다 반복되는 하이퍼파라미터 탐색

저자들이 밝힌 한계는 세 가지다. 첫째, 실험은 최대 1.4B 파라미터와 400M 고유 토큰으로, 프런티어 규모의 사전학습에 비하면 작다. 둘째, 아키텍처와 옵티마이저를 고정했으므로 이를 바꾸면 추가 이득이 있을 수 있다. 셋째, 프로토콜이 셀마다 무거운 하이퍼파라미터 탐색에 의존한다. 이 영역에 맞는 하이퍼파라미터 전이 방법을 자연스러운 다음 단계로 든다.

모든 실험은 80GB H100 8장으로 돌릴 수 있다. 가장 긴 AR 실행은 24시간 미만, 가장 긴 dLLM 실행은 48시간 미만이며, 큰 예산에서 가장 긴 실행은 200M에서 약 2시간, 300M에서 약 6시간, 400M에서 약 8시간이다. 전체 비용에는 여기에 셀마다 (에폭, weight decay, 학습률) 탐색 격자가 곱해진다. 또 MIR은 기준선과 같은 에폭·학습률 설정에서 스텝마다 순전파를 한 번 더 하므로, 논문의 비교는 연산을 맞춘 비교가 아니다. 저자들은 MIR을 처음부터 연산 효율이 아닌 데이터 효율의 질문으로 설정했다.

논문의 실험 설계에서 직접 따라 나오는 검증 범위도 있다. MIR의 $r_{\min}$, $r_{\max}$, $\lambda$는 1.4B와 DCLM 100M 한 설정에서만 조정되었고, 하류 과제 평가는 1.4B·100M 한 쌍에서만 이뤄졌다. $L^\star$를 근사하는 셀별 탐색이 격자 경계에 닿은 경우도 있다. 1.4B의 100M 탐색에서 선택된 16 에폭은 탐색 범위 $\{4,8,16\}$의 상단이므로, 그 칸에서 더 많은 에폭이 더 낮은 손실을 냈을 가능성은 이 탐색으로 배제되지 않는다.
