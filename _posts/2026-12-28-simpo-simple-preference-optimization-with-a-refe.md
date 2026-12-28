---
title: "SimPO: Simple Preference Optimization with a Reference-Free Reward"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/simpo-simple-preference-optimization-with-a-refe/
categories:
  - AI
  - Paper Review
tags: [paper-review, llm, alignment, preference-optimization, dpo]
description: "DPO의 참조 모델 대비 로그 확률비를 토큰 평균 로그 확률과 상수 마진으로 바꾼 SimPO의 목적함수를 유도하고, 네 설정의 승률과 GSM8K 하락, β·γ·학습률에 따른 교환 관계를 정리한다."
related: [direct-preference-optimization-your-language-mod, training-language-models-to-follow-instructions, proximal-policy-optimization-algorithms]
paper:
  authors: "Yu Meng, Mengzhou Xia, Danqi Chen"
  venue: "NeurIPS 2024"
  presentation: "Poster"
  institutions: ["University of Virginia", "Princeton University"]
  notable_authors: ["Danqi Chen"]
  arxiv: "https://arxiv.org/abs/2405.14734"
  code: "https://github.com/princeton-nlp/SimPO"
---

[DPO(Direct Preference Optimization)](/posts/direct-preference-optimization-your-language-mod/)는 보상 모델을 따로 학습하지 않고, 정책 모델과 참조 모델의 로그 확률비를 보상으로 쓴다. SimPO는 이 보상을 응답의 토큰 평균 로그 확률로 바꾸고 시그모이드 안에 상수 마진 $\gamma$를 넣어, 학습 중 참조 모델이 필요 없게 만든다. Mistral-7B와 Llama-3-8B로 구성한 네 설정 모두에서 AlpacaEval 2 길이 통제 승률은 DPO보다 높았지만, GSM8K 점수는 네 설정 모두 선호 최적화 전의 SFT 모델보다 낮았다.

## DPO 보상이 높아도 평균 로그 가능도는 뒤집힐 수 있다

선호 데이터 $\mathcal{D}$의 한 원소는 프롬프트 $x$, 선호 응답 $y_w$, 비선호 응답 $y_l$로 이루어진 $(x, y_w, y_l)$이다. 학습 대상인 정책 모델은 $\pi_\theta$이고, 참조 모델 $\pi_{\mathrm{ref}}$는 보통 지도 미세조정(SFT)을 마친 모델이다. DPO는 최적 정책의 닫힌 형태를 이용해 보상을 다음과 같이 쓴다.

$$
r(x,y)=\beta \log \frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta \log Z(x)
\tag{1}
$$

분배 함수 $Z(x)$는 $y$에 의존하지 않는다. 선호 확률을 보상 차이로 정의하는 Bradley-Terry 모델 $p(y_w\succ y_l\mid x)=\sigma(r(x,y_w)-r(x,y_l))$에 대입하면 이 항은 상쇄되고, 별도의 보상 모델 없이 정책 모델과 참조 모델의 확률만으로 계산되는 목적함수가 남는다.

$$
\mathcal{L}_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}})=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta \log \frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
\tag{2}
$$

SimPO는 이 보상과 생성 단계에서 쓰는 지표의 차이에서 출발한다. 생성은 대략 응답의 평균 로그 가능도가 높은 쪽을 따르며, 이때 참조 모델은 관여하지 않는다. $\beta>0$이면 보상 순위 조건 $r(x,y_w)>r(x,y_l)$의 양변을 $\beta$로 나눌 수 있고, 그 결과를 평균 로그 가능도 순위와 나란히 두면 두 기준의 차이가 드러난다.

$$
\begin{aligned}
\text{DPO 보상 순위 }(\beta>0)\text{:}\quad & \log\pi_\theta(y_w\mid x)-\log\pi_\theta(y_l\mid x) > \log\pi_{\mathrm{ref}}(y_w\mid x)-\log\pi_{\mathrm{ref}}(y_l\mid x) \\
\text{평균 로그 가능도 순위:}\quad & \tfrac{1}{\lvert y_w\rvert}\log\pi_\theta(y_w\mid x) > \tfrac{1}{\lvert y_l\rvert}\log\pi_\theta(y_l\mid x)
\end{aligned}
$$

첫 조건은 참조 모델보다 격차를 벌렸는지를 묻고, 둘째 조건은 정책 모델 자체의 토큰 평균이 더 높은지를 묻는다. 오른쪽의 참조 모델 항과 길이 정규화 유무가 모두 다르므로 한쪽을 만족해도 다른 쪽은 보장되지 않는다. 논문은 DPO로 학습했을 때 UltraFeedback 학습 데이터의 약 50%만 평균 로그 가능도 순위를 만족했다고 보고한다. 논문 Figure 4(b)의 분할표는 두 순위가 어떻게 어긋나는지를 쌍의 개수로 보여준다.

| DPO 보상 순위 | 평균 로그 가능도 순위가 맞은 쌍 | 평균 로그 가능도 순위가 뒤집힌 쌍 |
|---|---:|---:|
| 맞음 ($r(x,y_w) > r(x,y_l)$) | 23.0k | 21.2k |
| 뒤집힘 ($r(x,y_w) < r(x,y_l)$) | 8.0k | 8.3k |

DPO 보상으로 순위가 맞은 첫 행에서도 거의 절반은 평균 로그 가능도 순위가 반대다. 학습 목표를 달성한 쌍이라도 생성에 직접 영향을 주는 지표에서는 비선호 응답이 앞설 수 있다는 뜻이다.

## 토큰 로그 확률의 합 대신 평균을 보상으로 쓰는 이유

참조 모델을 빼는 가장 직접적인 방법은 로그 확률의 합 $\log\pi_\theta(y\mid x)$를 그대로 보상으로 쓰는 것이다. 그러나 토큰별 로그 확률은 0 이하이므로 긴 응답일수록 합이 낮아지기 쉽다. 두 응답의 토큰 평균이 똑같이 $a<0$이라고 두면 합의 차이는 $(\lvert y_w\rvert-\lvert y_l\rvert)\,a$가 된다. 토큰당 품질 신호가 같아도 $y_w$가 길면 보상 차이가 음수로 시작하고, 이를 뒤집으려면 모델이 긴 시퀀스의 확률을 인위적으로 끌어올려야 한다. 논문은 이 과잉 보정이 퇴화(degeneration) 위험을 키운다고 설명한다.

SimPO는 합을 응답 토큰 수 $\lvert y\rvert$로 나눈 평균 로그 가능도를 쓴다.

$$
p_\theta(y\mid x)=\frac{1}{\lvert y\rvert}\log \pi_\theta(y\mid x)=\frac{1}{\lvert y\rvert}\sum_{i=1}^{\lvert y\rvert}\log \pi_\theta(y_i\mid x,y_{<i})
\tag{3}
$$

$$
r_{\mathrm{SimPO}}(x,y)=\frac{\beta}{\lvert y\rvert}\log \pi_\theta(y\mid x)
\tag{4}
$$

$p_\theta$는 이름과 달리 확률이 아니라 0 이하의 로그 값이다. 이 지표는 빔 서치의 후보 순위나 언어 모델의 객관식 문항 채점에 쓰이던 것이다. $\beta$는 보상 차이의 크기를 조절하는 상수이며, 양수인 한 순위를 바꾸지 않는다. 따라서 SimPO에서는 보상 순위와 평균 로그 가능도 순위가 정의상 일치한다.

DPO에도 길이 편향을 줄이는 효과는 있다. 식 (1)의 로그비를 토큰별로 풀면 $\sum_i \log\frac{\pi_\theta(y_i\mid x,y_{<i})}{\pi_{\mathrm{ref}}(y_i\mid x,y_{<i})}$이고, 두 모델이 같으면 길이와 무관하게 0이다. 참조 모델이 길이에 따른 기본 하락분을 빼주는 셈이지만, 정책이 참조 모델에서 멀어진 뒤에도 길이의 영향을 막아 주지는 않는다. 별도 검증 데이터에서 잰 평균 로그 가능도와 응답 길이의 스피어만 상관은 길이 정규화를 뺀 SimPO가 0.82, DPO가 0.59, SimPO가 0.34였다. UltraChat-200k로 학습한 Mistral SFT 모델은 0.33으로, SimPO는 학습 전의 상관을 거의 유지한다.

## 시그모이드 안의 상수 γ가 기준점을 옮긴다

SimPO의 두 번째 변경은 Bradley-Terry 확률에 목표 보상 마진 $\gamma>0$을 넣는 것이다.

$$
p(y_w\succ y_l\mid x)=\sigma\left(r(x,y_w)-r(x,y_l)-\gamma\right)
\tag{5}
$$

식 (4)를 식 (5)에 대입하면 최종 목적함수가 나온다.

$$
\mathcal{L}_{\mathrm{SimPO}}(\pi_\theta)=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\log \sigma\left(\frac{\beta}{\lvert y_w\rvert}\log \pi_\theta(y_w\mid x)-\frac{\beta}{\lvert y_l\rvert}\log \pi_\theta(y_l\mid x)-\gamma\right)\right]
\tag{6}
$$

$\gamma=0$이면 두 보상이 같을 때 선호 확률이 1/2이다. $\gamma>0$이면 보상 차이가 $\gamma$에 도달해야 1/2이 되므로, 순위가 이미 맞은 쌍에도 격차를 더 벌리라는 압력이 남는다. 논문은 이 항이 보상 차이를 $\gamma$ 이상으로 만들기 위한 것이라고 설명하지만, 식 (6)은 힌지 손실이 아니다. 보상 차이가 $\gamma$를 넘어도 손실은 0이 되지 않고 완만하게 줄어든다.

$\gamma$는 $\beta$가 곱해진 뒤의 보상 단위에 놓인다. 식 (6)의 괄호 안을 $\beta$로 묶으면 토큰 평균 로그 확률 차이의 기준점은 $\gamma/\beta$다. Mistral-Base에서 쓴 $\beta=2.0$, $\gamma=1.6$이면 이 값은 0.8이고, 뒤에 나오는 Llama-3-Instruct v0.2의 $\beta=10$, $\gamma=3$이면 0.3이다. $\gamma$가 더 크다고 해서 토큰 수준의 요구가 더 강한 것은 아니므로, $\beta$를 바꿀 때는 $\gamma$도 함께 조정해야 한다.

## 참조 모델 항을 상수로 바꾼 DPO로 읽기

식 (2)의 시그모이드 인수에서 참조 모델 항만 모으면 DPO에도 마진이 들어 있음을 알 수 있다.

$$
\beta\log\pi_\theta(y_w\mid x)-\beta\log\pi_\theta(y_l\mid x)-\underbrace{\left(\beta\log\pi_{\mathrm{ref}}(y_w\mid x)-\beta\log\pi_{\mathrm{ref}}(y_l\mid x)\right)}_{=\gamma_{\mathrm{ref}}}
$$

$\gamma_{\mathrm{ref}}$는 쌍마다 달라지는 암묵적 마진이다. SimPO는 이를 모든 쌍에 공통인 상수 $\gamma$로 바꾸고, 정책 모델의 두 로그 확률을 각각의 길이로 나눈 형태로 볼 수 있다. 참조 모델을 없애면서 쌍별 보정 정보도 함께 버린 것이다.

두 방법의 그래디언트는 다음과 같다.

$$
\begin{aligned}
\nabla_\theta\mathcal{L}_{\mathrm{SimPO}}(\pi_\theta)&=-\beta\,\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[s_\theta\cdot\left(\frac{1}{\lvert y_w\rvert}\nabla_\theta\log\pi_\theta(y_w\mid x)-\frac{1}{\lvert y_l\rvert}\nabla_\theta\log\pi_\theta(y_l\mid x)\right)\right]\\
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}(\pi_\theta)&=-\beta\,\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[d_\theta\cdot\left(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\right)\right]
\end{aligned}
\tag{7}
$$

$$
s_\theta=\sigma\left(\frac{\beta}{\lvert y_l\rvert}\log\pi_\theta(y_l\mid x)-\frac{\beta}{\lvert y_w\rvert}\log\pi_\theta(y_w\mid x)+\gamma\right),\qquad
d_\theta=\sigma\left(\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}-\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}\right)
$$

식 (6)의 시그모이드 인수를 $u$로 두면 유도는 짧다. $-\log\sigma(u)$의 도함수가 $-\sigma(-u)$이므로 $s_\theta=\sigma(-u)$가 쌍별 가중치로 나오고, 나머지는 $u$를 $\theta$로 미분한 항이다. 두 가지 차이가 있다.

- **쌍별 가중치**: $s_\theta$는 정책 모델이 $y_l$의 평균 가능도를 $y_w$보다 높게 둔 쌍에서 커진다. $d_\theta$는 참조 모델 대비 변화량을 본다. $\pi_\theta=\pi_{\mathrm{ref}}$에서 출발하면 DPO는 모든 쌍의 가중치가 1/2로 같지만, SimPO는 출발 시점부터 순위가 틀린 쌍에 더 큰 가중치를 준다.
- **응답별 갱신 크기**: $\nabla_\theta\log\pi_\theta(y\mid x)$는 토큰별 그래디언트의 합이다. DPO에서는 토큰이 많은 응답이 더 큰 갱신을 만들어 학습을 지배할 수 있고, SimPO에서는 $1/\lvert y\rvert$이 이를 평균으로 바꾼다.

비교 대상의 목적함수를 같은 기준으로 나누면 SimPO의 위치가 분명해진다.

| 방법 | 참조 모델 | 길이 처리 | 마진·기준점 | SFT 항 |
|---|---|---|---|---|
| RRHF | 없음 | 토큰 평균 | 0 기준 힌지 | 있음 |
| SLiC-HF | 없음 | 없음 | $\delta$ | 있음 |
| CPO | 없음 | 없음 | 없음 | 있음 |
| ORPO | 없음 | 토큰 평균(오즈비 안) | 없음 | 있음 |
| DPO | 있음 | 명시적 항 없음 | 쌍별 $\gamma_{\mathrm{ref}}$(암묵적) | 없음 |
| IPO | 있음 | 명시적 항 없음 | $1/(2\tau)$ | 없음 |
| KTO | 있음 | 명시적 항 없음 | $z_{\mathrm{ref}}$ | 없음 |
| R-DPO | 있음 | $\alpha$로 가중한 길이 차이 항 | 쌍별 $\gamma_{\mathrm{ref}}$(암묵적) | 없음 |
| SimPO | 없음 | 토큰 평균 | $\gamma$ | 없음 |

참조 모델을 쓰지 않는 다른 네 방법은 모두 SFT 항을 함께 최적화한다. 이 표에서 참조 모델과 SFT 항이 둘 다 없는 것은 SimPO뿐이다. 구조는 가장 단순하지만, 원래 모델에서 멀어지는 것을 막는 항도 목적함수에 없다.

## 참조 모델 순전파가 빠진 학습 루프

식 (3)~(6)을 계산 순서로 옮기면 다음과 같다.

```python
# logp_w, logp_l: 토큰별 log pi_theta(y_i | x, y_<i), shape (B, T)
# mask_w, mask_l: 응답 토큰은 1, 프롬프트와 패딩은 0, shape (B, T)
def simpo_loss(logp_w, mask_w, logp_l, mask_l, beta, gamma):
    avg_w = sum(logp_w * mask_w, axis=1) / sum(mask_w, axis=1)  # (B,), 식 (3)
    avg_l = sum(logp_l * mask_l, axis=1) / sum(mask_l, axis=1)  # (B,)
    u = beta * (avg_w - avg_l) - gamma                          # (B,), 식 (6)의 인수
    return mean(-log(sigmoid(u)))
```

구현할 때 지켜야 할 조건은 세 가지다. 분모 $\lvert y\rvert$는 응답 토큰 수이므로 프롬프트나 패딩이 섞이면 보상이 달라진다. $y_w$와 $y_l$은 각자의 길이로 나눠야 한다. $\gamma$는 $\beta$를 곱한 뒤에 빼야 한다.

선호 최적화는 모든 방법에서 배치 크기 128, 1 에폭, 최대 시퀀스 길이 2048, 10% 워밍업을 둔 코사인 스케줄, Adam으로 고정했다. SimPO의 설정별 값은 다음과 같다.

| 설정 | $\beta$ | $\gamma$ | 학습률 |
|---|---:|---:|---:|
| Mistral-Base | 2.0 | 1.6 | 3e-7 |
| Mistral-Instruct | 2.5 | 0.3 | 5e-7 |
| Llama-3-Base | 2.0 | 1.0 | 6e-7 |
| Llama-3-Instruct | 2.5 | 1.4 | 1e-6 |

논문은 $\beta$ 2.0~2.5, $\gamma$ 0.5~1.5를 대체로 잘 작동하는 범위로 권한다. 그런데 Mistral-Base의 1.6과 Mistral-Instruct의 0.3은 이 범위 밖이다. 권장 범위는 탐색의 출발점으로 쓰고, 모델과 데이터마다 $\gamma$를 다시 찾는 편이 안전하다.

KL 정규화가 없는데도 정책이 크게 벗어나지 않은 요인으로 논문은 작은 학습률, 다양한 도메인을 덮는 선호 데이터, 새 데이터를 배우면서도 기존 지식을 유지하는 LLM의 강건함을 든다. $\beta$를 키우면 DPO와 SimPO 모두 참조 모델과의 KL 발산이 줄었다. Mistral-Base에서는 KL이 더 커지더라도 작은 $\beta$의 AlpacaEval 2 성능이 나았고, Llama-3-Instruct 같은 일부 설정에서는 $\beta=10$처럼 큰 값이 더 나았다. 저자들은 적절히 튜닝했을 때 학습 붕괴를 관찰하지 못했다고 밝히면서도, 명시적 정규화가 없으므로 손실은 낮은데 생성이 퇴화하는 보상 해킹이 원리상 가능하다고 적는다.

비용은 Llama-3-Base 설정에서 H100 8장으로 비교했다. 일반적인 DPO 구현 대비 실행 시간은 73분에서 60분으로, GPU당 최대 메모리는 77GB에서 69GB로 줄었다. 메모리 차이는 구현에 따라 달라진다. 참조 모델의 순전파를 선호 최적화와 분리하면 DPO도 SimPO만큼 메모리를 아낄 수 있으며, 논문은 이것이 표준적인 구현은 아니라고 덧붙인다.

![DPO와 SimPO의 β별 KL 발산과 AlpacaEval 2 LC 승률, 실행 시간과 GPU당 최대 메모리 비교](/assets/img/posts/simpo-simple-preference-optimization-with-a-refe/figure4.png){: w="800" }
_그림 1 (논문 Figure 5). (a)는 별도 검증 데이터의 선호 응답에서 잰 참조 모델과의 KL 발산, (b)는 같은 β에서의 AlpacaEval 2 LC 승률이다. (c)는 DPO를 100%로 둔 실행 시간과 GPU당 최대 메모리다._

## 네 설정의 승률과 Llama-3-Instruct에서 겹치는 신뢰구간

실험은 두 모델 계열과 두 초기화 방식의 조합이다. Base 설정은 사전학습 모델을 UltraChat-200k로 SFT한 뒤 UltraFeedback으로 선호 최적화를 한다. Instruct 설정은 공개된 지시 튜닝 모델에서 출발하고, UltraFeedback의 프롬프트로 응답을 다시 생성한다. 프롬프트마다 온도 0.8로 5개를 뽑아 PairRM으로 채점한 뒤 최고점을 $y_w$, 최저점을 $y_l$로 삼으므로 온폴리시(on-policy)에 더 가깝다.

아래 표는 AlpacaEval 2의 길이 통제 승률(LC)과 Arena-Hard 승률(AH)이며 단위는 %다. AlpacaEval 2는 805문항에서 GPT-4 Turbo와, Arena-Hard는 500문항에서 GPT-4-0314와 비교하고, 심판은 둘 다 GPT-4 Turbo다.

| 방법 | Mistral-Base LC | AH | Mistral-Instruct LC | AH | Llama-3-Base LC | AH | Llama-3-Instruct LC | AH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 8.4 | 1.3 | 17.1 | 12.6 | 6.2 | 3.3 | 26.0 | 22.3 |
| RRHF | 11.6 | 5.8 | 25.3 | 18.1 | 12.1 | 6.3 | 31.3 | 26.5 |
| SLiC-HF | 10.9 | 7.3 | 24.1 | 18.9 | 12.3 | 6.0 | 26.9 | 26.2 |
| DPO | 15.1 | 10.4 | 26.8 | 16.3 | 18.2 | 15.9 | 40.3 | 32.6 |
| IPO | 11.8 | 7.5 | 20.3 | 16.2 | 14.4 | 17.8 | 35.6 | 30.5 |
| CPO | 9.8 | 6.9 | 23.8 | 22.6 | 10.8 | 5.8 | 28.9 | 28.8 |
| KTO | 13.1 | 5.6 | 24.5 | 17.9 | 14.2 | 12.5 | 33.1 | 26.4 |
| ORPO | 14.7 | 7.0 | 24.5 | 20.8 | 12.2 | 10.8 | 28.5 | 25.8 |
| R-DPO | 17.4 | 8.0 | 27.3 | 16.1 | 17.6 | 17.2 | 41.1 | 33.1 |
| SimPO | 21.5 | 16.6 | 32.1 | 21.0 | 22.0 | 23.4 | 44.7 | 33.8 |

LC에서는 SimPO가 네 설정 모두 가장 높고, 논문은 최고 베이스라인과의 차이를 3.6~4.8포인트로 보고한다. DPO의 LC를 넘은 베이스라인은 길이 차이 항을 둔 R-DPO뿐이며, Llama-3-Base에서는 R-DPO도 DPO보다 낮다. RRHF는 SimPO처럼 토큰 평균을 쓰지만 네 설정 모두 LC가 DPO에 못 미친다. RRHF는 힌지 형태의 손실과 SFT 항도 SimPO와 다르므로, 토큰 평균을 쓴다는 사실만으로 SimPO의 승률을 설명하기는 어렵다.

Arena-Hard의 양상은 설정마다 다르다. Base 두 설정에서는 SimPO가 모든 베이스라인보다 높고, Llama-3-Base의 95% 신뢰구간은 차순위인 IPO가 16.0~19.5, SimPO가 21.6~25.4로 떨어져 있다. Mistral-Instruct에서는 CPO가 22.6%로 SimPO의 21.0%보다 높다. 논문은 CPO의 응답이 평균적으로 50% 더 길고 Arena-Hard 평가에 길이 벌점이 없다는 점을 가능한 이유로 든다. Llama-3-Instruct에서는 신뢰구간이 DPO 30.3~34.8, R-DPO 30.9~35.3, SimPO 32.0~35.9로 겹친다. 이 네 설정 안에서는 Base 쪽의 우위가 더 뚜렷했다고 읽을 수 있다. Base와 Instruct는 출발 모델과 선호 데이터의 구성이 함께 다르고 모델 계열도 둘뿐이어서, 이 비교만으로 SFT 모델의 강도를 원인으로 지목할 수는 없다.

MT-Bench에서는 방법 간 차이가 작다. Mistral-Base의 GPT-4 Turbo 채점은 DPO 5.9, SimPO 6.0이다. 논문은 80문항이라는 규모와 단일 응답 채점 방식 때문에 이런 차이가 무작위성에서 왔을 수 있다고 본다.

> 위 표는 본문 Table 4의 값이며, 부록 Table 10은 Base 두 설정의 일부 베이스라인 값이 다르다. Llama-3-Base에서는 RRHF, SLiC-HF, CPO가 해당하고, 예를 들어 CPO는 Table 4에서 LC 10.8%·Arena-Hard 5.8%, Table 10에서 LC 12.3%·Arena-Hard 11.6%다. DPO의 값은 두 표에서 같고 SimPO는 Mistral-Base LC만 21.5%와 21.4%로 다르므로 두 방법의 비교에는 영향이 거의 없지만, 베이스라인끼리의 순위를 인용할 때는 어느 표인지 밝혀야 한다.
{: .prompt-warning }

## 길이 정규화를 빼면 LC 승률이 DPO보다 낮아진다

SimPO에서 구성 요소를 하나씩 뺀 결과와, 반대로 DPO에 하나씩 더한 결과를 함께 놓으면 각 요소가 어디서 효과를 내는지 볼 수 있다.

| 방법 | Mistral-Base LC (%) | Mistral-Base AH (%) | Mistral-Instruct LC (%) | Mistral-Instruct AH (%) |
|---|---:|---:|---:|---:|
| SimPO | 21.5 | 16.6 | 32.1 | 21.0 |
| SimPO, 길이 정규화 제거 | 11.9 | 9.4 | 19.1 | 16.3 |
| SimPO, $\gamma=0$ | 16.8 | 11.7 | 30.9 | 20.5 |
| DPO | 15.1 | 10.4 | 26.8 | 16.3 |
| DPO + 길이 정규화 | 21.0 | 15.2 | 21.7 | 15.6 |
| DPO + $\gamma$ | 15.2 | 10.3 | 23.0 | 14.7 |

길이 정규화의 영향이 가장 크다. 논문은 이를 제거하면 길고 반복적인 출력이 나와 품질이 떨어진다고 보고한다. 학습 데이터에서 보상 차이를 재면, 정규화를 쓴 SimPO는 $\lvert y_w\rvert-\lvert y_l\rvert$와 관계없이 양의 차이를 유지했다. 정규화를 뺀 모델은 $y_w$가 $y_l$보다 짧은 쌍에서 보상 차이가 음수가 되었다. 짧은 응답이 더 좋은 쌍을 제대로 배우지 못한 것이다.

![보상 차이와 응답 길이 차이의 관계, SimPO와 길이 정규화 제거 모델의 길이 상관](/assets/img/posts/simpo-simple-preference-optimization-with-a-refe/figure2.png){: w="800" }
_그림 2 (논문 Figure 2). (a)에서 선호 응답이 더 짧은 왼쪽 구간을 보면 길이 정규화 유무의 차이가 드러난다. (b)와 (c)는 평균 로그 확률과 응답 길이의 상관이 0.34와 0.82로 갈리는 모습이다._

같은 처방이 DPO에서는 일관되게 통하지 않는다. 길이 정규화는 Mistral-Base에서 DPO의 LC를 15.1%에서 21.0%로 올렸지만 Mistral-Instruct에서는 26.8%에서 21.7%로 낮췄다. 논문은 Mistral-Base의 선호 데이터에 길이 편향이 강하고 Mistral-Instruct에서는 두 응답의 길이가 비슷하다는 점을 배경으로 든다. 상수 마진도 DPO에는 도움이 되지 않았는데, 저자들은 이미 $\gamma_{\mathrm{ref}}$가 쌍별 마진으로 들어 있기 때문일 가능성이 높다고 본다.

길이 정규화가 짧은 출력을 보장하는 것은 아니다. AlpacaEval 2의 평균 생성 길이는 Mistral-Base에서 정규화 제거 모델 2345, SimPO 1868로 줄었지만, Mistral-Instruct에서는 2067과 2193으로 SimPO가 더 길었다. DPO와 비교해도 Llama-3-Instruct에서는 1883에서 1825로 짧아진 반면 Mistral-Base에서는 1477에서 1868로 길어졌다. 부록은 SimPO의 LC가 원시 승률보다 일관되게 높다는 점을 길이 편승이 적다는 근거로 들지만, Mistral-Instruct에서는 LC가 32.1%, 원시 승률이 34.8%로 순서가 반대다.

## 보상 정확도는 오르는데 승률은 꺾이는 γ 구간

보상 정확도는 별도 검증 데이터에서 $r(x,y_w)>r(x,y_l)$인 쌍의 비율이다. 이 지표는 Mistral-Base와 Mistral-Instruct 모두에서 SimPO가 DPO보다 높았고, SimPO 안에서는 $\gamma$를 0에서 2.4까지 키울수록 계속 올랐다. 반면 AlpacaEval 2의 LC 승률은 $\gamma$를 키우면 오르다가 다시 떨어진다. 선호 쌍의 순위를 더 잘 맞추는 것과 더 좋은 응답을 생성하는 것이 어느 지점부터 갈라진다.

![γ에 따른 보상 정확도와 LC 승률, 보상 차이 분포, 선호 응답의 평균 로그 확률 분포](/assets/img/posts/simpo-simple-preference-optimization-with-a-refe/figure3.png){: w="800" }
_그림 3 (논문 Figure 3). (a)에서 보상 정확도와 승률이 갈라지는 구간을, (c)에서 γ가 커질 때 선호 응답의 로그 확률이 낮아지는 방향을 확인할 수 있다._

분포를 보면 $\gamma$가 커질수록 보상 차이와 선호 응답의 로그 확률 분포가 모두 평평해지고, 선호 응답의 평균 로그 가능도가 낮아진다. 식 (6)은 두 평균의 차이만 제약하므로 이런 변화와 양립한다. $y_w$의 가능도가 내려가더라도 $y_l$이 더 많이 내려가면 손실은 줄어든다. 저자들은 실제 보상 분포를 근사하는 것과 가능도의 보정을 유지하는 것 사이에 교환 관계가 있다고 가설을 세우고, 검증은 후속 연구로 남겼다. 튜닝할 때 보상 정확도만 보고 $\gamma$를 고르면 승률이 이미 꺾인 구간을 택할 수 있으므로 생성 품질 평가를 함께 봐야 한다.

## 더 나은 선호 레이블, GSM8K 하락, SFT 항의 교환

Llama-3-Instruct의 선호 레이블을 PairRM 대신 더 강한 보상 모델인 ArmoRM으로 다시 매긴 v0.2에서는 SimPO의 LC가 44.7%에서 53.7%로, DPO의 LC가 40.3%에서 48.2%로 올랐다. SimPO는 이때 $\beta$와 $\gamma$도 2.5와 1.4에서 10과 3으로 바꿨으므로, SimPO의 상승분을 모두 레이블의 효과로 돌릴 수는 없다. 원시 승률은 DPO와 SimPO가 47.5%로 같고, Arena-Hard에서는 IPO가 36.6%로 SimPO의 36.5%와 비슷하다. 강한 SFT 모델과 좋은 데이터를 쓰면 알고리즘 간 차이가 줄어든다는 것이 저자들의 해석이다. LC에서 남은 우위는 평균 길이가 DPO 2000, SimPO 1777로 더 짧은 데서 온다고 설명한다.

수학 과제에서는 손실이 나타난다. 다음은 GSM8K 점수다.

| 설정 | SFT | DPO | ORPO | SimPO |
|---|---:|---:|---:|---:|
| Mistral-Base | 28.13 | 21.76 | 42.15 | 22.21 |
| Mistral-Instruct | 40.49 | 40.33 | 36.85 | 35.25 |
| Llama-3-Base | 46.32 | 38.67 | 50.04 | 31.54 |
| Llama-3-Instruct | 68.69 | 49.81 | 64.59 | 50.72 |

SimPO는 네 설정 모두 SFT보다 낮고, Mistral-Instruct와 Llama-3-Base에서는 DPO보다도 낮다. 논문은 학습 데이터, 하이퍼파라미터, 채팅 템플릿 불일치와 함께, 보상 차이는 커져도 선호 응답의 가능도가 충분히 오르지 않았을 가능성을 든다. $2+2=4$와 $2+2=5$처럼 토큰 하나로 정답이 바뀌는 쌍에서는 이 현상이 학습을 방해할 수 있다. 반대로 TruthfulQA는 Llama-3-Base에서 45.33이 59.46이 되는 등 네 설정 모두 SFT보다 올랐고, MMLU는 대체로 소폭 하락에 그쳤다.

SFT 항을 더하는 방법은 과제에 따라 효과가 반대였다. v0.2에 $\lambda\log\pi_\theta(y_w\mid x)$를 추가하면 GSM8K는 55.65에서 64.06으로 회복됐지만, AlpacaEval 2의 LC는 53.7%에서 41.4%로 떨어졌다. 학습률에서도 비슷한 교환이 나타난다. 아래는 Llama-3-8B-Instruct에서 이어서 학습한 결과이며, GSM과 MMLU는 제로샷 평가인 ZeroEval로 측정해 앞의 GSM8K 표와 직접 비교할 수 없다.

| 모델 | AlpacaEval 2 LC (%) | ZeroEval GSM (%) | ZeroEval MMLU (%) |
|---|---:|---:|---:|
| Llama-3-8B-Instruct | 26.0 | 78.5 | 61.7 |
| SimPO (lr=4e-7) | 38.8 | 77.9 | 62.6 |
| SimPO (lr=5e-7) | 44.6 | 77.0 | 62.3 |
| SimPO (lr=1e-6, 공개 체크포인트) | 53.7 | 57.4 | 54.9 |

학습률 1e-6은 LC가 가장 높지만 GSM과 MMLU를 크게 잃는다. 대화 벤치마크만 보고 체크포인트를 고르면 이 손실이 드러나지 않는다.

이 교환은 모든 모델에서 재현되지는 않았다. Gemma-2-9B-it에 학습률 8e-7로 SimPO를 적용한 공개 모델은 LC가 51.1%에서 72.4%로 오르는 동안 GSM은 87.4%와 88.0%, MMLU는 72.7%와 72.2%로 거의 유지됐고, 학습률을 바꿔도 성능 변화가 작았다. 같은 원본 모델에서 출발한 DPO 모델은 LC 67.8%, Arena-Hard 58.9%였고 SimPO의 Arena-Hard는 59.1%였다. Chatbot Arena에서는 2024년 9월 16일 기준으로 원본 모델의 36위가 25위로 올라 10B 미만 모델 중 1위였다. 저자들은 Llama 3와 Gemma 2 체크포인트의 성질이 다를 가능성을 언급하지만 원인은 밝히지 않았다.

저자들은 효과를 설명할 엄밀한 이론이 부족하고, $\gamma$를 수동으로 튜닝해야 하며, 목적함수가 안전성과 정직성을 직접 다루지 않는다는 점을 한계로 든다. 비교 범위는 반복 학습을 제외한 오프라인 방법이며 PPO와의 비교는 후속 연구로 남겼다. 주요 승률이 모델 심판에 의존한다는 점까지 고려하면, SimPO를 적용할 때는 대화 승률과 함께 수학·지식 과제의 회귀를 측정하고 $\gamma$, $\beta$, 학습률을 함께 탐색해야 한다.
