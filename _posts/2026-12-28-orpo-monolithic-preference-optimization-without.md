---
title: "ORPO: Monolithic Preference Optimization without Reference Model"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/orpo-monolithic-preference-optimization-without/
categories:
  - AI
  - Paper Review
tags: [paper-review, orpo, preference-alignment, dpo, llm]
description: "SFT 손실에 로그 오즈비 항을 더해 참조 모델 없이 한 단계로 선호를 학습하는 ORPO를 정리했다. 기울기 유도의 부호 문제, λ의 영향, OPT 승률과 AlpacaEval 결과의 비교 조건을 함께 다룬다."
related: [direct-preference-optimization-your-language-mod, training-language-models-to-follow-instructions, proximal-policy-optimization-algorithms]
paper:
  authors: "Jiwoo Hong, Noah Lee, James Thorne"
  venue: "EMNLP 2024"
  institutions: ["KAIST"]
  arxiv: "https://arxiv.org/abs/2403.07691"
  code: "https://github.com/xfactlab/orpo"
---

ORPO(Odds Ratio Preference Optimization)는 지도 미세조정(supervised fine-tuning, SFT)과 선호 정렬(preference alignment)을 한 번의 학습으로 합친다. 선호 응답의 음의 로그우도(negative log-likelihood, NLL) 손실에 로그 오즈비(log odds ratio) 항 하나를 더하며, 별도의 SFT 단계와 보상 모델, 고정된 참조 모델을 쓰지 않는다. 논문은 이 손실을 125M부터 7B까지의 모델에서 시험했고, Mistral-ORPO-β(7B)가 AlpacaEval 2.0에서 12.20%, MT-Bench에서 7.32를 기록했다고 보고한다.

## 선호 응답만 학습해도 비선호 응답의 확률이 함께 오른다

인간 피드백 기반 강화학습(RLHF)은 SFT 모델을 만들고, 보상 모델을 학습한 뒤, [PPO](/posts/proximal-policy-optimization-algorithms/) 같은 강화학습으로 정책을 갱신한다. [DPO(Direct Preference Optimization)](/posts/direct-preference-optimization-your-language-mod/)는 보상 모델 단계를 선호 학습에 합쳤지만, SFT로 준비한 모델을 고정된 참조로 두는 구조는 남아 있다. ORPO는 사전학습 모델에서 바로 출발해 선호 응답에는 강한 적응 신호를, 비선호 응답에는 약한 벌점을 준다.

![RLHF, DPO, ORPO의 학습 단계 비교](/assets/img/posts/orpo-monolithic-preference-optimization-without/figure2.png){: w="800" }
_그림 1. RLHF와 DPO에는 SFT 단계와 참조 모델이 필요하고, ORPO는 단일 단계로 학습한다 (논문 Figure 2)_

이 설계의 출발점은 SFT가 쓰는 교차 엔트로피 손실의 성질이다.

$$
\mathcal{L} = -\frac{1}{m}\sum_{k=1}^{m}\sum_{i=1}^{\lvert V\rvert} y_i^{(k)}\cdot\log\left(p_i^{(k)}\right) \tag{2}
$$

$m$은 시퀀스 길이, $V$는 어휘 집합, $p_i^{(k)}$는 $k$번째 위치에서 $i$번째 토큰의 확률이다. $y_i^{(k)}$는 그 토큰이 정답일 때만 1이므로, 정답이 아닌 토큰의 항은 0이 되어 사라진다. 손실은 정답 토큰의 확률을 올리라고 요구할 뿐, 피해야 할 응답이 무엇인지에 대한 직접적인 신호를 담지 않는다.

저자들은 이 성질의 영향을 OPT-350M으로 확인했다. HH-RLHF의 선호 응답만으로 SFT를 하면서 비선호 응답의 로그확률을 함께 기록하자 두 값이 동시에 올라갔고, 비선호 응답의 로그확률이 더 높아지는 경우도 있었다. 대화라는 도메인에는 적응했지만 같은 도메인 안에서 두 응답 스타일의 간격은 거의 벌어지지 않은 것이다.

![SFT 중 선호·비선호 응답의 로그확률 변화](/assets/img/posts/orpo-monolithic-preference-optimization-without/figure3.png){: w="600" }
_그림 2. OPT-350M을 HH-RLHF의 선호 응답만으로 학습해도 비선호 응답의 로그확률이 함께 오른다 (논문 Figure 3)_

원치 않는 출력에 벌점을 더하는 방식은 비우도 학습(unlikelihood training)에서 이미 쓰였다. 예를 들어 반복을 막으려면 최근 문맥의 토큰 집합을 정하고 그 토큰에 높은 확률을 줄 때 벌점을 준다. ORPO는 이 발상을 선호 쌍에 적용한다. 질의마다 주어진 비선호 응답이 벌점의 대상이 되므로 금지 토큰 집합을 따로 만들 필요가 없다.

## NLL에 더하는 로그 오즈비 항

입력을 $x$, 선호 응답을 $y_w$, 비선호 응답을 $y_l$이라 하자. ORPO는 길이 $m$인 응답 $y$의 로그확률을 토큰 평균으로 정의하고, 그 확률로 오즈를 계산한다.

$$
\log P_\theta(y\mid x) = \frac{1}{m}\sum_{t=1}^{m}\log P_\theta(y_t\mid x, y_{<t}) \tag{3}
$$

$$
\mathrm{odds}_\theta(y\mid x) = \frac{P_\theta(y\mid x)}{1-P_\theta(y\mid x)} \tag{4}
$$

오즈는 모델이 $y$를 생성할 가능성이 생성하지 않을 가능성의 몇 배인지를 나타낸다. 두 응답의 오즈를 나눈 오즈비는 모델이 $y_w$를 $y_l$보다 얼마나 더 생성하기 쉬운지를 재는 값이 된다.

$$
\mathrm{OR}_\theta(y_w, y_l) = \frac{\mathrm{odds}_\theta(y_w\mid x)}{\mathrm{odds}_\theta(y_l\mid x)} \tag{5}
$$

목적함수는 SFT 손실과 오즈비 손실의 가중합이다.

$$
\mathcal{L}_{ORPO} = \mathbb{E}_{(x,y_w,y_l)}\left[\mathcal{L}_{SFT} + \lambda\cdot\mathcal{L}_{OR}\right] \tag{6}
$$

$$
\mathcal{L}_{OR} = -\log\sigma\left(\log\frac{\mathrm{odds}_\theta(y_w\mid x)}{\mathrm{odds}_\theta(y_l\mid x)}\right) \tag{7}
$$

$\mathcal{L}_{SFT}$는 선호 응답에 대한 일반적인 인과 언어모델 NLL이며 도메인 적응을 맡는다. $\mathcal{L}_{OR}$은 로그 오즈비가 커질수록 줄어들어 두 응답 사이의 간격을 벌린다. $\lambda=0$이면 앞 절의 SFT로 돌아가 비선호 응답을 누르는 항이 없어지고, $\mathcal{L}_{SFT}$를 빼면 두 응답의 상대적 차이만 남아 선호 응답의 우도를 높이라는 독립된 신호가 사라진다. 식 어디에도 참조 모델의 확률은 등장하지 않는다.

한 표본의 손실을 식 (3)~(7)의 계산 순서로 풀어쓰면 다음과 같다. 공개 저장소의 구현이 아니라 식을 그대로 옮긴 설명용 코드이며, $\mathcal{L}_{SFT}$는 식 (3)과 같은 응답 토큰 평균 NLL로 두었다.

```python
import math

def avg_logp(token_logps):
    # 식 (3): 패딩과 프롬프트를 제외한 응답 토큰 m개의 평균
    return sum(token_logps) / len(token_logps)

def log_odds(logp):
    # 식 (4)의 로그: log P - log(1 - P). logp < 0 이어야 한다
    return logp - math.log1p(-math.exp(logp))

def softplus(t):
    # log(1 + e^t). t가 커도 지수가 넘치지 않는 형태
    return max(t, 0.0) + math.log1p(math.exp(-abs(t)))

def orpo_loss(chosen_token_logps, rejected_token_logps, lam):
    logp_w = avg_logp(chosen_token_logps)
    logp_l = avg_logp(rejected_token_logps)

    log_or = log_odds(logp_w) - log_odds(logp_l)  # 식 (5)의 로그
    l_or = softplus(-log_or)                      # 식 (7): -log sigmoid(log_or)
    l_sft = -logp_w
    return l_sft + lam * l_or                     # 식 (6)의 표본 하나
```

구현에서 어긋나기 쉬운 곳은 식 (3)과 (4)에 몰려 있다.

- **합이 아니라 평균을 쓴다.** 토큰 로그확률의 합을 넣으면 긴 응답의 $P$가 0에 가까워지고 $1-P$는 1에 가까워진다. 그러면 오즈가 $P$와 거의 같아져 로그 오즈비가 로그 확률비로 되돌아간다. 평균을 쓰면 $P$는 토큰 확률의 기하평균이 되어 $1-P$가 의미 있는 크기를 유지한다. 부록 A도 $P$를 토큰 확률 곱의 $N$제곱근으로 적는다.
- **$P$가 1에 가까울 때를 확인한다.** `softplus`는 식 (7)의 지수가 넘치는 것만 막는다. `logp`가 0으로 반올림되면 식 (4)의 $\log(1-P)$는 여전히 발산한다.
- **퇴화한 쌍을 걸러낸다.** 저자들은 $y_w=y_l$이거나 어느 한쪽이 비어 있는 표본을 제외했다. 식으로 보면 두 응답이 같을 때 로그 오즈비는 항상 0이라 $\mathcal{L}_{OR}$이 아무 기울기도 주지 않고, 빈 응답은 $m=0$이라 식 (3)이 정의되지 않는다.

입력은 HH-RLHF에서 1,024토큰, UltraFeedback에서 2,048토큰으로 자르거나 패딩했으며, 프롬프트가 1,024토큰을 넘는 표본은 제외했다.

## 오즈비 기울기의 두 인자와 부록 A의 부호

논문은 $d=(x, y_l, y_w)$에 대한 오즈비 손실의 기울기를 두 인자의 곱으로 정리한다.

$$
\nabla_\theta\mathcal{L}_{OR} = \delta(d)\cdot h(d) \tag{8}
$$

$$
\delta(d) = \left[1+\frac{\mathrm{odds}_\theta(y_w\mid x)}{\mathrm{odds}_\theta(y_l\mid x)}\right]^{-1} \tag{9}
$$

$$
h(d) = \frac{\nabla_\theta\log P_\theta(y_w\mid x)}{1-P_\theta(y_w\mid x)} - \frac{\nabla_\theta\log P_\theta(y_l\mid x)}{1-P_\theta(y_l\mid x)} \tag{10}
$$

식 (7)에서 직접 유도하면 각 인자의 출처가 드러난다. $z=\log\mathrm{OR}_\theta(y_w,y_l)$로 두면 바깥쪽 로그 시그모이드의 미분에서 $\delta(d)$가 나온다.

$$
\nabla_\theta\left[-\log\sigma(z)\right] = -\sigma(-z)\,\nabla_\theta z, \qquad \sigma(-z) = \frac{1}{1+e^{z}} = \delta(d)
$$

안쪽의 $\nabla_\theta z$에서는 분모 $1-P$가 나온다. 로그 오즈는 $\log P-\log(1-P)$이므로 두 번째 항의 미분이 기울기를 키운다.

$$
\nabla_\theta\log\mathrm{odds}_\theta(y\mid x) = \left(1+\frac{P_\theta(y\mid x)}{1-P_\theta(y\mid x)}\right)\nabla_\theta\log P_\theta(y\mid x) = \frac{\nabla_\theta\log P_\theta(y\mid x)}{1-P_\theta(y\mid x)}
$$

$\delta(d)$는 선호 응답의 오즈가 충분히 높아지면 0으로 수렴한다. 이미 잘 구별하는 쌍의 갱신은 줄이고, 비선호 응답을 더 그럴듯하게 보는 쌍의 갱신은 키우는 역할이다. $h(d)$는 두 응답의 기울기를 대조하며 각각을 $1/(1-P)$로 가중한다. 논문에는 이 분모가 우도가 낮을 때 기울기를 증폭한다는 문장이 있지만, 식 (10)의 계수 $1/(1-P)$는 $P$가 커질수록 커진다. 선호 응답의 우도가 오르면서 적응이 빨라진다는 바로 다음 문장이 식과 맞는다.

$1/(1-P)$만 보면 선호 응답의 확률이 1에 가까워질 때 기울기가 발산할 것 같지만, $\delta(d)$가 이를 상쇄한다. $P_w=P_\theta(y_w\mid x)$, $o_l=\mathrm{odds}_\theta(y_l\mid x)$로 줄여 쓰고 두 인자를 곱하면 선호 쪽 계수는 다음과 같다.

$$
\frac{\delta(d)}{1-P_w} = \frac{o_l}{P_w+(1-P_w)\,o_l}
$$

$P_w\to1$일 때 이 값은 $o_l$로 수렴한다. 비선호 응답의 오즈가 낮으면 선호 쪽을 더 밀어 올리는 힘도 작아진다.

> 식 (7)의 손실을 미분한 결과는 $-\delta(d)\cdot h(d)$다. 식 (8)에는 이 음수 부호가 없는데, 부록 A의 식 (20)이 식 (7)의 음수 부호 없이 $\log\sigma$에서 유도를 시작하기 때문이다. 식 (29)에서도 식 (28)의 음수 부호가 빠져 있으며, 부호를 되살려야 식 (31)이 나온다. 식 (7)을 자동미분하면 영향이 없지만, 식 (8)을 경사하강에 그대로 옮기면 갱신 방향이 뒤집힌다.
{: .prompt-warning }

## 확률비로 같은 간격을 만들려면 비선호 응답을 더 깊이 눌러야 한다

DPO 계열처럼 두 응답의 확률을 직접 나눈 확률비도 대조 항의 후보가 된다.

$$
\mathrm{PR}_\theta(y_w,y_l) = \frac{P_\theta(y_w\mid x)}{P_\theta(y_l\mid x)} \tag{16}
$$

로그 시그모이드 손실을 줄이려면 그 안에 들어가는 비율의 로그값을 키워야 한다. 저자들은 균등분포에서 확률 쌍 50,000개를 뽑아 $\beta\log\mathrm{PR}$($\beta=0.2, 1.0$)과 $\log\mathrm{OR}$의 분포를 비교했고, 같은 확률 쌍에서 로그 오즈비가 더 넓은 범위에 퍼지는 것을 보였다. 확률비는 값이 좁게 몰려 있어 같은 손실에 도달하려면 두 확률의 차이가 더 극단적이어야 한다는 논리다.

이 차이는 식 (4)와 (16)의 정의에서도 확인된다.

$$
\log\mathrm{OR}_\theta(y_w,y_l) = \log\mathrm{PR}_\theta(y_w,y_l) + \log\frac{1-P_\theta(y_l\mid x)}{1-P_\theta(y_w\mid x)}
$$

선호 응답의 확률이 더 높으면 둘째 항이 양수라서 같은 확률 쌍에서도 오즈비의 간격이 더 크다. 목표 간격을 $M>0$이라 하면 차이가 더 분명해진다. $\log P_\theta(y_w\mid x)\le0$이므로 $\log\mathrm{PR}\ge M$을 만족하려면 $\log P_\theta(y_l\mid x)\le -M$이어야 한다. 선호 응답의 확률을 아무리 올려도 비선호 응답을 이 수준 아래로 내리지 않으면 간격을 채울 수 없다. 반면 로그 오즈는 $P_\theta(y_w\mid x)\to1$에서 한없이 커지므로, 비선호 응답의 확률을 그대로 두고도 간격을 벌릴 길이 있다.

DPO는 SFT를 마친 모델에서 출발하지만 ORPO는 도메인에 적응하지 않은 모델에서 시작한다. 저자들은 이 상태에서 비선호 응답의 토큰을 지나치게 누르면 생성 품질이 퇴화할 수 있다고 본다. 부록 B는 UltraFeedback에서 두 비율을 같은 하이퍼파라미터로 비교했다. 논문은 확률비를 쓰면 배치별 로그확률이 빠르게 -4 아래로 내려가고, 오즈비에서는 같은 현상이 과적합 이후에 나타난다고 설명한다.

![확률비와 오즈비로 학습할 때의 로그확률 궤적](/assets/img/posts/orpo-monolithic-preference-optimization-without/figure8.png){: w="800" }
_그림 3. 확률비(왼쪽)와 오즈비(오른쪽)로 학습할 때의 로그확률. 위쪽 파란 선이 선호 응답, 아래쪽 주황 선이 비선호 응답이고 옅은 선은 배치별 값이다 (논문 Figure 8)_

두 방법의 차이는 옅게 그려진 배치별 값에서 읽어야 한다. 굵은 추세선만 보면 비선호 응답의 로그확률은 두 패널 모두 -3 부근에서 끝난다. 가로축도 왼쪽은 130k 스텝을, 오른쪽은 70k 스텝을 넘긴 지점까지라 범위가 다르다. 확률비로 학습한 모델의 답변 품질이 실제로 얼마나 나빠지는지 역시 이 비교만으로는 알 수 없다. 오즈비에서도 과적합 이후에는 같은 하락이 보고되었으므로 체크포인트 선택은 여전히 필요하다.

## λ에 따라 달라지는 로그확률 궤적과 답변 성향

$\mathcal{L}_{SFT}=-\log P_\theta(y_w\mid x)$로 두고 한 표본의 손실을 두 로그확률로 미분하면 $\lambda$의 역할이 분리된다.

$$
\frac{\partial\mathcal{L}}{\partial\log P_\theta(y_w\mid x)} = -1-\frac{\lambda\,\delta(d)}{1-P_\theta(y_w\mid x)}, \qquad
\frac{\partial\mathcal{L}}{\partial\log P_\theta(y_l\mid x)} = \frac{\lambda\,\delta(d)}{1-P_\theta(y_l\mid x)}
$$

선호 응답을 올리는 힘에는 $\lambda$와 무관한 상수 항이 있지만, 비선호 응답을 직접 내리는 힘은 전부 $\lambda$에 비례한다. $\lambda$가 작으면 이 힘이 약해 SFT에서 나타난 동반 상승을 막지 못할 수 있다.

OPT-350M과 HH-RLHF에 $\lambda=1.0$을 적용한 실험에서는 의도한 분리가 나타났다. 로그 오즈비는 초반에 잠시 낮아졌다가 이후 대체로 올랐고, 비선호 응답의 로그확률은 약 1,500스텝까지 선호 응답과 함께 상승한 뒤 하락으로 돌아섰다.

![ORPO 학습 중 로그확률과 로그 오즈비](/assets/img/posts/orpo-monolithic-preference-optimization-without/figure7.png){: w="600" }
_그림 4. 그림 2와 같은 모델·데이터셋에 ORPO를 적용하면 비선호 응답의 로그확률이 초반 상승 뒤 내려간다 (논문 Figure 7)_

논문은 선호 응답의 로그확률이 SFT만 했을 때와 비슷하다고 적지만, 축의 값은 그림 2에서 -2.2와 -2.1 사이, 그림 4에서 -0.7 부근으로 다르다. 절대 수준이 같다기보다 선호 응답의 상승이 유지됐다는 의미로 해석하는 편이 그림과 맞는다.

Mistral(7B)과 UltraFeedback으로 $\lambda$를 바꾼 부록 E에서는 비선호 응답뿐 아니라 선호 응답이 움직이는 방향도 $\lambda$에 따라 갈렸다.

| $\lambda$ | 선호 응답 로그확률 | 비선호 응답 로그확률 |
|---:|---|---|
| 0.1 | 상승 | 초반 상승 뒤 거의 유지 |
| 0.5 | 상승 | 초반 상승 뒤 2,000스텝 부근부터 급락 |
| 1.0 | 초반 상승 뒤 감소 | 초반 상승 뒤 더 크게 감소 |

![λ에 따른 로그확률 추이](/assets/img/posts/orpo-monolithic-preference-optimization-without/figure9.png){: w="800" }
_그림 5. Mistral(7B)의 λ별 선호·비선호 응답 로그확률 추이 (논문 Figure 9)_

$\lambda=1.0$에서 선호 응답까지 내려간 현상은 앞의 편미분만으로 설명되지 않는다. 두 응답이 같은 파라미터를 공유하므로 비선호 응답을 누르는 갱신이 선호 응답에도 번진 것으로 해석할 수 있다. OPT-350M에서는 같은 $\lambda$로도 이런 동반 하락이 보고되지 않았으므로, 모델과 데이터가 바뀌면 궤적을 다시 확인해야 한다.

답변 성향도 달라졌다. MT-Bench에서 $\lambda=1.0$은 $\lambda=0.1$보다 정보 추출(extraction), 수학, 추론처럼 정답이 정해진 범주에서 약했고 STEM, 인문학, 역할극에서는 나았다. 저자들은 큰 간격이 학습 데이터의 선호 응답 집합에 과도하게 적응하게 만든 결과로 추정하며, 작은 $\lambda$가 항상 좋은 것은 아니라고 덧붙인다. 주요 실험의 $\lambda$는 Phi-2 0.25, Llama-2 0.2, Mistral 0.1이다. 부록 C는 ORPO에 학습률과 에폭 외의 특별한 하이퍼파라미터가 없다고 적었지만, 모델마다 값이 다르고 답변 성향까지 바뀌므로 실무에서는 $\lambda$도 조정 대상으로 보는 편이 안전하다.

## 참조 모델을 없앤 비용과 OPT에서의 승률

RLHF와 DPO는 학습 중인 모델과 고정된 참조 모델을 함께 유지한다. 논문의 계산에 따르면 두 모델이 각각 선호·비선호 응답을 처리하므로 배치당 순전파가 네 번 필요하다. ORPO는 학습 중인 모델 하나로 두 응답만 처리해 순전파 횟수가 절반이고, 참조 모델이 차지하는 메모리도 필요 없다.

이 절감은 배치 단위의 이론적 계산이며, 전체 학습량은 에폭 수에도 좌우된다. 부록 C의 설정은 방법마다 다르다.

| 방법 | 학습률 | 에폭 | 체크포인트 선택 |
|---|---:|---:|---|
| SFT | 1e-5 | 1 | 해당 없음 |
| DPO ($\beta=0.1$) | 5e-6 | 3 | 에폭별 평가 손실 기준. 대부분 첫째나 둘째를 선택 |
| ORPO | 8e-6 | 10 | OPT, Phi-2, Llama-2에서 평가 손실이 가장 낮은 모델 |

Mistral-ORPO 두 모델은 한 에폭만 학습했다고 Figure 1의 설명에 나온다. 나머지 모델에서는 ORPO의 최대 에폭이 더 길기 때문에, 배치당 순전파가 절반이라는 사실을 총 학습 시간이 절반이라는 뜻으로 읽을 수 없다. 7B 모델은 NVIDIA A100 네 장, 2.7B 모델은 두 장, OPT 계열은 A6000 네 장으로 학습했다.

OPT 계열의 통제 실험에서는 온도 1.0으로 샘플링한 응답을 각 데이터셋으로 학습한 OPT-1.3B 보상 모델(RM-1.3B)이 비교했다. 표의 값은 ORPO의 평균 승률(%)이고 괄호는 세 차례 반복의 표준편차다.

| 데이터셋 | 모델 | vs SFT | vs SFT+DPO | vs SFT+PPO |
|---|---|---:|---:|---:|
| HH-RLHF | OPT-125M | 84.0 (0.62) | 41.7 (0.77) | 66.1 (0.26) |
| HH-RLHF | OPT-350M | 82.7 (0.56) | 49.4 (0.54) | 79.4 (0.29) |
| HH-RLHF | OPT-1.3B | 78.0 (0.16) | 70.9 (0.52) | 65.9 (0.33) |
| UltraFeedback | OPT-125M | 73.2 (0.12) | 48.8 (0.29) | 71.4 (0.28) |
| UltraFeedback | OPT-350M | 80.5 (0.54) | 50.5 (0.17) | 85.8 (0.62) |
| UltraFeedback | OPT-1.3B | 69.4 (0.57) | 57.8 (0.73) | 65.7 (1.07) |

SFT와 PPO를 상대로는 모든 조건에서 ORPO의 승률이 50%를 넘는다. DPO와의 비교는 모델 크기에 따라 갈린다. OPT-125M에서는 두 데이터셋 모두 DPO가 앞서고, OPT-350M은 거의 대등하며, OPT-1.3B에서 ORPO가 우세해진다. 작은 모델에서는 ORPO가 DPO를 대체할 근거가 약하다.

PPO와의 비교에는 보상 모델 조건이 끼어 있다. PPO는 RM-350M의 보상으로 학습하고 평가는 RM-1.3B가 맡았다. 저자들도 RLHF의 보상 분포가 비정상적으로 낮은 원인을 학습 불안정과 보상 불일치에서 찾는다.

## AlpacaEval에서 Llama-2 Chat·Zephyr와 비교한 결과

AlpacaEval 1.0은 GPT-4가 text-davinci-003의 응답과, 2.0은 GPT-4-turbo가 GPT-4의 응답과 비교해 승률을 매긴다. ORPO 모델은 선호 데이터 하나로만 학습했다. Phi-2, Llama-2, Mistral-ORPO-α는 UltraFeedback을, Mistral-ORPO-β는 그 정제판을 썼다. 별표는 공식 리더보드에서 가져온 결과이며, 괄호 값은 원문 표기를 그대로 옮겼다.

| 모델 | 크기 | AlpacaEval 1.0 | AlpacaEval 2.0 |
|---|---:|---:|---:|
| Phi-2 + SFT | 2.7B | 48.37% (1.77) | 0.11% (0.06) |
| Phi-2 + SFT + DPO | 2.7B | 50.63% (1.77) | 0.78% (0.22) |
| Phi-2 + ORPO | 2.7B | 71.80% (1.59) | 6.35% (0.74) |
| Llama-2 Chat * | 7B | 71.34% (1.59) | 4.96% (0.67) |
| Llama-2 Chat * | 13B | 81.09% (1.38) | 7.70% (0.83) |
| Llama-2 + ORPO | 7B | 81.26% (1.37) | 9.44% (0.85) |
| Zephyr α * | 7B | 85.76% (1.23) | 8.35% (0.87) |
| Zephyr β * | 7B | 90.60% (1.03) | 10.99% (0.96) |
| Mistral-ORPO-α | 7B | 87.92% (1.14) | 11.33% (0.97) |
| Mistral-ORPO-β | 7B | 91.41% (1.15) | 12.20% (0.98) |

저자들이 같은 기반 모델로 DPO까지 직접 학습해 점수를 비교한 행은 Phi-2뿐이다. 여기서는 ORPO가 두 벤치마크 모두 크게 앞선다. Llama-2(7B)에서는 SFT 한 에폭 모델과 여기에 DPO 세 에폭을 더한 모델이 모두 평가할 수 없는 출력을 냈다고 보고되어, 비교 대상이 RLHF로 학습된 공식 Llama-2 Chat이다.

Mistral 비교는 버전에 따라 결과가 다르다. Mistral-ORPO-α는 AlpacaEval 2.0에서 Zephyr β의 10.99%보다 높은 11.33%로 0.34%p 앞서지만, 1.0에서는 87.92%로 Zephyr β의 90.60%보다 낮다. 두 버전 모두에서 Zephyr β를 넘은 모델은 Mistral-ORPO-β다. Zephyr는 UltraChat으로 SFT를 한 뒤 UltraFeedback으로 DPO를 적용한 모델이므로, 이 비교에는 알고리즘과 학습 데이터의 차이가 함께 들어 있다.

α와 β는 학습 설정이 같고 데이터만 다르며, 두 데이터셋의 규모는 비슷하다. AlpacaEval 2.0은 11.33%에서 12.20%로, 지시 준수를 재는 IFEval의 instruction-level loose 정확도는 0.6163에서 0.6619로 올랐다. 손실 함수를 고정한 채 데이터 품질만 바꿔도 결과가 움직인다는 뜻이다.

멀티턴 평가인 MT-Bench는 GPT-4를 평가자로 쓰며, β는 7.32를 기록했다. α의 점수는 논문 안에서 엇갈려, 6.2절과 결론, 범주별 그림에는 7.23으로, 서론에는 7.24로 적혀 있다. 두 모델 모두 멀티턴 대화 데이터 없이 학습했다. β는 서술형 범주에서 GPT-3.5-turbo와 비슷했지만 코딩과 수학은 약했고, 저자들은 UltraFeedback 61k개라는 학습 데이터의 부족을 원인으로 추정한다.

부록의 응답 자료는 이 점수를 보강하는 증거로 쓰기 어렵다. 부록 I는 GPT-4가 이긴 질의와 Mistral-ORPO-β가 이긴 질의를 하나씩 보여 주는데, 읽기 쉽도록 짧은 응답을 골랐고 설명 문단은 이 응답을 α의 것으로 적어 응답 표제의 β와 어긋난다. 부록 H에는 AlpacaEval 질의 앞에 붙이는 간결·장황 지시문이 다섯 개씩 있지만, 그 지시문을 쓴 평가 결과는 실려 있지 않다.

## 한 질문 안에서는 비슷하고 질문 사이에서는 다른 ORPO 응답

다양성은 AlpacaEval 질의 160개에 온도 1.0으로 응답을 뽑고, Gemini-Pro 임베딩의 평균 코사인 유사도로 쟀다. 입력 내 값은 같은 질의에서 나온 응답 5개를 서로 비교한 결과이고, 입력 간 값은 질의마다 생성한 응답 8개 가운데 첫 응답만 골라 질의끼리 비교한 결과다. 유사도가 낮을수록 다양하다.

| 모델 | 입력 내 유사도 | 입력 간 유사도 |
|---|---:|---:|
| Phi-2 + SFT + DPO | 0.8012 | 0.6019 |
| Phi-2 + ORPO | 0.8909 | 0.5173 |
| Llama-2 + SFT + DPO | 0.8889 | 0.5658 |
| Llama-2 + ORPO | 0.9008 | 0.5091 |

ORPO는 DPO보다 같은 질문에는 더 비슷한 답을 반복하고, 질문이 바뀌면 답도 더 크게 바뀐다. 저자들은 입력 내 결과를 원하는 토큰에 높은 확률을 몰아주는 경향으로, 입력 간 결과를 지시에 더 특화된 응답으로 해석한다. 한 프롬프트에서 여러 후보를 뽑아 고르는 용도라면 입력 내 다양성 감소가 비용이 될 수 있다.

표를 읽을 때 두 가지를 감안해야 한다. 논문의 식 (13)은 쌍별 코사인 유사도의 합에 $1/2$을 곱하고 $N(N-1)$로 나누는 형태로 인쇄되어 있다. 이 식대로면 모든 쌍의 유사도가 1이어도 결과가 $1/4$이므로, 모두 0.5를 넘는 표의 값과 맞지 않는다. 위 표는 논문 본문이 말하는 평균 코사인 유사도로 읽었다. Llama-2 행에도 불분명한 점이 있다. AlpacaEval 실험에서 같은 이름의 SFT + DPO 모델은 출력을 평가할 수 없었다고 보고되었고, 두 실험이 같은 체크포인트를 썼는지는 논문에서 확인되지 않는다.

## 7B 이하, 두 선호 데이터셋이라는 검증 범위

저자들은 비교한 정렬 알고리즘이 DPO와 RLHF에 머문다는 점, 7B보다 큰 모델로 확장하지 않았다는 점을 한계로 든다. 더 다양한 도메인과 품질의 데이터로 일반화 가능성을 확인하는 일, ORPO가 사전학습 모델 내부에 미치는 영향을 분석하는 일도 후속 과제로 남겼다.

ORPO가 DPO보다 유리해지는 추세는 OPT 125M~1.3B의 승률과 Phi-2(2.7B)의 AlpacaEval 점수에서 관찰됐다. 7B에서는 같은 조건의 DPO 점수가 없으므로, 이 추세가 7B 이상으로 이어지는지는 별도의 비교가 필요하다. 도입을 검토한다면 참조 모델을 둘 메모리가 부족하거나 SFT와 정렬을 한 파이프라인으로 줄이려는 경우가 우선 후보이며, 학습 중에는 손실값과 함께 선호·비선호 응답의 로그확률을 따로 기록해야 $\lambda$가 만드는 동반 하락과 과적합 이후의 급락을 구별할 수 있다.
