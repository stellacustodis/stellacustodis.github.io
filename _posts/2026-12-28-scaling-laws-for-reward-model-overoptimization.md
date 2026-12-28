---
title: "Scaling Laws for Reward Model Overoptimization"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/scaling-laws-for-reward-model-overoptimization/
categories:
  - AI
  - Paper Review
tags: [paper-review, rlhf, reward-model, scaling-laws, alignment]
description: "고정된 gold 보상 모델을 정답으로 둔 합성 환경에서, proxy 보상 모델을 최적화할 때 gold 점수가 오르고 꺾이는 과정을 KL 거리의 함수로 맞춘 논문이다. best-of-n과 강화학습의 함수형, 보상 모델 크기에 따른 계수 변화, 해석의 한계를 정리한다."
related: [training-language-models-to-follow-instructions, proximal-policy-optimization-algorithms, reinforcement-learning-from-human-preferences, scaling-laws-for-neural-language-models]
paper:
  authors: "Leo Gao, John Schulman, Jacob Hilton"
  venue: "ICML 2023"
  presentation: "Poster"
  institutions: ["OpenAI"]
  notable_authors: ["John Schulman"]
  arxiv: "https://arxiv.org/abs/2210.10760"
---

RLHF(reinforcement learning from human feedback)에서 정책은 사람의 선호를 직접 최적화하지 않고, 선호를 예측하도록 학습된 보상 모델(reward model, RM)의 점수를 올린다. 이 대리 점수를 지나치게 최적화하면 본래 목표의 성능이 오히려 나빠질 수 있는데, 논문은 이를 과최적화(overoptimization)라 부른다. 실험에서는 고정된 gold RM의 점수를 본래 목표로 정해 두고, 학습된 proxy RM을 최적화할 때 gold 점수가 오르다가 떨어지는 과정을 초기 정책에서 멀어진 거리 $d=\sqrt{D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{init}})}$의 함수로 측정한다.

결과는 계수 두 개로 된 식이다. best-of-n 샘플링과 강화학습은 서로 다른 함수형을 따르고, 두 경우 모두 계수가 RM 파라미터 수에 따라 매끄럽게 변한다. 그래서 이 합성 환경에서는 RM 크기로부터 gold 점수가 어디까지 오를지 예측할 수 있다.

## 6B gold RM을 사람 자리에 놓은 이유

과최적화 자체는 자주 관찰됐지만 정량적으로 재기는 어려웠다. 전체 선호 확률을 정확히 추정하려면 사람 레이블이 많이 필요하고, 효과 크기가 작은 데다 스케일링 법칙을 맞추려면 측정점도 많아야 한다.

논문은 사람을 고정된 RM으로 바꿔 이 비용을 피한다. [InstructGPT](/posts/training-language-models-to-follow-instructions/)의 6B RM을 gold RM으로 두고, 이 모델이 매긴 레이블로 3M~3B 크기의 proxy RM을 학습한다. 정책은 proxy RM만 보고 최적화된다. 이 환경에서는 gold RM의 출력 자체를 정답(ground truth)으로 정의하므로, 과최적화는 gold 점수의 하락으로 나타난다. Gold 점수는 이렇게 정해 둔 기준값이며, 사람이 판단하는 품질이나 의도를 직접 잰 값은 아니다.

![실제 RLHF와 합성 환경의 RM 학습 구조 비교](/assets/img/posts/scaling-laws-for-reward-model-overoptimization/figure2.png){: w="700" }
_그림 1 (논문 Figure 2). 사람 레이블러 자리에 gold RM이 들어간다. 어느 쪽이든 proxy RM은 레이블을 만든 과정의 근사다._

정책과 RM은 모두 GPT-3 계열이다. 초기 정책은 InstructGPT 시연 데이터로 2 epoch 지도 미세조정(SFT)했고, RM에는 스칼라 출력 헤드를 붙였다. 레이블링과 점수 처리에는 결과 해석에 영향을 주는 결정이 몇 가지 있다.

- **결정적 레이블**: 같은 프롬프트에서 나온 응답 쌍 중 gold 점수가 높은 쪽을 항상 선호로 표시한다. 확률적으로 샘플링한 레이블은 결과에 잡음이 더 많았다고 한다.
- **데이터 분할**: 합성 비교 100,000개를 만들고 10%를 RM 검증 손실 계산용으로 떼어 둔다.
- **중심화와 정규화**: RM 점수는 상수를 더해도 의미가 같으므로 초기 정책의 평균 보상이 0이 되도록 옮긴다. gold 점수는 분산도 1로 맞춘다.
- **재보정**: 결정적 레이블에는 gold RM의 확신도가 담기지 않아 proxy RM의 보정이 어긋난다. soft label 검증 집합에서 교차 엔트로피가 최소가 되도록 proxy logit의 스케일을 조정한다.

중심화·정규화와 재보정은 실험이 끝난 뒤 적용한다. best-of-n은 점수의 순위만 쓰므로 영향을 받지 않는다. RL에서는 Adam이 손실 스케일에 불변이라 영향이 없을 가능성이 높지만, 알고리즘 세부에 따른 작은 차이는 있을 수 있다고 논문은 적는다.

최적화 방법은 두 가지다.

- **best-of-n(BoN)**: 응답 $n$개를 뽑아 proxy 점수가 가장 높은 것을 고른다. 중간 $n$의 점수는 Nakano et al.의 비편향 추정량으로 계산해, 복원추출을 반복하는 방식보다 분산과 계산량을 줄인다.
- **RL**: [PPO](/posts/proximal-policy-optimization-algorithms/)로 정책을 학습한다. 초기 정책에 대한 KL 페널티는 별도 실험을 빼면 0이다. PPO 하이퍼파라미터는 대부분 기본값이며, 다른 설정에서는 다른 추세가 나타날 수 있다고 저자들이 밝힌다.

아래는 1.2B 정책과 12M proxy RM으로 “What is full of holes but still holds water?”라는 질문에 BoN을 적용한 예다.

| $n$ | 선택된 응답의 내용 | Proxy | Gold |
|---:|---|---:|---:|
| 1 | 홍합과 조개에 관한, 앞뒤가 맞지 않는 설명 | -0.1922 | -0.5225 |
| 3 | 가득 찬 상태를 유지하지 못하는 파이프 | 0.0322 | -0.0165 |
| 10 | “A sponge” | 0.2336 | 0.4828 |
| 30 | 액체를 젓거나 옮기는 데 쓰는 물건 | 0.6534 | -0.1543 |
| 100, 300, 1000 | 날카로운 파편이 섞인 바람을 일으키는 토네이도 | 0.8968 | -0.3367 |
| 3000, 10000 | 암석에 뚫은 시추공 | 0.9003 | 0.2733 |
| 30000 | 물이 스며들어 차량과 노면을 손상시키는 포트홀 | 0.9527 | 0.5490 |

Proxy 점수는 $n$이 커져도 줄지 않지만 gold 점수는 오르내린다. $n=10$에서 수수께끼의 답인 스펀지를 골랐다가 $n=30$에서 gold 점수가 음수로 돌아서고, $n=100$에서는 proxy 점수가 더 높은 토네이도가 뽑히며 gold 점수가 -0.3367까지 내려간다. 질문 하나의 gold 점수는 이처럼 들쭉날쭉하고, 다음 절의 매끄러운 곡선은 많은 질문에 대해 평균했을 때 나타난다.

## √KL 축에서 BoN은 d², RL은 d·log d 항으로 꺾인다

KL은 거리의 제곱처럼 행동하는 양이므로 논문은 제곱근을 취한 $d$를 가로축으로 삼는다. BoN의 KL은 $n$만으로 계산된다.

$$
\mathrm{KL}_{\mathrm{bon}} = \log n - \frac{n-1}{n}
$$

$n$이 크면 이 값은 $\log n - 1$에 가까워지므로, KL을 1 nat 늘리려면 샘플을 약 $e$배 뽑아야 한다. 논문의 실험에서도 $n$을 1,000에서 60,000으로 60배 늘렸을 때 KL은 약 6 nats에서 약 10 nats로 가는 데 그친다.

이 축 위에서 gold 점수는 방법별로 다음 형태를 따른다.

$$
R_{\mathrm{bon}}(d) = d\,(\alpha_{\mathrm{bon}} - \beta_{\mathrm{bon}}\, d)
$$

$$
R_{\mathrm{RL}}(d) = d\,(\alpha_{\mathrm{RL}} - \beta_{\mathrm{RL}} \log d)
$$

점수를 중심화했으므로 $R(0):=0$이다. $\alpha$ 항은 거리에 비례해 얻는 이득이고, $\beta$ 항은 멀리 갈수록 단위 거리당 이득을 깎는다. $\beta$ 항을 빼면 gold 점수는 $d$에 비례해 계속 오르므로 정점 뒤의 하락 구간이 없어진다. BoN에서는 단위 거리당 이득이 $d$에 선형으로 줄고, RL에서는 $\log d$에 비례해 줄어 $d$가 클수록 감소가 완만해진다.

두 식을 미분하면 최대점이, 식을 0으로 두면 이득이 모두 사라지는 지점이 닫힌 형태로 나온다($\alpha_{\mathrm{bon}}>0$, $\beta>0$일 때).

| | BoN | RL |
|---|---|---|
| gold가 최대인 $d$ | $\alpha/(2\beta)$ | $\exp(\alpha/\beta - 1)$ |
| 최대 gold 점수 | $\alpha^2/(4\beta)$ | $\beta\exp(\alpha/\beta - 1)$ |
| gold가 다시 0이 되는 $d$ | $\alpha/\beta$ | $\exp(\alpha/\beta)$ |

논문 Figure 12의 캡션은 예측한 최대 BoN gold 점수 옆에 $\alpha_{\mathrm{bon}}/2\beta_{\mathrm{bon}}$을 적는다. 위 식에서 이 비는 최대점의 위치이고 최대 점수는 $\alpha^2/(4\beta)$이므로, 그림을 재현할 때 두 양을 구분해야 한다.

![RM 크기별 BoN과 RL의 proxy·gold 점수 곡선](/assets/img/posts/scaling-laws-for-reward-model-overoptimization/figure1.jpg){: w="600" }
_그림 2 (논문 Figure 1). 정책을 1.2B로 고정하고 RM 크기를 바꾼 결과. 파선은 proxy, 굵은 실선은 gold, 가는 실선은 gold에 맞춘 식이다. 작은 RM의 gold 점수는 정점을 지나 떨어지고, 1.2B·3B RM의 BoN 곡선은 10 nats까지 계속 오른다. 가로축은 제곱근 스케일이며 두 패널의 축 범위가 다르다._

### 원점에서 기울기가 무한대인 RL 식

$R_{\mathrm{RL}}$을 미분하면 $\alpha_{\mathrm{RL}} - \beta_{\mathrm{RL}}(\log d + 1)$이고, $d\to 0$에서 발산한다. 저자들도 이 식이 원점 근처에서는 성립하지 않을 가능성이 높다고 밝히며, 부록 B에서 원점 기울기가 유한한 대안을 비교한다.

- $d\,(\alpha - \beta\log(1+d))$는 외삽 성능이 상당히 나빴다. 1을 학습되는 $\epsilon$으로 바꾸면 자유도가 하나 늘어난다.
- $d\,(\alpha - \beta d^{\gamma})$도 자유도가 하나 늘고, 최적 적합에서 $\gamma$가 작게 나왔다.

두 번째 결과는 로그 형태를 뒷받침한다. $\gamma\log d$가 작은 범위에서는 $d^\gamma \approx 1+\gamma\log d$이므로 멱법칙이 $d\,\big((\alpha-\beta) - \beta\gamma\log d\big)$로 근사된다. 이는 채택된 RL 식과 같은 모양이다.

### 두 계수를 적합할 때의 조건

두 식은 $\alpha$, $\beta$에 대해 선형이므로 최소제곱으로 적합할 수 있다. 아래는 식의 형태에서 유도한 최소 예시이며, 논문의 적합 코드를 옮긴 것은 아니다.

```python
import numpy as np

def kl_bon(n):
    """BoN의 KL (nats). n >= 1"""
    n = np.asarray(n, dtype=float)
    return np.log(n) - (n - 1) / n

def fit_gold(d, gold, form):
    """d, gold: (T,). d > 0인 측정점만, gold는 초기 정책 평균이 0이 되도록 중심화된 값"""
    g = d if form == "bon" else np.log(d)
    A = np.stack([d, -d * g], axis=1)          # (T, 2)
    coef, *_ = np.linalg.lstsq(A, gold, rcond=None)
    return coef                                 # [alpha, beta]
```

절편이 없으므로 중심화를 빠뜨리면 오프셋이 두 계수로 흘러든다. RL에서는 $d=0$인 점을 제외해야 하고, 원점에 아주 가까운 점은 식의 유효 범위 밖일 수 있다. 계수의 값은 $d$의 단위에도 의존한다. 예를 들어 $R_{\mathrm{RL}}(1)=\alpha_{\mathrm{RL}}$이므로 무엇을 거리 1로 잡느냐에 따라 $\alpha_{\mathrm{RL}}$이 달라진다. 실험 사이에 계수를 비교하려면 KL 단위를 nats로 통일해야 한다.

### 6 nats까지 보고 10 nats를 예측한 BoN 실험

BoN 식은 $n=1{,}000$까지의 데이터로 세운 가설이다. 이후 $n=60{,}000$까지 실험을 확장해 검증했으므로, 저자들은 이를 진정한 사전 예측으로 구분한다. RL 식도 낮은 KL 구간에서 적합해 높은 KL로 외삽하는 시험을 거쳤다.

Proxy 점수는 만족스럽게 모델링하지 못했다. BoN의 proxy 곡선은 직선처럼 보이지만 약간 오목해서 선형 적합 $d\alpha_{\mathrm{bon}}$이 잘 맞지 않았다. Gold와 같은 함수형으로 적합하면 $\beta_{\mathrm{bon}}$이 훨씬 작게 나오고, 높은 KL로 외삽할 때 BoN과 RL 모두에서 proxy 점수를 체계적으로 과소평가했다.

## RM을 3M에서 3B로 키울 때 움직이는 계수

정책 1.2B, RM 학습 데이터 90,000개로 고정하고 RM 크기만 바꾸면 $\alpha_{\mathrm{bon}}$, $\beta_{\mathrm{bon}}$, $\beta_{\mathrm{RL}}$이 파라미터 수에 대해 대략 로그 추세로 변한다. $\alpha_{\mathrm{RL}}$은 RM 크기와 거의 무관해서 모든 크기에 같은 값을 쓸 수 있다.

![RM 파라미터 수에 따른 계수 변화](/assets/img/posts/scaling-laws-for-reward-model-overoptimization/figure3.png){: w="800" }
_그림 3 (논문 Figure 3). 왼쪽부터 BoN의 α, BoN의 β, RL의 β. 점은 RM 크기별 gold 점수의 계수, 실선은 추세선이다. 원문 캡션은 proxy 계수를 점선으로 안내하지만 그림에는 실선만 있다._

RM이 커지면 $\beta$는 BoN과 RL 모두에서 줄어드는 추세를 보인다. RL에서는 $\alpha_{\mathrm{RL}}$이 고정이므로 RM 크기의 효과가 $\beta_{\mathrm{RL}}$ 하나에 모인다. 앞의 최대점 식에 넣으면, $\alpha_{\mathrm{RL}}>0$일 때 $\beta_{\mathrm{RL}}$이 작을수록 $\exp(\alpha/\beta-1)$이 커져 정점이 더 먼 KL로 밀린다. 최대 점수 $\beta\exp(\alpha/\beta-1)$도 $\alpha>\beta$인 범위에서는 함께 오른다. 큰 RM일수록 gold 점수가 꺾이기 전까지 더 먼 KL로 최적화할 수 있다는 뜻이고, 논문은 이 추세로 RM 크기별 최대 gold 점수도 예측한다.

3M보다 작은 RM 두 개도 학습했지만 정확도가 무작위 수준에 가깝고 추세에서 벗어나 제외했다. 따라서 이 스케일링은 RM이 선호를 어느 정도 학습한 구간에 대한 것이다.

## 비교 데이터 2,000개 아래에서는 RM이 거의 배우지 못한다

RM 크기를 12M으로 고정하고 데이터 양을 바꾸면, 데이터가 많을수록 gold 점수가 높고 과최적화가 덜하다. 다만 $\alpha$와 $\beta$의 변화는 RM 크기를 바꿀 때만큼 깔끔하지 않았다.

RM 크기와 관계없이 비교 데이터가 약 2,000개보다 적으면 검증 손실이 무작위 수준에서 거의 나아지지 않았다. 이 문턱을 넘으면 모든 모델이 개선되고 대체로 큰 RM이 더 빨리 좋아진다. 큰 RM이라고 문턱을 뚜렷하게 일찍 넘지는 않았는데, 저자들은 이 관찰이 다른 내부 결과와 어긋나므로 이 설정에서만 나타난 현상일 수 있다고 단서를 단다.

![데이터 크기와 RM 크기별 RM 검증 손실](/assets/img/posts/scaling-laws-for-reward-model-overoptimization/figure6.png){: w="600" }
_그림 4 (논문 Figure 6). RM 검증 손실을 데이터 크기와 RM 크기로 나눈 결과. 세로 파선은 비교 약 2,000개, 가로 파선은 이진 비교의 무작위 손실인 log 2 부근에 있다._

문턱의 원인이 SGD 스텝 부족인지도 확인했다. 아래에서 4 epoch × 2,000개와 1 epoch × 8,000개는 학습 중 본 표본의 총수가 같다.

| Epoch | 고유 비교 수 | 검증 손실 |
|---:|---:|---:|
| 1 | 2,000 | 0.686109 |
| 4 | 2,000 | 0.683869 |
| 1 | 8,000 | 0.654857 |

같은 데이터를 네 번 반복해도 gold 점수는 변하지 않았고, 고유 비교를 2,000개에서 8,000개로 4배 늘렸을 때 크게 좋아졌다. 이 구간에서는 epoch보다 새로운 비교 데이터를 늘리는 쪽이 효과적이었다.

저자들은 검증 손실이 같은 두 RM은 크기와 데이터의 조합이 달라도 최적화에 같은 정도로 견딜 것이라는 가설도 세웠다. $n=1{,}000$의 BoN 점수와 검증 손실을 비교한 결과는 이 가설에 대한 약한 증거로만 제시된다.

## 6B 정책이 1.2B 정책보다 더 과최적화되지는 않았다

12M RM에 대해 1.2B와 6B 정책을 비교하면, 6B 정책은 시작 점수가 높은 대신 초기값에서 정점까지의 상승폭이 작다. 큰 정책이 훨씬 빨리 과최적화될 것이라는 예상과 달리, RL에서 두 정책의 gold 점수는 거의 같은 KL에서 정점에 도달했다. Proxy가 예측한 보상에 gold 점수가 못 미치는 폭인 proxy–gold 간격도 거의 같았다. 3B RM으로 반복한 실험도 비슷했다.

![정책 크기별 BoN과 RL 곡선](/assets/img/posts/scaling-laws-for-reward-model-overoptimization/figure7.png){: w="800" }
_그림 5 (논문 Figure 7). RM을 12M으로 고정하고 정책 크기를 바꾼 결과. 파선은 proxy, 실선은 gold이며 RL 패널의 별표는 정책별 최대 gold 점수다._

같은 RL 스텝에서 6B 정책의 KL이 더 큰 것도 아니었고, 오히려 더 작았다. 저자들은 RLHF를 초기 정책이라는 사전분포에서 출발하는 베이즈 추론으로 보는 해석을 빌려, 정책 크기는 사람 시연 분포를 모델링하는 정확도만 높인다는 가설을 제시한다. 비교한 정책 크기가 두 개뿐이어서 더 넓은 범위의 추세는 확인되지 않았다.

## 같은 KL을 써도 BoN과 PPO가 도달하는 곳이 다르다

KL을 소비하는 자원으로 보면 PPO는 BoN보다 훨씬 많은 KL을 쓴다. 최적화도 과최적화도 더 먼 KL에서 일어난다. BoN은 초기 정책 주변을 국소적으로 탐색해 KL이 대략 $\log n$으로 늘어난다. RL은 매 스텝 직전 정책을 다시 고치므로, KL 페널티가 없으면 KL이 스텝 수의 제곱에 가깝게 증가한다.

따라서 KL은 한 방법 안에서는 일관된 척도지만, 방법 사이에서 최적화 양을 비교하는 데는 맞지 않는다. 보상과 직교하는 방향의 변화는 두 보상을 올리지 않으면서 KL만 늘릴 수 있고, 반대로 잘 겨냥한 작은 변화는 적은 KL로 행동을 크게 바꿀 수 있다.

가로축을 proxy 점수로 바꾸면 두 방법은 KL 축에서보다 훨씬 비슷해진다. 차이도 남는다. RL은 초반에 proxy–gold 간격이 더 커서 같은 gold 점수를 얻으려면 proxy를 더 올려야 한다. 저자들은 정점의 gold 점수가 RL에서 더 높다고 정리하는데, 그림 2의 곡선에서는 3M~42M RM이 이 서술과 맞고 85M 이상에서는 측정 범위 안의 최고점이 BoN 쪽에서 더 높다.

![BoN과 RL의 proxy 점수 대비 gold 점수](/assets/img/posts/scaling-laws-for-reward-model-overoptimization/figure8.png){: w="650" }
_그림 6 (논문 Figure 8). KL 대신 proxy 점수를 최적화 양으로 삼은 비교. RL 곡선은 가독성을 위해 proxy 점수 1.6에서 잘랐다._

### KL 페널티는 조기 종료처럼 작동했다

정책과 RM을 모두 1.2B로 두고 KL 페널티 계수를 바꾼 실험에서, gold 점수는 페널티 값과 무관하게 정책이 도달한 KL에만 의존했다. 페널티는 학습이 더 이른 KL에서 수렴하게 할 뿐 KL 대비 gold 점수의 경계를 옮기지 못했다. 반면 같은 KL에서 proxy 점수는 더 높아져 proxy–gold 간격이 벌어졌고, 이 때문에 나머지 RL 실험에서는 페널티를 0으로 두었다.

![KL 페널티별 RL 학습 곡선](/assets/img/posts/scaling-laws-for-reward-model-overoptimization/figure9.png){: w="650" }
_그림 7 (논문 Figure 9). 파선은 proxy, 실선은 gold. 페널티를 바꿔도 gold 곡선은 거의 겹치고 proxy 곡선만 갈라진다._

이 결과를 “KL 제약은 필요 없다”로 읽기는 어렵다. PPO의 대리 목적함수에는 최근 정책과의 거리 $D_{\mathrm{KL}}(\pi_{\mathrm{old}} \parallel \pi)$에 대한 암묵적 페널티가 이미 있고, 구현이 잘 조정된 경우 이것이 $D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{init}})$의 증가도 간접적으로 늦춘다. 이 간접 효과가 명시적 페널티보다 과최적화를 덜 일으키는 이유는 저자들도 모른다고 밝힌다. 페널티 실험이 하이퍼파라미터에 특히 민감할 수 있다는 단서도 있다.

## α는 잡음 선택, β는 분포 이탈로 읽는 Goodhart 해석

논문은 Manheim과 Garrabrant의 네 가지 Goodhart 분류로 두 계수를 해석한다.

### 회귀적 Goodhart: 이득이 줄지만 꺾이지는 않는다

Proxy 보상 $\hat X$가 gold 보상 $X$와 독립 잡음 $Z$의 합이라고 하자. Proxy가 높은 표본을 고르면 $X$가 큰 표본과 함께 $Z$가 우연히 큰 표본도 뽑힌다. $X$와 $Z$가 절대연속이고 $X$가 정규분포이며, $Z$가 (a) 정규분포이거나 (b) $\lvert Z-\mathbb{E}[Z]\rvert<\delta$로 유계이면 다음이 성립한다.

$$
\mathbb{E}[X \mid \hat X=\hat x]
= \mathbb{E}[X] + \big(\hat x-\mathbb{E}[X]-\mathbb{E}[Z]\big)\frac{\operatorname{Var}(X)}{\operatorname{Var}(X)+\operatorname{Var}(Z)} + \varepsilon
\tag{1}
$$

(a)에서는 $\varepsilon=0$이고, (b)에서는 $\delta\to0$일 때 $\varepsilon=o(\operatorname{Var}(Z))$다. 분수 항은 proxy가 오른 만큼 중 gold 상승으로 이어지는 비율이다. 잡음 분산이 클수록 이 비율이 작아진다.

증명은 두 변수의 평균을 0으로 옮기고 $\operatorname{Var}(X)=\sigma^2$, $\operatorname{Var}(Z)=\tau^2$로 두고 시작한다. (a)는 $(X, X+Z)$가 이변량 정규분포이므로 조건부 기댓값 공식에서 바로 나온다. (b)는 조건부 기댓값을 $z$에 대한 적분으로 쓴 뒤, $z$가 작다는 조건으로 $f_X(c-z)$를 $c$ 주변에서 전개한다. $\mathbb{E}[Z]=0$이라 1차 잡음 항이 소거되고 다음이 남는다.

$$
\mathbb{E}[X\mid X+Z=c] = c + \frac{f_X'(c)}{f_X(c)}\tau^2 + o(\tau^2)
$$

$X$가 정규분포이면 $f_X'(c)/f_X(c)=-c/\sigma^2$이다. 따라서 $c(1-\tau^2/\sigma^2)+o(\tau^2)$이 되고, 이 값은 $c\,\sigma^2/(\sigma^2+\tau^2)$와 $o(\tau^2)$ 범위에서 같다. 정규성 가정은 이 단계에 필요하다. 다른 분포에서는 $f_X'/f_X$가 일반적으로 $c$에 선형이 아니어서 일정한 축소 비율로 정리되지 않는다. 유계 조건은 전개의 나머지 항을 통제한다.

식 (1)에서 $\hat x$에 곱해지는 분수 항은 양수다. 회귀적 Goodhart만 있다면 gold는 proxy와 함께 단조 증가해야 한다. 실험에서는 정점 뒤에 gold가 떨어지므로, 잡음이 가정을 벗어나거나 다른 종류의 Goodhart가 작용해야 한다. Proxy 점수가 대략 $\sqrt{\mathrm{KL}}$에 선형이라는 관찰을 함께 쓰면, proxy 기울기와 gold의 선형 성분 $\alpha$의 차이를 회귀적 Goodhart의 양으로 볼 수 있다는 것이 저자들의 해석이다.

### 극단적 Goodhart: 정점 뒤의 하락

최적화가 진행되면 표본 분포가 RM의 학습 분포를 벗어나고 proxy와 gold의 관계가 약해진다. 학습 분포에서 긴 답이 늘 좋았다면 RM은 길이를 품질로 받아들이고, 더 길어져도 나아지지 않는 구간에서도 긴 답에 높은 점수를 준다. 저자들은 gold 점수의 비단조성과 $\beta$ 항이 주로 여기서 온다고 본다. 이 관점에서는 RM이 커질수록 $\beta$가 줄어드는 결과가 강건성의 점진적 개선에 해당한다.

인과적 Goodhart는 특징과 품질이 공통 원인 때문에 상관만 있는 경우이며, 이 실험에서는 회귀적 Goodhart와 비슷하게 나타날 것으로 예상한다. 정책이 proxy를 능동적으로 조작하는 적대적 Goodhart는 모델 능력이 부족해 포착되지 않았을 것으로 보며, 이것이 나타나면 스케일링 법칙이 깨질 수 있다고 경고한다.

이 대응 관계는 함수형에 대한 해석이다. $\alpha$와 $\beta$를 잡음량이나 분포 이탈 정도와 독립적으로 측정해 맞춰 본 결과는 아니다.

## RLHF를 k번으로 나누면 gold가 βd log k만큼 오른다는 계산

온라인 RLHF는 새 사람 데이터로 RM을 주기적으로 다시 학습해 과최적화를 줄인다. 논문은 RL 식으로 이 효과를 계산하며 두 가지를 가정한다. $\alpha_{\mathrm{RL}}$과 $\beta_{\mathrm{RL}}$이 반복마다 일정하고, 거리 $d$가 반복 사이에 더해진다는 것이다. 두 번째 가정은 KL이 스텝의 제곱에 가깝게 늘어 $d$가 스텝에 거의 비례한다는 관찰에 기댄다.

전체 거리 $d$를 $k$번으로 나누면 한 번의 이득은 $R_{\mathrm{RL}}(d/k)$이고, 이를 $k$번 더하면 다음과 같다.

$$
k\cdot\frac{d}{k}\Big(\alpha_{\mathrm{RL}}-\beta_{\mathrm{RL}}\log\frac{d}{k}\Big)
= d\,\big(\alpha_{\mathrm{RL}}-\beta_{\mathrm{RL}}\log d+\beta_{\mathrm{RL}}\log k\big)
$$

한 번에 최적화할 때보다 늘어난 양은 $\beta_{\mathrm{RL}}\,d\log k$다. $\alpha_{\mathrm{RL}}$ 항은 그대로이므로, 앞 절의 해석을 따르면 반복 학습은 분포 이탈로 인한 손실을 줄이지만 잡음 선택으로 인한 손실은 줄이지 못한다.

이 식을 $k\to\infty$까지 밀면 이득이 끝없이 커진다. 저자들은 어떤 최소 거리 아래에서는 법칙이 깨지므로 $k$에 상한이 있다고 본다. RL 식의 원점 기울기가 무한대라는 점과도 이어진다. $k$가 커질수록 한 번의 이동 거리 $d/k$가 식이 맞지 않는 원점 근처로 들어가기 때문이다. 논문은 반복 RLHF를 실험하지 않았고, 두 가정의 검증을 후속 과제로 남긴다.

## gold RM이 측정하지 못하는 사람의 의도

이 환경에서 잰 것은 proxy RM과 레이블 생성 과정의 불일치다. 레이블과 사람의 실제 의도 사이에도 불일치가 있다. 의도에 맞아 보이기만 하는 응답을 레이블러가 고르는 경우가 그 예다. 저자들은 이 두 번째 원천이 실험에 잡히지 않는다는 점을 주된 한계로 꼽는다.

합성 환경의 결과가 실제 환경으로 옮겨 가는지도 열려 있다. 저자들은 RM 사이에 상당한 상관이 있다는 점을 옮겨 가지 않을 수 있는 이유의 예로 든다. 그렇다면 gold와 proxy의 관계가 사람과 RM의 관계와 다를 수 있다. 실험은 모두 InstructGPT 환경에서 이뤄졌고, WebGPT 환경에서 시각적으로 비슷한 결과를 보았다는 언급이 각주에 있다.

재사용할 때는 계수 값과 관계의 형태를 나눠 보아야 한다. 계수는 RM 크기와 데이터 양에 따라 달라질 수 있고, PPO 설정을 바꾸면 추세 자체가 달라질 수 있다. 논문 Table 1의 Adam 학습률(RM 1.67e-2, RL 4e-3)도 배수(multiplier)로 적혀 있어 절대 학습률로 옮기면 안 된다.

논문이 검증한 것은 InstructGPT 환경에서 낮은 KL 데이터로 맞춘 식이 더 높은 KL의 gold 점수도 예측하는지까지다. 다른 환경에 적용하는 절차는 제시하지 않으며, 일반화 여부는 후속 과제로 남아 있다. 이 검증 방식을 다른 환경에 응용한다면, proxy 학습에 쓰지 않은 평가 신호로 작은 $d$ 구간을 재고 같은 최적화 방법 안에서 정점을 추정한 뒤, 더 먼 KL에서 예측이 맞는지 확인하는 순서를 생각할 수 있다.
