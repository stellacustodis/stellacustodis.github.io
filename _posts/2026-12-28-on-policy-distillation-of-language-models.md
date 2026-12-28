---
title: "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"
date: 2026-12-28 10:00:00 +0900
permalink: /posts/on-policy-distillation-of-language-models/
categories:
  - AI
  - Paper Review
tags: [paper-review, knowledge-distillation, llm, model-compression, imitation-learning]
description: "학생이 직접 생성한 시퀀스에 교사의 토큰 분포를 붙여 학습하는 GKD를 다룬다. 학생 데이터 비율 λ와 발산 선택이 요약·번역·산술 추론·지시 튜닝에서 어떻게 달라지는지 정리한다."
related: [minillm-on-policy-distillation-of-large-language, math-kl-divergence, math-policy-gradient]
paper:
  authors: "Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem"
  venue: "ICLR 2024"
  presentation: "Poster"
  institutions: ["Google DeepMind", "Mila", "University of Toronto"]
  arxiv: "https://arxiv.org/abs/2306.13649"
---

지식 증류(knowledge distillation, KD)로 작은 언어모델을 학습시킬 때는 보통 정답이나 교사가 만든 고정 출력 시퀀스를 쓴다. 그런데 추론 시점의 학생은 자기가 생성한 토큰을 이어받아 다음 토큰을 예측하므로, 이때 조건으로 삼는 접두열(prefix)의 분포가 학습 데이터의 접두열 분포와 크게 달라질 수 있다. GKD(Generalized Knowledge Distillation)는 학생이 생성한 시퀀스에 교사의 토큰별 확률을 붙여 학습하고, 교사와 학생의 차이를 재는 발산(divergence)도 forward KL 외에서 고를 수 있게 한다.

논문은 T5 계열 모델로 요약(XSum), 번역(WMT14 en-de), 산술 추론(GSM8K), 지시 튜닝(FLAN)에서 이 방법을 평가하고, 같은 손실을 강화학습(RL) 미세조정의 정규화 항으로도 사용한다.

![학생 모델 크기별 GKD와 기존 증류 방법의 성능 비교](/assets/img/posts/on-policy-distillation-of-language-models/figure1.png){: w="700" }
_그림 1. 세 과제에서 학생 크기별 성능. 가로축은 세 패널 모두 T5-Small(77M), T5-Base(250M), T5-Large(800M)이고 수평선은 교사 T5-XL이다. GKD는 WMT에서 JSD(0.1), 나머지 과제에서 forward KL을 썼고, XSum과 GSM8K는 greedy, WMT는 빔 서치로 평가했다. (논문 Figure 1)_

논문이 요약하는 이득은 요약 2.1×, 번역 1.7×, 산술 추론 1.9×다. 이 배율은 절대 점수의 비가 아니라, **시작 학생 대비 상승폭**을 기준 KD 방법의 상승폭과 비교해 여러 학생 크기에 걸쳐 평균한 값이다.

## 고정 데이터의 접두열과 학생이 생성한 접두열이 어긋나는 문제

입력을 $x$, 출력 시퀀스를 $y$, 그 길이를 $L_y$, $n$번째 토큰 이전까지의 접두열을 $y_{\lt n}$이라 하자. 교사 $p_T$와 학생 $p_S^\theta$는 접두열과 입력을 받아 크기 $M$인 어휘 위의 다음 토큰 분포를 낸다. 논문은 두 모델의 차이를 시퀀스를 따라가며 토큰별 발산을 평균한 값으로 정의한다.

$$
\mathcal{D}\left(p_T \Vert p_S^\theta\right)(y \mid x) := \frac{1}{L_y}\sum_{n=1}^{L_y} \mathcal{D}\left(p_T(\cdot \mid y_{\lt n}, x) \,\Vert\, p_S^\theta(\cdot \mid y_{\lt n}, x)\right) \tag{2}
$$

이 값은 $y$의 함수다. 어떤 $y$를 넣느냐에 따라 두 모델을 비교하는 접두열이 달라진다. 널리 쓰이는 지도 KD(supervised KD)는 $y$를 고정 데이터셋에서 가져오고 발산으로 forward KL을 쓴다.

$$
L_{SD}(\theta) := \mathbb{E}_{(x,y)\sim(X,Y)}\left[\mathcal{D}_{KL}\left(p_T \Vert p_S^\theta\right)(y \mid x)\right] \tag{3}
$$

교사의 토큰 분포 전체를 쓰므로 정답 토큰만 쓰는 학습보다 신호가 풍부하지만, 학생이 교사를 따라 하도록 훈련되는 위치는 데이터셋의 접두열로 한정된다. 추론에서 학생이 초반에 틀린 토큰을 내면 이후 예측은 그 토큰을 조건으로 삼고, 오류가 뒤로 번질 수 있다. 모방학습(imitation learning)에서 알려진 분포 불일치와 같은 구조이며, 텍스트 생성에서는 노출 편향(exposure bias)이라고도 부른다. 이 불일치가 치명적이지 않을 수 있다는 주장(He et al., 2019)도 있지만, 논문은 노출 편향이 생성 품질을 떨어뜨린다고 보고한 여러 연구를 들어 이를 풀어야 할 문제로 다룬다.

두 번째 문제는 용량 차이다. 학생의 표현력이 부족하면 교사 분포를 그대로 맞출 수 없고, 이때 forward KL을 최소화한 학생은 교사가 거의 내지 않을 샘플을 생성할 수 있다. GKD는 첫 번째 문제를 시퀀스의 출처로, 두 번째 문제를 발산의 종류로 다룬다. 기존 방법도 이 두 축 위에 놓인다.

| 방법 | 학습에 쓰는 $y$ | 학습 신호 | GKD로 표현하면 |
|---|---|---|---|
| Supervised FT | 정답 시퀀스 | 시퀀스의 음의 로그우도 | - |
| SeqKD | 교사가 생성한 시퀀스 | 시퀀스의 음의 로그우도 | - |
| Supervised KD | 고정 데이터셋 | 교사의 토큰 분포 | $\lambda=0$, forward KL |
| ImitKD | 고정 데이터셋과 학생 생성의 혼합 | 토큰 단위 forward KL | 증가하지 않는 $\lambda$ 스케줄(비교 실험은 $\lambda=0.5$), forward KL |
| f-distill | 고정 데이터셋과 학생 생성의 혼합 | 토큰 단위 총변동 거리 | $\lambda=0.5$, total variation |
| On-policy KD | 학생이 생성한 시퀀스 | 교사의 토큰 분포 | $\lambda=1$, forward KL |

여기서 $\lambda$는 학생이 생성한 데이터의 비율이다. 논문은 ImitKD를 forward KL에 증가하지 않는 $\lambda$ 스케줄을 결합한 GKD로 해석하고, 그 스케줄의 단순한 예로 $\lambda=0.5$를 든다. 비교 실험에서는 ImitKD와 f-distill을 모두 $\lambda=0.5$인 혼합 데이터 변형으로 놓았으므로, 표의 0.5는 ImitKD가 허용하는 스케줄 전체가 아니라 이 비교에서의 설정값이다.

## 학생이 쓴 시퀀스에 교사의 토큰 분포를 붙이는 손실

온-폴리시(on-policy) KD는 식 (3)에서 기댓값을 취하는 분포를 데이터셋에서 학생으로 바꾼다.

$$
L_{OD}(\theta) := \mathbb{E}_{x\sim X}\left[\mathbb{E}_{y\sim p_S(\cdot \mid x)}\left[\mathcal{D}_{KL}\left(p_T \Vert p_S^\theta\right)(y \mid x)\right]\right] \tag{4}
$$

교사는 학생이 실제로 도달한 접두열, 즉 잘못된 토큰이 섞일 수 있는 접두열에서 다음 토큰 분포를 알려준다. GKD는 여기에 고정 데이터와의 혼합 비율 $\lambda\in[0,1]$과 임의의 발산 $\mathcal{D}$를 더한 일반형이다.

$$
L_{GKD}(\theta) := (1-\lambda)\,\mathbb{E}_{(x,y)\sim(X,Y)}\left[\mathcal{D}(p_T \Vert p_S^\theta)(y \mid x)\right] + \lambda\,\mathbb{E}_{x\sim X}\left[\mathbb{E}_{y\sim p_S(\cdot \mid x)}\left[\mathcal{D}(p_T \Vert p_S^\theta)(y \mid x)\right]\right]
$$

첫 항은 데이터셋의 접두열에서, 둘째 항은 학생이 스스로 만든 접두열에서 교사를 따라 하게 한다. $\lambda=0$이면 둘째 항이 사라져 학생의 실수 위에서는 피드백을 받지 못한다.

### 샘플링 경로의 기울기를 버린다

식 (4)의 안쪽 기댓값에서 $y$를 뽑는 $p_S$에는 $\theta$가 붙어 있지 않다. 논문은 학생의 샘플링 분포로 역전파하지 않는다고 명시한다. 무엇을 버렸는지는 샘플링 분포도 $\theta$에 의존한다고 두고 미분하면 보인다. $d_\theta(x,y)=\mathcal{D}(p_T \Vert p_S^\theta)(y \mid x)$라 하면 다음과 같다.

$$
\nabla_\theta\, \mathbb{E}_{y\sim p_S^\theta(\cdot \mid x)}\left[d_\theta(x,y)\right] = \mathbb{E}_{y}\left[\nabla_\theta d_\theta(x,y)\right] + \mathbb{E}_{y}\left[d_\theta(x,y)\,\nabla_\theta \log p_S^\theta(y \mid x)\right]
$$

GKD는 첫째 항만 쓴다. 둘째 항은 발산이 큰 시퀀스의 생성 확률 자체를 낮추는 [정책 기울기](/posts/math-policy-gradient/)(policy gradient) 항이다. 이를 빼면 갱신은 샘플을 고정 데이터처럼 취급하는 지도학습과 같은 형태가 되며, 논문은 이 선택이 학습을 안정적이고 계산 효율적으로 만든다고 설명한다. 대신 "교사와 잘 맞는 접두열 쪽으로 이동하라"는 신호는 직접 주어지지 않는다.

같은 시기의 [MiniLLM](/posts/minillm-on-policy-distillation-of-large-language/)과의 차이도 여기에 있다. MiniLLM은 시퀀스 단위 reverse KL을 정책 기울기로 최적화한다. 시퀀스 확률을 토큰 확률의 곱으로 풀어쓰면 시퀀스 단위 reverse KL은 학생 샘플 위의 토큰별 reverse KL 합이 된다.

$$
\mathcal{D}_{KL}\left(p_S(\cdot \mid x) \Vert p_T(\cdot \mid x)\right) = \mathbb{E}_{y\sim p_S(\cdot \mid x)}\left[\sum_{n=1}^{L_y}\mathcal{D}_{KL}\left(p_S(\cdot \mid y_{\lt n},x) \,\Vert\, p_T(\cdot \mid y_{\lt n},x)\right)\right]
$$

$\lambda=1$에 reverse KL을 쓴 GKD는 이 식과 두 군데가 다르다. $1/L_y$ 정규화가 붙고, 샘플링 경로의 기울기를 쓰지 않는다. 논문은 샘플링 과정으로 역전파하지 않아 지도학습에 더 가깝다는 점을 들어 GKD가 더 단순하고 안정적이라고 주장하고, MiniLLM이 높은 분산, 보상 해킹, 생성 길이 편향을 다루기 위해 여러 안정화 기법에 의존한다는 점을 덧붙인다. 두 방법을 직접 비교한 실험은 싣지 않았다.

### 한 스텝의 실행 순서

Algorithm 1과 식 (2)를 계산 순서로 옮기면 다음과 같다.

```python
# 의사코드. B: 배치 크기, L: 배치 내 최대 출력 길이, M: 어휘 크기
def gkd_step(teacher, student, X, XY, lam, divergence, lr):
    u = uniform(0, 1)                      # 스텝마다 한 번 뽑는다
    if u <= lam:
        x = sample_inputs(X)
        y = stop_gradient(student.sample(x, temperature=1.0))
    else:
        x, y = sample_pairs(XY)

    p_T = stop_gradient(teacher.token_probs(x, y))   # [B, L, M]
    p_S = student.token_probs(x, y)                  # [B, L, M]

    d = divergence(p_T, p_S)               # [B, L], 어휘 축으로 합산
    mask = valid_token_mask(y)             # [B, L], 패딩 위치는 0
    per_seq = sum(d * mask, axis=1) / sum(mask, axis=1)   # 식 (2)의 1/L_y
    loss = mean(per_seq)
    return student.params - lr * grad(loss, student.params)

def jsd(p_T, p_S, beta):
    m = beta * p_T + (1 - beta) * p_S      # p_S를 통해 기울기가 흐른다
    return beta * kl(p_T, m) + (1 - beta) * kl(p_S, m)
```

구현에서 어긋나기 쉬운 지점은 다음과 같다.

- **혼합 단위**: Algorithm 1은 예제마다가 아니라 스텝마다 $u$를 뽑는다. 한 배치는 통째로 학생 생성이거나 통째로 고정 데이터다.
- **발산의 인자 순서**: 표기는 언제나 $\mathcal{D}(p_T \Vert p_S^\theta)$지만 reverse KL의 실제 계산은 $\mathcal{D}_{KL}(p_S^\theta \Vert p_T)$다.
- **기울기 차단 범위**: 막는 것은 $y$의 샘플링과 교사뿐이다. JSD의 혼합 분포 $m$은 $p_S^\theta$를 포함하므로 상수로 취급하면 다른 손실이 된다.
- **교사 확률의 재사용**: 고정 데이터에서는 교사 확률을 미리 계산해 둘 수 있지만, 학생이 갱신될 때마다 $y$가 달라지는 온-폴리시 스텝에서는 매번 교사의 순전파가 필요하다.
- **서로 다른 온도**: 학습 중 학생의 생성 온도, 교사의 softmax 온도, 평가 온도는 별개다. 논문은 다양성을 위해 학생의 학습 온도를 1로 고정하고, 교사 온도는 과제와 평가 방식에 따라 바꾼다.

실험별 주요 설정은 다음과 같다. 옵티마이저는 Adafactor다.

| 항목 | XSum | WMT en-de | GSM8K | FLAN2021 |
|---|---|---|---|---|
| 학습 스텝 | 40,000 | 100,000 | 40,000 | 50,000 |
| 배치 크기 | 32 | 32 | 32 | 128 |
| 학습률 | 0.0003 (T5-small은 0.001) | 0.0003 | 0.0003 | 0.0001 |
| 드롭아웃 | 0.0 | 0.0 | 0.05 | 0.0 |
| 교사 softmax 온도 | greedy 평가 시 1, 온도 샘플링 평가 시 0.1 | 1.0 | 0.1 | 1.0 |
| 최대 입력 / 출력 길이 | 1024 / 64 | 80 / 80 | 512 / 320 | 2048 / 256 |
| 평가 디코딩 | greedy, 온도 샘플링 | 빔 서치 | greedy | greedy |

XSum 학습률은 {0.0001, 0.0003, 0.001}에서 탐색한 결과다. reverse KL은 높은 학습률에 더 민감해서, reverse KL을 쓸 때는 T5-small을 포함한 모든 모델에 0.0003을 적용했다. 발산을 바꾸면 학습률도 다시 확인해야 한다는 뜻이다.

## JSD(β)가 forward KL과 reverse KL 사이를 옮기는 방식

forward KL $\mathcal{D}_{KL}(p_T \Vert p_S)$는 교사가 확률을 준 토큰에 학생이 0에 가까운 확률을 주면 커진다. 그래서 학생은 교사 분포의 지지집합 전체를 덮으려 하고, 용량이 모자라면 교사 확률이 낮은 토큰에도 질량을 흘린다. reverse KL $\mathcal{D}_{KL}(p_S \Vert p_T)$는 반대로 교사가 거의 고르지 않는 토큰에 학생이 확률을 줄 때 커진다. 학생은 교사의 주요 모드에 집중하고, 그 대가로 생성 다양성이 줄어든다.

일반화 JSD(Jensen-Shannon divergence)는 두 분포의 혼합을 기준점으로 삼아 둘 사이를 잇는다.

$$
\mathcal{D}_{JSD(\beta)}(P \Vert Q) = \beta\, \mathcal{D}_{KL}\left(P \,\Vert\, \beta P + (1-\beta) Q\right) + (1-\beta)\, \mathcal{D}_{KL}\left(Q \,\Vert\, \beta P + (1-\beta) Q\right), \quad 0 \lt \beta \lt 1 \tag{1}
$$

$P$를 교사, $Q$를 학생으로 놓고 두 KL이 유한하다고 하자. $\beta\to 0$이면 혼합 분포가 $Q$에 가까워지면서 두 항이 모두 0으로 간다. 이때 첫 항은 $\beta\,\mathcal{D}_{KL}(P \Vert Q)$에 비례하는 속도로 줄고 둘째 항은 그보다 빨리 사라지므로, $\beta$로 나누면 forward KL이 남는다. 논문이 Huszár(2015)를 인용해 제시하는 극한이 아래의 첫 번째 식이다. 식 (1)에서 $P$와 $Q$, $\beta$와 $1-\beta$를 맞바꾸면 두 번째 극한도 같은 방식으로 얻는다.

$$
\lim_{\beta\to0}\frac{\mathcal{D}_{JSD(\beta)}(P \Vert Q)}{\beta} = \mathcal{D}_{KL}(P \Vert Q), \qquad \lim_{\beta\to1}\frac{\mathcal{D}_{JSD(\beta)}(P \Vert Q)}{1-\beta} = \mathcal{D}_{KL}(Q \Vert P)
$$

KL에 가까워지는 것은 $\beta$나 $1-\beta$로 정규화한 값이며, JSD(β) 자체는 양 끝에서 0으로 간다. 논문도 발산 값이 아니라 기울기를 기준으로, $\beta$가 0에 가까우면 forward KL, 1에 가까우면 reverse KL과 비슷하게 행동한다고 설명한다. 이 기준에서 JSD(0.1)은 forward KL 쪽, JSD(0.9)는 reverse KL 쪽에 놓인다.

KL과 달리 JSD(β)는 지지집합이 겹치지 않아도 유한하다. 식 (1)에서 $\beta P + (1-\beta)Q \ge \beta P$이므로 첫 KL의 로그 비는 $\log(1/\beta)$를 넘지 못하고, 둘째도 같은 방식으로 $\log(1/(1-\beta))$를 넘지 못한다. 합치면 다음 상한이 나온다.

$$
\mathcal{D}_{JSD(\beta)}(P \Vert Q) \le \beta\log\frac{1}{\beta} + (1-\beta)\log\frac{1}{1-\beta}
$$

상한이 $\beta$에 따라 달라지고 양 끝에서 0으로 줄어들므로, 다른 손실과 가중합할 때 KL에서 맞춘 계수를 JSD(β)에 그대로 옮기기는 어렵다고 해석할 수 있다.

![발산과 샘플링 온도에 따른 요약 품질과 다양성](/assets/img/posts/on-policy-distillation-of-language-models/figure4.png){: w="700" }
_그림 2. 온-폴리시 GKD로 증류한 T5-small의 ROUGE-2와 Self-BLEU. Self-BLEU는 100이면 결정적 출력, 0이면 최대 다양성이므로 오른쪽으로 갈수록 다양성이 낮다. (논문 Figure 4)_

XSum에서 forward KL에서 reverse KL 쪽으로 옮기면 다양성이 줄고, 높은 온도($\gamma=1$)에서는 모드 추구형 발산의 품질이 대체로 더 좋다. 온도를 낮추면 모든 발산에서 다양성이 줄면서 품질 차이도 좁아진다. 발산 선택의 효과는 배포할 때의 디코딩 온도와 떼어놓고 판단할 수 없다.

## XSum에서 greedy와 온도 샘플링이 고르는 발산이 다르다

T5-base 학생의 증류 후 ROUGE-2를 $\lambda$와 발산별로 나란히 놓으면 두 설계 축이 서로 얽혀 있음이 보인다. 수치는 논문 Figure A.12와 A.13의 것이다.

| 평가 | $\lambda$ | Forward KL | JSD(0.1) | JSD(0.5) | JSD(0.9) | Reverse KL |
|---|---|---|---|---|---|---|
| 온도 샘플링 ($\gamma=1$) | 1 | 16.5 | 17.5 | 18 | 18 | 18.2 |
| 온도 샘플링 ($\gamma=1$) | 0.5 | 16.4 | 17.5 | 17.8 | 17.9 | 17.9 |
| 온도 샘플링 ($\gamma=1$) | 0 | 16.7 | 17.1 | 17.3 | 17.4 | 17.6 |
| greedy | 1 | 18.6 | 18.7 | 18.7 | 18.8 | 18.5 |
| greedy | 0.5 | 18.4 | 18.5 | 18.5 | 18.5 | 18.2 |
| greedy | 0 | 17.9 | 18.1 | 18.1 | 18 | 18 |

greedy 평가에서는 같은 $\lambda$ 안의 발산 차이가 작고, $\lambda$를 올리는 효과가 모든 발산에서 유지된다. 증류 전 T5-base의 greedy 점수는 17.9로, 고정 데이터와 forward KL만 쓴 조합은 표시된 자릿수에서 시작점과 같다. 교사 T5-XL은 22다.

온도 샘플링에서는 양상이 다르다. forward KL을 쓰면 $\lambda=1$의 16.5가 $\lambda=0$의 16.7보다 오히려 낮다. 논문은 온-폴리시와 혼합 변형이 지도 변형을 일관되게 앞선다고 정리하지만, T5-base의 이 조합은 예외다. 학생이 생성한 데이터로 바꾸는 것만으로 이득이 보장되지는 않으며, 분포의 꼬리까지 샘플링하는 이 조건에서는 forward KL이 아닌 발산을 함께 썼을 때 이득이 나타났다. $\lambda=1$에서 가장 높은 발산은 학생 크기에 따라서도 달라서 T5-small은 JSD(0.5)의 15.5, T5-large는 JSD(0.9)의 20.3이다.

> 두 평가 조건은 디코딩만 다른 것이 아니다. 온도 샘플링 실험은 학습 시 교사 온도를 0.1로, greedy 실험은 1로 두었다. 위아래 행의 차이를 디코딩 방식만의 효과로 읽으면 안 된다.
{: .prompt-warning }

T5-large 학생을 ImitKD, f-distill과 비교한 실험에서는 JSD(0.9)를 쓴 온-폴리시 GKD가 greedy와 온도 샘플링 모두에서 앞섰다.

![XSum 학습 데이터 비율에 따른 T5-small의 ROUGE-2](/assets/img/posts/on-policy-distillation-of-language-models/figure3.png){: w="600" }
_그림 3. 증류에 쓰는 XSum 데이터를 1K(0.5%), 10K(5%), 50K(25%), 전체로 바꿨을 때의 T5-small 성능($\gamma=1$). (논문 Figure 3)_

데이터 효율 실험에서는 네 가지 데이터 비율 모두에서 온-폴리시 GKD가 가장 높았다. 논문 본문은 한 걸음 더 나아가, 5% 데이터만 쓴 온-폴리시 GKD가 정답 요약 없이도 전체 데이터와 정답 요약을 쓴 지도 KD와 ImitKD를 넘는다고 적는다. 그런데 그림 3에서 5% 온-폴리시 점은 ROUGE-2 눈금 13 바로 아래에, 전체 데이터를 쓴 두 방법의 점은 13 바로 위에 있어 본문의 서술과 맞지 않는다. 그림을 기준으로 하면 측정한 비율 중 25%부터 두 방법의 전체 데이터 성능을 넘는다. 정답 요약이 필요 없다는 말도 증류 단계에 한정된다. 출발점인 학생은 XSum으로 지도 미세조정을 마친 체크포인트다.

논문은 또 PaLM(540B)의 few-shot 성능을 7000× 작은 T5로 넘었다고 보고한다. 범용 모델의 few-shot 결과와 해당 과제로 미세조정·증류한 모델의 비교라는 조건을 함께 읽어야 한다.

## WMT와 GSM8K에서 학생 생성 데이터 비율을 올렸을 때

![WMT en-de에서 λ와 발산에 따른 BLEU 상승폭](/assets/img/posts/on-policy-distillation-of-language-models/figure6.png){: w="700" }
_그림 4. 시작 학생 대비 BLEU 상승폭. 왼쪽은 T5-small, 오른쪽은 T5-base이며 세 시드 평균이다. 세로축은 위에서부터 $\lambda$ = 100%, 50%, 0%다. (논문 Figure 6)_

번역에서 시작 학생의 BLEU는 T5-small 25.58, T5-base 26.98이고 교사는 28이다. T5-small에 JSD(0.1)을 쓰면 상승폭이 $\lambda=0$에서 0.28, $\lambda=0.5$에서 0.71, $\lambda=1$에서 0.85로 커진다. forward KL은 같은 순서로 0.08, 0.5, 0.55다.

논문은 JSD 계열이 forward·reverse KL보다 낫고 학생이 커지면 그 격차가 줄어든다고 정리한다. 이 우위도 $\lambda$에 따라 달라져서, 고정 데이터만 쓴 T5-base에서는 JSD(0.5)가 0.17, JSD(0.9)가 0.11로 forward KL의 0.22보다 낮다.

부록은 JSD(0.1)을 쓴 온-폴리시 GKD의 BLEU 상승폭이 두 학생 평균으로 ImitKD보다 53%, f-distill보다 162% 크다고 보고한다. 이 역시 상승폭의 비율이다. 그림 4에서 해당 설정의 상승폭은 T5-small 0.85, T5-base 0.71이므로, 1 BLEU에 못 미치는 상승폭끼리의 비교로 읽어야 한다.

![GSM8K에서 λ와 발산에 따른 정확도 상승폭](/assets/img/posts/on-policy-distillation-of-language-models/figure7.png){: w="600" }
_그림 5. T5-base 학생의 GSM8K 테스트 정확도 상승폭. 증류 전 학생은 10.16, 교사 T5-XL은 27.9다. (논문 Figure 7)_

GSM8K 실험은 Flan-T5를 약 5.3K개의 (문제, CoT) 쌍으로 10K 스텝 지도 미세조정한 체크포인트에서 출발한다. CoT(chain-of-thought) 풀이는 PaLM 540B가 생성한 것이고, 평가는 4-shot CoT 프롬프트와 외부 계산기를 쓴다.

T5-base에서 forward KL의 상승폭은 $\lambda=0$, 0.5, 1 순으로 4.7, 6.8, 8.8이고 reverse KL은 5.7, 6.9, 8이다. 고정 데이터만 쓸 때는 reverse KL이, 학생 생성만 쓸 때는 forward KL이 가장 높다. 번역에서 유리했던 JSD는 $\lambda=1$에서 두 KL보다 낮아(JSD(0.1) 7.6, JSD(0.5) 7, JSD(0.9) 6.7), 한 과제에서 고른 발산을 다른 과제로 옮길 근거가 약하다. $\lambda$를 더 잘게 나눈 T5-small 실험에서는 학생 생성 비율이 25%를 넘은 뒤부터 비율이 높을수록 대체로 정확도가 올랐다.

같은 구조·크기 사이의 자기 증류(self-distillation)도 시험했다. 교사는 GSM8K로 지도 미세조정한 FLAN T5-Large(정확도 20.5%)이고, 학생은 GSM8K로 학습하지 않은 FLAN T5-Large(14.4%)다. 증류된 학생은 방법과 관계없이 교사의 테스트 정확도를 넘었고, JSD(0.9)를 쓴 온-폴리시 GKD가 가장 높았다. forward KL을 쓴 온-폴리시 GKD는 지도 KD보다 높지만 ImitKD와 f-distill보다는 낮아, 여기서도 발산 선택이 순위를 바꿨다.

## 보상을 키우면서 교사 쪽으로 정규화하는 RLAIF 결합

온-폴리시 GKD가 요구하는 것은 학생이 생성한 샘플뿐이고, RL 미세조정도 같은 샘플을 쓴다. 논문은 스칼라 보상 $r$과 증류 손실을 하나의 최대화 목적함수로 묶는다.

$$
\mathbb{E}_{x\sim X}\left[(1-\alpha)\,\mathbb{E}_{y\sim p_S^\theta(\cdot \mid x)}\left[r(y)\right] - \alpha\,\mathbb{E}_{y\sim p_S(\cdot \mid x)}\left[\mathcal{D}(p_T \Vert p_S^\theta)(y \mid x)\right]\right] \tag{5}
$$

첫 항은 보상이 높은 시퀀스를 생성하게 하고, 둘째 항은 학생을 교사 근처에 묶는다. $\alpha=1$이면 증류만 남는다. 보상 항의 샘플링 분포에만 $\theta$가 붙어 있다. 보상은 $y$를 통해서만 학생에 의존하므로 샘플링 확률에 대한 기울기가 필요하고, 증류 항은 앞서처럼 샘플을 고정된 것으로 본다. 두 항이 샘플을 공유하더라도 기울기 처리는 달라야 한다.

RLHF나 RLAIF는 보통 학습 중인 정책을 초기 정책 쪽으로 정규화한다. 식 (5)는 기준점을 더 큰 교사로 바꾼다. 기존 RL 파이프라인을 조금만 고치려면 reverse KL이나 JSD(0.9)를 쓰라는 것이 논문의 권고다. 추가 비용도 초기 학생 대신 교사의 로짓을 추론하는 정도라 비교적 작다고 설명한다.

실험은 요약의 사실 일관성을 겨냥한다. 논문은 큰 모델도 입력 문서와 어긋나는 요약을 생성하므로 증류만으로는 사실 일관성이 좋아지지 않을 수 있다고 보고, T5-XXL NLI 분류기의 텍스트 함의(textual entailment) 점수를 보상으로 쓴다. 학습에는 REINFORCE와 유사한 목적함수에 JSD(0.9) 증류 항을 더한다. 비교 대상인 RLEF*는 교사가 아니라 원래 학생 쪽으로 정규화한 설정이다.

XSum에서 시작 학생 T5-base 대비 개선량을 보면(논문 Figure 5), $\alpha$를 0.05에서 0.5까지 키울수록 ROUGE-2 개선은 커지고 사실 일관성 개선은 줄어든다. 사실 일관성 개선만 놓고 보면 RLEF*가 가장 크다. GKD와 RL을 결합한 학생은 RLEF*보다 ROUGE-2가 높고, 12× 큰 교사보다 사실 일관성이 높은 요약을 냈다. $\alpha$는 두 지표 사이에서 어느 쪽을 더 얻을지 정하는 값이다.

## FLAN 지시 튜닝에서는 reverse KL이 앞섰다

과제를 특정하지 않는 증류에서는 FLAN T5-XL을 교사로, FLAN T5-Base를 학생으로 두고 536만 개 예제와 62개 과제로 구성된 FLAN2021로 50K 스텝을 학습한다. 평가는 증류 데이터에 없는 MMLU(57개 과제)와 BBH(23개 과제)의 few-shot 정확도를 과제별로 단순 평균한 값이다.

![MMLU와 BBH에서 증류 방법별 정확도 개선](/assets/img/posts/on-policy-distillation-of-language-models/figure10.png){: w="700" }
_그림 6. 지시 튜닝 증류 후 두 벤치마크의 평균 정확도 개선. (논문 Figure 10)_

reverse KL을 쓴 온-폴리시 GKD가 지도 KD와 ImitKD를 앞섰고, 같은 온-폴리시 조건의 forward KL보다도 크게 나았다. MMLU에서는 forward KL을 쓴 온-폴리시 GKD와 ImitKD의 개선량이 0 아래로 내려가, 고정 데이터만 쓴 지도 KD보다도 낮다. 저자들은 reverse KL의 모드 추구 성질이 지시문의 핵심 의도에 집중하게 하기 때문일 수 있다는 가설을 제시한다. 이 가설을 분리해 검증한 실험은 아니다. GSM8K의 T5-base에서는 온-폴리시 forward KL의 상승폭이 8.8, reverse KL이 8이었으므로 순서가 반대다.

이 결과를 인용할 때는 논문 안의 표기 차이를 확인하는 편이 좋다. 서론은 BBH 2%, MMLU 1%의 절대 정확도 향상이라고 적지만, 그림 6에서 가장 높은 막대는 MMLU가 눈금 2.0 근처, BBH가 1.0을 조금 넘는 위치에 있어 두 벤치마크의 대응이 뒤바뀌어 있다. 같은 그림의 캡션은 시작 학생(MMLU 35.6%, BBH 31.25%)을 T5-large로 적었으나 그림 제목과 본문은 Base다. 교사는 MMLU 52.4%, BBH 41%로, 향상 이후에도 교사와의 간격은 크게 남아 있다.

## 학생 샘플링 비용과 SFT 체크포인트라는 출발 조건

온-폴리시 학습의 대가는 학습 중 생성 비용이다. GSM8K에서 고정 데이터를 읽는 방식과 비교한 계산 부담은 교사와의 크기 비가 38×, 12×, 3.8×인 학생에서 각각 약 1.8×, 2×, 2.2×였다. 학생이 작을수록 부담도 작다. 저자들은 실제 사용에서 비용의 대부분이 미세조정이 아니라 서빙에서 발생하므로, 학습 중 샘플링이 너무 비싼 학생이라면 서비스 비용도 감당하기 어려울 수 있다고 본다. 라벨 없는 프롬프트만 있을 때 시퀀스를 생성하는 비용은 SeqKD처럼 교사를 쓰는 쪽보다 학생을 쓰는 쪽이 낮다. FLAN 실험에서 SeqKD를 뺀 이유도 교사 생성 비용이다.

또 하나의 조건은 시작 학생의 품질이다. 논문은 교사가 피드백을 줄 만한 시퀀스를 학생이 이미 생성할 수 있다고 가정하며, 주요 과제별 실험은 지도 미세조정(SFT)을 거친 학생에서 출발한다. 무작위로 초기화한 학생에 $\lambda=1$을 바로 적용하는 상황은 이 가정 밖이다.

적용 범위를 판단할 때는 다음도 고려해야 한다.

- **모델 규모**: 학생은 77M, 250M, 800M이고 교사는 약 3B인 T5 계열이다. 더 큰 모델이나 구조가 다른 교사·학생 쌍에서 같은 $\lambda$와 발산이 최적인지는 이 실험으로 알 수 없다.
- **평가 분할**: XSum과 WMT는 검증 분할, GSM8K는 테스트 분할에서 보고했다. 다른 논문의 테스트 점수와 나란히 놓으려면 분할부터 맞춰야 한다.
- **발산의 기본값**: 논문 스스로 최적 발산이 과제에 의존한다고 결론짓는다. 온-폴리시 조건에서 번역은 JSD(0.1), greedy로 평가한 GSM8K의 T5-base는 forward KL, 지시 튜닝은 reverse KL이 유리했다.

요약·번역·산술 추론 실험에서 더 일관된 쪽은 $\lambda$다. 학생 생성 데이터를 충분히 섞는 선택은 대부분의 조합에서 고정 데이터만 쓰는 경우보다 나았고, 발산은 과제와 디코딩 온도를 정한 뒤 비교해서 고를 값에 가깝다. 두 선택이 독립적이지는 않다. 온도 샘플링으로 평가한 XSum의 T5-base와 지시 튜닝의 MMLU에서는 forward KL을 유지한 채 학생 생성 데이터를 늘렸을 때 결과가 오히려 나빠졌다.

저자들은 후속 방향으로 오디오, 비디오, 텍스트-이미지 생성의 자기회귀 모델을 들며, [추측 디코딩](/posts/fast-inference-from-transformers-via-speculative/)(speculative decoding)에서 초안 모델과 목표 모델의 정렬을 높이는 데 GKD를 쓴 연구도 소개한다.
