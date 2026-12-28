---
title: "MiniLLM: On-Policy Distillation of Large Language Models"
date: 2026-12-28 09:00:00 +0900
permalink: /posts/minillm-on-policy-distillation-of-large-language/
categories:
  - AI
  - Paper Review
tags: [paper-review, knowledge-distillation, llm, reinforcement-learning, model-compression]
description: "LLM 증류의 목적함수를 순방향 KLD에서 역방향 KLD로 바꾸고 정책 경사로 학습하는 MiniLLM을 정리한다. 세 가지 안정화 장치의 유도와 구현 주의점, 이득이 나타나는 응답 길이 조건을 함께 다룬다."
related: [math-kl-divergence, math-policy-gradient, proximal-policy-optimization-algorithms, training-language-models-to-follow-instructions]
paper:
  authors: "Yuxian Gu, Li Dong, Furu Wei, Minlie Huang"
  venue: "ICLR 2024"
  presentation: "Poster"
  institutions: ["Tsinghua University", "Microsoft Research"]
  arxiv: "https://arxiv.org/abs/2306.08543"
  code: "https://github.com/microsoft/LMOps/tree/main/minillm"
---

MiniLLM은 출력 분포를 볼 수 있는 화이트박스(white-box) 대규모 언어 모델(LLM)을 작은 생성 모델로 옮기는 지식 증류(knowledge distillation, KD) 방법이다. 기존 KD가 쓰던 순방향 KLD(forward Kullback-Leibler divergence)를 역방향 KLD로 바꾸고, 학생이 생성에 참여한 응답 위에서 정책 경사(policy gradient)로 학습한다.

GPT-2, OPT, LLaMA 계열의 120M~7B 학생을 지시 이행(instruction following) 과제로 비교했을 때, MiniLLM은 대부분의 지표에서 일반 미세조정과 기존 KD를 앞섰다. 이 이득은 정답이 6토큰 이상인 프롬프트에서 뚜렷했고, 학습을 안정화하는 세 장치가 빠지면 성능이 떨어졌다.

## 용량이 부족한 학생이 교사의 빈 영역에 확률을 쏟는 이유

프롬프트를 $x$, 응답 토큰열을 $y=\{y_t\}_{t=1}^{T}$라 하자. 교사 분포 $p(y\mid x)$는 고정되어 있고, 학생 분포 $q_\theta(y\mid x)$의 파라미터 $\theta$만 학습한다. 표준 KD는 어떤 분포 $p'$에서 뽑은 응답에 대해 $\log\frac{p(y\mid x)}{q_\theta(y\mid x)}$의 기댓값을 줄인다. 비교 대상인 방법들은 응답을 어디서 가져오고 무엇을 학습 신호로 쓰는지에서 갈린다.

| 방법 | 학습에 쓰는 응답 | 학습 신호 |
|---|---|---|
| SFT w/o KD | 데이터셋의 정답 | 정답 토큰 |
| KD (단어 수준) | 데이터셋의 정답 | 각 토큰 위치의 교사 분포, 순방향 KLD |
| SeqKD (시퀀스 수준) | 교사가 생성한 응답 | 교사가 고른 토큰, 순방향 KLD |
| MiniLLM | 교사와 학생을 섞은 분포에서 생성한 응답 | 교사와 학생의 로그 확률 비, 역방향 KLD |

단어 수준 KD는 $p'$가 교사 분포가 아니라 실제 데이터 분포이므로 순방향 KLD의 근사에 해당한다.

순방향 KLD의 기댓값은 교사 쪽에서 잡힌다. $p$가 확률을 준 곳에서 $q_\theta$가 0에 가까우면 로그 비율이 커지므로, 학생은 교사의 모든 모드(mode)를 덮어야 한다. 텍스트 분류처럼 클래스 수가 유한하면 두 분포 모두 모드가 적어 이 요구가 무리하지 않다. 개방형 생성에서는 교사의 모드가 학생이 표현할 수 있는 수보다 훨씬 많을 수 있다. 이때 학생은 모드들을 억지로 덮으려다 교사가 확률을 거의 주지 않는 빈 영역(void region)까지 높은 확률을 배정하고, 자유 생성에서 교사 기준으로 매우 드문 문장을 내놓는다.

역방향 KLD는 기댓값을 학생 쪽에서 잡는다.

$$
\theta=\arg\min_\theta \mathcal L(\theta)
=\arg\min_\theta \mathrm{KL}[q_\theta\Vert p]
=\arg\min_\theta\left[-\mathbb E_{x\sim p_x,\;y\sim q_\theta}\log\frac{p(y\mid x)}{q_\theta(y\mid x)}\right]
\tag{1}
$$

학생이 확률을 둔 곳에서 $p$가 작으면 벌점이 커진다. 반대로 학생이 어떤 모드를 포기해 $q_\theta\approx 0$이 되면 그 영역은 기댓값에 거의 기여하지 않는다. 그래서 학생은 주요 모드에 집중하고 긴 꼬리의 변형은 버린다. 논문은 이 성질이 다양성보다 정확성과 신뢰성이 중요한 생성 과제에 맞는다고 본다.

![가우시안 혼합 분포를 단일 가우시안으로 근사한 순방향·역방향 KLD 비교](/assets/img/posts/minillm-on-policy-distillation-of-large-language/figure2.png){: w="500" }
_그림 1. 혼합 분포를 단일 가우시안으로 맞춘 결과. 순방향 해는 봉우리 사이의 빈 구간까지 넓게 퍼지고, 역방향 해는 가장 큰 봉우리에 모인다 (논문 Figure 2)_

학습 데이터의 출처도 함께 바뀐다. SeqKD의 학생은 교사가 만든 문장을 외워야 하지만, 식 (1)의 학생은 자신이 만들 수 있는 문장 가운데 교사가 선호하는 쪽으로 이동하면 된다.

![시퀀스 수준 KD와 MiniLLM의 학습 흐름 비교](/assets/img/posts/minillm-on-policy-distillation-of-large-language/figure3.png){: w="800" }
_그림 2. 교사 샘플을 학습하는 SeqKD와 학생 샘플에 교사의 평가를 받는 MiniLLM (논문 Figure 3)_

## KL[q‖p]의 기울기를 토큰별 로그 비율로 분해하기

식 (1)은 기댓값을 잡는 분포 $q_\theta$ 자체가 $\theta$에 의존한다. 따라서 샘플 안쪽만 미분해서는 안 된다. 부록의 식 (21)은 적분 안의 곱을 미분하는 데서 출발한다.

$$
\nabla\left[q_\theta(y\mid x)\log\frac{p(y\mid x)}{q_\theta(y\mid x)}\right]
=q_\theta(y\mid x)\left(\log\frac{p(y\mid x)}{q_\theta(y\mid x)}-1\right)\nabla\log q_\theta(y\mid x)
$$

괄호 안의 $-1$은 로그 속 $q_\theta$를 미분하면서 생긴다. 시퀀스 확률을 토큰별 조건부 확률의 곱으로 풀면 다음 기울기를 얻는다.

$$
\nabla\mathcal L(\theta)=-\mathbb E_{x\sim p_x,\;y\sim q_\theta(\cdot\mid x)}\sum_{t=1}^{T}(R_t-1)\nabla\log q_\theta(y_t\mid y_{\lt t},x)
\tag{2}
$$

$$
R_t=\sum_{t'=t}^{T}r_{t'},\qquad
r_{t'}=\log\frac{p(y_{t'}\mid y_{\lt t'},x)}{q_\theta(y_{t'}\mid y_{\lt t'},x)}
$$

$r_{t'}$는 한 토큰의 품질 점수다. 교사가 그 토큰을 그럴듯하게 볼수록 커지고, 학생이 이미 높은 확률을 주고 있을수록 작아진다. 앞의 힘은 교사가 선호하는 문장으로 끌고, 뒤의 힘은 한 문장으로 확률이 몰리는 것을 막는다. $R_t$는 시점 $t$부터 끝까지 이 점수를 더한 값이다.

합이 1이 아닌 $t$에서 시작하는 근거는 인과성이다. 식 (21)의 마지막 단계를 풀어쓰면, $t$ 이전의 $r_{t'}$는 접두사 $y_{\lt t}$가 주어진 순간 상수가 된다. 또한 $\sum_{y_t}q_\theta\nabla\log q_\theta=\nabla\sum_{y_t}q_\theta=0$이므로, 상수와 $\nabla\log q_\theta(y_t\mid y_{\lt t},x)$의 곱은 기댓값에서 사라진다.

## 교사 로짓을 Q-함수로 두었을 때 나오는 같은 목적

부록 A.1은 같은 목적함수를 역강화학습(inverse reinforcement learning)에서 다시 유도한다. 접두사 $(y_{\lt t},x)$를 상태, 다음 토큰을 행동, $q_\theta$를 정책으로 두면 표준 KD는 시연을 모방하는 행동 복제(behavior cloning)에 대응한다. MiniLLM은 교사에게서 보상을 먼저 끌어낸 뒤 그 보상을 최대화하는 쪽에 대응한다.

논문은 교사의 출력 로짓 $f$를 Q-함수로 놓고 할인율을 $\gamma=1$로 가정한다. 소프트 벨만 방정식(soft Bellman equation)을 보상에 대해 정리하면 식 (9)가 된다.

$$
r(y_t,(y_{\lt t},x))=f(y_t,(y_{\lt t},x))-\log\sum_{y'\in V}\exp\left[f(y',(y_{\le t},x))\right]
\tag{9}
$$

첫 항의 상태는 $y_{\lt t}$이고 둘째 항의 상태는 $y_{\le t}$라서, 한 시점만 보면 소프트맥스가 되지 않는다. 시퀀스 전체로 합한 뒤 항을 한 칸씩 다시 묶으면 같은 상태의 로짓과 로그 분배함수가 짝을 이루고, 합은 $\sum_t\log p(y_t\mid y_{\lt t},x)$로 근사된다. 식 (12)~(14)를 비교하면 여기서 버린 것은 마지막 상태와 첫 상태의 로그 분배함수 차이다. $\gamma=1$이 아니면 둘째 항에 계수가 남아 이 정규화가 성립하지 않는다.

이 보상에 학생 분포의 엔트로피를 더한 최대 엔트로피 목적 $\mathcal J(\theta)$는 $-\mathrm{KL}(q_\theta\Vert p)$와 근사적으로 같다. 식 (9)의 보상이 맡는 몫은 $\log p$이고, 엔트로피에서 나온 $-\log q_\theta$가 더해져 앞 절의 로그 비율 $r_t$가 된다. 뒤에 나오는 보상 해킹은 이 틀에서 교사가 높은 보상을 주는 퇴화 문장을 정책이 찾아낸 경우로 읽을 수 있다.

## 단일 스텝 분해, 교사 혼합 샘플링, 길이 정규화가 각각 막는 실패

식 (2)를 몬테카를로 샘플링으로 그대로 계산하면 분산이 크고, 학생이 교사 점수만 높은 퇴화 문장을 찾아내며, 짧거나 빈 응답으로 쏠린다. 논문은 세 문제에 장치를 하나씩 붙인다.

### 현재 토큰은 어휘 전체로 계산한다

$R_t=r_t+R_{t+1}$로 나누면 기울기가 두 부분이 된다. $q_\theta(t)=q_\theta(\cdot\mid y_{\lt t},x)$이다.

$$
\nabla\mathcal L(\theta)=
\underbrace{\mathbb E\left[-\sum_{t=1}^{T}\nabla\,\mathbb E_{y_t\sim q_\theta(t)}[r_t]\right]}_{(\nabla\mathcal L)_{\mathrm{Single}}}
+\underbrace{\mathbb E\left[-\sum_{t=1}^{T}R_{t+1}\nabla\log q_\theta(y_t\mid y_{\lt t},x)\right]}_{(\nabla\mathcal L)_{\mathrm{Long}}}
\tag{3}
$$

바깥 기댓값은 $x\sim p_x$, $y\sim q_\theta(\cdot\mid x)$에 대한 것이다. 첫 항은 다음 항등식에서 나온다.

$$
\mathbb E_{y_t\sim q_\theta(t)}\left[(r_t-1)\nabla\log q_\theta(y_t\mid y_{\lt t},x)\right]=\nabla\,\mathbb E_{y_t\sim q_\theta(t)}[r_t]
$$

오른쪽 기댓값은 어휘 $V$에 대한 유한합이므로 샘플 하나로 추정할 필요 없이 정확히 계산해 미분할 수 있다. 정의를 대입하면 $-\mathbb E_{y_t\sim q_\theta(t)}[r_t]$는 접두사 $y_{\lt t}$에서 잰 토큰 단위 역방향 KLD다. Single은 주어진 접두사에서 다음 토큰 분포를 교사에 맞추고, Long은 지금 고른 토큰이 이후 생성 품질에 미치는 영향을 맡는다. 식 (3)에서 샘플링 분산은 접두사와 Long 쪽에만 남는다.

### 교사를 섞어 뽑고 중요도 가중치로 보정한다

작은 학생은 같은 구절을 반복하는 등 퇴화한 문장으로 교사에게 높은 점수를 받는 보상 해킹(reward hacking)을 일으키기 쉽다. 논문은 매 시점 교사와 학생을 섞은 분포에서 토큰을 뽑는다.

$$
\widetilde p(y_t\mid y_{\lt t},x)=\alpha\, p(y_t\mid y_{\lt t},x)+(1-\alpha)\, q_\theta(y_t\mid y_{\lt t},x)
\tag{4}
$$

샘플링 분포가 달라졌으므로 식 (5)는 두 항의 각 시점에 중요도 가중치 $w_t=\prod_{t'=1}^{t}\frac{q_\theta(y_{t'}\mid y_{\lt t'},x)}{\widetilde p(y_{t'}\mid y_{\lt t'},x)}$를 곱한다. 시점마다 비율이 곱해지면 분산이 누적되므로, 실제로는 현재 시점의 비율만 남긴다.

$$
w_t\approx\frac{q_\theta(y_t\mid y_{\lt t},x)}{\widetilde p(y_t\mid y_{\lt t},x)}
$$

버린 것은 접두사 $y_{\lt t}$가 학생이 아닌 혼합 분포에서 나왔다는 보정이다. 논문은 근사 전의 식 (5)를 불편 추정량으로 소개한다. 다만 식의 형태를 보면 곱이 $t$에서 멈추므로, $R_{t+1}$에 들어가는 $t$ 이후 토큰이 $\widetilde p$에서 나온 효과는 이 가중치에 포함되지 않는다고 해석할 수 있다.

근사한 가중치에는 유용한 성질이 있다. 식 (4)에서 $\widetilde p\ge(1-\alpha)q_\theta$이므로, 샘플링에 쓴 $q_\theta$로 계산한 비율은 $1/(1-\alpha)$를 넘지 않는다. 반대로 교사가 밀어 넣었지만 학생은 거의 뽑지 않을 토큰은 가중치가 0에 가까워진다.

### 남은 보상의 합을 평균에 가깝게 바꾼다

긴 응답은 $R_{t+1}$이 작아지는 경향이 있다. 학생이 자기 분포에서 토큰을 뽑는다면 $r_t$의 조건부 기댓값은 음의 KLD라서 0 이하이고, 더할 항이 많을수록 합의 기댓값이 내려간다. 응답을 일찍 끝내는 편이 유리해지는 셈이다. 이를 남은 길이로 나눈다.

$$
R_{t+1}^{\mathrm{Norm}}=\frac{1}{T-t-1}\sum_{t'=t+1}^{T}\log\frac{p(y_{t'}\mid y_{\lt t'},x)}{q_\theta(y_{t'}\mid y_{\lt t'},x)}
\tag{6}
$$

세 장치를 합친 최종 기울기는 다음과 같다.

$$
\nabla\mathcal L(\theta)=-\mathbb E_{\substack{x\sim p_x\\ y\sim\widetilde p(\cdot\mid x)}}\left[\sum_{t=1}^{T}w_t\left[
\nabla\sum_{y'\in V}q_\theta(y'\mid y_{\lt t},x)\log\frac{p(y'\mid y_{\lt t},x)}{q_\theta(y'\mid y_{\lt t},x)}
+R_{t+1}^{\mathrm{Norm}}\frac{\nabla q_\theta(y_t\mid y_{\lt t},x)}{q_\theta(y_t\mid y_{\lt t},x)}
\right]\right]
\tag{7}
$$

대괄호 안의 첫 항이 Single, 둘째 항이 길이로 정규화한 Long에 해당한다.

## 응답 256개를 모아 네 번 재사용하는 증류 루프

학습은 [RLHF](/posts/training-language-models-to-follow-instructions/)와 비슷한 두 단계다. 1단계에서 학생을 지시-응답 데이터 $\mathcal D$로 3 epoch 미세조정하고 검증 손실이 가장 낮은 체크포인트를 고른다. 2단계에서는 식 (7)의 기울기에 사전학습 말뭉치에서 계산한 언어모델링 손실 $\mathcal L_{\mathrm{PT}}=-\mathbb E_{d\sim\mathcal D_{\mathrm{PT}}}\log q_\theta(d)$의 기울기를 더한다. 이 항은 일반 NLP 벤치마크 성능을 보존하는 역할을 한다. Long 항에는 [PPO](/posts/proximal-policy-optimization-algorithms/)의 clipping도 적용한다.

Algorithm 1과 부록 B.1의 설정을 실행 순서로 옮기면 다음과 같다. `stop_grad`와 $\widetilde p$ 저장은 Algorithm 1에 명시된 단계가 아니라, 식 (7)의 $\nabla$ 위치와 응답 재사용 설정에 맞춰 보충한 부분이다.

```text
θ ← SFT 체크포인트 (검증 손실 최저)

repeat
    # 샘플 수집: 매 토큰 교사와 학생을 모두 평가
    p̃ = α·p + (1−α)·q_θ 에서 응답 y를 생성하고 p̃(y_t | y_<t, x)를 저장

    for 미니배치 (x, y) in 수집한 응답:            # 여러 inner epoch 반복
        logp, logq = 교사, 학생의 위치별 로그 확률   # [M, T, |V|]
        ρ_t = q_θ(y_t | y_<t, x) / p̃(y_t | y_<t, x)  # [M, T], 분모는 저장값
        w_t = stop_grad(ρ_t)

        # 어휘 전체 합: 현재 토큰
        L_single = −(1/M) Σ_{x,y} Σ_t w_t · Σ_{y'∈V} q_θ(y')·(logp(y') − logq(y'))

        # 샘플 기반: 이후 토큰의 정규화된 보상
        R_next = stop_grad(R^Norm_{t+1})             # 식 (6), 끝 경계는 별도 처리
        L_long = −(1/M) Σ_{x,y} Σ_t R_next · min(ρ_t, clip(ρ_t, 1−ε, 1+ε))

        L_pt = 사전학습 말뭉치 미니배치의 언어모델링 손실
        θ ← θ − η ∇(L_single + L_long + L_pt)
until 수렴
```

| 항목 | 2단계 설정 |
|---|---|
| 교사 혼합 비율 $\alpha$ | 0.2 |
| clipping $\epsilon$ | 0.2 |
| 학습률 / 미니배치 | 5e-6 / 64 |
| 한 번에 수집하는 문장 / inner epoch | 256 / 4 |
| 학습 스텝 / 최대 길이 | 5000 / 512 |
| 샘플링 temperature | 1 |
| 최종 체크포인트 선택 | 검증 세트 Rouge-L |

식을 코드로 옮길 때 어긋나기 쉬운 곳은 네 군데다.

- **미분을 끊는 위치.** 식 (7)에서 $w_t$와 $R_{t+1}^{\mathrm{Norm}}$은 $\nabla$ 바깥에 있다. 자동 미분용 손실로 바꿀 때 두 값을 상수로 두지 않으면 다른 기울기가 나온다.
- **$\widetilde p$의 시점.** $\widetilde p$에는 $q_\theta$가 들어 있지만, 중요도 가중치의 분모는 실제로 토큰을 뽑은 분포여야 한다. 응답을 여러 inner epoch에 재사용하면 $q_\theta$가 계속 바뀌므로 수집 시점의 값을 보관해야 한다.
- **식 (6)의 끝 경계.** 합의 항은 $T-t$개인데 분모는 $T-t-1$이다. $t=T-1$이면 분모가 0이 되고 $t=T$이면 합이 비므로, 마지막 두 위치의 처리를 따로 정해야 한다.
- **clipping의 방향.** $\min[\rho_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)]$를 구간별로 풀면 $\min(\rho_t,1+\epsilon)$와 같다. $\rho_t$가 $1+\epsilon$보다 크면 Long 기울기가 0이 되고, 아래쪽은 잘리지 않는다. 잘리지 않은 구간에서는 $\nabla\rho_t=\rho_t\nabla\log q_\theta$이므로, 근사 가중치 $w_t\approx\rho_t$를 쓴 식 (7)의 Long 항과 일치한다.

## 교사보다 높은 Rouge-L과 DollyEval에서 뒤집힌 칸

학습 데이터는 사람이 쓴 지시-응답 쌍 15K개로 이뤄진 `databricks-dolly-15K`다. 길이 초과 샘플을 거르고 검증 1K개, 테스트 0.5K개를 떼어 약 12.5K개로 학습했다. 교사도 같은 데이터로 미리 미세조정했다. $\mathcal D_{\mathrm{PT}}$로는 GPT-2 계열에 OpenWebText, 나머지에 RoBERTa 학습 말뭉치를 썼다.

GPT4 지표는 GPT-4가 모델 응답과 기준 답변에 매긴 1~10점의 총점 비율이고, R-L은 Rouge-L이다. VicunaEval의 기준 답변은 ChatGPT가 생성했다. 모든 값은 temperature 1에서 시드 5개로 생성한 결과의 평균이며, S-NI와 UnNI는 정답 길이가 11토큰 이상인 부분집합이다. 아래는 논문 Table 1에서 계열별로 학생 하나씩을 옮긴 것이다. GPT-2에서는 기준선에 뒤진 칸이 있는 340M을 골랐고, 굵은 글씨는 학생 중 최고값이다.

| 모델 | 방법 | Dolly GPT4 | Dolly R-L | SelfInst GPT4 | SelfInst R-L | Vicuna GPT4 | Vicuna R-L | S-NI R-L | UnNI R-L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 1.5B | 교사 | 58.4 | 27.6 | 42.9 | 14.3 | 48.6 | 16.3 | 27.6 | 31.8 |
| GPT-2 340M | SFT w/o KD | 51.9 | **25.5** | 39.6 | 13.0 | 42.3 | 16.0 | 25.1 | 32.0 |
| GPT-2 340M | KD | 51.6 | 25.0 | 39.2 | 12.0 | 42.8 | 15.4 | 23.7 | 31.0 |
| GPT-2 340M | SeqKD | 50.5 | 25.3 | 39.0 | 12.6 | **43.0** | 16.9 | 22.9 | 30.2 |
| GPT-2 340M | MiniLLM | **52.2** | 25.4 | **40.5** | **15.6** | 42.6 | **17.7** | **27.4** | **34.5** |
| OPT 13B | 교사 | 70.3 | 29.2 | 56.1 | 18.4 | 58.0 | 17.8 | 30.4 | 36.1 |
| OPT 1.3B | SFT w/o KD | 52.6 | 26.0 | 37.7 | 11.4 | 40.5 | 15.6 | 23.1 | 28.4 |
| OPT 1.3B | KD | 52.7 | 25.4 | 36.0 | 12.2 | 40.8 | 14.9 | 21.9 | 27.0 |
| OPT 1.3B | SeqKD | 51.0 | 26.1 | 36.6 | 12.7 | 42.6 | 16.6 | 21.4 | 28.2 |
| OPT 1.3B | MiniLLM | **60.7** | **26.7** | **47.0** | **14.8** | **50.6** | **17.9** | **28.6** | **33.4** |
| LLaMA 13B | 교사 | 79.0 | 29.7 | 75.5 | 23.4 | 65.1 | 19.4 | 35.8 | 38.5 |
| LLaMA 7B | SFT w/o KD | 73.0 | 26.3 | 69.2 | 20.8 | 61.6 | 17.5 | 32.4 | 35.8 |
| LLaMA 7B | KD | 73.7 | 27.4 | 70.5 | 20.2 | 62.7 | 18.4 | 33.7 | 37.9 |
| LLaMA 7B | SeqKD | 73.6 | 27.5 | 71.5 | 20.8 | 62.6 | 18.1 | 33.7 | 37.6 |
| LLaMA 7B | MiniLLM | **76.4** | **29.0** | **73.1** | **23.2** | **64.1** | **20.7** | **35.5** | **40.2** |

Table 1 전체에서 MiniLLM이 학생 중 최고가 아닌 칸은 셋이다. 표에 있는 340M의 DollyEval R-L과 VicunaEval GPT4, 그리고 OPT 2.7B의 DollyEval R-L로, 마지막은 SeqKD가 27.5, MiniLLM이 27.4였다. GPT-J 6B를 교사로 쓴 부록 Table 6에서도 DollyEval R-L이 뒤집혔다. GPT-2 760M 학생은 KD 26.7에 MiniLLM 25.8, GPT-2 1.5B 학생은 SFT 27.6에 MiniLLM 25.9였다.

두 표에서 Rouge-L이 뒤집힌 칸은 모두 학습 데이터와 같은 출처의 DollyEval에 있다. 논문도 Dolly 이외의 데이터에서 개선 폭이 대체로 더 크다고 보고, 이를 분포 외 일반화가 좋다는 신호로 해석한다. 340M의 DollyEval GPT4처럼 52.2와 51.9로 가까운 비교는 표에 분산이 함께 실려 있지 않아 우열을 강하게 읽기 어렵다.

LLaMA 7B의 VicunaEval R-L은 20.7로 교사의 19.4보다 높다. 저자들은 정답 접두사로 미세조정한 교사가 훈련과 추론의 불일치를 겪는 반면, MiniLLM은 학습 중에 학생이 생성한 응답을 보므로 이 불일치가 완화된다고 추측한다. 실제 응답은 식 (4)의 혼합 분포에서 뽑지만, $\alpha=0.2$이므로 학생 쪽 비중이 더 크다. 한편 340M의 UnNI에서는 SFT도 32.0으로 교사의 31.8을 넘었으므로, 교사를 넘는 현상 자체는 MiniLLM에만 국한되지 않는다.

사람 평가는 SelfInst에서 뽑은 프롬프트 50개로, 평가자에게 모델 이름을 가린 채 진행했다. LLaMA 7B 학생 기준으로 MiniLLM은 모든 기준선보다 선호되었고, 논문은 교사와 비슷한 수준이라고 보고한다. 교사 크기를 바꾼 실험에서는 GPT-2 125M(Table 1의 120M) 학생에 340M, 760M, 1.5B 교사를 붙였는데, MiniLLM은 계속 SeqKD를 앞섰고 교사가 클수록 학생 성능도 올랐다. OPT 1.3B 학생에서도 같은 경향이 보고되었다.

## 150토큰 이후 멈춘 오차 누적과 6토큰부터 벌어진 격차

학습 때는 정답 접두사를, 추론 때는 자기가 만든 접두사를 보는 차이에서 오는 오차가 노출 편향(exposure bias)이다. 논문은 이를 ExAccErr로 잰다.

$$
\mathrm{ExAccErr}(l)=\frac{R(l)-l\,\epsilon(l)}{l\,\epsilon(l)}\times 100\%
\tag{30}
$$

여기서 $R(l)$은 앞의 보상 합 $R_t$와 다른 양으로, 학생이 생성한 접두사 위에서 길이 $l$까지 누적한 교사 모방 오차다. $\epsilon(l)$은 clipping 임계값이 아니라 교사가 만든 접두사에서 잰 스텝당 평균 오차다. 둘의 차이만 남기면 저품질 접두사 때문에 추가된 몫이 상대값으로 나온다.

GPT-2 125M 학생과 1.5B 교사로 Dolly 테스트 세트에서 측정했을 때, 논문은 기준선의 오차가 생성 중에 계속 커지는 반면 MiniLLM은 훨씬 낮고 150토큰을 넘으면 누적이 멈춘다고 정리한다. 곡선을 나눠 보면 기준선도 처음 몇 토큰에서는 급락했다가 다시 오르고, SeqKD는 200토큰 부근부터 거의 평평하다. 끝까지 뚜렷하게 오르는 것은 KD로 40%를 넘고, MiniLLM은 20%를 조금 웃도는 수준에 머문다.

![생성 길이에 따른 ExAccErr 비교](/assets/img/posts/minillm-on-policy-distillation-of-large-language/figure6.png){: w="600" }
_그림 3. 생성이 길어질 때 노출 편향으로 추가되는 오차. 낮을수록 좋다 (논문 Figure 6)_

정답 길이별로 S-NI를 나누면 이득의 범위가 드러난다. 5토큰 이하에서는 모든 방법의 점수가 낮고 KD 방법들의 성능이 비슷했으며, 6토큰 이상에서 MiniLLM의 우위가 나타났다. 저자들은 짧은 응답의 출력 공간이 작아 학생이 교사의 모드를 대부분 덮을 수 있으므로 KLD 방향의 차이가 줄어든다고 설명한다. 학습 응답이 대체로 길어 생긴 분포 차이도 낮은 점수의 원인으로 든다. UnNI에서도 경향은 같았다. 앞의 성능표에 실린 S-NI와 UnNI 값은 이 우위가 나타난 긴 응답 구간의 결과다.

![S-NI 정답 길이 구간별 SFT 대비 Rouge-L](/assets/img/posts/minillm-on-policy-distillation-of-large-language/figure7.png){: w="600" }
_그림 4. 정답 길이 구간에 따라 달라지는 SFT 대비 Rouge-L 이득 (논문 Figure 7)_

확률 보정(calibration)은 LLaMA 7B에 제로샷 분류 프롬프트를 주고 레이블 단어의 확률로 기대 보정 오차(ECE)를 계산해 비교했다.

| 모델 | SST2 ECE | SST2 정확도 | BoolQ ECE | BoolQ 정확도 |
|---|---:|---:|---:|---:|
| 교사 | 0.025 | 93.0 | 0.356 | 74.5 |
| KD | 0.191 | 84.7 | 0.682 | 63.5 |
| SeqKD | 0.243 | 66.5 | 0.681 | 62.8 |
| MiniLLM | **0.099** | **89.7** | **0.502** | **67.8** |

MiniLLM은 비교한 학생 중 ECE가 가장 낮지만 교사와의 차이는 남아 있다. 저자들은 순방향 KLD가 빈 영역에 높은 확률을 밀어 넣는 것이 KD와 SeqKD의 보정을 해친다고 추정한다.

역방향 KLD의 예상 비용은 모드 손실이다. LLaMA 계열의 DollyEval에서 고유 4-gram 비율은 SFT 99.5, MiniLLM 99.0이었고, 테스트 세트 언어모델링 손실은 각각 3.89와 3.95였다. 논문은 이를 다양성이 보존된 결과로 본다. 두 지표는 언어적 복잡성과 실제 데이터 분포의 포괄 범위를 겨냥한 것이다. 한 프롬프트에 서로 다른 응답을 여러 개 내는 능력에 대해서는, 정확한 응답 하나면 충분한 응용이 많다는 논거를 제시한다. 후보를 여러 개 뽑아 쓰는 용도라면 이 다양성을 따로 확인해야 한다.

## 역방향 KLD는 줄었는데 응답은 무너진 ablation

GPT-2 1.5B 교사와 125M 학생에서 세 장치를 하나씩 뺀 결과다. 검증 점수는 각 실행의 최고값이고, Dolly 점수는 그 체크포인트의 테스트 결과다.

| 설정 | 검증 R-L | Dolly R-L |
|---|---:|---:|
| MiniLLM | **27.4** | **24.6** |
| 길이 정규화 제거 | 17.4 | 14.7 |
| 교사 혼합 샘플링 제거 | 22.3 | 20.4 |
| 단일 스텝 분해 제거 | 27.0 | 23.7 |

점수가 크게 떨어지는 것은 길이 정규화와 교사 혼합을 뺄 때다. 단일 스텝 분해는 학습 곡선의 분산을 줄이는 효과가 주로 보이고, 점수 차이는 상대적으로 작다.

길이 정규화나 교사 혼합을 빼도 학습 중 역방향 KLD는 감소했다. 논문 Figure 8에서 교사 혼합을 뺀 실행은 학습 후반에 전체 MiniLLM보다 낮은 역방향 KLD에 도달하며, 저자들은 그 구간을 보상 해킹으로 표시했다. 이때 모델이 배운 것은 교사 분포에서 확률이 높은 반복, 짧은 문자열, 무의미한 문자열이었다. 목적함수 값만 감시하면 이 실패를 정상 수렴으로 오인할 수 있으므로, 생성 결과를 평가하는 별도 지표가 필요하다. 논문이 최종 체크포인트를 검증 Rouge-L로 고르는 방식은 이 관찰과 맞는다.

LLaMA 계열의 생성 사례에서도 교사 혼합을 빼면 `we * to know`의 빈칸 후보를 묻는 지시에 `We to know`만 답하거나, 상품명에서 속성을 뽑으라는 지시에 입력을 거의 그대로 반복했다. 전체 MiniLLM은 두 지시의 형식을 따랐지만, 속성 추출에서 `980 PRO`를 색상으로 적는 오류가 있었다.

혼합 비율은 $\alpha=0.2$가 여러 모델에서 대체로 적합했고, 큰 모델일수록 $\alpha$ 선택에 덜 민감했다. 작은 학생을 증류할 때 먼저 조정해 볼 값이다.

![교사 혼합 비율 α에 따른 검증 Rouge-L](/assets/img/posts/minillm-on-policy-distillation-of-large-language/figure16.png){: w="600" }
_그림 5. 학생만으로 샘플링하는 α=0부터 교사만으로 샘플링하는 α=1까지의 검증 Rouge-L (논문 Figure 16)_

사전학습 손실 $\mathcal L_{\mathrm{PT}}$는 지시 이행 점수보다 기존 능력을 지키는 데 작용했다. SST2와 BoolQ 평균 정확도는 이 손실을 빼면 1.3B에서 70.2가 65.7로, 7B에서 78.8이 74.3으로 떨어졌다. 지시 이행 점수(Inst.)는 1.3B에서 52.8과 53.2, 7B에서 71.2와 71.1로 거의 같았다.

> Table 7의 캡션은 Inst.를 Dolly, SelfInst, Vicuna의 Rouge-L 평균으로 설명한다. 그런데 Table 1에서 OPT 1.3B MiniLLM의 세 R-L은 26.7, 14.8, 17.9이고 GPT4 점수는 60.7, 47.0, 50.6이다. 52.8은 R-L의 평균이 될 수 없으므로 GPT4 점수의 평균으로 읽는 편이 Table 1과 맞는다.
{: .prompt-info }

## 화이트박스 교사와 긴 응답이라는 적용 조건

식 (4)와 (7)은 교사와 학생이 같은 어휘 $V$ 위에서 내는 확률을 매 시점 요구한다. 생성된 텍스트만 돌려주는 API 교사에는 그대로 적용할 수 없고, 토큰 체계가 다른 모델 쌍이라면 어휘를 맞추는 방법이 추가로 필요하다. 교사의 응답을 한 번 만들어 두면 되는 SeqKD와 달리, 학습 중에도 샘플링과 손실 계산에 교사를 계속 실행해야 한다.

보고된 학습 시간은 LLaMA 13B에서 7B로 증류할 때 NVIDIA V100 32G GPU 16개로 10시간 미만이다. 이 수치만으로 기준선 대비 추가 비용을 계산할 수는 없으며, 1단계 미세조정과 교사 준비까지 포함한 예산은 따로 잡아야 한다.

실험 범위는 약 12.5K개의 지시-응답 쌍, 최대 길이 512, 7B 이하의 학생이다. 증류에 쓴 교사 신호도 출력 분포이며 중간 은닉 상태는 다루지 않았다. 응답이 길고 교사의 확률에 접근할 수 있으며 정확성이 다양성보다 중요한 과제가 논문의 근거와 가장 잘 맞는다. 짧은 정답을 내는 과제라면 더 단순한 KD와 먼저 비교할 이유가 있다.
