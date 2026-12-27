---
title: "The Surprising Effectiveness of Deleting Weights in LLM Post-Training"
seo_title: "Deletion Tuning 논문 리뷰: 가중치를 지워서 하는 LLM 사후학습"
date: 2026-11-15 01:04:17 +0900
permalink: /posts/deleting-weights/
categories:
  - AI
  - Paper Review
tags: [paper-review, llm, post-training, pruning, parameter-efficient-fine-tuning]
description: "Deletion Tuning의 연속 마스크 학습과 이진 마스크 배포, GRPO·SFT·SDFT의 성능 비교, 저장량과 망각의 측정 범위를 설명한다."
related: [flexibility-trap, llama-2-open-foundation-and-fine-tuned-chat-mode, paper-review-alignment-scaling, svdiff-compact-parameter-space-for-diffusion-fin]
paper:
  authors: "Jack Lu, Zhenbang Yang, Mike Lasby, Tejas Pote, Yani Ioannou, Mengye Ren"
  venue: "NeurIPS 2026"
  presentation: "Poster"
  institutions: ["New York University", "University of Calgary"]
  url: "https://agenticlearning.ai/deleting-weights/"
---

## gate projection의 가중치를 고정한 채 삭제 위치를 학습한다

Deletion Tuning은 사전학습 가중치를 고정하고, 배포할 때 어느 가중치를 0으로 만들지 학습하는 후속 학습(post-training) 방법이다. 학습 중에는 연속적인 마스크로 기울기를 계산하고, 배포 시에는 각 가중치를 원래 값으로 유지하거나 삭제하는 이진 마스크만 남긴다. 논문은 검증 가능한 보상을 사용하는 강화학습(RLVR), 지도 미세조정(SFT), 온폴리시 증류(on-policy distillation)에서 이를 평가하며, 각 설정에서 시험한 가장 큰 모델에서는 전체 미세조정(full fine-tuning, FFT)과 비슷한 정확도를 보고한다.

FFT는 모든 가중치를 갱신할 수 있고, LoRA는 저랭크(low-rank) 변화량을 학습한다. 비교 대상으로 사용한 Multiple Ticket Hypothesis(MTH)는 무작위로 선택한 일부 위치의 값을 갱신한다. Deletion Tuning이 학습하는 대상은 각 위치의 유지 여부다. 배포된 모델에서 유지한 가중치는 사전학습 값과 같으며, 삭제한 가중치는 0이다.

이 목적은 학습된 능력을 보존하면서 추론 비용을 줄이는 가지치기(pruning)와 구별된다. Deletion Tuning은 새로운 과제의 학습 손실을 줄이도록 삭제 위치를 선택한다. 무작위 초기화 네트워크 안에서 따로 학습할 부분망을 찾는 Lottery Ticket Hypothesis와 비교해도, 이미 사전학습된 값들을 고정한다는 조건이 다르다.

대상 선형층의 가중치와 학습할 로짓(logit)을 다음과 같이 둔다.

$$
W\in\mathbb{R}^{d_{\mathrm{out}}\times d_{\mathrm{in}}},
\qquad
G\in\mathbb{R}^{d_{\mathrm{out}}\times d_{\mathrm{in}}}.
$$

두 행렬에서 행은 출력 채널, 열은 입력 채널에 대응한다. 각 $G_{ij}$는 같은 위치의 $W_{ij}$를 유지할지 결정하며, 대상 층마다 독립적인 $G$가 있다. 삭제 위치가 적더라도 학습 중에는 **대상 가중치마다 로짓 하나**를 둔다.

논문은 모든 실험에서 MLP의 gate projection을 대상으로 삼는다. Llama와 Qwen2.5의 SwiGLU MLP는 층 입력을 $h$라고 쓰면 다음 구조를 가진다.

$$
\operatorname{down}\!\left(
\operatorname{SiLU}(\operatorname{gate}(h))
\odot
\operatorname{up}(h)
\right).
$$

gate projection의 출력은 up projection의 출력과 원소별로 곱해진 뒤 down projection으로 전달된다. 따라서 gate의 가중치를 바꾸면 이 중간 신호를 조절할 수 있다. 마스크는 $W$의 개별 원소에 적용하므로, 채널 전체를 제거하는 구조적 가지치기와는 다르다.

## 시그모이드로 학습하고 로짓의 부호로 배포한다

유지 여부를 나타내는 지시함수는 로짓의 부호가 바뀌지 않는 구간에서 일정하다. Deletion Tuning은 학습할 때 이를 시그모이드(sigmoid)로 완화한다. 총 학습 스텝을 $T$, 현재 스텝을 $t$, 양수인 선명도 계수를 $\alpha(t)$라고 하면 원문 식 (5)는 다음과 같다.

$$
\widetilde{W}(t)
=
W\odot\sigma\!\left(\alpha(t)G\right),
\qquad
\sigma(z)=\frac{1}{1+e^{-z}}.
\tag{5}
$$

$\odot$는 원소별 곱이다. 학습 중의 유효 가중치 $\widetilde W(t)$는 원래 가중치에 0과 1 사이의 계수를 곱한 값이며, 갱신되는 파라미터는 $G$뿐이다. 선명도는 선형으로 증가한다.

$$
\alpha(t)
=
\alpha_{\mathrm{start}}
+
\frac{t}{T}
\left(\alpha_{\mathrm{end}}-\alpha_{\mathrm{start}}\right).
\tag{6}
$$

$\alpha$가 커지면 시그모이드가 $G=0$ 주변에서 더 가파르게 변한다. 평가와 배포에는 원문 식 (7)의 이진 마스크를 사용한다.

$$
\widehat W
=
W\odot\mathbf 1[G>0].
\tag{7}
$$

$G_{ij}>0$이면 원래 값을 유지하고, 그렇지 않으면 0이 된다. 논문은 학습 종료 시 연속 마스크와 이진 마스크로 평가한 정확도의 차이가 최대 0.08%포인트라고 보고한다. 이는 평가 정확도의 차이에 관한 결과이며, 두 마스크의 모든 원소가 수치적으로 같다는 뜻은 아니다.

![고정된 가중치에 연속 마스크를 적용해 학습하고 이진 마스크로 배포하는 구조](/assets/img/posts/deleting-weights/figure1.png){: w="800" }
_그림 1. 학습은 로짓 $G$를 갱신하며, 배포할 때는 부호에 따라 가중치를 유지하거나 삭제한다._

식 (5)의 미분을 계산 순서로 풀어쓰면, 연속 마스크가 필요한 이유를 확인할 수 있다. $m_{ij}(t)=\sigma(\alpha(t)G_{ij})$라고 정의했을 때 과제 손실의 기울기는 다음과 같다.

$$
\frac{\partial\mathcal L_{\mathrm{task}}}{\partial G_{ij}}
=
\frac{\partial\mathcal L_{\mathrm{task}}}
{\partial\widetilde W_{ij}}
\,W_{ij}\,\alpha(t)\,
m_{ij}(t)\bigl(1-m_{ij}(t)\bigr).
$$

과제 손실이 요구하는 변화가 원래 가중치와 시그모이드의 미분을 거쳐 로짓에 전달된다. $\alpha$를 키우면 결정 경계는 날카로워지지만, $m_{ij}$가 0이나 1에 가까운 위치에서는 $m_{ij}(1-m_{ij})$가 작아진다.

초기 로짓에는 Wanda 중요도 점수를 사용한다.

$$
s_{ij}=|W_{ij}|\cdot\|X_j\|_2.
$$

$X_j$는 과제의 학습 분포에서 얻은 보정 프롬프트를 순전파했을 때 입력 채널 $j$에 모인 활성값이다. 가중치 크기와 그 입력 채널의 활성 크기를 함께 반영한다. 중요도가 높은 위치에는 양수 평균, 낮은 위치에는 음수 평균을 가진 정규분포를 사용한다.

$$
G_{ij}\sim
\begin{cases}
\mathcal N(0.03,\,0.01^2),
& s_{ij}\text{가 상위 }1-\eta\text{ 비율에 속할 때},\\
\mathcal N(-0.03,\,0.01^2),
& \text{그 밖의 경우}.
\end{cases}
\tag{8}
$$

기본값은 $\eta=1/2048$이다. 여기서 $\eta$는 낮은 중요도 그룹의 비율이며, 초기 이진 마스크의 정확한 삭제율은 아니다. 정규분포에서 표본을 뽑으므로 두 그룹 모두 평균과 반대 부호를 가질 가능성이 있다. 표준정규분포의 누적분포함수를 $\Phi$라고 하면 초기 gate 가중치의 기대 삭제 비율은

$$
\eta\Phi(3)+(1-\eta)\Phi(-3)\approx0.18\%
$$

가 된다. 이 값은 **gate projection의 가중치 수**를 기준으로 하며, 뒤의 실험에서 쓰는 전체 모델 가중치 기준 삭제율과는 분모가 다르다.

학습 중에는 삭제 개수를 고정하지 않는다. SFT와 GRPO는 과제 손실에 MaskLLM의 정규화 항을 더한다.

$$
-\lambda\|\widetilde W(t)\|_2^2.
$$

$\lambda$는 이 항의 강도를 정하는 계수다. 논문은 이 항이 큰 가중치를 유지하는 쪽으로 마스크를 약하게 유도한다고 설명하며, SDFT에서는 $\lambda=0$으로 둔다. 삭제 위치는 과제별 학습 목적에 따라 결정된다.

## 세 학습 목적함수가 같은 마스크 로짓을 갱신한다

세 학습 체계의 차이는 $G$에 전달되는 학습 신호에 있다. 이하 $\pi_\theta$는 현재 모델의 응답 분포이며, Deletion Tuning에서 실제로 갱신하는 파라미터는 $G$다. $x$는 프롬프트, $y$는 응답, $y_{<j}$는 $j$번째 토큰 앞의 접두사다.

### 고정 정답을 따르는 SFT

SFT는 데이터셋 $\mathcal D$에 미리 주어진 응답의 음의 로그우도를 최소화한다. 응답 길이를 $L=|y|$라고 하면 원문 식 (1)은 다음과 같다.

$$
\mathcal L_{\mathrm{SFT}}(\theta)
=
-\mathbb E_{(x,y)\sim\mathcal D}
\sum_{j=1}^{L}
\log\pi_\theta(y_j\mid x,y_{<j}).
\tag{1}
$$

각 토큰의 손실은 정답 토큰에 더 높은 확률을 주도록 로짓을 갱신한다. 이 식에는 응답 길이로 나누는 항이 없으며, 정답 응답을 현재 모델에서 샘플링하지 않는다.

### 그룹 내 보상을 비교하는 GRPO

Group Relative Policy Optimization(GRPO)은 갱신 전 정책 $\pi_{\theta_{\mathrm{old}}}$으로 프롬프트마다 $n$개 응답을 생성한다. 응답 $y^i$의 검증 보상을 $r^i$라고 하면 그룹 내 상대 이점은

$$
A^i=
\frac{r^i-\operatorname{mean}(r)}
{\operatorname{std}(r)}
$$

이다. 같은 응답의 모든 토큰에 이 값을 적용한다. 토큰별 중요도 비율은

$$
\rho_j^i=
\frac{\pi_\theta(y_j^i\mid x,y_{<j}^i)}
{\pi_{\theta_{\mathrm{old}}}(y_j^i\mid x,y_{<j}^i)}
$$

이며, 원문 식 (2)는 다음과 같다.

$$
\mathcal L_{\mathrm{GRPO}}(\theta)
=
-\mathbb E_{x,\{y^i\}}
\frac1n\sum_{i=1}^{n}
\frac1{|y^i|}
\sum_{j=1}^{|y^i|}
\min\!\left(
\rho_j^i A^i,\,
\operatorname{clip}(\rho_j^i,1-\epsilon,1+\epsilon)A^i
\right).
\tag{2}
$$

그룹 평균보다 보상이 높은 응답과 낮은 응답을 구분하는 역할은 $A^i$가 맡는다. 중요도 비율은 현재 정책과 샘플을 만든 정책의 차이를 반영한다. $\epsilon$은 clipping 범위 $[1-\epsilon,1+\epsilon]$를 정하며, clipping 항은 이 구간으로 잘라낸 비율을 사용한다. 바깥의 두 정규화 항은 응답 그룹과 각 응답의 토큰에 대한 평균이다.

GRPO에는 참조 모델과의 KL 페널티를 계수 $\beta$로 추가할 수 있다. 논문의 GSM8K 설정은 이 페널티를 사용하지 않고, SimpleRL-Zoo 설정은 $\beta=10^{-4}$를 사용한다. Deletion Tuning의 롤아웃(rollout)은 이진 마스크로 생성하며, $G$로 전달할 기울기는 연속 마스크를 통해 계산한다.

### 참고 응답을 보는 교사를 따르는 SDFT

Self-Distillation Fine-Tuning(SDFT)은 학생 모델이 생성한 응답을 대상으로 교사와 학생의 다음 토큰 분포를 맞춘다. 교사는 학생 파라미터의 지수이동평균(exponential moving average, EMA)으로 갱신된다.

$$
\theta_T\leftarrow
(1-\gamma)\theta_T+\gamma\theta.
\tag{3}
$$

$\gamma$는 EMA에 반영할 학생 파라미터의 비중이다. 교사 입력에는 같은 질문의 참고 응답 $d$가 추가되지만 학생은 이를 보지 않는다. 원문 식 (4)의 손실은 학생이 생성한 접두사마다 교사 분포에서 학생 분포로 향하는 KL 발산을 더한다.

$$
\mathcal L_{\mathrm{SDFT}}(\theta)
=
\mathbb E_{x,\,y\sim\pi_\theta(\cdot\mid x)}
\sum_{j=1}^{|y|}
\operatorname{KL}\!\left(
\pi_{\theta_T}(\cdot\mid d,x,y_{<j})
\,\middle\|\,
\pi_\theta(\cdot\mid x,y_{<j})
\right).
\tag{4}
$$

SFT가 정답 토큰 하나를 학습 목표로 삼는 데 비해, SDFT는 학생이 실제로 방문한 접두사에서 교사의 토큰 분포를 학습한다. Deletion Tuning에서는 식 (3)의 EMA를 가중치가 아닌 로짓에 적용한다.

$$
G_T\leftarrow(1-\gamma)G_T+\gamma G.
$$

학생과 교사가 공유하는 사전학습 가중치 $W$는 계속 고정한다. 실험에서는 학생의 롤아웃과 교사에 이진 마스크를 사용하며, $\gamma=0.01$로 설정한다. 저자들은 EMA 교사가 기준점을 제공한다는 이유로 SDFT의 마스크 정규화 계수를 0으로 둔다.

학습 체계별 Deletion Tuning 설정은 다음과 같다. 모든 행에서 $\eta=1/2048$을 사용한다.

| 학습 설정 | 학습률 | $\alpha_{\mathrm{start}}\rightarrow\alpha_{\mathrm{end}}$ | 정규화 계수 $\lambda$ |
|---|---:|---:|---:|
| GRPO | $3\times10^{-4}$ | $10^3\rightarrow10^4$ | $10^{-5}$ |
| SFT | $5\times10^{-4}$ | $10^2\rightarrow10^3$ | $10^{-5}$ |
| SDFT · ToolAlpaca | $5\times10^{-3}$ | $10^2\rightarrow10^4$ | $0$ |
| SDFT · Science | $3\times10^{-3}$ | $10^2\rightarrow10^3$ | $0$ |

Wanda 점수는 과제마다 한 번 계산한다. 보정 프롬프트 수는 GRPO와 SFT에서 2,048개, SDFT에서 32개다. 모든 실행은 AdamW, fp32 마스터 파라미터, bf16 혼합 정밀도, 그래디언트 체크포인팅을 사용한다.

식과 학습 조건을 실행 순서로 정리하면 다음과 같다.

```text
사전학습 가중치 W를 고정한다.
과제의 보정 프롬프트로 Wanda 점수를 계산하고 G를 초기화한다.

각 학습 스텝 t에서:
    식 (6)으로 alpha를 계산한다.

    SFT이면 고정된 프롬프트·정답 배치를 사용한다.
    GRPO 또는 SDFT이면 이진 마스크로 학생 응답을 생성한다.
    SDFT이면 참고 응답을 받은 교사의 이진 마스크로 목표 분포를 구한다.

    연속 마스크를 통해 과제 손실의 기울기를 계산한다.
    해당 설정의 정규화 항을 포함해 G만 갱신한다.
    SDFT이면 식 (3)을 G에 적용해 교사 로짓 G_T를 갱신한다.

평가에는 W ⊙ 1[G > 0]을 사용한다.
배포용으로 1[G > 0]을 비트 패킹하고 압축한다.
```

## MaskLLM과의 동치에는 그룹 제약 해제와 잡음 제거가 필요하다

Deletion Tuning은 MaskLLM에서 Wanda 초기화와 정규화 항을 가져온다. 부록 F는 두 방법의 순전파가 어떤 변경 아래 같아지는지도 설명한다.

MaskLLM은 연속된 $M$개 가중치를 그룹으로 묶고, 정확히 $N$개를 유지하는 $\binom MN$개 후보 패턴을 둔다. 각 후보의 로짓 $\pi_c$, 로짓 배율 $\kappa$, 온도 $\tau$, Gumbel 잡음 $g_c$를 사용해 식 (9)의 Gumbel-Softmax 확률을 계산하고, 그 확률로 후보 마스크를 가중 평균한다. 여기서 $\pi_c$는 후보 패턴의 로짓이며, 앞 절의 언어모델 정책 $\pi_\theta$와는 다른 기호다.

먼저 $M=2$, $N=1$로 두면 후보는 $(1,0)$과 $(0,1)$ 두 개다. 첫 번째 후보의 확률에서 분자와 분모를 같은 지수항으로 나누면 원문 식 (10)의 시그모이드 표현을 얻는다.

$$
\widetilde y_0
=
\sigma\!\left(
\frac{\kappa(\pi_0-\pi_1)+(g_0-g_1)}{\tau}
\right).
\tag{10}
$$

부록의 식 (11)은 두 독립 Gumbel 변수의 차이를 Logistic 잡음으로 표현한다. 여기까지는 두 가중치 중 하나를 유지해야 한다는 제약이 남는다.

이어서 그룹마다 유지 개수를 고정하는 제약을 제거하고, 각 가중치가 독립적으로 유지 여부를 선택하게 하면 식 (12)가 된다.

$$
\widetilde M_{ij}
=
\sigma\!\left(
\frac{\kappa G_{ij}+\xi_{ij}}{\tau}
\right),
\qquad
\xi_{ij}\sim\operatorname{Logistic}(0,1).
\tag{12}
$$

마지막으로 잡음을 0으로 두면

$$
\widetilde M_{ij}
=
\sigma\!\left(\frac{\kappa}{\tau}G_{ij}\right)
\tag{13}
$$

이므로, $\alpha=\kappa/\tau$로 놓았을 때 Deletion Tuning의 식 (5)와 같아진다. 동치가 성립하는 대상은 후보 구조 변경, 고정 유지 개수 제거, 잡음 제거를 거친 순전파다. Deletion Tuning은 이 비율에 해당하는 $\alpha$ 자체를 직접 선형으로 스케줄링한다.

## GRPO의 큰 모델에서는 FFT와 비슷하고 작은 모델에는 격차가 남는다

GRPO 실험은 두 설정으로 나뉜다. Llama는 GSM8K로 학습하고 평가한다. Qwen은 SimpleRL-Zoo 수학 코퍼스로 학습한 뒤 GSM8K, MATH500, Minerva Math, OlympiadBench, AIME24, AMC23의 평균 정확도를 보고한다.

| 설정 | 프롬프트 배치 | 프롬프트당 롤아웃 | 응답 길이 설정 | 학습 기간 | KL 계수 | 검증 간격 |
|---|---:|---:|---:|---|---:|---|
| Llama · GSM8K | 64 | 4 | 4,096토큰 | 3 epoch | 0 | 25스텝 |
| Qwen · SimpleRL-Zoo | 256 | 8 | 4,096토큰 | 150스텝 | $10^{-4}$ | 10스텝 |

Llama1B와 Llama3B는 Llama3.2-Instruct, Llama8B는 Llama3-8B-Instruct다. Qwen의 0.5B부터 14B까지는 Qwen2.5 base 모델이며, 추가로 Qwen3-30B-A3B를 평가한다. 아래 수치는 그리디 디코딩(greedy decoding)으로 평가한 저장 체크포인트 중 최고 검증 정확도다.

크기는 공개된 기본 체크포인트로부터 학습된 모델을 재구성하는 데 필요한 추가 저장량의 하한이다. 논문은 FFT와 다른 방법의 실수 파라미터를 모두 fp32로 계산하며, 파일 헤더·옵티마이저 상태·스케줄러·난수 상태를 제외한다. 단위는 논문의 이진 단위 표기인 MB를 따른다.

원문 Table 1과 Table 2의 FFT·Deletion Tuning 비교를 합치면 다음과 같다.

| 백본 | Base 정확도 (%) | FFT 정확도 (%) | Deletion Tuning 정확도 (%) | FFT 크기 (MB) | 마스크 크기 (MB) |
|---|---:|---:|---:|---:|---:|
| Llama1B | 1.21 | 60.50 | 54.44 | 4,714 | 1.0 |
| Llama3B | 53.53 | 82.49 | 81.49 | 12,256 | 3.1 |
| Llama8B | 60.27 | 83.24 | 83.55 | 30,633 | 8.4 |
| Qwen0.5B | 10.44 | 19.01 | 17.64 | 1,885 | 0.5 |
| Qwen3B | 37.73 | 44.35 | 41.98 | 11,772 | 2.7 |
| Qwen7B | 40.18 | 51.89 | 52.32 | 29,051 | 6.9 |
| Qwen14B | 44.37 | 54.87 | 55.43 | 56,343 | 11.4 |
| Qwen3-30B-A3B | 49.41 | 58.43 | 58.54 | 116,471 | 29.6 |

작은 백본에서는 삭제만으로 FFT의 정확도에 도달하지 못하는 경우가 있다. Llama8B와 Qwen7B 이상에서는 보고된 정확도가 FFT와 비슷하다. Qwen3-30B-A3B는 총 30B, 활성 3B 파라미터의 전문가 혼합 모델(mixture-of-experts, MoE)이다. 이 모델에서는 각 층의 128개 전문가 내부 gate projection에 마스크를 적용하고 라우터는 고정한다.

LoRA는 각 블록의 q/k/v/o와 gate/up/down, 총 일곱 projection을 학습한다. MTH의 99%·99.95%는 각각 전체 파라미터 중 1%·0.05%를 무작위로 선택해 갱신한다는 뜻이다. 세 비교 방법은 Deletion Tuning과 같은 데이터와 학습 스텝 수를 사용한다. 원문 Table 1에서 큰 두 백본의 추가 비교는 다음과 같다.

| 방법 | Llama8B 정확도 (%) | 크기 (MB) | Qwen7B 정확도 (%) | 크기 (MB) |
|---|---:|---:|---:|---:|
| LoRA $r=1$ | 83.38 | 10.0 | 52.13 | 9.6 |
| LoRA $r=4$ | 82.87 | 40.0 | 51.70 | 38.5 |
| MTH 99% | 83.31 | 443.6 | 52.03 | 420.7 |
| MTH 99.95% | 83.07 | 26.6 | 51.24 | 25.3 |

Deletion Tuning은 이 두 백본에서 LoRA·MTH와도 비슷한 정확도를 보이며, Table 1의 여섯 GRPO 실행 모두에서 저장량이 rank-1 LoRA보다 작다. 부록 H에서 FFT의 학습률과 KL 계수를 바꾼 결과, 최고 정확도는 Llama8B 83.24%, Qwen7B 51.93%로 이 비교를 바꾸지 않았다.

여섯 벤치마크의 평균이 비슷하다고 개별 과제에서도 우열이 같지는 않다. 부록 C의 Qwen7B 결과에서 Deletion Tuning은 AIME24에서 23.33%, FFT는 13.33%지만, AMC23에서는 각각 47.50%, 55.00%다.

Table 1의 여섯 GRPO 실행에서 전체 가중치의 0.05% 미만을 삭제했다. 부록 B의 마지막 저장 체크포인트에서 삭제율은 0.0347%부터 0.0459%까지다. 이 범위는 SFT·SDFT와 Table 2에 추가된 대형 모델의 삭제율을 포함하지 않는다.

## 128회 샘플링과 Wanda 대조가 보여주는 학습 효과

그리디 정확도 상승만으로는 기본 모델이 드물게 내던 정답을 더 자주 내게 된 것인지 구별하기 어렵다. 논문은 문제마다 온도 1.0으로 128개 응답을 생성하고, $k$번 안에 정답을 얻는 문제의 비율인 pass@$k$를 평가한다.

| 모델·평가 | 방법 | $k=1$ | $k=2$ | $k=8$ | $k=32$ | $k=128$ |
|---|---|---:|---:|---:|---:|---:|
| Llama8B · GSM8K | Base | 53.20 | 66.75 | 83.64 | 92.40 | 95.29 |
| Llama8B · GSM8K | Deletion Tuning | 81.75 | 88.51 | 95.75 | 98.44 | 99.62 |
| Qwen7B · SimpleRL-Zoo | Base | 27.35 | 38.75 | 56.18 | 66.26 | 74.01 |
| Qwen7B · SimpleRL-Zoo | Deletion Tuning | 49.39 | 53.22 | 64.64 | 73.23 | 80.08 |

_원문 Table 3. 모든 값의 단위는 %이며, 앞 절의 그리디 정확도와 평가 방식이 다르다._

격차는 $k=128$에서도 남는다. 저자들이 말하는 새로운 능력의 근거는 기본 모델이 주어진 128회 시도에서 풀지 못한 문제까지 학습 후 모델이 해결한다는 관찰이다. 유한한 샘플링 결과이므로, 기본 모델이 해당 정답을 생성할 확률이 정확히 0이었다고 판정하는 실험은 아니다.

초기화에 사용한 Wanda 자체가 성능 상승을 만드는지도 별도로 비교한다. Table 4와 부록 E에서는 학습 없이 Wanda로만 삭제한 모델을 $\eta=1/2$부터 $1/8192$까지 여덟 수준에서 평가하고, 그중 최고 정확도를 선택한다. 최선의 Wanda 결과도 여섯 백본 모두에서 기본 모델 정확도의 2.4%포인트 이내에 머무른 반면, 학습한 Deletion Tuning은 기본 모델 대비 최대 53.2%포인트 상승한다.

이 대조에서 Wanda 단독 모델은 잡음 없이 $G_{ij}=\pm0.03$으로 초기화하여 정확히 $\eta$ 비율을 삭제한다. 학습하는 Deletion Tuning은 식 (8)의 확률적 초기화를 사용한다. 따라서 이 실험은 같은 Wanda 점수에서 출발한 일회성 삭제와 과제 손실로 학습한 마스크를 비교한다. Wanda 초기화 없이도 같은 결과가 나온다는 검증은 아니다.

하이퍼파라미터 탐색은 Llama8B와 Qwen7B에서 수행한다.

$$
\eta\in\{1/2048,1/4096,1/8192\},\qquad
\mathrm{lr}\in\{10^{-4},3\times10^{-4}\},\qquad
\lambda\in\{0,10^{-5}\}.
$$

부록 G의 정확도 범위는 Llama8B에서 82.03–83.55%, Qwen7B에서 49.60–52.80%다. 학습률과 정규화 계수를 고정하고 $\eta$만 네 배 범위에서 바꿨을 때의 최대 차이는 각각 0.8%포인트와 1.7%포인트다. 기본 설정은 Llama8B에서 최고값을 얻지만, Qwen7B의 최고값은 $\eta=1/4096$, 학습률 $3\times10^{-4}$, $\lambda=0$에서 나온다.

## GSM8K 학습 중 기존 여섯 과제의 정확도를 유지한다

망각 실험은 GSM8K로 GRPO 학습을 진행하는 Llama1B·3B·8B를 대상으로 한다. 기존 과제 평가는 HellaSwag, MMLU, TruthfulQA, WinoGrande, IFEval, HumanEval의 여섯 벤치마크로 구성한다. 학습 중 새로운 과제에서 측정한 forward KL과 기존 과제 평균 정확도의 기본 모델 대비 변화를 함께 추적한다.

Deletion Tuning의 forward KL은 세 크기 모두에서 0.05 이하이며, 기존 과제 정확도는 학습 내내 기본 모델의 1%포인트 이내에 머문다. FFT는 348스텝에서 Llama1B의 KL이 1.0, Llama8B의 KL이 1.5에 이르고, 최종 기존 과제 정확도는 기본 모델보다 1.3–3.1%포인트 낮다. LoRA와 MTH는 KL이 0.4–1.3에 이르며 기존 과제 정확도가 최대 5.4%포인트 하락한다.

![GRPO 학습 중 forward KL과 기존 과제 정확도 변화를 비교한 그래프](/assets/img/posts/deleting-weights/figure2.png){: w="700" }
_그림 2. 위쪽은 GSM8K에서 측정한 forward KL, 아래쪽은 기존 여섯 과제 평균 정확도의 기본 모델 대비 변화다. 아래쪽 점선은 기본 모델 수준을 나타낸다._

MTH 99.95%는 전체 가중치의 0.05%를 갱신한다. 이는 이 세 Llama 모델에서 Deletion Tuning이 삭제한 약 0.035–0.046%와 비슷한 규모인데도 망각 양상은 다르다. 변경한 위치의 수만으로 유지 성능을 설명하기는 어렵다는 비교다.

저자들은 삭제 가능한 위치를 학습하면서 각 변경을 0으로 만드는 연산에 제한한 것이 기본 정책의 변화를 작게 유지한다는 가설을 제시한다. 낮은 KL과 적은 망각이 함께 관찰되지만, 이 비교만으로 삭제 연산의 인과 효과를 다른 학습 차이와 완전히 분리한 것은 아니다.

## 삭제로 만든 변화량은 FFT와 비슷한 기하를 보인다

가중치 분석은 Llama8B의 348스텝, Qwen7B의 100스텝 저장 체크포인트에서 수행한다. 사전학습 가중치를 $W_0$, 배포에 사용하는 유효 가중치를 $W_+$라고 하면 변화량은

$$
\Delta W=W_+-W_0
$$

이다. FFT에는 학습된 행렬, LoRA에는 병합한 행렬, Deletion Tuning에는 이진 마스크를 적용한 행렬을 사용한다.

식 (7)을 이 정의에 대입하면 마스크 대상인 gate projection 행렬에서 Deletion Tuning의 변화량은 다음처럼 쓸 수 있고, 마스크를 두지 않는 어텐션 및 up/down 선형층에서는 $\Delta W=0$이다.

$$
\Delta W
=
-W_0\odot\mathbf 1[G\le0].
$$

변화가 생기는 위치는 학습할 수 있지만, 그 위치의 변화량은 원래 값을 상쇄하는 값으로 제한된다. 논문은 이 변화량을 세 지표로 비교하며, 지표를 어텐션과 MLP 선형층에 걸쳐 평균하여 보고한다.

**안정 랭크(stable rank)**는 변화량의 에너지가 몇 개 방향에 분산되어 있는지 측정한다. $\Delta W\ne0$이고 그 특잇값이 $\sigma_1\ge\cdots\ge\sigma_q$, $q=\min(d_{\mathrm{out}},d_{\mathrm{in}})$일 때

$$
\operatorname{srank}(\Delta W)
=
\frac{\|\Delta W\|_F^2}{\|\Delta W\|_2^2}
=
\frac{\sum_{m=1}^{q}\sigma_m^2}{\sigma_1^2}.
$$

분모는 가장 큰 특잇값의 제곱이다. 한 방향이 대부분의 에너지를 차지하면 1에 가까워지고, 비슷한 에너지를 가진 방향이 $k$개면 $k$에 가까워진다. 행렬에 같은 상수를 곱해도 분자와 분모가 함께 변하므로 변화량의 전체 크기와는 구별되는 지표다.

**스펙트럼 이동(spectrum drift)**은 가중치 행렬의 특잇값이 얼마나 변했는지 측정한다. 이 식의 $\sigma(W)$는 시그모이드가 아닌 특잇값 벡터다.

$$
\operatorname{drift}
=
\frac{\|\sigma(W_+)-\sigma(W_0)\|_2}
{\|\sigma(W_0)\|_2}.
$$

분자는 학습 전후 특잇값 벡터 차이의 L2 노름이고, 분모는 사전학습 가중치의 특잇값 벡터가 갖는 L2 노름이다. 값이 작으면 특잇값들이 시작 위치에서 적게 이동했다는 뜻이다.

**주요 가중치 겹침(principal-weight overlap)**은 변경된 위치가 기본 모델의 주요 가중치에 얼마나 걸치는지 측정한다. 먼저 $W_0$의 최적 rank-128 근사 $W_0^{(128)}$에서 절댓값이 큰 상위 50% 위치를 선택한다.

$$
M_{\mathrm{princ}}
=
\operatorname{Top}_{50\%}
\!\left(|W_0^{(128)}|\right).
$$

원래 $W_0$의 원소 크기로 직접 순위를 매기는 정의가 아니다. 변경 위치 집합 $M_{\mathrm{update}}$에는 다음 상대 허용오차를 넘는 위치를 포함한다.

$$
|W_+(i,j)-W_0(i,j)|
>
10^{-3}\max\!\left(|W_0(i,j)|,|W_+(i,j)|\right).
$$

겹침 비율은

$$
\frac{|M_{\mathrm{princ}}\cap M_{\mathrm{update}}|}
{|M_{\mathrm{update}}|}
$$

이다. 주요 가중치 집합이 전체 위치의 절반이므로, 위치를 균일하게 무작위로 선택할 때의 기준값은 0.5다.

Deletion Tuning의 안정 랭크는 66–93으로, LoRA의 1–2보다 높고 MTH의 410–650보다 낮다. 스펙트럼 이동은 FFT의 1.4배 이내인 반면, LoRA $r=1$은 Llama8B에서 FFT보다 최대 84배 크다. 주요 가중치 겹침은 Deletion Tuning이 0.43–0.46, FFT가 0.41–0.46이며, LoRA는 0.48–0.50, MTH는 0.50이다.

![안정 랭크와 스펙트럼 이동 및 주요 가중치 겹침의 방법별 비교](/assets/img/posts/deleting-weights/figure3.png){: w="800" }
_그림 3. 지정된 GRPO 체크포인트에서 비교한 변화량의 기하. 채운 표식은 Llama8B, 빈 표식은 Qwen7B이며 주요 가중치 겹침의 무작위 기준은 0.5다._

LoRA는 변화량의 랭크를 $r$로 제한하고, MTH는 변경할 위치를 학습 전에 무작위로 고정한다. Deletion Tuning은 변경 위치를 학습하며 별도의 랭크 상한을 두지 않는다. 저자들은 이 차이가 FFT와 비슷한 기하를 얻는 데 도움이 된다고 해석한다. 분석 범위는 두 백본의 지정된 GRPO 체크포인트이며, 세 지표의 유사성이 정확도 일치를 보장하는 정리는 아니다.

이 절에 쓰인 식의 유도는 [특잇값 분해와 저랭크 근사](/posts/math-svd-low-rank/)에서 다룬다.

## SFT의 3B와 SDFT의 7B에서도 삭제 마스크를 학습한다

SFT 실험은 Llama1B와 Llama3B를 MMLU-Pro의 14개 과목과 BBEH의 23개 하위 과제에 **각각 따로 학습**한다. 각 공개 과제 세트를 75% 학습·25% 평가로 나누고, 유효 배치 크기 4로 과제당 400스텝 학습한 뒤 평가한다. 표의 정확도는 각 벤치마크에 속한 과제별 정확도의 평균이다.

SDFT는 Qwen2.5-7B-Instruct로 ToolAlpaca의 도구 사용과 Science를 학습한다. Science는 SciKnowEval의 Chemistry L-3 부분집합이다. 프롬프트 배치 32로 2 epoch 학습하고, warmup 비율 0.1의 cosine 스케줄을 사용한다. 교사 입력에 참고 응답 하나를 추가하며, ToolAlpaca는 100스텝마다, Science는 25스텝마다 검증한다.

| 학습 체계 | 평가·백본 | Base (%) | FFT (%) | Deletion Tuning (%) | FFT 크기 (MB) | 마스크 크기 (MB) |
|---|---|---:|---:|---:|---:|---:|
| SFT | MMLU-Pro · Llama1B | 10.37 | 16.97 | 18.62 | 4,714 | 1.0 |
| SFT | MMLU-Pro · Llama3B | 12.63 | 21.19 | 22.28 | 12,256 | 3.1 |
| SFT | BBEH · Llama1B | 2.17 | 8.35 | 5.65 | 4,714 | 1.0 |
| SFT | BBEH · Llama3B | 8.87 | 11.39 | 11.39 | 12,256 | 3.1 |
| SDFT | ToolAlpaca · Qwen7B | 41.24 | 68.04 | 69.07 | 29,051 | 27.1 |
| SDFT | Science · Qwen7B | 32.35 | 71.20 | 70.61 | 29,051 | 47.1 |

_원문 Table 5·6. SDFT 수치는 각 과제 평가기의 exact-match 정확도다. SFT의 저장량은 과제별 어댑터에 관한 값이며, 모든 과제의 어댑터를 합한 크기가 아니다._

SFT에서는 Llama3B의 두 벤치마크 모두 FFT와 비슷하거나 높은 정확도를 얻는다. 그러나 Llama1B의 BBEH에는 격차가 남는다. MMLU-Pro의 작은 모델에서 얻은 결과를 모든 SFT 과제에 적용할 수는 없다. 부록 H는 Llama3B MMLU-Pro에서 FFT 학습률을 $10^{-6}$, $3\times10^{-6}$, $10^{-5}$로 탐색했으며, 표의 FFT 결과보다 높은 정확도를 얻지 못했다.

SDFT의 두 과제에서도 FFT와 가까운 정확도를 얻지만, 마스크 크기는 GRPO의 Qwen7B 결과보다 크다. 어댑터의 저장량은 모델 크기뿐 아니라 과제와 학습 체계에 따라서도 달라진다.

## 작은 배포 마스크에도 학습용 로짓 행렬은 필요하다

배포 시에는 대상 가중치마다 유지 여부 한 비트만 있으면 된다. 논문은 이 비트를 NumPy로 패킹한 뒤 zstd로 압축한다. Table 1의 여섯 GRPO 실행에서는 대부분의 비트가 유지를 나타내므로, 압축 후 크기가 대상 가중치당 약 0.03비트까지 줄어든다.

부록 A의 저장량 계산에서 FFT는 전체 파라미터의 fp32 값, LoRA는 두 저랭크 인자 행렬의 fp32 값, MTH는 활성 위치의 fp32 값과 압축한 위치 마스크를 저장한다. Deletion Tuning은 압축한 이진 마스크만 저장한다. 유지할 값은 기본 체크포인트에서 읽고, 삭제할 값은 0으로 정해져 있기 때문이다. 표의 작은 마스크만으로 기본 모델 없이 추론할 수 있는 것은 아니다.

학습 비용은 배포 저장량과 다르다. 학습 중에는 대상 가중치마다 실수 로짓을 두고 그 기울기와 옵티마이저 상태를 관리해야 한다. 저자들이 밝힌 학습 메모리 관계는 FFT보다 작고 LoRA보다 크다는 것이다. 실험에는 H200을 사용하며 3B 이하 백본은 GPU 한 장, 더 큰 모델은 여러 GPU와 FSDP를 사용한다. SFT와 사후 분석에는 L40S를 사용한다.

과제 전환을 구현할 때는 식 (7)의 기준 행렬이 원래 $W$라는 점도 유지해야 한다. 이 식을 두 번 적용하면, 과제 A의 마스크를 이미 덮어쓴 행렬에 과제 B의 마스크를 곱한 결과는

$$
W\odot M_A\odot M_B
$$

가 된다. 이는 B의 목표인 $W\odot M_B$와 일반적으로 다르다. A에서 0으로 만든 위치를 B에서 유지해야 한다면 원래 값을 복구할 수 있어야 한다.

논문의 망각 실험은 새로운 과제 하나를 학습하는 동안 기존 평가 성능을 추적한다. 여러 과제를 순차적으로 학습하는 지속학습(continual learning), 서로 다른 과제의 마스크 병합, 작은 후보 가중치 집합에만 로짓을 두는 학습은 후속 연구로 제안한다. $N\!:\!M$, 채널, 블록 단위의 마스크로 적응과 모델 압축을 함께 수행하는 방안도 제안 단계이며, 현재의 비구조적 삭제 결과를 그 구조들의 정확도나 추론 가속 성능으로 환산할 수는 없다.
