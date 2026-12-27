---
title: "Motion Attribution for Video Generation"
seo_title: "Motive 논문 리뷰: 비디오 움직임에 영향을 준 학습 클립 찾기"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/motion-attribution-for-video-generation/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-generation, data-attribution, diffusion, fine-tuning]
description: "비디오 생성 모델의 움직임에 영향을 준 학습 클립을 찾는 Motive를 정리한다. 움직임 가중 손실의 gradient를 512차원으로 투영해 순위를 만들고, 상위 10%로 미세조정한 결과와 계산 비용, 적용 범위를 함께 살펴본다."
related: [v-jepa-2-self-supervised-video-models-enable-und, stable-video-diffusion-scaling-latent-video-diff, flow-matching]
paper:
  authors: "Xindi Wu, Despoina Paschalidou, Jun Gao, Antonio Torralba, Laura Leal-Taixé, Olga Russakovsky, Sanja Fidler, Jonathan Lorraine"
  venue: "ICML 2026"
  presentation: "Oral"
  institutions: ["NVIDIA", "Princeton University", "MIT", "University of Michigan", "University of Toronto", "Vector Institute"]
  notable_authors: ["Antonio Torralba", "Sanja Fidler", "Olga Russakovsky"]
  url: "https://research.nvidia.com/labs/sil/projects/MOTIVE/"
  arxiv: "https://arxiv.org/abs/2601.08828"
---

Motive는 비디오 생성 모델을 미세조정할 때 어떤 학습 클립이 움직임에 영향을 주는지 점수로 매기는 gradient 기반 데이터 귀속(data attribution) 방법이다. 움직이는 위치에 가중치를 둔 손실의 gradient를 512차원으로 투영하고, 질의 영상과 학습 클립 사이의 코사인 유사도로 순위를 만든다.

이 순위의 상위 10%만으로 미세조정한 Wan2.1-T2V-1.3B는 VBench Dynamic Degree가 기본 모델의 39.6%에서 47.6%로 올랐다. 같은 모델의 Motion Smoothness는 96.3%로 기본 모델과 같다. 별도로 진행한 사람 평가에서 Motive는 기본 모델 대비 74.1%의 승률을 얻었다.

## 클립 전체의 gradient로 귀속하면 배경이 순위에 섞인다

데이터 귀속의 고전적인 출발점은 영향 함수(influence function)다. 학습 샘플 $\mathbf{x}_n$의 가중치를 조금 올렸을 때 테스트 샘플의 손실이 얼마나 변하는지를 다음과 같이 근사한다.

$$
I(\mathbf{x}_n, \mathbf{x}_{\text{test}}) = -\nabla_\theta \mathcal{L}(\theta; \mathbf{x}_{\text{test}})^\top \mathbf{H}_\theta^{-1} \nabla_\theta \mathcal{L}(\theta; \mathbf{x}_n) \tag{4}
$$

$\mathbf{H}_\theta$는 학습 손실의 평균 Hessian이고, 그 역행렬은 손실 지형의 곡률을 반영한다. 최근의 모델과 데이터셋 규모에서는 이 역행렬을 계산하거나 저장하는 것이 현실적이지 않다. 그래서 TracIn과 TRAK 같은 실용적 방법은 gradient의 내적이나 투영으로 영향을 근사한다.

확산 모델에서는 문제가 하나 더 붙는다. gradient 크기가 timestep에 따라 체계적으로 달라, 크기가 큰 timestep과 맞물린 샘플이 실제보다 영향력 있어 보인다. Diffusion-ReTrac은 gradient를 정규화하고 timestep과 노이즈를 부분 샘플링해 이 편향을 줄였다. Motive는 이 정규화된 점수를 출발점으로 삼는다.

이 계열의 방법은 이미지의 정적인 내용을 설명하는 데 맞춰져 있다. 비디오에 그대로 적용하면 물체·질감·배경이 비슷한 클립이 높은 점수를 받고, 움직임의 유사성은 그 안에 묻힌다. 논문은 해결할 과제로 세 가지를 든다.

- 정적 배경 대신 움직이는 영역에 귀속을 집중시키는 것
- 시간 축으로 길어진 시퀀스의 gradient 비용을 감당하는 것
- 속도·가속도·궤적 일관성처럼 단일 프레임으로는 잴 수 없는 시간 관계를 포착하는 것

## Hessian 역행렬에서 512차원 코사인 유사도까지

Motive는 식 (4)의 역 Hessian을 항등행렬로 대체한다. 이때 남는 gradient 내적의 의미는 1차 전개를 덧붙여 보면 드러난다. 파라미터를 학습 샘플의 손실이 줄어드는 방향인 $\theta' = \theta - \eta \nabla_\theta \mathcal{L}(\theta; \mathbf{x}_n)$으로 옮기면 질의의 손실은 다음처럼 변한다.

$$
\mathcal{L}(\theta'; \mathbf{x}_{\text{test}}) \approx \mathcal{L}(\theta; \mathbf{x}_{\text{test}}) - \eta\, \nabla_\theta \mathcal{L}(\theta; \mathbf{x}_{\text{test}})^\top \nabla_\theta \mathcal{L}(\theta; \mathbf{x}_n)
$$

1차 근사에서는 내적이 클수록 그 샘플로 학습할 때 질의의 손실이 더 줄어든다. 식 (4)에는 음의 부호가 있지만 식 (5) 이후의 점수는 내적을 그대로 쓰므로, 높은 점수가 질의에 도움이 되는 클립을 가리킨다.

### 같은 timestep과 노이즈로 짝을 맞춘다

단위 gradient를 $\mathbf{u}(\mathbf{x}; t, \epsilon) = \nabla_\theta \mathcal{L}_{\text{diff}}(\theta; \mathbf{x}, t, \epsilon) / \lVert \nabla_\theta \mathcal{L}_{\text{diff}}(\theta; \mathbf{x}, t, \epsilon) \rVert$로 줄여 쓰면, 기존 점수인 식 (5)와 Motive의 식 (6)은 다음처럼 비교된다.

$$
I_{\text{diff}} = \Big( \frac{1}{\lvert \mathcal{T}_{\text{test}} \rvert} \sum_{(t,\epsilon) \in \mathcal{T}_{\text{test}}} \mathbf{u}(\mathbf{x}_{\text{test}}; t, \epsilon) \Big)^{\!\top} \Big( \frac{1}{\lvert \mathcal{T}_n \rvert} \sum_{(t,\epsilon) \in \mathcal{T}_n} \mathbf{u}(\mathbf{x}_n; t, \epsilon) \Big)
$$

$$
I^1_{\text{diff}} = \frac{1}{\lvert \mathcal{T} \rvert} \sum_{(t,\epsilon) \in \mathcal{T}} \mathbf{u}(\mathbf{x}_{\text{test}}; t, \epsilon)^\top \mathbf{u}(\mathbf{x}_n; t, \epsilon)
$$

식 (5)를 전개하면 서로 다른 $(t, \epsilon)$에서 나온 gradient끼리의 내적까지 평균에 들어간다. 식 (6)은 양쪽을 같은 $(t, \epsilon)$에서 평가한 항만 남긴다. 클립마다 노이즈를 따로 추첨할 때 생기는 점수 차이가 줄어 순위가 안정된다.

식 (7)은 여기서 더 줄여 하나의 $(t_{\text{fix}}, \epsilon_{\text{fix}})$만 모든 쌍에 공유한다. 추첨이 하나뿐이어도 모든 학습 클립이 같은 조건에서 평가되므로 상대 순서는 비교할 수 있다는 논리다. 샘플당 비용은 $\lvert \mathcal{T} \rvert$번의 순전파·역전파에서 한 번으로 준다.

### Fastfood로 투영한 뒤 정규화한다

gradient 전체를 클립마다 저장하는 비용은 $\mathcal{O}(\lvert \mathcal{D} \rvert D)$다. 실험에서 $D$는 1,418,996,800이다. Motive는 Johnson–Lindenstrauss 투영을 Fastfood 구조로 구현해 $D' = 512$차원만 남긴다.

$$
\mathbf{P} := \frac{1}{\xi \sqrt{D'}}\, \mathbf{S}\mathbf{Q}\mathbf{G}\boldsymbol{\Pi}\mathbf{Q}\mathbf{B} \in \mathbb{R}^{D' \times D} \tag{8}
$$

$$
\tilde{\mathbf{g}}(\theta, \mathbf{x}) := \frac{\mathbf{P}\, \nabla_\theta \mathcal{L}_{\text{diff}}(\theta, \mathbf{x}, t_{\text{fix}}, \epsilon_{\text{fix}})}{\lVert \mathbf{P}\, \nabla_\theta \mathcal{L}_{\text{diff}}(\theta, \mathbf{x}, t_{\text{fix}}, \epsilon_{\text{fix}}) \rVert} \tag{9}
$$

$\mathbf{B}$는 무작위 부호 대각행렬, $\mathbf{Q}$는 Walsh–Hadamard 행렬, $\boldsymbol{\Pi}$는 무작위 순열, $\mathbf{G}$는 가우시안 대각행렬, $\mathbf{S}$는 크기를 조정하는 대각행렬이며 $\xi$는 분산을 맞추는 상수다. 조밀한 $D' \times D$ 행렬 대신 $\mathcal{O}(D)$ 크기의 구조화된 상태만 들고 있으면 된다. 정규화를 투영 뒤에 하므로 두 벡터의 내적인 식 (10)은 투영 공간의 코사인 유사도가 된다.

### 두 근사가 순위를 보존하는 정도

투영 차원별로 전체 gradient 순위와의 Spearman 상관을 재면 $D' = 128$에서 46.9%, 512에서 74.7%, 1024에서 75.7%, 2048에서 76.1%다. 512를 넘으면 이득이 작아져 논문은 512를 택했다.

단일 timestep은 $t = 751$로 고정한다. 10개 timestep을 고르게 써서 계산한 기준 순위와의 상관은 66%다. 높은 timestep은 노이즈가 움직임을 가리고, 낮은 timestep은 거의 완성된 영상 위에서 세부를 다루므로 중간 지점을 골랐다는 설명이다. 논문은 751을 1000스텝 궤적의 중간점이라 부르지만 인덱스의 산술적 중앙과는 다르다. 재현할 때는 사용하는 flow matching 스케줄에서 이 값이 어떤 노이즈 수준에 해당하는지 확인해야 한다.

두 상관은 각각 다른 기준 순위에 대해 잰 값이다. 투영과 단일 timestep을 함께 적용한 최종 순위가 기준에서 얼마나 벗어나는지는 이 수치만으로 알 수 없다.

## AllTracker 변위를 잠재 격자의 손실 가중치로 옮기기

여기까지의 점수는 클립 전체의 손실을 쓰므로 외형과 움직임이 섞여 있다. Motive는 손실을 위치별로 나누고, 움직임이 큰 위치에 더 큰 가중치를 준다.

![Motive의 움직임 gradient 계산과 영향 점수 산출 흐름](/assets/img/posts/motion-attribution-for-video-generation/figure1.png){: w="700" }
_그림 1. (논문 Figure 1) 위쪽은 움직임 검출에서 움직임 가중 손실의 gradient까지, 아래쪽은 투영된 gradient로 순위를 만들어 영향이 큰 클립을 고르는 과정이다._

먼저 AllTracker로 $A = \mathcal{A}(\mathbf{v}) \in \mathbb{R}^{F \times H \times W \times 4}$를 얻는다. 앞의 두 채널이 픽셀 변위 $\mathbf{D}_f(h, w)$이고, 나머지 두 채널은 가시성과 신뢰도다. 변위의 크기 $M_f(h, w) = \lVert \mathbf{D}_f(h, w) \rVert_2$를 클립의 모든 프레임과 픽셀에 걸쳐 min–max 정규화한다.

$$
\mathbf{W}(f, h, w) = \frac{M_f(h, w) - m_{\min}}{m_{\max} - m_{\min} + \zeta}, \qquad \zeta = 10^{-6} \tag{13}
$$

정규화의 목적은 움직임의 절대 크기에서 오는 편향을 줄이고, 클립 안에서 어디가 상대적으로 많이 움직이는지를 강조하는 것이다. 손실은 VAE 잠재 공간에서 계산되므로 식 (14)는 $\mathbf{W}$를 쌍선형 보간으로 $(H/s, W/s)$ 격자에 맞춘 $\tilde{\mathbf{W}}$로 바꾼다. Wan2.1에서는 $s = 8$, 잠재 채널 수 $C = 16$이다.

잠재 위치 $(f, \tilde{h}, \tilde{w})$마다 예측과 목표의 제곱오차 $\tilde{\mathcal{L}}$를 구하고(식 15), 가중 평균을 낸다.

$$
\mathcal{L}_{\text{mot}}(\theta; \mathbf{v}, \mathbf{c}) = \frac{1}{F_{\mathbf{v}}} \operatorname*{mean}_{f, \tilde{h}, \tilde{w}} \Big[ \tilde{\mathbf{W}}_{\mathbf{v},\mathbf{c}}(f, \tilde{h}, \tilde{w}) \cdot \tilde{\mathcal{L}}_{\theta,\mathbf{v},\mathbf{c}}(f, \tilde{h}, \tilde{w}) \Big] \tag{16}
$$

목표값은 노이즈일 수도 속도일 수도 있어 확산과 [flow matching](/posts/flow-matching/)에 모두 적용된다. 최종 점수는 $\mathbf{g}_{\text{mot}} := \nabla_\theta \mathcal{L}_{\text{mot}}$을 식 (9)와 같은 방식으로 투영·정규화한 뒤 내적한 값이다.

$$
I_{\text{mot}}(\mathbf{v}_n, \hat{\mathbf{v}}) = \tilde{\mathbf{g}}_{\text{mot}}(\theta, \hat{\mathbf{v}})^\top \tilde{\mathbf{g}}_{\text{mot}}(\theta, \mathbf{v}_n) \tag{17}
$$

마스크가 gradient에 작용하는 방식은 식 (16)을 미분하면 보인다. $\tilde{\mathbf{W}}$는 $\theta$와 무관하므로, 잠재 위치의 집합을 $\Omega_{\mathbf{v}}$, 그 원소를 $p = (f, \tilde{h}, \tilde{w})$라 하면 다음과 같다.

$$
\mathbf{g}_{\text{mot}}(\theta, \mathbf{v}) = \frac{1}{F_{\mathbf{v}} \lvert \Omega_{\mathbf{v}} \rvert} \sum_{p \in \Omega_{\mathbf{v}}} \tilde{\mathbf{W}}_{\mathbf{v},\mathbf{c}}(p)\, \nabla_\theta \tilde{\mathcal{L}}_{\theta,\mathbf{v},\mathbf{c}}(p)
$$

가중치가 0에 가까운 배경 위치의 gradient는 합에 거의 기여하지 않는다. 질의에도 같은 절차를 적용하므로, 점수가 높으려면 학습 클립의 동적 영역에서 나온 gradient가 질의의 동적 영역에서 나온 gradient와 방향이 맞아야 한다. 가중은 손실에만 걸리고 노이즈 주입과 생성 과정은 그대로여서, 움직임 가중치가 노이즈와 얽히지 않는다.

![원본 프레임과 움직임 가중치를 씌운 프레임의 비교](/assets/img/posts/motion-attribution-for-video-generation/figure9.jpg){: w="700" }
_그림 2. (논문 Figure 9) 일곱 영상의 원본 프레임과 움직임 가중치를 씌운 프레임을 세 시점에서 비교했다. 회색에 가까운 영역일수록 손실에서 비중이 낮다._

식의 형태에서 이 마스크가 분리하는 범위도 읽을 수 있다. 가중치는 오차를 **어디서** 재는지를 바꾸며, 그 위치의 제곱오차에는 움직이는 물체의 질감과 형태 오차도 들어 있다. 또 $M_f$는 변위의 크기만 쓰므로 방향이나 가속도는 마스크에 직접 반영되지 않는다. 이런 정보는 모델의 gradient를 통해 간접적으로만 점수에 들어온다고 해석할 수 있다.

## 1/F 보정은 코사인 점수에서 소거되고, 81프레임 표준화가 남는다

gradient 크기는 프레임 수에 따라 달라지므로 긴 영상 쪽으로 점수가 치우칠 수 있다. 논문은 식 (11)에서 gradient를 프레임 수 $F$로 나누고, 식 (16)에도 $1/F_{\mathbf{v}}$를 넣는다. Algorithm 1의 6행은 $\mathbf{g}_{\text{mot}}$을 다시 $F$로 나눈다.

그런데 식 (17)의 정규화까지 적용하면 클립마다 곱해지는 양의 상수는 점수에서 사라진다. 임의의 $a > 0$에 대해 다음이 성립하기 때문이다.

$$
\frac{\mathbf{P}(a\,\mathbf{g}_{\text{mot}})}{\lVert \mathbf{P}(a\,\mathbf{g}_{\text{mot}}) \rVert} = \frac{\mathbf{P}\,\mathbf{g}_{\text{mot}}}{\lVert \mathbf{P}\,\mathbf{g}_{\text{mot}} \rVert}
$$

$a = 1/F$로 두면 프레임 수로 한 번 나누든 두 번 나누든 $I_{\text{mot}}$은 같다. 식 (13)의 분모도 클립별 상수이므로 같은 이유로 소거된다. 마스크에서 점수에 실제로 남는 것은 $m_{\min}$을 뺀 뒤의 상대적인 가중치 분포다.

> $1/F$ 보정은 정규화하지 않은 gradient의 크기나 내적을 비교할 때 의미가 있다. 식 (17)의 코사인 점수를 쓴다면 길이 편향은 입력 단계에서 다뤄야 한다.
{: .prompt-info }

실험에서 그 역할을 하는 것은 모든 영상을 16fps, 81프레임으로 맞추는 표준화다. 표준화하지 않으면 점수와 영상 길이의 상관이 78.0%에 이르고, 표준화는 이 허위 상관을 54.0% 줄였다고 보고된다. 54.0%가 상대 감소율인지 상관계수의 차이인지는 논문의 서술만으로 구분되지 않는다.

논문의 ablation은 식 (11)의 나눗셈과 프레임 수 표준화를 따로 떼어 비교하지 않는다. 위의 소거를 고려하면 개선은 표준화에서 왔다고 해석하는 편이 식과 맞는다.

![프레임 길이 정규화 여부에 따른 float 질의의 상위 클립 비교](/assets/img/posts/motion-attribution-for-video-generation/figure4.jpg){: w="800" }
_그림 3. (논문 Figure 4) 가운데 패널은 정규화하지 않은 상위 클립으로 공통된 움직임이 보이지 않고, 오른쪽 패널은 정규화한 상위 클립으로 파도·부유물·서핑이 모인다. 논문 캡션의 좌우 표기는 그림 속 패널 제목과 반대다._

## 질의별 백분위 투표로 상위 10%를 고르는 순서

질의가 여러 개면 점수를 평균하지 않고 투표로 합친다. 질의 $\hat{\mathbf{v}}_q$마다 백분위 기준 $\tau$를 넘은 클립이 한 표를 얻고, 득표수가 많은 순서로 $K$개를 고른다.

$$
\operatorname{MajVote}_n = \sum_{q=1}^{Q} \mathbb{I}\big[ I_{\text{mot}}(\mathbf{v}_n, \hat{\mathbf{v}}_q) > \tau \big] \tag{18}
$$

질의마다 점수 분포가 달라도 보정할 필요가 없고, 여러 질의에서 꾸준히 영향력 있는 클립이 올라온다. 전체 흐름을 의사코드로 옮기면 다음과 같다.

```python
# 의사코드: tracker, vae, model, project 등은 추상 함수다.
def motion_vector(v, c):
    # v: (F, H, W, 3), 모든 클립을 같은 프레임 수로 표준화한 상태
    disp = tracker(v)[..., 0:2]                    # (F, H, W, 2)
    mag = l2_norm(disp, axis=-1)                   # (F, H, W)
    w = (mag - mag.min()) / (mag.max() - mag.min() + 1e-6)
    w_lat = bilinear_spatial(w, scale=1 / s)       # (F, H/s, W/s)

    h = vae.encode(v)                              # (F, H/s, W/s, C)
    z = alpha[t_fix] * h + sigma[t_fix] * eps_fix  # eps_fix는 전 클립 공유
    err = (model(z, t_fix, c) - target(h, t_fix, eps_fix)) ** 2
    loss = mean(w_lat[..., None] * err)            # 1/F는 아래 정규화에서 소거

    p = project(grad(loss, theta))                 # (D,) -> (D',)
    norm = l2_norm(p)
    return p / norm if norm > 0 else p             # 움직임이 없으면 0 벡터

G = stack([motion_vector(v, c) for v, c in finetune_set])  # (N, D')
votes = zeros(N)
for v_q, c_q in queries:
    score = G @ motion_vector(v_q, c_q)            # (N,)
    votes += score > percentile(score, tau)        # 기준값은 질의별로 계산
subset = top_k(votes, K)
```

식을 코드로 옮길 때 어긋나기 쉬운 지점은 다음과 같다.

- **공유 노이즈의 shape.** $\epsilon_{\text{fix}}$는 잠재 변수 $\mathbf{h}$와 shape이 같아야 한다. 클립마다 프레임 수나 해상도가 다르면 같은 추첨을 그대로 재사용할 수 없으므로, 표준화는 길이 편향 외에 공통 난수의 전제 조건이기도 하다.
- **마스크의 시간 축.** 식 (14)는 공간만 줄이고 프레임 축은 $F$로 둔다. VAE가 시간 축도 압축한다면 $\tilde{\mathbf{W}}$를 잠재 프레임 수에 맞추는 단계가 더 필요하다. 이 단계는 식에 표기되어 있지 않다.
- **움직임이 없는 클립.** 변위 크기가 모든 위치에서 같으면 식 (13)의 분자가 0이 되어 $\mathbf{W}$, 손실, gradient가 모두 0이 된다. $\zeta$는 가중치의 분모만 보호하므로 식 (17)의 노름이 0이 되는 경우를 따로 처리해야 한다. 위 의사코드는 0 벡터를 반환해 점수를 0으로 두는데, 논문의 식에는 없는 처리다. 거의 정적인 클립에서는 작은 추적 오차가 $[0, 1]$ 범위로 확대될 수도 있다.
- **동점 처리.** 질의가 50개면 득표수는 0부터 50까지의 정수다. 1만 개 클립을 줄 세우면 $K$번째 경계에서 동점이 생기기 쉬운데, 식 (18)에는 이를 가르는 규칙이 없다.

## Dynamic Degree는 세 모델에서 오르고 Motion Smoothness는 소폭에 그친다

미세조정 데이터는 VIDGEN-1M과 4DNeX-10M에서 가져온 10k 비디오다. 질의는 compress, bounce, roll, explode, float, free fall, slide, spin, stretch, swing의 10개 움직임마다 5개씩 총 50개이며, Veo-3로 합성한 뒤 물리적 타당성을 사람이 걸러냈다. 질의는 학습에 쓰지 않는다.

선택된 데이터로는 DiT 백본만 갱신하고 T5 텍스트 인코더와 VAE는 고정한다. 해상도는 480×832, 학습률은 $1 \times 10^{-5}$, 옵티마이저는 AdamW이며, 데이터셋을 50회 반복하는 설정으로 1 epoch 학습한다. 미세조정 모델은 움직임 한 종류로 고른 데이터를 쓰는 specialist와 여러 선택을 합친 데이터를 쓰는 generalist로 나뉘고, 둘 다 상위 10%를 쓴다. 논문 Table 1의 Motive는 여러 움직임 질의를 다수결로 합친 선택이다.

비교 기준 가운데 움직임 크기는 평균 움직임이 가장 큰 영상을 고르고, [V-JEPA](/posts/v-jepa-2-self-supervised-video-models-enable-und/)는 특징 공간에서 움직임 패턴을 가장 잘 대표하는 영상을 고른다. 평가는 VBench 지표를 쓰되 프롬프트는 같은 10개 움직임마다 5개씩 저자들이 따로 만들었다. 따라서 아래 수치를 표준 프롬프트로 잰 VBench 점수와 직접 비교할 수는 없다.

| 방법 | Wan2.1-1.3B Mot. | Wan2.1-1.3B Dyn. | Wan2.2-5B Mot. | Wan2.2-5B Dyn. | LTX-2B Mot. | LTX-2B Dyn. |
|---|---:|---:|---:|---:|---:|---:|
| 기본 모델 | 96.3 | 39.6 | 97.5 | 42.0 | 94.6 | 36.5 |
| 전체 데이터 미세조정 | 96.3 | 42.0 | 97.5 | 45.3 | 94.8 | 38.9 |
| 무작위 10% | 96.3 | 41.3 | 97.3 | 41.6 | 94.7 | 37.8 |
| 움직임 크기 상위 10% | 95.7 | 40.1 | 97.4 | 44.9 | 95.2 | 39.6 |
| V-JEPA 특징 10% | 95.6 | 41.6 | 97.3 | 45.6 | 95.1 | 40.2 |
| Motive, 마스크 없음 | 96.3 | 43.8 | 97.4 | 43.8 | 95.3 | 41.8 |
| Motive | 96.3 | 47.6 | 97.6 | 48.3 | 95.5 | 45.1 |

_단위는 %, 높을수록 좋다. Mot.은 Motion Smoothness, Dyn.은 Dynamic Degree다. 논문 Table 1과 Table 5에서 두 지표만 옮겼다._

Dynamic Degree는 세 모델 모두에서 Motive가 가장 높고, 10%의 데이터로 전체 데이터 미세조정도 넘는다. 초록은 Motion Smoothness도 함께 개선됐다고 요약하지만 변화 폭은 작다. Wan2.1에서는 기본 모델과 같은 96.3%이고, Wan2.2에서는 97.5%에서 97.6%로 0.1%p, LTX-2B에서는 94.6%에서 95.5%로 0.9%p 올랐다. Wan2.1에서 움직임 크기와 V-JEPA 기준 선택이 이 지표를 떨어뜨린 것과 비교하면, 매끄러움을 유지하면서 움직임의 정도를 키웠다고 읽는 편이 표와 맞는다.

마스크의 기여는 마지막 두 행의 차이다. Wan2.2에서 마스크 없는 귀속은 43.8%로 V-JEPA의 45.6%나 움직임 크기 기준의 44.9%보다 낮고, 마스크를 더해야 48.3%가 된다. 클립 전체의 gradient 유사도만으로는 훨씬 저렴한 선택 기준을 이기지 못한 경우다.

다른 품질 지표는 엇갈린다. Wan2.1의 Imaging Quality는 기본 모델 65.7%에서 64.6%로, Background Consistency는 96.4%에서 96.1%로 내려갔다. Subject Consistency는 95.3%에서 96.3%로 올랐다. 표의 값은 설정마다 하나씩이어서 시드에 따른 편차는 읽을 수 없다.

사람 평가에서는 17명이 두 영상 중 움직임이 나은 쪽을 골랐다. 비교 영상은 50개, 판정은 총 850건이며 제시 순서는 무작위이고 동점을 허용했다. 논문의 사람 평가 절과 Table 2에는 평가 영상을 만든 모델의 이름이 적혀 있지 않다.

| 비교 대상 | 승 (%) | 무 (%) | 패 (%) |
|---|---:|---:|---:|
| 기본 모델 | 74.1 | 12.3 | 13.6 |
| 무작위 10% | 58.9 | 12.1 | 29.0 |
| 전체 데이터 미세조정 | 53.1 | 14.8 | 32.1 |
| Motive, 마스크 없음 | 46.9 | 20.0 | 33.1 |

기본 모델과의 차이는 크다. 마스크 유무의 비교에서는 승률 46.9%가 패율 33.1%보다 높지만 절반에 못 미치고, 무승부가 20.0%다. 네 비교 가운데 승률과 패율의 격차가 가장 작아, 마스크의 효과는 다른 비교보다 사람에게 덜 뚜렷하게 보였다고 해석할 수 있다.

## 고영향 클립의 평균 움직임은 저영향 클립보다 4.3% 클 뿐이다

움직임 마스크를 쓰면 많이 움직이는 클립만 고르게 되는지 의심할 수 있다. 논문은 VIDGEN 비디오 10k개의 평균 움직임 크기를 비교해 이를 확인한다. 영향 점수 상위 10%의 평균은 3.85로, 하위 10%의 3.69보다 4.3% 크다. 논문 Figure 6의 분포에서도 두 집단은 모두 움직임이 작은 구간부터 큰 구간까지 걸쳐 있다.

이 결과는 식 (13)의 설계와 맞물린다. 클립별 min–max 정규화를 거치면 마스크에서 움직임의 절대 크기가 빠지고, 점수는 동적 영역의 gradient 방향이 질의와 맞는지를 따진다. 실제로 움직임 크기만으로 고른 데이터는 Wan2.1에서 Dynamic Degree 40.1%로 무작위 선택의 41.3%보다 낮았다. Wan2.2에서는 44.9%로 무작위의 41.6%를 넘었으므로, 이 기준의 효과는 모델에 따라 달라진다.

움직임 종류 사이의 관계도 점수에 반영된다. 종류별 상위 100개 클립의 겹침을 재면 평균은 4DNeX에서 24.0%, VIDGEN에서 24.3%다. bounce의 상위 클립이 float에도 포함되는 비율은 각각 44.4%와 46.3%로 높고, free fall의 상위 클립이 stretch에도 포함되는 비율은 12.8%와 12.7%로 낮다. 서로 다른 데이터셋에서 비슷한 쌍이 비슷한 겹침을 보인다는 점을 논문은 이 패턴이 동역학적 유사성을 반영한다는 근거로 든다.

## 1만 클립에 A100 한 장으로 약 150시간

비용의 대부분은 학습 클립마다 한 번씩 필요한 순전파·역전파다. 아래 표는 Wan2.1-T2V-1.3B에서 학습 샘플 10k개를 GPU 한 장으로 처리하는 시간과 같은 모델의 Dynamic Degree를 함께 놓은 것이다.

| 선택 방법 | 10k 처리 시간 (GPU 1장) | Dynamic Degree (%) |
|---|---:|---:|
| 무작위 | 1초 미만 | 41.3 |
| V-JEPA | 약 3시간 | 41.6 |
| 움직임 크기 | 약 5.5시간 | 40.1 |
| Motive | 약 150시간 | 47.6 |

학습 클립의 gradient는 512차원 벡터로 저장해 재사용한다. 새 질의를 추가할 때는 질의 자신의 gradient에 약 54초, 1만 개 벡터와의 내적에 약 46밀리초가 든다. 클립별 계산이 독립이라 GPU 64장을 쓰면 약 2.3시간으로 줄어든다. 따라서 비용은 질의 수보다 데이터셋 크기에 좌우되고, 같은 데이터 풀에 여러 움직임을 반복해서 물을수록 선행 비용이 분산된다.

투영은 샘플당 약 1.97초로 역전파보다 훨씬 가볍다. 논문은 이 비용을 $\mathcal{O}(D' \log D')$로 적지만, $\mathbf{P}$가 $D$차원 gradient에 작용하는 이상 모든 원소를 읽는 비용은 따로 든다. 구현 예산은 실측 시간을 기준으로 잡는 편이 안전하다. AllTracker 마스크는 한 번 추출해 캐시한다.

## 카메라 움직임, CFG, Veo-3 질의가 정하는 적용 범위

논문이 밝힌 한계는 점수를 해석할 때 바로 영향을 준다.

- **클립 단위 점수.** 영상 전체에 점수 하나를 주므로, 유용한 움직임이 일부 구간에만 있으면 정적이거나 중복된 구간과 평균되면서 희석된다. 움직임 구간이나 사건 단위의 귀속은 후속 과제로 남아 있다.
- **카메라 움직임.** 마스크가 카메라만 움직이는 클립을 과하게 강조할 수 있다. 논문은 $\mathbf{W}$의 공간적 균일성으로 이런 클립을 찾아 비중을 낮추지만, 카메라와 물체의 움직임을 완전히 분리하지는 못한다.
- **분류기 없는 가이던스(classifier-free guidance, CFG).** 귀속은 학습 손실의 gradient로 계산하고 CFG를 반영하지 않는다. 추론 때 가이던스가 움직임을 바꾸는 만큼 점수와 실제 생성 결과가 어긋날 수 있다.
- **기본 모델의 능력.** 특정 움직임에 맞춘 미세조정이 다른 생성 능력을 떨어뜨릴 수 있다.

실험 설계에서 따라 나오는 범위도 있다. 질의는 Veo-3가 만든 영상이므로, 점수는 대상 모델이 그 외부 영상을 복원하는 손실에 어떤 클립이 도움이 되는지를 잰다. 대상 모델이 스스로 생성한 잘못된 움직임을 학습 데이터까지 거슬러 올라가는 진단은 논문에서도 향후 방향으로 분류된다. 평가 프롬프트 역시 질의와 외형만 다르고 움직임 종류는 같아서, 10개 분류 밖의 움직임에서도 이득이 유지되는지는 이 결과로 판단할 수 없다.

방법 자체는 특정 구조에 묶여 있지 않다. 움직임 추정기는 변위 크기만 제공하면 교체할 수 있고, 생성 모델은 고정된 $(t_{\text{fix}}, \epsilon_{\text{fix}})$에서 샘플별 gradient를 낼 수 있으면 된다. Wan 계열과 설계가 다른 LTX-2B에서도 Dynamic Degree가 36.5%에서 45.1%로 오른 결과가 이 범위를 뒷받침한다.
