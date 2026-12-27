---
title: "Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"
seo_title: "Self Forcing 논문 리뷰: 자기회귀 비디오의 노출 편향 줄이기"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/self-forcing-bridging-the-train-test-gap-in-auto/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-generation, diffusion, autoregressive, kv-cache]
description: "학습 중에도 추론처럼 KV 캐시로 프레임을 차례로 생성하고 비디오 전체에 분포 정합 손실을 걸어, 자기회귀 비디오 확산 모델의 노출 편향을 줄이는 Self Forcing을 정리한다."
related: [diffusion-forcing-next-token-prediction-meets-fu, pyramidal-flow-matching-for-efficient-video-gene, flow-matching, generative-adversarial-nets]
paper:
  authors: "Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman"
  venue: "NeurIPS 2025"
  presentation: "Spotlight"
  institutions: ["Adobe Research", "UT Austin"]
  notable_authors: ["Eli Shechtman"]
  url: "https://self-forcing.github.io/"
---

자기회귀(autoregressive) 비디오 확산 모델은 과거 프레임만 보고 다음 프레임을 만들기 때문에 스트리밍에 적합하지만, 생성이 길어질수록 오차가 쌓여 화질이 떨어지기 쉽다. Self Forcing은 학습 중에도 추론과 같은 방식으로 KV 캐시를 쓰며 프레임을 차례로 생성하고, 완성된 비디오 전체에 분포 정합(distribution matching) 손실을 건다. 계산량은 4스텝 확산 모델과 그래디언트 절단으로 억제한다. Wan2.1-T2V-1.3B에서 출발한 청크 단위 모델은 H100 한 장에서 17.0 FPS, 첫 프레임 지연 0.69초를 기록했고 VBench 총점은 84.31이다.

## 정답 문맥으로 배운 모델이 추론에서 만나는 낯선 과거

자기회귀 비디오 확산은 $N$개 프레임의 결합 분포를 $p(x^{1:N})=\prod_{i=1}^{N}p(x^i\mid x^{<i})$로 분해하고, 각 조건부 분포를 확산 과정으로 모델링한다. 여기서 "프레임"은 여러 잠재 프레임을 묶은 청크일 수도 있다. 프레임 $x^i$는 다음 순방향 과정으로 오염된다.

$$
x^i_{t^i}=\Psi(x^i,\epsilon^i,t^i)=\alpha_{t^i}x^i+\sigma_{t^i}\epsilon^i,\qquad \epsilon^i\sim\mathcal N(0,I),\quad t^i\in[0,1000]
$$

기존 학습은 프레임별 노이즈 예측 오차 $\mathbb E\big[w_{t^i}\Vert\hat\epsilon^i_\theta-\epsilon^i\Vert_2^2\big]$를 최소화한다. 두 방식의 차이는 노이즈를 제거할 때 조건으로 주는 문맥에 있다.

| 학습 방식 | 문맥 프레임 | 타임스텝 |
|---|---|---|
| Teacher Forcing(TF) | 깨끗한 정답 프레임 | 보통 모든 프레임이 공유 |
| Diffusion Forcing(DF) | 노이즈가 섞인 정답 프레임 | 프레임마다 독립 추출 |
| Self Forcing | 모델이 직접 생성한 프레임 | 추론과 같은 few-step 일정 |

[Diffusion Forcing](/posts/diffusion-forcing-next-token-prediction-meets-fu/)은 문맥의 노이즈 수준을 무작위로 뽑으므로 "문맥은 깨끗하고 현재 프레임만 노이즈인" 추론 상황도 학습 범위에 들어온다. 그러나 이때의 깨끗한 문맥도 정답 비디오에서 온 것이다. 추론에서는 모델이 만든 불완전한 프레임이 문맥이 되고, 그 오차가 다음 프레임의 조건으로 들어가 누적된다. 이것이 노출 편향(exposure bias)이다.

![Teacher Forcing, Diffusion Forcing, Self Forcing의 학습 방식 비교](/assets/img/posts/self-forcing-bridging-the-train-test-gap-in-auto/figure1.jpg){: w="700" }
_그림 1 (논문 Figure 1). TF와 DF의 문맥은 데이터에서 오고, Self Forcing의 문맥은 모델 출력에서 온다._

추론 때 문맥에 노이즈를 섞어 오차에 둔감하게 만드는 우회책도 있다. 논문은 이 방법이 시간적 일관성을 희생하고, KV 캐시 설계를 복잡하게 하며, 지연을 늘린다고 지적한다. 뒤쪽 프레임일수록 노이즈를 높이는 rolling diffusion 계열은 오차 누적이 적은 대신, 현재 프레임을 보여주기 전에 미래 프레임을 일부 생성해 둔다. 그래서 사용자의 실시간 입력이 바로 다음 프레임에 반영되기 어렵다.

가장 가까운 선행 연구인 CausVid는 DF 방식으로 few-step 자기회귀 모델을 만들고 DMD(Distribution Matching Distillation) 손실을 쓴다. 논문이 지적하는 결함은 손실의 종류가 아니라 손실에 들어가는 샘플이다. DF로 만든 학습 출력은 추론 때의 모델 분포에서 나온 것이 아니므로, DMD가 다른 분포를 정합하게 된다.

## 기댓값을 어느 분포의 문맥에서 취하는가

논문은 TF의 목적함수를 다음과 같은 프레임 단위 분포 정합으로 해석한다. 노이즈 수준별로 특정한 가중치를 쓰면 디노이징 손실이 최대우도 목적함수를 근사한다는 점이 근거다.

$$
\mathbb E_{x^{<i}\sim p_{\text{data}}}\,D_{\mathrm{KL}}\big(p_{\text{data}}(x^i\mid x^{<i})\,\Vert\,p_\theta(x^i\mid x^{<i})\big)
$$

DF에서는 문맥이 노이즈로 오염된 데이터 분포 $\tilde p_{\text{data}}$에서 나온다. Self Forcing은 비디오 전체의 발산 $D(p_{\text{data}}(x^{1:N})\Vert p_\theta(x^{1:N}))$을 줄이며, 문맥도 $p_\theta$에서 뽑는다.

두 관점의 차이는 연쇄 법칙 분해를 결합 분포의 KL에 대입해 전개하면 드러난다. 아래 두 식은 KL이 유한하다는 가정에서 성립하는 보충 유도다.

$$
D_{\mathrm{KL}}\big(p_{\text{data}}(x^{1:N})\Vert p_\theta(x^{1:N})\big)=\sum_{i=1}^{N}\mathbb E_{x^{<i}\sim p_{\text{data}}}D_{\mathrm{KL}}\big(p_{\text{data}}(x^i\mid x^{<i})\Vert p_\theta(x^i\mid x^{<i})\big)
$$

$$
D_{\mathrm{KL}}\big(p_\theta(x^{1:N})\Vert p_{\text{data}}(x^{1:N})\big)=\sum_{i=1}^{N}\mathbb E_{x^{<i}\sim p_\theta}D_{\mathrm{KL}}\big(p_\theta(x^i\mid x^{<i})\Vert p_{\text{data}}(x^i\mid x^{<i})\big)
$$

정방향 KL은 비디오 전체에 대해 써도 TF 목적함수의 합으로 돌아간다. 문맥이 정답 분포에서만 나오므로, 모델이 추론 중 도달하는 어긋난 문맥에서 얼마나 틀리는지는 이 합에 거의 반영되지 않는다. 역방향 KL은 문맥을 $p_\theta$에서 뽑으므로 모델이 실제로 방문하는 문맥에서의 오차를 잰다. 모델이 데이터 분포와 완전히 일치하면 둘 다 0이고, 차이는 모델이 불완전할 때 생긴다.

따라서 손실을 비디오 단위로 거는 것과 함께 샘플을 $p_\theta$에서 뽑는 것이 필요하다. 실제 DMD는 노이즈를 주입한 분포 $p_{\theta,t}$와 $p_{\text{data},t}$ 사이의 발산을 쓰므로 위 분해와 손실이 항별로 같지는 않다. 이 전개는 어떤 문맥에서 오차를 재는지를 비교하는 용도로 읽어야 한다.

## KV 캐시를 학습 루프 안으로 옮긴 self-rollout

$p_\theta(x^{1:N})$에서 샘플을 뽑으려면 학습 중에 프레임을 순서대로 생성해야 한다. 다단계 확산 모델로는 긴 디노이징 사슬을 펼치고 역전파해야 하므로 비용이 지나치게 크다. 논문은 각 조건부 분포를 few-step 생성기 $G_\theta$로 근사한다.

| 기호 | 의미 |
|---|---|
| $G_\theta$ | 노이즈 프레임에서 깨끗한 프레임 $\hat x^i_0$을 추정하는 생성기 |
| $T$ | 프레임당 디노이징 스텝 수 (실험에서는 4) |
| $t_0,\dots,t_T$ | $t_0=0$, $t_T=1000$인 타임스텝 부분열 |
| $s$ | 이번 학습 시퀀스에서 출력을 꺼낼 스텝 |
| $L$ | 롤링 KV 캐시가 담는 프레임 수 |

한 스텝은 깨끗한 프레임을 추정한 뒤 더 낮은 노이즈를 다시 주입하는 연산이다.

$$
f_{\theta,t_j}(x^i_{t_j})=\Psi\big(G_\theta(x^i_{t_j},t_j,x^{<i}),\epsilon_{t_{j-1}},t_{j-1}\big)
$$

조건부 분포 $p_\theta(x^i\mid x^{<i})$는 $x^i_{t_T}\sim\mathcal N(0,I)$에 $f_{\theta,t_1}\circ\cdots\circ f_{\theta,t_T}$를 적용한 결과로 암묵적으로 정의된다. 밀도를 직접 계산할 수 없고 샘플만 얻을 수 있으므로, 샘플로 분포를 맞추는 손실이 필요하다.

few-step 모델이라도 $N$개 프레임과 $T$개 스텝을 모두 한 그래프로 이으면 메모리가 과도하게 든다. Algorithm 1은 역전파 범위를 스텝 방향과 프레임 방향으로 자르고, 그 때문에 감독을 받지 못할 스텝을 무작위 추출로 보완한다.

- **마지막 스텝만 역전파한다.** 프레임마다 출력을 내는 $G_\theta$ 호출 하나만 그래디언트를 받는다. 역전파용 활성값을 남기는 디노이징 호출은 시퀀스당 최대 $N\cdot T$회에서 $N$회로 줄어든다.
- **출력 스텝 $s$를 무작위로 뽑는다.** 항상 $T$스텝을 모두 돌고 마지막만 학습하면 중간 스텝은 감독 신호를 받지 못한다. $s\sim\text{Uniform}(1,\dots,T)$로 뽑으면 모든 스텝이 번갈아 출력 스텝이 된다.
- **프레임 사이의 그래디언트를 끊는다.** 현재 프레임의 손실이 KV 캐시를 거쳐 과거 프레임으로 흘러가지 않는다.

```python
# Algorithm 1의 rollout 부분을 옮긴 의사코드
# t[0] = 0, t[1..T] = 250, 500, 750, 1000
def self_rollout(G, G_kv, Psi, t, N, T):
    X, KV = [], []
    s = randint(1, T)                      # 양 끝 포함, 시퀀스마다 한 번
    for i in range(N):
        x = gaussian_noise()
        for j in range(T, s - 1, -1):      # j = T, ..., s
            if j > s:
                with no_grad():
                    x0 = G(x, t[j], KV)
                    x = Psi(x0, gaussian_noise(), t[j - 1])
            else:
                x0 = G(x, t[j], KV)        # 그래디언트가 흐르는 유일한 호출
                X.append(x0)
                with no_grad():            # 타임스텝 0으로 캐시를 기록
                    KV.append(G_kv(x0, 0, KV))
    return X, s                            # 분포 정합 손실은 X 전체에 적용
```

구현에서 어긋나기 쉬운 부분은 다음과 같다.

- $s$는 프레임마다가 아니라 시퀀스마다 한 번 뽑는다.
- 캐시에는 디노이징 도중의 KV가 아니라, 완성된 $\hat x^i_0$을 타임스텝 0으로 다시 통과시킨 KV를 넣는다. 프레임당 디노이징 호출 외에 캐시 기록용 호출이 한 번 더 붙는다.
- 캐시 기록은 그래디언트를 끈 상태에서 해야 프레임 간 절단이 유지된다.

프레임 간 역전파를 끊어도 비디오 단위의 신호는 남는다. 손실이 $X$ 전체를 입력으로 받으므로 각 프레임 출력에 대한 그래디언트에는 다른 프레임과의 관계가 반영된다. 사라지는 것은 과거 프레임의 KV 표현을 미래 프레임에 유리하게 바꾸라는 신호다.

Algorithm 1과 2를 나란히 놓으면 남는 차이도 보인다. 추론은 항상 $j=1$까지 진행한 출력을 캐시에 넣지만, 학습은 $s$번째 스텝의 출력을 넣는다. $s>1$인 반복에서는 문맥 프레임이 추론보다 적은 스텝으로 만들어진다. 긴 비디오용 캐시 제거 단계를 빼고 보면, 두 생성 절차가 같아지는 것은 $s=1$일 때다. 문맥이 모델 자신의 출력이라는 성질은 모든 $s$에서 유지된다.

![세 학습 방식의 어텐션 마스크와 KV 캐시 구성](/assets/img/posts/self-forcing-bridging-the-train-test-gap-in-auto/figure2.png){: w="700" }
_그림 2 (논문 Figure 2). TF와 DF는 전체 비디오를 병렬 처리하려고 인과 마스크를 쓴다. Self Forcing은 과거가 캐시에만 있어 특수 마스크가 필요 없다._

## 생성된 비디오 전체에 거는 DMD·SiD·GAN 손실

rollout이 $p_\theta$의 샘플을 제공하므로 발산의 종류는 바꿔 끼울 수 있다. 논문은 세 가지를 시험하며, 모두 실제 분포와 생성 분포에 노이즈를 주입한 뒤 비교한다.

**DMD**는 역방향 KL을 줄인다. 그래디언트는 두 스코어의 차이로 표현된다.

$$
\nabla_\theta\mathbb E_t\big[D_{\mathrm{KL}}(p_{\theta,t}\Vert p_{\text{data},t})\big]=-\mathbb E_{t,\hat x_t\sim q_{t\mid 0}(\hat x_t\mid\hat x),\hat x\sim p_\theta(\hat x)}\left[\big(s_{\text{real}}(\hat x_t,t)-s_{\text{fake}}(\hat x_t,t)\big)\frac{\partial\hat x}{\partial\theta}\right]\tag{2}
$$

$s_{\text{real}}$은 샘플을 실제 분포의 밀도가 높은 쪽으로 밀고, $-s_{\text{fake}}$는 생성기가 이미 몰려 있는 영역에서 밀어낸다. $s_{\text{real}}$은 고정된 사전학습 확산 모델 $f_\phi$로 근사한다. $s_{\text{fake}}$는 생성기가 바뀔 때마다 달라지므로 critic $f_\psi$를 생성 샘플의 디노이징 손실로 계속 학습한다. 기댓값이 $\hat x\sim p_\theta$에서 취해진다는 조건이 핵심이며, DF 출력을 넣으면 이 조건이 깨진다.

구현에서는 같은 그래디언트를 내는 손실을 쓴다.

$$
\mathcal L_{\text{DMD}}(\theta)=\mathbb E_{t,\hat x_t,\hat x}\left[\frac12\Big\Vert\hat x-\mathrm{sg}\big[\hat x-(f_\psi(\hat x_t,t)-f_\phi(\hat x_t,t))\big]\Big\Vert^2\right]\tag{3}
$$

식 (3)을 미분하면 $\mathrm{sg}[\cdot]$ 안은 상수이므로 $(f_\psi-f_\phi)\,\partial\hat x/\partial\theta$가 남는다. $s_{\text{real}}$과 $s_{\text{fake}}$를 $f_\phi$와 $f_\psi$로 근사하면 식 (2)와 부호까지 같은 형태다. stop-gradient를 빠뜨리면 $\hat x$가 상쇄되어 critic과 스코어 네트워크를 통과하는 전혀 다른 그래디언트가 나온다.

**SiD**(Score Identity Distillation)는 Fisher 발산을 출발점으로 삼는다.

$$
\mathcal L_{\text{SiD}}(\theta)=\mathbb E_{t,\hat x_t,\hat x}\left[(f_\phi-f_\psi)^{T}(f_\psi-\hat x)+(1-\alpha)\Vert f_\phi-f_\psi\Vert^2\right]\tag{4}
$$

식 (4)에서 $f_\phi$와 $f_\psi$의 인자 $(\hat x_t,t)$는 줄여 썼다. $\alpha=0.5$가 Fisher 발산의 그래디언트에 해당하지만, 둘째 항이 학습을 불안정하게 만드는 경우가 많아 논문은 관례대로 $\alpha=1$을 쓴다. 이때 둘째 항은 사라진다. 이론적으로 대응하는 계수 대신 학습 안정성과 성능을 택한 설정이다.

**GAN**은 상대론적(relativistic) 손실을 쓴다. 판별기 $f_\psi$는 실제 샘플의 점수가 짝지어진 생성 샘플보다 높아지도록, 생성기는 그 반대로 학습한다.

$$
\mathcal L_D(\psi)=-\mathbb E_{t,x_t,\hat x_t}\big[\log\mathrm{sigmoid}(f_\psi(x_t)-f_\psi(\hat x_t))\big]+\lambda\mathcal L_{\text{reg}}\tag{6}
$$

$$
\mathcal L_G(\theta)=-\mathbb E_{t,x_t,\hat x_t}\big[\log\mathrm{sigmoid}(f_\psi(\hat x_t)-f_\psi(x_t))\big]\tag{7}
$$

$$
\mathcal L_{\text{reg}}=\frac12\mathbb E_{t,x_t,\hat x_t,\epsilon,\hat\epsilon}\left[\Vert f_\psi(x_t)-f_\psi(x_t+\sigma\epsilon)\Vert_2^2+\Vert f_\psi(\hat x_t)-f_\psi(\hat x_t+\sigma\hat\epsilon)\Vert_2^2\right]\tag{5}
$$

식 (5)는 R1·R2 정규화를 유한 차분으로 근사한 것이다. 판별기 출력을 스칼라로 보고 1차 전개하면 각 항의 기댓값은 $\sigma^2\Vert\nabla f_\psi\Vert^2$에 비례한다. 실제 샘플과 생성 샘플 주변에서 판별기의 입력 기울기가 커지는 것을 억제하는 항이다. 설정값은 $\lambda=30$, $\sigma=0.05$다. 출력이 $s$번째 스텝에서 나왔다면 노이즈 시점 $t$를 $[t_{s-1},t_s]$에서만 뽑는 것이 안정화에 도움이 되었다고 한다. 앞의 의사코드가 $s$를 함께 반환하는 이유다.

세 목적함수는 손실식 외의 조건도 다르다.

| 설정 | DMD | SiD | GAN |
|---|---|---|---|
| 실제 스코어 네트워크 | Wan2.1-T2V-14B | Wan2.1-T2V-1.3B | N/A |
| critic 초기화 | Wan2.1-T2V-1.3B | Wan2.1-T2V-1.3B | Wan2.1-T2V-1.3B |
| 배치 크기 | 64 | 64 | 768 |
| 학습률 ($G_\theta$) | 2e-6 | 2e-6 | 2e-6 |
| 학습률 ($f_\psi$) | 4e-7 | 2e-6 | 2e-6 |
| Generator/critic update ratio | 5 | 5 | 1 |

DMD는 14B 모델을, SiD는 1.3B 모델을 실제 스코어로 쓴다. 따라서 뒤에 나오는 DMD와 SiD의 점수 차이를 발산의 차이만으로 설명할 수 없다. Update ratio는 표기만으로 어느 네트워크를 5회 갱신하는지 분명하지 않으므로 재현할 때 확인해야 한다.

DMD와 SiD는 비디오 학습 데이터 없이 동작한다. 이때 $p_{\text{data}}$의 역할은 사전학습 모델의 스코어가 대신한다. GAN은 14B 베이스 모델로 생성한 비디오 70k개를 실제 데이터로 쓴다. 어느 쪽이든 정합 대상이 Wan2.1 계열 모델의 분포이므로, 결과는 그 모델의 품질과 편향에 묶인다고 해석할 수 있다.

consistency model 같은 증류 기법은 이 틀에 들어가지 않는다. 스텝 수를 줄이는 데 초점을 두고 생성기의 출력 분포를 직접 정렬하지 않기 때문이다. 논문은 목적이 샘플링 가속보다 노출 편향 해소에 있다는 점으로 증류와 선을 긋는다.

## 첫 잠재 프레임이 캐시에서 밀려날 때의 깜박임

학습 길이보다 긴 비디오는 슬라이딩 윈도로 생성한다. 디노이징 스텝 수를 $T$, 윈도 크기를 $L$이라 하면 새 프레임을 만드는 비용은 캐시를 다루는 방식에 따라 달라진다.

| 방식 | 시간 복잡도 | 원인 |
|---|---|---|
| 양방향 어텐션 | $O(TL^2)$ | KV 캐시를 쓸 수 없어 스텝마다 전체 어텐션을 다시 계산 |
| 인과 어텐션 + KV 재계산 (윈도를 촘촘히 옮길 때) | $O(L^2+TL)$ | 윈도를 옮길 때마다 겹치는 프레임의 KV를 다시 계산 |
| 롤링 KV 캐시 | $O(TL)$ | 가장 오래된 항목만 버리고 나머지를 재사용 |

재계산 방식의 선행 구현은 비용을 줄이려고 윈도를 크게 건너뛰고 겹침을 줄인다. 그러면 각 윈도의 첫 프레임이 참조하는 과거가 짧아져 시간적 일관성이 떨어진다. 롤링 캐시는 크기를 $L$로 고정하고, 가득 차면 새 항목을 넣기 전에 가장 오래된 항목을 제거한다.

![슬라이딩 윈도 외삽 방식 세 가지의 KV 캐시 처리](/assets/img/posts/self-forcing-bridging-the-train-test-gap-in-auto/figure3.png){: w="800" }
_그림 3 (논문 Figure 3). 양방향 모델, KV를 재계산하는 인과 모델, 롤링 KV 캐시가 윈도를 옮길 때 다시 계산하는 범위의 차이._

이 방식을 그대로 적용하면 심한 깜박임이 생긴다. 첫 잠재 프레임은 시간 압축 없이 첫 이미지만 인코딩하므로 다른 잠재 프레임과 통계적 성질이 다르다. 모델은 학습 내내 이 프레임을 볼 수 있었는데, 롤링 캐시에서는 이것이 밀려나 처음 겪는 조건이 된다. 앞에서 다룬 학습·추론 불일치가 캐시 구성에서 다시 나타난 셈이다.

해결책도 같은 원리를 따른다. 학습 중 마지막 청크를 디노이징할 때 첫 청크를 보지 못하도록 어텐션 윈도를 제한해, 첫 프레임이 사라진 상황을 미리 겪게 한다. 10초 비디오를 생성할 때 KV 재계산 방식의 처리량은 4.6 FPS였고, 이 학습을 적용한 롤링 캐시는 16.1 FPS로 약 3.5배였다.

![롤링 KV 캐시 외삽에서 기본 방식과 제안한 학습 방식의 비교](/assets/img/posts/self-forcing-bridging-the-train-test-gap-in-auto/figure7.jpg){: w="700" }
_그림 4 (논문 Figure 7). 항상 첫 청크를 보며 학습한 모델은 학습 길이를 넘어선 구간에서 시각적 결함을 보인다._

## 같은 DMD 손실에서 문맥만 바꾼 비교

구현은 5초, 16 FPS, 832×480 비디오를 생성하는 Wan2.1-T2V-1.3B에서 출발한다. 먼저 베이스 모델에서 뽑은 ODE 해 쌍 16k개로 인과 마스크를 적용한 모델을 파인튜닝한 뒤 Self Forcing을 학습한다. 디노이징 일정은 [1000, 750, 500, 250]의 4스텝이고, $k=5$인 타임스텝 이동 $t'(k,t)=\frac{kt/1000}{1+(k-1)(t/1000)}\cdot1000$을 적용한다. 청크 단위 모델은 한 번에 잠재 프레임 3개를, 프레임 단위 모델은 1개를 생성한다.

아래 표는 같은 학습 환경에서 학습 방식과 목적함수를 바꾼 VBench 결과다.

| 방식 | 스텝 | 청크 Total | 청크 Quality | 청크 Semantic | 프레임 Total | 프레임 Quality | 프레임 Semantic |
|---|---|---:|---:|---:|---:|---:|---:|
| DF | 50×2 | 82.95 | 83.66 | 80.09 | 77.24 | 79.72 | 67.33 |
| TF | 50×2 | 83.58 | 84.34 | 80.52 | 80.34 | 81.34 | 76.34 |
| DF + DMD | 4 | 82.76 | 83.49 | 79.85 | 80.56 | 81.02 | 78.71 |
| TF + DMD | 4 | 82.32 | 82.73 | 80.67 | 78.12 | 79.62 | 72.11 |
| Self Forcing (DMD) | 4 | 84.31 | 85.07 | 81.28 | 84.26 | 85.25 | 80.30 |
| Self Forcing (SiD) | 4 | 84.07 | 85.52 | 78.24 | 83.54 | 84.71 | 78.86 |
| Self Forcing (GAN) | 4 | 83.88 | 85.06 | 79.16 | 83.27 | 84.57 | 78.08 |

설계 판단에 가장 직접적인 근거는 DMD를 쓰는 세 행이다. 손실과 스텝 수가 같고 문맥의 출처만 다르다. 프레임 단위에서 DF + DMD는 80.56, Self Forcing은 84.26으로 3.70점 차이가 난다.

청크 단위에서 프레임 단위로 바꾸면 자기회귀 단계가 늘어 오차가 쌓일 기회도 많아진다. DF의 총점은 82.95에서 77.24로 5.71점 떨어졌고, 네 기준선 중 하락이 가장 작은 DF + DMD도 82.76에서 80.56으로 2.20점 떨어졌다. Self Forcing의 하락은 DMD가 84.31에서 84.26으로 0.05점, SiD가 84.07에서 83.54로 0.53점, GAN이 83.88에서 83.27로 0.61점이다. 오차 누적이 줄었다는 주장은 단일 점수보다 이 변화 폭이 더 잘 뒷받침한다.

Self Forcing이 목적함수와 무관하게 다른 학습 방식보다 일관되게 낫다는 논문의 서술은 총점 기준으로 읽어야 한다. 청크 단위 Semantic 점수에서 SiD는 78.24, GAN은 79.16으로 TF의 80.52와 DF + DMD의 79.85보다 낮다. 프레임 단위에서도 GAN의 78.08은 DF + DMD의 78.71에 못 미친다.

## CausVid와 같은 속도, Wan2.1과 비슷한 점수

공개 모델과의 비교에서 속도는 모두 H100 한 장으로 측정했다. 해상도가 모델마다 다르므로 FPS는 832×480인 행끼리 비교하는 편이 적절하다. VBench 프롬프트는 언어 모델로 재작성해 썼고, 기준선에도 지원하는 경우 재작성을 적용했다.

| 모델 | 파라미터 | 해상도 | FPS | 지연(초) | Total | Quality | Semantic |
|---|---:|---|---:|---:|---:|---:|---:|
| LTX-Video | 1.9B | 768×512 | 8.98 | 13.5 | 80.00 | 82.30 | 70.79 |
| Wan2.1 | 1.3B | 832×480 | 0.78 | 103 | 84.26 | 85.30 | 80.09 |
| SkyReels-V2 | 1.3B | 960×540 | 0.49 | 112 | 82.67 | 84.70 | 74.53 |
| MAGI-1 | 4.5B | 832×480 | 0.19 | 282 | 79.18 | 82.04 | 67.74 |
| CausVid | 1.3B | 832×480 | 17.0 | 0.69 | 81.20 | 84.05 | 69.80 |
| NOVA | 0.6B | 768×480 | 0.88 | 4.1 | 80.12 | 80.39 | 79.05 |
| Pyramid Flow | 2B | 640×384 | 6.7 | 2.5 | 81.72 | 84.74 | 69.62 |
| Self Forcing (청크) | 1.3B | 832×480 | 17.0 | 0.69 | 84.31 | 85.07 | 81.28 |
| Self Forcing (프레임) | 1.3B | 832×480 | 8.9 | 0.45 | 84.26 | 85.25 | 80.30 |

CausVid와 청크 단위 Self Forcing은 17.0 FPS와 0.69초로 속도가 같다. 속도는 두 모델이 공유하는 few-step 인과 구조에서 나오고, 학습 방식은 품질을 바꾼다고 볼 수 있다. CausVid 공식 구현과의 총점 차이는 81.20 대 84.31로 3.11점이다. 저자 환경에서 CausVid를 사실상 재현한 DF + DMD와 비교하면 82.76 대 84.31로 1.55점이다. 학습 방식의 효과를 가늠할 때는 조건을 맞춘 후자가 더 적절하다.

Wan2.1과의 총점은 84.26 대 84.31로 거의 같고, Quality는 Wan2.1이 85.30으로 85.07보다 높다. 오차 막대는 계산 비용을 이유로 보고되지 않았으므로 이 정도 차이로 우열을 정하기는 어렵다. 같은 1.3B 모델에서 비슷한 점수를 유지하며 지연을 103초에서 0.69초로 줄였다는 것이 표가 보여주는 결과다.

사용자 평가에서는 청크 단위 Self Forcing이 네 비교 모두에서 더 선호되었다. 선호율은 CausVid 상대로 66.1%, Wan2.1 상대로 62.7%, SkyReels-V2 상대로 57.9%, MAGI-1 상대로 54.2%다. MovieGenBench 프롬프트 1003개를 썼으며 프롬프트마다 한 명이 평가했다. VBench 총점이 79.18로 표에서 가장 낮은 MAGI-1이 사용자 평가에서는 가장 근접했고, 총점이 81.20인 CausVid와는 격차가 가장 컸다. 자동 지표의 순위와 사람의 선호 순서가 일치하지 않으므로 두 결과를 함께 읽어야 한다.

![Self Forcing, Wan2.1, SkyReels-V2, CausVid의 시점별 생성 결과](/assets/img/posts/self-forcing-bridging-the-train-test-gap-in-auto/figure5.jpg){: w="700" }
_그림 5 (논문 Figure 5). 0초, 2.5초, 5초 시점의 생성 결과. 각 묶음의 행은 위부터 Wan2.1, SkyReels-V2, CausVid, Self Forcing(Ours)이다. 논문은 CausVid에서 시간이 갈수록 채도가 높아지는 현상을 오차 누적의 사례로 든다._

논문은 실시간의 조건으로 재생 속도를 넘는 처리량과 응용별 지각 한계보다 짧은 지연을 함께 요구한다. 베이스 모델의 재생 속도인 16 FPS를 기준으로 하면 청크 단위 모델의 17.0 FPS는 첫 조건을 충족한다. 10초 비디오로 늘렸을 때는 롤링 캐시의 16.1 FPS가 이 기준을 근소하게 넘고, KV를 재계산하는 방식의 4.6 FPS는 크게 못 미친다. 프레임 단위 모델은 지연이 0.45초로 가장 짧지만 처리량이 8.9 FPS여서 같은 재생 속도를 따라가지 못한다.

두 변형은 품질의 성격도 다르다. 부록의 VBench 세부 항목에서 프레임 단위 모델은 움직임의 역동성이 높은 대신 배경 일관성과 움직임의 부드러움이 떨어지고 깜박임이 더 많다. 지연, 처리량, 시간적 안정성 중 무엇을 우선할지에 따라 선택이 달라진다.

## 순차 rollout의 반복당 시간이 병렬 학습과 비슷한 이유

프레임을 차례로 생성하는 학습은 트랜스포머의 병렬성을 포기하므로 훨씬 느릴 것처럼 보인다. 논문의 측정에서는 반복당 시간이 TF·DF와 비슷했다. 학습 시간 대비 VBench 점수는 첫 측정점에서 DF와 거의 같다가 이후 Self Forcing이 두 방식을 앞선다. 저자들은 효율의 이유로 두 가지를 든다.

- 순차적인 것은 프레임 또는 청크 사이뿐이다. 한 청크 안의 토큰은 모두 병렬로 처리되어 GPU 활용률이 유지된다.
- TF와 DF는 인과 마스크가 필요해 FlexAttention 같은 구현을 쓰더라도 추가 비용이 든다. Self Forcing은 항상 전체 어텐션을 쓰므로 FlashAttention-3 같은 최적화된 커널을 활용한다.

![학습 방식별 반복당 시간과 학습 시간 대비 VBench 점수](/assets/img/posts/self-forcing-bridging-the-train-test-gap-in-auto/figure6.png){: w="800" }
_그림 6 (논문 Figure 6). 왼쪽은 생성기와 critic의 반복당 갱신 시간, 오른쪽은 학습 시간에 따른 VBench 총점. 청크 단위 few-step 모델에 DMD를 적용한 조건이다._

DMD 학습은 H100 64장에서 약 1.5시간 만에 수렴했다. 곱하면 약 96 GPU시간이다. SiD와 GAN은 같은 64장에서 2~3시간이 걸렸다. 이 비용은 사전학습된 비디오 모델과 ODE 초기화를 거친 뒤의 후처리 학습에 해당한다. 갱신 횟수가 적어도 수렴한다는 조건이 순차 rollout을 감당할 수 있게 만든다.

논문은 병렬화 가능한 학습이 학습·추론 분포의 불일치를 만든다는 점을 들어 "병렬 사전학습과 순차 후처리 학습"의 조합을 제안한다. 여기서 측정한 효율은 그중 후처리 단계의 결과이며, 처음부터 순차 rollout으로 학습하는 경우의 효율을 뜻하지는 않는다.

## 학습 길이를 넘어서면 다시 나타나는 품질 저하

저자들은 두 가지 한계를 밝힌다. 오차 누적은 학습 문맥 길이 안에서 완화되며, 학습 때보다 훨씬 긴 비디오에서는 품질 저하가 여전히 관찰된다. 또 메모리를 위해 도입한 그래디언트 절단이 장기 의존성 학습을 제한할 수 있다. 후속 방향으로는 더 나은 외삽 기법과 상태공간 모델 같은 순환 구조를 든다.

롤링 KV 캐시가 "무한히 긴" 생성을 허용한다는 말은 프레임당 비용과 캐시 크기가 늘지 않는다는 뜻으로 읽어야 한다. 캐시에는 최근 $L$개 프레임만 있으므로 밀려난 장면은 직접 참조할 수 없다. 첫 청크를 가리는 학습의 효과도 정성 비교로 제시되었다. 긴 비디오에 적용하려면 목표 길이에서 채도 변화와 장면 일관성을 따로 측정할 필요가 있다.

논문은 이 틀이 연속값을 다루는 다른 시퀀스 영역에도 적용될 수 있다고 전망하지만, 실험은 Wan2.1 기반의 텍스트-비디오 생성에 한정된다. 다른 영역으로 옮길 때는 적은 스텝으로 샘플을 생성할 수 있는지, 실제 분포의 스코어나 판별기를 확보할 수 있는지, 사전학습 모델이 적은 갱신으로 수렴하는지를 먼저 확인해야 한다.
