---
title: "DUAL DIFFUSION IMPLICIT BRIDGES FOR IMAGE-TO-IMAGE TRANSLATION"
seo_title: "DDIB 논문 리뷰: 두 확산 모델을 이어 이미지 변환하기"
date: 2026-12-10 00:00:00 +0900
permalink: /posts/dual-diffusion-implicit-bridges-for-image-to-ima/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-translation, optimal-transport, schrodinger-bridge]
description: "도메인별 확산 모델의 확률흐름을 가우시안 잠재 경계에서 연결하는 DDIB를 살펴본다. 두 ODE의 왕복 복원 조건, 슈뢰딩거 브리지와의 관계, 이미지 변환 실험을 설명한다."
related: [ddim, score-sde, diffusion-models-beat-gans]
paper:
  authors: "Xuan Su, Jiaming Song, Chenlin Meng, Stefano Ermon"
  venue: "ICLR 2023"
  presentation: "Poster"
  institutions: ["Stanford University", "NVIDIA", "CZ Biohub"]
  notable_authors: ["Stefano Ermon"]
  arxiv: "https://arxiv.org/abs/2203.08382v4"
  code: "https://github.com/suxuann/ddib/"
---

## 도메인별 확률흐름을 공통 잠재 상태에서 잇는다

Dual Diffusion Implicit Bridges(DDIB)는 소스 확산 모델로 이미지의 잠재 코드를 만들고, 같은 코드를 타깃 확산 모델로 복호화하는 이미지 변환 방법이다. 모델을 도메인별로 학습하므로 새 조합에서도 각 모델을 소스나 타깃으로 재사용할 수 있다. 변환의 두 구간은 결정론적 상미분방정식(ODE)으로 정의된다.

비짝지음 이미지 변환(unpaired image translation)에서 CycleGAN과 AlignFlow는 이미지별 대응 없이 학습하지만 특정 소스·타깃 조합의 두 데이터셋을 함께 사용한다. 확산 기반 UNIT-DDPM도 도메인 쌍을 결합해 학습한다. 쌍마다 전용 모델을 두면 모든 조합에 필요한 모델 수가 도메인 수의 제곱에 비례한다. 공유 중간 도메인을 두는 접근에서는 스케치처럼 타깃 사진보다 표현할 수 있는 정보가 적은 도메인을 거칠 때 병목이 생길 수 있다. DDIB는 표준 가우시안 사전분포를 공통 경계로 사용하며, 도메인마다 모델 하나를 둘 때 필요한 모델 수는 도메인 수에 선형으로 늘어난다.

한 도메인의 연속시간 확산에서 $x(t)\in\mathbb R^n$은 시각 $t\in[0,1]$의 상태이고, $p_t$는 그 시각의 주변밀도다. $p_0$은 데이터 분포이고 $p_1$은 잠재공간의 사전분포다. 식 (1)의 전방 확률미분방정식(SDE)에서 $f(x,t)\in\mathbb R^n$은 드리프트(drift), $g(t)$는 스칼라 확산 계수다. 이 확산과 시각별 주변밀도를 공유하는 결정론적 확률흐름(probability flow, PF) ODE는 다음과 같다.

$$
\frac{\mathrm{d}x}{\mathrm{d}t}
=
f(x,t)-\frac12 g(t)^2\nabla_x\log p_t(x).
\tag{2}
$$

스코어(score) $\nabla_x\log p_t(x)$에 $-\tfrac12g(t)^2$를 곱한 항은 확산에 따른 밀도 변화를 결정론적 속도장에 반영한다. 실제 적분에서는 스코어를 학습한 근사치 $s_{t,\theta}(x)$로 바꾼다. 그 속도장을 $v_\theta(t,x)$라고 두면, 식 (3)은 출발 상태에 적분 구간의 변위를 더해 도착 상태를 구한다.

$$
\operatorname{ODESolve}(x(t_0);v_\theta,t_0,t_1)
=
x(t_0)+\int_{t_0}^{t_1}v_\theta(t,x(t))\,\mathrm{d}t.
\tag{3}
$$

알고리즘 1은 소스 이미지 $x^{(s)}$를 소스 벡터장으로 $0\to1$ 적분해 잠재 코드 $x^{(l)}$을 구한다. 이 상태를 타깃 벡터장의 $t=1$ 초기값으로 전달하고 $1\to0$ 적분해 타깃 이미지 $x^{(t)}$를 얻는다. 두 적분의 순서를 의사코드로 쓰면 다음과 같다.

```python
def translate(source_image, source_field, target_field):
    latent = ODESolve(source_image, source_field, 0, 1)
    return ODESolve(latent, target_field, 1, 0)
```

![소스 ODE의 정방향 적분과 타깃 ODE의 역방향 적분](/assets/img/posts/dual-diffusion-implicit-bridges-for-image-to-ima/figure1.jpg){: w="800" }
_그림 1. 위는 두 ODE가 잠재 코드에서 만나는 구조이고, 아래는 사전학습된 조건부 확산 모델로 호랑이를 고양이로 변환하는 예다._

부록 A에서 두 데이터 보유자는 각자의 데이터로 모델을 학습하고 운영한다. 소스 측이 잠재 코드를 보내면 타깃 측은 자신의 벡터장으로 역적분해 변환한 이미지를 돌려준다. 소스 이미지로 되돌아가는 데는 인코딩에 사용한 소스 벡터장을 쓴다. 그 벡터장에서 잠재 코드를 이산화 오차 없이 역적분하면 원본을 복원할 수 있으며, 실제 수치 적분에서는 복원 오차가 남을 수 있다.

## DDIM의 이산화에서 왕복 오차가 생긴다

소스와 타깃 벡터장에서 각각 $t=0$의 상태를 $t=1$로 보내는 ODE 사상을 $F_s$, $F_{\mathrm{tgt}}$라고 하자. 명제 3.1의 식 (7)과 (8)을 합성으로 쓰면, 소스에서 타깃으로 가는 변환은 $F_{\mathrm{tgt}}^{-1}\circ F_s$이고 돌아오는 변환은 $F_s^{-1}\circ F_{\mathrm{tgt}}$다. 이산화 오차가 0이면 같은 벡터장 위의 해를 시간을 뒤집어 따라갈 수 있으므로 합성에서 타깃 구간과 소스 구간이 차례로 소거된다.

$$
(F_s^{-1}\circ F_{\mathrm{tgt}})
\circ
(F_{\mathrm{tgt}}^{-1}\circ F_s)
=
\mathrm{Id}.
$$

실험에서는 [DDIM](/posts/ddim/)(denoising diffusion implicit model)의 결정론적 갱신으로 ODE를 적분한다. 부록 B.2에서 $\alpha(t)$는 확산 스케줄의 계수이고, $\epsilon_\theta^{(t)}$는 시각 $t$에서의 노이즈 예측기다. $\alpha(t)>0$인 구간에서 상태와 적분 좌표를 다음과 같이 바꾼다.

$$
\bar x(t)=\frac{x(t)}{\sqrt{\alpha(t)}},
\qquad
\sigma(t)=\sqrt{\frac{1-\alpha(t)}{\alpha(t)}}.
$$

식 (9)는 $\sigma$에 따른 상태 변화를 노이즈 예측값으로 나타낸다. 부록 B.2에 따르면 최적 노이즈 예측기를 사용할 때 이 식은 분산 폭발(variance-exploding, VE) SDE의 확률흐름 ODE와 동치다.

$$
\mathrm{d}\bar x(t)
=
\epsilon_\theta^{(t)}
\!\left(\frac{\bar x(t)}{\sqrt{1+\sigma(t)^2}}\right)
\,\mathrm{d}\sigma(t).
\tag{9}
$$

변수 정의에서 $1+\sigma(t)^2=1/\alpha(t)$이므로 예측기의 입력은 원래 좌표 $x(t)$다. $\sigma$를 기준으로 한 일차 오일러(Euler) 갱신으로 부록 B.2의 인접 역방향 스텝을 쓰면 다음과 같다.

$$
\bar x(t-\Delta t)
=
\bar x(t)
+
\bigl[\sigma(t-\Delta t)-\sigma(t)\bigr]
\epsilon_\theta^{(t)}(x(t)).
$$

한 스텝을 왕복할 때 $\sigma$ 증분의 부호는 뒤집히고, 두 방향의 노이즈 예측값은 서로 다른 출발 시각과 상태에서 계산된다. 예측값이 달라지면 두 갱신의 합에 잔차가 남는다. 논문은 인접 확산 스텝에서 이 DDIM 갱신을 사용했고, 고차 ODE 솔버의 적용은 후속 과제로 남겼다.

논문은 평균이 0이고 공분산이 단위행렬이 되도록 정규화한 여섯 종류의 2차원 합성 분포에서 왕복 오차를 측정했다. 표 1의 $A\circlearrowright B$는 $A\to B\to A$ 변환을 뜻한다. 값은 원래 점과 왕복 후 점 사이의 평균 $L_2$ 거리다. 정규화된 좌표에서 다섯 경로의 평균 오차는 0.0065에서 0.0143 사이였다.

| 왕복 경로 | 평균 $L_2$ 거리 |
|---|---:|
| Parallel Rings $\circlearrowright$ Parallel Squares | 0.0143 |
| Parallel Squares $\circlearrowright$ Concentric Squares | 0.0065 |
| Concentric Rings $\circlearrowright$ Parallel Rings | 0.0106 |
| Concentric Rings $\circlearrowright$ Concentric Squares | 0.0078 |
| Moons $\circlearrowright$ Checkerboards | 0.0122 |

![합성 분포의 잠재공간 이동과 Moons 데이터의 왕복 변환](/assets/img/posts/dual-diffusion-implicit-bridges-for-image-to-ima/figure2.jpg){: w="700" }
_그림 2. 점마다 색을 유지해 잠재공간을 거치는 대응을 추적한다. 오른쪽 실험은 Moons에서 Checkerboards로 이동했다가 돌아온 점을 보여준다._

## 두 ODE 구간이 슈뢰딩거 브리지와 같은 확률흐름을 갖는 조건

슈뢰딩거 브리지 문제(Schrödinger bridge problem, SBP)는 두 끝점의 분포를 고정하고, 그 조건을 만족하는 경로 분포 $P$ 중 기준 경로 측도 $W$와의 $\mathrm{KL}(P\Vert W)$가 최소인 것을 찾는다. 끝점 조건은 연결할 분포를 정하고, KL 목적은 후보 경로 분포가 기준 과정에서 벗어나는 정도를 측정한다. 논문은 이 문제를 엔트로피 정규화 최적수송(optimal transport, OT)과 연결한다.

논문은 식 (1)의 전방 확산이 정하는 경로 측도를 $W$로 사용한다. 식 (4) 직후 문단은 시각별 밀도를 $p_t(x)=\Phi_t(x)\hat\Phi_t(x)$로 인수분해하고, 전방 정책을 $z=g(t)\nabla_x\log\Phi_t(x)$, 후방 정책을 $\hat z=g(t)\nabla_x\log\hat\Phi_t(x)$로 정의한다. 인수분해에 로그와 기울기를 취하면 두 정책의 합은 $g(t)\nabla_x\log p_t(x)$가 된다. 브리지의 종단 분포를 기준 확산의 사전분포와 같게 두면 전방 확산이 이미 종단 조건을 만족한다. 따라서 식 (5)에서는 전방 보정 $z$가 0이고 후방 정책 $\hat z$가 스코어 항을 맡는다.

브리지와 같은 시각별 주변밀도를 갖는 ODE의 속도는 식 (6)으로 주어진다.

$$
\frac{\mathrm{d}x}{\mathrm{d}t}
=
f(x,t)+g(t)z-\frac12g(t)(z+\hat z).
\tag{6}
$$

명제 3.2와 부록 D는 식 (5)의 정책 $(z,\hat z)=(0,g(t)\nabla_x\log p_t(x))$를 식 (6)에 대입한다. 전방 정책이 0이므로 $g(t)z$가 사라지고, 마지막 항이 $-\tfrac12g(t)^2\nabla_x\log p_t(x)$가 되어 식 (2)와 같은 속도장을 얻는다.

DDIB에서 표준 가우시안 사전분포는 두 브리지의 공통 끝점이다. 변환은 소스 분포와 사전분포 사이의 확률흐름을 정방향으로, 타깃 분포와 사전분포 사이의 확률흐름을 역방향으로 따른다. 명제 3.2의 최적수송 해석은 각 구간의 경계 분포와 기준 과정에 적용된다. 논문이 관련 연구로 인용한 I2SB는 이미지 분포 사이의 브리지를 직접 학습한다.

## RGB 팔레트 변환과 분할 이미지 생성에서 MSE가 재는 것

예제 기반 색상 전이(example-guided color transfer)에서는 이미지 한 장의 정규화된 RGB 공간이 한 도메인이다. 이미지마다 확산 모델을 학습한 뒤 원본 이미지의 색을 인코딩하고, 참조 이미지 모델로 복호화해 팔레트를 옮긴다.

![참조 이미지의 팔레트를 두 입력 이미지에 적용한 결과](/assets/img/posts/dual-diffusion-implicit-bridges-for-image-to-ima/figure3.jpg){: w="800" }
_그림 3. 눈 덮인 풍경의 팔레트를 만리장성과 대나무 숲 사진에 적용한다._

표 2는 같은 예제에서 DDIB와 각 최적수송 기준법이 만든 결과를 $[-1,1]$로 정규화한 뒤 두 출력 사이의 픽셀별 평균제곱오차(MSE)를 계산한 것이다. EMD는 Earth Mover’s Distance이며, 값이 작을수록 해당 기준법의 출력이 DDIB 출력에 가깝다.

| 예제 | EMD | Sinkhorn | 선형 매핑 | 가우시안 매핑 |
|---|---:|---:|---:|---:|
| Target 1 | 0.0337 | **0.0281** | 0.0352 | 0.0370 |
| Target 2 | **0.0293** | 0.0326 | 0.0500 | 0.0751 |

Facades와 Maps에서는 사진과 분할 이미지가 짝지어져 있어 생성 결과를 정답 이미지와 직접 비교할 수 있다. 이 실험에서 확산 모델은 도메인별로 학습했고, 학습 전 색상 전처리에는 양쪽 데이터셋의 픽셀을 사용했다. 부록 E.1의 절차는 학습셋의 작은 부분집합에서 실제 사진과 분할 이미지 사이의 색 대응을 Sinkhorn 거리 기준으로 구해 분할 이미지의 팔레트를 바꾸는 방식이다. Maps에서는 두 데이터셋에서 뽑은 약 1,000개 픽셀로 색 구성을 요약했다. 평가에서는 원래 색 공간으로 돌린 결과를 $[-1,1]$로 정규화해 정답과의 픽셀별 MSE를 계산했다.

![Maps에서 위성 사진과 색상 변환 전후의 분할 이미지](/assets/img/posts/dual-diffusion-implicit-bridges-for-image-to-ima/figure7.jpg){: w="700" }
_그림 7. 왼쪽의 위성 사진에 가까운 팔레트로 가운데의 분할 이미지를 변환한 결과가 오른쪽이다._

표 3에서 $A\to B$는 4.3절의 분할 이미지 생성에 해당하고, $B\to A$는 그 역방향이다. DDIB는 두 데이터셋 모두 사진에서 분할 이미지로 변환할 때 비교 방법 중 MSE가 가장 낮았다. 분할 이미지에서 사진으로 변환할 때는 AlignFlow의 MSE가 가장 낮았고, DDIB의 MSE는 두 기준법보다 높았다.

| 데이터셋 | 모델 | $A\to B$ 사진 → 분할 | $B\to A$ 분할 → 사진 |
|---|---|---:|---:|
| Facades | CycleGAN | 0.7129 | 0.3286 |
| Facades | AlignFlow | 0.5801 | **0.2512** |
| Facades | DDIB | **0.5312** | 0.3946 |
| Maps | CycleGAN | 0.0245 | 0.0953 |
| Maps | AlignFlow | 0.0209 | **0.0897** |
| Maps | DDIB | **0.0194** | 0.1302 |

## ImageNet 클래스 변환에서 달라지는 동물의 자세

ImageNet 실험은 1,000개 클래스로 학습된 확산 모델의 $256\times256$ 버전을 사용했다. 분류기 유도(classifier guidance)가 클래스별 그래디언트로 생성 방향을 조절하므로, 한 모델에서 소스와 타깃 클래스에 해당하는 두 벡터장을 구성할 수 있다. 논문은 검증셋 이미지를 소스로 사용했고, 별도의 미세조정 없이 같은 사자 이미지를 여러 동물 클래스로 변환했다. 그림 4의 사자 변환 예에서 호랑이와 재규어는 입을 크게 벌리고, 개는 혀를 내미는 등 클래스에 따라 입 모양이 달라진다.

부록 C는 새와 개처럼 상대적으로 다른 도메인 사이에서 원본의 자세가 정밀하게 보존되지 않는 사례를 보고한다. 저자들은 학습 데이터의 분포에 따라 최적수송 거리에서 가까운 이미지가 원본과 같은 자세를 취하고 있지 않을 수 있다고 설명한다. 더 균질한 AFHQ에서는 이런 사례를 덜 관찰했다. 왕복 일관성이 보장하는 것은 이산화 오차가 없는 조건에서 소스 도메인으로 돌아왔을 때의 복원이다. 타깃 이미지의 자세는 두 분포 사이에서 형성된 대응에 달려 있다.

![소스 이미지에서 타깃 이미지까지 이어지는 동물 이미지 변환 사례](/assets/img/posts/dual-diffusion-implicit-bridges-for-image-to-ima/figure6.jpg){: w="700" }
_그림 6. 각 행의 왼쪽 끝은 소스 이미지이고 오른쪽 끝은 변환 결과다._

한 번의 변환에는 소스 인코딩과 타깃 복호화를 위한 두 번의 ODE 적분이 필요하다. 색상 전이에서는 이미지 한 장이 한 도메인이므로 처리할 이미지가 늘어날 때 학습할 모델도 늘어난다. 논문은 변환 속도 개선과 소스·타깃의 상태 차원이 서로 다른 경우로의 확장을 후속 과제로 제시한다.
