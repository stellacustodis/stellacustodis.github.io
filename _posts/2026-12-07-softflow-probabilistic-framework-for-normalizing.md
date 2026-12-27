---
title: "SoftFlow: Probabilistic Framework for Normalizing Flow on Manifolds"
seo_title: "SoftFlow 논문 리뷰: 다양체 데이터를 위한 정규화 흐름"
date: 2026-12-07 10:00:00 +0900
permalink: /posts/softflow-probabilistic-framework-for-normalizing/
categories:
  - AI
  - Paper Review
tags: [paper-review, normalizing-flow, manifold, point-cloud, generative-model]
description: "저차원 매니폴드 위의 데이터에서 생기는 정규화 흐름의 차원 불일치를, 점마다 무작위로 뽑은 표준편차의 가우시안 노이즈를 더하고 그 표준편차를 조건으로 넣어 우회하는 SoftFlow와, 이를 점군 생성에 적용한 SoftPointFlow를 정리한다."
related: [neural-ordinary-differential-equations, auto-encoding-variational-bayes, discrete-point-flow-networks-for-efficient-point]
paper:
  authors: "Hyeongju Kim, Hyeonseung Lee, Woo Hyun Kang, Joun Yeop Lee, Nam Soo Kim"
  venue: "NeurIPS 2020"
  presentation: "Poster"
  institutions: ["Seoul National University"]
  code: "https://github.com/ANLGBOY/SoftFlow"
---

흐름 기반 생성모델(flow-based generative model)은 같은 차원의 두 확률변수를 가역 변환으로 잇는다. 데이터가 더 낮은 차원의 매니폴드(manifold) 위에 놓이면, 변수 변환 공식으로 학습한다는 전제가 맞지 않는다. SoftFlow는 데이터 점마다 가우시안 노이즈를 더한다. 노이즈의 표준편차는 점마다 무작위로 뽑고, 흐름은 그 표준편차를 조건으로 받아 섭동된 데이터의 조건부 분포를 학습한다. 샘플링할 때는 표준편차를 0이나 작은 값으로 둔다. 저자들은 2차원 평면 위의 1차원 선 분포에서 SoftFlow를 Glow·FFJORD와 샘플로 비교했다. 같은 기법을 PointFlow에 적용한 SoftPointFlow에 대해서는 ShapeNet 점군(point cloud)에서 의자 다리·날개 끝 같은 얇은 구조를 더 잘 형성한다는 결과를 보고한다. 생성 지표인 1-NNA에서 SoftPointFlow가 PointFlow보다 좋은 값을 낸 경우는 airplane의 두 거리와 chair의 Chamfer distance다.

## 같은 차원의 가역 변환을 전제하는 식 (2)와 식 (6)

정규화 흐름(normalizing flow)은 등방성 가우시안 같은 단순한 잠재분포 $p_Z(z)$와 복잡한 데이터 분포 $p_X(x)$를 가역 변환 $f_1,\dots,f_n$의 합성으로 잇는다. $f_i$는 $z^{i-1}$을 $z^i$로 보내는 가역 변환이고, $z^0=z$, $z^n=x$다. 모든 $z^i$는 $\mathbb R^D$의 원소이므로 각 층의 입력과 출력은 같은 차원이다. 데이터에서 잠재변수로 갈 때는 역변환을 차례로 적용한다.

$$
z = f_1^{-1}\circ f_2^{-1}\circ\cdots\circ f_n^{-1}(x) \tag{1}
$$

변수 변환 정리에 따라 로그우도는 잠재변수로 다음과 같이 쓴다.

$$
\log p_X(x) = \log p_Z(z) - \sum_{i=1}^{n}\log\left|\det\left(\frac{\partial f_i}{\partial z^{i-1}}\right)\right| \tag{2}
$$

첫 항은 역변환한 잠재점이 사전분포에서 얼마나 그럴듯한지를 잰다. 둘째 항은 각 층이 국소 부피를 늘리거나 줄인 만큼을 보정하며, 여기 들어가는 야코비안 $\partial f_i/\partial z^{i-1}$은 $D\times D$ 행렬이다. 둘째 항이 없으면, 모든 데이터를 잠재분포의 최빈점 근처로 모으는 변환을 목적함수가 막지 못한다. 따라서 학습에는 $f_i^{-1}$과 이 로그 행렬식을 다루기 쉽게(tractable) 계산할 수 있어야 한다. 학습 뒤 샘플링은 식 (3)·(4)를 따른다. $z\sim p_Z(z)$를 뽑아 $x=f_n\circ f_{n-1}\circ\cdots\circ f_1(z)$를 계산한다.

Chen et al. (2018, [Neural ODE](/posts/neural-ordinary-differential-equations/))이 도입한 연속 정규화 흐름(continuous normalizing flow, CNF)은 잠재변수를 시간에 따라 변하는 $z(t)$로 보고, 그 속도 $f(z(t),t)=dz(t)/dt$를 신경망으로 둔다. $z(t_0)=z$, $z(t_1)=x$일 때 식 (1)·(2)에 대응하는 연속 시간 식은 다음과 같다.

$$
z(t_0) = z(t_1) + \int_{t_1}^{t_0} f(z(t), t)\,dt \tag{5}
$$

$$
\log p(z(t_1)) = \log p(z(t_0)) - \int_{t_0}^{t_1} \mathrm{Tr}\left(\frac{\partial f(z(t), t)}{\partial z(t)}\right) dt \tag{6}
$$

식 (6)의 대각합(trace)은 Hutchinson 추정량(Hutchinson's estimator)으로 효율적으로 계산된다. 그래서 CNF는 이산 흐름처럼 행렬식을 계산하기 쉬운 구조로 신경망을 제한하지 않는다. 샘플링은 식 (5)의 시간 구간을 뒤집어 적분한다. 대신 ODE 솔버의 계산 비용이 커서 학습이 오래 걸린다. 논문은 FFJORD 저자들(Grathwohl et al., 2018)이 MNIST 학습에 GPU 6개로 5일을 썼다는 보고를 예로 든다. 뒤에서 SoftPointFlow가 PointFlow의 CNF를 이산 흐름으로 바꾸는데, 그 이유 중 하나도 CNF 네트워크의 느린 수렴이다.

저자들은 3절에서 식 (2)와 식 (6)이 데이터 분포와 목표 분포의 차원이 같을 때만 유효하다고 지적한다. 이 조건은 식의 형태에서도 읽힌다. 식 (2)의 행렬식과 식 (6)의 대각합은 정사각 행렬에서만 정의된다. 식 (2)에서는 각 층의 입력 $z^{i-1}$과 출력 $z^i$가 같은 $\mathbb R^D$에 있어서 야코비안이 정사각이다. 식 (6)에서는 상태 $z(t)$와 속도 $dz(t)/dt$가 같은 공간에 있어서 야코비안이 정사각이다.

## 2차원에 흩어진 1차원 선 데이터를 목표 잠재분포로 펴지 못하는 FFJORD

저자들은 FFJORD 두 개를 서로 다른 데이터에 학습해 이 전제가 깨지는 경우를 보인다. 그림 1의 위쪽 행은 2차원 데이터 분포이고, 아래쪽 행은 2차원 평면에 흩어진 1차원 매니폴드 데이터다. 각 행은 왼쪽부터 데이터 분포, 학습된 네트워크가 데이터 점을 보낸 잠재변수의 산점도, 학습 목표로 정한 잠재분포다. 차원이 맞는 위쪽에서는 데이터 점이 목표 분포의 모양으로 옮겨진다. 아래쪽에서는 데이터 점에 대응하는 잠재변수의 분포가 목표 분포와 크게 다르다.

![2차원 데이터와 1차원 매니폴드 데이터에 학습한 FFJORD의 잠재공간 비교](/assets/img/posts/softflow-probabilistic-framework-for-normalizing/figure1.png){: w="550" }
_그림 1. 위는 2차원 데이터, 아래는 2차원에 흩어진 1차원 매니폴드 데이터에 학습한 FFJORD다. 왼쪽부터 데이터 분포, 데이터 점을 보낸 잠재변수, 목표 잠재분포다._

저자들은 흐름의 변환이 위상동형사상(homeomorphism)이라는 성질(Dupont et al., 2019)을 원인으로 든다. 1차원 매니폴드 위의 점은 목표 분포의 2차원 모양으로 펼칠 수 없다. 따라서 데이터 점을 변환한 결과는 잠재공간에서 선으로 남는다. 그러면 선 바깥의 잠재점이 데이터 공간의 어디에 대응해야 하는지가 정해지지 않는다. 논문은 이 관찰을 근거로, 매니폴드 위의 데이터에 식 (2)나 식 (6)을 그대로 적용하면 성능이 퇴화할 수 있다고 본다.

## 비정방 야코비안을 쓰는 식 (8)을 흐름으로 구현하기 어려운 세 지점

변수 변환 정리를 차원이 다른 경우로 넓히면, 행렬식 자리에 비정방 야코비안이 만드는 부피가 들어간다. $\mathbb R^m$의 부분집합 $A$(contented subset)에서 $\mathbb R^n$의 매니폴드 $M$으로 가는 함수 $F$를 두자($m<n$). $z\in A$와 $x\in M$이 $F(z)=x$를 만족하면(그림 2), $x$ 주변의 $m$차원 미소 부피 $dV_x$는 식 (7)과 같다.

$$
dV_x = \sqrt{\det(DF)^\dagger DF}\; dV_z \tag{7}
$$

$DF$는 $DF_{ij}=\partial x_i/\partial z_j$인 $n\times m$ 야코비안이다. $dV_z$는 $z$ 주변의 미소 부피이고, $\dagger$는 전치다. 행렬식은 $(m\times n)(n\times m)$ 곱으로 얻는 $m\times m$ 행렬 $(DF)^\dagger DF$에 대해 계산한다. 따라서 로그우도는 다음이 된다.

$$
\log p_X(x) = \log p_Z(z) - \frac{1}{2}\log\left(\det(DF)^\dagger DF\right) \tag{8}
$$

![m차원 부분집합 A를 n차원 공간의 매니폴드 M으로 보내는 함수 F](/assets/img/posts/softflow-probabilistic-framework-for-normalizing/figure2.png){: w="450" }
_그림 2. 잠재공간 $\mathbb R^m$의 부분집합 $A$를 데이터 공간 $\mathbb R^n$의 매니폴드 $M$으로 보내는 $F$. 식 (7)·(8)이 이 설정을 다룬다._

식 (7)에서 $m=n$으로 두면 $DF$가 정사각이고 $\det\big((DF)^\dagger DF\big)=(\det DF)^2$이다. 따라서 $\sqrt{\det\big((DF)^\dagger DF\big)}=|\det DF|$가 된다. 이때 식 (8)은 정사각 야코비안의 로그 행렬식을 빼는 식 (2)의 꼴로 돌아가므로, 식 (8)을 식 (2)의 일반화로 읽을 수 있다. 저자들은 이 식을 흐름 모델의 목적함수로 쓰기 어려운 이유를 세 가지로 정리한다.

1. $F$는 일반적으로 가역이 아니어서 $x$로부터 $z$를 구할 수 없다. $z$를 모르면 식 (8)로 최대우도 학습을 할 수 없다.
2. $(DF)^\dagger DF$는 항상 대칭 행렬이다. 그래서 일반 흐름처럼 야코비안을 하삼각 행렬로 설계해, 행렬식을 대각 원소의 곱으로 얻는 기법을 쓸 수 없다. 저자들은 이 제약 때문에 행렬식 비용이 $O(m^3)$이 될 수 있다고 쓴다.
3. $m$을 정하려면 매니폴드 데이터의 차원을 미리 알아야 한다. 차원을 모르면 $m$을 휴리스틱하게 탐색해야 한다.

논문은 매니폴드 위의 흐름을 다룬 선행 연구(Gemici et al., 2016; Rezende et al., 2020; Brehmer & Cranmer, 2020)에도 한계가 있다고 정리한다. 이들 방법은 수치 안정성을 보장하지 못하거나, 매니폴드의 구조·차원 정보를 미리 요구하거나, 그 정보를 추정하는 추가 학습 단계가 필요할 수 있다. SoftFlow는 이런 가정과 사전 정보 없이 매니폴드 데이터에 흐름을 학습하는 것을 목표로 한다.

## 표준편차 c를 무작위로 뽑아 섭동하고 조건으로 넣는 식 (9)

저자들은 앞의 어려움이 흐름의 출력이 입력과 위상동형이라는 성질에서 나온다고 본다. 그래서 데이터 분포 대신 섭동된 데이터의 조건부 분포를 추정한다. 핵심은 무작위로 고른 분포에서 노이즈를 뽑아 더하고, 그 분포의 파라미터를 조건으로 쓰는 것이다. $i$번째 데이터 점 $x_i$에 대해서는 다음 절차를 따른다.

1. 균등분포에서 $c_i\sim\mathrm{unif}[a,b]$를 뽑는다.
2. 노이즈 분포를 $\mathcal N(0,\Sigma_i)$, $\Sigma_i=c_i^2 I$로 두고 노이즈 벡터 $\nu_i$를 뽑는다.
3. 섭동된 점 $x_i'=x_i+\nu_i$를 만든다.

$c_i$는 노이즈의 표준편차다. $\nu_i$가 더해진 $x_i'$의 분포는 더 이상 저차원 매니폴드에 갇히지 않는다. 잠재변수 $z$를 $x_i'$로 보내는 조건부 흐름 변환을 $f(\cdot\mid c_i)$라 하자($f(z\mid c_i)=x_i'$). 목적함수는 식 (9)다.

$$
\log p_X(x'_i \mid c_i) = \log p_Z(z) - \log \left| \det \left( \frac{\partial f(z \mid c_i)}{\partial z} \right) \right| \tag{9}
$$

형태는 식 (2)와 같은 정사각 야코비안의 변수 변환이다. 달라진 점은 둘이다. 모델링 대상이 $x_i$가 아니라 $x_i'$이고, 흐름이 $c_i$를 조건으로 받는다.

![SoftFlow의 학습 절차: 노이즈 샘플링, 섭동, 조건부 흐름](/assets/img/posts/softflow-probabilistic-framework-for-normalizing/figure3.png){: w="700" }
_그림 3. SoftFlow의 학습 절차. 점마다 $c_i$를 뽑아 노이즈를 더하고, $c_i$를 조건으로 받는 흐름이 섭동된 점을 잠재공간으로 보낸다._

섭동 절차를 확률밀도로 쓰면 식 (9)로 학습할 수 있는 이유가 드러난다. $\nu_i$는 $x_i$와 관계없이 $\mathcal N(0,c_i^2I)$에서 뽑힌다. 그러므로 $c$가 주어졌을 때 섭동된 점의 밀도는, 평균이 데이터 점 $x$인 가우시안 밀도 $\mathcal N(x';x,c^2I)$를 데이터 분포 $p_{\text{data}}$에 대해 평균한 값이다.

$$
p(x'\mid c)=\mathbb E_{x\sim p_{\text{data}}}\left[\mathcal N(x';\,x,\,c^2I)\right]
$$

$c>0$이면 가우시안 밀도가 데이터 공간 전체에서 양수이므로 $p(x'\mid c)$도 전 공간에서 양수다. 논문은 섭동된 데이터 분포의 서포트(support)가 데이터 공간의 전 차원에 걸쳐 있어 식 (9)로 안정적으로 학습할 수 있다고 설명한다. 위 밀도 식이 그 설명을 식으로 옮긴 것이다. 반대로 $c\to0$이면 이 분포는 원래 매니폴드로 모여든다.

학습하는 동안 흐름은 부피가 서로 다른 섭동 분포를 여러 개 본다. 저자들은 이 과정에서 네트워크가 데이터 분포의 모양과 노이즈 파라미터 사이의 관계를 일반화한다고 설명한다. 그래서 샘플링에서는 $c_{sp}$를 작은 값이나 0으로 둔다.

$$
z_{sp} \sim p_Z(z) \tag{10}
$$

$$
x_{sp} = f(z_{sp} \mid c_{sp}) \tag{11}
$$

위의 밀도 식으로 보면 $c=0$에서는 데이터 공간 전체의 밀도가 정의되지 않는다. 따라서 $c_{sp}=0$ 샘플링은 $c>0$에서 학습한 조건부 흐름을 $c=0$인 끝점까지 이어 쓰는 동작으로 해석할 수 있다. 이 동작의 타당성은 위의 일반화 주장과 실험 결과에 기댄다. 같은 방식을 CNF에 적용하려면 동역학이 $c_i$를 조건으로 받게 한다.

$$
\frac{dz(t)}{dt} = f(z(t), t, c_i), \quad z(t_0) = z, \quad z(t_1) = x_i + \nu_i \tag{12}
$$

식 (8)의 세 걸림돌과 맞대어 보면 다음과 같이 대응한다. 첫째, $f(\cdot\mid c)$는 같은 차원 사이의 가역 변환이므로 $x'$에서 $z$를 역변환으로 얻을 수 있다. 둘째, $c$는 변환되는 변수가 아니라 조건 입력이므로 야코비안이 정사각으로 남는다. 그래서 기존 흐름의 행렬식·대각합 계산 구조를 그대로 쓸 수 있다. 셋째, 매니폴드 차원 $m$은 어디에도 등장하지 않는다. 학습 절차에 더해지는 연산은 $c_i$와 $\nu_i$를 뽑는 일과 조건 입력 하나다. 이 대응은 식 (8)과 식 (9)를 나란히 놓고 읽은 해석이다. 논문 자체는 노이즈 파라미터에 조건화한 섭동 데이터 분포를 추정해 차원 불일치를 넘는다고 요약한다.

1절은 기존 흐름 모델의 역양자화(dequantization)를 소개한다. 이미지 같은 이산 데이터에 균등 노이즈를 더하는 전처리이며, Flow++는 이를 변분 역양자화로 바꿨다. SoftFlow도 데이터에 노이즈를 더한다. 다른 점은 노이즈 크기를 점마다 새로 뽑아 흐름의 조건으로 넘기고, 샘플링 때 그 크기를 줄인다는 것이다. 두 기법을 함께 비교한 실험은 본문에 없다.

학습과 샘플링을 의사코드로 쓰면 다음과 같다.

```text
# 학습: 데이터 점 x_i마다
c_i  ~ Unif[a, b]              # 노이즈 표준편차, 점마다 따로 뽑는다
nu_i ~ N(0, c_i^2 I)
x'_i = x_i + nu_i
z_i  = f^{-1}(x'_i | c_i)
log_px_i = log p_Z(z_i) - log|det(∂f(z | c_i)/∂z)|, z = z_i 에서 계산   # 식 (9)
loss = -mean_i(log_px_i)

# 샘플링: 식 (10), (11)
z_sp ~ p_Z(z)
x_sp = f(z_sp | c_sp)          # c_sp = 0 또는 작은 값
```

## 1차원 선만으로 그린 2spirals·circles 등에서 Glow·FFJORD와의 샘플 비교

SoftFlow는 FFJORD 구조 안에 구현했고, 조건 네트워크에 노이즈 파라미터를 받는 차원을 하나 더 붙였다. 학습 때는 $c_i\sim\mathrm{Unif}[0,0.1]$로 뽑아 $\mathcal N(0,c_i^2I)$ 노이즈를 더했다. $c_i$에 20을 곱한 $c_i^{in}$은 CNF 네트워크에 넣었고, 넣는 방식은 FFJORD가 시간 $t$를 조건으로 넣는 방식과 같다. 섭동에는 원래의 $c_i$를 쓰고 조건에는 키운 $c_i^{in}$을 쓰므로, 구현할 때는 두 값을 구분해야 한다. $c_{sp}$를 0이 아닌 값으로 쓸 때도 같은 배율을 거친 값을 넣어야 학습 때의 조건과 맞는다.

데이터는 2spirals, swissroll, circles, 2sines, target의 다섯 분포이고, 부피 성분을 배제하려고 모두 1차원 선으로만 구성했다. SoftFlow와 FFJORD는 Adam(학습률 $10^{-3}$)으로 36K 반복 학습했다. SoftFlow는 FFJORD 구조에 조건 차원을 더한 모델이고 옵티마이저·학습률·반복 수도 같다. 따라서 이 쌍을 섭동·조건화의 효과를 가장 직접 비교하는 조합으로 볼 수 있다. 비교 대상 Glow는 100층 모델을 100K 반복 학습해 구조와 학습 반복 수가 모두 다르다.

샘플링에서는 $c_{sp}=0$으로 두었다. 저자들의 관찰에 따르면 그림 4에서 Glow는 대부분의 분포에서 가장 나쁜 결과를 보였고, FFJORD는 샘플 무리 일부가 데이터 분포에 맞지 않았다. circles 분포에서는 Glow와 FFJORD 모두 원 주변에 흩어진 샘플을 만들었고, 안쪽 원과 바깥쪽 원을 잇는 곡선 모양의 샘플도 만들었다. 저자들은 SoftFlow가 매니폴드 데이터에 맞는 목적함수로 최적화되어 데이터 분포를 따르는 샘플을 생성했다고 보고한다. 4.1절의 비교는 샘플 산점도로만 제시되며, 정량 지표는 없다.

![다섯 가지 1차원 선 분포에 대한 데이터와 Glow, FFJORD, SoftFlow의 샘플](/assets/img/posts/softflow-probabilistic-framework-for-normalizing/figure4.png){: w="700" }
_그림 4. 다섯 가지 1차원 선 분포(왼쪽부터 2spirals, swissroll, circles, 2sines, target). 행은 위부터 데이터, Glow, FFJORD, SoftFlow의 샘플이며, SoftFlow는 $c_{sp}=0$으로 샘플링했다._

저자들은 $c_{sp}$를 0부터 0.1까지(0, 0.02, 0.04, 0.06, 0.08, 0.1) 바꾸며 샘플을 뽑았다(그림 5). 값마다 서로 다른 분포를 따르는 샘플이 나왔다. 저자들은 이를 근거로 SoftFlow를 보지 못한 분포의 추정이나 그럴듯한 합성 분포 생성에 쓸 수 있다고 해석한다. 그러나 이 $c_{sp}$ 범위는 학습 때 $c_i$를 뽑은 구간 $[0,0.1]$과 같으므로, 그림 5는 학습한 조건 구간 안에서의 동작을 보여 준다. 또 이 실험과 뒤의 점군 실험은 모두 하한 $a=0$을 썼으므로, $c_{sp}=0$은 학습 구간의 끝점이다. 하한을 0보다 크게 잡은 설정이나 학습 구간 밖의 $c_{sp}$에서 샘플이 어떻게 되는지는 본문 실험에 포함되지 않았다.

![c_sp 값을 바꿔 SoftFlow에서 뽑은 샘플](/assets/img/posts/softflow-probabilistic-framework-for-normalizing/figure5.png){: w="700" }
_그림 5. $c_{sp}$를 0에서 0.1까지 바꾸며 SoftFlow에서 뽑은 샘플._

## SoftPointFlow: 형상 잠재변수 S와 점별 표준편차 c_i를 조건으로 받는 식 (14)

논문은 PointFlow(Yang et al., 2019)를 당시 점군 생성의 최고 성능 모델로 소개하면서, 얇은 구조를 형성하는 데 어려움이 있었다고 쓴다. 저자들은 이 어려움이 저차원 매니폴드 위의 밀도를 추정하지 못하는 정규화 흐름의 성질에서 온다고 가정한다. 그리고 PointFlow에 SoftFlow 기법을 적용한 SoftPointFlow를 제안한다.

SoftPointFlow는 PointFlow와 같은 학습 틀에서 형상과 점의 2단계 계층 분포를 모델링한다. $M$개 점으로 된 점 집합 $X_{set}$은 인코더 $q_\phi$(PointFlow와 같은 구조)를 거쳐 형상 잠재변수 $S$로 인코딩된다. 이때 재매개변수화 기법(reparameterization trick; Kingma & Welling, 2013, [VAE](/posts/auto-encoding-variational-bayes/))을 쓰므로, $S$에 대한 기댓값을 거치는 기울기가 인코더 파라미터 $\phi$까지 전달된다. $S$의 사전분포는 Glow와 비슷한 구조의 PriorFlow $f_\psi$로 두어, 표현력이 더 크고 학습 가능한 분포로 만든다. 각 점은 다음과 같이 섭동한다.

$$
x'_i = x_i + \nu_i, \quad \nu_i \sim \mathcal{N}(0, c_i^2 I), \quad c_i \sim \mathrm{unif}[a, b] \tag{13}
$$

$c_i$는 점마다 따로 뽑힌다(논문 그림 6도 $i=1,\dots,M$마다 $c_i$를 표기한다). 그래서 한 형상 안에서도 점마다 섭동의 크기가 다르고, $S$는 모든 점이 공유한다. 섭동된 점 $x_i'$는 DecoderFlow $g_\theta$를 거치며, 그 결과로 $S$와 $c_i$가 주어졌을 때의 조건부 우도를 계산한다.

| 기호 | 의미 |
|---|---|
| $X_{set}=\{x_1,\dots,x_M\}$ | 한 형상의 점 집합. 실험에서 $M=2048$ |
| $q_\phi(S\mid X_{set})$ | 점 집합을 형상 잠재변수 $S$로 보내는 인코더 |
| $f_\psi$ | $Z$를 $S$로 보내는 PriorFlow, $Z=f_\psi^{-1}(S)$ |
| $g_\theta(\cdot\mid S,c_i)$ | $z_i$를 $x_i'$로 보내는 DecoderFlow, $z_i=g_\theta^{-1}(x_i'\mid S,c_i)$ |
| $H[\cdot]$ | 엔트로피 |

목적함수는 식 (14)다.

$$
\begin{aligned}
\mathcal{L}(X_{set}; \theta, \psi, \phi) &= \mathbb{E}_{q_\phi(S|X_{set})}[\log p_\theta(X_{set}|S) + \log p_\psi(S) - \log q_\phi(S|X_{set})] \\
&\approx \mathbb{E}_{q_\phi(S|X_{set})} \Bigg[ \sum_{i=1}^{M} \Bigg( \mathbb{E}_{c_i \sim \mathrm{unif}[a,b]} \bigg[ \log p(z_i) - \log \left| \det \left( \frac{\partial g_\theta(z_i|S, c_i)}{\partial z_i} \right) \right| \bigg] \Bigg) \\
&\quad + \log p(Z) - \log \left| \det \left( \frac{\partial f_\psi(Z)}{\partial Z} \right) \right| \Bigg] + H[q_\phi(S|X_{set})]
\end{aligned} \tag{14}
$$

첫 줄은 변분 하한(ELBO)이다. 재구성 로그우도와 사전 로그밀도의 합에서 인코더 로그밀도를 뺀 값을 $q_\phi$에 대해 평균한다. 두 줄을 항별로 대응시키면 각 항의 역할이 드러난다.

- $\log p_\psi(S)$는 $\log p(Z) - \log|\det(\partial f_\psi(Z)/\partial Z)|$가 된다. $S=f_\psi(Z)$에 대한 변수 변환이므로 등식이며, PriorFlow가 사전분포를 고정된 가우시안보다 유연한 분포로 만든다.
- $-\mathbb E_{q_\phi}[\log q_\phi(S\mid X_{set})]$는 $H[q_\phi(S\mid X_{set})]$가 된다. 엔트로피의 정의 그대로다.
- $\log p_\theta(X_{set}\mid S)$는 점별 항의 합으로 바뀐다. 괄호 안은 식 (9)와 같은 꼴, 곧 $S$와 $c_i$가 주어졌을 때 섭동된 점 $x_i'$의 로그우도이고, 점별 합은 $S$가 주어지면 점들을 서로 독립으로 다루는 형태다. 깨끗한 점 집합의 재구성 우도가 노이즈 크기에 대한 기댓값이 붙은 섭동 점 우도로 바뀌는 자리이며, 나머지 두 대응이 등식이므로 $\approx$는 이 치환에서 생긴다고 읽을 수 있다.

점 쪽 잠재변수 $z_i$는 3차원 점과 같은 차원이다. 논문 그림 6의 블록 다이어그램은 점 쪽 잠재분포를 3차원 정규분포로, 형상 쪽 잠재분포를 $S$와 같은 차원의 정규분포로 표기한다. 같은 그림에서 $c_i$는 두 경로로 쓰인다. 하나는 공분산 $\Sigma_i$를 거쳐 섭동에 쓰이는 경로이고, 다른 하나는 키운(scale up) 뒤 DecoderFlow의 AR 층에 조건으로 들어가는 경로다. 식 (14)의 항 구성을 점 집합 하나에 대해 풀면 다음과 같다. 5.1절에는 기댓값을 근사하는 샘플 수가 적혀 있지 않으므로, 아래 의사코드는 항 구성을 보여 주는 용도다. 조건 입력은 다음 절의 학습 설정대로 키운 값을 쓴다.

```text
# 점 집합 X_set = {x_1, ..., x_M} 하나에 대한 식 (14)의 항
S ~ q_phi(S | X_set)                          # 재매개변수화로 샘플
Z = f_psi^{-1}(S)
prior = log p(Z) - log|det(∂f_psi(Z)/∂Z)|
recon = 0
for i in 1..M:
    c_i  ~ unif[a, b]                         # 점마다 따로 뽑는다
    x'_i = x_i + N(0, c_i^2 I)                # 식 (13), 섭동에는 원래의 c_i
    c_in = scale_up(c_i)                      # 5.1절: 최댓값이 2가 되도록 키워 AR 층에 넣는다
    z_i  = g_theta^{-1}(x'_i | S, c_in)
    recon += log p(z_i) - log|det(∂g_theta(z_i | S, c_in)/∂z_i)|
elbo = recon + prior + H[q_phi(S | X_set)]    # 최대화 대상
```

PointFlow의 CNF 네트워크는 이산 정규화 흐름으로 바꿨다. 저자들이 밝힌 이유는 두 가지다. 하나는 CNF 네트워크의 느린 수렴이고, 다른 하나는 제안 기법을 이산 흐름에서도 검증하려는 목적이다. DecoderFlow는 자기회귀(autoregressive, AR) 층을 흐름 변환으로 쓴다. AR 층은 학습 때 병렬로 계산되지만 샘플링에서는 순차 연산이 필요하다. 저자들은 처리하는 벡터가 3차원뿐이라 샘플링 속도가 크게 떨어지지 않는다고 설명하며, 샘플링 시간의 측정값은 본문에 제시되지 않는다.

### PriorFlow·DecoderFlow 구성과 ShapeNet 학습 설정

| | PriorFlow | DecoderFlow |
|---|---|---|
| 흐름 블록 | actnorm, 가역 1x1 합성곱, 아핀 커플링 층의 블록 12개 | actnorm, 가역 1x1 합성곱, AR 층의 블록 9개 |
| 변환 내부 | 게이트 tanh 비선형성과 잔차·스킵 연결을 쓴 합성곱 4층, 256채널 | 게이트 tanh 유닛을 쓴 선형층 3개, 선형·게이트 층 256채널 |
| 조건 입력 | 없음 | 입력 점과 노이즈 파라미터를 이어 붙여 선형층에 넣고, $S$는 게이트 층을 거치는 전역 조건 |
| 그 밖 | $S$를 8채널로 squeeze하고, 4블록마다 2채널을 분리하는 다중 스케일 구조 | 학습 때 $c_i\sim\mathrm{unif}[0,0.075]$를 최댓값이 2가 되도록 키워 AR 층에 넣음 |

데이터는 ShapeNet Core v2의 airplane, chair, car 세 범주다. 학습·테스트 구성은 Yang et al. (2019)을 따랐다. 검증 세트는 학습 세트의 형상마다 5K개 점을 써서 만들었다. 점 집합 하나는 2048개 점이다($M=2048$). 학습은 배치 크기 128로 15K 에폭 동안 2080-Ti GPU 네 개에서 진행했다. Adam의 초기 학습률은 0.002이고 5K 에폭마다 절반으로 줄였다. 샘플링에서는 $c_{sp}=0$으로 두었다.

## 의자 다리·날개 끝의 재현과 ShapeNet 1-NNA

그림 7은 seen 데이터의 재구성, unseen 데이터의 재구성, 합성 샘플을 PointFlow와 SoftPointFlow로 나란히 보인다. 저자들에 따르면 PointFlow는 흐린 샘플을 냈고, 의자 다리나 날개 끝 같은 얇은 구조를 형성하지 못했다. SoftPointFlow는 물체의 세부를 잘 잡았다. 이 그림은 두 모델의 차이를 드러내려고 축 비율을 조정해 그렸다.

![PointFlow와 SoftPointFlow의 재구성·합성 점군](/assets/img/posts/softflow-probabilistic-framework-for-normalizing/figure7.jpg){: w="700" }
_그림 7. PointFlow와 SoftPointFlow의 점군. 왼쪽부터 seen 데이터 재구성, unseen 데이터 재구성, 합성 샘플이다. 차이를 보이려고 축 비율을 조정했다._

저자들은 두 모델이 배운 표현을 보려고 잠재변수를 $\mathcal N(0,\sigma_z^2 I)$에서 뽑았다. $\sigma_z$는 0.6부터 1.4까지 바꾸었고, 뽑은 잠재변수를 데이터 공간으로 보냈다(그림 8). 저자들의 예상은 다음과 같았다. $\sigma_z$가 작아 고밀도 영역 근처에서 뽑히면, 점이 의자 몸체 같은 물체의 주요 부분에 모인다. 반대로 $\sigma_z$가 크면 의자 다리 같은 얇은 구조 쪽에 모인다. 전체 경향은 예상과 비슷했다. 그러나 $\sigma_z$가 커질 때 PointFlow는 의자 몸체 아래의 X자 구조를 잡지 못했고, SoftPointFlow는 X자를 이루는 점을 만들었다. $\sigma_z$가 작아질 때는 PointFlow의 샘플이 의자 중심에 몰렸고, SoftPointFlow의 샘플은 전체 구조를 유지했다. 저자들은 이를 근거로 SoftPointFlow가 매니폴드 데이터에서 더 바람직한 특징을 배우고 잠재변수의 분산에 강건하다고 해석한다. 본문은 이 결과를 의자 예시로만 설명한다.

![잠재분포의 표준편차를 바꾼 재구성 샘플](/assets/img/posts/softflow-probabilistic-framework-for-normalizing/figure8.png){: w="700" }
_그림 8. 잠재변수를 $\mathcal N(0,\sigma_z^2 I)$에서 뽑을 때 $\sigma_z$를 0.6~1.4로 바꾼 재구성 샘플._

정량 비교에는 1-최근접 이웃 정확도(1-nearest neighbor accuracy, 1-NNA)를 쓴다. 1-NNA는 1-NN 분류기의 leave-one-out 정확도이고 이상값은 50%다(Lopez-Paz & Oquab, 2016). 점군 사이 거리는 Chamfer distance(CD)와 earth mover's distance(EMD) 두 가지로 쟀다. l-GAN, PC-GAN, PointFlow의 수치는 Yang et al. (2019)의 보고값을 그대로 옮긴 것이다. 표의 값은 모두 이상값 50%보다 높으므로, 이 표에서는 낮을수록 좋다.

| 범주 | 모델 | CD | EMD |
|---|---|---:|---:|
| Airplane | l-GAN (EMD) | 87.65 | 85.68 |
| | PC-GAN | 94.35 | 92.32 |
| | PointFlow | 75.68 | 75.06 |
| | SoftPointFlow | 70.92 | 69.44 |
| Chair | l-GAN (EMD) | 64.73 | 65.56 |
| | PC-GAN | 76.03 | 78.37 |
| | PointFlow | 60.88 | 59.89 |
| | SoftPointFlow | 59.95 | 63.51 |
| Car | l-GAN (EMD) | 69.74 | 68.32 |
| | PC-GAN | 92.19 | 90.87 |
| | PointFlow | 60.65 | 62.36 |
| | SoftPointFlow | 62.63 | 64.71 |

_표 1. ShapeNet 세 범주의 생성 결과 1-NNA(%). 낮을수록 좋다._

SoftPointFlow는 세 범주와 두 거리 모두에서 GAN 기반 두 모델보다 낮은 값을 기록했다. PointFlow와 비교하면 결과가 갈린다. airplane에서는 CD가 75.68%에서 70.92%로, EMD가 75.06%에서 69.44%로 SoftPointFlow 쪽이 낮다. chair의 CD는 PointFlow 60.88%, SoftPointFlow 59.95%로 SoftPointFlow가 낮다. 그러나 chair의 EMD는 59.89%와 63.51%로 PointFlow가 낮다. car에서는 CD 60.65%와 62.63%, EMD 62.36%와 64.71%로 두 거리 모두 PointFlow가 낮다.

저자들은 airplane·chair에서 경쟁력 있는 성능을, car에서 약간 낮은 점수를 얻었다고 정리한다. 그리고 car 데이터에는 얇은 구조의 비율이 상대적으로 낮으므로 이 결과도 제안 기법을 지지한다고 본다. 5.1절은 범주별 얇은 구조의 비율을 따로 측정하지 않으므로, 이 설명은 저자들의 해석으로 읽어야 한다. 초록과 결론은 점군 생성에서 state-of-the-art 성능을 얻었다고 쓰지만, 표 1에서 SoftPointFlow가 PointFlow보다 낮은 1-NNA를 기록한 경우는 airplane의 CD·EMD와 chair의 CD다.

지각 품질은 선호도 평가로 따로 쟀다. 범주마다 60개 점군을 무작위로 골라 PointFlow와 SoftPointFlow로 재구성했다. 참가자 31명에게 기준 점군 하나와 두 재구성을 보여 주었고, 두 재구성의 제시 순서는 무작위였다. 참가자는 어느 쪽이 기준과 더 비슷하고 품질이 좋은지 답했다. 이 평가는 생성이 아니라 재구성 품질을 잰다. 따라서 표 1의 생성 지표와는 다른 과제의 결과다.

| 범주(조건) | PointFlow 선호 | 중립 | SoftPointFlow 선호 |
|---|---:|---:|---:|
| Airplane (seen) | 12% | 12% | 76% |
| Airplane (unseen) | 12% | 11% | 76% |
| Chair (seen) | 13% | 8% | 79% |
| Chair (unseen) | 22% | 27% | 51% |
| Car (seen) | 27% | 17% | 56% |
| Car (unseen) | 34% | 19% | 47% |

_논문 그림 9의 선호도 평가 응답 비율._

여섯 조건 모두에서 SoftPointFlow 선호 비율이 PointFlow 선호 비율보다 높고, 저자들도 모든 경우에서 SoftPointFlow가 더 좋은 점수를 받았다고 보고한다. 저자들이 차이가 크다고 꼽은 조건은 airplane 형상과 seen chair 형상이며, 이 조건들의 SoftPointFlow 선호는 airplane seen·unseen이 모두 76%, chair seen이 79%다. 나머지 세 조건인 chair unseen, car seen, car unseen에서는 중립 응답이 각각 27%, 17%, 19%로 앞의 세 조건(12%, 11%, 8%)보다 많고, SoftPointFlow 선호는 각각 51%, 56%, 47%다. car unseen에서는 SoftPointFlow 선호가 절반에 못 미치지만 PointFlow 선호 34%보다는 높다. car는 표 1에서도 두 거리 모두 PointFlow의 1-NNA가 더 낮았던 범주다.

## 노이즈 분포의 선택과 섭동·구조 변경이 분리되지 않은 비교

저자들은 결론에서 두 가지 개선 방향을 든다. 하나는 어떤 노이즈 분포가 학습에 더 유용한지를 이론적으로 밝히는 것이고, 다른 하나는 노이즈 파라미터를 효율적으로 활용하는 구조를 탐색하는 것이다. 현재 설계는 표준편차를 균등분포에서 뽑아 등방성 가우시안을 더한다. 첫째 개선 방향은 이 설계가 이론적으로 정해진 선택은 아니라는 뜻으로 읽힌다. 실험에서 쓴 범위도 2차원 실험은 $[0,0.1]$, 점군 실험은 $[0,0.075]$로 다르며, 4.1절과 5.1절에는 이 범위를 바꾼 비교가 없다.

PointFlow 대비 결과에는 두 변경이 함께 들어 있다. SoftPointFlow는 섭동과 조건화를 더했고, 동시에 PointFlow의 CNF를 이산 흐름(PriorFlow, AR 층을 쓰는 DecoderFlow)으로 바꿨다. 5.1절에는 섭동 없이 같은 이산 흐름 구조만 학습한 비교가 없다. 그래서 얇은 구조가 나아진 결과를 섭동 기법에 어느 정도 돌릴 수 있는지는 실험으로 나뉘지 않는다. 결과는 얇은 구조의 어려움이 매니폴드 위의 밀도 추정 문제에서 온다는 저자들의 가정과 양립하지만, 그 가정을 따로 검증한 실험은 아니다.

1절은 흐름 모델의 장점으로 정확한 로그우도 평가를 꼽는다. SoftFlow가 학습하는 것은 식 (9)의 $p_X(x'\mid c)$, 곧 $c>0$으로 섭동된 데이터의 조건부 밀도다. 앞의 밀도 식에 따르면 $c=0$에서는 데이터 공간 전체의 밀도가 정의되지 않는다. 따라서 SoftFlow는 매니폴드 위 원본 데이터의 로그우도를 직접 읽어 내는 용도로는 쓰기 어렵다고 해석할 수 있다. 논문의 평가도 샘플 그림, 1-NNA, 선호도 평가처럼 샘플을 기준으로 이루어진다.
