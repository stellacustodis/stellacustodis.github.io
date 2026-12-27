---
title: "Improving Tuning-Free Real Image Editing with Proximal Guidance"
seo_title: "ProxNPI·ProxMasaCtrl 논문 리뷰: 튜닝 없는 실제 이미지 편집"
date: 2026-11-28 16:32:45 +0900
permalink: /posts/improving-tuning-free-real-image-editing-with-pr/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, ddim-inversion, attention-control]
description: "ProxNPI와 ProxMasaCtrl은 확산 모델의 잡음 예측 차이에 임계값을 적용해 편집 강도를 조절한다. 역변환 가이던스가 원본의 세부를 보존하는 방식과 두 방법의 실험 조건을 살펴본다."
related: [ddim, null-text-inversion, masactrl]
paper:
  authors: "Ligong Han, Song Wen, Qi Chen, Zhixing Zhang, Kunpeng Song, Mengwei Ren, Ruijiang Gao, Anastasis Stathopoulos, Xiaoxiao He, Yuxiao Chen, Di Liu, Qilong Zhangli, Jindong Jiang, Zhaoyang Xia, Akash Srivastava, Dimitris Metaxas"
  venue: "WACV 2024"
  institutions: ["Rutgers University", "Laval University", "New York University", "UT Austin", "MIT-IBM Watson AI Lab"]
  notable_authors: ["Dimitris N. Metaxas"]
  arxiv: "https://arxiv.org/abs/2306.05414"
  code: "https://github.com/phymhan/prompt-to-prompt"
---

## DDIM 역변환 경로와 재구성 경로가 갈라지는 지점

확산 모델로 실사진을 편집할 때는 목표 프롬프트의 속성을 반영하면서 배경과 대상의 세부를 보존해야 한다. [DDIM](/posts/ddim/) 역변환(DDIM inversion)은 원본을 잠재 잡음 상태로 옮겨 편집의 출발점을 만든다. 논문에서는 원본 프롬프트와 분류기 없는 가이던스(classifier-free guidance, CFG) 배율 $w=1$로 역변환한다. 편집할 때는 목표 속성을 두드러지게 하려고 더 큰 배율을 쓸 수 있다. 같은 역변환 상태에서 출발해도 샘플링에 쓰는 잡음 예측이 달라지면 원본 재구성의 정확도가 떨어질 수 있다.

이 논문은 근접 가이던스(proximal guidance)로 CFG가 증폭하는 잡음 예측 차이를 성분별로 조절한다. ProxNPI는 편집 신호가 작은 성분에 역변환 경로를 참조하는 보정을 적용할 수 있다. ProxMasaCtrl은 원본 특징을 조회하는 상호 셀프 어텐션(mutual self-attention)에 근접 연산을 결합해 자세와 배치를 편집한다.

$z_0$는 원본 잠재 상태, $z_t$는 단계 $t$의 잠재 상태다. 역변환은 $0$에서 $T$로, 결정론적 DDIM 샘플링은 $T$에서 $0$으로 진행한다. $C$는 원본 프롬프트의 조건 임베딩이며, $\epsilon_\theta(z_t,t,C)$는 해당 상태와 조건에서의 잡음 예측이다. DDIM의 스칼라 계수 $\alpha_t$에 대해 $a_t=\sqrt{\alpha_t}$, $r_t=\sqrt{1/\alpha_t-1}$로 적으면 논문의 식 (1)은 다음과 같다.

$$
z_{t-1}
= \frac{a_{t-1}}{a_t}z_t
+ a_{t-1}(r_{t-1}-r_t)\epsilon_\theta(z_t,t,C).
\tag{1}
$$

식 (1)을 $z_t$에 대해 정리한 식 (2)의 우변에는 아직 구하려는 $z_t$가 들어 있다. 식 (3)은 이 잡음 예측을 이미 확보한 직전 상태와 단계에서의 예측으로 대체하는 오일러 근사다. $z_0^*=z_0$에서 이 갱신을 반복해 역변환 경로 $\{z_t^*\}$를 얻는다.

$$
z_t
= \frac{a_t}{a_{t-1}}z_{t-1}
+ a_t(r_t-r_{t-1})\epsilon_\theta(z_t,t,C).
\tag{2}
$$

$$
z_t^*
= \frac{a_t}{a_{t-1}}z_{t-1}^*
+ a_t(r_t-r_{t-1})\epsilon_\theta(z_{t-1}^*,t-1,C).
\tag{3}
$$

역변환의 식 (3)은 $(z_{t-1}^*,t-1)$에서 잡음을 예측한다. 그 결과인 $z_t^*$에서 식 (1)로 돌아갈 때는 $(z_t^*,t)$에서 잡음을 예측한다. 인접 단계의 두 예측이 달라지면 재구성 경로가 역변환 경로에서 벗어날 수 있다.

CFG는 원본 조건 $C$에서의 예측과 빈 프롬프트 임베딩 $\varnothing$에서의 예측을 배율 $w$로 결합한다.

$$
\tilde{\epsilon}_\theta(z_t,t,C,\varnothing)
= w\epsilon_\theta(z_t,t,C)
+ (1-w)\epsilon_\theta(z_t,t,\varnothing).
\tag{4}
$$

[널 텍스트 역변환](/posts/null-text-inversion/)(Null-text inversion, NTI)은 $w=1$로 얻은 $z_T^*$에서 재구성을 시작하고, 큰 $w$에서도 역변환 경로를 따라가도록 단계별 임베딩 $\varnothing_t$를 최적화한다. 현재 NTI 재구성 상태가 $\bar z_t$일 때, 식 (5)는 한 스텝 뒤의 상태와 역변환 목표 $z_{t-1}^*$ 사이의 제곱 오차를 최소화한다.

$$
\min_{\varnothing_t}
\bigl\|z_{t-1}(\bar z_t,\varnothing_t,C)-z^*_{t-1}\bigr\|_2^2.
\tag{5}
$$

네거티브 프롬프트 역변환(Negative-prompt inversion, NPI)은 단계마다 $\varnothing_t=C$를 사용한다. 두 예측이 같고 계수의 합이 1이므로, 큰 $w$를 지정해도 원본 프롬프트로 재구성할 때의 잡음 예측은 $w=1$인 DDIM과 같다.

$$
\tilde{\epsilon}_\theta(z_t,t,C,C)
= w\epsilon_\theta(z_t,t,C)
+ (1-w)\epsilon_\theta(z_t,t,C)
= \epsilon_\theta(z_t,t,C).
\tag{6}
$$

Remark 3.1은 식 (5)의 추적 목표를 DDIM 재구성 경로의 상태 $\hat z_{t-1}$로 두면 $\varnothing_t=C$가 정확한 해가 된다고 설명한다. 두 경로가 같은 $z_T^*$에서 출발하면 식 (6)에 의해 첫 갱신이 같고, 이후에도 상태와 잡음 예측이 같아 단계별 제곱 오차가 0이다. 식 (5)의 원래 목표인 역변환 상태 $z_{t-1}^*$를 추적하는 NPI의 유도는 인접 상태와 시점에서의 원본 조건 잡음 예측이 서로 가깝다는 근사에 의존한다.

## ProxNPI가 원본과 목표의 잡음 차이를 자르는 기준

편집 단계에서는 현재 잠재 상태 $\tilde z_t$를 공유한 채 원본 조건 $C$와 목표 조건 $C'$로 잡음을 각각 예측한다. 두 예측을 $\tilde\epsilon_{\mathrm{src}}$, $\tilde\epsilon_{\mathrm{tar}}$라 하면, 식 (4)의 무조건부 자리에 원본 조건을 넣은 NPI는 원본 조건 예측에 $w\Delta_t$를 더한다. 여기서 $\Delta_t=\tilde\epsilon_{\mathrm{tar}}-\tilde\epsilon_{\mathrm{src}}$는 편집 방향이다. 저자들은 이 차이가 과도하게 증폭돼 보존할 세부에도 변화가 생기는 사례를 관찰했다. ProxNPI는 $w$를 곱하기 전에 $\Delta_t$에 근접 연산자(proximal operator)를 적용한다.

식 (7)의 정규화 계수를 $\rho\geq0$으로 쓰자. $x$는 원래 잡음 차이, $u$는 보정 후의 값이다. 첫 항은 $u$를 $x$ 가까이에 두고, 둘째 항은 $L_1$ 또는 $L_0$ 정규화로 0이 되는 성분을 늘린다.

$$
\operatorname{prox}_{\rho,L_p}(x)
= \arg\min_u\left(\frac12\|u-x\|_2^2+\rho\|u\|_p\right),
\qquad p\in\{0,1\}.
\tag{7}
$$

$L_1$의 소프트 임계값은 문턱 안의 성분을 0으로 만들고, 문턱을 넘은 성분도 크기를 $\rho$만큼 줄인다. $u_i$가 양수 또는 음수일 때 제곱 오차의 기울기 $u_i-x_i$에 각각 $\rho$ 또는 $-\rho$를 더해 0으로 두면 아래 식을 얻는다. $|x_i|\leq\rho$이면 $u_i=0$에서 목적함수의 부분기울기 집합에 0이 포함된다.

$$
[\operatorname{prox}_{\rho,L_1}(x)]_i
= \operatorname{sgn}(x_i)\max(|x_i|-\rho,0).
\tag{8}
$$

$L_0$의 하드 임계값은 문턱을 넘은 성분의 원래 값을 유지한다. $x_i\ne0$일 때 성분을 0으로 두는 비용은 $x_i^2/2$, $x_i$를 그대로 두는 비용은 $\rho$다. 두 비용이 같은 경계에서는 논문의 식 (9)가 0을 택한다.

$$
[\operatorname{prox}_{\rho,L_0}(x)]_i
=\begin{cases}
x_i & |x_i|>\sqrt{2\rho},\\
0 & |x_i|\leq\sqrt{2\rho}.
\end{cases}
\tag{9}
$$

논문은 각 단계의 $|\Delta_t|$에서 선택한 분위수로 실제 절단값 $\tau_t$를 정한다. 식 (8)과 (9)를 이 절단값으로 쓰려면 소프트 임계값은 $\rho=\tau_t$, 하드 임계값은 $\rho=\tau_t^2/2$로 놓는다. 근접 연산의 출력이 $\Delta_t$와 같으면 해당 스텝의 잡음 예측은 NPI와 일치한다. 모든 스텝에서 편집 항이 0이고 별도의 잠재 상태 보정도 꺼져 있으면 원본 조건의 DDIM 재구성 경로를 따른다.

![한 추론 단계에서 직접 CFG, NPI, ProxNPI가 구성하는 잡음 방향](/assets/img/posts/improving-tuning-free-real-image-editing-with-pr/figure3.png){: w="800" }
_그림 3. CFG 배율이 $w=2$인 예시에서 ProxNPI는 소프트 임계값을 적용한 편집 방향에 배율을 곱한 뒤 원본 조건의 예측에 더한다._

## 편집 신호가 작은 잠재 성분을 역변환 경로로 당기기

편집 항을 줄여도 원본 조건의 DDIM 재구성 자체에 남은 오차는 이어진다. 역변환 가이던스(inversion guidance)는 DDIM 스텝을 마친 상태 $\tilde z_{t-1}$를 저장해 둔 역변환 상태 $z^*_{t-1}$ 쪽으로 당긴다. 이진 마스크 $M_t$는 임계값을 적용하기 전의 잡음 차이에서 $|\Delta_t|\leq\tau_t$인 성분을 고른다.

한 스텝 동안 $M_t$를 고정하면 이 보정은 $\frac12\|M_t\odot(u-z^*_{t-1})\|_2^2$에 대한 경사 하강 한 번이다. 이진 마스크는 성분별로 제곱해도 같으므로 기울기는 $M_t\odot(u-z^*_{t-1})$다. 선택된 성분에서 $0<\eta<1$이면 현재 상태와 역변환 상태를 보간하고, $\eta=1$이면 역변환값으로 대체한다. 논문의 식 (10)은 이 두 연산을 제약 문제로 해석한다. NPI는 DDIM 재구성 상태를 추적하는 목적함수에 대응하고, 역변환 가이던스는 마스크가 선택한 성분을 제약의 목표인 $z^*_{t-1}$ 쪽으로 옮긴다.

아래 의사코드는 Algorithm 1의 초기화와 반복 갱신을 실제 절단값 $\tau_t$로 표현한 것이다. `threshold`는 소프트 또는 하드 임계값 연산이고, `q`는 분위수 설정이다.

```text
z_star[0…T] = DDIMInvert(z0, C, w=1), saving the trajectory
z = z_star[T]

for t = T, ..., 1:
    eps_src = eps_theta(z, t, C)
    eps_tar = eps_theta(z, t, C_target)
    delta = eps_tar - eps_src

    tau = quantile(abs(delta), q)
    eps = eps_src + w * threshold(delta, tau)
    mask = abs(delta) <= tau

    z0_est = z / a[t] - r[t] * eps
    z_prev = a[t-1] * z0_est + sqrt(1 - alpha[t-1]) * eps

    if inversion_guidance and t < T_inv:
        z_prev = z_prev - eta * mask * (z_prev - z_star[t-1])

    z = z_prev
```

`z0_est`는 현재 단계에서 추정한 깨끗한 잠재 상태다. 여기에 $t-1$의 스케줄 계수로 잡음을 다시 섞은 `z_prev`가 다음 반복의 상태가 된다. $t<T_{\mathrm{inv}}$에서 역변환 가이던스를 적용하려면 역변환 경로에서 같은 인덱스 $t-1$의 상태를 꺼낼 수 있어야 한다.

부록 B의 재구성 가이던스(reconstruction guidance)는 같은 마스크로 깨끗한 잠재 상태 추정치를 보정한다. $t<T_{\mathrm{rec}}$일 때 $\tilde z_0$를 원본 잠재 상태 $z_0$ 쪽으로 당긴 다음 $\tilde z_{t-1}$를 계산한다. Algorithm 2에서 두 가이던스를 함께 쓰면 깨끗한 상태의 보정, DDIM 스텝, 역변환 상태에 대한 보정 순으로 진행한다.

## ProxMasaCtrl에서 빈 프롬프트가 남는 분기

Prompt-to-Prompt의 교차 어텐션 제어는 주로 질감과 외관을 바꾸는 데 쓰인다. [MasaCtrl](/posts/masactrl/)은 상호 셀프 어텐션으로 원본 이미지의 특징을 조회하면서 자세나 배치를 바꾼다. 논문의 그림 4에서 어텐션 제어 없이 원본 프롬프트를 네거티브 프롬프트로 쓰자 원본과 무관한 점프하는 사람이 생성됐다. 같은 설정에 MasaCtrl을 붙이자 사람의 점프 동작에 원본의 고양이 특징이 섞인 결과가 나왔다.

ProxMasaCtrl은 복원 분기의 두 조건 자리에 원본 임베딩을 두고, 합성 분기의 CFG 기준에는 빈 프롬프트 임베딩을 유지한다. $\hat\epsilon_{\mathrm{src}}$는 복원 분기의 원본 조건 예측이다. $\tilde\epsilon_{\mathrm{null}}$과 $\tilde\epsilon_{\mathrm{tar}}$는 각각 합성 분기의 빈 프롬프트 예측과 목표 조건 예측이다. 식 (11)에서 근접 연산자 $\operatorname{prox}_{\lambda}$는 합성 분기 안에서 구한 두 예측의 차이에 적용된다.

$$
\begin{aligned}
\hat\epsilon
&= \hat\epsilon_{\mathrm{src}}
+ 1\cdot(\hat\epsilon_{\mathrm{src}}-\hat\epsilon_{\mathrm{src}}),\\
\tilde\epsilon
&= \tilde\epsilon_{\mathrm{null}}
+ w\operatorname{prox}_{\lambda}
  (\tilde\epsilon_{\mathrm{tar}}-\tilde\epsilon_{\mathrm{null}}).
\end{aligned}
\tag{11}
$$

합성 분기의 조건부와 무조건부 순전파는 모두 복원 분기의 원본 조건 특징을 조회한다. 원래 MasaCtrl에서 합성 분기의 무조건부 순전파는 복원 분기의 무조건부 특징을 조회한다. 절댓값 차이의 100% 분위수를 실제 절단값으로 설정하면 편집 항은 0이 되고, 합성 분기의 잡음 예측은 $\tilde\epsilon_{\mathrm{null}}$이 된다. 저자들은 원본 조건 특징을 조회하는 이 예측을 $\hat\epsilon_{\mathrm{src}}$에 가까운 값으로 설명한다. 이 구성에서 임계값은 합성 결과를 원본 재구성에 얼마나 가깝게 유지할지 조절한다.

## 거울 속 샤워기와 자세를 바꾼 뒤의 배경

그림 5의 2–4열은 NTI, NPI, ProxNPI 순서로 원본을 재구성한 결과이고, 5–7열은 같은 순서의 목표 프롬프트 편집 결과다. NPI 편집에서는 거울에 비친 샤워기 헤드가 사라졌고, 차량 지붕에 꽃을 넣는 예시에서는 NTI와 NPI 모두 배경 나뭇잎까지 꽃으로 바꿨다. 두 방법 모두 재구성이 불완전했던 그림 5(c)에서는 역변환 가이던스를 적용한 ProxNPI가 누락된 세부를 복원했다. 저자들은 DDIM 재구성에 오차가 있었던 그림 5(c–e)와 그림 6의 (c), (e), (f), (g)에 역변환 가이던스를 사용했다.

![NTI, NPI, ProxNPI의 원본 재구성과 목표 프롬프트 편집 사례](/assets/img/posts/improving-tuning-free-real-image-editing-with-pr/figure5.jpg){: w="800" }
_그림 5. 빨간 원과 사각형은 재구성 오차 또는 편집 과정의 의도치 않은 변화를 표시한다._

그림 1의 고양이 편집 예시에서 저자가 표시한 역변환 시간은 NTI 130초, NPI와 ProxNPI 각각 5초다. 이 수치는 해당 예시의 역변환 구간에 해당한다. ProxNPI는 NPI처럼 원본 프롬프트 임베딩을 사용해 이미지별 임베딩 최적화를 생략하고, 샘플링 중 분위수 계산과 성분별 연산을 더한다.

자세와 배치 편집에서 기본 MasaCtrl은 일부 예시의 피사체나 배경에 색조 변화를 일으켰다. 그림 7의 ProxMasaCtrl 결과에서는 앵무새 아래의 그릇과 화면 가장자리의 인물, 점프하는 말의 고삐처럼 편집 후에도 남겨야 할 세부가 더 잘 보존됐다.

![앵무새, 말, 케이크 등에서 MasaCtrl과 ProxMasaCtrl을 비교한 결과](/assets/img/posts/improving-tuning-free-real-image-editing-with-pr/figure7.jpg){: w="800" }
_그림 7. 각 사례는 입력 이미지, MasaCtrl, ProxMasaCtrl 순서다._

그림 8의 케이크 예시에서 NPI와 결합한 Prompt-to-Prompt는 원형 케이크의 교차 어텐션 맵 안에 사각형을 만들면서 단면처럼 보이는 새 질감을 더했다. ProxMasaCtrl은 원래 경계 밖까지 형태를 바꾸면서 기존 표면 질감을 유지했다. 그림 9에서는 ProxNPI와 ProxMasaCtrl을 두 순서로 이어 적용해 앵무새의 종류와 자세를 바꿨다. 저자들은 이 순차 적용을 예비 사례로 제시하고, 두 어텐션 제어를 더 효과적으로 결합하는 방법을 후속 과제로 남겼다.

## 분위수와 보정 구간이 바꾸는 편집 강도

고양이에 로봇 속성을 넣는 그림 10에서는 잡음 차이 절댓값의 60%, 70%, 80%, 90%, 95% 분위수를 비교했다. $w=7.5$에서 소프트 임계값을 쓰면 하드 임계값과 같은 분위수에서도 편집 변화가 덜 두드러졌다. 소프트 임계값에서 $w=15$로 높인 예시에서는 목표 속성이 강해지면서 대비와 색조도 달라졌다. 저자들은 하드 임계값과 0.7 분위수에서 대체로 양호한 결과를 얻었다고 보고한다.

![하드 및 소프트 임계값에서 분위수와 CFG 배율을 바꾼 편집 결과](/assets/img/posts/improving-tuning-free-real-image-editing-with-pr/figure10.jpg){: w="800" }
_그림 10. 1행은 하드 임계값과 $w=7.5$, 2행은 소프트 임계값과 $w=7.5$, 3행은 소프트 임계값과 $w=15$를 사용했다._

그림 11은 하드 임계값을 70% 분위수에 고정하고 역변환 가이던스의 보정량과 적용 구간을 바꾼 비교다. 행의 적용 기준 $T_{\mathrm{inv}}$는 위에서부터 400, 600, 1000이고, 열의 보정량 $\eta$는 왼쪽부터 0.1, 0.2, 0.5, 1이다. 두 값이 작을 때는 젓가락의 재구성이 불완전하고 그릇 무늬가 빠졌다. 저자들은 $T_{\mathrm{inv}}\geq600$, $\eta\geq0.2$에서 대체로 만족스러운 결과를 얻었다고 보고한다.

부록 B의 그림 13은 같은 분위수와 하드 임계값에서 재구성 가이던스의 적용 구간 $t<400$과 $t<600$, 보정량 $0.01$에서 $1$까지를 비교한다. 적용 구간을 늘리면 젓가락 재구성이 개선됐고, 큰 $\eta$에서는 대비가 과하게 커지는 사례가 나타났다. 저자들은 재구성 가이던스의 경험적 설정으로 $T_{\mathrm{rec}}=400$, $\eta=0.1$을 제시하며 역변환 가이던스를 선호한다고 밝혔다.

그림 12는 복원 분기의 원본 임베딩을 고정한 채 합성 분기의 CFG 기준 임베딩과 특징 조회 범위를 바꾼다. 기준 임베딩의 보간 계수 $\alpha$가 0이면 원본 임베딩, 1이면 빈 프롬프트 임베딩이며 0.5도 비교했다. 특징 조회는 복원 분기의 특징을 쓰는 `source`, 두 분기의 특징을 함께 쓰는 `joint`, 특징을 주입하지 않는 `none`으로 나뉜다. 저자들은 $\alpha=1$에서 조건부와 무조건부 모두 `source`를 쓰는 기본 구성이 대체로 양호했고, 무조건부 조회를 `joint`나 `none`으로 바꿨을 때 개선되는 사례도 있었다고 보고한다.

논문은 이런 하이퍼파라미터 민감성을 적용상의 한계로 꼽고, 입력에 맞춰 설정을 고르는 휴리스틱이나 자동 선택 방법을 후속 과제로 제시한다.
