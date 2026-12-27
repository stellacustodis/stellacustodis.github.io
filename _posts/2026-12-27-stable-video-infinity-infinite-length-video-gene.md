---
title: "Stable Video Infinity: Infinite-Length Video Generation with Error Recycling"
seo_title: "Stable Video Infinity 논문 리뷰: 끝없이 이어지는 영상 생성"
date: 2026-12-27 10:00:00 +0900
permalink: /posts/stable-video-infinity-infinite-length-video-gene/
categories:
  - AI
  - Paper Review
tags: [paper-review, video-generation, diffusion-transformer, flow-matching, lora]
description: "비디오 DiT가 스스로 낸 예측 오차를 모아 학습 입력에 다시 주입하고, 깨끗한 영상을 향하는 속도를 예측하게 하는 Stable Video Infinity의 수식, 오차 메모리, 실험 결과를 정리한다."
related: [self-forcing-bridging-the-train-test-gap-in-auto, from-slow-bidirectional-to-fast-autoregressive-v, diffusion-forcing-next-token-prediction-meets-fu, survey-on-long-video-generation-challenges-metho]
paper:
  authors: "Wuyang Li, Wentao Pan, Po-Chien Luan, Yang Gao, Alexandre Alahi"
  venue: "ICLR 2026"
  presentation: "Oral"
  institutions: ["EPFL"]
  url: "https://stable-video-infinity.github.io/homepage/"
  arxiv: "https://arxiv.org/abs/2510.09212"
---

Stable Video Infinity(SVI)는 짧은 클립을 이어 붙여 긴 영상을 만들 때 쌓이는 오차를 다룬다. 비디오 확산 트랜스포머(Diffusion Transformer, DiT)가 스스로 낸 예측 오차를 모아 학습 입력에 다시 넣고, 그 상태에서도 깨끗한 영상을 향하는 속도를 예측하게 한다. 학습 대상은 Wan2.1-I2V-14B-480P에 붙인 LoRA뿐이며 추론 비용은 늘지 않는다. 논문은 이 방식을 50초와 250초 일반 영상, 300초 발화 영상, 50초 춤 영상에서 평가한다.

## 깨끗한 과거를 가정한 학습, 자기 출력을 조건으로 받는 추론

비디오 DiT가 한 번에 만드는 길이는 보통 5초다. 더 긴 영상은 앞 클립의 마지막 프레임을 다음 클립의 조건으로 넘겨 만드는데, 이때 예측 오차가 누적되어 화질, 움직임, 의미 제어가 함께 나빠진다. 이 현상을 드리프트(drifting)라고 부른다.

논문은 기존 대응을 세 갈래로 나눈다. 노이즈 스케줄을 바꿔 과거 프레임 의존도를 낮추는 방법, 오차가 없는 참조 이미지를 앵커로 쓰는 방법, 그리고 마스킹된 노이즈 가이던스나 안티 드리프트 샘플링처럼 샘플링을 개선하는 방법이다. 저자들은 이들이 오차를 완화할 뿐 교정하지 않으며, 대부분 단일 프롬프트로 원래 클립을 연장하는 데 머문다고 본다.

출발점은 드리프트가 만드는 블러와 색 변화가 이미지 복원에서 다루는 열화와 닮았다는 관찰이다. DiT는 복원 과제에서도 좋은 성능을 내는데, 훨씬 큰 14B급 비디오 DiT가 왜 자기 오차에는 급격히 무너지는가? 논문은 원인을 학습과 테스트의 가정 차이에서 찾는다. 복원 모델은 학습과 테스트 모두 열화된 입력을 받지만, 생성 모델은 깨끗한 입력으로만 학습한다.

이 가정은 플로우 매칭(flow matching) 목적함수에 그대로 들어 있다. $X_{\mathrm{vid}}$는 영상 latent, $X_{\mathrm{noi}}\sim\mathcal N(0,I)$는 노이즈, $X_{\mathrm{img}}$는 참조 이미지 latent, $C$는 선택적인 멀티모달 조건이다. 식 번호는 원문을 따른다.

$$
\mathcal{L}=\mathbb{E}_{X_{\mathrm{noi}},X_{\mathrm{vid}},X_{\mathrm{img}},C,t}\left\lVert u(X_t,X_{\mathrm{img}},C,t;\theta)-V_t\right\rVert^2
\tag{1}
$$

중간 상태는 $X_t=t\,X_{\mathrm{vid}}+(1-t)\,X_{\mathrm{noi}}$이고 정답 속도는 $V_t=X_{\mathrm{vid}}-X_{\mathrm{noi}}$다. $t=0$이 노이즈, $t=1$이 영상이다. 학습 중의 $X_t$는 항상 깨끗한 두 끝점을 잇는 직선 위에 있고, $X_{\mathrm{img}}$도 실제 이미지에서 나온다. 추론은 이 속도를 이산 격자에서 적분한다.

$$
X_{t_{k+1}}=X_{t_k}+(t_{k+1}-t_k)\cdot u(X_{t_k},X_{\mathrm{img}},t_k;\theta)
\tag{2}
$$

여기서 두 종류의 오차가 생긴다.

- **단일 클립 예측 오차(single-clip predictive error)**: 식 (2)의 $X_{t_k}$는 이전 스텝의 예측으로 만들어진다. 속도 회귀에 남은 작은 차이가 ODE 궤적을 따라 적분되어 끝점 $\hat X_{\mathrm{vid}}$를 옮긴다. 짧은 영상에서는 거의 눈에 띄지 않는다.
- **클립 간 조건 오차(cross-clip conditional error)**: 다음 클립은 깨끗한 $X_{\mathrm{img}}$ 대신 앞 클립에서 나온 $\tilde X_{\mathrm{img}}$를 조건으로 받는다. 학습 분포 밖의 입력이므로 예측이 더 크게 치우친다.

예측 오차는 다음 클립의 조건을 오염시키고, 오염된 조건은 다시 예측 오차를 키운다. 이 되먹임이 급격한 붕괴로 이어진다는 것이 논문의 진단이다.

![생성 DiT, 복원 DiT, SVI의 학습·테스트 가정 비교](/assets/img/posts/stable-video-infinity-infinite-length-video-gene/figure1.jpg){: w="800" }
_그림 1. 생성 DiT, 복원 DiT, SVI의 구조와 학습·테스트 가정, 결과를 비교한 그림(원문 Figure 1). 복원 모델처럼 오차가 섞인 입력을 학습에 포함한다는 발상을 보여준다. (b)의 오른쪽 상자는 원문에 Train으로 표기되어 있지만 본문 설명으로는 테스트 입력에 해당한다._

## 입력에는 오차를 섞고 목표는 깨끗한 latent에 두는 ERFT

오차 재활용 미세조정(Error-Recycling Fine-Tuning, ERFT)은 식 (1)의 입력 쪽 가정을 깬다. 모자($\hat{\cdot}$)는 모델 예측, 물결($\tilde{\cdot}$)은 오차가 주입된 값, 기호가 없으면 깨끗한 값이다. 영상과 참조 이미지 latent, 노이즈는 모두 $\mathbb R^{C\times T\times H\times W}$에 있다.

$$
\tilde X_{\mathrm{vid}}=X_{\mathrm{vid}}+\mathbb I_{\mathrm{vid}}E_{\mathrm{vid}},\quad
\tilde X_{\mathrm{noi}}=X_{\mathrm{noi}}+\mathbb I_{\mathrm{noi}}E_{\mathrm{noi}},\quad
\tilde X_{\mathrm{img}}=X_{\mathrm{img}}+\mathbb I_{\mathrm{img}}E_{\mathrm{img}}
\tag{3}
$$

$\mathbb I_\ast$는 확률 $p_\ast$로 1이 되는 스위치다. 세 오차 모두 모델이 과거에 낸 오차를 저장한 메모리에서 뽑는다. 이와 별도로 $p=0.5$의 확률로 오차가 전혀 없는 입력을 쓴다. 원래의 생성 능력을 보존하기 위한 장치다.

주입된 오차가 중간 상태에 어떻게 들어가는지는 식 (3)을 $\tilde X_t=t\tilde X_{\mathrm{vid}}+(1-t)\tilde X_{\mathrm{noi}}$에 대입하면 드러난다.

$$
\tilde X_t=X_t+t\,\mathbb I_{\mathrm{vid}}E_{\mathrm{vid}}+(1-t)\,\mathbb I_{\mathrm{noi}}E_{\mathrm{noi}}
$$

영상 오차는 $t$가 1에 가까울수록, 노이즈 오차는 0에 가까울수록 크게 반영된다. $E_{\mathrm{img}}$는 이 식에 없다. DiT에는 $\tilde X_t$와 $\tilde X_{\mathrm{img}}$를 이어 붙여 넣으므로 이미지 오차는 조건 쪽으로만 들어간다. 이미지 오차만 주입하면 $\tilde X_t$와 목표 속도는 그대로이고 조건만 나빠져, 클립 간 조건 오차를 가장 직접적으로 흉내 내는 경우가 된다.

목적함수는 식 (1)의 회귀 형태를 유지한다.

$$
\mathcal L_{\mathrm{SVI}}=\mathbb E_{\tilde X_{\mathrm{vid}},\tilde X_{\mathrm{noi}},\tilde X_{\mathrm{img}},C,t}\left\lVert u(\tilde X_t,\tilde X_{\mathrm{img}},C,t;\theta)-V_t^{\mathrm{rcy}}\right\rVert^2,\qquad V_t^{\mathrm{rcy}}=X_{\mathrm{vid}}-\tilde X_{\mathrm{noi}}
\tag{6}
$$

목표 속도 $V_t^{\mathrm{rcy}}$의 두 항은 처리가 다르다. 시작점에는 오차가 든 $\tilde X_{\mathrm{noi}}$를 쓰고, 끝점에는 깨끗한 $X_{\mathrm{vid}}$를 쓴다. 끝점까지 $\tilde X_{\mathrm{vid}}$로 바꾸면 모델은 열화된 영상을 재현하도록 학습된다. 끝점을 깨끗하게 고정해야 오염된 상태에서 깨끗한 쪽으로 방향을 트는 회귀 문제가 된다.

![오차 주입, 양방향 오차 계산, 메모리 저장으로 이어지는 SVI의 순환 구조](/assets/img/posts/stable-video-infinity-infinite-length-video-gene/figure3.jpg){: w="700" }
_그림 2. ERFT의 순환 구조(원문 Figure 3). (a) 저장된 오차를 깨끗한 latent에 주입하고, (b) 한 스텝 적분으로 오차를 계산한 뒤, (c) timestep별 메모리에 저장해 다음 입력에 다시 쓴다._

## ODE를 끝까지 풀지 않고 양방향 한 스텝으로 얻는 오차

모델의 오차를 정확히 얻으려면 매 학습 스텝마다 ODE를 끝까지 풀어야 한다. 논문은 이 비용을 피하려고 현재 예측 속도 $\hat V_t$로 양 끝점을 한 번에 근사한다. 아래에서 $X_{\mathrm{noi}}^{\mathrm{img}}$는 노이즈와 참조 이미지를 함께 묶은 궤적의 시작점이다. 상수 속도로 $t$에서 1까지, 그리고 $t$에서 0까지 적분하는 계산을 풀어쓰면 다음과 같다.

$$
\hat X_{\mathrm{vid}}=\tilde X_t+(1-t)\hat V_t,\qquad
\hat X_{\mathrm{noi}}^{\mathrm{img}}=\tilde X_t-t\,\hat V_t
$$

오차는 이 근사와 $V_t^{\mathrm{rcy}}$를 같은 방식으로 적분한 기준점 사이의 잔차다.

$$
E_{\mathrm{vid}}=\hat X_{\mathrm{vid}}-X_{\mathrm{vid}}^{\mathrm{rcy}},\qquad
E_{\mathrm{noi}}=\hat X_{\mathrm{noi}}^{\mathrm{img}}-X_{\mathrm{noi}}^{\mathrm{rcy}},\qquad
E_{\mathrm{img}}=\operatorname{Unif}_T(E_{\mathrm{vid}})
\tag{4}
$$

$\operatorname{Unif}_T$는 latent의 시간축에서 균등하게 뽑는 연산이다. 다음 클립의 조건은 생성된 영상의 일부 프레임이므로, 이미지 오차도 영상 오차의 시간축에서 가져온다. 기준점은 어디에 오차를 주입했는지에 따라 달라진다.

| 주입 상황 | 흉내 내는 오차 | $X_{\mathrm{vid}}^{\mathrm{rcy}}$ | $X_{\mathrm{noi}}^{\mathrm{rcy}}$ |
|---|---|---|---|
| (a) 주입 없음 | 첫 클립의 예측 오차 | $X_{\mathrm{vid}}$ | $X_{\mathrm{noi}}^{\mathrm{img}}$ |
| (b) 시작점에 주입 | 클립 간 조건 오차 | $X_{\mathrm{vid}}$ | $\tilde X_{\mathrm{noi}}^{\mathrm{img}}$ |
| (c) 끝점에 주입 | 누적된 두 오차 | $X_{\mathrm{vid}}$ | $V_t^{\mathrm{rcy}}$의 역방향 적분값 |

![세 가지 주입 상황에서 영상 오차와 노이즈 오차를 계산하는 방법](/assets/img/posts/stable-video-infinity-infinite-length-video-gene/figure4.png){: w="800" }
_그림 3. 주입 상황별 오차 계산(원문 Figure 4). 위쪽은 순방향 적분으로 얻는 영상 오차, 아래쪽은 역방향 적분으로 얻는 노이즈 오차다._

(a)와 (b)에서는 두 오차가 하나의 속도 잔차 $\Delta_t=\hat V_t-V_t^{\mathrm{rcy}}$에서 나온다. 식 (4)에 한 스텝 적분을 대입하면 $\tilde X_t$가 소거되기 때문이다.

$$
E_{\mathrm{vid}}=(1-t)\,\Delta_t,\qquad E_{\mathrm{noi}}=-t\,\Delta_t
$$

같은 크기의 속도 잔차라도 $t$에 따라 오차의 크기가 달라진다. 오차를 timestep별로 나눠 저장하는 뒤의 설계와 맞는 성질이다.

이 관계에서 재구현 때 주의할 조건도 하나 나온다. 같은 $t$, 같은 샘플에서 나온 두 오차를 짝지어 함께 주입하면 $t(1-t)\Delta_t-(1-t)t\Delta_t=0$이 되어 $\tilde X_t$에서 상쇄된다. 논문은 두 오차를 각자의 뱅크에서 균등하게 뽑는다고 설명하지만, 두 표집이 서로 독립인지는 따로 밝히지 않는다. 뒤의 의사코드는 두 뱅크에서 따로 뽑는 것으로 해석해 이런 짝이 강제되지 않게 했다.

(c)는 구현 전에 확인할 부분이 있다. 식 (6)의 목표를 상수 속도로 두고 $\tilde X_t$에서 $t=1$까지 적분하면 도착점은 다음과 같다.

$$
\tilde X_t+(1-t)(X_{\mathrm{vid}}-\tilde X_{\mathrm{noi}})=X_{\mathrm{vid}}+t\,\mathbb I_{\mathrm{vid}}E_{\mathrm{vid}}
$$

끝점에 오차를 주입한 경우 도착점이 $X_{\mathrm{vid}}$에서 $t\,E_{\mathrm{vid}}$만큼 벗어난다. 정확히 $X_{\mathrm{vid}}$에 닿는 상수 속도는 아래처럼 보정항을 하나 더 갖는다.

$$
\frac{X_{\mathrm{vid}}-\tilde X_t}{1-t}=X_{\mathrm{vid}}-\tilde X_{\mathrm{noi}}-\frac{t}{1-t}\,\mathbb I_{\mathrm{vid}}E_{\mathrm{vid}}
$$

이 전개에 따르면 식 (6)의 목표는 오차가 더 자라는 것을 막지만, 이미 $\tilde X_t$에 섞인 $t\,E_{\mathrm{vid}}$를 없애는 항은 갖지 않는다. 보정항의 계수 $t/(1-t)$가 $t\to1$에서 발산하므로 식 (6)의 형태가 수치적으로 다루기 쉽다고 해석할 수 있으나, 논문이 제시한 이유는 아니다.

> (c)에서 $E_{\mathrm{vid}}=\hat X_{\mathrm{vid}}-X_{\mathrm{vid}}$로 잔차를 구하면, 모델이 식 (6)의 목표를 정확히 맞혀도 주입한 오차의 $t$배가 잔차로 남는다. 재구현할 때는 (c)의 기준점을 $X_{\mathrm{vid}}$로 둘지, 식 (6)의 속도를 적분한 값으로 둘지 먼저 정해야 한다.
{: .prompt-warning }

## timestep별 오차 뱅크, 그리고 timestep을 무시하는 이미지 오차

계산한 $E_{\mathrm{vid}}$와 $E_{\mathrm{noi}}$는 각각 메모리 뱅크 $\mathcal B_{\mathrm{vid}}$와 $\mathcal B_{\mathrm{noi}}$에 저장된다. 학습 timestep은 보통 1000개이고 추론 timestep은 50개이므로, 학습에서 뽑은 $t$를 가장 가까운 추론 격자 $t_n$에 대응시켜 그 칸에 넣는다. 추론에서 실제로 지나갈 시점의 오차를 모으려는 정렬이다.

칸마다 최대 $Z=500$개를 저장하고, 가득 차면 새 오차와 L2 거리가 가장 가까운 기존 오차를 교체한다. 비슷한 것을 버려 다양성을 유지하는 규칙이다. GPU당 샘플이 적어 뱅크가 천천히 차는 문제는 초기 20회 반복 동안 여러 머신의 오차를 모아 완화한다.

뽑는 방식은 입력 항마다 다르다.

$$
E_{\mathrm{vid}}=\operatorname{Unif}(\mathcal B_{\mathrm{vid},n}),\qquad
E_{\mathrm{noi}}=\operatorname{Unif}(\mathcal B_{\mathrm{noi},n}),\qquad
E_{\mathrm{img}}=\operatorname{Unif}_T(\mathcal B_{\mathrm{vid}})
\tag{5}
$$

| 오차 | 뽑는 범위 | 근거 | 주입 확률 |
|---|---|---|---:|
| $E_{\mathrm{vid}}$ | 현재 $t_n$ 칸의 영상 뱅크 | 스텝별 오차는 현재 timestep에 주로 좌우된다 | 0.9 |
| $E_{\mathrm{noi}}$ | 현재 $t_n$ 칸의 노이즈 뱅크 | 노이즈(시작)와 영상(끝)의 쌍대성 | 0.01 |
| $E_{\mathrm{img}}$ | 영상 뱅크의 모든 timestep과 시간축 | 참조 프레임은 전체 궤적을 적분한 결과다 | 0.9 |

참조 이미지는 앞 클립의 샘플링이 모두 끝난 뒤에 나온다. 특정 시점의 오차만 담고 있지 않으므로 현재 $t_n$과 무관하게 뽑는다. 노이즈 오차는 영상 오차와 짝을 이루는 항으로, 논문은 각주에서 둘을 양방향으로 쓰는 이유를 이론적 완결성이라고 적는다.

뱅크가 채워진 뒤의 학습 한 스텝을 의사코드로 옮기면 다음과 같다.

```python
# X_vid, X_img: C x T x H x W / t=0은 노이즈, t=1은 영상
def erft_step(X_vid, X_img, C):
    X_noi = normal_like(X_vid)
    t = sample(T_train)                 # 1000개 학습 timestep
    n = nearest_index(t, T_test)        # 50개 추론 격자

    Xv, Xn, Xi = X_vid, X_noi, X_img    # 확률 0.5로 이 깨끗한 입력을 그대로 쓴다
    if rand() >= 0.5:                   # 나머지 절반에서만 오차 주입을 시도한다
        if rand() < 0.9:
            Xv = X_vid + uniform(B_vid[n])
        if rand() < 0.01:
            Xn = X_noi + uniform(B_noi[n])
        if rand() < 0.9:
            Xi = X_img + uniform_over_steps_and_frames(B_vid)

    X_t = t * Xv + (1 - t) * Xn
    V_hat = u(X_t, Xi, C, t)
    V_rcy = X_vid - Xn                  # 끝점은 Xv가 아니라 X_vid
    loss = squared_error(V_hat, V_rcy)  # 식 (6)

    # 식 (4): 같은 순전파의 V_hat을 재사용하고, (c)도 영상 기준점을 X_vid로 둔다
    E_vid = (X_t + (1 - t) * V_hat) - X_vid
    E_noi = (X_t - t * V_hat) - (X_t - t * V_rcy)
    update(B_vid[n], E_vid, Z=500)      # 가득 차면 L2 최근접 항목 교체
    update(B_noi[n], E_noi, Z=500)
    return loss
```

코드로 옮길 때 확인할 지점은 세 곳이다.

- **목표 속도의 끝점**: `V_rcy`에 주입된 `Xv`를 쓰면 열화를 재현하는 학습이 된다.
- **확률의 중첩**: $p_{\mathrm{vid}}$와 $p_{\mathrm{img}}$가 0.9이므로 이 확률만으로는 완전히 깨끗한 입력이 드물다. 위 코드는 $p=0.5$를 바깥쪽의 별도 분기로 해석했다.
- **이미지 오차를 더하는 위치**: $X_{\mathrm{img}}$는 패딩을 포함해 $T$축을 갖는다. 시간축에서 뽑은 오차를 조건 프레임에만 더할지 패딩까지 펼칠지는 식 (3)과 (5)만으로 정해지지 않는다.

오차 계산은 학습 순전파에서 나온 속도를 재사용하므로 추가 부담은 주로 저장 쪽에 있다. 격자가 50칸이고 칸당 상한이 500개이면 뱅크 하나에 최대 25,000개의 latent 크기 오차가 쌓인다. 교체할 때마다 칸 안의 항목들과 거리를 비교하는 비용도 든다.

## 앵커와 조건 주입이 서로 다른 Shot, Film, Talk, Dance

SVI는 하나의 모델이 아니라 용도별로 나뉜 네 변형이다. 오차 재활용 미세조정을 쓴다는 점은 같지만 앵커와 조건을 넣는 방식, 학습 데이터가 다르고, SVI-Dance는 출발점이 되는 LoRA도 다르다. 추가 조건 가운데 공간 정보를 가진 시각 조건은 토큰화된 입력에 원소별로 더하고, 텍스트나 오디오 같은 임베딩 조건은 교차 어텐션(cross-attention)으로 넣는다.

| 변형 | 용도 | 조건 구성 | 학습 데이터 |
|---|---|---|---|
| SVI-Shot | 한 장면의 긴 영상 | 학습에서는 임의의 이미지를, 추론에서는 참조 이미지를 패딩 앵커로 사용 | MixKit 6K개 영상 |
| SVI-Film | 프롬프트 스트림에 따른 장면 전환 | 모션 프레임 5장, 패딩은 0 | MixKit 6K개 영상 |
| SVI-Talk | 오디오 기반 발화 | SVI-Shot에 MultiTalk의 오디오-이미지 교차 어텐션 추가 | Hallo 3의 5,000개 클립 |
| SVI-Dance | 스켈레톤 기반 춤 | 스켈레톤을 인코딩해 입력 토큰에 주입 | TikTok, UniAnimate-DiT에서 사전학습된 LoRA로 시작 |

Shot과 Film의 차이는 앵커다. Shot은 추론에서 참조 이미지를 앵커로 넣어 인물의 정체성을 붙잡는다. Film은 패딩을 0으로 두고 직전 클립의 마지막 프레임들로 움직임의 연속성만 잇는다. 고정된 앵커가 없으므로 장면이 바뀔 여지가 있는 구성이다.

학습 해상도는 480×832, 샘플당 81프레임이다. LoRA는 랭크 128로 `q, k, v, o, ffn.0, ffn.2`에 붙고, 학습률은 2.0e-05, 최대 에폭은 10이다. 모션 프레임을 쓸 확률은 0.95다. LoRA만 학습하므로 사용자가 자신의 모델에 SVI를 붙이기 쉽다는 점을 논문은 장점으로 든다.

## 250초로 늘려도 유지된 SVI-Shot, 장면이 바뀌면 달라지는 수치

일반 영상 평가는 VBench++의 여섯 지표를 쓴다. 샘플은 50초 설정이 152개, 250초 설정이 14개다. 테스트 데이터의 3분의 2는 키워드로 웹 이미지를 모아 프롬프트를 붙이는 자동 엔진으로 만들었고, 나머지 3분의 1은 실제 사용자에게서 나온 자료다. 아래는 하나의 프롬프트로 한 장면을 유지하는 설정이며, 각 칸은 `50초 → 250초` 값(%)이다.

| 모델 | Subject Consistency | Background Consistency | Aesthetic Quality | Imaging Quality | Dynamic Degree | Motion Smoothness |
|---|---:|---:|---:|---:|---:|---:|
| Wan 2.1 | 87.03 → 80.00 | 92.45 → 87.27 | 56.40 → 56.19 | 65.70 → 65.37 | 12.68 → 14.29 | 98.51 → 98.74 |
| StreamingT2V | 84.79 → 66.32 | 89.27 → 77.62 | 56.81 → 40.49 | 66.41 → 55.18 | 57.04 → 85.71 | 99.00 → 95.60 |
| HistoryGuidance | 83.77 → 64.84 | 90.90 → 80.51 | 40.42 → 29.84 | 55.48 → 50.41 | 4.93 → 7.14 | 99.38 → 99.42 |
| FramePack | 93.08 → 79.37 | 94.72 → 86.64 | 63.57 → 55.66 | 66.72 → 57.61 | 7.75 → 0.00 | 99.57 → 99.63 |
| SVI-Shot | 98.13 → 97.50 | 98.19 → 97.89 | 63.84 → 65.75 | 71.88 → 71.54 | 17.61 → 21.43 | 98.93 → 98.81 |

핵심은 길이에 따른 Subject Consistency의 변화다. FramePack은 93.08%에서 79.37%로 13.71%p, Wan 2.1은 87.03%에서 80.00%로 7.03%p 낮아졌고, SVI-Shot은 98.13%에서 97.50%로 0.63%p 낮아졌다. 두 설정의 샘플 수가 다르므로 이 차이에는 길이 외에 표본 구성의 영향도 섞일 수 있다. Dynamic Degree는 250초에서 StreamingT2V가 85.71%로 가장 크지만, 논문은 이 설정에서 비정상적으로 큰 값은 통제되지 않은 움직임 열화를 뜻한다고 설명한다.

![영상 길이에 따른 일관성과 품질 변화 비교](/assets/img/posts/stable-video-infinity-infinite-length-video-gene/figure5.png){: w="800" }
_그림 4. 영상 길이에 따른 안정성 비교(원문 Figure 5). 800프레임에서 4000프레임까지 늘리는 동안 SVI-Shot의 네 지표는 거의 유지되고, 비교 방법의 지표는 대체로 낮아진다._

그림 4에서 SVI-Shot의 Subject Consistency는 800프레임과 4000프레임에서 모두 95.0%이고, FramePack은 85.2%에서 74.5%로 낮아진다. SVI-Shot의 값이 위 표의 98.13%, 97.50%와 다르므로, 표와 그림의 절대값을 섞지 않고 길이에 따른 추세만 읽어야 한다.

프롬프트 스트림으로 이야기를 진행하는 설정에서는 양상이 달라진다. `Multiple`은 여러 장면을 생성한 모델, `Single`은 한 장면에 머문 모델이다.

| 모델 | 생성 장면 | Subject Consistency | Background Consistency | Aesthetic Quality | Imaging Quality | Dynamic Degree | Motion Smoothness |
|---|---|---:|---:|---:|---:|---:|---:|
| Wan 2.1 | Multiple | 81.44 → 67.85 | 89.81 → 83.45 | 51.33 → 46.68 | 53.09 → 43.36 | 61.97 → 57.14 | 98.57 → 98.56 |
| SVI-Film | Multiple | 84.27 → 70.90 | 90.68 → 84.30 | 57.02 → 55.09 | 62.44 → 57.73 | 57.04 → 64.29 | 99.12 → 98.89 |
| StreamingT2V | Single | 81.01 → 68.65 | 88.47 → 82.00 | 52.20 → 44.69 | 58.05 → 55.20 | 61.97 → 78.57 | 98.96 → 96.95 |
| HistoryGuidance | Single | 84.12 → 62.58 | 91.21 → 81.97 | 38.40 → 28.66 | 52.31 → 47.68 | 7.75 → 7.14 | 99.39 → 99.36 |
| FramePack | Single | 85.62 → 70.95 | 91.22 → 83.46 | 59.41 → 52.39 | 59.44 → 53.72 | 9.15 → 0.00 | 99.49 → 99.48 |
| SVI-Shot | Single | 93.52 → 91.96 | 95.86 → 95.04 | 58.07 → 63.31 | 62.81 → 65.25 | 55.63 → 64.29 | 98.42 → 97.97 |

장면을 실제로 바꾸는 SVI-Film의 비교 대상은 같은 `Multiple`인 Wan 2.1이다. 250초에서 Imaging Quality는 Wan 2.1의 43.36%보다 높은 57.73%지만, Subject Consistency는 67.85%와 70.90%로 차이가 작다. SVI-Film의 Subject Consistency도 50초의 84.27%에서 250초의 70.90%로 낮아진다. 이 하락에서 누적된 오차의 몫과 프롬프트 스트림이 의도한 장면 변화의 몫이 각각 얼마인지는 표의 지표만으로 구분하기 어렵다.

SVI-Shot의 높은 일관성은 한 장면에 머문 결과이므로 장면 전환 능력의 근거가 아니다. 여섯 지표에는 프롬프트 일치도가 없어서, 전환이 줄거리를 따랐는지는 정성 비교에 기대게 된다. 50초 설정의 Aesthetic Quality에서는 FramePack이 59.41%로 SVI-Shot의 58.07%보다 높다.

![장면 전환, 단일 프롬프트, 발화·춤 영상의 정성 비교](/assets/img/posts/stable-video-infinity-infinite-length-video-gene/figure7.jpg){: w="700" }
_그림 5. 세 설정의 정성 비교(원문 Figure 7). 여섯 지표가 직접 재지 않는 장면 전환과 프롬프트 반영을 확인하는 자료다._

조건부 생성은 10개 샘플로 평가한다. 300초 발화에서 SVI-Talk는 MultiTalk 대비 Sync-C 6.12 대 1.26(높을수록 좋음), Sync-D 8.74 대 9.57, FVD 390 대 520(둘 다 낮을수록 좋음)을 기록했다. 50초 춤에서 SVI-Dance는 UniAnimate-DiT 대비 PSNR 20.01 대 18.97, SSIM 0.71 대 0.69, FVD 299 대 337이다. 두 비교 대상은 각각 SVI-Talk의 교차 어텐션과 SVI-Dance의 초기 LoRA를 가져온 방법이지만, 이 비교는 오차 재활용 여부만 바꾼 실험이 아니다. 앵커 구성과 미세조정 데이터의 차이도 섞일 수 있어 성능 차이를 ERFT만의 효과로 분리할 수는 없다.

## 이미지 오차를 뺐을 때와 손으로 만든 열화로 바꿨을 때

오차 항별 기여는 1에폭만 학습한 개념 검증 실험에서 비교한다.

| 설정 | Subject Consistency | Background Consistency | Aesthetic Quality | Imaging Quality |
|---|---:|---:|---:|---:|
| Wan 2.1 | 66.73% | 82.83% | 43.95% | 42.31% |
| $E_{\mathrm{img}}$ 제외 | 73.82% | 84.21% | 49.58% | 57.63% |
| $E_{\mathrm{noi}}$ 제외 | 94.22% | 94.87% | 59.80% | 69.90% |
| $E_{\mathrm{vid}}$ 제외 | 93.56% | 95.01% | 58.99% | 71.50% |
| 전체 | 94.69% | 95.39% | 61.88% | 71.22% |

이미지 오차를 빼면 Subject Consistency가 94.69%에서 73.82%로 떨어져 Wan 2.1의 66.73%에 가까워진다. 긴 영상의 붕괴가 주로 클립 경계의 조건에서 온다는 진단과 맞는다. 나머지 두 오차의 기여는 보조적이며, $E_{\mathrm{vid}}$를 뺀 쪽의 Imaging Quality는 71.50%로 전체 설정의 71.22%보다 조금 높다. 구현 순서를 정한다면 이미지 오차 주입이 먼저다.

자기 오차 대신 참조 이미지에 색 변화, 블러, 선명도 변화를 무작위로 준 비교도 있다. Imaging Quality는 자기 오차만 쓸 때 56.97%, 수작업 열화만 쓸 때 45.17%, 둘을 섞을 때 39.50%다. 반면 Subject Consistency는 69.34%, 69.21%, 69.24%로 거의 같고, Background Consistency는 수작업 열화가 83.65%로 자기 오차의 83.14%보다 높다. 이 실험이 보여주는 자기 오차의 이점은 일관성이 아니라 화질 보존에 있다.

뱅크 크기 $Z$는 1부터 2000까지 바꿔 보았고, 500에서 Subject Consistency 69.34%, Aesthetic Quality 52.83%, Imaging Quality 56.97%로 세 지표가 가장 높았다. 증가 추세가 단조롭지는 않다. $Z$를 1에서 10으로 늘리면 Subject Consistency는 67.82%에서 67.41%로 오히려 낮아진다. 수작업 열화 비교와 뱅크 크기 비교의 절대값은 오차 항 비교와 대역이 다르므로 표를 가로질러 비교하지 않는 편이 안전하다.

테스트 때 LoRA 가중치 $\alpha$를 조절한 실험은 교정 강도의 영향을 보여준다. 여기서 $\alpha$는 학습 설정의 LoRA alpha 128과는 다른, 추론 시 적용 강도다.

| $\alpha$ | Subject Consistency | Background Consistency | Aesthetic Quality | Imaging Quality |
|---:|---:|---:|---:|---:|
| 0.2 | 92.16% | 93.68% | 58.52% | 77.49% |
| 0.4 | 97.49% | 96.73% | 59.86% | 77.32% |
| 0.8 | 99.59% | 99.37% | 59.69% | 78.11% |
| 1.0 | 98.54% | 97.97% | 59.88% | 78.12% |

강도를 0.2까지 낮추면 일관성이 분명히 떨어진다. 그러나 일관성이 가장 높은 값은 1.0이 아니라 0.8이고, 품질 지표는 0.4와 0.8 사이에서 방향이 엇갈린다. 배포할 때 $\alpha$를 1.0으로 고정하기보다 0.8 부근까지 함께 시험할 근거가 된다.

## 복사한 영상이 이기는 지표와 '무한'이 검증된 길이

논문은 부록에서 평가 지표의 약점을 직접 드러낸다. 참조 이미지를 그대로 반복한 영상은 250초 설정에서 두 일관성 지표가 100.00%, Imaging Quality가 73.05%로 SVI-Shot의 97.50%, 97.89%, 71.54%를 모두 넘는다. 첫 클립을 반복 복사한 영상도 Subject Consistency가 98.48%다. 이런 방법을 걸러내는 단서는 Dynamic Degree로, 참조 이미지 복사는 0.00%, 클립 복사는 7.14%, SVI-Shot은 21.43%다.

일관성 수치는 움직임과 함께 읽어야 하지만, 앞서 본 것처럼 움직임이 지나치게 큰 값도 열화일 수 있다. 샘플이 14개라는 점도 해석을 제한한다. 7.14%와 21.43%는 각각 14개 중 1개와 3개의 비율과 일치한다. 영상마다 내린 판정을 평균한 값이라면 샘플 하나가 결과를 크게 바꾼다.

저자들이 밝힌 한계는 세 가지다.

- **스타일 변화**: 테스트 이미지의 화풍이 학습 분포와 다르면 인접 클립 사이에 색 변화가 생길 수 있다. 저자들은 모델이 낯선 저수준 스타일을 오차로 오인해 교정했을 가능성을 유력한 원인으로 추정하고, 데이터 확대와 스타일 보존 손실 등을 후속 과제로 제시한다.
- **실시간 생성**: Wan 2.1 기반이라 클립의 프레임을 병렬로 만든다. 스트리밍 방식이 아니어서 실시간 배포가 어렵다.
- **인물 정체성**: SVI-Film은 직전 모션 프레임 5장만 이어받고 장기 기억이 없다. 주인공이 화면 밖으로 나가면 다른 모습으로 바뀔 수 있다. 앵커로 정체성을 잡는 Shot, Talk, Dance는 장면 전환이 있는 생성으로 확장되지 않았다.

'무한'은 절차상 길이 상한이 없다는 뜻으로 읽는 것이 정확하다. 일반 영상 비교에서 정량 평가한 최대 길이는 250초이고 발화는 300초다. 그보다 긴 영상에서 오차가 유한하게 유지된다는 이론적 보장을 이 실험에서 끌어낼 수는 없다. SVI-Shot의 수치는 참조 이미지 앵커와 오차 재활용이 함께 작동한 결과라는 점도 감안해야 한다.

벤치마크를 재현할 때는 프롬프트 수도 확인해야 한다. 부록 A.1은 스트림 길이를 기본 설정 10개, 250초 설정 50개로 적고, A.2는 각각 50개와 100개로 적는다. 클립 하나가 5초이고 프롬프트를 하나씩 쓴다면 50초는 10개, 250초는 50개이므로 A.1의 값이 영상 길이와 맞는다.
