---
title: "Rotary Position Embedding for Vision Transformer"
seo_title: "ViT용 RoPE 논문 리뷰: 2D 회전 위치 임베딩과 해상도 확장"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/rotary-position-embedding-for-vision-transformer/
categories:
  - AI
  - Paper Review
tags: [paper-review, vision-transformer, rope, position-embedding, extrapolation]
description: "RoPE를 ViT의 2D 패치 격자로 옮기는 RoPE-Axial과 학습형 혼합 주파수 RoPE-Mixed를 정리하고, 224로 학습한 ViT·Swin의 다중 해상도 분류와 검출·분할에서 APE·RPB와 비교한 결과를 살핀다."
related: [unified-io-2-scaling-autoregressive-multimodal-m, llama-2-open-foundation-and-fine-tuned-chat-mode]
paper:
  authors: "Byeongho Heo, Song Park, Dongyoon Han, Sangdoo Yun"
  venue: "ECCV 2024"
  presentation: "Poster"
  institutions: ["NAVER AI Lab"]
  code: "https://github.com/naver-ai/rope-vit"
---

RoPE(Rotary Position Embedding)는 쿼리와 키에 토큰 위치에 비례하는 각도의 복소 회전을 곱한다. 그 결과 어텐션 점수가 두 토큰의 상대 위치에 따라 달라진다. Mistral 7B, Code Llama, [Llama 2](/posts/llama-2-open-foundation-and-fine-tuned-chat-mode/) 같은 대규모 언어 모델에서 쓰이며 학습 길이보다 긴 시퀀스로 외삽(extrapolation)할 때 강점을 보였지만, 논문은 비전 과제에서는 그 효과에 대한 조사가 적었다는 점에서 출발한다. NAVER AI Lab의 이 논문은 RoPE를 2D 패치 격자로 옮기는 두 방식을 ViT와 Swin Transformer에 적용한다. 하나는 축마다 주파수를 따로 쓰는 RoPE-Axial이고, 다른 하나는 두 축 주파수를 섞어 학습하는 RoPE-Mixed다. 평가는 224×224로 학습한 모델을 여러 해상도에서 측정하는 ImageNet-1k 분류와, 같은 모델을 백본으로 쓰는 MS-COCO 검출 및 ADE20k 분할로 구성했다.

## 학습 해상도에 묶인 APE와 RPB

ViT는 패치화(patchification) 층이 만든 패치 토큰 $\mathbf{x}_0 \in \mathbb{R}^{N\times d}$에 같은 크기의 절대 위치 임베딩(Absolute Positional Embedding, APE) $\mathbf{E}_{APE}\in\mathbb{R}^{N\times d}$를 더한다.

$$
\mathbf{x}'_0 = \mathbf{x}_0 + \mathbf{E}_{APE} \tag{1}
$$

$\mathbf{E}_{APE}$를 만드는 방식은 두 가지다. 사인파 방식(식 (2))은 토큰 좌표 $\mathbf{p}_n=(p^x_n, p^y_n)$에 대해 차원 $4t$, $4t+1$에는 $p^x_n$의 sin·cos를, 차원 $4t+2$, $4t+3$에는 $p^y_n$의 sin·cos를 넣는다. 학습형 방식은 $N\times d$ 파라미터를 무작위로 초기화해 네트워크와 함께 학습한다. 논문은 지도학습 레시피에서 흔히 쓰는 학습형을 APE의 기본값으로 둔다. 어느 방식이든 토큰 하나에 절대 좌표 하나가 대응한다. 논문도 ConvNet과 달리 ViT는 다중 해상도 추론을 하려면 위치 임베딩을 변환해야 한다고 짚는다.

상대 위치 바이어스(Relative Position Bias, RPB)는 Swin Transformer 같은 계층형 ViT에서 주로 쓴다. RPB는 절대 좌표 대신 상대 좌표 $\tilde{\mathbf{p}}_{nm}=(p^x_n-p^x_m,\ p^y_n-p^y_m)$마다 스칼라 파라미터를 둔다. 테이블 $T$는 $\tilde{p}^x\in\{-W,\dots,W\}$, $\tilde{p}^y\in\{-H,\dots,H\}$ 범위의 학습 파라미터다(식 (3)). 토큰 쌍 $(n,m)$의 상대 좌표로 이 테이블을 인덱싱해 $\mathbf{E}_{RPB}\in\mathbb{R}^{N\times N}$를 만들고(식 (5)), 이를 어텐션 행렬에 더한다.

$$
\mathbf{A} = \mathrm{SoftMax}(\mathbf{q}\mathbf{k}^T/\sqrt{d_{head}}) \tag{4}
$$

$$
\mathbf{A} = \mathrm{SoftMax}(\mathbf{q}\mathbf{k}^T/\sqrt{d_{head}}) + \mathbf{E}_{RPB} \tag{6}
$$

$\mathbf{q},\mathbf{k}\in\mathbb{R}^{N\times d_{head}}$는 한 헤드의 쿼리와 키다. RPB 파라미터와 덧셈은 헤드마다 따로 둔다. 논문이 지적하는 RPB의 한계는 바이어스를 더하는 위치에 있다. 바이어스는 쿼리·키 곱셈이 끝난 뒤에 더해지므로, 셀프 어텐션의 핵심 연산인 쿼리-키 유사도 계산에는 위치가 관여하지 못한다. 확장된 위치를 RPB가 zero-padding으로 처리한다는 점도 논문은 RoPE와 대비한다.

두 방식 모두 고정 해상도에서는 잘 동작하지만 해상도가 바뀌면 약해진다. 사전학습 해상도는 보통 검출·분할 같은 밀집 예측(dense prediction)의 해상도보다 작다. 논문의 문제의식은 이 차이가 다중 해상도 인식, 검출, 분할 성능을 떨어뜨릴 수 있다는 데 있다.

선행 연구는 두 갈래다. 첫째는 비전 모델에 RoPE를 쓴 연구다. Hybrid X-former는 1D RoPE를 ViT 변형에 적용했지만 CIFAR, Tiny ImageNet 같은 작은 데이터셋에서만 평가했다. EVA-02, [Unified-IO 2](/posts/unified-io-2-scaling-autoregressive-multimodal-m/), 확산 모델 FiT는 2D Axial RoPE를 썼으나 언어 정렬·멀티모달·생성처럼 새 모델의 성능을 높이는 맥락이었다. 이 논문은 표준 ViT·Swin과 일반 학습 레시피에서 분류·검출·분할을 다룬다는 점에서 이들과 다르다. 둘째는 다중 해상도 추론 방법이다. CAPE는 위치 임베딩을 학습 중 연속적으로 증강하는 레시피를 쓴다. ResFormer는 depth-wise 합성곱 기반 위치 임베딩과 다중 해상도 자기증류(self-distillation)를 쓴다. FlexiViT는 해상도 대신 패치 크기를 바꾸는 학습과 증류를 쓴다. 논문은 이 방법들이 특수한 학습 방식을 요구해 다른 레시피와 결합하기 어렵다고 본다. 반면 RoPE는 기존 레시피를 그대로 쓰면서 다중 해상도 성능을 높인다는 것이 논문이 내세우는 차별점이다.

## 쿼리·키 회전으로 상대 위치를 내적 안에 넣는 RoPE

APE는 입력 토큰에, RPB는 어텐션 행렬에 더해진다. RoFormer가 제안한 RoPE는 이와 달리 셀프 어텐션의 쿼리와 키에 채널 단위 곱셈으로 적용된다. 언어 모델의 1D 토큰 인덱스 $n$, $m$에 대해 RoPE는 쿼리 $\mathbf{q}_n$과 키 $\mathbf{k}_m$에 오일러 공식 형태의 회전을 곱한다.

$$
\mathbf{q}_n' = \mathbf{q}_n e^{in\theta},\quad \mathbf{k}_m' = \mathbf{k}_m e^{im\theta} \tag{7}
$$

$$
\mathbf{A}'_{(n,m)} = \mathrm{Re}[\mathbf{q}_n'\mathbf{k}_m'^*] = \mathrm{Re}[\mathbf{q}_n\mathbf{k}_m^* e^{i(n-m)\theta}] \tag{8}
$$

$\mathrm{Re}[\cdot]$은 실수부, $^*$는 켤레 복소수다. 식 (7)을 식 (8)의 첫 항에 대입하면 $(e^{im\theta})^*=e^{-im\theta}$이므로 두 회전이 $e^{i(n-m)\theta}$ 하나로 합쳐진다. $n$과 $m$에 같은 상수를 더해도 이 값은 바뀌지 않는다. 따라서 절대 위치는 소거되고 상대 위치 $n-m$만 남는다. RPB와의 차이는 상대 위치가 들어가는 자리다. RPB는 쿼리·키 곱이 끝난 뒤에 더해지지만, RoPE의 회전은 $\mathbf{q}_n\mathbf{k}_m^*$에 곱해져 유사도 값 자체를 바꾼다.

구현에서는 실수 벡터 $\mathbf{q}_n,\mathbf{k}_m\in\mathbb{R}^{1\times d_{head}}$의 $2t$번째 채널을 실수부, $2t+1$번째 채널을 허수부로 묶는다. 이렇게 하면 복소 벡터 $\bar{\mathbf{q}}_n,\bar{\mathbf{k}}_m\in\mathbb{C}^{1\times(d_{head}/2)}$를 얻는다. 채널 쌍 하나를 풀어쓰면 다음과 같다.

$$
\mathrm{Re}[(q_{2t}+iq_{2t+1})(k_{2t}-ik_{2t+1})] = q_{2t}k_{2t}+q_{2t+1}k_{2t+1}
$$

이를 $t$에 대해 더하면 실수 내적 $\mathbf{q}_n\mathbf{k}_m^T$가 된다. 논문은 이 복소 표현이 같은 어텐션 값을 내면서 계산 낭비를 줄인다고 설명한다. 이 관점에서 RoPE는 채널 쌍마다 2차원 평면 회전을 걸며, 회전 속도는 채널 쌍마다 다르다.

$$
\theta_t = 10000^{-t/(d_{head}/2)},\quad t\in\{0,1,\dots,d_{head}/2\} \tag{9}
$$

$$
\mathbf{R}(n,t) = e^{i\theta_t n} \tag{10}
$$

$$
\bar{\mathbf{q}}' = \bar{\mathbf{q}}\circ\mathbf{R},\quad \bar{\mathbf{k}}' = \bar{\mathbf{k}}\circ\mathbf{R},\quad \mathbf{A}' = \mathrm{Re}[\bar{\mathbf{q}}'\bar{\mathbf{k}}'^*] \tag{11}
$$

$\mathbf{R}\in\mathbb{C}^{N\times(d_{head}/2)}$는 토큰 위치와 채널 쌍마다 회전값을 담은 행렬이고, $\circ$는 원소별(Hadamard) 곱이다. $\theta_0=1$이고 $t$가 커질수록 $\theta_t$는 기하급수적으로 작아진다. 그래서 앞쪽 채널 쌍은 위치가 1 바뀔 때 위상이 크게 변하고, 뒤쪽 채널 쌍은 위상이 거의 변하지 않는다. 논문은 $\mathbf{A}'$이 $d_{head}/2$개 주파수의 회전 $e^{i(n-m)\theta_t}$로 상대 위치를 담는다고 설명한다. 또 주기 함수에 기반하기 때문에 추론 단계의 외삽에 특히 유리하다고 본다.

> 식 (9)의 $t$ 범위는 $d_{head}/2$를 포함하도록 표기되어 있다. 그러나 $\mathbf{R}$의 열 수와 논문이 적은 주파수 개수는 모두 $d_{head}/2$개이므로, 정의와 맞추려면 인덱스를 $0$부터 $d_{head}/2-1$까지로 잡아야 한다. 뒤의 식 (13)과 RoPE-Mixed의 $t$ 범위도 같은 방식으로 읽는다. 또 식 (11)의 $\bar{\mathbf{q}}'$, $\bar{\mathbf{k}}'$은 $N\times(d_{head}/2)$ 행렬이므로, $N\times N$ 어텐션 행렬을 얻으려면 $\bar{\mathbf{k}}'^*$를 켤레 전치로 읽어야 한다.
{: .prompt-warning }

사인파 표현에서는 위상 이동 $\phi$로 활성 영역을 조절할 수 있다. 논문은 RoPE에 이를 위한 별도 파라미터가 필요 없다는 점을 식 (16)으로 보인다. $\mathbf{q}_n=\mathbf{x}_n\mathbf{W}_q$로 두면 다음이 성립한다.

$$
\mathbf{x}_n\mathbf{W}_q e^{i(n-m)\theta+i\phi}\mathbf{k}_m^* = \mathbf{x}_n\mathbf{W}_q e^{i\phi}\mathbf{k}_m^* e^{i(n-m)\theta} = \mathbf{x}_n\mathbf{W}_q'\mathbf{k}_m^* e^{i(n-m)\theta} \tag{16}
$$

상수 위상 $e^{i\phi}$는 위치와 무관하므로 투영 행렬 쪽으로 옮길 수 있다. 실수 표현으로 보면 $\mathbf{W}_q'$은 $\mathbf{W}_q$의 출력 채널 쌍을 고정 각도로 회전한 행렬이고, 여전히 선형 투영이다. 따라서 학습되는 $\mathbf{W}_q$, $\mathbf{W}_k$가 위상 이동까지 표현한다.

## 축마다 주파수를 나누는 RoPE-Axial과 대각 방향의 공백

1D 위치 임베딩을 2D로 늘리는 직접적인 방법은 1D 연산을 축마다 반복하는 것이다. 사인파 APE(식 (2))는 임베딩 차원을 나눠 $x$축과 $y$축에 따로 사인파를 쓴다. RoPE-Axial도 같은 방식으로 1D 인덱스 $n$을 2D 토큰 좌표 $\mathbf{p}_n=(p^x_n,p^y_n)$로 바꾸고, 복소 채널을 두 축에 번갈아 배정한다. 여기서 $p^x_n\in\{0,1,\dots,W\}$, $p^y_n\in\{0,1,\dots,H\}$이고, $W$와 $H$는 토큰 격자의 너비와 높이다.

$$
\mathbf{R}(n,2t) = e^{i\theta_t p^x_n},\quad \mathbf{R}(n,2t+1) = e^{i\theta_t p^y_n} \tag{12}
$$

$$
\theta_t = 100^{-t/(d_{head}/4)},\quad t\in\{0,1,\dots,d_{head}/4\} \tag{13}
$$

논문의 근거는 2D 좌표 각 성분의 범위가 1D 인덱스 범위의 제곱근 수준으로 줄어든다는 것이다. 그래서 주파수의 밑도 제곱근으로 줄여 10000에서 100으로 바꾼다. 또 두 축을 $d_{head}$ 안에서 함께 덮어야 하므로 축당 주파수 개수는 절반이 된다.

식 (9)와 (13)을 같은 밑으로 맞추면 $10000=100^2$이므로 다음이 성립한다.

$$
10000^{-t/(d_{head}/2)} = 100^{-2t/(d_{head}/2)} = 100^{-t/(d_{head}/4)}
$$

즉 같은 $t$에서 두 식은 같은 값을 주고, 차이는 $t$의 범위가 절반이라는 점뿐이다. 같은 $d_{head}$를 기준으로 하면 RoPE-Axial의 축당 주파수 집합은 언어용 RoPE 주파수 중 높은 쪽 절반에 해당하며, 가장 낮은 주파수가 올라간다. 이는 비전용 $\theta_t$가 언어용보다 큰 경우가 많다는 논문의 언급과 부합한다. EVA-02, Unified-IO 2, FiT가 쓴 2D RoPE가 이 축별 방식이다.

대각 방향의 한계는 식 (11)에 식 (12)를 넣고 채널별로 풀어쓰면 드러난다. 쿼리·키 내용으로 정해지는 계수를 $c_j=\bar{q}_{n,j}\bar{k}^*_{m,j}$로 두고, 상대 좌표를 $\Delta x=p^x_n-p^x_m$, $\Delta y=p^y_n-p^y_m$로 쓰면 다음과 같다.

$$
\mathbf{A}'_{(n,m)} = \sum_t \mathrm{Re}\big[c_{2t}\,e^{i\theta_t\Delta x}\big] + \sum_t \mathrm{Re}\big[c_{2t+1}\,e^{i\theta_t\Delta y}\big]
$$

내용 계수를 고정하고 보면 위치 의존성은 $\Delta x$만의 항과 $\Delta y$만의 항의 합으로만 들어간다. 한 채널 안에서 두 축이 섞인 위상 $e^{i(\theta^x_t\Delta x+\theta^y_t\Delta y)}$는 만들어지지 않는다. 논문은 이를 대각 방향을 다루지 못하는 한계로 본다. 사인파 APE라면 축별 사인파가 쿼리-키 곱셈 과정에서 다른 축과 섞일 수 있다. 하지만 RoPE는 그 곱셈을 이미 위치의 차를 만드는 데 쓰고 있어 축을 섞을 경로가 없다. 이 한계가 RoPE의 잠재 성능을 떨어뜨리고 축별 주파수 선택을 최적에서 멀어지게 한다는 주장은 논문이 추측(conjecture)으로 제시한 것이다. 이를 뒷받침하는 근거는 뒤의 푸리에 분석과 Axial·Mixed 비교 실험이다.

## 학습 가능한 2D 주파수 벡터로 두 축을 섞는 RoPE-Mixed

RoPE-Mixed는 채널마다 두 축의 주파수를 함께 쓰도록 회전 행렬을 바꾼다.

$$
\mathbf{R}(n,t) = e^{i(\theta^x_t p^x_n + \theta^y_t p^y_n)} \tag{14}
$$

$$
\mathbf{A}'_{(n,m)} = \mathrm{Re}\big[\mathbf{q}_n\mathbf{k}_m^* e^{i(\theta^x_t(p^x_n-p^x_m)+\theta^y_t(p^y_n-p^y_m))}\big] \tag{15}
$$

식 (15)의 주파수에는 채널 첨자 $t$가 붙어 있다. 식 (11)의 정의대로 채널을 풀어쓰면 $\sum_t\mathrm{Re}[c_t\,e^{i(\theta^x_t\Delta x+\theta^y_t\Delta y)}]$가 된다. 채널 $t$의 위상은 주파수 벡터 $(\theta^x_t,\theta^y_t)$와 변위 $(\Delta x,\Delta y)$의 내적이다. 따라서 위상이 같은 변위들은 주파수 벡터에 수직인 직선 위에 놓인다. 각 채널은 $(\theta^x_t,\theta^y_t)$ 방향으로 진행하는 평면파처럼 상대 위치를 부호화하며, 이 방향이 좌표축에 묶이지 않으므로 대각 방향도 표현할 수 있다. $\theta^x_t$나 $\theta^y_t$를 0으로 보내면 축별 형태가 되므로, 논문은 RoPE-Mixed를 RoPE-Axial의 일반화로 정리한다.

언어용 RoPE와 RoPE-Axial의 주파수는 고정값이다. RoPE-Mixed는 $(\theta^x_t,\theta^y_t)$를 학습 파라미터로 두어, 비전 분야의 기존 위치 임베딩처럼 위치 표현을 학습 가능하게 만든다. 주파수 집합은 RPB처럼 헤드마다, 셀프 어텐션 층마다 따로 둔다. 헤드 하나에는 복소 채널이 $d_{head}/2$개 있고 채널마다 주파수가 두 개이므로, 헤드당 파라미터는 $d_{head}$개다. 논문은 층당 $d$개의 파라미터가 생기며, 이는 ViT-B 전체 파라미터의 약 0.01%라고 적는다. 연산 비용도 작다. 식 (12)·(14)의 회전 행렬은 추론 전에 미리 계산하고, 추론 중에 추가되는 연산은 식 (11)의 Hadamard 곱뿐이다. 논문은 이 연산이 ViT-B에서 1.8M FLOPs로, ViT-B 전체 17.6G FLOPs의 0.01%라고 보고한다.

식 (11)과 (14)를 실수 채널 연산으로 옮기면 아래와 같다. 복소 곱 $(x_r+ix_i)e^{i\varphi}$를 실수부와 허수부로 전개한 형태이며, 배열 연산은 의사코드 표기다.

```python
# 한 헤드 기준
# x:     (N, d_head)    실수 쿼리 또는 키
# pos:   (N, 2)         토큰 좌표 (p^x_n, p^y_n)
# theta: (d_head/2, 2)  복소 채널 t마다의 주파수 (θ^x_t, θ^y_t)
def apply_rope_2d(x, pos, theta):
    phase = pos @ theta.T              # (N, d_head/2): θ^x_t p^x_n + θ^y_t p^y_n, 식 (14)의 지수
    c, s = cos(phase), sin(phase)
    xr, xi = x[:, 0::2], x[:, 1::2]    # (N, d_head/2): 2t번째 = 실수부, 2t+1번째 = 허수부
    yr = xr * c - xi * s               # (xr + i·xi)·e^{i·phase}의 실수부
    yi = xr * s + xi * c               # 같은 곱의 허수부
    return interleave(yr, yi)          # (N, d_head): 원래 채널 배치로 되돌림

def axial_theta(d_head):               # 식 (12)·(13)을 같은 행렬 형식으로 표현
    t = arange(d_head // 4)            # 0 … d_head/4 − 1
    base = 100.0 ** (-t / (d_head / 4))
    theta = zeros(d_head // 2, 2)
    theta[0::2, 0] = base              # R(n, 2t)   = e^{iθ_t p^x_n}
    theta[1::2, 1] = base              # R(n, 2t+1) = e^{iθ_t p^y_n}
    return theta

# scores = apply_rope_2d(q, pos, theta) @ apply_rope_2d(k, pos, theta).T
#        # (N, N): 식 (11)의 A', 식 (4)에서 qk^T가 있던 자리
```

회전된 두 벡터의 실수 내적은 채널 쌍마다 $\mathrm{Re}[(a+ib)(c-id)]=ac+bd$를 더한 값이므로 $\mathrm{Re}[\bar{\mathbf{q}}'\bar{\mathbf{k}}'^*]$와 같다. `axial_theta`는 고정 주파수를 Mixed와 같은 $(d_{head}/2)\times 2$ 형식으로 적은 것이다. Mixed에서는 이 자리에 헤드·층마다 학습되는 행렬이 들어간다. 이 함수를 Mixed의 초기값으로 쓴다는 뜻은 아니다.

구현할 때 확인할 지점은 다음과 같다.

- 식 (7)·(11)에서 회전은 쿼리와 키에만 걸린다.
- RoPE-Mixed의 $\theta$는 학습 파라미터다. 따라서 학습 중에는 순전파마다 현재 $\theta$로 회전값을 계산해야 그래디언트가 $\theta$에 전달된다. 회전 행렬을 미리 계산해 두는 것은 $\theta$가 고정된 추론 단계에 해당한다.
- 추론 해상도를 바꾸면 새 격자의 좌표로 회전값을 다시 계산한다. 식 (12)·(14)는 주기 함수라서 학습 때보다 큰 좌표에서도 값이 정의된다.
- 논문의 기본 설정에서 ViT는 APE를 제거하고 RoPE만 쓰며, 둘을 함께 쓰는 설정은 RoPE+APE로 따로 표기한다. Swin도 기본적으로 RPB를 RoPE로 대체하고, 병용 설정은 RoPE+RPB로 표기한다. Swin의 다중 해상도 추론에서는 창 어텐션의 창 크기를 바꿨다.

## FFT 재구성과 어텐션 통계로 본 Axial·Mixed의 차이

2D 주파수를 모두 쓰면 2D FFT 뒤 역변환(iFFT)으로 입력을 완전히 복원할 수 있다. 하지만 RoPE가 쓰는 주파수는 $d_{head}/2$개(ViT-B에서 32개)뿐이라 모든 2D 주파수를 덮지 못하고, 복원은 불완전해진다. 논문은 이 불완전한 복원이 주파수 집합의 표현력과 표현 패턴을 드러낸다고 본다. 그래서 위치 입력을 RoPE 주파수만 남긴 채 FFT-iFFT로 복원해 비교한다. Mixed 주파수는 ImageNet-1k로 학습한 ViT-B에서 가져왔다. 논문에 따르면 Axial 쪽에는 축 방향 선을 따라 아티팩트가 생기고, Mixed는 다양한 2D 주파수를 써서 더 선명한 위치를 복원한다. 식 (12)의 Axial 주파수는 2D 주파수 평면에서 $(\theta_t,0)$과 $(0,\theta_t)$, 즉 두 축 위에만 놓인다. 따라서 축 방향 패턴이 남는다는 관찰은 앞 절의 유도와 부합한다. 논문은 이 결과를 근거로, 어텐션의 정밀한 위치 지정에 Mixed 주파수가 필요하며 이것이 실험에서 RoPE-Mixed가 RoPE-Axial보다 나은 이유라고 주장한다.

![RoPE 주파수만으로 위치 입력을 FFT-iFFT 복원한 결과](/assets/img/posts/rotary-position-embedding-for-vision-transformer/fig1.png){: w="700" }
_그림 1. 한 점(왼쪽)과 두 점(오른쪽)으로 된 위치 입력을 Axial 주파수와 학습된 Mixed 주파수만으로 FFT-iFFT 복원한 결과. Axial 쪽은 축 방향으로 번진 패턴이 남고, Mixed 쪽은 입력 위치 부근에 밝은 칸이 나타난다._

어텐션 분석은 ImageNet-1k 검증 세트에서 해상도 128, 224, 384별로 ViT-B를 측정했다. 지표는 두 가지다. 어텐션 거리는 어텐션 확률로 계산한 쿼리-키 토큰 사이의 평균 공간 거리다. 어텐션 엔트로피는 어텐션 확률 분포의 엔트로피이며, 값이 클수록 많은 토큰이 상호작용에 관여한다는 뜻이다. 학습 해상도 224에서 RoPE는 중간 층의 어텐션 거리를 APE보다 늘린다. 다른 해상도에서도 패턴은 비슷하지만 차이가 더 크다. 엔트로피도 중간 층에서 RoPE가 APE보다 크다. 논문은 이를 RoPE가 어텐션을 더 먼 거리의 더 다양한 토큰과 상호작용하게 만든다는 뜻으로 해석한다. 이 차이가 성능 향상에 기여했다는 설명은 논문이 추측(speculate)으로만 제시한다.

![해상도별 ViT-B 층마다의 평균 어텐션 거리](/assets/img/posts/rotary-position-embedding-for-vision-transformer/fig2.png){: w="800" }
_그림 2. 128·224·384 해상도에서 APE, RoPE-Axial, RoPE-Mixed를 쓴 ViT-B의 층별 평균 어텐션 거리(가로축: 층). 중간 층에서 RoPE 쪽 거리가 길고, 학습 해상도가 아닌 128·384에서 그 차이가 더 크다._

![해상도별 ViT-B 층마다의 어텐션 엔트로피](/assets/img/posts/rotary-position-embedding-for-vision-transformer/fig3.png){: w="700" }
_그림 3. 같은 조건에서 측정한 층별 어텐션 엔트로피(가로축: 층). 중간 층에서 RoPE의 엔트로피가 APE보다 큰 패턴이 어텐션 거리와 비슷하게 나타난다._

## 224로 학습한 분류기를 512 해상도까지 외삽할 때

모든 분류 모델은 ImageNet-1k 표준 해상도 224×224로 학습했고, 검증 정확도는 입력 해상도를 바꿔 가며 측정했다. 224보다 큰 해상도가 외삽, 작은 해상도가 보간(interpolation)에 해당한다. ViT-S, ViT-B, ViT-L은 DeiT-III 400 에폭 레시피로 학습했고, Swin-T, Swin-S, Swin-B는 Swin Transformer 300 에폭 레시피를 그대로 썼다.

ViT에서는 RoPE-Axial과 RoPE-Mixed 모두 224보다 큰 해상도에서 APE보다 높다. 논문은 이를 언어 모델에서 보인 RoPE의 외삽 성능이 이미지 인식에도 이어진다는 근거로 본다. 또 RoPE-Mixed가 모든 입력 해상도에서 RoPE-Axial보다 높다고 보고하며, 이를 축을 섞는 학습 주파수가 분류에 이롭다는 근거로 든다.

![ViT-S/B/L의 입력 해상도별 top-1 정확도](/assets/img/posts/rotary-position-embedding-for-vision-transformer/fig4.png){: w="700" }
_그림 4. DeiT-III 400 에폭으로 학습한 ViT-S/B/L의 입력 해상도별 top-1 정확도. 학습 해상도 224(세로선)의 오른쪽, 외삽 구간에서 RoPE 두 변형과 APE의 곡선이 벌어진다._

Swin에서는 RPB를 RoPE로 대체했다. 논문은 두 RoPE 변형이 224보다 큰 외삽 구간에서 RPB보다 뚜렷하게 높고, RoPE-Mixed는 224보다 작은 보간 구간에서도 RPB를 큰 차이로 앞선다고 정리한다. 이를 근거로 Swin에서는 RoPE-Mixed가 RPB보다 적합한 선택이라고 본다. Axial과 비교하면 RoPE-Mixed는 대부분의 해상도에서 앞서고, RoPE-Axial은 특히 보간 구간과 384 해상도에서 약하다. 그림 5의 Swin-S에서는 384에서 RoPE-Axial이 RPB와 거의 같은 수준까지 내려온다.

![Swin-T/S/B의 입력 해상도별 top-1 정확도](/assets/img/posts/rotary-position-embedding-for-vision-transformer/fig5.png){: w="700" }
_그림 5. Swin 300 에폭 레시피로 학습하고 추론 때 창 크기를 바꿔 평가한 Swin-T/S/B의 입력 해상도별 top-1 정확도. 224 왼쪽의 보간 구간에서도 RoPE-Mixed가 RPB보다 위에 있다._

기존 위치 임베딩과의 병용은 두 아키텍처에서 결과가 갈린다. 논문에 따르면 ViT-B에서 RoPE-Mixed에 APE를 더하면 보간 구간(224 미만)의 이득은 커지고 외삽 구간(224 초과)의 이득은 줄어든다. 논문은 보간 구간에서 RoPE-Mixed+APE의 향상 폭이 RoPE-Mixed의 거의 두 배이고 외삽 구간의 손해는 상대적으로 작다며, 과제의 목표 해상도에 따라 RoPE+APE를 고려할 만하다고 정리한다. Swin-B에서는 RoPE-Mixed에 RPB를 더해도 어느 해상도에서도 RoPE-Mixed 단독보다 낫지 않았다. 둘의 격차는 학습 해상도에서 멀리 떨어진 양 끝 해상도(128, 384)에서 크게 나타났다. 논문은 이를 RoPE-Mixed가 상대 위치 임베딩으로서 RPB를 대체한다는 근거로 해석한다.

![RoPE-Mixed에 APE 또는 RPB를 더했을 때의 기준 대비 향상 폭](/assets/img/posts/rotary-position-embedding-for-vision-transformer/fig6.png){: w="800" }
_그림 6. RoPE-Mixed에 기존 위치 임베딩을 더했을 때의 정확도 향상 폭(%p). 왼쪽은 ViT-B에서 APE 대비, 오른쪽은 Swin-B에서 RPB 대비 값이다. APE 병용은 보간 쪽 이득을 키우고, RPB 병용은 어느 해상도에서도 RoPE-Mixed 단독을 넘지 못한다._

다중 해상도 전용 아키텍처인 ResFormer와의 비교는 Table 5에 있다. ResFormer는 식 (2)의 사인파 APE에 더해 두 가지 depth-wise 합성곱을 쓴다. 패치 임베딩 직후의 합성곱은 전역 위치 임베딩(GPE) 역할을 하고, 셀프 어텐션 층마다 스킵 연결처럼 붙인 합성곱은 지역 위치 임베딩(LPE) 역할을 한다. 원래는 다중 해상도 학습과 자기증류로 학습한다. 논문은 이 레시피가 ViT에서 일반적이지 않다는 이유로, 224 고정 해상도로 학습한 ResFormer-S를 RoPE-Mixed ViT-S와 비교했다. 따라서 이 비교는 ResFormer 본래의 다중 해상도 학습이 아니라, 두 모델 모두 224 고정 해상도로 학습한 조건에서의 비교다. 표의 값은 ImageNet-1k 검증 정확도(%)다. ViT-S 행은 기본 위치 임베딩인 APE를 쓴 모델이고, RoPE 행들은 이 ViT-S에 RoPE를 적용한 모델이다.

| Test resolution | 96 | 128 | 160 | 192 | 224 | 288 | 384 | 448 | 512 |
|---|---|---|---|---|---|---|---|---|---|
| ResFormer-S | 57.8 | 71.4 | 77.0 | 79.6 | 80.8 | 81.4 | 80.7 | 79.3 | 77.7 |
| ViT-S | 35.4 | 69.3 | 76.1 | 79.1 | 80.4 | 80.9 | 79.4 | 77.6 | 75.4 |
| + RoPE-Mixed | 55.7 | 70.6 | 76.6 | 79.6 | 80.9 | 82.0 | 81.8 | 80.9 | 79.1 |
| + RoPE-M + APE | 58.5 | 71.4 | 76.7 | 79.5 | 80.9 | 82.3 | 81.7 | 80.5 | 78.5 |

외삽 구간인 288~512에서는 RoPE를 쓴 두 행이 모든 열에서 ResFormer-S보다 높다. 512에서는 ResFormer-S가 77.7%, RoPE-Mixed가 79.1%다. 반대로 160 이하에서 RoPE-Mixed는 ResFormer-S보다 낮다. 96에서 55.7%와 57.8%, 160에서 76.6%와 77.0%다. APE를 더하면 96에서 58.5%, 128에서 71.4%로 ResFormer-S와 같거나 높아진다. 다만 160(76.7%)과 192(79.5%)에서는 여전히 ResFormer-S(77.0%, 79.6%)보다 조금 낮다. 논문은 RoPE-Mixed가 보간 구간에서 ResFormer에 맞먹으려면 APE가 필요하다고 정리하고, 전반적으로 RoPE-Mixed+APE가 ResFormer-S보다 낫다고 결론짓는다. 외삽 쪽에서 APE 병용은 384·448·512 열에서 RoPE-Mixed 단독보다 낮다. 이는 그림 6의 ViT-B 결과와 같은 방향이다.

## DINO 검출과 ADE20k 분할에서 갈리는 APE·RPB 병용 효과

검출은 MS-COCO에서 DINO 검출기를 Detrex 코드베이스로 학습했다. 백본은 앞 절의 ImageNet-1k 가중치를 쓰고, RoPE는 백본에만 적용했다. ViT 백본은 DINO-ViTDet 12 에폭 설정, Swin 백본은 DINO-Swin 12 에폭 설정을 따랐고, 지표는 box AP다. 아래 두 표에서 APE·RPB 다음의 네 열은 RoPE 변형이고, 괄호는 기준 위치 임베딩 대비 차이다.

**Table 1.** DINO-ViTDet, MS-COCO box AP

| Backbone | APE | Axial | Mixed | Axial+APE | Mixed+APE |
|---|---|---|---|---|---|
| ViT-B | 49.4 | 50.8 (+1.4) | 51.2 (+1.8) | 50.7 (+1.3) | 51.1 (+1.7) |
| ViT-L | 51.1 | 52.2 (+1.1) | 52.9 (+1.8) | 52.5 (+1.4) | 52.8 (+1.7) |

**Table 2.** DINO-Swin, MS-COCO box AP

| Backbone | RPB | Axial | Mixed | Axial+RPB | Mixed+RPB |
|---|---|---|---|---|---|
| Swin-T | 51.3 | 51.6 (+0.3) | 51.8 (+0.5) | 51.7 (+0.4) | 51.6 (+0.3) |
| Swin-S | 53.0 | 53.1 (+0.1) | 53.3 (+0.3) | 53.5 (+0.5) | 53.6 (+0.6) |
| Swin-B | 54.2 | 54.4 (+0.2) | 54.5 (+0.3) | 54.7 (+0.5) | 54.5 (+0.3) |

ViT 백본에서는 네 RoPE 변형 모두 APE보다 1.0 AP 넘게 높고, ViT-B와 ViT-L 모두에서 RoPE-Mixed가 +1.8로 가장 높다. APE를 함께 쓴 열은 Mixed보다 조금 낮다. ViTDet은 창 블록 어텐션을 쓰지만 일부 층은 전역 어텐션으로 남는다. 논문은 이 전역 어텐션에서의 외삽 덕분에 RoPE가 효과적이라고 본다(believe).

Swin 백본에서는 모든 RoPE 변형이 RPB보다 높지만, 향상 폭이 +0.1에서 +0.6으로 ViT보다 작다. Mixed는 세 크기 모두에서 Axial보다 높다. RPB 병용은 Axial에서는 이득을 주지만 Mixed에서는 효과가 제한적이다. 논문은 향상 폭이 작은 이유를 DINO-Swin이 사전학습 백본의 창 크기를 그대로 유지해 외삽이 일어나지 않는 설정이라는 데서 찾는다. 검출 백본의 창 크기를 키우면 개선 여지가 있다고도 적지만, 이 가능성은 Table 2의 실험 범위 밖이다.

분할은 ADE20k에서 160k 반복 학습했다. ViT에는 UperNet 헤드를 ViT 학습 레시피로 붙였고, Swin에는 Mask2Former를 썼다. 백본 가중치와 RoPE 적용 범위는 검출과 같다. ViT-UperNet 설정의 입력은 512×512이며, 지표는 mIoU다.

**Table 3.** ViT-UperNet, ADE20k mIoU (Multi-scale ✔는 멀티스케일 평가)

| Backbone | Multi-scale | APE | Axial | Mixed | Axial+APE | Mixed+APE |
|---|---|---|---|---|---|---|
| ViT-B | - | 47.7 | 49.0 (+1.3) | 49.6 (+1.9) | 49.5 (+1.8) | 50.0 (+2.3) |
| ViT-B | ✔ | 48.4 | 49.9 (+1.5) | 50.7 (+2.3) | 50.5 (+2.1) | 50.9 (+2.5) |
| ViT-L | - | 50.8 | 51.8 (+1.0) | 51.5 (+0.7) | 51.6 (+0.8) | 52.0 (+1.2) |
| ViT-L | ✔ | 51.6 | 52.6 (+1.0) | 52.3 (+0.7) | 52.4 (+0.8) | 52.6 (+1.0) |

**Table 4.** Swin-Mask2Former, ADE20k mIoU

| Backbone | RPB | Axial | Mixed | Axial+RPB | Mixed+RPB |
|---|---|---|---|---|---|
| Swin-S | 50.2 | 50.4 (+0.2) | 51.1 (+0.9) | 51.2 (+1.0) | 50.9 (+0.7) |
| Swin-B | 51.5 | 52.0 (+0.5) | 52.0 (+0.5) | 50.0 (−1.5) | 51.4 (−0.1) |

ViT-UperNet에서는 모든 RoPE 변형이 APE보다 높다. 그중 위치 임베딩만 바꾼 Mixed+APE가 ViT-B에서 단일 스케일 +2.3, 멀티스케일 +2.5 mIoU로 가장 크게 오른다. Mixed+APE는 네 설정 모두에서 최고이거나 공동 최고다. ViT-L 멀티스케일에서는 Axial과 52.6으로 같다. 검출에서 APE 없는 Mixed가 가장 좋았던 것과는 다른 결과다. 또 ViT-L에서는 Mixed(51.5, 52.3)가 Axial(51.8, 52.6)보다 낮아서, ViT 분류에서 보고된 Mixed > Axial 순서가 뒤집힌다.

논문은 512×512 입력을 근거로 분할 이득이 RoPE의 외삽 성능에서 왔을 수 있다고 본다. 동시에 그림 6처럼 APE가 보간에는 유리하고 외삽에는 불리하다는 점을 들어, RoPE 기반 ViT에서 APE 사용은 목표 과제에 따라 조정해야 한다고 정리한다. 그런데 논문이 외삽 효과의 근거로 든 512 입력 조건에서, 외삽 이득을 줄인다던 APE 병용이 오히려 가장 좋았던 이유는 별도 실험으로 분리되지 않았다. 그래서 이 지침은 APE 병용 여부를 과제마다 직접 비교해 정하라는 의미로 받아들이는 것이 근거에 맞다.

Swin-Mask2Former에서도 RoPE는 분할 성능을 높이며, Mixed는 두 크기에서 RPB보다 각각 +0.9, +0.5 높다. RPB 병용은 일관되지 않다. Swin-S에서는 Axial+RPB가 51.2로 가장 높다. 반면 Swin-B에서는 Axial+RPB가 50.0, Mixed+RPB가 51.4로 RPB 기준선 51.5보다 낮다. 논문도 RPB 병용이 제한된 경우에만 이롭다고 적는다.

## 224 지도학습 백본이라는 실험 범위와 메커니즘 주장의 강도

모든 백본은 ImageNet-1k에서 224×224로 지도학습했다(DeiT-III, Swin 레시피). 검출과 분할은 이 가중치를 받아 백본에만 RoPE를 적용했다. 사전학습 데이터 규모나 학습 방식이 달라져도 Axial·Mixed·병용 설정의 순위가 유지되는지는 이 실험 설계로 판단할 수 없다. Mixed와 Axial의 순서도 과제마다 다르다. 분류에서 논문은 ViT의 경우 모든 해상도에서, Swin의 경우 대부분의 해상도에서 Mixed가 Axial보다 높다고 보고한다. 반면 ViT-L 분할에서는 순서가 바뀌고, Swin 검출에서는 두 변형의 차이가 작으며, Swin-B 분할에서는 두 변형이 52.0으로 같다. 따라서 RoPE-Mixed의 우위는 다중 해상도 분류의 외삽 구간과 DINO-ViTDet 검출에서 가장 분명하고, 분할에서는 백본과 설정에 따라 달라진다고 읽는 것이 실험 조건에 맞는다.

메커니즘에 대한 근거는 정량 결과와 강도가 다르다. 축 방향 주파수가 대각 방향을 표현하지 못한다는 점은 식 (12)에서 대수적으로 따라 나오고, FFT 재구성은 그 차이를 시각적으로 보여 준다. 그러나 그 차이가 정확도 차이를 만든다는 연결은 논문이 주장과 추측으로 제시한 것이다. 어텐션 거리·엔트로피 역시 RoPE 모델에서 함께 관찰된 통계이며, 성능의 원인으로 분리해 검증한 결과는 아니다. 비용 측면에서는 추가 파라미터와 FLOPs가 ViT-B 기준 모두 약 0.01% 수준이다. 따라서 적용할 때 따져야 할 것은 계산량보다 APE·RPB 병용 여부와, 목표 해상도가 학습 해상도보다 큰지 작은지다.
