---
title: "Pixel Recurrent Neural Networks"
seo_title: "PixelRNN 논문 리뷰: 픽셀을 순서대로 예측하는 이미지 생성"
date: 2026-12-08 10:00:00 +0900
permalink: /posts/pixel-recurrent-neural-networks/
categories:
  - AI
  - Paper Review
tags: [paper-review, autoregressive-model, image-generation, lstm, density-estimation]
description: "PixelRNN이 이미지 분포를 RGB 채널 단위 조건부 곱으로 분해하고 Row LSTM·Diagonal BiLSTM·마스크 합성곱·잔차 연결로 계산하는 방식을 정리한다. 이진 MNIST 79.20 nats, CIFAR-10 3.00 bits/dim 결과와 그 비교 조건도 함께 짚는다."
related: [conditional-image-generation-with-pixelcnn-decod, pixelcnn-improving-the-pixelcnn-with-discretized, pixelsnail-an-improved-autoregressive-generative, image-transformer, autoregressive-models-in-vision-a-survey]
paper:
  authors: "Aäron van den Oord, Nal Kalchbrenner, Koray Kavukcuoglu"
  venue: "ICML 2016"
  institutions: ["Google DeepMind"]
  notable_authors: ["Koray Kavukcuoglu", "Aaron van den Oord", "Nal Kalchbrenner"]
---

PixelRNN은 자연 이미지의 결합분포를 조건부 분포의 곱으로 분해한다. 분해 단위는 픽셀 하나의 색 채널 하나다. 각 조건부는 256개 값에 대한 소프트맥스(softmax)로 모델링하므로, 로그우도를 정확히 계산할 수 있는 자기회귀(autoregressive) 생성 모델이 된다. 구성 요소는 세 가지다. 첫째, 2차원 LSTM 상태를 행 단위(Row LSTM) 또는 대각선 단위(Diagonal BiLSTM)로 한 번에 계산하는 두 종류의 층이다. 둘째, RGB 채널 간 조건부 순서를 가중치 마스크로 강제하는 마스크 합성곱(masked convolution)이다. 셋째, LSTM을 12층까지 쌓게 한 잔차 연결(residual connection)이다. 논문은 같은 부품에서 순환을 뺀 PixelCNN도 함께 제안한다. Diagonal BiLSTM은 CIFAR-10 테스트 세트에서 3.00 bits/dim, 이진 MNIST에서 79.20 nats(7층, $h=16$)를 기록했다. 32×32·64×64 ImageNet의 로그우도 기준값도 함께 제시된다.

## 잠재변수 없이 n²개 픽셀의 조건부 곱으로 쓰는 이미지 분포

이미지 밀도 모델은 세 조건을 함께 갖춰야 한다. 표현력이 커야 하고, 우도 계산을 다룰 수 있어야 하며(tractable), 규모를 키울 수 있어야 한다. 논문은 이 세 조건 사이의 트레이드오프에서 출발한다. VAE 같은 확률적 잠재변수 모델은 의미 있는 표현을 추출하는 것이 목표다. 저자들은 이런 모델의 추론 단계가 계산 불가능(intractable)한 경우가 많고, 그것이 성능을 제약할 수 있다고 본다. 다른 갈래로 NADE나 fully visible sigmoid belief network 같은 자기회귀 모델이 있다. 이들은 결합분포를 조건부 분포의 곱으로 쓴다. 이 분해는 결합분포 추정을 시퀀스 문제로 바꾼다. 앞의 픽셀이 모두 주어졌을 때 다음 픽셀을 예측하는 문제다. 다만 픽셀 사이의 비선형·장거리 상관을 담으려면 표현력이 큰 시퀀스 모델이 필요하다. 논문은 그 역할을 RNN에 맡긴다. 직접적인 선행 연구는 Theis & Bethge(2015)의 2차원 LSTM이다. 이 모델은 왼쪽 위 픽셀에서 오른쪽 아래 픽셀로 진행하며, 회색조 이미지와 텍스처에서 좋은 결과를 냈다.

이미지 $\mathbf x$를 $n\times n$ 픽셀로 두고, 행 단위로 펼쳐 1차원 시퀀스 $x_1,\dots,x_{n^2}$로 보면 결합분포는 다음과 같다.

$$
p(\mathbf{x}) = \prod_{i=1}^{n^2} p(x_i \mid x_1, \dots, x_{i-1})
\tag{1}
$$

$x_i$가 조건으로 받는 것은 앞선 행 전체와 같은 행의 왼쪽 픽셀이다(원문 Figure 2 왼쪽). 각 픽셀은 R, G, B 세 값으로 이루어지므로 픽셀 하나의 조건부를 색 순서대로 한 번 더 분해한다.

$$
p(x_{i,R}\mid\mathbf{x}_{<i})\,p(x_{i,G}\mid\mathbf{x}_{<i},x_{i,R})\,p(x_{i,B}\mid\mathbf{x}_{<i},x_{i,R},x_{i,G})
\tag{2}
$$

G는 같은 픽셀의 R을 조건으로 받고, B는 R과 G를 받는다. 따라서 한 픽셀 안의 색끼리도 독립 가정 없이 연결된다. 예측에 쓰는 파라미터는 모든 픽셀 위치가 공유한다.

식 (1)과 (2)에 로그를 취해 전개하면 학습 손실은 조건부 음의 로그우도 $3n^2$개의 합이 된다. 같은 픽셀에서 색 $c$보다 앞선 채널을 $x_{i,<c}$로 쓰면 다음과 같다.

$$
-\log p(\mathbf x) = -\sum_{i=1}^{n^2}\sum_{c\in\{R,G,B\}} \log p\big(x_{i,c}\mid \mathbf x_{<i},\, x_{i,<c}\big)
$$

논문은 학습과 평가에서는 픽셀값 분포를 병렬로 계산하고 이미지 생성만 순차로 진행한다고 명시한다. 학습 때는 조건으로 쓰이는 값이 모두 데이터에 있기 때문에 병렬 계산이 가능하다. 같은 식을 생성 순서로 읽으면 각 조건부가 직전에 뽑힌 값을 조건으로 받는다. 그래서 한 장을 만들려면 $3n^2$개의 조건부 분포에서 차례로 표본을 뽑아야 한다.

## 픽셀값 256개를 범주로 다루는 소프트맥스와 bits/dim 단위

이전 접근(Theis & Bethge, 2015; Uria et al., 2014)은 픽셀값에 연속 분포를 썼다. PixelRNN은 식 (2)의 각 조건부를 소프트맥스 층으로 구현한 다항분포(multinomial)로 둔다. 채널 값 $x_{i,*}$는 256개 값 중 하나를 갖는 이산 변수다. 손실 함수는 원시 픽셀 색값을 그대로 범주로 쓰는 다항 손실이다. 저자들이 드는 이점은 세 가지다. 분포 모양에 대한 사전 가정 없이 임의의 다봉(multimodal) 분포를 표현할 수 있다. 실험에서 학습이 쉬웠고, 연속 분포보다 성능도 좋았다. 연속 분포에서는 확률 질량 일부가 $[0,255]$ 밖에 놓이는 문제가 흔히 생기는데, 이산 분포에는 이 문제가 없다.

이 선택은 범주 사이의 순서 정보를 버린다. 51과 52가 이웃한 값이라는 사실을 모델에 넣지 않으므로, 그 관계는 데이터에서 학습해야 한다. 논문은 이런 사전 정보가 없어도 모델이 예측한 분포가 의미 있는 모양을 띤다고 보고한다. 다봉·비대칭·뾰족함·긴 꼬리 등 여러 형태가 나타난다. 0과 255는 자주 나타나는 값이라 훨씬 높은 확률을 받는 경우가 많다고도 설명한다.

![PixelRNN이 출력한 256-way 소프트맥스 분포 예시](/assets/img/posts/pixel-recurrent-neural-networks/figure6.png){: w="800" }
_그림 1. 모델이 출력한 소프트맥스 분포 예시(원문 Figure 6). 가장 왼쪽은 첫 픽셀의 R 값, 즉 가장 먼저 샘플하는 값의 분포다._

연속 분포와의 직접 비교도 있다. CIFAR-10 검증 세트에서 Row LSTM에 소프트맥스 출력을 쓰면 3.06 bits/dim이었다. 같은 모델에 MCGSM(Mixture of Conditional Gaussian Scale Mixtures, Theis & Bethge, 2015)을 쓰면 3.22 bits/dim이었다.

이산 모델의 로그우도를 밀도 함수를 쓰는 연속 모델과 비교하려면 단위를 맞춰야 한다. 연속 모델은 픽셀값에 실수 노이즈를 더해 역양자화(dequantize)한 데이터로 평가하는 것이 관행이다. $[0,1]$ 구간의 균등 노이즈를 더하면 두 모델의 로그우도를 직접 비교할 수 있다(Theis et al., 2015). 논문은 이산 분포를 조각별 균등(piecewise-uniform) 연속 분포로 해석한다. 각 정수 구간 위에서 값이 일정한 분포다. 이렇게 보면 노이즈를 더한 데이터에서의 로그우도가 원래 이산 데이터에서의 로그우도와 같아진다. 이 등식은 구간 폭이 1이라는 정의에서 바로 나온다. 정수 값 $v$의 확률을 $P(v)$라 두면 다음과 같다.

$$
\tilde p(y) = P(v)\quad (y\in[v,\,v+1)),\qquad \log\tilde p(x+u) = \log P(x)\quad (0\le u<1)
$$

밀도는 질량을 구간 폭으로 나눈 값인데 폭이 1이므로 밀도값과 확률값이 같다. 이미지 전체에서도 한 변이 1인 초입방체 칸의 부피가 1이므로 같은 등식이 성립한다.

보고 단위는 데이터셋마다 다르다. MNIST는 관행대로 nats 단위의 음의 로그우도(NLL)를 쓴다. CIFAR-10과 ImageNet은 bits/dim을 쓴다. 전체 이산 로그우도를 차원 수로 나눈 값이며, CIFAR-10의 차원 수는 32×32×3 = 3072다. $n\times n$ RGB 이미지에서 이 정의를 식으로 쓰면 다음과 같다.

$$
\text{bits/dim} = \frac{-\log_2 p(\mathbf x)}{3n^2}
$$

이 값은 압축 비용으로 읽을 수 있다. 이 모델에 기반한 압축 방식이 RGB 색값 하나를 부호화하는 데 필요한 비트 수다. 실제로는 산술 부호화(arithmetic coding)의 작은 오버헤드가 더해진다. 256개 값에 균등한 분포는 $\log_2 256 = 8$ bits/dim이다. 뒤의 CIFAR-10 결과 표(Table 5) 첫 행인 Uniform Distribution의 8.00과 같은 값이다.

## 한 행씩 내려가는 Row LSTM과 삼각형 수용 영역

Row LSTM은 이미지를 위에서 아래로 한 행씩 처리하는 단방향 층이다. 한 행 전체의 특징을 1차원 합성곱으로 한 번에 계산한다. 논문은 행 방향 합성곱을 쓰는 비슷한 기법이 Stollenga et al.(2015)에 있다고 밝힌다. LSTM의 네 게이트는 두 성분이 함께 결정한다. 입력→상태(input-to-state) 성분과 상태→상태(state-to-state) 순환 성분이다. Row LSTM은 이 둘을 떼어 내 병렬화한다. 입력→상태 성분은 순환에 의존하지 않으므로 2차원 입력 맵 전체에 대해 먼저 계산한다. 이때 행 방향을 따르는 $k\times1$ 합성곱($k\ge3$)을 쓰고, 유효한 문맥만 보도록 마스크를 씌운다. 결과는 $4h\times n\times n$ 텐서다. 위치마다 네 게이트 벡터를 담으며, $h$는 출력 특징 맵 수다. 상태→상태 성분은 한 단계마다 이전 은닉 상태 $\mathbf h_{i-1}$과 셀 상태 $\mathbf c_{i-1}$을 받아 다음 상태를 만든다. 두 상태의 크기는 각각 $h\times n\times 1$이다.

$$
\begin{aligned}
[\mathbf{o}_i, \mathbf{f}_i, \mathbf{i}_i, \mathbf{g}_i] &= \sigma(\mathbf{K}^{ss} \circledast \mathbf{h}_{i-1} + \mathbf{K}^{is} \circledast \mathbf{x}_i) \\
\mathbf{c}_i &= \mathbf{f}_i \odot \mathbf{c}_{i-1} + \mathbf{i}_i \odot \mathbf{g}_i \\
\mathbf{h}_i &= \mathbf{o}_i \odot \tanh(\mathbf{c}_i)
\end{aligned}
\tag{3}
$$

식 (3)의 아래첨자 $i$는 식 (1)과 달리 픽셀이 아니라 행 번호다. $\mathbf x_i$는 입력 맵의 $i$번째 행이다. 입력 게이트를 뜻하는 굵은 $\mathbf i_i$와 행 번호 $i$도 구별해서 읽어야 한다. $\circledast$는 합성곱, $\odot$는 원소별 곱이다. $\mathbf K^{is}$는 입력→상태 커널, $\mathbf K^{ss}$는 상태→상태 커널이다. $\mathbf K^{is}\circledast\mathbf x_i$는 미리 계산해 둔 텐서의 $i$번째 행이다. 출력·망각·입력 게이트 $\mathbf o_i,\mathbf f_i,\mathbf i_i$에서 $\sigma$는 로지스틱 시그모이드이고, 내용 게이트 $\mathbf g_i$에서는 tanh다. 셀 상태 식의 두 항은 역할이 나뉜다. $\mathbf f_i\odot\mathbf c_{i-1}$은 윗행에서 내려온 기억을 얼마나 남길지 정한다. $\mathbf i_i\odot\mathbf g_i$는 현재 행에서 새로 쓸 내용을 정한다.

이 분리 덕분에 순차로 계산해야 하는 합성곱은 $\mathbf K^{ss}\circledast\mathbf h_{i-1}$ 하나뿐이다. 한 단계가 한 행 전체를 갱신하므로 층 하나의 순차 단계 수는 행 수 $n$과 같다. 상태→상태 합성곱에 마스크가 없어도 되는 이유도 이 구조로 설명된다. 이 합성곱이 읽는 $\mathbf h_{i-1}$은 생성이 이미 끝난 윗행에서만 계산된다. 그러므로 윗행의 오른쪽 열 값을 읽어도 생성 순서를 어기지 않는다. 합성곱의 가중치 공유는 한 행 안에서 계산된 특징의 평행이동 불변성을 보장한다. 아래는 잔차 블록 안의 Row LSTM 층 하나를 실행 순서로 푼 것이다. 식 (3), 3.1·3.3절 정의, 학습된 초기 상태(5.2절)를 따랐다.

```text
# X: 층 입력, 2h 채널 × n × n (잔차 블록 기준, 3.3절)
G = masked_conv(X, K_is, 크기 k×1, 마스크 B)        # 4h × n × n, 맵 전체를 한 번에
h_prev, c_prev = 학습된 초기 상태                     # 각 h × n × 1
for i in 1..n:                                        # 행 단위 순차 루프
    pre = conv(h_prev, K_ss, 크기 k×1) + G[:, i, :]   # 상태→상태는 마스크 없음
    o, f, in_g, g = split(pre, 4)                     # 각 h × n
    o, f, in_g = sigmoid(o), sigmoid(f), sigmoid(in_g)
    g = tanh(g)
    c_prev = f ⊙ c_prev + in_g ⊙ g
    h_prev = o ⊙ tanh(c_prev)
    H[:, i, :] = h_prev
Y = X + conv1x1(H)                                    # h → 2h, 색 그룹 구조 유지
```

논문은 이 층이 픽셀 위쪽에서 대략 삼각형 모양의 문맥을 잡는다고 설명하고, $k$가 클수록 문맥이 넓어진다고 적는다. 이 모양은 좌표로 확인할 수 있다. 상태→상태 커널($k=3$)이 이전 행의 같은 열과 좌우 한 칸을 읽는다고 두자. 그러면 행 $i$, 열 $j$의 상태는 행 $i-1$의 열 $j-1\sim j+1$에 의존한다. 이를 거슬러 올라가면 $r$행 위에서는 열 $j-r\sim j+r$까지 닿는다. 위로 갈수록 넓어지는 삼각형이다. 논문은 이 삼각형 수용 영역(receptive field) 때문에 Row LSTM이 사용 가능한 문맥 전체를 담지 못한다고 명시한다.

![세 아키텍처의 입력→상태, 상태→상태 연결 비교](/assets/img/posts/pixel-recurrent-neural-networks/figure4.png){: w="700" }
_그림 2. 원문 Figure 4. 왼쪽부터 PixelCNN, Row LSTM, Diagonal BiLSTM의 입력→상태·상태→상태 연결을 보여 준다. Row LSTM의 삼각형 문맥과 Diagonal BiLSTM의 전체 문맥을 비교할 때 본다._

## skew로 대각선을 한 열에 모으는 Diagonal BiLSTM

Diagonal BiLSTM은 병렬 계산을 유지하면서 사용 가능한 문맥 전체를 담도록 설계되었다. 이미지 크기와 관계없이 성립하는 설계다. 두 방향은 각각 위쪽 한 모서리에서 출발해 아래쪽 반대 모서리까지 대각선 방향으로 훑는다. 한 단계에 대각선 하나 위의 LSTM 상태를 한 번에 계산한다.

대각선을 합성곱으로 처리하기 위해 먼저 입력 맵을 비튼다(skew). 각 행을 바로 윗행보다 한 칸씩 더 밀어 놓으면 $n\times(2n-1)$ 크기의 맵이 된다. skew의 의미는 좌표로 풀면 분명해진다. 0부터 센 $r$행을 오른쪽으로 $r$칸 밀면(그림 3) 원래 좌표 $(r,c)$는 $(r,\,c+r)$로 옮겨진다. 그러면 skew된 맵의 열 $j$에는 $r+c=j$인 픽셀, 즉 원래 이미지의 대각선 하나가 모인다. 따라서 열 단위로 왼쪽에서 오른쪽으로 계산하면 한 단계에 대각선 하나의 상태를 구하게 된다. 열이 $2n-1$개이므로 방향마다 순차 단계도 $2n-1$번이다. 같은 대응에서 이전 열 $j-1$의 이웃은 두 칸이다. $r$행은 원래 $(r,\,c-1)$, 즉 왼쪽 이웃이다. $r-1$행은 원래 $(r-1,\,c)$, 즉 위쪽 이웃이다.

![Diagonal BiLSTM에서 입력 맵을 skew하고 되돌리는 과정](/assets/img/posts/pixel-recurrent-neural-networks/figure3.png){: w="700" }
_그림 3. 원문 Figure 3. 각 행을 한 칸씩 밀어 대각선을 열로 정렬한다. 열 단위 계산이 끝나면 출력 맵을 원래 크기로 되돌린다._

각 방향의 입력→상태 성분은 $1\times1$ 합성곱 $\mathbf K^{is}$이며, 네 게이트에 기여한다. 상태→상태 순환 성분은 커널 크기 2×1의 열 방향(column-wise) 합성곱 $\mathbf K^{ss}$다. 한 단계는 이전 은닉·셀 상태와 입력→상태 기여를 합쳐 식 (3)대로 다음 상태를 만든다. 그림 3 오른쪽의 화살표처럼 두 칸짜리 열 커널은 이전 열의 같은 행과 바로 윗행을 읽는다. 원래 좌표로 옮기면 각 상태는 왼쪽 이웃과 위쪽 이웃의 상태를 받는다. 이 의존이 반복되므로 $(r,c)$의 상태는 $0\sim r$행·$0\sim c$열 영역 전체에 닿는다. 계산이 끝나면 출력 맵에서 밀어 넣었던 위치를 제거해 $n\times n$ 맵으로 되돌린다.

방향이 두 개 필요한 이유도 같은 좌표에서 드러난다. 오른쪽 위 모서리에서 출발하는 방향이 대칭 구조라고 하자. 그 방향의 $(r,c)$ 상태는 오른쪽 이웃 $(r,\,c+1)$과 위쪽 이웃을 받으므로 $0\sim r$행·$c\sim n-1$열 영역에 의존한다. 그런데 같은 행의 오른쪽 픽셀은 생성 순서상 아직 만들어지지 않았다. 그래서 논문은 층이 미래 픽셀을 보지 않도록 오른쪽 방향 출력 맵을 한 행 아래로 밀어 왼쪽 방향 출력 맵에 더한다. 이렇게 밀면 $(r,c)$는 오른쪽 방향의 $(r-1,\,c)$ 상태를 받으므로 $0\sim r-1$행·$c\sim n-1$열만 본다. 여기에 왼쪽 방향이 담는 $0\sim r$행·$0\sim c$열 영역을 합치면 윗행 전체와 같은 행의 왼쪽, 그리고 현재 위치가 된다. 현재 위치를 제외하면 식 (1)의 조건 $x_1,\dots,x_{i-1}$과 일치하고, 현재 위치에서 색 채널 사이의 순서는 다음 절의 마스크가 맡는다.

논문은 전체 의존 영역 외에 다른 이점도 든다. 2×1 커널은 매 단계 최소한의 정보만 처리하므로 계산의 비선형성이 높아진다. 또 수용 영역이 이미 전역이므로 2×1보다 큰 커널은 수용 영역을 더 넓히지 못한다. 그래서 큰 커널은 특별히 쓸모가 없다고 본다.

## R→G→B 순서를 가중치로 강제하는 마스크 A와 B

식 (2)의 색 순서는 마스크 합성곱으로 네트워크 연결에 반영된다. 모든 층에서 위치마다 $h$개 특징을 세 부분으로 나눠 각각 R, G, B에 대응시킨다. 현재 픽셀의 R을 예측할 때는 왼쪽과 위쪽에서 생성된 픽셀만 문맥으로 쓸 수 있다. G를 예측할 때는 거기에 현재 픽셀의 R이 더해지고, B를 예측할 때는 R과 G가 더해진다. 이 의존성만 남기도록 마스크를 씌운다. 대상은 PixelRNN의 입력→상태 합성곱과 그 밖의 순수 합성곱 층이다.

![조건부 문맥, 다중 스케일 문맥, 마스크 합성곱 내부 연결](/assets/img/posts/pixel-recurrent-neural-networks/figure2.png){: w="700" }
_그림 4. 원문 Figure 2. 왼쪽은 현재 픽셀이 조건으로 받는 왼쪽·위쪽 픽셀이고, 가운데는 다중 스케일 구성에서 추가로 조건으로 받는 서브샘플 픽셀(연한 파란색)이다. 오른쪽은 마스크 A와 B에서 R, G, B 채널 사이의 연결이다._

마스크는 두 종류다. 마스크 A는 첫 합성곱 층에만 쓴다. 연결은 이웃 픽셀과 현재 픽셀에서 이미 예측된 색으로 제한된다. 마스크 B는 그 뒤의 모든 입력→상태 합성곱에 쓴다. 마스크 A의 제한을 유지하면서 한 색에서 같은 색으로 가는 연결을 추가로 허용한다. 논문은 구현 방식도 설명한다. 입력→상태 합성곱에서 해당 가중치를 매 업데이트 뒤 0으로 만들면 된다. 비슷한 마스크가 Gregor et al.(2014)과 MADE(Germain et al., 2015)에서도 쓰였다.

두 마스크가 달라야 하는 이유는 정의에서 귀납적으로 따라 나온다. 첫 층의 입력은 실제 픽셀값이다. 그래서 R 출력이 현재 위치의 R 입력에 연결되면 R을 R로 예측하게 된다. 마스크 A를 거친 뒤에는 현재 위치의 R 그룹 특징에 R 예측에 허용된 문맥만 들어 있다. 그러므로 다음 층부터 R→R 연결을 열어도 금지된 정보가 들어오지 않는다. G·B 그룹도 같다.

반대로 같은 위치에서 그룹을 섞는 층이 하나라도 마스크 없이 들어가면 정보가 샌다. B 그룹 특징에는 현재 픽셀의 R과 G가 이미 담겨 있다. 이 특징이 R 그룹으로 흘러가면 R 예측이 현재 픽셀의 실제 R 값을 보게 된다. 따라서 같은 위치의 특징을 섞는 층도 그룹 구조를 지켜야 한다. 잔차 블록에서 특징 수를 되돌리는 $1\times1$ 합성곱이 그런 예다. 뒤의 층 구성 표(Table 1)에서 출력 직전 $1\times1$ 합성곱이 마스크 B로 표기된 것도 이 요구와 맞는다. 상태→상태 합성곱은 사정이 다르다. 현재 위치가 아니라 이전 행(Row LSTM)이나 이전 대각선(Diagonal BiLSTM)의 상태를 읽는다. 미래 위치는 스캔 순서와 한 행 이동으로 차단된다. Table 1에서 상태→상태 합성곱에 마스크가 없는 것은 이 구조와 맞물린다고 해석할 수 있다.

마스크 규칙을 $k\times k$ 커널에 대해 그대로 옮기면 다음과 같다.

```python
def build_mask(k, in_groups, out_groups, mask_type):
    """k×k 마스크 합성곱의 가중치 마스크.
    in_groups[ci], out_groups[co]: 각 채널이 속한 색 그룹 (0=R, 1=G, 2=B)
    반환값 mask[co][ci][y][x]: 0인 위치의 가중치는 매 업데이트 뒤 0으로 되돌린다.
    y, x는 커널 안 위치, 중심 (k//2, k//2)가 현재 픽셀이며 y가 작을수록 위쪽 행이다.
    """
    center = k // 2
    mask = [[[[1] * k for _ in range(k)] for _ in in_groups] for _ in out_groups]
    for co, g_out in enumerate(out_groups):
        for ci, g_in in enumerate(in_groups):
            for y in range(k):
                for x in range(k):
                    if y > center or (y == center and x > center):
                        mask[co][ci][y][x] = 0      # 아래 행, 같은 행의 오른쪽
                    elif y == center and x == center:
                        ok = g_in < g_out if mask_type == "A" else g_in <= g_out
                        if not ok:
                            mask[co][ci][y][x] = 0  # 현재 픽셀에서 아직 허용되지 않은 색
    return mask
```

첫 층(7×7, 마스크 A)의 입력 채널은 이미지의 R, G, B 세 값이다. $1\times1$ 커널에서는 공간 조건이 사라지고 중심의 색 규칙만 남는다. 그래서 Diagonal BiLSTM의 $1\times1$ 입력→상태 합성곱에도 마스크 B가 붙는다. Row LSTM의 입력→상태 합성곱은 한 행 안의 연산이다. 그래서 같은 행 오른쪽을 지우는 부분과 중심의 색 규칙만 적용된다.

그룹 분할에는 구현상 주의할 점이 하나 있다. 실험 설정의 $h=128$과 $h=512$는 3으로 나누어떨어지지 않는다. 구현할 때는 세 그룹의 크기를 정하는 규칙을 따로 정하고, 모든 층에서 같은 배치를 유지해야 한다.

## LSTM 12층을 쌓기 위한 2h→h→2h 잔차 블록

PixelRNN은 LSTM 층을 최대 12개까지 쌓는다. 한 LSTM 층에서 다음 층으로 잔차 연결(He et al., 2015)을 두는데, 목적은 두 가지다. 수렴 속도를 높이고, 신호를 네트워크 안에서 더 직접 전달하는 것이다. 블록 안에서 특징 수는 다음과 같이 바뀐다. LSTM 층의 입력 맵은 위치마다 $2h$개 특징을 갖는다. 입력→상태 성분이 게이트마다 $h$개 특징을 만들면서 특징 수가 준다. 순환 층을 거친 출력은 $1\times1$ 합성곱으로 다시 $2h$개로 늘린 뒤 입력 맵에 더한다. 3.3절의 정의를 식으로 옮기면 다음과 같다.

$$
\mathbf Y=\mathbf X+\mathbf W\circledast\mathrm{LSTM}(\mathbf X)
$$

여기서 $\mathbf W$는 $h\to2h$의 $1\times1$ 커널이다. 덧셈은 같은 채널끼리 이루어진다. 따라서 $\mathbf X$와 $\mathbf W\circledast\mathrm{LSTM}(\mathbf X)$의 R, G, B 그룹 배치가 서로 맞아야 앞 절의 마스크 조건이 유지된다.

저자들은 이 방식을 깊이 방향으로 게이트를 두는 기존 방법과 비교한다. Grid LSTM(Kalchbrenner et al., 2015)과 Highway LSTM(Zhang et al., 2016)이 여기에 해당한다. 잔차 연결은 이들과 관련되지만 추가 게이트가 필요 없다는 장점이 있다. 잔차 연결과 별개로 학습 가능한 스킵 연결(skip connection)도 쓸 수 있다. 각 층에서 출력으로 바로 가는 연결이다.

![PixelCNN과 PixelRNN의 잔차 블록 구조](/assets/img/posts/pixel-recurrent-neural-networks/figure5.png){: w="600" }
_그림 5. 원문 Figure 5. 왼쪽 PixelCNN 블록은 2h 입력을 ReLU - 1x1 Conv(h), ReLU - 3x3 Conv(h), ReLU - 1x1 Conv(2h) 순으로 거친 뒤 입력에 더한다. 오른쪽 PixelRNN 블록은 LSTM을 거치며 특징 수가 2h에서 h로 줄었다가 1×1 합성곱으로 다시 2h가 된 뒤 입력에 더해진다._

12층 CIFAR-10 Row LSTM에서 두 연결을 각각 켜고 끈 결과는 다음과 같다(원문 Table 2, 검증 세트, bits/dim).

| | 스킵 연결 없음 | 스킵 연결 |
|---|---|---|
| 잔차 연결 없음 | 3.22 | 3.09 |
| 잔차 연결 | 3.07 | 3.06 |

두 연결 중 하나만 있어도 둘 다 없는 경우(3.22)보다 낮아진다. 둘을 함께 쓴 3.06은 잔차 연결만 쓴 3.07과 거의 같다. 저자들은 잔차 연결이 스킵 연결만큼 효과적이며, 둘을 함께 써도 이점이 유지된다고 정리한다.

잔차·스킵 연결을 모두 쓴 Row LSTM의 깊이별 결과는 다음과 같다(원문 Table 3, CIFAR-10 검증 세트, bits/dim).

| 층 수 | 1 | 2 | 3 | 6 | 9 | 12 |
|---|---|---|---|---|---|---|
| NLL | 3.30 | 3.20 | 3.17 | 3.09 | 3.08 | 3.06 |

시험한 12층까지는 깊을수록 NLL이 낮아졌다. 다만 6층의 3.09 이후로는 9층 3.08, 12층 3.06으로 변화가 작다. 깊이별 곡선은 두 연결을 모두 쓴 조건에서만 제시된다. 따라서 이 표로 판단할 수 없는 부분이 둘 있다. 연결이 없을 때 깊이에 따라 성능이 어떻게 변하는지, 그리고 12층보다 깊으면 어떻게 되는지다.

## 순환 상태 없이 마스크 합성곱을 쌓은 PixelCNN과 세 네트워크의 층 구성

Row LSTM과 Diagonal BiLSTM은 수용 영역 안에서 의존 범위가 제한되지 않을 수 있다. 그 대가로 상태를 순차적으로 계산해야 한다. PixelCNN은 수용 영역을 크게 하되 유한하게 두는 방식으로 이 비용을 피한다. 해상도를 유지하는 표준 합성곱 층을 풀링 없이 쌓고, 마스크로 미래 문맥을 가린다. 그러면 모든 픽셀 위치의 특징을 한 번에 계산해 위치마다 조건부 분포를 출력할 수 있다. 실험에 쓴 PixelCNN은 15층이며, 논문은 이를 가장 빠른 구조로 소개한다. 이 병렬화 이점은 학습과 테스트 이미지 평가에만 해당한다. 표본을 뽑을 때는 생성된 픽셀을 다시 네트워크 입력으로 넣어야 하기 때문이다. PixelCNN도 앞에서 본 순차 샘플링을 그대로 거친다.

세 네트워크는 첫 층과 출력 쪽을 공유하고, 잔차 블록 안의 핵심 층만 다르다(원문 Table 1; i-s는 입력→상태, s-s는 상태→상태 합성곱).

| 위치 | PixelCNN | Row LSTM | Diagonal BiLSTM |
|---|---|---|---|
| 첫 층 | 7 × 7 conv, mask A | 7 × 7 conv, mask A | 7 × 7 conv, mask A |
| 여러 잔차 블록의 핵심 층 | Conv 3 × 3, mask B | i-s: 3 × 1 mask B<br>s-s: 3 × 1 no mask | i-s: 1 × 1 mask B<br>s-s: 1 × 2 no mask |
| 출력 전 | ReLU 뒤 1 × 1 conv, mask B (2층) | 같음 | 같음 |
| 출력 | RGB 색마다 256-way softmax (자연 이미지) 또는 sigmoid (MNIST) | 같음 | 같음 |

맨 위 특징 맵은 ReLU와 $1\times1$ 합성곱으로 된 두 층을 거친다. 이 두 층의 특징 맵 수는 CIFAR-10과 ImageNet에서 1024, MNIST에서 32다. 4절은 잔차 연결과 층→출력 연결을 세 네트워크 모두에 쓴다고 적는다. 예외는 64×64 ImageNet용 4층 Row LSTM 하나로, 잔차 연결을 쓰지 않는다. 이진 MNIST에서는 출력이 소프트맥스 대신 시그모이드다.

Diagonal BiLSTM의 상태→상태 커널은 표기가 두 가지다. 3.2절 본문은 2×1, Table 1은 1×2로 적는다. 두 표기 모두 이전 열에 적용하는 원소 두 개짜리 열 방향 커널을 가리키는 것으로 읽힌다. 다만 축 순서가 다르게 적혀 있으므로, 구현할 때는 skew된 맵의 어느 축을 따라 합성곱하는지 확인해야 한다.

## s×s 이미지를 먼저 생성하는 Multi-Scale PixelRNN

Multi-Scale PixelRNN은 비조건부 PixelRNN 하나와 조건부 PixelRNN 하나 이상으로 이루어진다. 비조건부 네트워크는 원본 이미지에서 서브샘플한 더 작은 $s\times s$ 이미지를 보통 방식으로 생성한다. 조건부 네트워크는 이 $s\times s$ 이미지를 추가 입력으로 받아 더 큰 $n\times n$ 이미지를 생성한다(원문 Figure 2 가운데).

조건부 네트워크는 표준 PixelRNN과 비슷하지만, 각 층이 업샘플한 $s\times s$ 이미지로 편향된다. 먼저 디컨볼루션(deconvolution) 층을 포함한 합성곱 네트워크가 $c\times n\times n$ 특징 맵 $\mathbf U$를 만든다. $c$는 업샘플링 네트워크의 출력 특징 수다. 이어 조건부 PixelRNN의 각 층마다 마스크 없는 $1\times1$ 합성곱으로 $\mathbf U$를 $4h\times n\times n$ 맵으로 바꾸고, 그 층의 입력→상태 맵에 더한다. 이 $1\times1$ 커널을 $\mathbf V$라 두고 식 (3)에 편향 과정을 넣어 보자. 맵 전체에서 $\mathbf K^{is}\circledast\mathbf X$가 $\mathbf K^{is}\circledast\mathbf X+\mathbf V\circledast\mathbf U$로 바뀌고, 상태→상태 순환과 게이트 식은 그대로다. $\mathbf U$는 $s\times s$ 이미지에서만 계산되는데, 이 이미지는 $n\times n$ 생성이 시작되기 전에 이미 정해져 있다. 그래서 이 경로에는 생성 순서를 지키기 위한 마스크가 필요 없다고 해석할 수 있다.

4절은 Multi-Scale PixelRNN을 실험에 쓴 네 가지 네트워크 중 하나로 꼽지만, $s$나 $c$ 같은 설정값은 제시하지 않는다. Table 6에도 별도 행이 없다. 이 구성의 효과에 대한 근거는 원문 Figure 8과 그 캡션이다. Figure 8은 64×64 ImageNet 표본을 다중 스케일 조건 유무로 비교한다. 캡션에 따르면 64×64로 학습한 단일 스케일 모델은 32×32 모델보다 전역 구조를 덜 잡고, 다중 스케일 모델은 이 문제를 해결하는 것으로 보인다. 두 모델의 로그우도는 비슷하지만 오른쪽 표본이 전역적으로 더 일관돼 보인다는 것이 캡션의 판단이다. 이 관찰은 로그우도만으로는 전역 일관성의 차이가 드러나지 않는다는 뜻으로 읽을 수 있다.

![64×64 ImageNet 단일 스케일 모델과 다중 스케일 모델의 표본](/assets/img/posts/pixel-recurrent-neural-networks/figure8.jpg){: w="800" }
_그림 6. 원문 Figure 8. 왼쪽은 단일 스케일 모델, 오른쪽은 다중 스케일 모델의 64×64 ImageNet 표본이다. 다중 스케일 구성의 효과는 이 정성적 비교로 제시된다._

## 이진 MNIST 79.20 nats와 CIFAR-10 3.00 bits/dim의 비교 조건

모델은 Torch로 GPU에서 학습했다. 시도한 업데이트 규칙 중 RMSProp의 수렴 성능이 가장 좋아 모든 실험에 썼다. 학습률 스케줄은 데이터셋마다 빠른 수렴이 가능한 가장 높은 값으로 수동 설정했으며, 구체적인 값은 제시되지 않는다. MNIST와 CIFAR-10에서는 배치 16을 썼다. 저자들은 작은 배치가 정규화 효과를 내는 것으로 보인다고 적는다. ImageNet에서는 GPU 메모리가 허용하는 최대 배치를 썼다. 전처리는 입력 이미지의 스케일 조정과 중심화뿐이며, 데이터 증강은 하지 않았다. 모든 PixelRNN은 순환 상태의 초기값을 학습한다. 데이터셋별 구성은 다음과 같다.

| 데이터셋 | 모델 | 층 수 | h | 배치 | 출력 전 1×1 층 특징 맵 |
|---|---|---|---|---|---|
| 이진 MNIST | Diagonal BiLSTM | 7 | 16 | 16 | 32 |
| CIFAR-10 | Row LSTM, Diagonal BiLSTM | 12 | 128 | 16 | 1024 |
| CIFAR-10 | PixelCNN | 15 | 128 | 16 | 1024 |
| ImageNet 32×32 | Row LSTM | 12 | 384 | 64 | 1024 |
| ImageNet 64×64 | Row LSTM (잔차 연결 없음) | 4 | 512 | 32 | 1024 |

MNIST는 저자들이 목표로 둔 자연 이미지가 아니다. 그래도 sanity check로 유용하고 비교할 선행 결과가 많다. 그래서 이진화 버전(Salakhutdinov & Murray, 2008)으로 평가했다(원문 Table 4, 테스트 세트 NLL, nats).

| 모델 | NLL Test |
|---|---|
| DBM 2hl | ≈84.62 |
| DBN 2hl | ≈84.55 |
| NADE | 88.33 |
| EoNADE 2hl (128 orderings) | 85.10 |
| EoNADE-5 2hl (128 orderings) | 84.68 |
| DLGM | ≈86.60 |
| DLGM 8 leapfrog steps | ≈85.51 |
| DARN 1hl | ≈84.13 |
| MADE 2hl (32 masks) | 86.64 |
| DRAW | ≤80.97 |
| PixelCNN | 81.30 |
| Row LSTM | 80.54 |
| Diagonal BiLSTM (1 layer, h = 32) | 80.75 |
| Diagonal BiLSTM (7 layers, h = 16) | 79.20 |

7층 Diagonal BiLSTM의 79.20 nats가 표에서 가장 낮다. 저자들은 이를 알려진 범위에서 MNIST 최고 결과로 보고한다. 표에서 가장 가까운 기존 값은 DRAW의 ≤80.97이다. 이 값은 NLL이 80.97 이하라는 상한이므로, DRAW 행과의 비교는 상한값과의 비교다. 4절이 MNIST 설정으로 명시한 것은 7층, h = 16 Diagonal BiLSTM뿐이다. Table 4의 PixelCNN·Row LSTM 행에는 층 수와 h가 표기되어 있지 않다.

CIFAR-10 결과는 다음과 같다(원문 Table 5, 테스트 세트 bits/dim, 괄호는 학습 세트).

| 모델 | NLL Test (Train) |
|---|---|
| Uniform Distribution | 8.00 |
| Multivariate Gaussian | 4.70 |
| NICE | 4.48 |
| Deep Diffusion | 4.20 |
| Deep GMMs | 4.00 |
| RIDE | 3.47 |
| PixelCNN | 3.14 (3.08) |
| Row LSTM | 3.07 (3.00) |
| Diagonal BiLSTM | 3.00 (2.93) |

기존 모델 중 가장 낮은 값은 RIDE의 3.47이다. 이 값의 출처는 Theis & Bethge(2015)와의 개인 교신(personal communication)으로 표기되어 있다. 제안한 세 모델은 모두 이보다 낮다. 제안 모델 안에서는 Diagonal BiLSTM, Row LSTM, PixelCNN 순으로 좋다. 저자들은 이 순서가 수용 영역 크기와 일치한다고 지적한다. Diagonal BiLSTM은 전역 시야를, Row LSTM은 일부가 가려진 시야를 갖고, PixelCNN은 문맥에서 가장 적은 픽셀을 본다. 저자들은 이 결과가 큰 수용 영역을 효과적으로 잡는 것이 중요함을 시사한다고 해석한다. 다만 세 모델은 수용 영역만 다른 것이 아니다. 층 종류가 다르고, PixelCNN은 층 수도 다르다(15층 대 12층). 그래서 이 관계는 상관에 대한 관찰로 읽는 것이 정확하다. 세 모델 모두 학습 세트 값이 테스트 값보다 약간 낮다.

ImageNet(ILSVRC)에 대해서는 비교할 공개 로그우도 결과가 없다는 것이 저자들의 판단이다. 대신 기준값으로 다음을 제시한다(원문 Table 6, bits/dim, 괄호는 학습 세트).

| 이미지 크기 | NLL Validation (Train) |
|---|---|
| 32x32 | 3.86 (3.83) |
| 64x64 | 3.63 (3.57) |

두 행은 해상도만 다른 것이 아니다. 모델 구성(12층 h = 384 대 4층 h = 512, 잔차 연결 유무)과 배치 크기도 다르다. 그래서 두 수치의 차이를 해상도 효과로 바로 읽기는 어렵다. 저자들은 ImageNet에서 현재 모델이 과적합하지 않는 것으로 보인다고 적는다. 모델 크기와 깊이를 키울수록 검증 성능이 좋아졌다는 것이 근거다.

![CIFAR-10과 32×32 ImageNet으로 학습한 모델의 표본](/assets/img/posts/pixel-recurrent-neural-networks/figure7.png){: w="800" }
_그림 7. 원문 Figure 7. 왼쪽은 CIFAR-10으로 학습한 Diagonal BiLSTM, 오른쪽은 32×32 ImageNet으로 학습한 모델의 표본이다._

표본에 대해 저자들은 두 모델 모두 국소 공간 의존성을 비교적 잘 잡는다고 본다. ImageNet 모델은 더 전역적인 구조를 잘 잡는 것으로 보인다. 저자들은 그 차이를 ImageNet 모델이 더 크고 훨씬 많은 데이터로 학습했다는 점으로 설명한다. 그러나 모델 크기와 데이터 양이 함께 달라, 두 요인 각각의 기여는 이 비교로 분리되지 않는다. 원문 Figure 9는 32×32 ImageNet 모델로 가려진 이미지를 완성한 결과이며, 완성 결과가 다양하게 나온다. 저자들은 로그우도 손실이 엔트로피가 높은 모델을 장려하기 때문이라고 설명한다.

## 다운샘플링·64×64 구성·순차 계산이 제한하는 결론의 범위

데이터셋 사이의 bits/dim 비교는 전처리에 좌우된다. 저자들은 ImageNet 이미지가 CIFAR-10보다 압축하기 어렵다고 보고 두 가지 이유를 든다. 첫째, ImageNet의 이미지가 더 다양하다. 둘째, CIFAR-10은 이들이 ImageNet에 쓴 것과 다른 알고리즘으로 축소되었을 가능성이 크다. ImageNet 이미지는 덜 흐릿해서 이웃 픽셀 간 상관이 약하고, 그만큼 예측이 어렵다는 설명이다. 다운샘플링 방식은 압축 성능에 영향을 줄 수 있다. 그래서 저자들은 사용한 축소 이미지를 공개하겠다고 밝힌다. Table 6의 값을 다른 ImageNet 축소본에서 얻은 수치와 비교하려면 다운샘플링 방식부터 맞춰야 한다.

64×64 결과는 다른 실험과 조건이 다르다. Table 6의 64×64 모델은 잔차 연결이 없는 4층 Row LSTM이다. Table 2·3에서 확인한 잔차 연결과 깊이의 효과는 이보다 낮은 해상도의 CIFAR-10에서 얻은 것이다. 이 효과가 64×64에서 어떻게 나타나는지는 이 실험으로 확인되지 않는다. 단일 스케일 64×64 모델이 전역 구조를 덜 잡는 문제도 표본에 대한 정성적 판단으로 제시된다. 다중 스케일 모델의 개선 역시 마찬가지다.

저자들은 현재 모델 크기를 묶는 주된 제약으로 계산 시간과 GPU 메모리를 꼽는다. GPU 메모리는 ImageNet 배치 크기를 정한 기준이기도 했다. 계산 시간이 드는 위치는 앞 절들의 구조에서 짚을 수 있다. 층 하나의 순차 단계 수는 Row LSTM이 $n$, Diagonal BiLSTM이 방향마다 $2n-1$이다. 논문이 가장 빠른 구조로 소개하는 PixelCNN에는 이 층 내부 순차 계산이 없다. 생성 단계에서는 세 모델 모두 $3n^2$번의 순차 샘플링을 거친다. 이 단계 수는 실측 시간이 아니라 구조에서 따라 나오는 값이다.

결론에서 저자들은 더 많은 계산과 더 큰 모델이 결과를 더 개선할 가능성이 높다고 전망한다. 근거는 두 가지다. 모델이 커질수록 성능이 좋아졌고, 학습 데이터가 사실상 무한하다. 그런데 이 관찰은 시험한 구성 안에서 나온 것이다. LSTM 층은 최대 12층까지 시험했다. ImageNet 모델은 32×32가 12층 h = 384, 64×64가 4층 h = 512였고, PixelCNN은 15층 h = 128이었다. 이 구성을 넘어서는 모델에서의 개선은 논문에서 검증되지 않은 전망이다.
