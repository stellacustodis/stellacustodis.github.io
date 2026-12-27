---
title: "Curricular Contrastive Regularization for Physics-aware Single Image Dehazing"
seo_title: "C2PNet 논문 리뷰: 대비 정규화로 단일 이미지 안개 제거"
date: 2026-12-19 10:00:00 +0900
permalink: /posts/curricular-contrastive-regularization-for-physic/
categories:
  - AI
  - Paper Review
tags: [paper-review, image-dehazing, contrastive-learning, curriculum-learning, image-restoration]
description: "같은 장면의 흐린 입력과 기존 복원 모델의 결과를 음성으로 쓰고 에폭마다 난이도별 가중치를 바꾸는 대비 정규화, 그리고 대기광과 투과 지도를 서로 다른 분기로 근사하는 PDU를 결합한 C2PNet을 식과 실험 표 중심으로 정리한다."
related: [allweathernet-unified-image-enhancement-for-auto, diffusion-models-for-image-restoration-and-enhan, contrastive-learning-for-unpaired-image-to-image]
paper:
  authors: "Yu Zheng, Jiahui Zhan, Shengfeng He, Junyu Dong, Yong Du"
  venue: "CVPR 2023"
  institutions: ["Ocean University of China", "Singapore Management University"]
  code: "https://github.com/YuZheng9/C2PNet"
---

C2PNet은 단일 이미지 안개 제거(single image dehazing)에 두 가지 변경을 적용한다. 첫째, 대비 정규화(contrastive regularization)의 음성 샘플을 같은 장면의 흐린 입력과 다른 복원 모델의 결과로 바꾼다. 음성마다 학습 난이도가 다르므로, 에폭 단위로 가중치를 재조정하는 커리큘럼 학습(curriculum learning)으로 이를 다룬다. 둘째, 대기 산란 모델(atmospheric scattering model)을 특징 공간에서 다시 쓰고, 대기광과 투과 지도를 서로 다른 분기로 근사하는 PDU(physics-aware dual-branch unit)를 FFA-Net 계열 백본에 넣는다. 저자들은 SOTS-indoor에서 PSNR 42.56 dB를 보고하고, 정규화만 떼어 다른 다섯 개 복원 네트워크에 붙인 결과도 함께 제시한다.

## 다른 장면의 흐린 이미지를 음성으로 쓰는 CR의 느슨한 하한

안개 제거는 흐린 이미지 한 장에서 맑은 이미지를 복원해야 하는데, 투과 지도(transmission map)와 대기광(atmospheric light)이 모두 미지수라서 불량조건(ill-posed) 문제가 된다. 물리 모델을 쓰지 않는 복원 네트워크는 보통 예측과 정답 사이의 L1/L2 거리를 맞추고, 여러 정규화를 더해 해 공간을 좁힌다. Wu 등 [40]의 대비 정규화(CR)는 여기에 음성 이미지의 정보를 해 공간의 하한(lower bound)으로 추가했고, 논문의 Table 1에서는 AECR-Net이라는 이름으로 비교된다. CR은 네트워크 출력을 앵커(anchor), 정답을 양성(positive), 흐린 이미지들을 음성(negative)으로 두고, 사전학습 VGG-19의 특징 공간에서 앵커를 양성 쪽으로 당기며 음성에서 밀어낸다.

$$
R=\sum_{i=1}^{n}\xi_i\,\frac{\|V_i(J)-V_i(f(I,\theta))\|_1}{\sum_{q=1}^{r}\|V_i(U_q)-V_i(f(I,\theta))\|_1+E_i} \tag{8}
$$

$f(\cdot,\theta)$는 파라미터 $\theta$를 가진 복원 네트워크이고, $I$는 흐린 입력, $J$는 정답 맑은 이미지다. $V_i(\cdot)$는 사전학습 VGG-19의 $i$번째 은닉 특징을, $\{\xi_i\}$는 층별 가중치를 뜻한다. 분모의 $E_i=\|V_i(I)-V_i(f(I,\theta))\|_1$은 같은 장면의 흐린 입력까지의 거리다. $\{U_q\}_{q=1}^{r}$은 양성과 내용이 다른 장면의 흐린 이미지 $r$개다. 분자는 앵커–양성 거리이고, 분모는 앵커–음성 거리의 합이다. 따라서 이 비율을 줄이려면 앵커가 양성에는 가까워지고 음성에서는 멀어져야 한다. CR 연구는 음성을 늘릴수록 다양한 열화 패턴이 단서로 들어와 성능이 좋아진다고 보였다.

논문이 지적하는 문제는 $U_q$의 내용이 양성과 다르다는 점이다. 임베딩이 양성에서 너무 멀리 떨어져 있으면 음성이 만드는 하한이 느슨해지고, 해 공간이 충분히 조여지지 않는다(under-constricted). 논문은 대안으로 consensual 대비 공간(consensual contrastive space)을 정의한다. 양성과 내용이 같고 안개 분포만 다른 음성들의 공간이다. 이 공간의 음성은 흐린 입력과 다른 기존 방법의 복원 결과로 쉽게 모을 수 있다. 음성 사이의 차이가 다른 의미 내용보다 안개나 안개 잔여물과 관련되므로, 이 음성들은 non-consensual 음성보다 양성에 가까울 수 있다.

가까운 음성에는 대가가 따른다. 음성의 임베딩이 양성과 너무 가까우면, 그 음성이 앵커를 미는 힘이 양성이 당기는 힘을 상쇄할 수 있다. 저자들은 이 때문에 앵커가 양성 쪽으로 움직이기 어려워지고, 특히 학습 초반에 영향이 크다고 설명한다.

## 같은 장면 음성의 난이도별 PSNR: hard는 돕고 ultra-hard 단독은 해친다

논문의 Figure 1은 FFA-Net 기준선(36.39 dB)과 SOTS-indoor 평가로 이 딜레마를 확인한다. 흐린 입력은 easy(E) 음성으로 둔다. 다른 방법의 복원 결과는 PSNR이 30을 넘으면 ultra-hard(U), 넘지 않으면 hard(H)로 나눈다. 저자들은 이 기준이 거친(coarse) 구분이라고 밝힌다.

음성을 하나만 쓰면 hard가 38.19 dB로 가장 높고, easy는 37.89 dB다. ultra-hard는 33.96 dB로 기준선보다도 낮다. 여러 음성에 같은 가중치를 주면 E:H:U = 1:1:1이 38.68 dB로 가장 높고, 1:2:0이 38.57 dB, 1:0:2가 38.25 dB다. 각주에 따르면 easy 음성이 없는(E=0) 다중 음성 조합은 성능이 크게 떨어져 그림에서 뺐다. 저자들은 결과를 두 가지로 정리한다. 가까운 음성은 성능을 높일 수 있지만, 학습 난이도 때문에 가까울수록 좋지는 않다. 그리고 난이도가 다른 음성은 모두 학습에 기여한다. 이 정리가 학습 중에 consensual 음성을 어떻게 배치할지를 다루는 동기가 된다.

같은 수치에서 한 가지를 더 읽을 수 있다. ultra-hard 단독(33.96 dB)은 기준선 아래지만, easy 하나와 ultra-hard 둘을 쓴 1:0:2 조합은 38.25 dB로 기준선과 easy 단독(37.89 dB)보다 높다. 이 실험에서는 easy 음성이 함께 있을 때 ultra-hard 음성이 성능을 기준선 아래로 끌어내리지 않았고, 이는 뒤에서 easy 음성에 가장 큰 가중치를 고정하는 설계와 같은 방향이다. 이 실험 전체는 FFA-Net 백본, SOTS-indoor, PSNR 30 고정 임계값이라는 한 조건에서 얻은 결과다.

![난이도별 consensual 음성 조합의 SOTS-indoor PSNR과 consensual·non-consensual 공간 비교](/assets/img/posts/curricular-contrastive-regularization-for-physic/figure1.png){: w="700" }
_그림 1. (논문 Figure 1) 위: FFA-Net에 easy·hard·ultra-hard 음성을 조합해 붙였을 때의 PSNR. 아래: 같은 장면 음성(consensual)과 다른 장면 음성(non-consensual)의 위치 관계_

## 대기 산란 모델을 특징 공간에서 다시 쓴 식 (1)~(5)

전통적인 방법은 다크 채널 사전(dark channel prior) 같은 수작업 사전에 기댔다. DehazeNet [4] 같은 초기 학습 기반 방법은 투과 지도와 대기광을 원 영상 공간(raw space)에서 예측한 뒤 물리 모델로 맑은 이미지를 얻었고, 논문은 이 방식에서 추정 오차가 누적된다고 본다. FFA-Net, DeHamer 같은 데이터 기반 방법은 안개 형성 물리를 고려하지 않는다. 특징 공간에 물리 모델을 넣은 선행 연구로 논문이 드는 것은 PFDN [11]의 FDU(feature dehazing unit) 하나뿐이다. FDU는 대기광과 투과 지도에 대응하는 특징을 공유된 구조 하나로 예측한다. 논문은 이 공유 구조의 문제를 지적한다. 대기광은 보통 균일(homogeneous)하다고 가정되지만 투과 지도는 균일하지 않으므로, 두 특징을 같은 방식으로 근사할 수 없다는 것이다.

출발점은 대기 산란 모델 $I(x)=T(x)J(x)+(1-T(x))A$다. $T$는 투과 지도, $A$는 대기광, $x$는 픽셀 인덱스다. 이 식을 맑은 이미지 $J$에 대해 풀면 다음과 같다.

$$
J(x)=I(x)\frac{1}{T(x)}+A\left(1-\frac{1}{T(x)}\right)=I(x)\frac{1}{T(x)}+A-A\frac{1}{T(x)} \tag{1}
$$

여기에 특징 추출 커널 $k$를 합성곱($\circledast$)한다. 합성곱은 선형이므로 각 항에 분배된다. $\odot$는 아다마르 곱이다.

$$
k\circledast J=k\circledast\left(I\odot\frac{1}{T}\right)+k\circledast A-k\circledast\left(A\odot\frac{1}{T}\right) \tag{2}
$$

$k, J, I, A, \frac{1}{T}$를 행렬·벡터 형태 $\boldsymbol{K}, \boldsymbol{J}, \boldsymbol{I}, \boldsymbol{A}, \boldsymbol{D}$로 바꾸면 식 (3)이 된다. 합성곱은 행렬 $\boldsymbol{K}$로 표현된다. $\frac{1}{T}$와의 원소별 곱은 대각 행렬 $\boldsymbol{D}$로 표현되며, $\boldsymbol{D}$의 대각 성분은 $\frac{1}{T}$를 벡터화한 것이다.

$$
\boldsymbol{K}\boldsymbol{J}=\boldsymbol{K}\boldsymbol{D}\boldsymbol{I}+\boldsymbol{K}\boldsymbol{A}-\boldsymbol{K}\boldsymbol{D}\boldsymbol{A} \tag{3}
$$

핵심 단계는 $\boldsymbol{K}\boldsymbol{D}$를 $\boldsymbol{Q}\boldsymbol{K}$로 분해하는 것이다. 논문의 논거는 다음과 같다. $\boldsymbol{K}, \boldsymbol{D}, \boldsymbol{Q}$가 모두 미지수이므로, 이 분해는 미정(underdetermined) 연립방정식을 푸는 일에 해당한다. 따라서 $\boldsymbol{Q}$가 존재한다.

$$
\boldsymbol{K}\boldsymbol{J}=\boldsymbol{Q}(\boldsymbol{K}\boldsymbol{I})+\boldsymbol{K}\boldsymbol{A}-\boldsymbol{Q}(\boldsymbol{K}\boldsymbol{A}) \tag{4}
$$

식 (3)에 $\boldsymbol{K}\boldsymbol{D}=\boldsymbol{Q}\boldsymbol{K}$를 대입하면 $\boldsymbol{K}\boldsymbol{D}\boldsymbol{I}=\boldsymbol{Q}(\boldsymbol{K}\boldsymbol{I})$, $\boldsymbol{K}\boldsymbol{D}\boldsymbol{A}=\boldsymbol{Q}(\boldsymbol{K}\boldsymbol{A})$가 되어 식 (4)가 나온다. 이 치환으로 원 영상 쪽에 곱해지던 $\boldsymbol{D}$가 사라지고, 우변은 흐린 이미지의 특징 $\boldsymbol{K}\boldsymbol{I}$와 대기광 특징 $\boldsymbol{K}\boldsymbol{A}$에 $\boldsymbol{Q}$가 작용하는 형태가 된다. 그래서 이 식을 네트워크 안의 특징 연산으로 옮길 수 있다.

논문은 $\boldsymbol{K}\boldsymbol{I}$와 $\boldsymbol{K}\boldsymbol{J}$를 각각 흐린 이미지와 그에 대응하는 맑은 이미지의 추출 특징으로 보고, $\boldsymbol{K}\boldsymbol{A}$의 근사를 $\tilde{\boldsymbol{A}}$로, 투과 지도와 연관된 $\boldsymbol{Q}$의 근사를 $\tilde{\boldsymbol{t}}$로 둔다. 식 (5)에서 $\boldsymbol{K}\boldsymbol{I}$ 자리에는 유닛의 입력 특징 $\boldsymbol{M}$이, $\boldsymbol{K}\boldsymbol{J}$ 자리에는 출력 특징 $\tilde{\boldsymbol{J}}$가 들어간다. 여기에 $\tilde{\boldsymbol{t}}$의 채널 수가 $\boldsymbol{M}$과 같다는 가정을 더하면 다음 식을 얻는다.

$$
\tilde{\boldsymbol{J}}=\boldsymbol{M}\odot\tilde{\boldsymbol{t}}+\tilde{\boldsymbol{A}}-\tilde{\boldsymbol{A}}\odot\tilde{\boldsymbol{t}}=\boldsymbol{M}\odot\tilde{\boldsymbol{t}}+\tilde{\boldsymbol{A}}(\mathbf{1}-\tilde{\boldsymbol{t}}) \tag{5}
$$

$\mathbf{1}$은 모든 원소가 1인 행렬이다. 식 (4)와 (5)를 나란히 놓으면 구현상 의미가 세 가지 드러난다.

- 식 (4)에서 일반 행렬 $\boldsymbol{Q}$가 곱해지던 자리에, 식 (5)는 원소별 곱 $\boldsymbol{M}\odot\tilde{\boldsymbol{t}}=\mathrm{diag}(\tilde{\boldsymbol{t}})\boldsymbol{M}$을 둔다. 즉 $\boldsymbol{Q}$를 대각 형태로 근사한다. 이 대응에 논문이 명시한 조건은 채널 수 일치뿐이다.
- 둘째 줄의 $\tilde{\boldsymbol{A}}(\mathbf{1}-\tilde{\boldsymbol{t}})$는 첫째 줄의 $\tilde{\boldsymbol{A}}-\tilde{\boldsymbol{A}}\odot\tilde{\boldsymbol{t}}$를 묶은 것이므로 원소별 곱이다. 논문은 $\tilde{\boldsymbol{A}}$와 $\tilde{\boldsymbol{t}}$가 상호작용하는 이 항을 FDU가 무시했다고 지적한다.
- 뒤의 식 (7)에서 $\tilde{\boldsymbol{t}}$는 시그모이드 출력이므로 원소가 0과 1 사이에 있다. 따라서 식 (5)는 원소마다 입력 특징 $\boldsymbol{M}$과 대기광 특징 $\tilde{\boldsymbol{A}}$를 $\tilde{\boldsymbol{t}}$ 비율로 섞는 보간이다. 논문은 $\tilde{\boldsymbol{t}}$를 투과율 값 자체로 정의하지 않고, $\boldsymbol{Q}$의 근사이자 투과 지도와 연관된 특징으로 둔다.

## 대기광은 GAP 분기로, 투과 지도는 합성곱 분기로 만드는 PDU

PDU는 식 (5)의 두 미지 특징을 각 물리량의 성질에 맞춰 서로 다른 분기로 만든다. 대기광은 균일하다고 가정되므로, 위 분기는 전역 평균 풀링(GAP)으로 공간 정보를 지우고 채널당 값 하나만 남긴다.

$$
\tilde{\boldsymbol{A}}=H(\sigma(\mathrm{Conv}^{N}(\mathrm{ReLU}(\mathrm{Conv}^{\frac{N}{8}}(\mathrm{GAP}(\boldsymbol{M})))))) \tag{6}
$$

$\sigma$는 시그모이드, $\mathrm{Conv}^{N}$은 커널 $N$개인 합성곱층이며 $N=64$다. 따라서 중간 층은 $N/8$, 즉 8채널로 줄었다가 다시 64채널로 돌아온다. $H(\cdot)$는 복제 연산이다. 식 (5)가 원소별 연산이므로 복제 결과는 $\boldsymbol{M}$과 같은 크기여야 한다. 또 $\tilde{\boldsymbol{t}}$의 출력은 $N$채널이고 그 채널 수가 $\boldsymbol{M}$과 같다고 가정했으므로, $\boldsymbol{M}$도 64채널 특징이다.

투과 지도는 균일하지 않으므로 GAP를 쓰면 정보가 사라진다. 그래서 아래 분기는 합성곱 연쇄로 $\tilde{\boldsymbol{t}}$를 만든다. 식 (5)의 원소별 곱을 위해 이 출력은 $\boldsymbol{M}$과 같은 크기여야 한다.

$$
\tilde{\boldsymbol{t}}=\sigma(\mathrm{Conv}^{N}(\mathrm{ReLU}(\mathrm{Conv}^{\frac{N}{8}}(\mathrm{Conv}^{N}(\boldsymbol{M}))))) \tag{7}
$$

식 (6)(7)은 합성곱 커널 크기를 적지 않는다. 논문 Figure 3에는 대기광 분기의 두 합성곱이 1×1, 투과 지도 분기의 세 합성곱이 3×3으로 표기되어 있다. GAP 출력은 공간 크기가 1이므로, 대기광 분기의 1×1 합성곱은 채널 사이의 변환만 맡는다. 투과 지도 분기의 3×3 합성곱은 이웃 픽셀을 함께 보며 공간적으로 변하는 특징을 만든다.

FDU는 GAP를 포함한 공유 구조 하나로 $T$와 $A$에 동시에 연관된 특징을 예측했다. PDU는 두 물리량을 분리된 분기로 근사한 뒤, 식 (5)에서 상호작용시킨다. 계산 순서를 의사코드로 쓰면 다음과 같다.

```python
# 식 (5)~(7)의 계산 순서. N = 64. 커널 크기는 논문 Figure 3 표기를 따른다
def pdu(M):                                    # M: N채널 특징
    a = gap(M)                                 # 공간 축 평균 → 채널당 값 하나
    a = sigmoid(conv1x1_N(relu(conv1x1_N_over_8(a))))
    A_tilde = replicate(a, like=M)             # H(·): M과 같은 크기로 복제
    t_tilde = sigmoid(conv3x3_N_b(relu(conv3x3_N_over_8(conv3x3_N_a(M)))))  # M과 같은 크기
    return M * t_tilde + A_tilde * (1 - t_tilde)                         # 식 (5), 원소별 곱
```

![PDU의 두 분기 구조](/assets/img/posts/curricular-contrastive-regularization-for-physic/figure3.png){: w="700" }
_그림 2. (논문 Figure 3) GAP로 대기광 특징을 만드는 분기와 합성곱으로 투과 지도 관련 특징을 만드는 분기가 식 (5)에서 결합된다_

백본으로는 FFA-Net과 같은 구조를 쓴다. 논문이 든 이유는 두 가지다. FFA-Net은 FA(feature attention) 블록을 다른 부가 모듈 없이 이어 붙인 단순한 구조이고, FA 블록은 실용성이 검증되었다. FA 블록은 채널 어텐션(channel attention)과 픽셀 어텐션(pixel attention, PA)을 함께 쓴다. C2PNet은 각 FA 블록의 PA 모듈을 PDU로 교체하며, 저자들은 그 이유로 PDU가 주로 공간 정보를 다듬는다는 점을 든다. 이렇게 하면 특징이 다음 모듈로 넘어가기 전에 안개 형성 과정에 맞춰지도록 강제된다. PDU 외의 네트워크 설정은 FFA-Net과 같다.

논문 Figure 2에 그려진 전체 흐름은 다음과 같다. 흐린 입력은 3×3 합성곱을 거쳐 세 그룹(G-1~G-3)을 차례로 지난다. 그룹 안에는 블록 B-1~B-N과 3×3 합성곱이 있고 그룹 단위 잔차 연결이 붙는다. 각 블록은 3×3 합성곱, ReLU, 3×3 합성곱, 채널 어텐션(CA), PDU 순서로 계산한 뒤 블록 입력을 더한다. 세 그룹의 출력은 이어 붙여(concatenation) CA, PDU, 3×3 합성곱을 거치고, 전역 잔차 연결과 더해져 복원 결과, 즉 앵커가 된다.

Table 1에서 파라미터 수는 C2PNet이 7.17M, FFA-Net이 4.46M이므로, 이 차이는 PA를 PDU로 바꾼 데서 온다고 읽을 수 있다. 논문은 블록 수를 조절해 성능과 파라미터 수를 맞바꿀 수 있다고 쓰고, 세부는 보충자료로 미룬다.

## 에폭마다 PSNR로 hard·ultra-hard를 다시 나누는 가중 대비 손실

consensual 음성을 쓰려면 두 가지를 정해야 한다. 음성의 난이도를 어떻게 정의할지, 그리고 학습 중에 난이도에 따라 음성을 어떻게 배치할지다. 논문은 둘 다 커리큘럼 학습으로 푼다. 커리큘럼 학습은 학습 샘플을 난이도에 따라 배치하는 전략이다. 논문은 그 계보로 Elman [15]의 "작게 시작하기"와 Bengio 등 [3]의 정식화를 든다. C2R(curricular contrastive regularization)은 이 아이디어를 학습 이미지의 순서가 아니라 음성 하나하나의 가중치에 적용한다.

easy 음성은 항상 흐린 입력이다. 논문 Figure 2에서 나머지 음성은 고정된 기존 복원 모델(그림에는 FFA-Net, GDN 등으로 표기)에 흐린 입력을 넣어 얻은 복원 결과다. 이 음성들의 난이도는 학습 중에 바뀐다. 매 에폭이 시작되기 전에 네트워크의 평균 PSNR을 측정한다. $t$번째 에폭에서 PSNR이 네트워크 성능보다 높은 음성은 ultra-hard, 그렇지 않은 음성은 hard로 분류한다. 비-easy 음성 $S_q$($q=1,\dots,z$)의 가중치는 다음과 같다.

$$
W_t(S_q)=\begin{cases}1+\gamma, & \mathrm{avgPSNR}(f(\{I_g\},\theta_{t-1}))\ge \mathrm{PSNR}(S_q),\\ 1-\gamma, & \text{otherwise}\end{cases} \tag{9}
$$

$\{I_g\}$는 흐린 입력 데이터셋이고, $\theta_{t-1}$은 직전 에폭까지 학습된 파라미터, $\gamma$는 하이퍼파라미터다. 가중치 배치에는 두 원칙이 있다. 첫째, easy 음성의 가중치는 고정하고 가장 크게 둔다. hard·ultra-hard 음성은 해 공간을 더 조일 수 있지만 학습 모호성도 일으키므로, 합력이 양성 쪽을 향해 앵커가 원하는 방향으로 움직이도록 easy 음성에 충분히 큰 가중치를 준다. 실제 값은 비-easy 음성의 개수 $z$다. 둘째, hard 음성에 ultra-hard보다 큰 가중치를 준다. hard 음성이 더 큰 힘을 내게 해 학습 모호성을 줄이기 위해서다. 앵커의 품질이 올라가면 일부 ultra-hard 음성이 hard로 바뀌어, 가중치가 $1-\gamma$에서 $1+\gamma$로 커진다. 저자들의 설명에 따르면, 앵커가 좋아질수록 ultra-hard 음성이 일으키는 모호성이 줄어드니 그 음성의 비중을 키우는 것이 맞다.

![학습 초기와 후기의 음성 배치](/assets/img/posts/curricular-contrastive-regularization-for-physic/figure4.png){: w="700" }
_그림 3. (논문 Figure 4) 학습 초기에 ultra-hard였던 음성 일부(초록 점선 상자)가 학습 후기에는 hard로 재분류된다_

이 가중치를 넣어 식 (8)을 고치면 C2R이 된다. 다른 장면의 흐린 이미지 $U_q$ 자리에 가중치가 붙은 consensual 음성 $S_q$가 들어가고, easy 항 $E_i$에는 $z$가 곱해진다.

$$
R^{*}=\sum_{i=1}^{n}\xi_i\,\frac{\|V_i(J)-V_i(f(I,\theta))\|_1}{\sum_{q=1}^{z}W_t(S_q)\,\|V_i(S_q)-V_i(f(I,\theta))\|_1+z\cdot E_i} \tag{10}
$$

$$
\mathcal{L}=\|J-f(I,\theta)\|_1+\lambda R^{*} \tag{11}
$$

전체 목적함수는 L1 충실도 항에 $\lambda$로 조절한 $R^{*}$를 더한 것이다.

논문은 식 (10)의 기울기를 따로 전개하지 않는다. 그러나 한 층 항을 미분하면 가중치가 학습 신호에서 무엇을 바꾸는지 볼 수 있다. $a=\|V_i(J)-V_i(f(I,\theta))\|_1$, $b_q=\|V_i(S_q)-V_i(f(I,\theta))\|_1$로 두고, 분모를 $D=\sum_{q}W_t(S_q)\,b_q+z\cdot E_i$로 둔다. 한 에폭 안에서 $W_t(S_q)$는 상수다. 몫의 미분을 적용하면 다음을 얻는다($\xi_i$는 생략).

$$
\nabla_\theta\frac{a}{D}=\frac{1}{D}\nabla_\theta a-\frac{a}{D^{2}}\Big(\sum_{q=1}^{z}W_t(S_q)\,\nabla_\theta b_q+z\,\nabla_\theta E_i\Big)
$$

경사 하강은 이 기울기의 반대 방향으로 움직인다. 따라서 첫째 항은 앵커를 양성 쪽으로 당기고, 괄호 안의 항들은 각 음성에서 멀어지게 민다. 미는 항들은 공통 계수 $a/D^2$를 공유하므로, 음성마다 달라지는 계수는 $W_t(S_q)$이고 easy 항의 계수는 $z$다.

극단적인 경우로 어떤 음성 $S_k$의 특징이 양성과 같아 $V_i(S_k)=V_i(J)$라고 하자. 그러면 $b_k=a$이고 $\nabla_\theta b_k=\nabla_\theta a$다. 이때 $\nabla_\theta a$의 계수는 $\frac{1}{D}-\frac{W_t(S_k)\,a}{D^2}=\frac{D-W_t(S_k)\,a}{D^2}$로 줄어든다. 분자에는 $S_k$를 뺀 나머지 음성 항과 $z\cdot E_i$만 남는다. 도입부에서 논문이 말한 "가까운 음성의 미는 힘이 양성의 당기는 힘을 상쇄한다"는 현상은 이 계수 감소로 해석할 수 있다. easy 항에 $z$를 곱하는 설계도 같은 계산으로 해석할 수 있다. 남는 분자가 커지므로, 당기는 힘이 줄어드는 비율이 완화된다.

학습 루프로 옮기면 다음과 같다.

```python
# 식 (9)~(11)의 학습 루프. 함수 이름은 설명용
xi = [1/32, 1/16, 1/8, 1/4, 1]        # VGG-19 1·3·5·9·13번째 층 특징의 가중치
gamma, lam = 0.25, 0.2

for t in range(num_epochs):           # 200 에폭
    # 에폭 시작 전: 직전 파라미터 θ_{t-1}로 흐린 입력 집합 {I_g}의 평균 PSNR을 잰다
    net_psnr = average_psnr(net, hazy_set)

    for I, J, S in train_loader:      # S: 같은 장면을 다른 복원 모델로 복원한 음성 z개
        out = net(I)                  # 앵커 f(I, θ)
        z = len(S)
        # 식 (9): 같으면 hard. PSNR(S_q)의 산출 단위(이미지별/출처 모델 평균)는 식 표기로 정해지지 않는다
        W = [1 + gamma if net_psnr >= psnr_of(S_q) else 1 - gamma for S_q in S]

        R = 0
        for i, w in enumerate(xi):
            f_out = vgg_feat(i, out)                   # 기울기가 흐르는 유일한 경로
            pos = l1(vgg_feat(i, J), f_out)
            easy = l1(vgg_feat(i, I), f_out)           # E_i
            neg = sum(W[q] * l1(vgg_feat(i, S[q]), f_out) for q in range(z))
            R += w * pos / (neg + z * easy)            # 식 (10)

        loss = l1(J, out) + lam * R                    # 식 (11)
        step(loss)
```

구현에서 주의할 점은 식에서 바로 따라 나온다.

- 가중치는 $\theta_{t-1}$로 정하므로 한 에폭 안에서는 고정된다. 대신 매 에폭 시작 전에 $\{I_g\}$에 대한 평가 패스가 한 번씩 더 필요하다.
- 등호가 성립하면 hard로 분류된다.
- 음성 이미지와 정답은 고정되어 있으므로 $\mathrm{PSNR}(S_q)$는 학습 전에 한 번 계산해 둘 수 있다. 에폭마다 바뀌는 것은 avgPSNR 쪽이다.
- 네트워크의 평균 PSNR이 모든 음성의 PSNR 이상이 되면, 모든 비-easy 음성이 hard로 분류되어 같은 가중치 $1+\gamma$를 받는다.
- VGG-19는 고정되어 있고, $\theta$에 의존하는 것은 $f(I,\theta)$뿐이다. 학습 샘플 하나마다 $J$, $f(I,\theta)$, $I$, $S_1,\dots,S_z$, 즉 $z+3$장의 VGG 특징이 필요하지만, 기울기는 앵커 경로로만 흐른다.

## SOTS-indoor 42.56 dB와 실사 데이터셋에서 좁아지는 격차

학습 환경은 PyTorch 1.11.0과 NVIDIA RTX 3090 GPU 한 장이다. 옵티마이저는 Adam($\beta_1=0.9$, $\beta_2=0.999$)이고, 초기 학습률 0.0001에 코사인 어닐링(cosine annealing)을 적용한다. 배치 크기는 2, 학습 길이는 200 에폭이다. $\lambda=0.2$와 $\gamma=0.25$는 경험적으로 정했다. 식 (10)의 L1 거리는 CR을 따라 고정된 사전학습 VGG-19의 1·3·5·9·13번째 층 특징에서 계산하며, $\xi_i$는 차례로 1/32, 1/16, 1/8, 1/4, 1이다. 합성 데이터로는 RESIDE [28]의 다섯 부분집합 가운데 ITS와 OTS를 학습 세트로, SOTS-indoor와 SOTS-outdoor를 평가 세트로 쓴다. 실사 데이터는 Dense-Haze [1]와 NH-Haze2 [2]이고, 지표는 PSNR과 SSIM이다.

| 방법 | SOTS-indoor | SOTS-outdoor | Dense-Haze | NH-Haze2 | #Params |
|---|---|---|---|---|---|
| DCP | 16.62 / 0.8179 | 19.13 / 0.8148 | 11.01 / 0.4165 | 11.68 / 0.6475 | - |
| DehazeNet | 21.14 / 0.8472 | 22.46 / 0.8514 | 9.48 / 0.4383 | 11.77 / 0.6217 | 0.01M |
| AODNet | 19.06 / 0.8504 | 20.29 / 0.8765 | 12.82 / 0.4683 | 12.33 / 0.6311 | 0.002M |
| DM2F-Net | 34.29 / 0.9728 | 34.50 / 0.9815 | 14.99 / 0.5640 | 20.46 / 0.8217 | 92.14M |
| GCANet | 30.06 / 0.9596 | 22.76 / 0.8887 | 12.62 / 0.4208 | 18.79 / 0.7729 | 0.70M |
| GDN | 32.16 / 0.9836 | 30.86 / 0.9819 | 14.96 / 0.5326 | 19.26 / 0.8046 | 0.96M |
| MSBDN | 32.77 / 0.9812 | 34.81 / 0.9857 | 15.13 / 0.5551 | 20.11 / 0.8004 | 31.35M |
| FFA-Net | 36.39 / 0.9886 | 33.57 / 0.9840 | 12.22 / 0.4440 | 20.00 / 0.8225 | 4.46M |
| AECR-Net | 37.17 / 0.9901 | - | 15.80 / 0.4660 | 20.68 / 0.8282 | 2.61M |
| MAXIM-2S | 38.11 / 0.9908 | 34.19 / 0.9846 | - | - | 14.1M |
| DeHamer | 36.63 / 0.9881 | 35.18 / 0.9860 | 16.62 / 0.5602 | 19.18 / 0.7939 | 132.45M |
| UDN | 38.62 / 0.9909 | 34.92 / 0.9871 | - | - | 4.25M |
| C2PNet | 42.56 / 0.9954 | 36.68 / 0.9900 | 16.88 / 0.5728 | 21.19 / 0.8334 | 7.17M |

_Table 1. 각 칸은 PSNR(dB) / SSIM. '-'는 표에 값이 없는 칸이다._

SOTS-indoor에서 C2PNet(42.56 dB, 0.9954)은 두 번째로 높은 UDN(38.62 dB, 0.9909)보다 PSNR이 3.94 dB, SSIM이 0.0045 높다. SOTS-outdoor에서 논문은 C2PNet(36.68 dB, 0.9900)의 차이를 "최소 1.50 dB, 0.0029"라고 쓴다. 이 두 값은 서로 다른 비교 대상에서 나온다. PSNR은 DeHamer(35.18 dB) 대비 차이이고, SSIM은 UDN(0.9871) 대비 차이다.

실사 데이터셋에서도 C2PNet은 두 지표 모두 1위지만, 격차는 좁다. Dense-Haze에서는 16.88 dB / 0.5728이고, PSNR 차순위는 DeHamer(16.62 dB), SSIM 차순위는 DM2F-Net(0.5640)이다. NH-Haze2에서는 21.19 dB / 0.8334이고, 차순위는 두 지표 모두 AECR-Net(20.68 dB / 0.8282)이다. 저자들은 실사 이미지의 안개 제거가 합성 이미지보다 훨씬 어렵다고 짚는다. MAXIM-2S·UDN은 실사 데이터셋 칸이, AECR-Net은 SOTS-outdoor 칸이 비어 있어 해당 데이터셋의 순위 비교에서는 빠진다.

파라미터 수는 7.17M이다. FFA-Net(4.46M)이나 UDN(4.25M)보다는 많고, DeHamer(132.45M)나 DM2F-Net(92.14M)보다는 훨씬 적다.

정성 비교의 서술은 데이터셋 종류에 따라 다르다. 합성 데이터셋(Figure 5는 SOTS-indoor, Figure 6은 SOTS-outdoor)에 대해 저자들은 AODNet과 GDN이 안개 대부분을 제거하지 못하고, FFA-Net·MAXIM-2S·DeHamer에는 심한 색 왜곡과 아티팩트가 남는다고 쓴다. 반면 C2PNet은 세부를 더 보존하고 색 왜곡이 적은, 가장 자연스러운 복원을 낸다고 서술한다. 실사 데이터셋(Figure 7, 위는 Dense-Haze, 아래는 NH-Haze2)에서는 비교 대상에 MAXIM-2S 대신 AECRNet이 들어간다. 여기서 저자들은 비교 방법 전반의 복원이 대체로 좋지 않다고 인정하고, 그 가운데 C2PNet이 안개 대부분을 제거한 가장 바람직한 결과를 냈다고 쓴다.

## FDU 교체·consensual 음성·커리큘럼을 차례로 더한 ablation

Table 2는 FFA-Net에 구성 요소를 하나씩 더한 결과다. 학습은 ITS로, 평가는 SOTS-indoor로 했다. 비율 1:10, 1:7은 양성 하나당 음성의 수를 뜻한다.

| 모델 | PSNR (dB) | SSIM |
|---|---|---|
| base (FFA-Net) | 36.39 | 0.9886 |
| base+FDU | 36.59 | 0.9894 |
| base+PDU | 38.30 | 0.9914 |
| base+PDU+CR (non-consensual, 1:10) | 41.32 | 0.9947 |
| base+PDU+CR (consensual, 1:7), CL 없음 | 42.09 | 0.9951 |
| C2PNet (1:7) | 42.56 | 0.9954 |

같은 자리(PA 모듈)를 교체했을 때, FDU는 36.39 dB에서 36.59 dB로 0.20 dB 오르는 데 그친다. PDU는 38.30 dB로 FDU보다 1.71 dB, 기준선보다 1.91 dB 높다. 저자들은 그 이유를 이렇게 해석한다. PDU가 대기광과 투과 지도에 대응하는 특징을 분리하므로, 특징 수준의 구조 정보를 더 정확히 뽑는다는 것이다.

consensual 음성의 효과를 비교할 때는 음성 수 조건을 함께 봐야 한다. 논문은 non-consensual CR과 같은 설정을 따라, 학습 시간과 GPU 메모리 제약 때문에 음성을 최대 10개로 제한했다. 비교에는 각 방식에서 가장 좋았던 음성 수인 7(consensual)과 10(non-consensual)을 썼다고 밝힌다. 이 조건에서 consensual CR(42.09 dB)은 base+PDU(38.30 dB)보다 3.79 dB, non-consensual CR(41.32 dB)보다 0.77 dB 높다. 논문은 같은 문단에서 학습 시간이 non-consensual CR(1:10)의 200시간에서 137시간으로 줄었다고 보고하고, 이 결과들이 consensual CR의 우위를 뒷받침한다고 본다. 추가 분석은 보충자료로 미룬다. 두 설정은 음성 수도 다르므로, 본문의 이 비교만으로는 성능과 시간의 차이가 음성의 종류에서 왔는지, 음성의 수에서 왔는지 나눌 수 없다.

커리큘럼 전략의 효과는 마지막 두 행의 비교로 본다. Table 2의 수치로는 42.09 dB에서 42.56 dB로 0.47 dB 올랐다. 그런데 본문 서술은 같은 비교를 0.57 dB 향상으로 적고 있어, 두 값이 맞지 않는다. 어느 쪽이 오기인지는 논문 안에서 확인되지 않는다. 어느 값을 택하든 이 표에서 PSNR 변화가 큰 단계는 PDU 교체(36.39 dB → 38.30 dB)와 대비 정규화 추가(38.30 dB → 41.32 dB 또는 42.09 dB)이고, 커리큘럼을 더한 단계의 변화는 그보다 작다.

## GCANet·GDN·MSBDN·FFANet·DMTNet에 C2R을 붙인 일반성 실험

C2R은 네트워크에 의존하지 않는(network-agnostic) 정규화로 제시된다. Table 3은 다섯 개 복원 네트워크에 여러 정규화를 붙여 비교한다. Table 3의 캡션과 4.4절 본문은 평가 데이터셋을 밝히지 않는다. GCANet·GDN·FFANet의 기준선 값은 Table 1의 SOTS-indoor 값과 같지만, MSBDN 기준선은 33.79 dB로 Table 1의 32.77 dB와 다르다.

| CR | 음성 공간 | CL | 비율 | GCANet | GDN | MSBDN | FFANet | DMTNet |
|---|---|---|---|---|---|---|---|---|
| ✗ | N/A | N/A | N/A | 30.06 / 0.9596 | 32.16 / 0.9836 | 33.79 / 0.9835 | 36.39 / 0.9886 | 28.53 / 0.96 |
| ✓ | non-consensual | ✗ | 1:10 | 29.83 / 0.9611 | 33.36 / 0.9867 | 34.74 / 0.9859 | 37.21 / 0.9920 | 30.88 / 0.9785 |
| ✓ | consensual | ✗ | 1:7 | 29.91 / 0.9612 | 34.91 / 0.9892 | 34.95 / 0.9865 | 38.93 / 0.9936 | 31.16 / 0.9772 |
| ✓ | consensual | self-paced | 1:7 | 30.05 / 0.9596 | 35.20 / 0.9889 | 35.17 / 0.9861 | 38.98 / 0.9936 | 31.56 / 0.9776 |
| ✓ | consensual | ours (C2R) | 1:7 | 30.76 / 0.9668 | 35.46 / 0.9880 | 35.31 / 0.9875 | 39.24 / 0.9937 | 31.63 / 0.9791 |

_Table 3. 각 칸은 PSNR(dB) / SSIM. CL 열의 ours가 제안 커리큘럼이며, 이 행이 C2R이다. DMTNet 기준선 SSIM은 원문 표기(0.96) 그대로다._

PSNR은 다섯 네트워크 모두에서 C2R 행이 가장 높다. 논문은 C2R이 기준선 대비 0.70~3.30 dB를 올린다고 요약한다. 하한은 GCANet(30.06 dB → 30.76 dB), 상한은 GDN(32.16 dB → 35.46 dB)이다. GCANet에서는 다른 정규화가 모두 기준선 PSNR 30.06 dB를 넘지 못했다(29.83, 29.91, 30.05 dB). 논문은 또 C2R이 non-consensual CR보다 0.93~2.10 dB 앞선다고 쓴다. 그러나 표의 행별 값으로 보면 MSBDN은 34.74 dB에서 35.31 dB로 0.57 dB, DMTNet은 30.88 dB에서 31.63 dB로 0.75 dB 차이다. 둘 다 이 범위의 하한보다 작다.

SSIM에서는 예외가 있다. 논문은 GDN에서 C2R의 SSIM(0.9880)이 consensual CR(0.9892)보다 0.0012 낮은 것을 유일한 예외로 든다. 하지만 표에서는 GDN의 self-paced CL(0.9889)도 C2R(0.9880)보다 높다.

커리큘럼 방식끼리 비교하면 C2R은 self-paced 학습 [26]보다 최대 0.71 dB 높다. 그 최대치는 GCANet(30.05 dB → 30.76 dB)에서 나오고, 나머지 네트워크에서는 차이가 작다(예: DMTNet 31.56 dB → 31.63 dB). 저자들은 가능한 이유를 이렇게 설명한다. self-paced 전략은 음성을 단계적으로 투입하므로, 난이도를 두 단계로만 나누어 ultra-hard를 따로 고려하지 않고 투입된 음성이 모두 같은 가중치를 갖는다. hard와 ultra-hard 음성이 모두 유용한 정보를 주므로 가중치를 따로 정해야 한다는 앞선 분석과 연결되는 설명이다.

## 실사 환경에서 hard·ultra-hard 음성을 확보하기 어렵다는 제약

저자들이 밝힌 한계는 음성의 출처에 있다. 기존 복원 모델의 결과를 음성으로 쓰면, 안개 잔여물의 분포처럼 제거하기 어려운 패턴이 함께 들어온다. 이것이 복원 후 사전정보(post-dehazing prior)라는 장점이다. 그러나 기존 방법 대부분은 실사 환경에서 성능이 낮아, 고품질의 비-easy 음성, 특히 ultra-hard 음성을 모으기 어렵다. 저자들은 이 점이 모델의 역량을 제한할 수 있다고 본다. Table 1에서 실사 데이터셋의 격차가 합성 데이터셋보다 좁은 것은 이 설명과 같은 방향이지만, 두 사실을 직접 연결해 검증한 실험은 본문 표에 없다.

방법의 구성에서 따라 나오는 적용 조건도 있다. C2R의 비-easy 음성은 고정된 기존 복원 모델의 출력이므로, 쓸 수 있는 기존 모델의 품질이 음성 풀의 품질을 정한다. 난이도 판정은 음성의 PSNR과 네트워크의 평균 PSNR을 비교하므로, 정답 이미지가 있는 쌍 데이터가 전제된다. $\lambda=0.2$와 $\gamma=0.25$는 경험적으로 정했다고만 밝혀져 있고, 본문 표에는 두 값의 민감도 실험이 없다. 마지막으로 본문의 정량 평가는 모두 PSNR과 SSIM이다. PDU가 내세우는 특징 공간의 해석 가능성은 본문에서 따로 측정되지 않았으며, 식 (5)의 구조에서 나오는 설계상의 성질이다.
