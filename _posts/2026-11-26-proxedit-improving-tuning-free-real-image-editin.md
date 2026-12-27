---
title: "ProxEdit: Improving Tuning-Free Real Image Editing with Proximal Guidance"
seo_title: "ProxEdit 논문 리뷰: 튜닝 없이 실제 이미지 편집하기"
date: 2026-11-26 00:00:00 +0900
permalink: /posts/proxedit-improving-tuning-free-real-image-editin/
categories:
  - AI
  - Paper Review
tags: [paper-review, diffusion, image-editing, ddim-inversion, proximal-methods]
description: "ProxEdit은 확산 모델의 노이즈 예측 차이에 임계값을 적용해 실제 이미지의 편집 강도를 조절한다. ProxNPI의 역전 잠재값 보정과 ProxMasaCtrl의 분기별 어텐션 제어를 살펴본다."
related: [ddim, null-text-inversion, masactrl]
paper:
  authors: "Ligong Han, Song Wen, Qi Chen, Zhixing Zhang, Kunpeng Song, Mengwei Ren, Ruijiang Gao, Anastasis Stathopoulos, Xiaoxiao He, Yuxiao Chen, Di Liu, Qilong Zhangli, Jindong Jiang, Zhaoyang Xia, Akash Srivastava, Dimitris Metaxas"
  venue: "WACV 2024"
  institutions: ["Rutgers University", "Laval University", "New York University", "UT Austin", "MIT-IBM Watson AI Lab"]
  notable_authors: ["Dimitris N. Metaxas"]
---

실제 이미지를 확산 모델로 편집하려면 목표 프롬프트를 반영하면서 원본의 배경과 세부 묘사를 보존해야 한다. ProxEdit은 프롬프트 조건에 따른 노이즈 예측의 차이에 임계값을 적용해 편집 신호를 조절한다. ProxNPI는 원본과 목표 조건의 예측 차이를 처리하고, 재구성 오차를 줄이는 데 원본의 [DDIM](/posts/ddim/) 역전 궤적을 활용한다. ProxMasaCtrl은 목표 조건과 빈 프롬프트 조건의 예측 차이를 처리하고, 두 조건에서 원본의 이미지 특징을 조회한다.

## DDIM 역전과 재구성은 서로 다른 시점에서 노이즈를 평가한다

[Textual Inversion](/posts/image-is-worth-one-word-personalizing-text-to-im/)은 텍스트 임베딩을, [DreamBooth](/posts/dreambooth/)는 모델 가중치를 조정해 입력의 정체성을 반영한다. DDIM 역전(DDIM inversion)은 원본 이미지의 잠재값을 노이즈 쪽으로 이동시켜 편집의 시작점을 구한다. 역전에 쓰이는 근사 때문에 원본 조건으로 다시 샘플링해도 원래 잠재값과 차이가 생길 수 있다.

$z_0$는 원본의 잠재값, $z_t$는 시점 $t$의 잠재값, $C$는 원본 프롬프트 조건이다. $\epsilon_\theta(z_t,t,C)$는 $z_t$에 대한 예측 노이즈이며, $\alpha_t$는 DDIM 스케줄의 스칼라 계수다. 논문의 식 (1)을 $u_t=z_t/\sqrt{\alpha_t}$, $r_t=\sqrt{1/\alpha_t-1}$로 정리하면 재구성 한 스텝은 다음과 같다.

$$
u_{t-1}=u_t+(r_{t-1}-r_t)\epsilon_\theta(z_t,t,C).
$$

이 식을 $u_t$에 대해 풀어 쓴 식 (2)에서는 우변의 노이즈 예측에 아직 구해야 할 $z_t$가 들어간다. 식 (3)은 그 예측을 이미 구한 $z_{t-1}^*$에서의 예측으로 바꾼다. 별표는 $z_0^*=z_0$에서 시작한 역전 궤적의 잠재값을 뜻한다. 같은 정규화를 적용하면 역전 스텝은 다음과 같다.

$$
u_t^*=u_{t-1}^*+(r_t-r_{t-1})\epsilon_\theta(z_{t-1}^*,t-1,C),
\qquad
u_t^*=\frac{z_t^*}{\sqrt{\alpha_t}}.
$$

역전과 재구성에서 노이즈 항의 계수는 부호가 반대다. 두 연산을 같은 구간에서 연달아 적용할 때, 노이즈 항이 얼마나 상쇄되는지는 스텝 양끝의 예측이 얼마나 가까운지에 달려 있다.

분류기 없는 가이던스(classifier-free guidance, CFG)는 조건부 예측과 무조건 예측을 결합한다. $\emptyset$를 빈 프롬프트 임베딩으로 두고, 식 (4)를 원본 조건의 예측을 기준으로 다시 쓰면 다음과 같다.

$$
\tilde\epsilon_\theta(z_t,t,C,\emptyset)
=
\epsilon_\theta(z_t,t,C)
+
(w-1)\bigl[
\epsilon_\theta(z_t,t,C)-\epsilon_\theta(z_t,t,\emptyset)
\bigr].
$$

$w=1$로 역전한 뒤 $w>1$로 재구성하면 차이 항이 추가되어 두 과정에서 쓰이는 노이즈 예측이 더 달라질 수 있다. Null-text inversion(NTI)은 $z_T^*$에서 시작해, 현재 재구성 잠재값 $\bar z_t$를 한 스텝 되돌린 결과가 역전 궤적의 $z_{t-1}^*$에 가까워지도록 시점별 무조건 임베딩 $\emptyset_t$를 최적화한다. 식 (5)의 목적은 이 두 잠재값 사이의 제곱 오차를 줄이는 것이다.

Negative-prompt inversion(NPI)은 $\emptyset_t=C$로 설정해 시점별 임베딩 최적화를 생략한다. 식 (6)에서는 두 예측이 같아져 가중치 $w$와 $1-w$의 합만 남으므로 재구성에 쓰이는 노이즈가 원본 조건의 예측과 일치한다. Remark 3.1에서 이 닫힌형 해가 정확해지는 기준은 DDIM **재구성** 궤적 $\{\hat z_t\}$이다. 같은 $z_T^*$에서 시작해 매 스텝 동일한 예측과 DDIM 갱신을 적용하므로 이 궤적을 그대로 따른다. 역전 궤적을 목표로 삼을 때의 정확도는 인접 시점의 노이즈 예측이 얼마나 가까운지에 달려 있다.

## 프롬프트 간 노이즈 차이에 적용하는 임계값

목표 조건을 $C'$로 바꾸면 NPI의 편집 방향은 $\Delta=\tilde\epsilon_{\mathrm{tar}}-\tilde\epsilon_{\mathrm{src}}$가 된다. 두 예측은 같은 현재 잠재값 $\tilde z_t$와 시점 $t$에서 각각 $C'$와 $C$를 사용해 구한다. 저자들은 NPI에서 CFG가 이 차이를 과도하게 증폭하는 경우를 관찰했다. ProxNPI는 차이에 근접 연산자(proximal operator)를 적용한 뒤 CFG 배율 $w$를 곱해 원본 조건의 예측에 더한다.

$$
\tilde\epsilon
=
\tilde\epsilon_{\mathrm{src}}
+
w\,\operatorname{prox}_{\lambda,L_p}(\Delta).
$$

식 (7)의 입력 $x$와 후보 $v$는 같은 차원의 벡터이며, 성분 인덱스 $i$는 예측 노이즈의 좌표를 가리킨다. $\lambda\geq 0$를 벌점 계수로 두면 근접 연산자는 다음 문제를 푼다.

$$
\operatorname{prox}_{\lambda,L_p}(x)
=
\operatorname*{arg\,min}_v
\left[
\frac12\|v-x\|_2^2+\lambda\|v\|_p
\right],
\qquad p\in\{0,1\}.
$$

첫 항은 조정한 편집 방향을 원래 차이 $x$에 가깝게 유지한다. 두 번째 항은 $L_1$에서 성분의 절댓값 합을, $L_0$에서 0이 아닌 성분의 개수를 벌점으로 더한다. 두 경우 모두 목적함수가 성분별로 분리된다.

- **$L_1$ 소프트 임계값 처리(soft thresholding), 식 (8).** $x_i>\lambda$이면 $x_i-\lambda$, $x_i<-\lambda$이면 $x_i+\lambda$가 해다. $|x_i|\leq\lambda$에서는 0이 최소점이다. 임계값을 통과한 성분은 부호를 유지하면서 절댓값이 $\lambda$만큼 줄어든다.
- **$L_0$ 하드 임계값 처리(hard thresholding), 식 (9).** $x_i\neq 0$인 성분을 0으로 두는 비용은 $\tfrac12 x_i^2$, 원래 값 $x_i$를 남기는 비용은 $\lambda$다. 따라서 $|x_i|>\sqrt{2\lambda}$일 때 원래 값이 남는다. 두 비용이 같은 경계에서는 식 (9)의 규칙에 따라 0을 선택한다.

저자들은 노이즈 차이가 표준 정규분포를 따르지 않는다는 점을 들어 $|\Delta|$의 분위수로 실제 임계값을 정한다. 논문에서는 벌점 계수와 실제 임계값을 모두 $\lambda$로 표기한다. 실제 임계값을 $\tau$로 구분하면 소프트 처리에서는 $\tau=\lambda$, 하드 처리에서는 $\tau=\sqrt{2\lambda}$다. 분위수로 구한 $\tau$를 배율 $w$를 곱하기 전의 $\Delta$에 적용한다.

잠재값 보정을 끈 상태에서 모든 스텝의 임계값 처리 결과가 0이면 원본 조건의 DDIM 재구성을 얻는다. 처리 결과가 모든 스텝에서 $\Delta$와 같으면 NPI의 편집 갱신을 얻는다. 하드 처리에서는 0이 아닌 성분이 모두 임계값을 통과할 때, 소프트 처리에서는 $\tau=0$일 때 차이가 그대로 유지된다.

![DDIM 역전 뒤 직접 샘플링, NPI, ProxNPI의 한 스텝 비교](/assets/img/posts/proxedit-improving-tuning-free-real-image-editin/figure3.png){: w="800" }
_그림 3. $w=2$인 예에서 직접 샘플링, 원본 조건을 기준으로 삼는 NPI, 노이즈 차이에 소프트 임계값을 적용하는 ProxNPI를 비교한다._

## 편집 신호가 작은 좌표를 역전 잠재값으로 보정한다

편집 신호를 줄이면 원본 조건의 DDIM 재구성에 가까워진다. 재구성 과정에서 소실된 세부를 복원하기 위해, 역전 가이던스(inversion guidance)는 DDIM 샘플링으로 한 스텝 이동한 뒤 편집 신호가 작은 좌표를 같은 시점의 역전 잠재값 쪽으로 보정한다.

알고리즘 1은 $w=1$로 원본을 역전한 끝점에서 시작해 $t=T,\ldots,1$의 순서로 진행한다. 각 스텝에서 위 방식으로 $\tilde\epsilon$을 구한다. 현재 스텝에서 추정한 깨끗한 잠재값을 $z_{\mathrm{clean}}$, 보정 전의 이전 시점 후보를 $v$로 쓰면 DDIM 갱신의 계산 순서는 다음과 같다.

$$
\begin{aligned}
z_{\mathrm{clean}}
&=
\frac{\tilde z_t}{\sqrt{\alpha_t}}
-\sqrt{\frac{1}{\alpha_t}-1}\,\tilde\epsilon,\\
v
&=
\sqrt{\alpha_{t-1}}\,z_{\mathrm{clean}}
+\sqrt{1-\alpha_{t-1}}\,\tilde\epsilon.
\end{aligned}
$$

역전 가이던스를 켜고 $t<T_{\mathrm{inv}}$이면 참조값 $z_{t-1}^*$를 가져와 다음과 같이 갱신한다. 마스크 $M_i=\mathbf{1}[|\Delta_i|\leq\tau]$는 **임계값 처리 전** 노이즈 차이가 기준 이하인 좌표를 고른다. $\eta$는 보정 스텝 크기다.

$$
\tilde z_{t-1}=v-\eta M\odot(v-z_{t-1}^*).
$$

이 갱신은 마스크가 선택한 성분의 제곱 오차 합에 $1/2$을 곱한 목적함수에 대한 경사하강 한 스텝이다. 선택된 좌표는 $(1-\eta)v_i+\eta z_{t-1,i}^*$가 되어 $\eta=1$에서 역전 잠재값으로 교체된다. 나머지 좌표와 보정을 건너뛰는 스텝에는 DDIM이 계산한 값이 그대로 쓰인다. 알고리즘 1은 루프를 마친 뒤 $\tilde z_0$을 반환한다.

식 (10)은 재구성 갱신이 따라갈 보조 목표를 두고, 그 목표를 역전 궤적에 맞추는 제약을 제시한다. 저자들은 이를 교대 방향 승수법(alternating direction method of multipliers, ADMM)과 유사한 구성으로 설명한다. NPI는 DDIM 재구성 궤적을 따르는 해를 제공하고, 역전 가이던스는 마스크가 선택한 좌표를 제약의 목표 쪽으로 한 번 이동시킨다.

NPI에 추가되는 연산은 분위수 계산, 성분별 임계값 처리, 가이던스를 적용하는 시점의 잠재값 보정이다. 보정에는 앞서 계산한 역전 궤적에서 $t-1$의 잠재값을 참조한다. 그림 1에 제시된 단일 편집 예의 역전 시간은 NTI 130초, NPI 5초, ProxNPI 5초다.

## 원본 프롬프트 대체를 MasaCtrl의 재구성 분기에 둔다

[Prompt-to-Prompt](/posts/prompt-to-prompt-image-editing-with-cross-attent/)의 교차 어텐션 제어(cross-attention control)는 주로 피사체의 질감과 외형을 바꾼다. [MasaCtrl](/posts/masactrl/)은 상호 자기 어텐션 제어(mutual self-attention control)로 원본의 이미지 특징을 조회하면서 자세나 배치를 바꾼다. 합성 분기의 무조건 임베딩을 원본 프롬프트로 대체하면 $w>1$인 CFG에서 원본 조건의 예측에 음의 계수 $1-w$가 붙는다. 그림 4에서 어텐션 제어 없이 이 대체를 적용한 결과는 원본 고양이와 무관한 사람이 뛰어오르는 이미지였다. MasaCtrl을 함께 적용한 결과에서는 그 자세를 그리는 데 고양이의 특징이 사용됐다.

ProxMasaCtrl은 원본 프롬프트 대체를 재구성 분기에 적용하고 합성 분기의 빈 프롬프트 임베딩을 유지한다. 식 (11)에서 모자는 재구성 분기, 물결표는 합성 분기를 나타낸다.

$$
\begin{aligned}
\hat\epsilon
&=\hat\epsilon_{\mathrm{src}},\\
\tilde\epsilon
&=\tilde\epsilon_{\mathrm{null}}
+w\,\operatorname{prox}_{\lambda}
\bigl(\tilde\epsilon_{\mathrm{tar}}-\tilde\epsilon_{\mathrm{null}}\bigr).
\end{aligned}
$$

합성 분기의 목표 조건과 무조건 경로는 모두 재구성 분기의 원본 조건 특징을 조회한다. 기존 MasaCtrl에서는 합성의 무조건 경로가 재구성 분기의 무조건 경로에서 특징을 가져왔다. 노이즈 차이 절댓값의 100% 분위수를 실제 임계값으로 사용하면 근접 연산 결과가 0이 되어 합성 예측은 $\tilde\epsilon_{\mathrm{null}}$이 된다. 논문은 이 예측이 $\hat\epsilon_{\mathrm{src}}$에 가까워 합성 결과도 DDIM 재구성에 가까워진다고 설명한다.

## ProxNPI의 재구성 오차와 편집 정렬

논문은 교차 어텐션 제어 실험에서 NPI와 ProxNPI를 비교했다. 표 1의 재구성 평가는 원본 이미지와 변분 오토인코더(variational autoencoder, [VAE](/posts/auto-encoding-variational-bayes/))의 재구성 이미지를 각각 기준으로 사용한다. 두 가이던스를 적용한 ProxNPI는 두 기준에서 최대 신호 대 잡음비(PSNR)가 높고 LPIPS가 낮았다. VAE 기준 열은 확산 경로를 왕복한 출력이 VAE 재구성에 얼마나 가까운지를 보여주며, 실제 원본에 대한 복원 품질은 원본 기준 열에서 읽을 수 있다.

| 방법 | 원본 PSNR ↑ | 원본 LPIPS ↓ | VAE PSNR ↑ | VAE LPIPS ↓ |
|---|---:|---:|---:|---:|
| NPI | 25.214 ± 4.308 | 0.134 ± 0.083 | 28.802 ± 5.640 | 0.095 ± 0.092 |
| ProxNPI | 28.297 ± 4.139 | 0.057 ± 0.029 | 70.984 ± 2.021 | 0.000 ± 0.000 |

표 2는 고양이와 개를 다른 동물로 바꾸는 두 편집 그룹을 비교한다. 공통 목표는 햄스터, 여우, 오소리, 사자, 곰, 돼지이며, 고양이 그룹에는 개, 개 그룹에는 고양이가 추가된다. [CLIP](/posts/transferable-visual-models-from-natural-language/) 점수는 편집 결과와 목표 텍스트의 정렬을, LPIPS는 편집 결과와 원본 이미지 사이의 지각 차이를 측정한다. 두 그룹 모두 ProxNPI에서 원본과의 지각 차이가 줄었고 목표 텍스트와의 정렬 점수는 소폭 낮아졌다.

| 방법 | 고양이 편집 CLIP ↑ | 고양이 편집 LPIPS ↓ | 개 편집 CLIP ↑ | 개 편집 LPIPS ↓ |
|---|---:|---:|---:|---:|
| NPI | 27.371 ± 2.181 | 0.268 ± 0.077 | 28.229 ± 3.195 | 0.288 ± 0.106 |
| ProxNPI | 27.097 ± 2.507 | 0.205 ± 0.045 | 27.813 ± 3.414 | 0.217 ± 0.063 |

NTI를 포함한 정성 비교에서 NPI는 거울 주변의 세부를 놓쳤고, 밴 지붕의 서핑보드를 꽃으로 바꾸는 예에서는 NTI와 NPI 모두 주변 나무에도 꽃을 추가했다. 논문은 DDIM 재구성 오차를 보정하기 위해 그림 5의 (c)–(e)와 그림 6의 추가 예시 중 (c), (e), (f), (g)에 역전 가이던스를 적용했다.

![NTI, NPI, ProxNPI의 원본 재구성과 프롬프트 편집 결과](/assets/img/posts/proxedit-improving-tuning-free-real-image-editin/figure5.jpg){: w="800" }
_그림 5. 각 행의 두 번째부터 네 번째 열은 재구성, 다섯 번째부터 일곱 번째 열은 편집 결과다._

## ProxMasaCtrl의 자세·형태 편집에서 보존된 세부

MasaCtrl과 ProxMasaCtrl의 정성 비교에서, 저자들은 MasaCtrl로 편집한 일부 결과에서 피사체나 배경의 색이 달라졌다고 보고했다. ProxMasaCtrl이 더 잘 보존한 세부 요소로는 앵무새 장면의 금속 그릇 두 개와 화면 오른쪽 가장자리에서 휴대전화를 든 사람, 뛰어오르는 말의 고삐가 있다.

![MasaCtrl과 ProxMasaCtrl의 자세 및 배치 편집 결과](/assets/img/posts/proxedit-improving-tuning-free-real-image-editin/figure7.jpg){: w="800" }
_그림 7. 같은 입력과 목표 프롬프트에 대한 MasaCtrl과 ProxMasaCtrl의 편집 결과._

그림 8의 둥근 케이크를 사각형으로 바꾸는 예에서는 어텐션 제어 방식에 따라 편집 범위와 질감이 달라졌다. NPI와 교차 어텐션을 결합한 Prompt-to-Prompt 결과는 원래 케이크의 어텐션 맵 안에서 형태를 바꾸며 단면처럼 보이는 새 질감을 만들었다. ProxMasaCtrl은 기존 케이크의 질감을 유지하면서 원래 경계 밖까지 새 형태를 그렸다. 케이크의 밑면도 사각형으로 바뀌었다.

## 임계값과 보정 시점에 따른 편집 결과

그림 9는 노이즈 차이 절댓값의 60%, 70%, 80%, 90%, 95% 분위수를 비교한다. 첫 두 행은 $w=7.5$에서 하드 처리와 소프트 처리를 비교하고, 셋째 행은 $w=15$에서 소프트 처리 결과를 보여준다. 같은 배율에서 통과한 성분까지 줄이는 소프트 처리는 하드 처리보다 편집 변화가 덜 두드러졌다. CFG 배율을 높이면 목표 속성이 더 뚜렷해질 수 있지만 대비가 강해지거나 색조가 달라질 수 있다. 저자들은 실험에서 70% 분위수의 하드 임계값 처리가 대체로 좋은 결과를 냈다고 보고했다.

그림 10은 70% 분위수의 하드 임계값을 고정하고 역전 가이던스의 $\eta$와 $T_{\mathrm{inv}}$를 바꾼다. $\eta$가 작으면 선택된 좌표가 한 스텝에서 적게 이동하고, $T_{\mathrm{inv}}$가 작으면 $t<T_{\mathrm{inv}}$를 만족하는 보정 시점이 줄어든다. 두 값이 작았던 사례에서는 젓가락이 일부만 복원됐고 그릇 무늬가 사라졌다. 저자들이 이 실험에서 대체로 만족스러운 결과를 얻은 범위는 $T_{\mathrm{inv}}\geq600$, $\eta\geq0.2$였다.

![역전 가이던스의 강도와 적용 구간에 따른 식기 디테일 복원 비교](/assets/img/posts/proxedit-improving-tuning-free-real-image-editin/figure10.jpg){: w="700" }
_그림 10. 행은 $T_{\mathrm{inv}}=400, 600, 1000$, 열은 $\eta=0.1, 0.2, 0.5, 1$을 비교한다._

논문은 [DDPM](/posts/ddpm/) 역전, ELITE를 사용한 추가 학습 없는 개인화, 질감과 기하의 동시 편집으로 확장하는 방법도 살폈다. 세부 결과는 보충자료에서 다룬다. 저자들은 근접 가이던스가 하이퍼파라미터에 민감할 수 있다고 보고했으며, 설정값을 고르는 휴리스틱과 자동 선택 방법을 후속 과제로 제시했다.
