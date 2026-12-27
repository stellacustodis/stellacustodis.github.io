---
title: "FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models"
seo_title: "FlowEdit 논문 리뷰: 인버전 없이 텍스트로 이미지 편집"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/flowedit-inversion-free-text-based-editing-using/
categories:
  - AI
  - Paper Review
tags: [paper-review, rectified-flow, image-editing, flowedit, stable-diffusion-3, flux]
description: "인버전 없이 소스 분포와 타깃 분포를 직접 잇는 ODE로 이미지를 편집하는 FlowEdit의 유도 과정과 알고리즘, SD3·FLUX 실험 결과를 정리한다."
related: [rectified-flow, sd3, delta-denoising-score, semantic-image-inversion-and-editing-using-recti, edit-friendly-ddpm-noise-space-inversion-and-man]
paper:
  authors: "Vladimir Kulikov, Matan Kleiner, Inbar Huberman-Spiegelglas, Tomer Michaeli"
  venue: "ICCV 2025"
  presentation: "Oral"
  institutions: ["Technion"]
---

FlowEdit은 사전학습된 텍스트-이미지(text-to-image, T2I) 플로우 모델로 실제 이미지를 편집하는 방법이다. 이미지를 노이즈로 되돌리는 인버전(inversion)을 거치지 않고, 소스 프롬프트의 분포에서 타깃 프롬프트의 분포로 직접 이동하는 상미분방정식(ODE)을 푼다. 테스트 시점 최적화나 어텐션 맵 주입이 없고 속도장(velocity field) 호출만 필요하므로, Stable Diffusion 3(SD3)와 FLUX에 같은 절차를 적용할 수 있다.

## 초기 노이즈를 정확히 알아도 구조가 무너진다

최적화 없이 실제 이미지를 편집하는 방법은 대개 인버전에서 시작한다. 소스 이미지를 생성했을 법한 초기 노이즈를 추출한 뒤, 프롬프트만 바꿔 다시 샘플링한다. 이렇게 얻은 결과는 소스 이미지의 구조를 충분히 유지하지 못하는 경우가 많다.

흔히 지목되는 원인은 ODE 이산화로 생기는 인버전 오차이고, 이 오차를 줄이려는 연구도 이어졌다. 그러나 논문은 오차가 전부가 아니라고 지적한다. 모델이 생성한 이미지라면 초기 노이즈를 정확히 알 수 있는데, 이때도 인버전 기반 편집은 구조 보존에 자주 실패한다.

다른 갈래는 인버전 중에 기록한 어텐션 맵 같은 내부 표현을 샘플링 과정에 주입한다. 구조 보존은 좋아지지만 특정 아키텍처와 샘플링 방식에 묶여 다른 모델로 옮기기 어렵다. 이미지 자체를 최적화하는 방법은 테스트 시점의 자원 소모가 크다. FlowEdit은 인버전 오차나 모델 내부가 아니라, 인버전이 만드는 소스–타깃 짝짓기 자체를 바꾼다.

## 인버전 편집을 소스에서 타깃으로 가는 직접 ODE로 다시 쓰기

[정류 플로우(rectified flow)](/posts/rectified-flow/)는 시점 $t$의 주변분포가 데이터 $X_0$와 가우시안 노이즈 $X_1 \sim \mathcal{N}(0, I)$의 선형 보간을 따르도록 학습된 모델이다.

$$
Z_t \sim (1-t)X_0 + tX_1 \tag{2}
$$

$t=0$이 이미지, $t=1$이 노이즈이며, 생성은 속도장 $V$가 정의하는 ODE를 $t=1$에서 $t=0$으로 거꾸로 푸는 과정이다. 소스 프롬프트와 타깃 프롬프트로 조건화한 속도장을 각각 $V^{\text{src}}$, $V^{\text{tar}}$라고 하면, 인버전 편집은 두 ODE를 차례로 푼다.

$$
dZ_t^{\text{src}} = V^{\text{src}}(Z_t^{\text{src}}, t)\,dt \tag{3}
$$

$$
dZ_t^{\text{tar}} = V^{\text{tar}}(Z_t^{\text{tar}}, t)\,dt \tag{4}
$$

식 (3)은 $Z_0^{\text{src}} = X^{\text{src}}$에서 출발해 노이즈 $Z_1^{\text{src}}$까지 간다. 식 (4)는 $Z_1^{\text{tar}} = Z_1^{\text{src}}$에서 출발해 편집 결과 $Z_0^{\text{tar}}$로 돌아온다. 논문은 이 왕복 경로를 하나의 직접 경로로 묶는다.

$$
Z_t^{\text{inv}} = Z_0^{\text{src}} + Z_t^{\text{tar}} - Z_t^{\text{src}} \tag{5}
$$

기하학적으로는 $Z_0^{\text{src}}$, $Z_t^{\text{src}}$, $Z_t^{\text{tar}}$, $Z_t^{\text{inv}}$가 평행사변형의 네 꼭짓점을 이룬다. $t=1$에서는 $Z_1^{\text{tar}}$와 $Z_1^{\text{src}}$가 같아 소거되므로 $Z_1^{\text{inv}} = Z_0^{\text{src}}$, 즉 소스 이미지가 된다. $t=0$에서는 $Z_0^{\text{src}}$가 소거되어 $Z_0^{\text{inv}} = Z_0^{\text{tar}}$, 즉 편집 결과가 된다. $Z_0^{\text{src}}$는 $t$에 대해 상수이므로, 양변을 미분하고 식 (3)과 (4)를 대입하면 두 속도의 차이만 남는다.

$$
dZ_t^{\text{inv}} = V_t^{\Delta}(Z_t^{\text{src}}, Z_t^{\text{tar}})\,dt, \qquad V_t^{\Delta}(Z_t^{\text{src}}, Z_t^{\text{tar}}) = V^{\text{tar}}(Z_t^{\text{tar}}, t) - V^{\text{src}}(Z_t^{\text{src}}, t) \tag{6}
$$

식 (5)를 $Z_t^{\text{tar}}$에 대해 풀어 대입하면 $Z_t^{\text{inv}}$에 대한 ODE가 된다.

$$
dZ_t^{\text{inv}} = V_t^{\Delta}(Z_t^{\text{src}},\; Z_t^{\text{inv}} + Z_t^{\text{src}} - Z_0^{\text{src}})\,dt \tag{7}
$$

여기까지는 인버전 편집을 다시 쓴 것이므로 결과가 달라지지 않는다. 대신 두 가지 성질이 드러난다.

- **경로 위의 이미지에 노이즈가 없다.** $Z_t^{\text{tar}}$와 $Z_t^{\text{src}}$는 거의 같은 노이즈 성분을 담고 있다. 두 속도가 제거하는 노이즈도 거의 같으므로, 차이 $V_t^{\Delta}$에는 깨끗한 이미지 예측 사이의 차이만 남는다.
- **편집이 거친 구조에서 세부로 진행된다.** $t$가 1에 가까우면 노이즈가 커서 $V_t^{\Delta}$가 거친 구조의 차이만 잡아낸다. $t$가 줄면서 고주파 내용이 드러나고, 미세한 질감은 마지막에 바뀐다.

## 인버전이 정한 짝 대신 무작위 노이즈로 방향을 평균한다

직접 경로로 쓸 수 있다고 해서 그 경로가 좋은 짝짓기를 만드는 것은 아니다. 논문은 소스와 타깃이 모두 두 개의 모드를 가진 가우시안 혼합인 예제로 이를 보인다. 원본을 되도록 적게 바꾸는 편집이라면 각 소스 모드가 가장 가까운 타깃 모드로 가야 한다. 인버전에서는 두 소스 모드에서 온 샘플이 타깃 모드 안에서 뒤섞인다. 이런 짝은 샘플이 가우시안의 어느 위치로 보내지는지에 따라 정해진다.

![가우시안 혼합 예제에서 인버전과 FlowEdit의 소스-타깃 짝짓기](/assets/img/posts/flowedit-inversion-free-text-based-editing-using/figure3.png){: w="600" }
_그림 1 (논문 Figure 3). 소스의 두 모드를 파랑과 빨강으로 구분했다. FlowEdit에서는 타깃에서도 두 색이 분리되고, 인버전에서는 섞인다._

FlowEdit은 식 (7)의 틀을 유지하면서 인버전으로 얻은 $Z_t^{\text{src}}$의 자리에 다른 확률 과정을 넣는다.

$$
\hat{Z}_t^{\text{src}} = (1-t)Z_0^{\text{src}} + tN_t \tag{8}
$$

$N_t$는 $Z_0^{\text{src}}$와 독립이고 모든 $t$에서 표준 가우시안 주변분포를 갖는다. 인버전에서는 소스 이미지 하나에 궤적 하나가 대응하지만, 식 (8)에서는 같은 이미지에서도 여러 노이즈 샘플이 나온다. 각 샘플이 가리키는 방향을 평균한 것이 FlowEdit의 ODE다.

$$
dZ_t^{\text{FE}} = \mathbb{E}\left[V_t^{\Delta}(\hat{Z}_t^{\text{src}},\; Z_t^{\text{FE}} + \hat{Z}_t^{\text{src}} - Z_0^{\text{src}}) \,\middle|\, Z_0^{\text{src}}\right]dt \tag{9}
$$

경계 조건은 $Z_1^{\text{FE}} = Z_0^{\text{src}}$이고, 기댓값은 $N_t$에 대해 취한다. 식 (9)는 각 시점의 주변분포에만 의존하므로, 이론상으로는 서로 다른 시점의 노이즈 사이 공분산을 지정할 필요가 없다.

타깃 속도장의 입력을 $\hat{Z}_t^{\text{tar}} = Z_t^{\text{FE}} + \hat{Z}_t^{\text{src}} - Z_0^{\text{src}}$라 두고 식 (8)을 대입하면 구조가 더 분명해진다.

$$
\hat{Z}_t^{\text{tar}} = Z_t^{\text{FE}} + t\,(N_t - Z_0^{\text{src}})
$$

두 번째 항은 소스 이미지를 시점 $t$의 노이즈 수준으로 옮기는 변위다. FlowEdit은 같은 변위를 현재 편집본에도 더해, 두 속도장이 같은 노이즈 수준에서 비교되게 한다. 편집본이 아직 소스와 같은 시작 시점에는 $\hat{Z}_t^{\text{tar}} = \hat{Z}_t^{\text{src}}$이므로, 첫 업데이트는 같은 입력에 대한 두 조건부 속도의 차이다.

논문은 이 구성이 휴리스틱이며 타깃 분포로의 정확한 사상을 보장하지 않는다고 밝힌다. 최적 수송(optimal transport) 사상과 일치한다는 보장도 없다. 낮은 수송 비용은 정리로 증명된 성질이 아니라 합성 예제와 실험에서 관찰된 결과다.

## 알고리즘 1을 옮길 때 지켜야 할 부호, 노이즈, 시작 시점

실제 계산에서는 시점을 $\{t_i\}_{i=0}^{T}$로 이산화하고, 식 (9)의 기댓값을 $n_{\text{avg}}$개 샘플의 평균으로 근사한다. 논문의 알고리즘 1을 코드 형태로 쓰면 다음과 같다.

```python
# x_src : 모델이 입력으로 받는 공간의 소스 이미지
# t     : 오름차순 시점 배열, t[0] = 0
# v_src, v_tar : 소스/타깃 프롬프트로 조건화한 속도장, 출력 shape은 z와 같다
def flowedit(x_src, t, n_max, n_avg, v_src, v_tar, sample_noise):
    z_fe = x_src
    for i in range(n_max, 0, -1):
        v_delta = 0
        for _ in range(n_avg):
            noise = sample_noise()                       # 스텝마다 새로 뽑는다
            z_src = (1 - t[i]) * x_src + t[i] * noise    # 식 (8)
            z_tar = z_fe + z_src - x_src                 # 같은 noise를 공유한다
            v_delta = v_delta + (v_tar(z_tar, t[i]) - v_src(z_src, t[i])) / n_avg
        z_fe = z_fe + (t[i - 1] - t[i]) * v_delta        # 계수는 음수다
    return z_fe
```

**노이즈는 두 속도장이 공유한다.** 기댓값의 선형성만 보면 $\hat{Z}_t^{\text{src}}$와 $\hat{Z}_t^{\text{tar}}$를 독립적으로 뽑아도 된다. 논문은 같은 노이즈를 쓰는 쪽이 작은 $n_{\text{avg}}$에서 더 강건하다고 설명한다. 상관된 두 예측의 차이를 취하면 공통된 변동이 상쇄되기 때문으로 해석할 수 있다.

**노이즈는 스텝마다 새로 뽑는다.** $n_{\text{avg}}$가 작으면 이론에서 무시했던 $N_t$의 공분산이 결과에 영향을 준다. 논문은 이산화 간격 $\delta$보다 멀리 떨어진 시점의 노이즈가 무상관이 되도록 정해, 여러 스텝에 걸친 자연스러운 평균 효과를 이용한다. 논문의 실험이 $n_{\text{avg}}=1$을 쓰는 것도 이 설계와 맞물린다.

**$n_{\max}$는 편집 강도를 정하는 인덱스다.** $n_{\max}=T$이면 전체 경로를 지나 가장 강한 편집이 되고, 작아질수록 앞쪽의 노이즈가 큰 스텝을 건너뛰어 편집이 약해진다. SD3 설정은 $T=50$, $n_{\max}=33$이므로 처음 17스텝을 건너뛰고, FLUX 설정은 $T=28$, $n_{\max}=24$이므로 처음 4스텝을 건너뛴다. $n_{\max}$는 시간 값이 아니므로 실제 시작 노이즈 수준은 $\{t_i\}$의 배치에 따라 달라진다.

> 두 속도장의 프롬프트와 가이던스 설정을 모두 같게 두면 $V^{\Delta}$는 매 스텝 0이고, 출력은 부동소수점 오차 범위에서 입력과 같아야 한다. 알고리즘에서 바로 따라 나오는 성질이라 구현 점검에 쓸 수 있다. 소스와 타깃의 가이던스 스케일이 다르면 프롬프트가 같아도 성립하지 않는다.
{: .prompt-tip }

계산량은 알고리즘에서 바로 셀 수 있다. 스텝마다 $V^{\text{src}}$와 $V^{\text{tar}}$를 $n_{\text{avg}}$번씩 평가하므로 속도장 평가는 모두 $2\,n_{\max}\,n_{\text{avg}}$회다. 스텝당 한 번 평가하는 인버전 편집도 같은 $n_{\max}$에서 정방향과 역방향에 각각 $n_{\max}$회를 쓴다. 따라서 $n_{\text{avg}}=1$이면 두 방법의 평가 횟수가 같다. 이는 호출 횟수를 센 것이며 실행 시간을 잰 값은 아니다.

## 속도 차이 업데이트를 DDS식 최적화로 볼 수 없는 근거

두 예측의 차이로 이미지를 갱신한다는 점에서 FlowEdit은 [DDS(Delta Denoising Score)](/posts/delta-denoising-score/)나 PDS(Posterior Distillation Sampling)와 비슷해 보인다. 이들은 확산 모델에서 소스와 타깃 프롬프트에 대한 노이즈 예측의 정렬을 손실로 두고, 순전파만으로 그래디언트를 근사한다. 논문은 $V_t^{\Delta}$를 노이즈 예측으로 바꿔 쓰면 DDS와 PDS의 업데이트 어느 쪽과도 다르다고 밝힌다.

속도 차이의 노름을 줄이는 최적화라는 해석에도 반론을 제시한다. 우선 DDS부터가 이 관점에 맞지 않는다. DDS 반복은 DDS 손실을 줄이지 않고 오히려 키우는 경향이 있으며, 기본 반복 횟수를 넘겨 계속하면 편집 품질이 나빠진다. 또한 FlowEdit은 시점을 무작위로 고르지 않고 단조 감소 스케줄을 따른다.

스텝 크기도 자유롭게 조정할 수 있는 학습률이 아니다. $i$번째 반복에서 정확히 $t_{i-1}-t_i$를 써야 하고, 여기서 조금만 벗어나도 결과가 크게 나빠진다. 논문은 이 조건을 스텝 크기의 합이 1이어야 한다고 표현한다. 스텝을 모두 더하면 $\sum_{i=1}^{n_{\max}}(t_{i-1}-t_i) = t_0 - t_{n_{\max}}$이므로, 전체 구간 $[0,1]$을 지날 때 그 크기가 1이 된다. 따라서 편집 강도는 이 계수에 배율을 곱하는 대신 $n_{\max}$로 조절한다.

## 고양이 1000장을 개로 바꿔 잰 수송 비용

인버전 오차의 영향을 없애기 위해 논문은 초기 노이즈를 아는 생성 이미지로 두 방법을 비교한다. Llama3로 "a photo of cat"의 변형 프롬프트를 만들고 SD3로 고양이 이미지 1000장을 생성한 뒤, 프롬프트의 "cat"만 "dog"로 바꿔 편집했다. 분포 정렬은 같은 타깃 프롬프트로 SD3가 생성한 개 이미지 1000장과 비교했다. 네 지표 모두 낮을수록 좋다.

| 지표 | 비교 대상 | 인버전 편집 | FlowEdit |
|---|---|---:|---:|
| MSE (모델 latent 공간) | 소스 ↔ 편집본 | 2239 | 1376 |
| LPIPS (디코딩한 이미지) | 소스 ↔ 편집본 | 0.25 | 0.15 |
| FID | 생성한 개 ↔ 편집한 개 | 55.88 | 51.14 |
| KID | 생성한 개 ↔ 편집한 개 | 0.023 | 0.017 |

위의 두 행은 원본에서 얼마나 멀어졌는지를, 아래 두 행은 결과가 타깃 분포에 얼마나 가까운지를 잰다. 편집을 거의 하지 않으면 MSE와 LPIPS는 낮아지지만 결과가 고양이로 남아 타깃 분포와는 멀어질 수 있으므로, 두 묶음을 함께 봐야 한다. FlowEdit은 양쪽 모두에서 더 낮다. 인버전이 정확한 조건에서 나온 차이이므로, 인버전 편집의 구조 손실을 인버전 오차만으로 설명할 수 없다는 주장을 뒷받침한다. 다만 FID와 KID의 기준은 실제 개 사진이 아니라 SD3가 생성한 이미지다.

![고양이 이미지를 개로 편집한 FlowEdit과 인버전의 결과](/assets/img/posts/flowedit-inversion-free-text-based-editing-using/figure4.jpg){: w="700" }
_그림 2 (논문 Figure 4). 생성한 고양이 이미지(왼쪽)를 FlowEdit(가운데)과 인버전(오른쪽)으로 각각 개로 바꾼 예시다._

## SD3와 FLUX에서 잰 LPIPS와 CLIP의 균형

실제 이미지 평가에는 DIV2K와 로열티 프리 온라인 출처에서 모은 $1024^2$ 크기의 이미지를 70장 넘게 쓰며, 텍스트-이미지 쌍으로는 250개가 넘는다. 소스 프롬프트는 LLaVA-1.5로 얻어 수동으로 다듬었고, 타깃 프롬프트는 직접 작성했다. 소스 프롬프트는 결과에 거의 영향을 주지 않으며 생략할 수도 있다고 한다. 가이던스는 [classifier-free guidance(CFG)](/posts/cfg/) 스케일을 소스와 타깃에 따로 두며, 기본 설정은 다음과 같다.

| 모델 | $T$ | $n_{\max}$ | 소스 CFG | 타깃 CFG | $n_{\text{avg}}$ |
|---|---:|---:|---:|---:|---:|
| SD3 medium | 50 | 33 | 3.5 | 13.5 | 1 |
| FLUX.1 dev | 28 | 24 | 1.5 | 5.5 | 1 |

두 모델 모두 타깃 쪽 가이던스가 더 크다. FLUX는 CFG 값을 모델의 입력 조건으로 받으므로, 두 모델의 스케일을 같은 척도로 비교하기는 어렵다.

비교 대상은 모델마다 다르다. ODE 인버전과 SDEdit은 두 모델 모두에서 비교했고, iRFDS는 SD3에서만, [RF-Inversion](/posts/semantic-image-inversion-and-editing-using-recti/)과 RF Edit은 FLUX에서만 비교했다. RF-Inversion은 작성 시점에 공식 구현이 없어 저자들이 공개된 의사코드와 하이퍼파라미터로 직접 구현했다. 확산 모델용 편집 기법은 플로우 모델에 옮기기 쉽지 않고 모델 차이 때문에 공정한 비교가 어렵다는 이유로 제외했다.

![SD3와 FLUX에서 편집 방법별 LPIPS와 CLIP 비교](/assets/img/posts/flowedit-inversion-free-text-based-editing-using/figure7.png){: w="700" }
_그림 3 (논문 Figure 7). LPIPS는 구조 보존(낮을수록 좋음), CLIP은 텍스트 부합도(높을수록 좋음)를 나타낸다. 이어진 점들은 같은 방법에서 하이퍼파라미터를 바꾼 결과다._

두 지표는 서로 당기는 관계라 한쪽만으로는 우열을 가릴 수 없다. CLIP만 보면 SD3에서는 SDEdit의 일부 설정이, FLUX에서는 RF Edit의 일부 설정과 ODE 인버전이 FlowEdit보다 높다. 그러나 이 점들은 LPIPS도 FlowEdit보다 높아, 텍스트 부합도를 얻는 대신 원본에서 더 멀어진 결과다. 논문은 다른 방법들이 구조를 지키는 대신 편집이 약하거나, 원본의 의미를 크게 고려하지 않고 이미지를 바꾼다고 해석하며, FlowEdit이 둘 사이에서 유리한 균형을 보인다고 평가한다.

정성 비교에서도 같은 경향을 보고한다. 주유소 간판의 "CAFE"를 "FREE"로 바꾸는 예에서 RF-Inversion은 글자를 바꾸지만 원본 구조를 유지하지 못하고, iRFDS는 구조를 어느 정도 지키지만 간판을 완전히 바꾸지 못한다. 케이크 장식을 딸기로 바꾸는 예에서는 모든 방법이 편집에 성공하지만, 배경을 정확히 보존한 것은 FlowEdit뿐이라고 한다.

## 강한 구조 보존이 포즈·배경 편집에서는 제약이 된다

소스 구조에 가까이 머무는 성질은 국소 편집에는 유리하지만, 이미지의 넓은 영역을 크게 바꿔야 할 때는 한계가 된다. 저자들은 포즈와 배경 편집을 그런 사례로 든다.

스타일 편집에서도 기본 하이퍼파라미터는 최적이 아니다. 논문은 마지막 생성 스텝들에서 소스 이미지에 대한 의존을 제거한다. 원본 구조에서 조금 벗어나더라도 스타일을 바꿀 여지를 얻으려는 조정이다. 인버전 경로에서 미세한 질감이 마지막에 바뀐다는 앞의 관찰과도 양립한다.

![텍스트 기반 스타일 편집 결과](/assets/img/posts/flowedit-inversion-free-text-based-editing-using/figure8.jpg){: w="700" }
_그림 4 (논문 Figure 8). 스타일을 바꾸는 대신 원본 구조에서 약간 벗어난 결과다. 첫 행(Minecraft, Painting)은 SD3, 둘째 행(Anime, Disney)은 FLUX를 사용했다._

아키텍처에 의존하지 않는다는 주장은 플로우 모델이라는 범위 안에서 읽어야 한다. 절차에 필요한 것은 텍스트로 조건화한 속도장과 식 (8)의 선형 보간이며, 실험으로 확인한 모델은 SD3와 FLUX다. 하이퍼파라미터는 두 모델에서 서로 다르게 설정했으므로, 새 모델로 옮길 때는 $n_{\max}$와 두 가이던스 스케일을 다시 맞춰야 할 것으로 보인다. $n_{\text{avg}}=1$에서는 업데이트가 뽑힌 노이즈에 따라 달라지므로, 결과를 재현하려면 시드도 함께 기록해야 한다.
