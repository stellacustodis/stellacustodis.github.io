---
title: "Transformers Are Inherently Succinct"
seo_title: "UHAT 논문 리뷰: 트랜스포머는 RNN보다 얼마나 간결한가"
date: 2026-12-26 10:00:00 +0900
permalink: /posts/transformers-are-inherently-succinct/
categories:
  - AI
  - Paper Review
tags: [paper-review, transformer, expressivity, formal-language, verification]
description: "유일 하드 어텐션 트랜스포머(UHAT)가 LTL·RNN보다 지수적으로, 유한 오토마톤보다 이중 지수적으로 간결할 수 있음을 보이고, 비공집합성과 동치성 판정이 EXPSPACE-complete임을 증명한 논문을 정리한다."
related: [attention-is-all-you-need, mamba]
paper:
  authors: "Pascal Bergsträßer, Ryan Cotterell, Anthony W. Lin"
  venue: "ICLR 2026"
  presentation: "Oral"
  institutions: ["RPTU Kaiserslautern-Landau", "ETH Zurich", "Max Planck Institute for Software Systems"]
  arxiv: "https://arxiv.org/abs/2510.19315"
---

고정 정밀도 트랜스포머가 인식하는 언어는 정규 언어의 부분 클래스에 머문다. 이 논문은 인식 가능한 언어의 범위 대신, 같은 언어를 적는 데 필요한 표현의 크기인 간결성(succinctness)을 비교한다. 유일 하드 어텐션 트랜스포머(unique-hard attention transformer, UHAT)는 선형 시간 논리(linear temporal logic, LTL)와 RNN보다 지수적으로, 유한 오토마톤보다 이중 지수적으로 작을 수 있다.

증명의 중심에는 어텐션으로 $0$부터 $2^{2^N}$까지 세는 카운터가 있다. 같은 구성에서 검증의 어려움도 따라 나온다. UHAT가 받아들이는 단어가 있는지, 두 UHAT가 같은 언어를 인식하는지 판정하는 문제는 모두 EXPSPACE-complete다.

## RNN보다 인식 범위가 좁은 모델이 더 작을 수 있는가

고정 정밀도 가정에서 RNN은 모든 정규 언어를 인식할 수 있다. 반면 유한 정밀도 트랜스포머는 세부 가정에 따라 여러 준정규(subregular) 언어 클래스에 대응하고, UHAT는 별-자유(star-free) 언어와 연결된다. $a^{\ast}b^{\ast}$는 별-자유지만 $(aa)^{\ast}$는 그렇지 않다. 인식 범위만 비교하면 RNN이 더 넓으며, 저자들은 트랜스포머의 실제 성능을 근거로 이 비교 축이 가장 유용한지 묻는다.

표현력이 같아도 크기가 크게 다를 수 있다는 사실은 논리와 오토마타 이론에서 이미 알려져 있다. LTL과 counter-free 오토마톤은 모두 별-자유 언어를 표현하지만, 어떤 언어는 다항 크기 LTL 식으로 적히면서 오토마톤으로는 지수 크기를 요구한다(Sistla and Clarke, 1985). 간결한 표현은 분석하기도 어려워서, LTL의 판정 문제는 오토마톤의 대응 문제보다 어렵다. 논문은 이 관계를 트랜스포머로 확장한다.

표현 $\mathcal{R}$의 크기 $\lvert\mathcal{R}\rvert$는 최소 이진 인코딩의 길이다. 두 표현 클래스의 비교에는 방향이 다른 두 정의를 쓴다.

- **$f$-more succinct (정의 2)**: 어떤 언어족 $L_1, L_2, \dots$와 $\mathcal{C}^{(1)}$의 표현 $\mathcal{R}^{(1)}_n$이 있어서, $L_n$을 나타내는 $\mathcal{C}^{(2)}$의 모든 표현이 $\lvert\mathcal{R}^{(2)}_n\rvert \ge f(\lvert\mathcal{R}^{(1)}_n\rvert)$를 만족한다. 언어족 하나만 찾으면 되는 존재 명제이며 하한을 준다.
- **$g$-bounded expansion (정의 3)**: $\mathcal{C}^{(2)}$의 어떤 표현이든 크기 $g(\lvert\mathcal{R}^{(2)}\rvert)$ 이하의 $\mathcal{C}^{(1)}$ 표현으로 옮길 수 있다. 모든 언어에 대한 명제이며 상한을 준다.

“지수적으로 더 간결하다”는 $f(n) \in \Omega(2^{cn^d})$, “이중 지수적으로 더 간결하다”는 $f(n) \in \Omega(2^{2^{cn^d}})$를 뜻하고, $c, d$는 양의 상수다. 지수에 $n^d$를 허용하므로 UHAT의 크기가 $n$에 대한 다항식이기만 하면 격차가 유지된다.

RNN의 크기에는 정밀도 $k$를 일진법(unary)으로 포함한다. 트랜스포머에는 정밀도 $k$를 쓰면서 RNN에는 정밀도 $2^k$를 허용하는 비교를 피하기 위해서다. $k$를 이진법으로 세면 정밀도를 크게 늘려도 표현 크기는 거의 늘지 않아, 비교가 RNN 쪽에 유리해진다.

## 최고 스코어 위치 하나만 복사하는 어텐션

UHAT 층은 폭 $R$의 벡터열 $\boldsymbol{v}_1, \dots, \boldsymbol{v}_N \in \mathbb{Q}^R$을 받는다. 아핀변환 $\boldsymbol{A}, \boldsymbol{B}: \mathbb{Q}^R \to \mathbb{Q}^R$로 스코어를 계산한다.

$$
\mathrm{S}(\boldsymbol{v}_n, \boldsymbol{v}_m) \stackrel{\text{def}}{=} \langle \boldsymbol{A}(\boldsymbol{v}_n), \boldsymbol{B}(\boldsymbol{v}_m) \rangle \tag{2}
$$

마스크를 통과한 위치 가운데 스코어가 최대인 위치를 모으고, 동점이면 가장 왼쪽이나 가장 오른쪽 위치 하나를 고른다. 그 위치의 벡터를 그대로 복사한 것이 어텐션 벡터 $\boldsymbol{a}_n$이고, 층의 출력은 또 다른 아핀변환 $\boldsymbol{C}(\boldsymbol{v}_n, \boldsymbol{a}_n)$이다. 볼 수 있는 위치가 없으면 $\boldsymbol{a}_n = \boldsymbol{0}$이다. 가중 평균이 없으므로 어텐션은 위치 하나를 찾아 읽는 조회 연산으로 동작한다.

마스크는 없음, $m < n$만 보는 strict future masking, $m > n$만 보는 strict past masking의 세 가지다. 별도의 위치 인코딩은 두지 않고, 위치 정보는 마스크와 동점 처리로만 들어온다. ReLU 층은 지정된 좌표 하나에 $\max(0, \cdot)$를 적용한다. 언어 인식기로 쓸 때는 마지막 위치의 출력과 수락 벡터의 내적 $\langle \boldsymbol{t}, \boldsymbol{v}_N \rangle$이 양수인지 본다.

하한 증명은 UHAT를 직접 조립하지 않고 Boolean RASP(B-RASP)를 거친다. B-RASP 프로그램은 위치마다 0 또는 1을 갖는 술어의 열이다. 새 술어는 앞선 술어의 불리언 결합이나 어텐션 연산으로 만든다. 식 (5)의 어텐션 연산을 오른쪽 우선 동점 처리로 적으면 다음과 같다.

$$
P_{t+1}(i) := \blacktriangleright_j\,[\,M(i,j),\ \mathrm{S}(i,j)\,]\ V(i,j) : D(i)
$$

마스크 $M$과 스코어 술어 $\mathrm{S}$를 모두 만족하는 가장 오른쪽 $j$를 찾아 $V(i,j)$를 돌려주고, 그런 $j$가 없으면 기본값 $D(i)$를 돌려준다. 이후의 구성은 대부분 $j < i$와 가장 오른쪽 선택을 결합해 “조건을 만족하는 가장 최근 위치”를 읽는 방식이다.

## 구분자에서 직전 카운터를 읽어 증가를 검사하기

예제 2는 다음 형태의 단어만 받아들이는 프로그램을 다룬다. 이웃한 기호 쌍은 제약 집합 $H$에 속해야 한다.

```text
0000 a_1 # 0001 a_2 # 0010 a_3 # ... # 1111 a_(2^4) #
```

프로그램은 카운터를 생성하지 않고 입력에 적힌 카운터가 올바른지 검사한다. 각 `#`은 직전 `#`을 어텐션으로 찾아 두 비트 블록을 비교한다. $B_k(i)$를 위치 $i$ 앞에 놓인 블록의 $k$번째 비트라고 하면, 부록의 $N$비트 버전은 다음과 같다.

$$
B_{+1}(i) := \blacktriangleright_j [\,j < i,\ Q_\#(j)\,]\ \bigvee_{k=1}^{N} \left( \bigwedge_{r=1}^{k-1} (\neg B_r(i) \wedge B_r(j)) \wedge B_k(i) \wedge \neg B_k(j) \wedge \bigwedge_{r=k+1}^{N} (B_r(i) \leftrightarrow B_r(j)) \right) : 0 \tag{14c}
$$

$k$는 자리올림이 멈추는 자리다. 첫 번째 묶음은 그보다 낮은 자리가 모두 1에서 0으로 넘어갔는지, 가운데 두 항은 $k$번째 자리가 0에서 1로 바뀌었는지, 마지막 묶음은 더 높은 자리가 그대로인지 확인한다. 식의 크기는 $N$에 대해 다항식이지만, 검사를 통과하는 카운터는 $2^N$개의 값을 거친다.

구현으로 옮길 때는 두 곳을 확인해야 한다.

**비트 번호의 방향.** 식 (14c)가 성립하려면 $k=1$이 최하위 비트여야 한다. 부록의 식 (14a)–(14b)는 `#`에서 가까운 비트부터 번호를 매기므로 이 조건에 맞는다. 본문 예제 2의 비트 단어 $b_1 \dots b_4$를 왼쪽부터 읽으면 `0001`에서 `0010`으로 가는 증가가 같은 형태의 식 (7)을 통과하지 못한다. 구현에서는 부록의 번호를 따라야 한다.

**증가와 순환의 결합.** 타일링에 쓰는 카운터는 $2^N-1$ 다음에 0으로 돌아가므로, 증가 검사 $B_{+1}$과 순환 검사 $B_{1\to0}$이 따로 있다. arXiv v3의 식 (14e)는 기본값을 $B_{1\to0}(i) \wedge B_{+1}(i)$로 적는다. 그런데 $B_{1\to0}(i)$는 현재 비트가 모두 0일 것을, $B_{+1}(i)$는 어떤 비트가 1일 것을 요구하므로 둘은 동시에 참이 될 수 없고, 인쇄된 식을 그대로 쓰면 $B$는 어떤 입력에서도 0이 된다. 같은 식의 스코어 술어가 “둘 다 거짓인 위치”를 위반으로 찾는다는 점까지 고려하면, 의도된 결합은 $\vee$로 해석할 수 있다.

다음은 식 (6)의 어텐션 의미와 카운터 가젯을 옮긴 참조 코드이며, 위의 해석에 따라 `or`를 사용한다. `word`는 “$N$비트, 기호 하나, `#`”이 반복되는 기호열이라고 전제한다. 이 형식 자체는 별도의 가젯이 검사한다.

```python
def attend_right(length, score, value, default):
    """j < i 중 score(i, j)가 참인 가장 오른쪽 j를 읽는다."""
    out = []
    for i in range(length):
        j = next((j for j in reversed(range(i)) if score(i, j)), None)
        out.append(bool(default(i) if j is None else value(i, j)))
    return out


def check_column_counter(word, N):
    L = len(word)
    is_bit = [c in ("0", "1") for c in word]
    is_sep = [c == "#" for c in word]

    # B[k][i]: i의 왼쪽에서 가까운 순서로 k+1번째 비트. B[0]이 최하위 비트다.
    B = [attend_right(L, lambda i, j: is_bit[j],
                      lambda i, j: word[j] == "1", lambda i: False)]
    for _ in range(1, N):
        prev = B[-1]
        B.append(attend_right(L, lambda i, j: is_bit[j],
                              lambda i, j: prev[j], lambda i: False))

    def zeros(i):
        return not any(B[k][i] for k in range(N))

    def ones(i):
        return all(B[k][i] for k in range(N))

    def incremented(i, j):
        return any(
            all(not B[r][i] and B[r][j] for r in range(k))
            and B[k][i] and not B[k][j]
            and all(B[r][i] == B[r][j] for r in range(k + 1, N))
            for k in range(N)
        )

    plus_one = attend_right(L, lambda i, j: is_sep[j],
                            incremented, lambda i: False)
    # 첫 '#'에는 비교 대상이 없으므로 블록이 0인지만 확인한다.
    wrap = attend_right(L, lambda i, j: is_sep[j],
                        lambda i, j: zeros(i) and ones(j), zeros)
    ok = [p or w for p, w in zip(plus_one, wrap)]

    # 앞선 '#'에 위반이 있으면 거짓, 없으면 현재 위치의 판정을 쓴다.
    result = attend_right(L, lambda i, j: is_sep[j] and not ok[j],
                          lambda i, j: False, lambda i: ok[i])
    return result[-1]
```

마지막 `result`의 구성은 부록 A.2의 여러 가젯(식 13, 14e, 16e, 17c)에서 반복된다. 위반 위치를 스코어 술어로 찾아 있으면 0을, 없으면 현재 위치의 판정을 돌려주므로, “모든 위치에서 조건이 성립한다”는 검사가 마지막 위치의 출력 하나로 모인다.

## 타일링의 행을 쌓아 이중 지수 길이를 강제하기

카운터 하나로는 최단 단어의 길이가 $N$에 대해 지수적으로 커진다. 한 단계 더 올리기 위해 논문은 $2^N$-타일링 문제를 부호화한다. 타일은 왼쪽·위·오른쪽·아래 값을 나타내는 음이 아닌 정수 네 개의 튜플이고, 폭 $2^N$과 임의의 높이 $M$을 가진 격자를 채워야 한다. 이웃한 변의 값이 같고, 바깥 경계의 값이 0이며, 마지막 칸이 지정된 타일 $\boldsymbol{t}_{fin}$이어야 한다. $N$을 일진법으로 줄 때 이 문제는 EXPSPACE-complete다.

각 칸을 $N$비트 열 번호, 타일, `#`의 순서로 적고 아래 행부터 이어 붙이면 격자가 단어 하나가 된다. 보조정리 8의 B-RASP 프로그램은 이 단어를 다섯 가젯으로 검사한다.

| 가젯 | 검사하는 조건 | 어텐션이 주로 읽는 위치 |
|---|---|---|
| A | 입력이 “$N$비트, 타일, `#`”의 반복인가 | 바로 앞 위치 |
| B | 열 번호가 0부터 $2^N-1$까지 세고 다시 0으로 돌아가는가 | 직전 `#` |
| C | 마지막 칸이 열 번호 $1^N$과 타일 $\boldsymbol{t}_{fin}$인가 | 직전 타일 |
| D | 격자 네 변의 바깥쪽 값이 0인가 | 같은 열 번호의 이전 `#`, 마지막 행의 첫 칸 등 |
| E | 가로·세로로 이웃한 타일의 값이 맞는가 | 직전 `#`, 같은 열 번호의 가장 최근 `#` |

핵심은 가젯 E의 세로 검사다. 타일 집합을 $T$라 하고, 술어 $T_{\boldsymbol{t}}(i)$는 위치 $i$에서 본 직전 타일이 $\boldsymbol{t}$임을 뜻한다.

$$
E_\downarrow(i) := \blacktriangleright_j \left[\, j < i,\ Q_\#(j) \wedge \bigwedge_{k=1}^{N} (B_k(i) \leftrightarrow B_k(j)) \,\right] \bigvee_{\substack{\boldsymbol{t}, \boldsymbol{t}' \in T, \\ \mathrm{down}(\boldsymbol{t}) = \mathrm{up}(\boldsymbol{t}')}} (T_{\boldsymbol{t}}(i) \wedge T_{\boldsymbol{t}'}(j)) : 1 \tag{17b}
$$

바로 아래 칸은 입력에서 $2^N$칸 앞에 있다. 어텐션은 그 거리를 세지 않고 열 번호의 $N$비트가 일치하는 가장 최근 `#`을 찾는다. 비트 비교 $N$개만으로 지수적으로 먼 위치를 지정하는 셈이다. 첫 행에는 일치하는 과거 위치가 없으므로 기본값 1로 통과한다.

이중 지수 길이는 튜링 기계를 이 격자에 넣어 얻는다(정리 15).

1. $2^n$비트 이진 카운터를 모두 0에서 모두 1까지 증가시키는 튜링 기계 $\mathcal{M}_n$을 만든다. 초기화에는 $n$에 선형인 개수의 상태가, 증가 연산에는 상수 크기의 기계가 필요하다. 유일한 수락 실행의 길이는 $2^{2^n}$ 이상이다.
2. 튜링 기계의 각 구성을 타일 한 행으로 부호화한다(van Emde Boas, 1997). 다항식 $p$에 대해 폭 $2^{p(n)}$인 타일링 인스턴스의 크기는 $n$에 다항식이고, 올바른 타일링은 최소 $2^{2^n}$개의 행을 갖는다.
3. 이 인스턴스를 검사하는 UHAT $\mathcal{T}_n$은 $n$에 다항 크기지만, 받아들이는 가장 짧은 단어의 길이는 $2^{2^n}$ 이상이다. $\mathcal{T}_n$이 인식하는 언어를 $L_n$으로 둔다.

지수가 두 번 쌓이는 이유는 카운터가 두 겹이기 때문이다. 열 번호가 지수 폭의 테이프를 지정하고, 그 테이프에 적힌 $2^n$비트 카운터가 다시 $2^{2^n}$개의 값을 거친다. UHAT는 전체 카운터를 한 벡터에 저장하지 않고, 입력에 펼쳐진 값이 국소 규칙을 지키는지만 확인한다.

## 비트 일치 개수를 내적으로 세는 스코어

보조정리 9는 위 프로그램을 다항 시간에 UHAT로 옮긴다. 임의의 B-RASP가 대상은 아니다. 마스크와 동점 처리 방향에는 제약이 없지만, 스코어 술어는 다음 형태여야 한다.

$$
\mathrm{S}(j) \wedge \bigwedge_{k \in K} (P_k(i) \leftrightarrow P_k(j))
$$

$j$에만 의존하는 조건과 비트 동등 비교만 허용하는 셈이다. 논문은 이를 다음 스코어로 구현한다.

$$
\left( \sum_{k \in K} \big( P_k(i)P_k(j) + (1-P_k(i))(1-P_k(j)) \big) \right) - (1-\mathrm{S}(j)) \tag{20}
$$

합의 각 항은 두 비트가 같으면 1, 다르면 0이다. 따라서 합은 일치한 비트의 수이고, 마지막 항은 $\mathrm{S}(j)$가 거짓일 때 1을 뺀다. 스코어는 모든 비트가 일치하고 $\mathrm{S}(j)=1$일 때만 최댓값 $\lvert K\rvert$에 도달한다. 같은 식을 내적으로 풀어쓰면 $\boldsymbol{A}$는 $P_k(i)$, $1-P_k(i)$와 상수 1을, $\boldsymbol{B}$는 $P_k(j)$, $1-P_k(j)$와 $\mathrm{S}(j)-1$을 내보내면 된다. 필요한 좌표 수는 $\lvert K\rvert$에 선형이다.

불리언 연산은 아핀변환과 ReLU로 계산한다. 이미 계산된 부분식의 값을 $R_k$, $R_\ell$이라 하면 부정은 $1-R_k$, 논리곱은 $\max\lbrace 0, R_k + R_\ell - 1\rbrace$이고, 논리합은 드모르간 법칙으로 바꾼다. 술어 하나에 추가되는 층의 수는 그 술어의 서술 크기에 선형이므로 전체 층 수도 다항식이다.

B-RASP와 UHAT는 일치하는 위치가 없을 때 다르게 동작한다. B-RASP는 기본값으로 넘어가지만, argmax는 조건을 만족하지 않는 위치라도 하나를 고른다. 그래서 선택된 위치 $o(i)$가 실제로 조건을 만족하는지 다시 확인해야 한다.

$$
R(i) := \mathrm{S}(o(i)) \wedge \bigwedge_{k \in K} (P_k(i) \leftrightarrow P_k(o(i))) \tag{22}
$$

최종 출력은 $R(i)$가 참이면 $V(i, o(i))$, 거짓이면 $D(i)$다.

구현할 때는 마스크가 비는 위치도 따로 확인해야 한다. strict future masking의 첫 위치에서는 $\boldsymbol{a}_1 = \boldsymbol{0}$이다. 논문의 서술은 중간 성분으로 $1-\mathrm{S}(i)$를 만든 뒤 $\mathrm{S}(o(i))$를 전달한다. 이 성분만 보관하고 $\boldsymbol{C}$에서 1로부터 빼면 영벡터가 $\mathrm{S}(o(1))=1$로 해석된다. 그러면 $K$가 비어 있거나 $K$의 술어가 첫 위치에서 모두 0일 때 $R(1)=1$이 되어 기본값 분기를 타지 못한다. $\mathrm{S}(j)$ 자체를 성분으로 보관하면 영벡터가 0을 내므로 $R(1)=0$이 된다. 식 (20)에 필요한 $\mathrm{S}(j)-1$은 여기서 아핀변환으로 얻을 수 있다.

## UHAT를 LTL로 옮길 때 지수에 머무는 이유

반대 방향에서는 임의의 UHAT를 지수 크기의 LTL 식으로 옮긴다(명제 13). Yang et al. (2024)의 변환은 B-RASP를 먼저 거치면서 이중 지수 크기가 되었다. 새 변환은 각 층의 출력 벡터를 직접 열거한다. 이 열거가 가능하려면 등장하는 값의 종류가 너무 많지 않아야 한다.

**값의 비트 길이(명제 12).** UHAT $\mathcal{T}$에 적힌 유리수의 분모들의 최소공배수를 $D$라 하면 $D$의 비트 길이는 $\lvert\mathcal{T}\rvert^2$ 이하다. $\ell$번째 층의 공통 분모가 $d_\ell$이면 어텐션 층을 지난 뒤의 공통 분모로 $d_{\ell+1} = D \cdot d_\ell$을 쓸 수 있고, ReLU는 분모를 바꾸지 않는다. 층이 최대 $\lvert\mathcal{T}\rvert$개이므로 분모의 비트 길이는 $(\lvert\mathcal{T}\rvert+1)\log D$ 이하다. 분자의 비트 길이도 폭이 $R$인 어텐션 층마다 $\log R + \log D + O(1)$만큼 더해질 뿐이다.

이 논법은 스코어가 위치의 순위를 정하는 데만 쓰인다는 UHAT의 정의에 기댄다. 스코어 하나의 비트 길이는 입력에 대해 이차로 커질 수 있지만, 다음 층으로 전달되는 것은 선택된 벡터의 복사본이다. 스코어 값이 출력에 섞여 비트 길이가 층마다 배로 늘어난다면 다항 상한이 유지되지 않는다.

이제 가능한 값의 집합 $F$는 지수 크기로 제한되고 지수 시간에 열거할 수 있다.

**층별 LTL 식(명제 13).** $\varphi^\ell_{\boldsymbol{v}}$를 “$\ell$번째 층이 현재 위치에서 벡터 $\boldsymbol{v}$를 출력한다”는 LTL 식으로 정의하고 층을 따라 귀납한다. strict future masking과 오른쪽 우선 동점 처리를 쓰는 층은 다음과 같다. 굵은 $\mathbf{S}$는 LTL의 Since 연산자, $\mathbf{P}$는 “과거 어느 시점에”를 뜻하는 연산자이며, 두 인자를 받는 $\mathrm{S}$는 어텐션 스코어다.

$$
\varphi_{\boldsymbol{v}}^{\ell+1} := \bigvee_{\substack{\boldsymbol{u},\boldsymbol{a} \in F^R, \\ \boldsymbol{C}(\boldsymbol{u},\boldsymbol{a}) = \boldsymbol{v}}} \varphi_{\boldsymbol{u}}^{\ell} \wedge \left( \left( \bigvee_{\substack{\boldsymbol{b} \in F^R, \\ \mathrm{S}(\boldsymbol{u},\boldsymbol{b}) < \mathrm{S}(\boldsymbol{u},\boldsymbol{a})}} \varphi_{\boldsymbol{b}}^{\ell} \right) \mathbf{S} \left( \varphi_{\boldsymbol{a}}^{\ell} \wedge \neg \mathbf{P} \bigvee_{\substack{\boldsymbol{b} \in F^R, \\ \mathrm{S}(\boldsymbol{u},\boldsymbol{b}) > \mathrm{S}(\boldsymbol{u},\boldsymbol{a})}} \varphi_{\boldsymbol{b}}^{\ell} \right) \right) \tag{26}
$$

바깥 논리합은 현재 벡터 $\boldsymbol{u}$와 선택된 벡터 $\boldsymbol{a}$의 조합 가운데 출력이 $\boldsymbol{v}$인 것을 열거한다. Since의 오른쪽 인자는 $\boldsymbol{a}$가 놓인 과거 위치를 가리키면서 그보다 앞에 더 높은 스코어가 없음을 요구한다. 왼쪽 인자는 그 위치와 현재 사이의 모든 스코어가 더 낮을 것을 요구한다. 사이에 동점도 허용하지 않으므로 가장 오른쪽의 최대 위치가 정해진다.

아핀변환과 스코어 비교는 식을 만드는 동안 유한한 벡터 조합에 대해 미리 계산된다. 완성된 LTL 식은 어떤 위치가 선택되는지만 표현한다. 한 층의 식은 이전 층의 식 $\lvert F\rvert^{O(R)}$개에 의존하므로, 층이 $m$개이고 최대 폭이 $R'$이면 총 $\lvert F\rvert^{O(R'm)}$이 된다. $\lvert F\rvert$는 $2^{\mathrm{poly}(\lvert\mathcal{T}\rvert)}$ 이하이고 $R'm$도 $\lvert\mathcal{T}\rvert$에 다항적이므로, 거듭제곱한 뒤에도 전체는 단일 지수 크기에 머문다.

## LTL·RNN·오토마톤에서 벌어지는 크기 격차

앞에서 만든 언어족 $L_n$은 크기가 $n$에 다항식인 UHAT로 인식되지만 최단 단어가 $2^{2^n}$ 이상이다. 다른 표현의 하한은 “작은 표현은 이렇게 긴 최단 단어를 강제할 수 없다”는 논법으로 얻는다.

**LTL(정리 15).** LTL 식은 지수 크기의 유한 오토마톤으로 바뀌므로, 최단 수락 단어의 길이는 식의 크기에 지수적인 값을 넘지 못한다. $L_n$을 인식하는 LTL 식을 $\varphi_n$이라 하면 어떤 상수 $c$에 대해 $2^{2^n} \le 2^{c\lvert\varphi_n\rvert}$ 꼴의 관계가 필요하고, 로그를 취하면 $\lvert\varphi_n\rvert$은 $n$에 지수적이어야 한다.

**유한 오토마톤(정리 17).** 비어 있지 않은 언어를 인식하는 오토마톤은 크기에 선형인 길이 이하의 단어를 받아들인다. 따라서 $L_n$의 오토마톤은 이중 지수 크기가 필요하다.

**RNN(따름정리 18).** 정밀도 $k$, 은닉 차원 $D$인 RNN은 $2^{kD}$개 상태의 오토마톤으로 나타낼 수 있다(명제 1). 여기에 정리 17을 결합하면 $kD$가 $n$에 지수적으로 커야 하고, $k$와 $D$ 가운데 적어도 한쪽은 $\sqrt{kD}$ 이상이다. $k$는 일진법으로 크기에 포함되고 $D$차원 초기 상태도 표현의 일부이므로 RNN의 크기 역시 지수적이다. 저자들은 이 결과가 상태 공간 모델(state-space model, SSM)에도 적용된다고 적는다.

이 하한들은 언어족 $L_n$에서 성립한다. 반대편의 상한은 임의의 표현을 다른 표현으로 옮기는 변환의 크기로 정해진다.

| 상대 표현 | UHAT에서 상대 표현으로 | 상대 표현에서 UHAT로 |
|---|---|---|
| LTL | 지수 크기(명제 13) | 다항 크기(명제 16) |
| 유한 오토마톤 | LTL을 거쳐 이중 지수 크기 | counter-free 오토마톤에 한해 지수 크기 |

가운데 열의 상한은 정리 15·17의 하한과 지수·이중 지수라는 등급에서 맞물린다. 지수 안의 다항식 차수까지 일치한다는 뜻은 아니다. RNN에 대해 논문이 제시하는 것은 하한이며, UHAT를 RNN으로 옮길 때의 크기 상한은 따로 적지 않는다.

LTL에서 UHAT로 가는 변환이 다항 크기인 이유는 Since 연산이 어텐션 한 번으로 표현되기 때문이다(명제 16). $\varphi_1\,\mathbf{S}\,\varphi_2$를 위치 $i$에서 계산할 때, $\neg\varphi_1 \vee \varphi_2$가 참인 가장 최근 위치 $j < i$를 찾아 $\varphi_2(j)$를 출력한다. $j$와 $i$ 사이에서는 $\varphi_1$이 계속 참이므로 $\varphi_2(j)$가 참이면 Since가 성립한다. $\varphi_2(j)$가 거짓이면 $\varphi_1(j)$도 거짓이어서 더 이른 위치는 증거가 될 수 없다. Until은 마스크와 동점 처리 방향을 뒤집어 같은 방식으로 처리한다.

반대로 UHAT의 어텐션을 LTL로 옮긴 식 (26)은 가능한 벡터 값을 열거한다. $N$비트 열 번호의 일치를 식 (20)은 $N$개 항의 합으로 검사하지만, 값마다 분기를 만들면 $2^N$개가 필요하다. 정리 15에 따르면 $L_n$에서는 다른 방식으로 식을 적더라도 지수적 증가를 피할 수 없다.

## 동점 처리 방향이 바꾸는 검증 복잡도

비공집합성(non-emptiness)은 모델이 받아들이는 단어가 하나라도 있는지 묻는다. 하한은 타일링 문제를 B-RASP와 UHAT로 차례로 환원해 얻는다. 상한은 UHAT를 지수 크기의 LTL 식으로 바꾼 뒤, LTL 비공집합성을 식의 크기에 다항적인 공간에서 푸는 기존 절차를 적용해 얻는다. 두 방향을 합치면 EXPSPACE-complete다(정리 4). 저자들은 표준적인 복잡도 이론의 가정 아래에서 이 판정을 이중 지수보다 적은 시간에 끝내는 알고리즘은 없다고 설명한다.

| 표현 | 비공집합성 판정 |
|---|---|
| 결정적 유한 오토마톤 | 다항 시간 |
| $\mathbf{P}$만 또는 $\mathbf{F}$만 쓰는 LTL | NP-complete |
| LTL | PSPACE-complete |
| UHAT, strict future·왼쪽 우선 또는 strict past·오른쪽 우선 | NEXP에 속함 |
| UHAT, strict future·오른쪽 우선 또는 strict past·왼쪽 우선 | EXPSPACE-hard |
| UHAT 전체 | EXPSPACE-complete |

strict future masking을 고정해도 동점에서 왼쪽을 고르면 NEXP 상한이, 오른쪽을 고르면 EXPSPACE 하한이 성립한다. 오른쪽 우선 규칙은 같은 열 번호의 가장 최근 위치를 찾게 해 주며, 타일링 구성이 여기에 의존한다. 왼쪽 우선이면 명제 13의 LTL 식이 Since 없이 $\mathbf{P}$만으로 적히고, 이 조각의 비공집합성이 NP-complete이므로 지수 크기 식에 대해 NEXP 상한이 나온다(따름정리 14). Jerad et al. (2025)은 이 제한된 UHAT의 표현력이 해당 LTL 조각과 같음을 먼저 보였지만, 그 변환은 이중 지수 크기였다.

두 UHAT의 동치성 판정도 EXPSPACE-complete다(정리 19). 공집합을 인식하는 고정된 UHAT와 비교하면 비공집합성 문제가 환원되고, 상한은 두 모델을 LTL로 옮겨 동치성을 검사하는 방식으로 얻는다.

Sälzer et al. (2025)은 고정 정밀도 트랜스포머의 검증이 NEXP-hard임을 보였고, 그 기법에서는 오토마톤 대비 단일 지수의 간결성이 따라 나온다. 그 모델은 소프트 어텐션과 하드 어텐션을 함께 쓰고 임의의 고정 정밀도 위치 인코딩을 허용한다. 이번 논문은 유일 하드 어텐션과 위치 마스킹만으로 더 강한 하한을 얻는다.

## 고정 정밀도 softmax까지 남은 간극

간결성 정리의 대상은 UHAT다. 저자들은 UHAT의 표현력 경계가 고정 정밀도 softmax 트랜스포머의 경계로 이어진다는 Jerad et al. (2025)의 결과를 인용하고, UHAT가 고정 정밀도 softmax 트랜스포머를 과대근사(overapproximate)한다고 적는다. UHAT가 작게 적는 언어를 softmax 모델도 작게 적는다는 결론은 이 관계만으로 나오지 않는다. softmax와 평균 하드 어텐션(average-hard attention)의 간결성은 후속 연구로 남아 있으므로, 이 논문의 지수·이중 지수 격차를 실제 softmax 모델의 성질로 바로 읽을 수는 없다.

정밀도에 관한 주장에도 조건이 있다. UHAT의 상한은 임의의 유리수 가중치에서 증명되고, 하한은 고정 정밀도 정수로 제한해도 성립한다. 고정 정밀도는 값마다 쓰는 비트 수가 입력 길이와 무관하다는 뜻이다. 부동소수점 덧셈은 결합법칙을 만족하지 않으므로, 저자들은 고정된 결정적 계산 순서를 전제한다. 다른 순서에서는 결합법칙에 기대는 증명 단계를 다시 확인해야 한다.

격차는 특정 언어족의 존재로 증명된다. 모든 언어에서 UHAT가 더 작다는 뜻이 아니며, $(aa)^{\ast}$처럼 별-자유가 아닌 언어는 크기를 키워도 UHAT로 인식할 수 없다. 작은 UHAT가 존재한다는 사실과 학습으로 그 가중치를 찾을 수 있다는 주장도 별개다. 저자들은 간결한 트랜스포머의 학습 가능성을 열린 문제로 두고, 관련 실증 근거가 엇갈린다고 적는다.

EXPSPACE 하한 역시 최악의 경우에 대한 결과이고, 큰 카운터를 부호화하는 모델에 의존한다. 논문은 그런 카운터를 만들 수 없는 하위 클래스를 찾아 검증 복잡도를 낮추는 방향과, 기호적 방법·시뮬레이션 같은 자동 검증 기법을 트랜스포머에 적용하는 방향을 과제로 제시한다. 동점 처리 방향에 따라 상한이 달라진 따름정리 14는 구조적 제약으로 검증 비용을 낮출 수 있음을 보여주는 예다.
