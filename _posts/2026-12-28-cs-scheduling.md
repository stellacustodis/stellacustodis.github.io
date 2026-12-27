---
title: "스케줄링과 대기열"
date: 2026-12-28 05:08:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, operating-system, scheduling, queueing-theory, llm-serving]
description: "FCFS부터 MLFQ까지의 스케줄링과 리틀의 법칙, M/M/1 대기열을 유도하고 LLM 서빙의 연속 배치와 KV 캐시 선점을 같은 틀로 설명한다."
permalink: /posts/cs-scheduling/
math: true
---

[vLLM 논문 리뷰](/posts/efficient-memory-management-for-large-language-m/)의 실험에서 요청률을 올리면 정규화 지연은 완만하게 늘다가, 시스템의 처리 용량을 넘으면 급증한다. 용량을 넘은 뒤의 급증은 계산이 갑자기 느려져서 생기는 일이 아니다. 요청이 빠져나가는 속도보다 들어오는 속도가 빨라 줄이 계속 길어지는 것이다.

이 곡선을 이해하려면 두 질문에 답해야 한다. 기다리는 작업 가운데 누구를 먼저 실행할 것인가, 그리고 줄은 얼마나 길어지는가. 앞의 것이 스케줄링이고 뒤의 것이 대기열 이론이다. 운영체제의 CPU 스케줄러에서 출발해 같은 원리가 LLM 서빙의 배치와 KV 캐시 선점에서 어떻게 나타나는지 차례로 본다.

## 반환 시간과 응답 시간은 다른 순서를 고른다

스케줄러의 좋고 나쁨은 무엇을 재느냐에 달려 있다. **반환 시간**(turnaround time)은 작업이 도착해서 끝날 때까지 걸린 시간이고, **응답 시간**(response time)은 도착해서 처음 실행될 때까지 걸린 시간이다.

$$
T_{\text{turnaround}} = t_{\text{finish}} - t_{\text{arrive}}
$$

$$
T_{\text{response}} = t_{\text{first run}} - t_{\text{arrive}}
$$

밤새 도는 일괄 작업에는 반환 시간이, 사람이 화면 앞에서 기다리는 작업에는 응답 시간이 중요하다. LLM 서빙의 첫 토큰 지연은 응답 시간과 비슷하지만 같지는 않다. 첫 토큰은 프롬프트를 처리하는 프리필이 끝나야 나오므로, 줄에서 기다린 시간에 프리필 시간이 더해진다.

기본 정책은 세 가지다.

- FCFS(first-come, first-served): 도착한 순서대로 끝까지 실행한다.
- SJF(shortest job first): 기다리는 작업 중 가장 짧은 것을 골라 끝까지 실행한다.
- 라운드로빈(round-robin): 정해진 시간인 타임 슬라이스(time slice)만큼 실행한 뒤 줄의 맨 뒤로 보낸다.

길이가 6, 3, 1인 작업 A, B, C가 시각 0에 이 순서로 도착했다고 하자. CPU는 하나이고 전환 비용은 0이다. 각 칸은 시각 0부터 9까지 한 단위 시간 동안 실행한 작업이다.

```text
시각                 0 1 2 3 4 5 6 7 8 9
FCFS                 A A A A A A B B B C
SJF                  C B B B A A A A A A
라운드로빈 슬라이스1 A B C A B A B A A A
라운드로빈 슬라이스3 A A A B B B C A A A
```

| 정책 | 완료 시각 A, B, C | 평균 반환 시간 | 첫 실행 A, B, C | 평균 응답 시간 |
|---|---|---:|---|---:|
| FCFS | 6, 9, 10 | 25/3 ≈ 8.33 | 0, 6, 9 | 5 |
| SJF | 10, 4, 1 | 5 | 4, 1, 0 | 5/3 ≈ 1.67 |
| 라운드로빈, 슬라이스 1 | 10, 7, 3 | 20/3 ≈ 6.67 | 0, 1, 2 | 1 |
| 라운드로빈, 슬라이스 3 | 10, 6, 7 | 23/3 ≈ 7.67 | 0, 3, 6 | 3 |

FCFS에서는 길이 1인 C가 앞의 9단위를 모두 기다린다. 반환 시간은 SJF가, 응답 시간은 슬라이스 1인 라운드로빈이 가장 좋다. 슬라이스를 3으로 늘리면 두 값이 모두 FCFS 쪽으로 움직인다. 슬라이스가 가장 긴 작업보다 길면 라운드로빈은 FCFS와 같아진다.

모든 작업이 동시에 도착하고 길이를 안다면 SJF의 평균 반환 시간이 최소다. 이유는 이웃한 두 작업을 바꿔 보면 드러난다. 시각 $s$부터 길이 $a$인 작업과 길이 $b$인 작업이 이어서 실행되고 $a > b$라고 하자. 두 작업의 완료 시각 합은 순서에 따라 다음과 같다.

$$
\begin{aligned}
\text{long first:}\quad & (s+a) + (s+a+b) \\
\text{short first:}\quad & (s+b) + (s+a+b)
\end{aligned}
$$

짧은 것을 앞에 두면 합이 $a-b$만큼 줄고, 두 작업이 함께 차지하는 구간은 그대로라 다른 작업의 완료 시각은 변하지 않는다. 긴 작업이 짧은 작업 바로 앞에 있는 순서는 이렇게 매번 개선할 수 있으므로, 더 개선할 곳이 없는 순서는 길이순이다.

이 증명은 동시 도착을 가정했다. 작업이 시차를 두고 오면 이미 실행 중인 작업을 멈출 수 있는지가 중요해진다. 실행 중인 작업에서 CPU를 회수하는 것을 **선점**(preemption)이라 한다. SJF에 선점을 더해, 남은 시간이 가장 짧은 작업을 매 순간 고르는 정책이 STCF(shortest time-to-completion first)다.

다음 C 프로그램은 위의 동시 도착 외에 두 조건을 더 추적한다. 하나는 B와 C가 시각 1과 2에 도착하는 경우이고, 다른 하나는 세 작업의 길이가 모두 4인 경우다. 라운드로빈에서 도착과 슬라이스 만료가 겹치면 새로 도착한 작업이 먼저 줄을 선다.

{% raw %}
```c
#include <stdio.h>

enum { N = 3, MAX_T = 32 };
enum policy { SJF, STCF, RR };
struct job { char name; int arrive, run; };

/* 도착한 작업 중 남은 시간이 가장 짧은 것. 없으면 -1. */
static int shortest(const struct job *jobs, const int *left, int t)
{
    int best = -1;
    for (int i = 0; i < N; i++)
        if (jobs[i].arrive <= t && left[i] > 0 && (best < 0 || left[i] < left[best]))
            best = i;
    return best;
}

/* 한 단위씩 실행하며 추적한다. slice는 RR에서만 쓴다. */
static void trace(const char *label, const struct job *jobs, enum policy policy, int slice)
{
    int left[N] = {0}, queue[N + MAX_T] = {0}, head = 0, tail = 0;
    int cur = -1, used = 0, done = 0, turnaround = 0, response = 0;
    char line[MAX_T + 1] = {0};

    for (int i = 0; i < N; i++) left[i] = jobs[i].run;
    for (int t = 0; done < N && t < MAX_T; t++) {
        for (int i = 0; i < N; i++)     /* 새 도착이 만료된 작업보다 먼저 줄을 선다 */
            if (jobs[i].arrive == t) queue[tail++] = i;
        if (policy == RR) {
            if (cur >= 0 && used == slice) { queue[tail++] = cur; cur = -1; }
            if (cur < 0 && head < tail) { cur = queue[head++]; used = 0; }
        } else if (policy == STCF || cur < 0) {
            cur = shortest(jobs, left, t);
        }
        line[t] = cur < 0 ? '.' : jobs[cur].name;
        if (cur < 0) continue;
        if (left[cur] == jobs[cur].run) response += t - jobs[cur].arrive;
        used++;
        if (--left[cur] == 0) {
            turnaround += t + 1 - jobs[cur].arrive;
            done++;
            cur = -1;
        }
    }
    printf("%s %s  평균 반환 %.2f  평균 응답 %.2f\n", label, line,
           (double)turnaround / N, (double)response / N);
}

int main(void)
{
    const struct job together[N] = {{'A', 0, 6}, {'B', 0, 3}, {'C', 0, 1}};
    const struct job staggered[N] = {{'A', 0, 6}, {'B', 1, 3}, {'C', 2, 1}};
    const struct job equal[N] = {{'A', 0, 4}, {'B', 0, 4}, {'C', 0, 4}};
    trace("동시 도착 SJF ", together, SJF, 0);
    trace("동시 도착 RR1 ", together, RR, 1);
    trace("동시 도착 RR3 ", together, RR, 3);
    trace("시차 도착 SJF ", staggered, SJF, 0);
    trace("시차 도착 STCF", staggered, STCF, 0);
    trace("시차 도착 RR1 ", staggered, RR, 1);
    trace("같은 길이 SJF ", equal, SJF, 0);
    trace("같은 길이 RR1 ", equal, RR, 1);
    return 0;
}
```

```text
동시 도착 SJF  CBBBAAAAAA  평균 반환 5.00  평균 응답 1.67
동시 도착 RR1  ABCABABAAA  평균 반환 6.67  평균 응답 1.00
동시 도착 RR3  AAABBBCAAA  평균 반환 7.67  평균 응답 3.00
시차 도착 SJF  AAAAAACBBB  평균 반환 6.67  평균 응답 3.33
시차 도착 STCF ABCBBAAAAA  평균 반환 5.00  평균 응답 0.00
시차 도착 RR1  ABACBABAAA  평균 반환 6.00  평균 응답 0.33
같은 길이 SJF  AAAABBBBCCCC  평균 반환 8.00  평균 응답 4.00
같은 길이 RR1  ABCABCABCABC  평균 반환 11.00  평균 응답 1.00
```
{% endraw %}

시차 도착에서 선점 없는 SJF는 A를 끝까지 실행한 뒤에야 B와 C를 본다. 실행 순서는 `AAAAAACBBB`이고 평균 반환 시간은 20/3이다. 길이를 전혀 모르는 라운드로빈이 `ABACBABAAA`로 6을 내어 오히려 낫고, STCF는 `ABCBBAAAAA`로 5까지 줄인다. SJF가 최적이라는 말은 동시 도착이라는 조건과 함께 써야 한다.

길이가 같은 세 작업에서는 라운드로빈의 약점이 드러난다. 차례로 실행하면 완료 시각이 4, 8, 12로 평균 8이지만, 한 단위씩 번갈아 실행하면 10, 11, 12로 평균 11이다. 모두를 조금씩 진행시키는 정책은 모두를 늦게 끝낸다.

## 길이를 모르는 스케줄러: MLFQ와 공정 스케줄링

SJF와 STCF는 작업의 길이를 미리 알아야 한다. 운영체제는 프로세스가 언제 끝날지 모르고, LLM 서버도 출력이 몇 토큰에서 멈출지 모른다. MLFQ(multi-level feedback queue)는 지금까지 쓴 시간을 관찰해 길이를 짐작한다. 우선순위가 다른 큐를 여러 개 두고 다음 규칙을 따른다.

1. 우선순위가 높은 큐의 작업을 먼저 실행하고, 같은 큐 안에서는 라운드로빈으로 돌린다.
2. 새 작업은 가장 높은 큐에 넣는다. 짧은 작업일지도 모르기 때문이다.
3. 한 단계에서 허용된 시간을 다 쓰면 한 단계 내린다. 중간에 CPU를 양보했더라도 쓴 시간은 누적한다.
4. 일정 주기마다 모든 작업을 가장 높은 큐로 올린다.

누적하지 않고 슬라이스를 한 번에 다 썼을 때만 내리면, 만료 직전에 잠깐 양보하는 작업이 높은 우선순위를 계속 차지한다. 네 번째 규칙은 짧은 작업이 끊임없이 들어올 때 긴 작업이 영영 실행되지 못하는 기아(starvation)를 막는다. 계산만 하던 작업이 대화형으로 바뀌었을 때 다시 평가할 기회도 준다.

단계별 허용 시간이 2인 3단계 큐에 긴 작업 L이 시각 0에, 길이 2인 작업 S가 시각 5에 도착하는 경우를 따라가 보자.

```text
시각        0 1 2 3 4 5 6 7 8 9
높은 큐     L L . . . S S . . .
중간 큐     . . L L . . . . . .
낮은 큐     . . . . L . . L L L
```

S가 올 무렵 L은 이미 낮은 큐로 내려가 있다. S는 도착하자마자 실행되어 시각 7에 끝난다. 길이를 알려 주지 않았는데도 STCF와 같은 선택을 한 것이다. 다만 이는 짐작이 맞은 경우다. S가 실제로 긴 작업이었다면 S도 단계를 내려가며 L과 시간을 나눈다.

공정 스케줄링은 목표가 다르다. 빨리 끝내는 대신 각 작업이 가중치에 비례하는 CPU 시간을 받게 한다. 핵심은 작업마다 가상 실행 시간 $v_i$를 두고, 이 값이 가장 작은 작업을 고르는 것이다. 작업 $i$가 $\Delta t$만큼 실행되면 가중치 $w_i$로 나누어 더한다. $w_0$는 기준 가중치다.

$$
v_i \leftarrow v_i + \Delta t \cdot \frac{w_0}{w_i}
$$

모든 $v_i$가 비슷하게 자라도록 고르므로 실제로 받은 시간은 $w_i$에 비례하게 된다. A의 가중치가 2, B가 1이고 $w_0 = 2$라면 한 단위 실행할 때 A는 1, B는 2가 늘어난다. 값이 같으면 A를 고른다고 하자.

| 시각 | 실행 | 실행 뒤 A의 값 | 실행 뒤 B의 값 |
|---:|:---:|---:|---:|
| 0 | A | 1 | 0 |
| 1 | B | 1 | 2 |
| 2 | A | 2 | 2 |
| 3 | A | 3 | 2 |
| 4 | B | 3 | 4 |
| 5 | A | 4 | 4 |

여섯 단위에서 A가 네 번, B가 두 번 실행되어 2:1이 된다. 새로 온 작업의 값을 0에서 시작하면 오래된 작업들을 따라잡을 때까지 CPU를 독점하므로, 구현에서는 현재 실행 중인 작업들의 값에 맞추어 시작시킨다. Linux의 CFS(Completely Fair Scheduler)가 이 발상을 썼고, 6.6부터는 가상 마감 시각을 함께 보는 EEVDF로 옮겨 가기 시작했다. 최솟값을 자주 찾고 값을 갱신해야 하므로 [균형 트리](/posts/cs-tree-trie/)가 어울리는 자료구조다.

공정함은 반환 시간을 줄여 주지 않는다. 가중치가 모두 같으면 라운드로빈과 비슷하게 움직이므로, 길이가 같은 작업들을 모두 늦게 끝내는 약점도 이어받는다.

## 타임 슬라이스를 줄이면 드는 비용

슬라이스를 짧게 하면 응답이 빨라진다. 그러나 작업을 바꿀 때마다 [컨텍스트 스위치](/posts/cs-process-thread/) 비용이 든다. 슬라이스를 $q$, 전환 한 번의 비용을 $c$라 하면 한 차례에 쓰는 $q+c$ 가운데 유용한 부분은 $q$다.

$$
\text{useful fraction} = \frac{q}{q+c}
$$

동시에 도착한 작업 $n$개가 모두 슬라이스를 끝까지 쓴다면, 마지막 작업은 앞의 $n-1$개가 한 차례씩 실행되고 전환되기를 기다린다. 이때 응답 시간은 $(n-1)(q+c)$다. 전환 비용을 5 µs, 작업을 20개로 가정하면 다음과 같다.

| 슬라이스 | 유용한 시간의 비율 | 마지막 작업의 응답 시간 |
|---:|---:|---:|
| 10 ms | 99.95% | 190.095 ms |
| 1 ms | 99.50% | 19.095 ms |
| 100 µs | 95.24% | 1.995 ms |
| 10 µs | 66.67% | 0.285 ms |

슬라이스가 전환 비용보다 훨씬 길 때는 줄여도 거의 손해가 없다. 전환 비용에 가까워지면 CPU 시간의 큰 몫이 전환에 쓰인다. 여기에 $c$로 잡히지 않는 간접 비용도 있다. 돌아온 작업은 다른 작업이 밀어낸 데이터를 [캐시](/posts/cs-memory-hierarchy/)에 다시 채워야 하므로 한동안 느리게 실행된다. 이 비용은 작업이 쓰던 데이터의 크기에 따라 달라진다.

## 리틀의 법칙: 같은 면적을 두 방향으로 센다

순서를 정하는 문제에서 줄의 길이를 구하는 문제로 넘어가자. 출발점은 리틀의 법칙(Little's law)이다. 시스템 안에 있는 작업 수의 시간 평균을 $L$, 단위 시간당 도착하는 작업 수를 $\lambda$, 작업 하나가 시스템에 머무는 평균 시간을 $W$라 하면 다음이 성립한다.

$$
L = \lambda W
$$

시각 $t$에 시스템 안에 있는 작업 수를 $N(t)$라 하자. 시각 0과 $T$에 시스템이 비어 있고 그 사이에 작업 $n$개가 들어왔다가 나갔다고 두면, $N(t)$ 아래의 면적은 두 가지로 셀 수 있다. 세로로 자르면 매 순간의 작업 수를 시간에 대해 더한 값이다. 가로로 자르면 작업마다 머문 시간 $W_i$만큼의 띠가 하나씩 나온다.

$$
\int_0^T N(t)\,dt = \sum_{i=1}^{n} W_i
$$

양변을 $T$로 나누고 오른쪽에 $n/n$을 곱하면 법칙이 나온다.

$$
\underbrace{\frac{1}{T}\int_0^T N(t)\,dt}_{L}
= \underbrace{\frac{n}{T}}_{\lambda}
\cdot \underbrace{\frac{1}{n}\sum_{i=1}^{n} W_i}_{W}
$$

이 유도는 도착 간격의 분포, 처리 순서, 서버 수를 쓰지 않았다. 양 끝이 비어 있지 않으면 경계에 걸친 작업만큼 어긋나지만, $L$과 $W$가 유한한 값으로 수렴하는 안정된 시스템에서는 $T$를 늘릴수록 그 몫이 사라진다. 도착이 처리 용량을 계속 넘으면 $N(t)$가 끝없이 자라므로 장기 평균 자체가 정해지지 않는다.

앞의 추적으로 확인할 수 있다. FCFS에서 남은 작업 수는 6단위 동안 3, 3단위 동안 2, 1단위 동안 1이므로 면적은 $18+6+1=25$이고, 반환 시간의 합 $6+9+10$과 같다. SJF에서는 $3+6+6=15$로 $1+4+10$과 같다. SJF가 평균 반환 시간을 줄이는 이유도 이 그림에 있다. 짧은 작업을 먼저 내보내면 $N(t)$가 일찍 낮아져 면적이 줄어든다.

법칙은 시스템의 경계를 어디에 그어도 성립한다. 줄만 떼어 보면 $L_q = \lambda W_q$이고, 서버 하나만 떼어 보면 평균 서비스 시간 $S$에 대해 $\lambda S$가 서버가 바쁜 시간의 비율이 된다.

용량을 어림할 때도 쓴다. vLLM 리뷰의 표에서 13B 모델의 KV 캐시 슬롯은 15.7K개이고, ShareGPT 요청은 평균 입력 161.31토큰과 출력 337.99토큰, 합쳐서 499.3토큰이다. 모든 요청이 평균 길이이고 처음부터 최종 길이만큼 자리를 차지한다고 단순화하면 동시에 담을 수 있는 요청은 31개다. 요청 하나가 10초 머문다고 가정하면 $\lambda = L/W$에 따라 초당 3.1개가 한계다. 더 받으려면 머무는 시간을 줄이거나 동시에 담는 수를 늘려야 한다.

## 이용률이 1에 다가갈 때의 대기 시간과 꼬리

리틀의 법칙은 $L$과 $W$를 잇지만 각각의 값은 알려 주지 않는다. 값을 구하려면 도착과 서비스에 대한 가정이 필요하다. M/M/1은 가장 단순한 모델이다. 도착은 율 $\lambda$인 포아송 과정이고, 서비스 시간은 평균 $S = 1/\mu$인 지수분포이며, 서버는 하나다. 서비스 시간은 도착 과정과 독립이고 작업끼리도 서로 독립이다. 이용률(utilization)은 $\rho = \lambda/\mu$이고 $\rho < 1$이어야 안정하다.

시스템에 작업이 $n$개 있을 장기 확률을 $p_n$이라 하자. 상태가 $n$에서 $n+1$로 올라간 횟수와 $n+1$에서 $n$으로 내려온 횟수는 많아야 한 번 차이가 난다. 올라갔으면 내려와야 다시 올라갈 수 있기 때문이다. 따라서 장기적으로 두 방향의 율이 같다.

$$
\lambda p_n = \mu p_{n+1}
\quad\Rightarrow\quad
p_n = (1-\rho)\rho^n
$$

$(1-\rho)$는 확률의 합이 1이라는 조건에서 나온다. 이 분포의 평균이 $L$이고, 리틀의 법칙으로 $W$를 얻는다. 줄에서만 기다린 시간 $W_q$는 $W$에서 서비스 시간을 뺀 값이다.

$$
L = \sum_{n=0}^{\infty} n p_n = \frac{\rho}{1-\rho}
$$

$$
W = \frac{L}{\lambda} = \frac{S}{1-\rho},
\qquad
W_q = W - S = \frac{\rho}{1-\rho}\,S
$$

$W_q/S$와 $L$은 같은 식이다. 표의 마지막 열은 뒤에서 유도할 99번째 백분위수(p99)다.

| 이용률 | 평균 작업 수 $L$, 대기 $W_q/S$ | 체류 $W/S$ | 체류 p99, $S$의 배수 |
|---:|---:|---:|---:|
| 0.5 | 1 | 2 | 9.2 |
| 0.8 | 4 | 5 | 23.0 |
| 0.9 | 9 | 10 | 46.1 |
| 0.95 | 19 | 20 | 92.1 |
| 0.99 | 99 | 100 | 460.5 |

이용률을 0.8에서 0.9로 올리면 받는 요청은 12.5% 늘지만 체류 시간은 두 배가 된다. 평균으로는 서버에 여유가 있는데도 줄이 생기는 까닭은 변동이다. 도착이 몰리거나 긴 작업이 걸리면 줄이 생기고, 서버가 한가할 때의 빈 시간은 저장해 두었다가 쓸 수 없다. 이용률이 높을수록 쌓인 줄을 비울 여력 $1-\rho$가 작아 줄이 오래 남는다.

서비스 시간이 지수분포가 아니어도 평균 대기 시간을 식으로 쓸 수 있는 경우가 있다. 도착은 포아송이고 서버는 하나이며 FCFS로 처리한다고 하자. 서비스 시간은 도착 과정과 독립이고, 작업끼리도 서로 독립이며 같은 분포를 따르고, 분산이 유한해야 한다. 이 조건에서 $C$를 서비스 시간의 표준편차를 평균으로 나눈 값이라 하면 다음이 성립한다.

$$
W_q = \frac{\rho}{1-\rho}\cdot\frac{1+C^2}{2}\cdot S
$$

지수분포는 $C=1$이라 앞의 식과 같고, 서비스 시간이 일정하면 $C=0$이라 절반이 된다. 변동을 줄이면 대기가 줄지만 $1/(1-\rho)$ 항은 그대로 남는다. 도착 간격과 서비스 시간이 모두 일정하면 $\rho<1$에서 대기가 생기지 않는다. 도착만 규칙적이고 서비스 시간이 변동하면, 도착 간격보다 오래 걸린 작업 뒤에 온 작업은 여전히 기다린다.

### 꼬리는 평균의 몇 배인가

사용자는 평균이 아니라 자기 요청의 지연을 겪는다. M/M/1에서 FCFS로 처리하면 체류 시간의 분포를 구할 수 있다. 포아송 도착은 시간 평균과 같은 상태를 보므로, 새 요청은 확률 $(1-\rho)\rho^n$으로 앞에 $n$개가 있는 것을 본다. 이 요청은 자기 것까지 $n+1$번의 서비스가 끝나야 나간다. 서비스가 한 번 끝날 때마다 그것이 마지막일 확률이 $1-\rho$인 셈이므로, 나가는 사건은 율 $\mu(1-\rho) = \mu-\lambda$로 일어난다.

$$
P(\text{stay} > t) = e^{-(\mu-\lambda)t}
$$

오른쪽을 0.01로 놓고 풀면 p99는 $\ln(100)\,W \approx 4.6\,W$다. 이용률이 평균을 밀어 올리면 꼬리도 같은 비율로 올라가고, 절대적인 차이는 훨씬 커진다.

꼬리는 여러 서버에 나누어 보내는 요청에서 더 두드러진다. 하위 요청이 저마다 1% 확률로 느리고 서로 독립이라고 가정하자. 100개를 모두 기다려야 하는 요청이 느린 것을 하나 이상 만날 확률은 $1-0.99^{100} \approx 63.4\%$다. [샤딩](/posts/cs-replication-sharding/)한 저장소에 질의를 흩뿌리는 구조에서는 서버 하나의 p99가 전체 요청의 흔한 경우가 된다.

다음 Java 프로그램은 이산 사건 모의실험(discrete-event simulation)이다. 시간을 일정 간격으로 진행시키지 않고, 도착과 완료 사건을 우선순위 큐에 넣어 가장 이른 것부터 꺼낸다. 우선순위 큐의 동작은 [힙과 top-k 선택](/posts/cs-heap-topk/)에서 다룬다. $L$은 면적으로, $W$는 요청마다 잰 체류 시간으로 따로 구한다.

```java
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Comparator;
import java.util.PriorityQueue;
import java.util.Random;

class Main {
    record Event(double time, boolean arrival) {}

    // 평균이 1/rate인 지수분포 표본
    static double exp(Random rng, double rate) {
        return -StrictMath.log(1.0 - rng.nextDouble()) / rate;
    }

    // 서비스율 1, 도착률 rho. n개를 받은 뒤 시스템이 빌 때까지 돌린다.
    static boolean simulate(double rho, int n) {
        Random rng = new Random(42);
        PriorityQueue<Event> events =
            new PriorityQueue<>(Comparator.comparingDouble(Event::time));
        ArrayDeque<Double> inSystem = new ArrayDeque<>(); // 도착 시각, 맨 앞이 서비스 중
        double[] stay = new double[n];
        double now = 0, area = 0;
        int arrived = 0, done = 0;

        events.add(new Event(exp(rng, rho), true));
        while (!events.isEmpty()) {
            Event e = events.poll();
            area += inSystem.size() * (e.time() - now); // 직전 사건부터의 면적
            now = e.time();
            if (e.arrival()) {
                inSystem.addLast(now);
                if (inSystem.size() == 1) events.add(new Event(now + exp(rng, 1.0), false));
                if (++arrived < n) events.add(new Event(now + exp(rng, rho), true));
            } else {
                stay[done++] = now - inSystem.removeFirst();
                if (!inSystem.isEmpty()) events.add(new Event(now + exp(rng, 1.0), false));
            }
        }

        double meanCount = area / now;
        double lambda = n / now;
        double meanStay = Arrays.stream(stay).sum() / n;
        Arrays.sort(stay);
        double p99 = stay[(int) Math.ceil(0.99 * n) - 1]; // 작은 쪽에서 0.99n번째 값
        System.out.printf(
            "rho=%.2f  L=%.3f  lambda*W=%.3f  theory L=%.3f  p99=%.1f  theory p99=%.1f%n",
            rho, meanCount, lambda * meanStay, rho / (1 - rho),
            p99, StrictMath.log(100) / (1 - rho));
        return Math.abs(meanCount - lambda * meanStay) < 1e-6 * meanCount;
    }

    public static void main(String[] args) {
        boolean allMatch = true;
        for (double rho : new double[] {0.5, 0.8, 0.9, 0.95}) {
            allMatch &= simulate(rho, 1_000_000);
        }
        System.out.println("L equals lambda*W in every run: " + allMatch);
    }
}
```

```text
rho=0.50  L=1.002  lambda*W=1.002  theory L=1.000  p99=9.3  theory p99=9.2
rho=0.80  L=3.994  lambda*W=3.994  theory L=4.000  p99=22.5  theory p99=23.0
rho=0.90  L=9.013  lambda*W=9.013  theory L=9.000  p99=46.0  theory p99=46.1
rho=0.95  L=18.908  lambda*W=18.908  theory L=19.000  p99=86.3  theory p99=92.1
L equals lambda*W in every run: true
```

`L`과 `lambda*W`는 같은 면적을 두 방향으로 센 값이라 부동소수점 반올림만큼만 다를 수 있다. 이론값과의 차이는 성격이 다르다. M/M/1의 식은 장기 평균이고 모의실험은 유한한 표본이므로 표본 오차가 남는다. 이용률이 높으면 한 번 생긴 줄이 오래 이어져 이웃한 요청의 체류 시간이 함께 커지므로, 같은 표본 수로도 오차가 커진다.

## 정적 배치의 빈칸을 연속 배치가 채운다

LLM 서빙에서는 GPU가 여러 요청을 한 배치로 묶어 반복마다 요청당 토큰 하나씩을 만든다. 정적 배치(static batching)는 한번 묶은 요청이 모두 끝날 때까지 구성을 바꾸지 않는다. 짧은 요청이 끝나도 그 칸은 가장 긴 요청이 끝날 때까지 비어 있다.

연속 배치(continuous batching)는 반복이 끝날 때마다 완료된 요청을 내보내고 대기 중인 요청을 넣는다. Orca가 제안한 반복 단위 스케줄링(iteration-level scheduling)이 이것이다. 배치 안의 요청마다 지금까지의 길이가 다르므로, Orca는 어텐션을 요청별로 처리하고 길이와 무관한 연산은 묶는 선택적 배칭(selective batching)을 함께 썼다.

칸이 2개이고 출력 길이가 2, 5, 3, 1인 요청 R0부터 R3까지 동시에 도착한 경우를 보자. 반복 한 번의 시간은 같다고 두고 프리필은 무시한다.

```text
반복         0  1  2  3  4  5  6  7
정적 칸 0    R0 R0 .  .  .  R2 R2 R2
정적 칸 1    R1 R1 R1 R1 R1 R3 .  .
연속 칸 0    R0 R0 R2 R2 R2 R3
연속 칸 1    R1 R1 R1 R1 R1 .
```

| 방식 | 완료 시점 R0, R1, R2, R3 | 평균 | 전체 반복 | 칸 사용률 |
|---|---|---:|---:|---:|
| 정적 | 5, 5, 8, 8 | 6.5 | 8 | 11/16 |
| 연속 | 2, 5, 5, 6 | 4.5 | 6 | 11/12 |

정적 배치의 완료 시점은 결과를 배치 단위로 돌려준다고 보고 적었다. 끝난 요청의 결과를 먼저 보내더라도 빈칸을 다시 채우지 않으면 R2와 R3의 시작은 빨라지지 않는다.

낭비의 크기도 어림할 수 있다. 출력 길이가 요청마다 독립이고 평균 $\ell$인 지수분포를 따른다고 하자. 배치의 요청 $B$개가 함께 돌 때 첫 완료까지 평균 $\ell/B$가 걸리고, 남은 $B-1$개 중 다음 완료까지 $\ell/(B-1)$이 걸린다. 끝까지 더하면 가장 긴 요청의 기대 길이다.

$$
E[\max] = \ell\left(\frac{1}{B} + \frac{1}{B-1} + \cdots + 1\right) = \ell H_B
$$

칸 사용률은 장기적으로 $1/H_B$에 가까워진다. $H_4 \approx 2.08$이므로 배치 4에서는 약 48%, $H_{16} \approx 3.38$이므로 배치 16에서는 약 30%다. 길이의 편차가 있으면 정적 배치는 키울수록 빈칸의 비율이 늘어난다.

다음 Python 프로그램은 위의 작은 예와 함께, 길이가 제각각인 요청 400개와 길이가 모두 같은 요청 400개를 칸 16개로 처리한다.

```python
from collections import deque

import numpy as np


def static_batch(lengths, slots):
    finish, now = [], 0
    for i in range(0, len(lengths), slots):
        batch = lengths[i:i + slots]
        now += max(batch)             # 가장 긴 요청이 배치 전체를 붙잡는다
        finish += [now] * len(batch)
    return finish, now


def continuous_batch(lengths, slots):
    waiting = deque(enumerate(lengths))
    running, finish, now = {}, [0] * len(lengths), 0
    while waiting or running:
        while waiting and len(running) < slots:   # 반복 경계에서 빈칸을 채운다
            rid, length = waiting.popleft()
            running[rid] = length
        now += 1
        for rid in list(running):
            running[rid] -= 1
            if running[rid] == 0:
                finish[rid] = now
                del running[rid]
    return finish, now


def report(name, lengths, slots):
    for policy, run in (("정적", static_batch), ("연속", continuous_batch)):
        finish, total = run(lengths, slots)
        used = sum(lengths) / (slots * total)
        print(f"{name} {policy}: 전체 {total}회, "
              f"평균 완료 {np.mean(finish):.1f}회, 칸 사용률 {used:.1%}")


rng = np.random.default_rng(0)
report("손 추적", [2, 5, 3, 1], 2)
report("제각각", rng.geometric(1 / 100, size=400).tolist(), 16)
report("같은 길이", [100] * 400, 16)
```

```text
손 추적 정적: 전체 8회, 평균 완료 6.5회, 칸 사용률 68.8%
손 추적 연속: 전체 6회, 평균 완료 4.5회, 칸 사용률 91.7%
제각각 정적: 전체 9213회, 평균 완료 4828.5회, 칸 사용률 30.6%
제각각 연속: 전체 3052회, 평균 완료 1414.6회, 칸 사용률 92.2%
같은 길이 정적: 전체 2500회, 평균 완료 1300.0회, 칸 사용률 100.0%
같은 길이 연속: 전체 2500회, 평균 완료 1300.0회, 칸 사용률 100.0%
```

길이가 모두 같으면 두 방식은 같은 결과를 낸다. 연속 배치의 이득은 길이의 편차에서 나온다. 실제 서비스에서는 도착 시각도 흩어져 있어, 이미 출발한 배치에 끼어들 수 있다는 이득이 더해진다.

반복 시간이 일정하고 도착 순서대로 넣는다면, 연속 배치에서 정적 배치보다 늦게 끝나는 요청은 없다. 정적 배치가 $k$번째 배치를 시작하는 시각에 연속 배치에서는 앞선 배치의 요청이 모두 끝나 있으므로, 남은 경쟁자는 같은 배치에 속할 요청뿐이고 이들은 모두 칸에 들어갈 수 있다. 첫 배치부터 차례로 이 논리를 적용하면 된다.

운영체제와 비교하면 반복 하나가 타임 슬라이스에 해당한다. 다른 점은 슬라이스가 끝나도 실행 중인 요청을 내보내지 않는다는 것이다. 요청의 상태인 KV 캐시가 GPU 메모리에 그대로 있으므로 다음 반복으로 넘어갈 때 상태를 옮길 필요가 없다. 이 장점은 KV 캐시가 메모리에 들어가는 동안만 유지된다.

## KV 캐시가 모자랄 때 누구를 내보내는가

KV 캐시는 토큰을 만들 때마다 자란다. 요청을 받을 때는 최종 길이를 모르므로 선택지가 둘이다. 최대 길이만큼 미리 예약하면 중간에 모자랄 일은 없지만 쓰지 않는 자리가 남는다. 필요할 때마다 할당하면 더 많은 요청을 받을 수 있지만 도중에 메모리가 바닥날 수 있다.

바닥났을 때 아무도 내보내지 않으면, 실행 중인 요청이 저마다 새 공간을 기다리며 자기가 쥔 공간은 놓지 않는다. [교착상태](/posts/cs-synchronization/)의 전형적인 모양이다. 그래서 필요할 때 할당하는 방식에는 선점이 따라온다. vLLM 논문은 먼저 온 요청을 먼저 처리하고 나중에 온 요청부터 선점한다. 요청 하나가 전체 용량에 들어가기만 하면 가장 오래된 요청은 계속 진행하므로, 서로 내보내기만 하다가 멈추는 일이 없다.

내보내는 단위도 [가상 메모리의 페이지 교체](/posts/cs-virtual-memory/)와 다르다. 프로세스는 한동안 일부 페이지만 쓰는 경우가 많아 나머지를 내보내도 실행할 수 있다. 일반적인 어텐션은 다음 토큰을 만들 때 앞선 토큰의 KV를 모두 읽는다. 일부만 내보내면 그 요청은 어차피 다음 반복을 실행할 수 없으므로, vLLM은 한 시퀀스의 블록을 전부 내보내거나 전부 남긴다.

KV를 토큰 8개분까지 담을 수 있는 서버에 프롬프트 2토큰, 출력 5토큰인 요청 A와 B가 A, B 순서로 왔다고 하자. 프리필 반복은 프롬프트의 KV를 저장하고 첫 토큰을 낸다. 이후 반복은 직전 토큰의 KV를 저장하고 다음 토큰을 낸다. 마지막 토큰의 KV는 저장할 필요가 없으므로 요청 하나는 최대 6개분을 쓴다.

| 반복 | A의 KV | B의 KV | 합 | 일어난 일 |
|---:|---:|---:|---:|---|
| 1 | 2 | 2 | 4 | 둘 다 프리필, 첫 토큰 |
| 2 | 3 | 3 | 6 | 둘째 토큰 |
| 3 | 4 | 4 | 8 | 셋째 토큰, 가득 참 |
| 4 | 5 | 0 | 5 | 10개분이 필요해 B를 선점, A의 넷째 토큰 |
| 5 | 6 | 0 | 6 | A의 다섯째 토큰, 완료 후 반납 |
| 6 | 0 | 5 | 5 | B를 재계산, 넷째 토큰 |
| 7 | 0 | 6 | 6 | B의 다섯째 토큰, 완료 |

네 번째 반복에서 B를 내보내고 남은 자리는 3개분인데 B가 돌아오려면 5개분이 필요하므로 A가 끝나기를 기다린다. 재계산은 원래 프롬프트 2토큰에 이미 만든 3토큰을 이어 붙여 하나의 프롬프트로 처리한다. 만든 토큰은 알고 있으므로 하나씩 다시 생성할 필요가 없고, 이 예에서는 반복 한 번으로 KV를 복구한다.

전체는 7번의 반복으로 끝난다. 메모리가 충분했다면 5번이고, 요청마다 6개분을 예약했다면 한 번에 하나만 받을 수 있어 10번이다. 대신 B의 사용자는 셋째 토큰과 넷째 토큰 사이에서 멈춤을 겪는다. 선점은 전체 완료 시간을 줄이면서 일부 요청의 꼬리 지연을 늘릴 수 있다.

상태를 되살리는 방법은 재계산 말고도 하나 더 있다. CPU 메모리로 옮겼다가 다시 가져오는 스와핑이다. 토큰당 KV 크기를 $b$, CPU와 GPU 사이의 대역폭을 $R$, 프리필 처리량을 초당 $P$토큰이라 하고 고정 비용을 무시하면, $n$토큰을 복구하는 비용은 다음과 같다.

$$
T_{\text{swap}} = \frac{2nb}{R},
\qquad
T_{\text{recompute}} = \frac{n}{P}
$$

2는 내보내고 들여오는 왕복이다. $n$이 양쪽에서 약분되므로 이 모형에서 승패는 길이가 아니라 $P$와 $R/(2b)$의 비교로 갈린다. OPT-13B를 16비트로 저장하면 키와 값 2개, 은닉 차원 5120, 층 40개, 2 B를 곱해 $b$는 819,200 B, 곧 800 KiB다. 대역폭을 25 GB/s로 가정하면 프리필이 초당 약 15,259토큰보다 빠를 때 재계산이 유리하다. 실제로는 작은 블록을 여러 번 나누어 옮기는 비용이 스와핑에 더해지고, 재계산은 다른 요청이 쓸 GPU 시간을 가져간다.

## 모델이 실제 시스템과 어긋나는 지점

연속 배치는 요청 하나의 토큰 생성을 빠르게 하는 기법이 아니다. 줄어드는 것은 줄에서 기다린 시간과 빈칸이다. 칸이 더 차면 반복 하나가 오히려 길어질 수 있고, 새 요청의 프리필이 끼어드는 반복은 함께 돌던 요청의 다음 토큰을 늦춘다. 앞의 비교는 반복 시간이 일정하다고 가정해 이 효과를 뺐다.

대기열을 길게 잡는다고 처리 용량이 늘지도 않는다. 초당 5개를 처리하는 서버 앞에 100개가 줄을 서 있으면 새 요청은 20초를 기다린다. 과부하가 이어지면 긴 대기열은 거절을 늦출 뿐이고, 그 사이에 제한 시간을 넘긴 요청은 처리해도 쓸모가 없다. 지연 목표가 있다면 대기열의 상한은 목표 대기 시간에 처리율을 곱한 값에서 정하는 편이 맞다.

GPU 사용률 지표를 $\rho$로 읽는 것도 위험하다. `nvidia-smi`의 GPU 사용률은 표본 구간에서 커널이 하나라도 실행 중이던 시간의 비율이다. 배치 칸이 하나만 찬 채 계속 돌아도 높게 나올 수 있다. 여유를 판단하려면 대기열 길이, 실행 중인 요청 수, 남은 KV 캐시를 함께 봐야 한다.

LLM 서버는 M/M/1과 구조부터 다르다. 여러 요청을 동시에 처리하고, 처리율이 배치 크기와 길이에 따라 변하며, 출력 길이가 지수분포를 따른다는 보장도 없다. 도착은 포아송보다 더 몰릴 수 있다. 따라서 표의 배수를 용량 계획에 그대로 옮기면 안 된다. 가져갈 것은 용량 근처에서 대기가 비선형으로 늘어난다는 모양이다. 반면 리틀의 법칙은 이런 가정에 기대지 않으므로, 측정한 동시 요청 수와 처리량, 체류 시간이 서로 맞는지 검산하는 데 쓸 수 있다.

CPU 쪽 모델도 단순화한 것이다. 이 글의 추적은 CPU 하나에 줄 하나를 두었지만, Linux는 CPU마다 실행 대기열을 두고 작업을 옮겨 부하를 맞춘다. 줄이 나뉘어 있으므로 한 CPU에 대기 작업이 있는데 다른 CPU가 잠시 쉬는 순간이 생길 수 있다. 공정함도 CPU 사이에서는 부하 분산이 얼마나 잘 되느냐에 달려 있다.

## 스케줄링 결정이 드러나는 논문들

- [vLLM과 PagedAttention](/posts/efficient-memory-management-for-large-language-m/): 요청을 포아송 분포로 도착시켜 정규화 지연이 급증하는 요청률을 비교하고, 설명용 블록 관리 코드에서는 빈 블록이 없는 순간을 스케줄러가 선점을 결정할 시점으로 둔다.
- [SGLang](/posts/sglang-efficient-execution-of-structured-languag/): 선착순 대신 캐시와 일치하는 프리픽스가 긴 요청부터 처리해 적중률을 높이며, 공유 부분이 짧은 요청이 계속 밀리는 기아를 한계로 남긴다.
- [FlashInfer](/posts/flashinfer-efficient-and-customizable-attention/): 긴 KV를 조각으로 자른 뒤 긴 조각부터 누적 비용이 가장 작은 CTA에 배정한다. 평균 반환 시간을 줄이는 SJF와 반대 순서인데, 목표가 모든 CTA의 작업량을 고르게 맞추는 것이기 때문이다.

## 참고문헌

- Remzi H. Arpaci-Dusseau, Andrea C. Arpaci-Dusseau, *Operating Systems: Three Easy Pieces*, 교재. <https://pages.cs.wisc.edu/~remzi/OSTEP/>
- John D. C. Little, *A Proof for the Queuing Formula: L = λ W*, Operations Research 1961. <https://doi.org/10.1287/opre.9.3.383>
- Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim 외, *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022. <https://www.usenix.org/conference/osdi22/presentation/yu>
- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang 외, *Efficient Memory Management for Large Language Model Serving with PagedAttention*, arXiv 2023. <https://arxiv.org/abs/2309.06180>
