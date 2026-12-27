---
title: "분산 합의와 Raft"
date: 2026-12-28 05:21:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, distributed-systems, consensus, raft, etcd, kubernetes]
description: "Raft가 과반수와 임기, 투표 규칙으로 로그를 하나로 맞추는 원리를 증명과 분할 추적으로 따라가고, etcd와 쿠버네티스 컨트롤 플레인의 장애 동작에 연결한다."
permalink: /posts/cs-consensus-raft/
math: true
---

GPU 클러스터에 추론 서버를 올리려고 `kubectl apply`를 실행하면, 요청은 인증과 인가, 검증을 거친 뒤 etcd에 저장되어야 성공한다. [쿠버네티스 4장](/posts/skala-kubernetes-ch04-cluster-internals/)이 정리한 API 요청 경로의 마지막 관문이 이 저장이다. 고가용성 구성에서 etcd는 한 대가 아니라 세 대나 다섯 대로 돌아간다. 한 대가 응답 직후 꺼져도 저장한 내용은 남아 있어야 하고, 통신이 끊긴 서버들이 서로 다른 내용을 정답으로 내놓아서도 안 된다.

일부 서버가 멈추거나 메시지가 사라져도 여러 서버가 하나의 결정에 이르게 하는 문제를 분산 합의(distributed consensus)라고 한다. Raft는 이 문제를 리더 선출, 로그 복제, 안전성 규칙으로 나누어 푸는 알고리즘이며 etcd가 이를 사용한다. 복제 방식과 일관성 모델의 구분은 [샤딩과 복제, 일관성](/posts/cs-replication-sharding/)에 맡기고, 이 글은 과반수가 동의한 기록이 왜 사라지지 않는지를 다룬다.

## 같은 명령을 같은 순서로 실행하기

상태 기계가 결정적이면, 즉 현재 상태와 명령이 같을 때 다음 상태도 같다면, 같은 초기 상태에서 같은 명령을 같은 순서로 실행한 서버들은 같은 상태에 도달한다. 이 성질로 서버 여러 대를 한 대처럼 보이게 만드는 구조가 **복제 상태 기계**(replicated state machine)다.

```text
클라이언트 --명령--> 합의 모듈
합의 모듈 --> 로그 [x=1][y=2][x=3] --> 상태 기계 {x:3, y:2}
합의 모듈 --> 다른 서버의 합의 모듈 --> 같은 로그 --> 같은 상태
```

문제는 "모든 서버의 상태를 같게 하기"에서 "모든 서버의 로그를 같게 하기"로 줄어든다. 로그의 칸마다 어떤 명령이 들어갈지 합의하면 된다. 한 칸의 합의에는 세 가지가 필요하다.

- 합의성: 서로 다른 값을 결정한 두 서버가 없다.
- 유효성: 결정된 값은 누군가 제안한 값이다.
- 종료성: 멈추지 않은 서버는 언젠가 결정한다.

명령에 "현재 시각을 저장하라"나 "난수를 뽑아라"가 들어 있으면 로그가 같아도 상태가 달라진다. 이런 값은 로그에 넣기 전에 한 서버가 확정해 명령 안에 적어야 한다.

Raft는 강한 리더를 둔다. 클라이언트의 명령은 리더가 받고, 로그 항목은 리더에서 팔로워로만 흐른다. 가정하는 장애는 서버의 정지와 재시작, 메시지의 유실·지연·중복·순서 바뀜이다. 거짓 메시지를 보내는 서버, 곧 비잔틴 장애는 다루지 않는다.

이 글에서는 노드를 N0부터, 로그 인덱스를 0부터 센다. Raft 논문은 로그 인덱스를 1부터 세므로 번호가 하나씩 다르다. `x/2`는 임기 2에 만들어진 명령 x를 뜻한다.

## 안전성은 시계에 기대지 않는다: FLP와 타임아웃

분산 알고리즘의 성질은 두 종류로 나뉜다. 안전성(safety)은 나쁜 일이 일어나지 않는다는 성질이다. 합의성이 여기에 속하며, 한 번 깨지면 되돌릴 수 없다. 활성(liveness)은 좋은 일이 언젠가 일어난다는 성질이다. 종료성이 여기에 속하고, 아직 이루어지지 않았어도 나중에 이루어질 수 있다.

Fischer, Lynch, Paterson의 결과는 머리글자를 따 FLP라고 부른다. 진술에는 조건이 붙어 있다. 메시지 지연과 프로세스 속도에 상한이 없고 시계도 쓸 수 없는 완전한 비동기 시스템에서 프로세스 하나가 멈출 수 있다면, 결정적인 합의 프로토콜 가운데 모든 실행에서 종료를 보장하는 것은 없다. 메시지가 결국 정확히 전달된다고 가정해도 그렇다.

직관은 느린 프로세스와 죽은 프로세스를 구별할 수 없다는 데 있다. 응답을 끝까지 기다리면 상대가 죽었을 때 끝나지 않고, 기다리지 않고 결정하면 상대가 살아서 다르게 결정했을 수 있다. 증명은 결과가 아직 0과 1 양쪽으로 열린 상태에서 출발해, 메시지 전달 순서를 잘 고르면 그 열린 상태를 끝없이 유지할 수 있음을 보인다.

FLP는 "합의는 실제로 할 수 없다"는 말이 아니다. 끝나지 않는 실행이 존재한다는 말이고, 그런 실행이 흔하다는 말도 아니다. Raft는 이 경계에서 둘을 나누어 처리한다. 안전성은 시간에 관한 어떤 가정에도 기대지 않게 만들고, 활성만 타임아웃에 기댄다. 타임아웃이 잘못 울려 살아 있는 리더를 죽었다고 판단해도 불필요한 선거가 열릴 뿐 기록이 어긋나지는 않는다.

Raft가 꾸준히 진행하려면 다음 관계가 필요하다.

$$
T_{\mathrm{broadcast}} \ll T_{\mathrm{election}} \ll \mathrm{MTBF}
$$

왼쪽은 모든 서버에 나란히 요청을 보내고 응답받는 데 걸리는 평균 시간이다. 네트워크 왕복뿐 아니라, 받는 쪽이 응답하기 전에 임기나 로그를 안정 저장소에 기록하는 시간도 들어간다. 네트워크가 빨라도 디스크가 느리면 이 값이 커진다. 가운데는 선거 타임아웃, 오른쪽은 서버 한 대의 평균 고장 간격이다. 타임아웃이 왼쪽 값과 비슷하면 멀쩡한 리더가 자꾸 의심받고, 너무 길면 리더가 죽은 뒤 쓰기가 멈추는 시간이 늘어난다.

타임아웃을 모두 같은 값으로 두면 여러 서버가 동시에 출마해 표가 갈릴 수 있다. 그래서 Raft는 구간 안에서 무작위로 뽑는다. 효과를 계산해 보자. 서버 $n$대가 같은 순간부터 폭 $W$인 구간에서 독립적으로 균등하게 타임아웃을 뽑는다. 가장 빠른 서버가 둘째보다 $d$ 넘게 앞설 확률은, 가장 빠른 시각 $t$를 고정하고 나머지 $n-1$대가 모두 $t+d$ 뒤에 있을 확률을 적분해 얻는다.

$$
P = n \int_0^{W-d} \frac{1}{W}
\left(\frac{W-t-d}{W}\right)^{n-1} dt
= \left(1 - \frac{d}{W}\right)^{n}
$$

5대 중 리더가 죽어 4대가 남았고 $W=150$ms, 요청이 도착하는 데 걸리는 시간이 $d=10$ms라고 가정하면 $(14/15)^4 \approx 0.759$다. 약 76%의 경우 첫 후보의 투표 요청이 다른 서버의 타임아웃보다 먼저 도착한다. 나머지에서도 표가 꼭 갈리는 것은 아니며, 2 대 2로 갈리면 새 타임아웃을 뽑아 다시 시도한다. $W$를 $d$까지 줄이면 이 확률은 0이 된다.

## 과반수가 겹치기 때문에 생기는 일

구성원이 고정된 동안 Raft의 선거와 커밋은 모두 전체 노드의 과반수를 정족수(quorum)로 쓴다. 구성원을 바꾸는 중간 단계에서는 옛 구성과 새 구성 각각의 과반수가 모두 필요하며, 그 이유는 뒤에서 다룬다. 노드가 $n$개일 때 과반수는 $q=\lfloor n/2 \rfloor + 1$이다. 과반수인 두 집합 $A$, $B$의 원소 수를 더하면 $n$을 넘으므로 겹치는 노드가 있다.

$$
\vert A \cap B \vert \ge \vert A \vert + \vert B \vert - n
\ge 2q - n \ge 1
$$

이 한 노드가 증인 역할을 한다. 과거에 과반수가 저장한 기록은 미래의 어떤 과반수에게 물어도 적어도 한 노드가 알고 있다.

장애 허용 수도 여기서 나온다. $f$대가 응답하지 않아도 진행하려면 $n-f$대의 응답만으로 결정해야 한다. 그런 두 응답 집합이 겹치려면 $2(n-f)-n \ge 1$, 즉 $n \ge 2f+1$이어야 한다.

| 노드 수 | 과반수 | 견디는 정지 수 |
|---:|---:|---:|
| 1 | 1 | 0 |
| 2 | 2 | 0 |
| 3 | 2 | 1 |
| 4 | 3 | 1 |
| 5 | 3 | 2 |
| 6 | 4 | 2 |
| 7 | 4 | 3 |

4대는 3대와 똑같이 한 대의 정지만 견딘다. 고장 날 후보만 늘었으므로 과반수를 잃을 확률은 오히려 커진다. 각 노드가 독립적으로 0.01의 확률로 멈춰 있다고 가정하면 과반수를 잃을 확률은 다음과 같다.

| 노드 수 | 과반수를 잃는 조건 | 확률 |
|---:|---|---:|
| 3 | 2대 이상 정지 | 0.000298 |
| 4 | 2대 이상 정지 | 0.000592 |
| 5 | 3대 이상 정지 | 0.00000985 |

4대의 확률이 3대의 약 두 배다. 두 대가 함께 멈추는 조합이 3가지에서 6가지로 늘었기 때문이다. 합의 클러스터를 홀수로 구성하는 까닭이 여기에 있다.

과반수는 지연 시간(latency)에도 영향을 준다. 리더가 자기 디스크 기록과 팔로워 전송을 나란히 시작하고, 저장이 끝난 사실을 아는 시각이 리더 2ms, 팔로워 2, 3, 40, 50ms라고 가정하자. 5대의 과반수는 3이므로 세 번째로 빠른 3ms에 커밋할 수 있다. 모든 복제본을 기다리면 50ms가 걸린다. 느린 소수는 커밋을 늦추지 않지만, 빠른 노드 둘이 멈추면 느린 노드가 과반수에 들어와 지연 시간이 갑자기 늘어난다.

## 임기마다 한 표: 리더를 뽑는 규칙

Raft는 시간을 임기(term)로 나눈다. 임기는 1씩 커지는 정수이며, 어느 정보가 더 새로운지를 벽시계 없이 비교하는 논리 시계다. 모든 메시지에 임기를 싣고, 자기보다 높은 임기를 본 서버는 그 임기로 올라가 팔로워가 된다. 낮은 임기의 요청은 거부한다.

| 역할 | 하는 일 | 바뀌는 조건 |
|---|---|---|
| 팔로워 | 리더와 후보의 요청에 응답 | 선거 타임아웃 동안 유효한 연락이 없으면 후보가 된다 |
| 후보 | 임기를 1 올리고 자신에게 투표한 뒤 표를 요청 | 과반수를 얻으면 리더, 다른 리더를 보면 팔로워, 다시 타임아웃이면 새 선거 |
| 리더 | 하트비트와 로그 복제 | 더 높은 임기를 보면 팔로워가 된다 |

투표자는 다음 세 조건을 모두 만족하는 요청에만 표를 준다.

1. 요청의 임기가 자신의 임기보다 낮지 않다.
2. 이번 임기에 아직 투표하지 않았거나, 같은 후보에게 투표했다.
3. 후보의 로그가 자신의 로그보다 뒤처지지 않았다.

앞의 두 조건에서 "한 임기의 리더는 많아야 하나"가 나온다. 같은 임기에 리더가 둘이면 각각 과반수의 표를 받았고, 두 과반수에 함께 속한 노드가 한 임기에 두 후보에게 투표한 셈이어서 2번과 모순이다. 리더가 없는 임기는 있을 수 있다.

이 논증은 서버가 재시작한 뒤에도 자기 투표를 기억한다는 데 기댄다. 그래서 현재 임기, 투표 대상, 로그는 응답을 보내기 전에 안정 저장소에 남겨야 한다. `write`가 돌아왔다고 디스크에 남은 것은 아니라는 점은 [페이지 캐시와 비동기 I/O](/posts/cs-io-async/)와 이어진다.

세 번째 조건이 선거 제한(election restriction)이다. 두 로그의 마지막 항목을 비교해 임기가 높은 쪽을 더 최신으로 보고, 임기가 같으면 긴 쪽을 더 최신으로 본다. 길이보다 임기가 먼저다. 다음 C 프로그램은 임기 4에 있고 마지막 항목이 인덱스 5, 임기 3인 투표자 하나에게 요청 여섯 개를 차례로 보낸다.

```c
#include <stdbool.h>
#include <stdio.h>

enum { NOBODY = -1 };

typedef struct { int term, index; } LogTail;
typedef struct { int term, voted_for; LogTail tail; } Voter;
typedef struct { const char *name; int term, candidate; LogTail tail; } VoteRequest;

/* a가 더 최신이면 양수, 같으면 0, 뒤처졌으면 음수 */
static int compare_tail(LogTail a, LogTail b) {
    if (a.term != b.term) return a.term > b.term ? 1 : -1;
    return (a.index > b.index) - (a.index < b.index);
}

static bool handle_vote(Voter *me, const VoteRequest *req) {
    if (req->term < me->term) return false;
    if (req->term > me->term) {
        me->term = req->term;
        me->voted_for = NOBODY;
    }
    bool available = me->voted_for == NOBODY || me->voted_for == req->candidate;
    if (!available || compare_tail(req->tail, me->tail) < 0) return false;
    me->voted_for = req->candidate; /* 실제 서버는 디스크에 남긴 뒤 응답한다 */
    return true;
}

int main(void) {
    Voter me = {.term = 4, .voted_for = NOBODY, .tail = {.term = 3, .index = 5}};
    const VoteRequest requests[] = {
        {"지난 임기의 요청", 3, 1, {2, 9}},
        {"새 임기, 한 칸 짧은 로그", 5, 1, {3, 4}},
        {"짧지만 마지막 임기가 높은 로그", 5, 2, {4, 3}},
        {"같은 임기의 다른 후보", 5, 3, {4, 9}},
        {"같은 후보의 재전송", 5, 2, {4, 3}},
        {"다음 임기, 똑같이 최신인 로그", 6, 3, {3, 5}},
    };
    for (size_t i = 0; i < sizeof requests / sizeof requests[0]; i++) {
        bool granted = handle_vote(&me, &requests[i]);
        printf("%s: %s, 임기 %d, 투표 대상 ", requests[i].name,
               granted ? "허용" : "거부", me.term);
        if (me.voted_for == NOBODY) {
            puts("없음");
        } else {
            printf("N%d\n", me.voted_for);
        }
    }
    return 0;
}
```

```text
지난 임기의 요청: 거부, 임기 4, 투표 대상 없음
새 임기, 한 칸 짧은 로그: 거부, 임기 5, 투표 대상 없음
짧지만 마지막 임기가 높은 로그: 허용, 임기 5, 투표 대상 N2
같은 임기의 다른 후보: 거부, 임기 5, 투표 대상 N2
같은 후보의 재전송: 허용, 임기 5, 투표 대상 N2
다음 임기, 똑같이 최신인 로그: 허용, 임기 6, 투표 대상 N3
```

두 번째 요청은 거부되지만 투표자의 임기는 올라간다. 임기 갱신과 투표 허용은 별개의 판단이다. 세 번째 후보는 로그가 더 짧은데도 표를 받는다. 마지막 항목의 임기가 더 높기 때문이다. 네 번째 후보는 로그가 가장 길지만 이번 임기의 표가 이미 나갔다. 다섯 번째 요청을 허용하는 규칙 덕분에 응답이 유실되어 같은 후보가 다시 물어도 안전하다.

## 로그 일치 성질과 AppendEntries

리더는 새 항목을 자기 로그 끝에 붙이고 AppendEntries 요청으로 팔로워에게 보낸다. 항목이 없는 AppendEntries가 하트비트다. 요청에는 새 항목 바로 앞에 있는 항목의 인덱스와 임기가 함께 들어간다. 팔로워는 그 자리에 같은 임기의 항목이 없으면 요청을 거부한다.

이 검사 하나로 다음 두 가지가 성립하며, 합쳐서 로그 일치 성질(log matching property)이라고 한다.

- 두 로그에서 같은 인덱스의 항목이 같은 임기를 가지면 명령도 같다.
- 그때 그 앞의 모든 항목도 같다.

첫째는 리더의 행동에서 나온다. 한 임기의 리더는 많아야 하나이고, 리더는 한 인덱스에 항목을 하나만 만들며 자기 로그를 고치거나 지우지 않는다. 따라서 (인덱스, 임기) 쌍이 명령 하나를 가리킨다.

둘째는 귀납으로 보인다. 빈 로그끼리는 성질을 만족한다. 지금까지 성질이 성립했고 팔로워가 새 항목을 받아들였다면, 직전 항목의 인덱스와 임기가 리더와 같다. 귀납 가정에 따라 직전 항목까지의 로그가 모두 같고, 거기에 리더와 같은 항목을 이어 붙였으므로 새 항목까지도 같다. 앞부분 전체를 비교하지 않고 항목 하나만 비교해도 충분한 까닭이다.

리더가 여러 번 바뀌면 팔로워의 로그는 짧을 수도, 커밋되지 않은 항목이 더 붙어 있을 수도 있다. 리더는 팔로워마다 다음에 보낼 인덱스를 기억하고, 거부당하면 한 칸씩 앞으로 옮긴다. 다음 두 로그로 따라가 보자. 숫자는 항목의 임기다.

```text
인덱스       0  1  2  3  4  5
리더 임기 4  1  1  2  4  4
팔로워       1  1  3  3  3  3

직전 인덱스 4: 리더 4, 팔로워 3 -> 거부
직전 인덱스 3: 리더 4, 팔로워 3 -> 거부
직전 인덱스 2: 리더 2, 팔로워 3 -> 거부
직전 인덱스 1: 리더 1, 팔로워 1 -> 수락, 인덱스 2부터 덮어씀
결과         1  1  2  4  4
```

요청 네 번이 들었다. 거부할 때 충돌한 항목의 임기와 그 임기의 첫 인덱스를 함께 알려 주면 임기 단위로 건너뛸 수 있다. 위 예에서는 임기 3이 인덱스 2에서 시작한다는 정보를 받고 직전 인덱스 1로 바로 가므로 두 번이면 된다.

구현에서 놓치기 쉬운 곳은 덮어쓰는 조건이다. 요청을 수락했다고 뒤를 무조건 자르면 안 된다. 먼저 보낸 짧은 요청이 늦게 도착하면, 이미 저장했다고 응답한 뒤쪽 항목까지 지우게 된다. 임기가 다른 항목을 실제로 만났을 때만 그 지점부터 지워야 한다.

```java
import java.util.ArrayList;
import java.util.List;

class Main {
    record Entry(int term, String command) {}
    record Append(int term, int prevIndex, int prevTerm, List<Entry> entries, int leaderCommit) {}

    static final class Follower {
        private final List<Entry> log;
        private int term;
        private int commitIndex = -1;

        Follower(int term, List<Entry> initial) {
            this.term = term;
            this.log = new ArrayList<>(initial);
        }

        boolean handle(Append m) {
            if (m.term() < term) return false;
            term = m.term();
            int prev = m.prevIndex();
            if (prev >= log.size()) return false;
            if (prev >= 0 && log.get(prev).term() != m.prevTerm()) return false;
            int at = prev + 1;
            for (Entry e : m.entries()) {
                if (at < log.size() && log.get(at).term() != e.term()) {
                    log.subList(at, log.size()).clear(); // 충돌 지점부터 끝까지 지운다
                }
                if (at == log.size()) log.add(e);
                at++;
            }
            commitIndex = Math.max(commitIndex, Math.min(m.leaderCommit(), at - 1));
            return true;
        }

        String state() {
            return log.stream().map(Entry::term).toList() + " 커밋 " + commitIndex;
        }
    }

    static List<Entry> log(int... terms) {
        List<Entry> result = new ArrayList<>();
        for (int t : terms) result.add(new Entry(t, "cmd" + t + "-" + result.size()));
        return result;
    }

    static Append message(List<Entry> source, int term, int next, int end, int commit) {
        int prevTerm = next == 0 ? 0 : source.get(next - 1).term();
        return new Append(term, next - 1, prevTerm, List.copyOf(source.subList(next, end)), commit);
    }

    public static void main(String[] args) {
        List<Entry> leader = log(1, 1, 2, 4, 4);
        Follower follower = new Follower(3, log(1, 1, 3, 3, 3, 3));
        System.out.println("시작: " + follower.state());
        boolean accepted = false;
        for (int next = leader.size(); !accepted; next--) {
            accepted = follower.handle(message(leader, 4, next, leader.size(), 3));
            System.out.println("직전 인덱스 " + (next - 1) + ": "
                    + (accepted ? "수락 " : "거부 ") + follower.state());
        }
        System.out.println("리더와 같은 로그: " + follower.log.equals(leader));
        System.out.println("늦게 온 짧은 요청 수락: "
                + follower.handle(message(leader, 4, 2, 3, 1)) + " " + follower.state());
        System.out.println("임기 3의 요청 수락: "
                + follower.handle(message(leader, 3, 2, 3, 1)) + " " + follower.state());
    }
}
```

```text
시작: [1, 1, 3, 3, 3, 3] 커밋 -1
직전 인덱스 4: 거부 [1, 1, 3, 3, 3, 3] 커밋 -1
직전 인덱스 3: 거부 [1, 1, 3, 3, 3, 3] 커밋 -1
직전 인덱스 2: 거부 [1, 1, 3, 3, 3, 3] 커밋 -1
직전 인덱스 1: 수락 [1, 1, 2, 4, 4] 커밋 3
리더와 같은 로그: true
늦게 온 짧은 요청 수락: true [1, 1, 2, 4, 4] 커밋 3
임기 3의 요청 수락: false [1, 1, 2, 4, 4] 커밋 3
```

커밋 -1은 커밋된 항목을 아직 하나도 모른다는 뜻이다. 늦게 온 짧은 요청은 수락되지만 로그도 커밋 위치도 줄어들지 않는다. 그래서 같은 AppendEntries를 여러 번 처리해도 결과가 같다. [TCP](/posts/cs-tcp/)가 한 연결 안의 순서와 재전송을 맡아도 이 성질은 여전히 필요하다. 연결이 끊긴 뒤 다시 보낸 요청은 TCP가 중복으로 걸러 주지 않는다. TCP의 확인 응답은 상대 커널이 데이터를 받았다는 뜻이지 로그에 저장했다는 뜻도 아니다.

## 과반수에 있어도 커밋이 아닌 항목

커밋(commit)된 항목은 이후의 모든 리더가 갖고 있고, 상태 기계에 적용해도 되는 항목이다. 리더의 판정 규칙은 다음과 같다.

- 현재 임기에 자신이 만든 항목이 과반수에 저장되면 커밋된다.
- 그 항목이 커밋되면 로그 일치 성질에 따라 앞의 항목도 함께 커밋된다.
- 이전 임기의 항목은 과반수에 있다는 사실만으로 커밋하지 않는다.

셋째가 필요한 까닭은 다음 추적에 있다. 숫자는 임기이고 인덱스는 0과 1, 2다.

| 단계 | 일어난 일 | N0 | N1 | N2 | N3 | N4 |
|---|---|---|---|---|---|---|
| 가 | 임기 2의 리더 N0이 N1에만 복제하고 멈춤 | 1 2 | 1 2 | 1 | 1 | 1 |
| 나 | N4가 N2, N3의 표로 임기 3에 당선. 항목을 만들고 멈춤 | 1 2 | 1 2 | 1 | 1 | 1 3 |
| 다 | 돌아온 N0이 임기 4에 당선. 옛 항목을 N2에 복제 | 1 2 4 | 1 2 | 1 2 | 1 | 1 3 |
| 라 | N0이 멈추고 N4가 임기 5에 당선. 자기 로그로 덮어씀 | 1 2 4 | 1 3 | 1 3 | 1 3 | 1 3 |

다 단계에서 인덱스 1의 임기 2 항목은 N0, N1, N2에 있다. 5대 중 3대다. 이때 커밋으로 판정해 클라이언트에 성공을 알리면 라 단계에서 그 항목이 사라진다. N4의 마지막 임기는 3이고 N1, N2의 마지막 임기는 2, N3은 1이므로, N4는 자신을 포함해 4표를 받을 수 있다. 투표 규칙을 어긴 노드는 없다.

다 단계에서 N0이 임기 4의 항목까지 N1과 N2에 복제했다면 결과가 달라진다.

| 단계 | N0 | N1 | N2 | N3 | N4 | N4가 받을 수 있는 표 |
|---|---|---|---|---|---|---:|
| 다 이후 임기 4 항목도 복제 | 1 2 4 | 1 2 4 | 1 2 4 | 1 | 1 3 | 2 |

과반수의 마지막 임기가 4가 되어 N4는 N3과 자신의 표밖에 얻지 못한다. 이제 임기 4의 항목이 커밋되고, 그 앞에 있는 임기 2의 항목도 따라서 커밋된다.

이 규칙에는 부작용이 있다. 새 리더에게 새 명령이 들어오지 않으면 이전 임기의 항목이 계속 미확정으로 남는다. 그래서 새 리더가 취임 직후 아무 일도 하지 않는 빈 항목을 자기 임기로 하나 넣어, 앞선 항목까지 한꺼번에 커밋하는 방법을 쓴다.

## 선거 제한이 커밋된 항목을 지키는 증명

증명에는 성질이 하나 더 쓰인다. 한 로그 안에서 항목의 임기는 뒤로 갈수록 작아지지 않는다. 서버의 현재 임기는 줄지 않고 자기 로그에 있는 모든 항목의 임기 이상이므로, 리더가 현재 임기로 붙이는 항목은 앞 항목보다 임기가 낮을 수 없다. 팔로워의 로그는 AppendEntries를 처리한 뒤 그대로이거나 리더 로그의 앞부분이 되므로 이 순서가 유지된다.

보일 명제는 이렇다. 임기 $T$의 리더가 자기 임기의 항목 $e$를 커밋했다면, $T$보다 큰 임기의 모든 리더는 $e$를 갖고 있다. 반대로 $e$가 없는 리더가 있다고 하고, 그중 가장 작은 임기를 $U$라 하자.

1. $e$는 과반수에 저장되었고, 임기 $U$의 리더는 과반수의 표를 받았다. 두 과반수에 함께 속한 투표자 $V$가 있다.
2. $V$는 임기 $U$의 투표보다 먼저 $e$를 저장했다. 먼저 투표했다면 $V$의 임기가 이미 $U$여서, 임기 $T$의 AppendEntries를 거부했을 것이다.
3. $V$는 투표하는 순간에도 $e$를 갖고 있었다. 팔로워는 리더와 충돌할 때만 항목을 지우는데, $U$를 가장 작게 골랐으므로 $T$와 $U$ 사이의 리더는 모두 $e$를 갖고 있다. $e$와 충돌할 리더가 없었다.
4. $V$가 표를 주었으므로 임기 $U$ 리더의 로그는 $V$의 로그보다 뒤처지지 않는다. 가능한 경우는 둘이다.
5. 마지막 임기가 같은 경우, 리더의 로그가 $V$보다 짧지 않다. 마지막 임기가 같으므로 $V$의 마지막 항목 자리에서 두 로그의 항목이 일치하고, 로그 일치 성질에 따라 리더는 $V$의 항목을 모두 갖는다. $e$도 있으므로 모순이다.
6. 리더의 마지막 임기가 더 큰 경우를 보자. $V$는 $e$를 갖고 있고 로그의 임기는 뒤로 갈수록 작아지지 않으므로, $V$의 마지막 임기는 $T$ 이상이다. 표를 받을 때의 로그에는 임기 $U$의 항목이 아직 없다. 따라서 리더의 마지막 항목을 만든 리더의 임기는 $T$보다 크고 $U$보다 작다. $U$의 선택에 따라 그 리더는 $e$를 갖고 있었고, 로그 일치 성질에 따라 그 항목을 받은 임기 $U$의 리더도 $e$를 갖는다. 역시 모순이다.

5번의 "항목이 일치한다"는 한 임기의 항목을 한 리더가 순서대로 만든다는 사실에서 나온다. 같은 임기의 마지막 항목을 가진 두 로그는 그 임기 리더의 로그 앞부분이므로, 긴 쪽이 짧은 쪽을 포함한다.

증명은 앞에서 본 규칙을 하나씩 쓴다. 1번은 과반수의 겹침, 2번은 낮은 임기의 거부, 4번은 선거 제한, 5번과 6번은 로그 일치 성질이다. 이전 임기 항목의 커밋을 막는 이유도 2번에 드러난다. 앞 절의 임기 2 항목은 임기 2가 아니라 임기 4에 N2로 복제되었고, N2는 그 전에 임기 3의 N4에게 투표했다. "투표보다 먼저 저장했다"가 거짓이 되어 증명이 끊긴다.

이 명제에서 상태 기계의 안전성이 따라온다. 서버들이 커밋된 항목만 인덱스 순서로 적용한다면, 같은 인덱스에 서로 다른 명령을 적용하는 서버는 없다.

## 5노드 클러스터가 둘로 갈라졌을 때

N0이 임기 1의 리더인 상태에서 네트워크가 {N0, N1}과 {N2, N3, N4}로 갈라졌다고 하자. `*`는 그 노드가 커밋된 것으로 아는 항목이다.

| 단계 | 일어난 일 | N0, N1 | N2, N3, N4 |
|---:|---|---|---|
| 0 | 분할 전. 모두 임기 1 | `a/1*` | `a/1*` |
| 1 | N0이 x를 받아 N1에 복제. 저장한 노드가 2대라 커밋하지 못함 | `a/1* x/1` | `a/1*` |
| 2 | N2가 타임아웃 뒤 임기 2로 출마. 3표로 당선 | `a/1* x/1` | `a/1*` |
| 3 | N2가 y를 받아 N3, N4에 복제. 3대가 저장해 커밋 | `a/1* x/1` | `a/1* y/2*` |
| 4 | 분할이 풀림. N0이 임기 2를 보고 팔로워가 됨 | `a/1* x/1` | `a/1* y/2*` |
| 5 | N2의 AppendEntries가 인덱스 1부터 덮어씀 | `a/1* y/2*` | `a/1* y/2*` |

2단계부터 4단계 직전까지는 리더가 둘이다. N0은 더 높은 임기를 볼 길이 없어 자신이 리더라고 믿는다. Raft가 금지하는 것은 같은 임기의 두 리더이지, 서로 다른 임기의 리더가 잠시 함께 있는 상황이 아니다. 과반수에 닿는 쪽은 하나뿐이므로 새 항목을 커밋하는 쪽도 하나다.

사라진 x는 커밋된 적이 없다. N0은 x에 성공을 응답하지 않았고 클라이언트는 타임아웃을 본다. 과반수를 셀 때 분모는 통신이 되는 노드 수가 아니라 구성원 전체인 5다. N0이 닿는 2대를 기준으로 과반수를 세면 x와 y가 같은 인덱스에 모두 커밋되어 합의가 깨진다.

다음 모의실험은 이 추적에서 리더와 로그, 커밋 위치가 바뀌는 흐름을 재현한다. 추적과 맞추려고 선거 타임아웃을 무작위가 아니라 노드마다 다른 고정값으로 두었고, 메시지는 같은 틱 안에 도착한다. 복제는 리더의 로그 전체를 복사하는 것으로 줄였으므로 직전 항목의 일치 검사는 들어 있지 않다. 그 검사와 충돌 구간 덮어쓰기는 앞의 Java 예제가 보여 준다.

```python
N = 5
MAJORITY = N // 2 + 1

class Node:
    def __init__(self, nid):
        self.id, self.term, self.voted_for = nid, 0, None
        self.role, self.log, self.commit = "follower", [], -1
        self.reset()
    def reset(self):
        self.wait = 5 + self.id  # 재현을 위해 타임아웃을 노드마다 고정한다
    def last(self):
        return (self.log[-1][0] if self.log else 0, len(self.log))
    def see_term(self, term):
        if term > self.term:
            self.term, self.voted_for, self.role = term, None, "follower"
    def __str__(self):
        marks = (f"{c}/{t}" + "*" * (i <= self.commit) for i, (t, c) in enumerate(self.log))
        return f"N{self.id}[{' '.join(marks)}]"

nodes = [Node(i) for i in range(N)]

def peers(me):  # side 값이 같은 노드끼리만 통신한다
    return [p for p in nodes if p is not me and side[p.id] == side[me.id]]

def elect(cand):
    cand.term, cand.voted_for, votes = cand.term + 1, cand.id, 1
    cand.reset()
    for p in peers(cand):
        p.see_term(cand.term)
        if p.term == cand.term and p.voted_for is None and cand.last() >= p.last():
            p.voted_for, votes = cand.id, votes + 1
            p.reset()
    if votes >= MAJORITY:
        cand.role = "leader"

def replicate(leader):
    acks = 1
    for p in peers(leader):
        if p.term > leader.term:
            return leader.see_term(p.term)  # 옛 리더는 물러난다
        p.see_term(leader.term)
        p.log, p.commit = list(leader.log), max(p.commit, leader.commit)
        p.reset()
        acks += 1
    if acks >= MAJORITY and leader.log and leader.log[-1][0] == leader.term:
        leader.commit = len(leader.log) - 1

for title, side, target, command, ticks in [
    ("첫 선거", [0, 0, 0, 0, 0], 0, "", 6),
    ("N0에 a", [0, 0, 0, 0, 0], 0, "a", 2),
    ("분할 중 N0에 x", [0, 0, 1, 1, 1], 0, "x", 10),
    ("분할 중 N2에 y", [0, 0, 1, 1, 1], 2, "y", 2),
    ("복구", [0, 0, 0, 0, 0], 0, "", 2),
]:
    if command:
        nodes[target].log.append((nodes[target].term, command))
    for _ in range(ticks):
        for node in nodes:
            if node.role == "leader":
                replicate(node)
            else:
                node.wait -= 1
                if node.wait == 0:
                    elect(node)
    print(f"{title}: 리더", *(f"N{n.id}(임기 {n.term})" for n in nodes if n.role == "leader"))
    print("   ", *nodes)
print("모든 로그가 같음:", len({tuple(n.log) for n in nodes}) == 1)
```

```text
첫 선거: 리더 N0(임기 1)
    N0[] N1[] N2[] N3[] N4[]
N0에 a: 리더 N0(임기 1)
    N0[a/1*] N1[a/1*] N2[a/1*] N3[a/1*] N4[a/1*]
분할 중 N0에 x: 리더 N0(임기 1) N2(임기 2)
    N0[a/1* x/1] N1[a/1* x/1] N2[a/1*] N3[a/1*] N4[a/1*]
분할 중 N2에 y: 리더 N0(임기 1) N2(임기 2)
    N0[a/1* x/1] N1[a/1* x/1] N2[a/1* y/2*] N3[a/1* y/2*] N4[a/1* y/2*]
복구: 리더 N2(임기 2)
    N0[a/1* y/2*] N1[a/1* y/2*] N2[a/1* y/2*] N3[a/1* y/2*] N4[a/1* y/2*]
모든 로그가 같음: True
```

분할 중에는 리더가 둘 보이지만, 새 항목에 커밋 표시가 붙는 쪽은 노드가 3대인 쪽뿐이다. 복구 뒤에는 임기가 높은 리더만 남고 다섯 로그가 같아진다.

리더가 다수 쪽에 남는 분할은 양상이 다르다. 다수 쪽은 리더를 바꾸지 않고 계속 커밋한다. 소수 쪽 노드들은 타임아웃마다 임기를 올리지만 표가 모자라 당선되지 못한다. 분할이 풀리면 이들의 높은 임기 때문에 멀쩡한 리더가 물러나고 선거를 한 번 더 치른다. 안전성에는 문제가 없지만 쓰기가 잠시 멈춘다. 임기를 올리기 전에 이길 수 있는지 먼저 물어보는 사전 투표(pre-vote)는 이 방해를 줄이는 확장이며, etcd의 Raft 구현도 지원한다.

## etcd와 쿠버네티스 컨트롤 플레인에서 달라지는 것

쿠버네티스의 구성 요소는 etcd를 직접 읽고 쓰지 않고 API server를 거친다. [쿠버네티스 3장](/posts/skala-kubernetes-ch03-architecture/)의 구조를 Raft로 읽으면, `kubectl apply`의 저장 단계는 etcd 클러스터의 과반수가 로그 항목을 저장하고 커밋하는 일이다. etcd가 3대라면 한 대가 멈춰도 저장이 계속된다. 두 대가 멈추면 남은 한 대는 데이터를 갖고 있어도 새 쓰기를 커밋할 수 없다. 이미 노드에서 실행 중인 컨테이너는 곧바로 사라지지 않지만 배포와 스케줄링, 복구처럼 상태를 바꾸는 일이 멈춘다.

스케줄러와 컨트롤러 매니저를 여러 개 띄울 때도 하나만 일하도록 리더를 뽑는다. 이들은 Raft를 따로 실행하지 않는다. API server에 있는 Lease 객체를 먼저 갱신한 쪽이 리더가 되며, 객체 갱신의 일관성은 결국 etcd의 합의에 기댄다.

### 읽기에도 합의가 필요하다

추적의 3단계에서 N0에게 읽기를 보내고 N0이 자기 상태만 보고 답하면, 이미 커밋된 y가 빠진 옛 값이 나온다. 리더라고 믿는 것과 지금 리더인 것은 다르다. 최신 읽기를 보장하려면 리더가 과반수와 통신해 자기 지위를 확인하는 식의 절차가 더 필요하다.

etcd의 읽기는 기본적으로 선형화 가능하며, 그만큼 합의 과정의 비용을 치른다. 요청을 직렬화 가능(serializable) 모드로 바꾸면 접속한 멤버가 자기 데이터로 답해 빠르지만, 정족수 기준으로 오래된 값을 볼 수 있다. 소수 쪽에 고립된 멤버도 이 모드의 읽기에는 답할 수 있다.

### 결과를 바꾸는 오해

타임아웃은 실패가 아니라 미정이다. 추적의 x는 사라졌지만, 응답만 유실되고 커밋은 끝난 경우에도 클라이언트가 보는 화면은 같다. "재고를 1 줄여라"를 그대로 다시 보내면 두 번 적용될 수 있다. 요청에 고유 번호를 붙여 상태 기계가 중복을 거르게 하거나, 읽은 버전이 그대로일 때만 쓰는 조건부 갱신을 써야 한다.

노드를 늘려도 쓰기 처리량(throughput)은 오르지 않는다. 모든 쓰기가 리더를 거치고, 묶어 보내지 않으면 항목마다 요청과 응답이 $2(n-1)$개 오간다. 3대면 4개, 5대면 8개다. 노드 추가는 견디는 정지 수를 늘리는 수단이다. 쓰기를 나누려면 데이터를 샤딩하고 샤드마다 합의 그룹을 따로 두어야 한다.

데이터센터 두 곳에 나누어 두면 어느 한 곳을 잃어도 견딜 것처럼 보인다. 두 곳의 노드 수를 $a$, $b$라 하면 어느 쪽만 남아도 과반수여야 하므로 $a \ge q$, $b \ge q$다. 더하면 $a+b \ge 2q > n$이 되어 $a+b=n$과 모순이다. 한 구역의 상실을 견디려면 구역이 적어도 셋 필요하다.

### 교과서 모델에 더해지는 부품

앞의 설명은 로그가 끝없이 자라고 구성원이 고정되어 있다고 보았다. 실제 구현은 적용이 끝난 상태를 스냅샷으로 저장하고 그 앞의 로그를 버린다. 너무 뒤처져 필요한 로그가 이미 버려진 팔로워에게는 스냅샷을 보낸다.

구성원 변경도 한 번에 바꾸면 위험하다. {N0, N1, N2}를 다섯 대로 늘리는 도중에 N0, N1은 옛 구성을, N2, N3, N4는 새 구성을 쓰고 있다면, 옛 과반수 {N0, N1}과 새 과반수 {N2, N3, N4}가 겹치지 않는다. 증명의 첫 줄이 무너지는 셈이다. Raft 논문은 옛 구성과 새 구성 양쪽의 과반수를 모두 요구하는 중간 단계를 두어 이를 막는다.

### 이어지는 글

- [쿠버네티스 4장](/posts/skala-kubernetes-ch04-cluster-internals/): API 요청의 일곱 관문 가운데 마지막이 etcd 저장이며, etcd가 멈췄을 때 계속되는 일과 막히는 일을 표로 정리한다.
- [쿠버네티스 3장](/posts/skala-kubernetes-ch03-architecture/): API server가 etcd 앞의 공통 관문이 되는 구조와, etcd가 멈추면 클러스터 상태를 바꿀 수 없다는 증상을 설명한다.
- [스마트 데이터 4일차](/posts/skala-smart-data-day4/): 정족수에 닿지 못하면 쓰기를 거부하는 선택을 CAP와 연결하고, range마다 합의를 거쳐 커밋하는 분산 SQL을 소개한다.

## 참고문헌

- Diego Ongaro, John Ousterhout, *In Search of an Understandable Consensus Algorithm*, USENIX ATC 2014. <https://www.usenix.org/conference/atc14/technical-sessions/presentation/ongaro>
- Michael J. Fischer, Nancy A. Lynch, Michael S. Paterson, *Impossibility of distributed consensus with one faulty process*, Journal of the ACM 1985. <https://doi.org/10.1145/3149.214121>
- Raft 프로젝트, *The Raft Consensus Algorithm*, 공식 사이트. <https://raft.github.io/>
- etcd, *etcd API guarantees*, 공식 문서. <https://etcd.io/docs/v3.5/learning/api_guarantees/>
