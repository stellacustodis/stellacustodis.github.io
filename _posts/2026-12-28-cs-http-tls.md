---
title: "HTTP와 TLS의 연결 비용, 토큰 스트리밍"
date: 2026-12-28 05:11:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, networking, http, tls, sse, llm-serving]
description: "HTTP와 TLS의 연결 비용을 왕복 횟수로 세고, chunked 전송과 SSE로 흐르는 토큰이 프록시 버퍼에서 늦어지는 과정을 추적한다."
permalink: /posts/cs-http-tls/
math: true
---

LLM 채팅 화면에서 질문을 보내면 첫 글자가 뜰 때까지 잠깐 멈추고, 그 뒤로 글자가 이어서 나온다. 이 멈춤에는 GPU 계산뿐 아니라 TCP 연결, TLS 핸드셰이크, 요청이 서버까지 가는 시간이 들어 있다. 글자가 한 뭉텅이씩 끊겨 나온다면 모델은 일정한 속도로 토큰을 만드는데 중간 프록시가 모아 두고 있을 수도 있다.

배포 환경에서는 요청이 연결 하나로 끝나지 않는 경우가 많다. [쿠버네티스 11장](/posts/skala-kubernetes-ch11-ingress/)의 구성처럼 TLS를 ALB에서 종료하면 브라우저와 ALB 사이에는 HTTPS 연결이, ALB와 애플리케이션 사이에는 별도의 HTTP 연결이 놓일 수 있다. 토큰 하나가 두 연결을 차례로 지난다. 이 글은 연결을 여는 비용을 왕복 횟수로 세고, 응답을 조각내어 보내는 형식과 그 조각이 늦어지는 지점을 따라간다. 재전송과 혼잡 창의 원리는 [TCP의 신뢰성과 혼잡 제어](/posts/cs-tcp/)에 있으므로 필요한 결론만 쓴다.

## 다시 보내도 되는 요청

HTTP 메서드에는 재시도 가능성을 판단하는 두 성질이 정의되어 있다. **안전한(safe) 메서드**는 클라이언트가 서버 상태의 변경을 요구하지 않는 메서드다. **멱등(idempotent) 메서드**는 같은 요청을 여러 번 보냈을 때 의도한 효과가 한 번 보냈을 때와 같은 메서드다.

| 메서드 | 안전 | 멱등 | 이유 |
|---|---|---|---|
| GET, HEAD, OPTIONS | 예 | 예 | 변경을 요구하지 않는다 |
| PUT | 아니오 | 예 | 같은 표현으로 덮어쓴다 |
| DELETE | 아니오 | 예 | 두 번 지워도 없는 상태다 |
| POST | 아니오 | 아니오 | 처리 방식을 자원이 정한다 |
| PATCH | 아니오 | 아니오 | "1 증가" 같은 변경을 담을 수 있다 |

안전하면 멱등이지만 역은 성립하지 않는다. 멱등성은 서버에 남는 의도된 효과에 관한 성질이므로 응답까지 같을 필요는 없다. DELETE의 첫 응답이 204이고 두 번째가 404여도 멱등이다. 이 성질은 메서드의 의미가 정한 계약이다. GET 처리기 안에서 잔액을 줄이는 코드를 짜면 계약을 어긴 것이고, 프로토콜이 이를 막아 주지는 않는다.

멱등성이 필요한 순간은 응답을 받지 못하고 연결이 끊겼을 때다. 클라이언트가 보는 모습은 같지만 서버의 상태는 세 가지일 수 있다.

```text
1. 요청이 서버에 도착하지 않았다
2. 서버가 요청을 처리하는 중이다
3. 처리는 끝났고 응답만 사라졌다
```

TCP의 확인 응답은 상대 커널이 바이트를 받았다는 뜻이므로 2와 3을 구분해 주지 못한다. 그래서 HTTP 표준은 멱등이 아닌 요청을 자동으로 재시도하지 말라고 권한다. 예외는 그 요청이 실제로는 멱등임을 알거나, 원래 요청이 적용되지 않았음을 확인할 수단이 있을 때다. HTTP/2에는 그런 수단이 일부 있다. 스트림이 `REFUSED_STREAM`으로 거절되었거나 `GOAWAY`가 알린 마지막 스트림 번호보다 큰 번호였다면 서버가 처리하지 않은 요청이다.

상태 코드를 받았다면 정보가 더 많다.

| 상태 코드 | 의미 | 재시도 판단 |
|---|---|---|
| 400, 401, 403, 404 | 요청이나 권한의 문제 | 같은 요청을 반복해도 대개 결과가 같다 |
| 408 | 서버가 요청을 기다리다 끝냈다 | 새 연결로 다시 보낼 수 있다 |
| 429 | 요청이 너무 많다 | `Retry-After`가 있으면 따르고 간격을 늘린다 |
| 500 | 처리 중 예상하지 못한 오류 | 일부가 적용됐을 수 있어 멱등일 때 재시도한다 |
| 502, 504 | 게이트웨이가 상류의 정상 응답을 받지 못했다 | 상류는 처리했거나 처리 중일 수 있다 |
| 503 | 일시적 과부하나 점검 | `Retry-After`를 따르고 간격을 늘린다 |

토큰 생성 요청은 보통 POST다. 504를 받고 곧바로 다시 보내면 첫 요청이 GPU에서 계속 도는 동안 같은 계산이 하나 더 들어갈 수 있다. 부작용이 있는 POST를 재시도해야 한다면 클라이언트가 요청마다 고유한 키를 붙이고, 서버가 키와 결과를 저장해 두 번째 요청에 저장된 결과를 돌려주는 방법을 쓴다. 이것은 애플리케이션이 HTTP 위에 추가하는 계약이다.

재시도는 계층마다 곱해진다. 클라이언트, 게이트웨이, 애플리케이션이 각각 최대 3번 시도하고 맨 아래 서버가 계속 실패하면, 그 서버는 요청 하나에 대해 최대 $3^3=27$번 호출된다. 재시도는 한 계층에 두고, 간격을 지수적으로 늘리면서 무작위 값을 섞고, 전체 횟수에 상한을 둔다.

## 요청을 보내기 전의 왕복

왕복 시간(RTT)은 작은 패킷이 상대에게 갔다가 그 답이 돌아오기까지의 시간이다. 거리에서 오는 전파 지연은 대역폭을 늘려도 줄지 않는다. 그래서 작은 요청의 연결 비용은 바이트 수보다 왕복 횟수로 세는 편이 정확하다.

TCP는 SYN을 보내고 SYN+ACK를 받으면 클라이언트가 데이터를 보낼 수 있다. 세 번째 ACK는 데이터와 함께 떠날 수 있으므로 요청 전 비용은 1 RTT다. 그 위에서 TLS 1.3의 전체 핸드셰이크가 1 RTT를 더 쓴다. 중괄호는 핸드셰이크 키로, 대괄호는 애플리케이션 키로 암호화된 내용이다.

```text
클라이언트                                        서버
ClientHello + 키 교환용 공개값      ───────▶
                                    ◀───────  ServerHello + 키 교환용 공개값
                                              {EncryptedExtensions}
                                              {Certificate}
                                              {CertificateVerify}
                                              {Finished}
{Finished} [HTTP 요청]              ───────▶
                                    ◀───────  [HTTP 응답]
```

양쪽은 임시 비밀값을 하나씩 만들고 거기서 계산한 공개값만 교환한다. 각자 자기 비밀값과 상대의 공개값을 결합하면 같은 공유 비밀이 나온다. 도청자는 공개값 두 개를 보지만 거기서 공유 비밀을 구하는 계산은 현실적으로 어렵다고 여겨진다.

TLS 1.2의 전체 핸드셰이크는 2 RTT다. 서버가 암호 방식과 매개변수를 고른 뒤에야 클라이언트가 자기 키 교환 메시지를 보냈기 때문이다. TLS 1.3 클라이언트는 서버가 지원할 만한 그룹을 예상해 첫 메시지에 공개값을 미리 싣는다. 예상이 틀리면 서버가 `HelloRetryRequest`로 다른 그룹을 요구하고 왕복이 하나 늘어난다.

QUIC은 전송 연결 수립과 TLS 1.3 핸드셰이크를 같은 왕복에 싣는다. HTTP/3은 QUIC 위에서 동작한다. DNS 조회, 패킷 손실, `HelloRetryRequest`, TCP Fast Open이 없다고 두면 왕복 수는 다음과 같다.

| 연결 방식 | 요청 전 왕복 | 첫 응답 바이트까지의 왕복 |
|---|---:|---:|
| 이미 열린 연결 | 0 | 1 |
| TCP, TLS 없음 | 1 | 2 |
| TCP + TLS 1.2 | 3 | 4 |
| TCP + TLS 1.3 | 2 | 3 |
| TCP + TLS 1.3 0-RTT | 1 | 2 |
| QUIC | 1 | 2 |
| QUIC 0-RTT | 0 | 1 |

세션을 재개하면 왕복이 저절로 준다고 생각하기 쉽다. TLS 1.3에서 이전 연결의 키로 재개하는 것만으로는 여전히 1 RTT가 든다. 이때 줄어드는 것은 인증서 전송과 서명 검증이다. 왕복까지 없애려면 클라이언트가 첫 메시지에 요청 데이터를 함께 싣는 0-RTT를 써야 한다.

0-RTT 데이터에는 대가가 있다. 공격자가 그 패킷을 복사해 다시 보내는 재전송 공격을 TLS만으로는 완전히 막지 못하고, 순방향 비밀성도 없다. 여러 번 적용되어도 되는 요청만 실을 수 있으므로 앞 절의 안전성과 멱등성이 여기서 다시 기준이 된다. 토큰 생성이나 결제 같은 POST를 실으려면 애플리케이션이 중복을 따로 걸러야 한다.

## 인증서가 증명하는 범위

키 교환만으로는 상대가 누구인지 알 수 없다. 중간자가 클라이언트와 서버 각각과 따로 키를 교환하고 내용을 중계할 수 있기 때문이다. 인증서는 공개키와 도메인 이름의 결합을 인증기관(CA)이 서명한 문서이고, 클라이언트는 다음을 확인한다.

1. 서명 사슬이 자신이 신뢰하는 루트 인증서로 이어진다.
2. 인증서의 이름이 접속하려던 호스트 이름과 맞는다.
3. 현재 시각이 유효 기간 안에 있다.
4. `CertificateVerify`의 서명이 인증서의 공개키로 검증된다.
5. `Finished`의 인증 코드가 지금까지의 핸드셰이크 내용과 맞는다.

인증서는 공개 문서라서 누구나 복사해 보낼 수 있다. 4번이 필요한 이유다. 서버는 이번 핸드셰이크의 기록에 개인키로 서명해 그 키를 실제로 가지고 있음을 보인다. 5번은 중간에서 협상 내용을 바꾸지 않았음을 확인한다. 인증서 폐기를 확인하는 방식은 클라이언트마다 다르다.

이 검사가 통과하면 그 이름으로 발급된 인증서의 개인키를 가진 쪽과 통신하고 있다고 볼 수 있다. 운영자가 정직한지, 응답 내용이 옳은지는 증명하지 않는다. 보호 구간도 TLS가 끝나는 곳까지다. 로드 밸런서에서 TLS를 종료하면 클라이언트가 확인한 상대는 로드 밸런서이고, 그 뒤 구간을 보호하려면 별도의 TLS 연결이 필요하다.

TLS 1.3의 인증서 기반 핸드셰이크는 연결마다 임시 키를 쓴다. 인증서의 개인키가 나중에 유출되어도 그것만으로 과거에 기록해 둔 통신을 복호화할 수 없다. 이 성질이 순방향 비밀성(forward secrecy)이다. 다만 유출된 키로 앞으로의 연결에서 서버를 사칭하는 일은 가능하다.

목적지 IP 주소처럼 암호화 뒤에도 보이는 정보는 [Full-Stack Engineering 1일차](/posts/skala-frontend-day1/)에서 다룬다. 스트리밍에서는 길이도 신경 쓸 만하다. TLS 1.3은 패딩을 허용하지만 패딩을 넣지 않으면 레코드 크기에서 내용의 길이가 드러난다. 토큰마다 레코드를 하나씩 보내면 관찰자는 토큰 길이의 순서를 짐작할 단서를 얻는다.

## 연결 하나를 여러 요청이 쓰는 방법

### keep-alive가 줄이는 왕복

HTTP/1.1 연결은 기본으로 유지된다. 한쪽이 `Connection: close`를 보내거나 연결을 닫기 전까지 다음 요청이 같은 연결을 쓴다. 요청 전 왕복 수를 $h$, RTT를 $R$, 서버가 요청을 받고 첫 바이트를 내보낼 때까지의 시간을 $S$라 하자. 응답이 작아 첫 바이트와 거의 함께 끝난다고 두고 $N$개를 차례로 보내면 매번 새 연결을 여는 시간은 다음과 같다.

$$
T_{\mathrm{new}} = N\{(h+1)R + S\}
$$

재사용하면 핸드셰이크를 한 번만 한다.

$$
T_{\mathrm{reuse}} = hR + N(R+S)
$$

두 식을 빼면 $(N-1)hR$이 남는다. $S$는 사라진다. $R=40$ ms, $h=2$, $N=20$이면 줄어드는 시간은 $19\times2\times40=1{,}520$ ms다. 서명 검증 같은 CPU 비용도 함께 준다.

### 풀의 크기와 닫히는 순간의 경쟁

연결 풀(connection pool)은 응답이 끝난 연결을 보관했다가 다음 요청에 빌려준다. HTTP/1.1에서는 응답 하나가 끝날 때까지 연결 하나가 묶이므로, 필요한 연결 수는 동시에 진행 중인 요청 수와 같다. 평균 동시 요청 수는 리틀의 법칙 $L=\lambda W$로 구한다. 초당 20개의 요청이 들어오고 응답 하나가 10초 동안 스트리밍된다면 평균 $20\times10=200$개의 연결이 묶인다. 같은 도착률이라도 50 ms에 끝나는 API라면 평균 1개다. 일반 API에 맞춘 풀을 생성 요청에 그대로 쓰면 GPU가 비어 있어도 요청이 풀 앞에서 기다릴 수 있다. 대기열이 길어지는 원리는 [스케줄링과 대기열](/posts/cs-scheduling/)과 이어진다.

유휴 연결에는 경쟁 상태(race condition)가 있다. 서버가 유휴 시간 초과로 연결을 닫는 순간 클라이언트가 그 연결에 요청을 쓰면, 요청이 처리되었는지 모르는 채 오류를 받는다. 클라이언트의 유휴 제한을 서버보다 짧게 두면 이런 일이 줄어들지만 사라지지는 않는다. 남는 경우는 멱등성으로 판단한다.

### 다중화와 막히는 단위

HTTP/1.1의 파이프라이닝은 응답을 기다리지 않고 요청을 연달아 보내게 해 주지만, 응답은 요청 순서대로 와야 한다. 앞 응답이 늦으면 뒤 응답이 준비되어도 막힌다. 이것이 선두 차단(head-of-line blocking)이다. 실제 클라이언트는 대개 연결을 여러 개 열어 동시성을 얻는다.

HTTP/2는 메시지를 프레임으로 나누고 프레임마다 스트림 번호를 붙인다. 여러 응답의 프레임을 한 TCP 연결에 섞어 보낼 수 있다. HTTP/3은 스트림을 QUIC에 맡긴다.

| 항목 | HTTP/1.1 | HTTP/2 | HTTP/3 |
|---|---|---|---|
| 전송 계층 | TCP | TCP | UDP 위의 QUIC |
| 한 연결의 동시 응답 | 순서대로 하나씩 | 프레임을 섞는다 | 스트림별로 섞는다 |
| 응답의 끝 | 길이, chunked, 연결 종료 | `END_STREAM` 표시 | 스트림 종료 |
| 손실 하나가 막는 범위 | 그 연결의 뒤쪽 바이트 | 연결의 모든 스트림 | 데이터를 잃은 스트림 |

차이는 패킷을 잃었을 때 드러난다. 스트림 A, B, C의 데이터가 A1, B1, C1, A2, B2, C2 순서로 한 패킷씩 떠나 시각 1부터 6에 도착할 예정이라고 하자. B1을 잃었고 재전송된 B1이 시각 9에 도착한다고 가정한다. 표의 값은 애플리케이션이 데이터를 읽을 수 있는 시각이다.

| 데이터 | 패킷 도착 | HTTP/2, TCP | HTTP/3, QUIC |
|---|---:|---:|---:|
| A1 | 1 | 1 | 1 |
| B1 | 9 | 9 | 9 |
| C1 | 3 | 9 | 3 |
| A2 | 4 | 9 | 4 |
| B2 | 5 | 9 | 9 |
| C2 | 6 | 9 | 6 |

TCP는 스트림을 모르고 바이트 순서 하나만 지킨다. B1의 빈자리 뒤에 있는 데이터는 커널에 도착해 있어도 읽을 수 없다. QUIC은 스트림마다 순서를 지키므로 A와 C가 먼저 끝난다. B2가 B1을 기다리는 것은 같다. 토큰 스트림 하나만 흐르는 연결이라면 HTTP/3으로 바꿔도 손실 뒤의 토큰은 앞 토큰을 기다린다.

HTTP/2에서는 연결 수가 줄어드는 대신 부하가 몰릴 수 있다. 연결 단위로 서버를 고르는 L4 로드 밸런서 뒤에서는 오래 유지되는 연결 하나의 모든 스트림이 같은 서버로 간다. 요청 단위로 나누려면 HTTP/2를 해석하는 프록시나 클라이언트 쪽 분산이 필요하다.

## 첫 바이트까지의 시간

요청이 작아 한 번에 다 나간다면 첫 응답 바이트까지의 시간은 $(h+1)R+S$다. 새 TCP와 TLS 1.3 연결에서 이 식이 나오는 과정을 시각별로 적어 보자. RTT 40 ms, 편도 20 ms, 서버의 첫 토큰 계산 200 ms로 가정하고 암호 연산 시간은 무시한다.

| 시각(ms) | 사건 |
|---:|---|
| 0 | 클라이언트가 SYN을 보낸다 |
| 20 | 서버가 SYN을 받고 SYN+ACK를 보낸다 |
| 40 | 클라이언트가 ACK와 ClientHello를 보낸다 |
| 60 | 서버가 ServerHello부터 Finished까지 보낸다 |
| 80 | 클라이언트가 검증을 마치고 Finished와 요청을 보낸다 |
| 100 | 서버가 요청을 받고 계산을 시작한다 |
| 300 | 서버가 첫 토큰을 보낸다 |
| 320 | 클라이언트가 첫 바이트를 받는다 |

$(2+1)\times40+200=320$ ms와 같다. 열린 연결을 쓰면 앞의 80 ms가 없어져 240 ms가 된다.

긴 문서를 붙인 프롬프트는 한 번에 나가지 않을 수 있다. 새 TCP 연결은 혼잡 창이 작은 상태에서 시작하고, 손실이 없으면 느린 시작 동안 창이 왕복마다 약 두 배로 커진다. 요청을 보내는 데 필요한 회차를 $u$라 하면 식은 다음과 같다.

$$
T_{\mathrm{first}} = (h+u)R + S
$$

초기 창을 10 세그먼트, 세그먼트를 1,460 B로 가정하면 회차별 누적 전송량은 14,600 B, 43,800 B, 102,200 B다. 100,000 B 요청은 3회차가 필요하므로 새 TCP + TLS 1.3 연결에서 $(2+3)\times40+200=400$ ms가 된다. 창이 이미 커진 연결을 재사용하면 이 추가 왕복도 줄어든다. 다만 Linux의 TCP는 오래 쉰 연결의 혼잡 창을 다시 줄일 수 있다.

아래 프로그램은 같은 모델로 프로토콜별 첫 응답과 순차 요청 20개의 시간을 계산한다. 대역폭과 손실은 넣지 않았다.

```python
"""왕복 횟수 모델로 계산한 첫 응답 시간"""

RTT = 40                        # ms, 가정
SERVER = 200                    # ms, 가정: 요청 수신부터 첫 바이트 송신까지
MSS, INIT_SEGMENTS = 1460, 10   # 가정: 초기 혼잡 창

# 요청을 보내기 전에 차례로 끝나야 하는 왕복
SETUP = {
    "TCP+TLS1.2": ("SYN", "ClientHello", "ClientKeyExchange"),
    "TCP+TLS1.3": ("SYN", "ClientHello"),
    "TCP+TLS1.3 0-RTT": ("SYN",),
    "QUIC": ("Initial",),
    "QUIC 0-RTT": (),
}


def upload_rounds(size):
    """느린 시작에서 size바이트를 모두 내보내는 데 필요한 회차."""
    window, sent, rounds = MSS * INIT_SEGMENTS, 0, 0
    while sent < size:
        sent += window
        window *= 2
        rounds += 1
    return rounds


def exchange(now, setup, rounds=1):
    """now에 시작한 요청의 첫 응답 바이트가 도착하는 시각."""
    for _ in setup:
        now += RTT
    now += (rounds - 1) * RTT   # 마지막 회차를 보낼 수 있을 때까지
    now += RTT / 2              # 요청의 끝이 서버에 도착
    now += SERVER
    return now + RTT / 2        # 첫 바이트가 클라이언트에 도착


def sequential(setup, count, reuse):
    now = 0.0
    for i in range(count):
        now = exchange(now, () if reuse and i > 0 else setup)
    return now


for name, setup in SETUP.items():
    first = exchange(0, setup)
    fresh = sequential(setup, 20, reuse=False)
    kept = sequential(setup, 20, reuse=True)
    print(f"{name}: 첫 응답 {first:.0f} ms, "
          f"20회 새 연결 {fresh:.0f} ms, 재사용 {kept:.0f} ms")
print(f"열린 연결의 첫 응답: {exchange(0, ()):.0f} ms")
for size in (10_000, 100_000, 1_000_000):
    rounds = upload_rounds(size)
    first = exchange(0, SETUP["TCP+TLS1.3"], rounds)
    print(f"요청 {size:,} B: 전송 {rounds}회차, TCP+TLS1.3 첫 응답 {first:.0f} ms")
```

```text
TCP+TLS1.2: 첫 응답 360 ms, 20회 새 연결 7200 ms, 재사용 4920 ms
TCP+TLS1.3: 첫 응답 320 ms, 20회 새 연결 6400 ms, 재사용 4880 ms
TCP+TLS1.3 0-RTT: 첫 응답 280 ms, 20회 새 연결 5600 ms, 재사용 4840 ms
QUIC: 첫 응답 280 ms, 20회 새 연결 5600 ms, 재사용 4840 ms
QUIC 0-RTT: 첫 응답 240 ms, 20회 새 연결 4800 ms, 재사용 4800 ms
열린 연결의 첫 응답: 240 ms
요청 10,000 B: 전송 1회차, TCP+TLS1.3 첫 응답 320 ms
요청 100,000 B: 전송 3회차, TCP+TLS1.3 첫 응답 400 ms
요청 1,000,000 B: 전송 7회차, TCP+TLS1.3 첫 응답 560 ms
```

프로토콜 사이의 첫 응답 차이는 요청 전 왕복 수의 차이에 RTT를 곱한 값이다. `SERVER`를 키워도 이 차이는 그대로이고 전체에서 차지하는 비율만 줄어든다. 재사용한 순차 요청에서는 두 번째부터 핸드셰이크 방식이 결과에 영향을 주지 않는다.

## 길이를 모르는 응답을 보내는 형식

### chunked는 상태 기계로 읽는다

생성이 끝나기 전에는 응답의 전체 길이를 알 수 없어 `Content-Length`를 적을 수 없다. HTTP/1.1의 chunked 전송은 본문을 조각으로 나누고 조각마다 길이를 16진수로 앞에 붙인다. 길이 0인 조각이 끝을 알린다.

```text
5\r\n          길이 5
hello\r\n      데이터 5바이트와 줄바꿈
0\r\n          마지막 조각
\r\n           트레일러 없음, 메시지 끝
```

HTTP/2와 HTTP/3에서는 chunked 전송을 쓰지 않는다. DATA 프레임에 이미 길이가 있고 스트림의 끝을 따로 표시하기 때문이다.

수신자가 조심할 점은 경계다. TCP는 바이트 스트림이라 `read` 한 번이 돌려주는 양이 조각과 맞지 않는다. 길이 숫자의 중간이나 `\r`과 `\n` 사이에서도 잘릴 수 있다. 따라서 해석기는 입력이 끊긴 지점을 상태로 저장해야 한다. 위 메시지가 다섯 번에 나뉘어 도착하면 상태는 이렇게 변한다.

| 도착한 입력 | 처리 뒤 상태 | 남은 길이 | 누적 본문 |
|---|---|---:|---|
| `5` | `SIZE` | 5 | 없음 |
| `\r\nhe` | `DATA` | 3 | `he` |
| `llo\r` | `DATA_LF` | 0 | `hello` |
| `\n0\r\n` | `LINE` | 0 | `hello` |
| `\r\n` | `DONE` | 0 | `hello` |

첫 입력 뒤의 상태가 `SIZE`인 것은 다음에 `0`이 와서 길이가 0x50이 될 수도 있기 때문이다. 아래 C 프로그램은 확장 필드와 트레일러까지 포함한 메시지를 가능한 모든 위치 두 곳에서 잘라 넣고 결과가 같은지 센다.

```c
#include <stdio.h>
#include <string.h>

#define MSG "B;x=1\r\ndata: one\n\n\r\n" "5\r\ndata:\r\n" \
            "6\r\n two\n\n\r\n" "0\r\nT: v\r\n\r\n"
enum state { SIZE, EXT, SIZE_LF, DATA, DATA_CR, DATA_LF,
             LINE, TRAILER, TRAILER_LF, LAST_LF, DONE, BAD };
struct chunked { enum state st; size_t left, digits, len; char out[64]; };

static int hex(char c) {
    const char *set = "0123456789abcdef0123456789ABCDEF", *p = c ? strchr(set, c) : NULL;
    return p ? (int)((p - set) % 16) : -1;
}

/* 한 바이트를 소비하고 다음 상태를 돌려준다 */
static enum state step(struct chunked *p, char c) {
    int v = hex(c);
    switch (p->st) {
    case SIZE:
        if (v < 0) return p->digits == 0 ? BAD : c == '\r' ? SIZE_LF : c == ';' ? EXT : BAD;
        if (p->digits++ == 8) return BAD;   /* 길이 숫자의 상한 */
        p->left = p->left * 16 + (size_t)v;
        return SIZE;
    case EXT:        return c == '\r' ? SIZE_LF : c == '\n' ? BAD : EXT;
    case SIZE_LF:    return c != '\n' ? BAD : p->left ? DATA : LINE;
    case DATA:
        if (p->len == sizeof p->out) return BAD;
        p->out[p->len++] = c;
        return --p->left ? DATA : DATA_CR;
    case DATA_CR:    return c == '\r' ? DATA_LF : BAD;
    case DATA_LF:    p->digits = 0; return c == '\n' ? SIZE : BAD;
    case LINE:       return c == '\r' ? LAST_LF : c == '\n' ? BAD : TRAILER;
    case TRAILER:    return c == '\r' ? TRAILER_LF : c == '\n' ? BAD : TRAILER;
    case TRAILER_LF: return c == '\n' ? LINE : BAD;
    case LAST_LF:    return c == '\n' ? DONE : BAD;
    default:         return p->st;
    }
}

static size_t feed(struct chunked *p, const char *in, size_t n) {
    size_t i = 0;
    while (i < n && p->st != DONE && p->st != BAD) p->st = step(p, in[i++]);
    return i;                               /* 소비한 바이트 수 */
}

int main(void) {
    static const char msg[] = MSG, want[] = "data: one\n\ndata: two\n\n";
    static const char piped[] = MSG "HTTP/1.1 200 OK\r\n";
    const size_t n = sizeof msg - 1;
    size_t cases = 0, same = 0;
    for (size_t a = 0; a <= n; a++)
        for (size_t b = a; b <= n; b++, cases++) {
            struct chunked p = {0};
            feed(&p, msg, a);
            feed(&p, msg + a, b - a);
            feed(&p, msg + b, n - b);
            same += p.st == DONE && p.len == sizeof want - 1 && !memcmp(p.out, want, p.len);
        }
    struct chunked cut = {0}, bad = {0}, next = {0};
    feed(&cut, msg, n - 1);
    feed(&bad, "5\r\nhello!\r\n", 11);
    printf("자르는 위치 조합 %zu가지 중 본문이 같은 경우: %zu가지\n", cases, same);
    printf("마지막 1바이트가 없을 때: %s\n", cut.st == DONE ? "완료" : "입력 대기");
    printf("선언한 길이보다 데이터가 길 때: %s\n", bad.st == BAD ? "형식 오류" : "통과");
    printf("다음 응답의 첫 바이트 앞에서 멈춤: %s\n",
           feed(&next, piped, sizeof piped - 1) == n ? "예" : "아니오");
    return 0;
}
```

```text
자르는 위치 조합 1431가지 중 본문이 같은 경우: 1431가지
마지막 1바이트가 없을 때: 입력 대기
선언한 길이보다 데이터가 길 때: 형식 오류
다음 응답의 첫 바이트 앞에서 멈춤: 예
```

소비한 바이트 수를 돌려주는 이유는 keep-alive 때문이다. 같은 연결에서 다음 응답의 바이트가 이미 버퍼에 들어와 있을 수 있으므로 메시지 끝에서 정확히 멈춰야 한다. 마지막 조각 없이 연결이 끊겼다면 받은 본문이 그럴듯해도 불완전한 응답이다.

### SSE는 이벤트의 경계를 정한다

chunked 조각의 경계에도 애플리케이션 의미는 없다. 위 C 예제의 두 번째 이벤트는 조각 두 개에 걸쳐 있다. 프록시는 조각을 합치거나 다시 나눌 수 있다. 이벤트의 경계는 그 위의 형식이 정해야 하고, SSE(Server-Sent Events)가 그런 형식이다.

SSE 본문은 `text/event-stream` 형식의 UTF-8 텍스트다. 한 줄이 필드 하나이고 빈 줄이 이벤트를 끝낸다.

| 줄 | 의미 |
|---|---|
| `data: 값` | 이벤트의 내용. 여러 줄이면 줄바꿈으로 이어 붙인다 |
| `event: 이름` | 이벤트 종류. 없으면 `message` |
| `id: 값` | 재연결할 때 `Last-Event-ID`로 보낼 값 |
| `retry: 숫자` | 재연결까지 기다릴 밀리초 |
| `: 글` | 주석. 이벤트를 만들지 않는다 |

빈 줄을 받기 전에 연결이 끝나면 만들던 이벤트는 버린다. 브라우저의 `EventSource`는 연결이 끊기면 다시 접속하면서 마지막 `id`를 보낸다. 끊긴 지점부터 이어 주려면 서버가 지난 이벤트를 저장하고 있어야 한다. `EventSource`는 GET 요청을 보내고 요청 본문을 지정할 수 없다. 긴 프롬프트를 POST로 보내는 API에서는 응답 스트림을 직접 읽어 같은 형식을 해석한다.

아래 Java 프로그램의 서버는 모든 바이트를 1바이트짜리 조각으로 보낸다. 한글 한 글자의 UTF-8 바이트도 서로 다른 조각에 놓인다. 또 클라이언트가 이벤트를 받았다고 알려야 다음 이벤트를 쓴다. 중간에서 응답 전체를 모은다면 서버의 대기가 시간 초과로 끝나는 구조다. 해석기는 `id`와 `data`만 다루고 콜론 없는 줄은 생략했다.

```java
import com.sun.net.httpserver.*;
import java.io.*;
import java.net.*;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.concurrent.*;

class Main {
    static final String[] BLOCKS = {
        ": 준비 중\n\nid: 1\ndata: 연결은\n\n",
        "id: 2\ndata: 한 번만\n\n",
        "id: 3\ndata: 첫 줄\ndata: 둘째 줄\n\n"};
    static final Semaphore SEEN = new Semaphore(0);     // 클라이언트가 받은 이벤트

    static void generate(HttpExchange ex) throws IOException {
        ex.getRequestBody().readAllBytes();
        ex.getResponseHeaders().set("Content-Type", "text/event-stream");
        ex.sendResponseHeaders(200, 0);                 // 0이면 chunked로 보낸다
        try (var out = ex.getResponseBody()) {
            for (String block : BLOCKS) {
                for (byte b : block.getBytes(StandardCharsets.UTF_8)) {
                    out.write(b);
                    out.flush();                        // 1바이트짜리 조각
                }
                if (!SEEN.tryAcquire(5, TimeUnit.SECONDS)) throw new IOException("전달되지 않음");
            }
        } catch (InterruptedException e) {
            throw new IOException(e);
        }
    }

    static void read(BufferedReader in, PrintStream log) throws IOException {
        String id = "";
        var data = new ArrayList<String>();
        for (String line; (line = in.readLine()) != null; ) {
            if (line.isEmpty() && !data.isEmpty()) {    // 빈 줄이 이벤트의 끝
                log.println("id " + id + ": " + String.join(" / ", data));
                data.clear();
                SEEN.release();
            }
            int colon = line.indexOf(':');
            if (colon <= 0) continue;                   // 0이면 주석
            String value = line.substring(colon + 1).replaceFirst("^ ", "");
            switch (line.substring(0, colon)) {
                case "id" -> id = value;
                case "data" -> data.add(value);
                default -> { }
            }
        }
    }

    public static void main(String[] args) throws Exception {
        var log = new PrintStream(System.out, true, StandardCharsets.UTF_8);
        var server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/generate", Main::generate);
        server.start();
        try {
            var uri = URI.create("http://127.0.0.1:" + server.getAddress().getPort() + "/generate");
            var client = HttpClient.newHttpClient();
            var request = HttpRequest.newBuilder(uri).version(HttpClient.Version.HTTP_1_1)
                    .POST(HttpRequest.BodyPublishers.ofString("{\"prompt\":\"test\"}")).build();
            var response = client.send(request, HttpResponse.BodyHandlers.ofInputStream());
            log.println("전송 방식: "
                    + response.headers().firstValue("Transfer-Encoding").orElse("없음"));
            read(new BufferedReader(new InputStreamReader(response.body(), StandardCharsets.UTF_8)), log);
            log.println("응답이 끝날 때 서버가 확인하지 못한 이벤트: " + SEEN.availablePermits());
        } finally { server.stop(0); }
    }
}
```

```text
전송 방식: chunked
id 1: 연결은
id 2: 한 번만
id 3: 첫 줄 / 둘째 줄
응답이 끝날 때 서버가 확인하지 못한 이벤트: 0
```

이벤트가 순서대로 나오는 것은 한 TCP 연결의 바이트 순서가 지켜지고 서버가 순서대로 썼기 때문이다. 서버는 마지막 이벤트까지 확인한 뒤 응답을 닫으므로, 모든 이벤트는 응답이 끝나기 전에 도착했다. `flush`는 이 프로그램의 버퍼를 비워 커널로 넘길 뿐이다. 상대의 `read` 한 번과 짝을 이루지 않는다.

## 토큰이 도착하는 시각과 간격

### 첫 토큰과 토큰 사이

스트리밍의 체감 속도는 두 값으로 나누어 본다. TTFT(time to first token)는 요청을 시작해 첫 토큰을 받을 때까지의 시간이고, ITL(inter-token latency)은 이어지는 두 토큰의 도착 간격이다. 간격이 일정하면 토큰 $N$개의 완료 시각은 다음과 같다.

$$
T_{\mathrm{last}} = \mathrm{TTFT} + (N-1)\,\mathrm{ITL}
$$

앞 절의 TTFT 320 ms에 ITL 20 ms, 토큰 200개를 넣으면 $320+199\times20=4{,}300$ ms다. 응답을 한꺼번에 보내면 4,300 ms 동안 화면이 비어 있고, 스트리밍하면 320 ms부터 읽을 수 있다. 완료 시각은 두 방식이 같다.

연결 비용은 TTFT에 한 번 들어가고 ITL에는 들어가지 않는다. 서버가 요청을 다시 기다리지 않고 토큰을 밀어 보내므로, 편도 지연은 모든 토큰의 도착 시각을 똑같이 뒤로 옮긴다. RTT가 40 ms여도 토큰은 20 ms 간격으로 도착할 수 있다. 앞 토큰을 받은 뒤 다음 토큰을 요청하는 폴링이라면 간격이 RTT 아래로 내려가지 않는다.

대신 토큰마다 붙는 바이트가 많다. `data: 안`과 줄바꿈 두 개로 된 이벤트를 HTTP/1.1과 TLS 1.3으로 따로 보낸다고 하자. 레코드마다 헤더 5 B, 내용 종류 1 B, 인증 태그 16 B가 붙고, 옵션 없는 IPv4와 TCP 헤더가 각각 20 B라고 가정한다.

| 단계 | 더해지는 바이트 | 누적 |
|---|---:|---:|
| 글자 `안`의 UTF-8 | 3 | 3 |
| `data: `와 줄바꿈 두 개 | 8 | 11 |
| chunked의 `b\r\n`과 `\r\n` | 5 | 16 |
| TLS 레코드 | 22 | 38 |
| TCP와 IPv4 헤더 | 40 | 78 |

3 B를 보내려고 78 B를 쓴다. 그래도 초당 50토큰이면 3.9 KB/s라 사용자 한 명의 대역폭으로는 작다. 토큰을 JSON으로 감싸면 더 커진다. 동시 사용자가 많은 서버에서는 바이트보다 작은 패킷과 시스템 호출의 횟수가 먼저 부담이 될 수 있다. 몇 토큰씩 묶으면 횟수는 줄고 묶는 시간만큼 지연 시간이 는다.

### 프록시가 모으면 평균이 좋아 보인다

HTTP는 프록시에게 받은 조각을 즉시 넘기라고 요구하지 않는다. 프록시가 이벤트 3개를 모아 한꺼번에 내보내고, 응답이 끝나면 남은 것을 비운다고 하자. 토큰은 8개이고 서버는 시각 300 ms부터 20 ms마다 하나씩 보낸다.

| 토큰 | 서버 전송(ms) | 바로 전달할 때 도착(ms) | 3개씩 모을 때 도착(ms) |
|---:|---:|---:|---:|
| 1 | 300 | 320 | 360 |
| 2 | 320 | 340 | 360 |
| 3 | 340 | 360 | 360 |
| 4 | 360 | 380 | 420 |
| 5 | 380 | 400 | 420 |
| 6 | 400 | 420 | 420 |
| 7 | 420 | 440 | 460 |
| 8 | 440 | 460 | 460 |

| 지표 | 바로 전달 | 3개씩 모음 |
|---|---:|---:|
| TTFT | 320 ms | 360 ms |
| 평균 ITL | 20 ms | 약 14.3 ms |
| 최대 ITL | 20 ms | 60 ms |
| 마지막 토큰 | 460 ms | 460 ms |

평균 ITL은 오히려 작아졌다. 마지막 시각은 그대로인데 첫 시각이 늦어져 둘 사이가 좁아졌기 때문이다. 평균 ITL만 보면 버퍼링을 개선으로 잘못 읽는다. TTFT와 간격의 최댓값이나 높은 분위수를 함께 봐야 한다.

버퍼가 크면 효과도 커진다. 이벤트 하나가 40 B이고 4 KiB 이상 모여야 내보내는 프록시라면 103번째 이벤트에서 처음 전송이 일어난다. 첫 토큰은 $102\times20=2{,}040$ ms 늦어진다. 짧은 답변은 버퍼를 채우지 못해 생성이 끝난 뒤 한꺼번에 나온다.

토큰이 모일 수 있는 곳은 애플리케이션의 출력 스트림, 압축기, 리버스 프록시, CDN, 클라이언트 라이브러리다. nginx에서는 `proxy_buffering off`로 끄거나, 애플리케이션이 `X-Accel-Buffering: no` 응답 헤더로 해당 응답의 버퍼링을 끄도록 요청할 수 있다. 원인을 찾을 때는 서버가 이벤트를 쓴 시각의 간격과 클라이언트가 받은 간격을 비교하고, 프록시를 한 단계씩 우회하며 간격이 달라지는 지점을 찾는다.

버퍼링과 별개로 유휴 시간 제한도 있다. 긴 프롬프트를 처리하느라 첫 토큰까지 아무 바이트도 흐르지 않으면 프록시가 504를 돌려주거나 연결을 끊을 수 있다. SSE의 주석 줄을 주기적으로 보내면 이벤트를 만들지 않으면서 연결에 바이트를 흘릴 수 있다. 이 주석도 중간에서 버퍼링되면 효과가 없다.

## 왕복 모델과 실제 연결의 차이

HTTP/3이 언제나 먼저 도착하지는 않는다. 네트워크가 UDP를 막으면 TCP로 돌아가야 한다. 클라이언트가 서버의 HTTP/3 지원을 아직 모르면 첫 접속을 TCP로 하고, `Alt-Svc` 같은 안내를 받은 뒤 다음 연결부터 HTTP/3을 쓸 수 있다. 연결을 이미 재사용하고 있다면 줄어들 핸드셰이크도 없다.

핸드셰이크 왕복 수도 조건에 따라 는다. QUIC 서버는 클라이언트의 주소를 확인하기 전까지 받은 바이트의 3배까지만 보낼 수 있어서, 인증서 사슬이 크면 왕복이 추가될 수 있다. 서버가 0-RTT 데이터를 거절하면 클라이언트는 핸드셰이크가 끝난 뒤 요청을 다시 보내야 한다. 앞의 왕복 표는 손실과 이런 예외가 없는 경우의 값이다.

스트리밍에서는 상태 코드 200이 생성의 성공을 뜻하지 않는다. 상태 줄은 첫 토큰과 함께 이미 나갔으므로 중간에 GPU 메모리가 부족해져도 500으로 바꿀 수 없다. 오류를 알리는 이벤트와 정상 종료를 알리는 이벤트를 따로 정의해야 한다. 클라이언트는 종료 이벤트 없이 끝난 응답을 실패로 다뤄야 한다. 상태 코드만 세는 모니터링은 이런 실패를 놓친다.

사용자가 창을 닫아도 서버의 계산이 곧바로 멈추지는 않는다. 서버는 쓰기가 실패하거나 연결 종료를 감지해야 이를 안다. 프록시가 사이에 있으면 상류로 취소가 전달되는지도 확인해야 한다. HTTP/2에서는 `RST_STREAM`으로 스트림 하나만 취소할 수 있지만, HTTP/1.1에서 진행 중인 응답을 그만 받으려면 보통 연결을 닫는다. 취소 신호가 생성 루프까지 이어지지 않으면 읽을 사람이 없는 토큰을 끝까지 만든다.

## HTTP와 TLS가 나오는 다른 글

- [Full-Stack Engineering 1일차](/posts/skala-frontend-day1/): 주소창에 URL을 입력한 뒤 TCP나 QUIC 연결을 세우고 HTTP 요청을 보내는 순서와, HTTPS가 가리는 정보의 범위를 설명한다.
- [Java, SpringBoot, Rest API 구현 3일차](/posts/skala-java-springboot-day3/): `ServerSocket`에서 읽은 바이트를 시작 라인, 헤더, 빈 줄로 나누어 HTTP 메시지를 해석하고, REST에서 URI와 메서드의 역할을 나눈다.
- [쿠버네티스 11장](/posts/skala-kubernetes-ch11-ingress/): ALB에서 TLS를 종료한 뒤 `X-Forwarded-Proto`를 처리해야 하는 이유와, 502·503·504가 났을 때 먼저 확인할 곳을 정리한다.

## 참고문헌

- IETF, *RFC 9110: HTTP Semantics*, 표준 문서. <https://www.rfc-editor.org/rfc/rfc9110>
- IETF, *RFC 9113: HTTP/2*, 표준 문서. <https://www.rfc-editor.org/rfc/rfc9113>
- IETF, *RFC 9114: HTTP/3*, 표준 문서. <https://www.rfc-editor.org/rfc/rfc9114>
- IETF, *RFC 8446: The Transport Layer Security (TLS) Protocol Version 1.3*, 표준 문서. <https://www.rfc-editor.org/rfc/rfc8446>
- WHATWG, *HTML Standard: Server-sent events*, 표준 문서. <https://html.spec.whatwg.org/multipage/server-sent-events.html>
