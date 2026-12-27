---
title: "페이지 캐시와 비동기 I/O"
date: 2026-12-28 05:09:00 +0900
categories:
  - Programming
  - Computer Science
tags: [computer-science, operating-systems, page-cache, async-io, epoll, io-uring]
description: "read와 write가 페이지 캐시를 거치는 과정, fsync의 보장, epoll과 io_uring의 차이, 이벤트 루프와 mmap, 데이터 로더 프리페치를 비용 계산과 예제로 설명한다."
permalink: /posts/cs-io-async/
math: true
---

LLM 서빙은 이미 계산한 KV 캐시를 저장해 두고 다시 읽어 재연산을 피할 수 있다. [Photonic-CXL 메모리 어플라이언스 리뷰](/posts/photonic-cxl-memory-appliance/)는 이 이득을 재연산 시간과 읽기 시간의 비로 나타낸다. A100 한 개로 LLaMA-8B를 돌린 반복 요청 실험에서 호스트 메모리의 속도 향상은 3.3×–27.5×였지만 로컬 디스크는 0.53×–1.72×였다. 디스크에서 읽는 편이 다시 계산하는 것보다 느린 구간이 있다는 뜻이다.

읽기 시간은 저장장치의 속도만으로 정해지지 않는다. 한 번에 요청하는 크기, 페이지 캐시 적중 여부, 여러 대기를 겹치는 방식이 함께 작용한다. 이 글은 `read` 한 번이 거치는 경로에서 출발해 이벤트 루프와 데이터 로더까지 비용을 세어 본다. 페이지와 페이지 폴트는 [가상 메모리와 페이징](/posts/cs-virtual-memory/)에서, 스레드가 잠들고 깨어나는 비용은 [프로세스와 스레드, 컨텍스트 스위치](/posts/cs-process-thread/)에서 다룬 결론을 쓴다.

## 파일 디스크립터와 시스템 호출의 횟수

**파일 디스크립터(file descriptor)**는 프로세스가 연 입출력 대상을 가리키는 음이 아닌 정수다. 커널은 프로세스마다 디스크립터 표를 두고, 표의 각 칸은 열린 파일 객체를 가리킨다. 현재 오프셋과 상태 플래그는 정수가 아니라 이 객체에 들어 있다.

```text
디스크립터 표          열린 파일 객체                 대상
fd 3 ─────────┐
              ├────▶ 오프셋 8192, 플래그       ──▶ weights.bin
fd 4 (dup) ───┘
fd 5 ──────────────▶ 플래그 O_NONBLOCK         ──▶ 소켓
fd 6 ──────────────▶ 관심 목록, 준비 목록      ──▶ epoll 인스턴스
```

`dup`이나 `fork`로 복제한 디스크립터는 같은 객체를 가리키므로 오프셋도 공유한다. 같은 파일을 `open`으로 두 번 열면 객체가 둘이 되어 오프셋이 따로 움직인다. 여러 스레드가 한 파일을 나눠 읽을 때 `read` 대신 `pread`를 쓰는 이유가 여기에 있다. `pread`는 위치를 인자로 받고 공유 오프셋을 바꾸지 않는다.

`read`는 시스템 호출(system call)이다. CPU가 사용자 모드에서 커널 모드로 넘어가고, 커널이 인자를 검사해 작업한 뒤 돌아온다. 같은 스레드로 바로 돌아오면 컨텍스트 스위치는 일어나지 않는다. 데이터가 없어 스레드가 잠들 때 컨텍스트 스위치가 더해진다.

모드 전환은 데이터 양과 무관하게 호출마다 붙는 고정 비용이다. 크기가 $N$바이트인 파일을 $b$바이트씩 읽고, 마지막을 빼면 매번 버퍼가 가득 찬다고 하자. 데이터를 받는 호출이 $\lceil N/b \rceil$번이고, 파일 끝을 뜻하는 0을 받는 호출이 한 번 더 있다.

$$
C(N,b) = \left\lceil \frac{N}{b} \right\rceil + 1
$$

1 GiB 파일을 읽고 호출 하나의 고정 비용을 0.5 µs로 가정하면 다음과 같다. 데이터 복사에 드는 시간은 $b$와 관계없이 $N$에 비례하므로 표에서 뺐다.

| 한 번에 읽는 크기 | 호출 수 | 고정 비용의 합 |
|---:|---:|---:|
| 1 B | 1,073,741,825 | 약 537초 |
| 4 KiB | 262,145 | 약 0.131초 |
| 1 MiB | 1,025 | 약 0.0005초 |

C의 `fread`와 Python의 파일 객체는 사용자 공간에 버퍼를 두고 큰 단위로 `read`를 부른다. 프로그램이 한 바이트씩 꺼내도 시스템 호출은 버퍼가 빌 때만 일어난다. 반대로 버퍼를 계속 키워도 이득은 곧 사라진다. 고정 비용의 합이 이미 복사 시간보다 훨씬 작기 때문이다.

## 페이지 캐시와 write가 끝나는 시점

**페이지 캐시(page cache)**는 커널이 파일 내용을 페이지 단위로 담아 두는 DRAM 영역이다. 파일과 그 안의 페이지 위치로 찾고, 같은 파일을 읽는 모든 프로세스가 공유한다. 버퍼드 읽기는 다음 경로를 지난다.

```text
저장장치 ──DMA──▶ 페이지 캐시 ──CPU 복사──▶ 사용자 버퍼
                 (커널 관리)               (프로세스 소유)
```

페이지가 캐시에 있으면 오른쪽 복사만 하고 돌아온다. 없으면 커널이 장치에 요청을 보내고, 호출한 스레드는 데이터가 올 때까지 잠든다. 적중률을 $h$라 하면 페이지 하나를 읽는 평균 시간은 다음과 같다.

$$
t_{\text{avg}} = h\,t_{\text{hit}} + (1-h)\,t_{\text{miss}}
$$

적중에 1 µs, 미스에 100 µs가 든다고 가정하자. 적중률이 99%이면 평균은 $0.99 + 1 = 1.99$ µs이고, 90%이면 $0.9 + 10 = 10.9$ µs다. 적중률이 9%포인트 떨어졌는데 평균은 5배 넘게 늘었다. 평균을 지배하는 것은 드문 미스다.

### 반환은 저장을 뜻하지 않는다

`write`는 방향만 반대다. 사용자 버퍼를 페이지 캐시로 복사하고, 그 페이지를 아직 장치에 반영되지 않은 더티(dirty) 페이지로 표시한 뒤 돌아온다. 장치에 쓰는 일은 커널이 나중에 한다. 여러 번의 작은 쓰기를 합칠 수 있고 호출자는 장치를 기다리지 않아도 된다. 대신 반환 시점에 데이터가 장치에 있다는 보장이 없다.

| 끝난 호출 | 데이터가 있는 곳 | 프로세스가 강제 종료되면 | 전원이 끊기면 |
|---|---|---|---|
| `fwrite` | 사용자 버퍼일 수 있음 | 잃을 수 있음 | 잃을 수 있음 |
| `write` | 페이지 캐시 | 남음 | 잃을 수 있음 |
| `fsync` 성공 | 저장장치 | 남음 | 남음 |

`fsync`는 그 파일의 더티 데이터와 메타데이터를 장치로 보내고, 장치가 전송 완료를 알릴 때까지 호출자를 멈춘다. 표의 마지막 칸은 장치가 자신의 휘발성 캐시까지 비우라는 요청을 정직하게 지킨다는 전제에서 성립한다.

`fsync`가 보장하는 범위는 그 파일이다. 파일을 담은 디렉터리의 항목까지 기록됐다는 보장은 없어서, 새로 만든 파일의 이름을 남기려면 디렉터리에도 `fsync`를 불러야 한다. 체크포인트를 안전하게 교체하는 순서도 여기서 나온다.

```text
1. write(ckpt.tmp)          새 내용은 페이지 캐시에 있다. ckpt는 이전 버전이다
2. fsync(ckpt.tmp)          새 내용이 저장장치에 있다. ckpt는 이전 버전이다
3. rename(ckpt.tmp, ckpt)   다른 프로세스에 ckpt가 새 버전으로 보인다
4. fsync(디렉터리)          이름이 바뀐 사실도 저장장치에 있다
```

2번을 빼면 이름은 새 파일을 가리키는데 내용은 기록되지 않은 상태가 파일시스템에 따라 생길 수 있다. 원래 파일을 바로 덮어쓰면 더 나쁘다. 쓰는 도중에 멈췄을 때 이전 버전도 새 버전도 온전하지 않다.

`fsync`는 장치를 기다리므로 비싸다. 레코드 $n$개를 $B$개씩 묶어 기록하면 호출은 $\lceil n/B \rceil$번이다. 한 번에 1 ms가 든다고 가정하면 레코드 1,000개를 하나씩 기록할 때 1초, 100개씩 묶을 때 10 ms다. 대신 묶음의 첫 레코드는 마지막 레코드가 모일 때까지 저장 완료를 알리지 못한다. 데이터베이스가 로그를 묶어 기록할 때 마주치는 지연 시간(latency)과 처리량(throughput)의 교환이며, 로그가 왜 필요한지는 [트랜잭션 격리 수준과 MVCC](/posts/cs-transaction-mvcc/)와 이어진다.

## 요청 크기와 접근 순서, 그리고 mmap

캐시에 없는 데이터를 요청 하나씩 차례로 읽는다고 하자. 요청마다 붙는 지연 시간을 $L$, 대역폭(bandwidth)을 $R$, 요청 크기를 $s$라 하면 전체 $N$바이트에 드는 시간은 다음과 같다.

$$
T = \frac{N}{s}\left(L + \frac{s}{R}\right) = \frac{N}{s}L + \frac{N}{R}
$$

둘째 항은 요청을 어떻게 나누든 같다. 차이는 첫째 항에서 생긴다. $L = 100$ µs, $R = 5$ GB/s로 가정하고 1 GiB를 읽으면 둘째 항은 약 0.215초다.

| 방식 | 대기 시간의 합 | 전체 시간 |
|---|---:|---:|
| 4 KiB 요청을 하나씩 | 26.21초 | 약 26.43초 |
| 1 MiB 요청을 하나씩 | 0.102초 | 약 0.317초 |
| 4 KiB 요청 32개를 겹쳐서 | 0.819초 | 약 1.034초 |

첫 줄과 둘째 줄은 약 83배 차이다. 셋째 줄은 32개를 함께 보내 100 µs의 대기를 공유하고 데이터 전송은 차례로 한다고 둔 값이다. 작은 임의 읽기가 느린 주된 이유가 요청마다의 대기라면, 요청을 키우거나 대기를 겹치는 두 방법이 모두 통한다. 겹치는 방법이 뒤에서 볼 비동기 I/O의 역할이다.

순차 접근은 커널의 도움도 받는다. Linux는 버퍼드 읽기에서 순차 패턴을 감지하면 뒤쪽 페이지를 미리 읽어 온다(readahead). 그래서 프로그램이 4 KiB씩 읽어도 장치에는 더 큰 요청이 갈 수 있다. 임의 접근에서는 다음 위치를 예측할 수 없어 이 효과가 사라진다. 회전 디스크에서는 헤드 이동까지 더해져 차이가 더 커진다.

### 체크포인트의 일부만 매핑하기

`mmap`은 파일을 주소 공간에 연결한다. 호출 자체는 데이터를 읽지 않고, 처음 접근한 페이지에서 페이지 폴트가 일어날 때 페이지 캐시의 페이지를 연결한다. 캐시에 없으면 그때 장치에서 읽는다. `read`와 달리 페이지 캐시에서 사용자 버퍼로 옮기는 복사가 없고, 여러 프로세스가 같은 가중치 파일을 읽기 전용으로 매핑하면 물리 페이지를 공유한다.

오프셋 $o$에서 $\ell$바이트를 읽을 때 걸치는 페이지 수는 첫 바이트와 마지막 바이트의 페이지 번호로 센다. 페이지 크기는 $p$다.

$$
P = \left\lfloor \frac{o+\ell-1}{p} \right\rfloor
- \left\lfloor \frac{o}{p} \right\rfloor + 1
$$

512바이트 헤더 뒤에 64 KiB 텐서가 이어지는 파일에서 37번 텐서를 읽는다고 하자. $o = 512 + 37 \times 2^{16}$이고 $p = 4096$이면 $P = 17$이다. 64 KiB는 4 KiB 페이지 16개지만 시작 위치가 페이지 경계와 어긋나 하나를 더 걸친다. 실제로 메모리에 올라오는 양은 미리 읽기 때문에 이보다 많을 수 있다.

다음 Java 프로그램은 이 구조의 작은 체크포인트를 만들고, 헤더와 텐서 하나만 매핑한다.

```java
import static java.nio.ByteOrder.LITTLE_ENDIAN;
import static java.nio.channels.FileChannel.MapMode.READ_ONLY;
import static java.nio.file.StandardOpenOption.*;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;

class Main {
    static final int TENSORS = 64;
    static final int TENSOR_BYTES = 1 << 16;
    static final int HEADER_BYTES = TENSORS * Long.BYTES;
    static final int FILE_BYTES = HEADER_BYTES + TENSORS * TENSOR_BYTES;
    static final int PAGE = 4096;

    static void save(Path path) throws IOException {
        ByteBuffer buf = ByteBuffer.allocate(FILE_BYTES).order(LITTLE_ENDIAN);
        for (int t = 0; t < TENSORS; t++) {
            buf.putLong(HEADER_BYTES + (long) t * TENSOR_BYTES);
        }
        for (int t = 0; t < TENSORS; t++) {
            for (int i = 0; i < TENSOR_BYTES / Float.BYTES; i++) {
                buf.putFloat(t);
            }
        }
        buf.flip();
        try (FileChannel ch = FileChannel.open(path, CREATE, TRUNCATE_EXISTING, WRITE)) {
            while (buf.hasRemaining()) {
                ch.write(buf);
            }
            ch.force(true); // 데이터와 메타데이터를 저장장치로 보낸다
        }
    }

    public static void main(String[] args) throws IOException {
        Path path = Path.of("mini-checkpoint.bin");
        int target = 37;
        try {
            save(path);
            try (FileChannel ch = FileChannel.open(path, READ)) {
                ByteBuffer header = ch.map(READ_ONLY, 0, HEADER_BYTES).order(LITTLE_ENDIAN);
                long offset = header.getLong(target * Long.BYTES);
                FloatBuffer w = ch.map(READ_ONLY, offset, TENSOR_BYTES)
                        .order(LITTLE_ENDIAN).asFloatBuffer();
                boolean same = true;
                for (int i = 0; i < w.capacity(); i++) {
                    same &= w.get(i) == target;
                }
                long pages = (offset + TENSOR_BYTES - 1) / PAGE - offset / PAGE + 1;
                System.out.println("파일 크기(바이트): " + ch.size());
                System.out.println("매핑한 크기(바이트): " + (HEADER_BYTES + TENSOR_BYTES));
                System.out.println("텐서 시작 오프셋: " + offset);
                System.out.println("텐서가 걸친 4 KiB 페이지: " + pages);
                System.out.println("모든 원소가 저장한 값과 같음: " + same);
            }
        } finally {
            Files.deleteIfExists(path);
        }
    }
}
```

```text
파일 크기(바이트): 4194816
매핑한 크기(바이트): 66048
텐서 시작 오프셋: 2425344
텐서가 걸친 4 KiB 페이지: 17
모든 원소가 저장한 값과 같음: true
```

읽는 쪽은 나머지 63개 텐서의 매핑을 요청하지 않았다. 매핑은 페이지 단위로 이루어지므로, 같은 페이지에 걸친 이웃 텐서의 일부만 주소 공간에 함께 들어온다. Linux의 `mmap`은 오프셋이 페이지 크기의 배수여야 하지만 `FileChannel.map`은 안에서 경계를 맞추고 요청한 위치부터 보이는 버퍼를 돌려준다. 여기서 쓴 `map`은 한 번에 `Integer.MAX_VALUE`바이트까지만 매핑하므로 더 큰 텐서는 구간을 나눠야 한다.

`mmap`이 `read`보다 늘 빠른 것은 아니다. 복사를 없애는 대신 페이지 폴트와 페이지 테이블 갱신 비용이 든다. 오류를 받는 방식도 다르다. `read`는 실패를 반환값으로 알리지만, 매핑한 페이지를 장치에서 읽지 못하거나 다른 프로세스가 파일을 줄여 놓으면 접근 명령에서 `SIGBUS` 신호가 발생한다.

## 블로킹과 동기는 서로 다른 질문이다

두 용어는 자주 섞이지만 묻는 것이 다르다. 블로킹(blocking) 여부는 데이터가 준비되지 않았을 때 호출이 스레드를 재우는지를 묻는다. 동기(synchronous) 여부는 데이터를 옮기는 일이 호출 안에서 끝나는지, 아니면 호출과 별개로 진행되고 완료를 따로 통보받는지를 묻는다.

| 방식 | 준비되지 않았을 때 | 사용자 버퍼를 채우는 시점 | 결과를 아는 방법 |
|---|---|---|---|
| 블로킹 `read` | 잠든다 | 호출 안 | 반환값 |
| 논블로킹 `read` | 바로 `EAGAIN` | 준비된 뒤 다시 부른 호출 안 | 반환값 |
| epoll과 논블로킹 `read` | 여러 대상을 한곳에서 기다림 | 알림 뒤에 부른 호출 안 | 준비 알림, 이어서 반환값 |
| io_uring 읽기 | 제출하고 다른 일을 할 수 있음 | 커널이 요청을 처리할 때 | 완료 항목 |

위의 세 방식은 모두 동기 I/O다. 논블로킹 `read`도 데이터가 있으면 호출한 스레드가 직접 복사를 마치고 돌아온다. 마지막 방식만 데이터 이동이 호출과 분리된다. Python의 `async`/`await`는 이 분류와 다른 층의 이름이다. 코루틴이 멈춰도 스레드는 다른 일을 한다는 뜻이고, Linux의 CPython asyncio는 기본적으로 표의 셋째 방식 위에서 소켓을 다룬다.

일반 파일은 예외다. Linux에서 `O_NONBLOCK`은 일반 파일에 효과가 없고, `epoll_ctl`은 일반 파일을 등록하려 하면 `EPERM`으로 거절한다. 파일은 언제나 읽을 준비가 된 것으로 취급되지만, 캐시에 없는 페이지를 만난 `read`는 장치를 기다리며 잠든다. 따라서 이벤트 루프에서 디스크 파일을 읽으려면 다른 스레드에 맡기거나 io_uring처럼 완료를 통보하는 인터페이스를 써야 한다.

## 준비를 알리는 epoll, 완료를 알리는 io_uring

연결 10,000개를 한 스레드로 다루려면 어느 것이 준비됐는지 알아야 한다. `poll`은 부를 때마다 디스크립터 전체를 넘기고 커널이 전부 검사한다. epoll은 관심 목록(interest list)을 커널에 한 번 등록해 두고, 준비된 것만 준비 목록(ready list)에서 받는다.

매번 10개가 준비되고 1,000번 기다린다고 하자. 주고받는 항목의 수만 세면 `poll`은 $10{,}000 \times 1{,}000 = 10{,}000{,}000$개를 넘겨 검사받는다. epoll은 등록 10,000번과 돌려받는 항목 $10 \times 1{,}000$개를 합쳐 20,000개다. 항목 하나의 비용은 서로 다르고, epoll에는 데이터가 도착할 때 준비 목록에 넣는 일도 따로 들기 때문에 이 개수의 비가 그대로 속도의 비는 아니다. 준비된 비율이 높거나 `epoll_ctl`로 등록을 자주 바꾸면 차이는 줄어든다.

### 레벨 트리거와 에지 트리거

레벨 트리거(level-triggered)는 읽을 데이터가 남아 있는 동안 `epoll_wait`를 부를 때마다 알린다. 에지 트리거(edge-triggered)는 새 데이터 도착 같은 변화가 있을 때 알린다. 파이프에 10바이트가 한 번 도착했고 4바이트 버퍼로 읽는다고 하자.

| `epoll_wait` 회차 | 레벨, 한 번 읽기 | 에지, 한 번 읽기 | 에지, `EAGAIN`까지 읽기 |
|---:|---|---|---|
| 1 | 알림, 4 읽음, 6 남음 | 알림, 4 읽음, 6 남음 | 알림, 4·4·2 읽음, 0 남음 |
| 2 | 알림, 4 읽음, 2 남음 | 알림 없음, 6 남음 | 알림 없음, 0 남음 |
| 3 | 알림, 2 읽음, 0 남음 | 알림 없음, 6 남음 | 알림 없음, 0 남음 |
| 4 | 알림 없음, 0 남음 | 알림 없음, 6 남음 | 알림 없음, 0 남음 |
| `read` 호출 수 | 3 | 1 | 4 |

가운데 열의 6바이트는 새 데이터가 올 때까지 방치된다. 상대가 응답을 기다리느라 더 보내지 않으면 양쪽이 함께 멈춘다. 그래서 에지 트리거는 논블로킹 디스크립터와 함께 쓰고, `EAGAIN`이 나올 때까지 읽은 뒤 다시 기다린다. 블로킹 디스크립터로 끝까지 읽으려 하면 마지막 `read`에서 스레드가 잠든다.

다음 C 프로그램은 파이프 네 개 중 두 개에만 10바이트를 쓰고 세 방식을 비교한다.

```c
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/epoll.h>
#include <unistd.h>

enum { PIPES = 4, WRITTEN = 2, MSG = 10, BUF = 4, ROUNDS = 4 };

static _Noreturn void die(const char *what)
{
    perror(what);
    exit(EXIT_FAILURE);
}

static void run(const char *name, uint32_t trigger, int drain)
{
    int fds[PIPES][2];
    int reads = 0;
    ssize_t total = 0;
    int ep = epoll_create1(EPOLL_CLOEXEC);
    if (ep == -1) die("epoll_create1");
    for (int i = 0; i < PIPES; i++) {
        if (pipe2(fds[i], O_NONBLOCK | O_CLOEXEC) == -1) die("pipe2");
        struct epoll_event ev = {.events = EPOLLIN | trigger, .data.fd = fds[i][0]};
        if (epoll_ctl(ep, EPOLL_CTL_ADD, fds[i][0], &ev) == -1) die("epoll_ctl");
    }
    for (int i = 0; i < WRITTEN; i++) {
        if (write(fds[i][1], "0123456789", MSG) != MSG) die("write");
    }

    printf("%s: 회차별 준비된 파이프", name);
    for (int round = 0; round < ROUNDS; round++) {
        struct epoll_event ready[PIPES];
        int n = epoll_wait(ep, ready, PIPES, 0);
        if (n == -1) die("epoll_wait");
        printf(" %d", n);
        for (int k = 0; k < n; k++) {
            char buf[BUF];
            ssize_t got;
            do {
                got = read(ready[k].data.fd, buf, sizeof buf);
                reads++;
                if (got == -1 && errno != EAGAIN) die("read");
                if (got > 0) total += got;
            } while (drain && got > 0);
        }
    }
    printf("\n  read %d번, 읽은 바이트 %zd, 남은 바이트 %zd\n",
           reads, total, WRITTEN * MSG - total);

    for (int i = 0; i < PIPES; i++) {
        if (close(fds[i][0]) == -1 || close(fds[i][1]) == -1) die("close");
    }
    if (close(ep) == -1) die("close");
}

int main(void)
{
    run("레벨, 한 번 읽기", 0, 0);
    run("에지, 한 번 읽기", EPOLLET, 0);
    run("에지, EAGAIN까지", EPOLLET, 1);
    return 0;
}
```

```text
레벨, 한 번 읽기: 회차별 준비된 파이프 2 2 2 0
  read 6번, 읽은 바이트 20, 남은 바이트 0
에지, 한 번 읽기: 회차별 준비된 파이프 2 0 0 0
  read 2번, 읽은 바이트 8, 남은 바이트 12
에지, EAGAIN까지: 회차별 준비된 파이프 2 0 0 0
  read 8번, 읽은 바이트 20, 남은 바이트 0
```

데이터를 쓰지 않은 두 파이프에는 어느 방식에서도 `read`를 부르지 않는다. 데이터가 있는 두 파이프는 각각 표의 한 열을 그대로 따른다. 에지 트리거로 끝까지 읽는 방식은 알림 횟수를 줄이는 대신 `EAGAIN`을 확인하는 호출이 파이프마다 하나 더 든다.

### 요청을 큐에 넣고 완료를 꺼낸다

epoll은 읽을 수 있다는 사실만 알리고, 데이터를 옮기려면 `read`를 또 불러야 한다. io_uring은 읽기 요청 자체를 커널에 맡긴다. 사용자 공간과 커널이 링 버퍼 두 개를 공유한다.

```text
사용자 공간                                커널
요청 3개를 쓴다  ──▶ 제출 큐 [A][B][C] ──▶ 요청을 가져가 처리한다
결과를 꺼낸다    ◀── 완료 큐 [B][C][A] ◀── 끝난 순서대로 결과를 쓴다
```

`io_uring_enter` 한 번으로 요청 여러 개를 제출할 수 있어 시스템 호출의 고정 비용을 나눠 낸다. 완료 순서는 제출 순서와 다를 수 있으므로, 요청에 넣은 `user_data` 값이 완료 항목에 그대로 돌아오는 것을 이용해 짝을 맞춘다. 버퍼의 소유권도 달라진다. 논블로킹 `read`는 돌아온 순간 버퍼를 다시 써도 되지만, io_uring에 넘긴 읽기 버퍼는 완료를 확인할 때까지 해제하거나 다른 용도로 쓰면 안 된다.

일반 파일도 같은 방식으로 다룰 수 있다는 점이 epoll과의 실질적인 차이다. 앞 절의 표에서 4 KiB 요청 32개를 겹친 줄이 이런 인터페이스로 얻는 효과다. 다만 Linux 전용이고, 보안 정책으로 막아 둔 컨테이너 환경도 있어 대체 경로가 필요할 수 있다.

## 이벤트 루프는 한 번에 콜백 하나를 실행한다

이벤트 루프는 준비 알림을 콜백 실행으로 바꾸는 반복문이다. CPython asyncio의 한 바퀴를 줄이면 다음과 같다.

```text
반복:
  대기 한도 = 실행할 콜백이 있으면 0, 없으면 가장 이른 타이머까지 남은 시간
  준비된 디스크립터를 대기 한도까지 기다린다
  준비된 디스크립터의 콜백을 실행 목록에 넣는다
  기한이 지난 타이머의 콜백을 실행 목록에 넣는다
  실행 목록에 있던 콜백을 하나씩 끝까지 실행한다
```

마지막 줄이 핵심이다. 루프는 실행 중인 콜백을 중간에 빼앗지 않는다. 코루틴이 아직 끝나지 않은 일을 `await`해서 스스로 멈춰야 다음 콜백이 돈다. 한 콜백이 오래 걸리면 준비된 소켓도, 기한이 지난 타이머도 그동안 처리되지 않는다.

작업 A, B, C가 각각 0.4초, 0.3초, 0.2초를 기다리고, 이들과 무관한 알림이 0.1초 뒤로 예약돼 있다고 하자. 코드 실행 시간은 무시한다.

| 사건 | `await`로 기다릴 때 | 루프 스레드를 재울 때 |
|---|---:|---:|
| A 끝 | 0.4초 | 0.4초 |
| B 끝 | 0.3초 | 0.7초 |
| C 끝 | 0.2초 | 0.9초 |
| 알림 | 0.1초 | 0.9초 |

왼쪽에서는 네 대기가 겹쳐 가장 긴 0.4초에 모두 끝난다. 오른쪽에서는 대기가 이어져 0.9초가 걸리고, 알림은 예정보다 0.8초 늦는다. 다음 코드는 두 경우와, 블로킹 호출을 다른 스레드로 넘긴 경우의 순서를 비교한다.

```python
import asyncio
import time

DELAYS = {"A": 0.4, "B": 0.3, "C": 0.2}


async def alarm(log):
    await asyncio.sleep(0.1)
    log.append("알림")


async def job(name, delay, mode, log, state):
    log.append(f"{name}시작")
    state["now"] += 1
    state["max"] = max(state["max"], state["now"])
    if mode == "await":
        await asyncio.sleep(delay)  # 루프에 제어를 돌려준다
    elif mode == "block":
        time.sleep(delay)  # 루프가 도는 스레드를 재운다
    else:
        await asyncio.to_thread(time.sleep, delay)  # 다른 스레드를 재운다
    state["now"] -= 1
    log.append(f"{name}끝")


async def run(mode):
    log, state = [], {"now": 0, "max": 0}
    jobs = [job(n, d, mode, log, state) for n, d in DELAYS.items()]
    await asyncio.gather(alarm(log), *jobs)
    return log, state["max"]


for mode in ("await", "block", "thread"):
    log, peak = asyncio.run(run(mode))
    print(f"{mode:6s} 순서: {' '.join(log)}")
    print(f"{mode:6s} 동시에 진행한 작업의 최대 수: {peak}")
```

```text
await  순서: A시작 B시작 C시작 알림 C끝 B끝 A끝
await  동시에 진행한 작업의 최대 수: 3
block  순서: A시작 A끝 B시작 B끝 C시작 C끝 알림
block  동시에 진행한 작업의 최대 수: 1
thread 순서: A시작 B시작 C시작 알림 C끝 B끝 A끝
thread 동시에 진행한 작업의 최대 수: 3
```

`block`에서는 `async def`로 선언했는데도 작업이 겹치지 않는다. 함수 안에 제어를 돌려주는 지점이 없기 때문이다. 알림은 세 작업보다 먼저 기한이 됐지만 루프가 다시 돌 때까지 밀린다. `thread`에서는 블로킹 호출이 작업자 스레드를 재우므로 루프는 계속 돈다.

넘기는 일이 계산이라면 사정이 다르다. GIL이 있는 CPython에서 순수 Python 계산을 스레드로 옮기면 루프가 실행될 기회는 생기지만 계산의 처리량은 늘지 않는다. 이런 계산은 프로세스로 나누거나 GIL을 놓는 확장 함수에 맡긴다. 토큰을 여러 사용자에게 스트리밍하는 서버에서 무거운 전처리 하나를 루프에서 직접 실행하면, 그 요청만이 아니라 같은 루프의 모든 스트림이 멈춘다. 긴 작업 하나가 뒤의 짧은 작업을 막는 현상은 [스케줄링과 대기열](/posts/cs-scheduling/)의 문제와 같다.

## 프리페치는 데이터 준비를 GPU 계산과 겹친다

학습 루프는 배치를 준비하고 GPU에서 계산하는 일을 반복한다. 준비에 $d$, 계산에 $g$가 들 때 둘을 번갈아 하면 단계마다 $d+g$가 든다. 프리페치(prefetch)는 GPU가 계산하는 동안 다음 배치를 미리 준비해 둘을 겹친다.

$d = 3$, $g = 2$이고 배치가 4개라고 하자. 단위는 임의이고 준비된 배치를 담을 버퍼는 충분하다. 프리페치가 없으면 $4 \times 5 = 20$이 걸린다. 프리페치를 하는 작업자가 하나일 때와 둘일 때는 다음과 같다.

| 배치 | 작업자 1개: 준비 완료 | 작업자 1개: GPU | 작업자 2개: 준비 완료 | 작업자 2개: GPU |
|---:|---:|---:|---:|---:|
| 0 | 3 | 3–5 | 3 | 3–5 |
| 1 | 6 | 6–8 | 3 | 5–7 |
| 2 | 9 | 9–11 | 6 | 7–9 |
| 3 | 12 | 12–14 | 6 | 9–11 |

GPU 구간의 시작은 배치의 준비 완료와 이전 계산의 종료 중 늦은 쪽이다. 작업자가 하나면 GPU가 매번 1씩 배치를 기다려 14에 끝난다. 둘이면 처음 3만 기다리고 11에 끝난다. 배치 수를 $n$이라 하면 작업자가 하나일 때 전체 시간은 다음과 같다.

$$
T_1 = d + (n-1)\max(d, g) + g
$$

작업자가 $W$개이고 서로 방해하지 않으면, 배치가 많을 때 한 단계의 평균 시간은 $\max(d/W,\, g)$에 가까워진다. 여기서 두 가지가 나온다. $d/W$가 $g$보다 작아진 뒤에는 작업자를 늘려도 빨라지지 않는다. 반대로 $d/W$가 $g$보다 크면 버퍼를 깊게 잡아도 평균 속도는 그대로다. 버퍼는 준비 시간이 들쭉날쭉할 때 일시적인 지연을 흡수할 뿐 부족한 처리량을 만들지 못한다.

버퍼는 메모리도 쓴다. $256 \times 3 \times 224 \times 224$ 크기의 float32 배치는 147 MiB다. 작업자 8개가 두 배치씩 쥐고 있으면 2,352 MiB, 약 2.30 GiB가 호스트 메모리에 머문다.

작업자들이 서로 방해하지 않는다는 가정은 저장장치에서 깨지기 쉽다. 모두 같은 장치를 읽으면 대역폭이 포화된 뒤 $d$ 자체가 늘어난다. 표본을 완전히 섞어 작은 파일을 임의로 읽으면 커널의 미리 읽기도 통하지 않는다. 여러 표본을 큰 샤드 파일로 묶어 샤드 순서를 섞고, 샤드 안은 순차로 읽은 뒤 메모리의 버퍼에서 다시 섞는 방식은 접근 순서의 무작위성을 일부 내주고 요청 크기를 얻는다.

## 벤치마크와 장애에서 드러나는 차이

**파일 쓰기 시간을 쟀는데 장치 사양보다 빠르다.** `write`까지만 재면 페이지 캐시로 복사하는 시간을 잰 것이다. 저장까지의 시간은 `fsync`가 돌아올 때까지 재야 한다. 반대 방향의 차이도 있다. 교과서 모델에서 `write`는 바로 돌아오지만, Linux는 더티 페이지가 너무 많이 쌓이면 쓰는 쪽을 늦춘다. 큰 체크포인트를 쓸 때 초반만 빠르고 뒤가 느려지는 이유 중 하나다.

**같은 파일을 두 번 읽으니 두 번째가 훨씬 빠르다.** 첫 읽기가 페이지 캐시를 채웠기 때문이다. 데이터셋이 메모리에 들어가면 첫 에폭과 다음 에폭의 데이터 로딩 시간이 다르다. 장치 성능을 비교하려면 캐시를 비운 상태에서 재거나, 메모리보다 큰 데이터를 읽거나, `O_DIRECT`로 페이지 캐시의 영향을 줄인다. Linux의 `O_DIRECT`는 캐시의 영향을 최소화하려는 플래그이지 완전한 우회를 보장하지 않는다. 버퍼 주소와 파일 오프셋, 요청 길이에 정렬 제약이 있을 수 있고, 제약의 내용은 파일시스템과 커널 버전마다 다르다. 정렬이 어긋난 요청은 `EINVAL`로 실패하기도 하고 버퍼드 I/O로 처리되기도 한다.

**mmap으로 여니 체크포인트 로딩이 순식간에 끝난다.** 읽기가 끝난 것이 아니라 뒤로 미뤄졌다. 비용은 첫 접근, 흔히 가중치를 GPU로 옮기는 시점이나 첫 요청에서 나타난다. 이벤트 루프 스레드가 캐시에 없는 매핑 페이지를 건드리면 평범한 메모리 접근처럼 보이는 코드에서 루프 전체가 멈춘다. `await`를 붙일 자리도 없다.

**fsync가 실패해서 다시 불렀더니 성공했다.** 두 번째 성공은 앞서 실패한 데이터가 기록됐다는 뜻이 아니다. Linux에서는 쓰기에 실패한 페이지가 더 이상 더티로 남지 않을 수 있어, 다음 `fsync`가 다시 쓸 것을 찾지 못한다. 실패한 뒤에는 원본에서 데이터를 새로 써야 한다.

**epoll이 준비됐다고 했으니 read는 멈추지 않는다.** 알림과 `read` 사이에 다른 스레드가 데이터를 가져갈 수 있다. 준비 알림은 읽어 볼 만하다는 신호로 다루고 디스크립터는 논블로킹으로 둔다. 쓰기 쪽에도 함정이 있다. 레벨 트리거에서 보낼 데이터가 없는데 `EPOLLOUT`을 계속 등록해 두면, 송신 버퍼에 빈자리가 있는 동안 `epoll_wait`가 매번 바로 돌아와 CPU를 태운다.

## 벡터 DB와 KV 캐시, 비동기 서버에서 만나는 자리

- [벡터 데이터베이스의 확장 역설 리뷰](/posts/vector-database-scaling-paradox/): Lustre에서 세그먼트 변경 적용이 느려지자 Qdrant의 제한된 갱신 큐가 제때 비워지지 않았고, 자리 확보 지연이 1445ms까지 늘어 삽입 요청의 앞부분으로 전파됐다. Qdrant와 Weaviate는 내부에서 쓰는 `mmap`을 DAOS가 지원하지 않아 해당 실험에서 빠졌다.
- [Photonic-CXL 메모리 어플라이언스 리뷰](/posts/photonic-cxl-memory-appliance/): KV 캐시를 디스크에서 읽을 때 고정 오버헤드와 낮은 대역폭을 감당할 만큼 절약되는 연산이 크지 않으면 재연산보다 느려진다. A100의 LLaMA-8B에서는 50K토큰을 넘어야 디스크 검색이 이득이었다.
- [SKALA 데이터 분석 Python 1일차](/posts/skala-python-day1/): `asyncio.gather`로 여러 API 응답을 함께 기다리는 비동기 수집을 실습한다. 이 글의 표에서 `await` 열에 해당한다.
- [SKALA SpringBoot 4일차](/posts/skala-java-springboot-day4/): `@Async`는 오래 걸리는 작업을 별도 스레드 풀로 넘겨 요청 스레드를 풀어 준다. 작업 자체는 빨라지지 않으며, 블로킹 호출을 다른 스레드에 맡기는 `to_thread`와 같은 구조다.

## 참고문헌

- Remzi H. Arpaci-Dusseau, Andrea C. Arpaci-Dusseau, *Operating Systems: Three Easy Pieces*, 교재. <https://pages.cs.wisc.edu/~remzi/OSTEP/>
- Linux man-pages, *epoll(7)*, 매뉴얼. <https://man7.org/linux/man-pages/man7/epoll.7.html>
- Linux man-pages, *io_uring(7)*, 매뉴얼. <https://man7.org/linux/man-pages/man7/io_uring.7.html>
- Linux man-pages, *fsync(2)*, 매뉴얼. <https://man7.org/linux/man-pages/man2/fsync.2.html>
