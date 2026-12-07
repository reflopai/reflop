# SPDX-License-Identifier: Apache-2.0
"""A TCP proxy that adds a fixed round-trip time, for latency experiments without root.

    python delay_proxy.py --listen 7490 --target 7471 --rtt-ms 20

Every byte read from one side is written to the other side rtt/2 later, in each direction, so one request and
its answer take rtt longer, and requests in flight keep flowing (pipelining is kept: a later chunk is never held
behind an earlier one longer than its own delay). Bandwidth is the loopback's; there is no loss, jitter or TCP
slow start over the delayed path, so this models link latency only. `tc netem` would be more faithful but needs
root (or an unprivileged user namespace, which Ubuntu 24.04 does not allow by default).
"""

from __future__ import annotations

import argparse
import collections
import socket
import threading
import time


def pump(src: socket.socket, dst: socket.socket, delay: float) -> None:
    q: collections.deque = collections.deque()
    cv = threading.Condition()
    done = [False]

    def reader():
        try:
            while True:
                data = src.recv(1 << 18)
                now = time.monotonic()
                with cv:
                    q.append((now + delay, data))
                    cv.notify()
                if not data:
                    return
        except OSError:
            with cv:
                q.append((time.monotonic(), b""))
                cv.notify()

    def writer():
        try:
            while True:
                with cv:
                    while not q:
                        cv.wait()
                    due = q[0][0]
                # Chunks are queued in arrival order with one fixed delay, so the head is always due first and a
                # later chunk never makes it earlier: sleep without the lock.
                rest = due - time.monotonic()
                if rest > 0:
                    time.sleep(rest)
                eof = False
                parts = []
                with cv:
                    now = time.monotonic()
                    while q and q[0][0] <= now:
                        data = q.popleft()[1]
                        if not data:
                            eof = True
                            break
                        parts.append(data)
                if parts:
                    dst.sendall(b"".join(parts))
                if eof:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    return
        except OSError:
            pass
        finally:
            done[0] = True

    t1 = threading.Thread(target=reader, daemon=True)
    t2 = threading.Thread(target=writer, daemon=True)
    t1.start()
    t2.start()
    return t1, t2


def serve(listen: int, target: int, rtt_ms: float) -> None:
    delay = rtt_ms / 2000.0
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("127.0.0.1", listen))
    ls.listen(64)
    while True:
        c, _ = ls.accept()
        try:
            u = socket.create_connection(("127.0.0.1", target))
        except OSError:
            c.close()
            continue
        for s in (c, u):
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def run(c=c, u=u):
            ts = [*pump(c, u, delay), *pump(u, c, delay)]
            for t in ts:
                t.join()
            for s in (c, u):
                try:
                    s.close()
                except OSError:
                    pass

        threading.Thread(target=run, daemon=True).start()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--listen", type=int, required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--rtt-ms", type=float, required=True)
    a = p.parse_args()
    serve(a.listen, a.target, a.rtt_ms)


if __name__ == "__main__":
    main()
