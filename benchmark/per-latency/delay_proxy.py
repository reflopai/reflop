# SPDX-License-Identifier: Apache-2.0
"""A TCP proxy that adds a fixed round-trip time, for latency experiments without root.

    python delay_proxy.py --listen 7490 --target 7471 --rtt-ms 20

Every byte read from one side is written to the other side rtt/2 later, in each direction, so one request and
its answer take rtt longer, and requests in flight keep flowing (pipelining is kept: a later chunk is never held
behind an earlier one longer than its own delay). Bandwidth is the loopback's; there is no loss, jitter or TCP
slow start over the delayed path, so this models link latency only. `tc netem` would be more faithful but needs
root (or an unprivileged user namespace, which Ubuntu 24.04 does not allow by default).

    python delay_proxy.py --listen 7490 --target 7471 --rtt-ms 5 --mbit 100

`--mbit` also caps each direction's bandwidth (used by ../upload-overlap): a chunk leaves only after the link has
sent the chunks before it, at that rate. The proxy then holds at most `--queue-kib` of unsent bytes per direction
and stops reading beyond that, so a sender feels backpressure as it would from a TCP window, instead of handing
everything to an unbounded queue at once.

    python delay_proxy.py --listen 7490 --target 7471 --rtt-ms 0 --mbit 1000 --bdp-window --control 7491

`--bdp-window` also holds the bytes in flight (rate x one-way delay) on top of `--queue-kib`, as a TCP window
sized to the link would: without it, 4 MiB held over a 50 ms one-way delay caps any link at ~670 Mbit/s.
`--control` listens for lines "<rtt_ms> <mbit>" and changes the link for every open connection, answering "ok"
(used by ../llm-lora, which sweeps one session over several links).
"""

from __future__ import annotations

import argparse
import collections
import socket
import threading
import time


class Link:
    """The link's settings, shared by every pump; --control changes them while connections are open.

    delay: seconds each way; rate: bytes per second (0: the loopback's); queue_bytes: the most unsent bytes held
    per direction (0: no limit); bdp_window: also hold the bytes in flight (rate x delay), as a TCP window sized
    to the link would, so the cap does not limit throughput at a long round trip.
    """

    def __init__(self, rtt_ms: float, mbit: float = 0.0, queue_kib: int = 0, bdp_window: bool = False) -> None:
        self.queue_bytes = queue_kib * 1024
        self.bdp_window = bdp_window
        self.set(rtt_ms, mbit)

    def set(self, rtt_ms: float, mbit: float) -> None:
        self.rtt_ms, self.mbit = rtt_ms, mbit
        self.delay = rtt_ms / 2000.0
        self.rate = mbit * 1e6 / 8

    def held_limit(self) -> int:
        if not self.queue_bytes or not self.rate:
            return 0
        return self.queue_bytes + (int(self.rate * self.delay) if self.bdp_window else 0)


def pump(src: socket.socket, dst: socket.socket, link: Link) -> None:
    q: collections.deque = collections.deque()
    cv = threading.Condition()
    done = [False]
    held = [0]  # bytes queued and not yet sent

    def reader():
        try:
            while True:
                limit = link.held_limit()
                if limit:
                    with cv:
                        while held[0] >= limit:
                            cv.wait()
                # Smaller reads at a capped rate keep the pacing smooth; above 1 Gbit/s larger ones keep up.
                data = src.recv(1 << 18 if not link.rate or link.rate > 125e6 else 1 << 16)
                now = time.monotonic()
                with cv:
                    q.append((now + link.delay, data))
                    held[0] += len(data)
                    cv.notify_all()
                if not data:
                    return
        except OSError:
            with cv:
                q.append((time.monotonic(), b""))
                cv.notify()

    busy_until = [0.0]  # when the capped link finishes the bytes already sent

    def writer():
        try:
            while True:
                with cv:
                    while not q:
                        cv.wait()
                    due = q[0][0]
                # Chunks are queued in arrival order with one fixed delay, so the head is always due first and a
                # later chunk never makes it earlier: sleep without the lock. (After --control shortens the delay,
                # a later chunk waits behind the head, as TCP keeps the order anyway.)
                rest = due - time.monotonic()
                if rest > 0:
                    time.sleep(rest)
                eof = False
                parts = []
                rate = link.rate
                with cv:
                    now = time.monotonic()
                    while q and q[0][0] <= now:
                        data = q.popleft()[1]
                        if not data:
                            eof = True
                            break
                        parts.append(data)
                        if rate:
                            break  # one chunk at a time, each after its own transmission time
                if parts and rate:
                    n = sum(map(len, parts))
                    busy_until[0] = max(busy_until[0], due) + n / rate
                    rest = busy_until[0] - time.monotonic()
                    if rest > 0:
                        time.sleep(rest)
                if parts:
                    dst.sendall(b"".join(parts))
                    with cv:
                        held[0] -= sum(map(len, parts))
                        cv.notify_all()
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


def control_server(port: int, link: Link) -> None:
    """Change the link while connections are open: each line "<rtt_ms> <mbit>" is answered "ok" once set."""
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("127.0.0.1", port))
    ls.listen(8)

    def handle(c: socket.socket) -> None:
        with c, c.makefile("rw") as f:
            for line in f:
                try:
                    rtt_ms, mbit = (float(x) for x in line.split())
                except ValueError:
                    f.write("error: expected <rtt_ms> <mbit>\n")
                    f.flush()
                    continue
                link.set(rtt_ms, mbit)
                f.write("ok\n")
                f.flush()

    while True:
        c, _ = ls.accept()
        threading.Thread(target=handle, args=(c,), daemon=True).start()


def serve(listen: int, target: int, rtt_ms: float, mbit: float = 0.0, queue_kib: int = 0, control: int = 0,
          bdp_window: bool = False) -> None:
    link = Link(rtt_ms, mbit, queue_kib, bdp_window)
    if control:
        threading.Thread(target=control_server, args=(control, link), daemon=True).start()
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
            ts = [*pump(c, u, link), *pump(u, c, link)]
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
    p.add_argument("--mbit", type=float, default=0.0, help="cap each direction at this many Mbit/s (0: no cap)")
    p.add_argument("--queue-kib", type=int, default=4096,
                   help="with --mbit: the most unsent KiB held per direction before the proxy stops reading")
    p.add_argument("--bdp-window", action="store_true",
                   help="hold the bytes in flight (rate x one-way delay) on top of --queue-kib")
    p.add_argument("--control", type=int, default=0,
                   help="listen on this port for lines \"<rtt_ms> <mbit>\" that change the link while it runs")
    a = p.parse_args()
    capped = a.mbit or a.control
    serve(a.listen, a.target, a.rtt_ms, a.mbit, a.queue_kib if capped else 0, a.control, a.bdp_window)


if __name__ == "__main__":
    main()
