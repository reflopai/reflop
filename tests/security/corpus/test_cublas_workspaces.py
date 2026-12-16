# SPDX-License-Identifier: Apache-2.0
"""Clearing cuBLAS workspaces cannot free memory a worker CUDA graph uses
(ADR-161).

Under `reflop run`, `torch._C._cuda_clearCublasWorkspaces()` does nothing,
because the worker's PyTorch keeps no cached cuBLAS workspaces: they are
cached only with TORCH_CUBLAS_WORKSPACE_CACHE=1, which `supervisor.Env`
never sets. With the cache on, the worker's warm-up on its capture stream
would leave a workspace that its CUDA graphs bake in, and a clear would hand
that memory to other tensors while the graphs still write to it. This test
runs the worker's own capture path in a fresh process (the setting is read
once per process) and checks that a clear frees nothing, and, as a control,
that it does free a block with the cache on, so the check can see one.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")


def _active_blocks():
    return {b["address"] for s in torch.cuda.memory_snapshot() for b in s["blocks"] if b["state"] != "inactive"}


def _record_then_clear() -> int:
    """Record an addmm with a 1-D bias (the cuBLASLt path) as a worker CUDA
    graph, clear the cuBLAS workspaces, and return how many live blocks the
    clear freed."""
    from helpers import I, call, graph, make_session, register, tensor_binding, tin
    from reflop_worker import cudagraphs
    from reflop_worker._pb import compute_pb2 as cpb

    cudagraphs.MIN_NODES, cudagraphs.TRIAL, cudagraphs.MARGIN, cudagraphs.BUSY = 1, 2, float("inf"), 0.0
    sess = make_session("cuda")
    sess.executor.graphs = sess.graphs = cudagraphs.GraphCache(sess.executor)
    sess.graphs.busy = sess.writer.busy
    f16 = torch.float16
    g = graph(sess, [(f16, (64,)), (f16, (64, 4096)), (f16, (4096, 64))],
              [("aten.addmm.default", [tin(0), tin(1), tin(2), I(1), I(1)])], [(f16, (64, 64))])
    reg = register(sess, g)
    assert reg.WhichOneof("body") == "graph_registered", reg
    h = reg.graph_registered.graph_hash
    inputs = [torch.randn(64), torch.randn(64, 4096), torch.randn(4096, 64)]
    for _ in range(8):
        ex = cpb.Execute(graph_hash=h)
        for t in inputs:
            ex.bindings.append(tensor_binding(t.to(f16)))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        r = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
        assert r.WhichOneof("body") == "execute_result", r
    assert any(e.graph is not None for e in sess.graphs.e.values()), "the program was not recorded"
    torch.cuda.synchronize()
    before = _active_blocks()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.synchronize()
    return len(before - _active_blocks())


def _run(cache: bool) -> int:
    # The worker's environment (supervisor.Env): CUBLAS_WORKSPACE_CONFIG and
    # no TORCH_CUBLAS_* setting. The control adds the cache.
    env = {k: v for k, v in os.environ.items() if not k.startswith("TORCH_CUBLAS")}
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    if cache:
        env["TORCH_CUBLAS_WORKSPACE_CACHE"] = "1"
    p = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    return int(p.stdout.strip().splitlines()[-1])


def test_a_clear_frees_nothing_in_the_workers_environment():
    assert _run(cache=False) == 0


def test_with_the_cache_on_a_clear_frees_the_capture_streams_workspace():
    assert _run(cache=True) >= 1


if __name__ == "__main__":
    print(_record_then_clear())
