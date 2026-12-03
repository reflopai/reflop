# SPDX-License-Identifier: Apache-2.0
"""The fused optimizer natives with grads and params that are not
contiguous (ADR-079).

torch._fused_{adam,adamw,sgd,adagrad}_ assume contiguous tensors. An
expanded, transposed or sliced grad, or a param whose clone kept its
strides, gave wrong results. With grad_scale the kernels also unscaled the
bound grads in place (ADR-058). Now every list the kernels get is
contiguous, and grads are copied when grad_scale is set.
"""

from __future__ import annotations

import pytest
import torch
from helpers import INTS, NONE, B, F, I, decode, graph, make_session, register, tin, tnode
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from test_corpus import ok_after

F32 = torch.float32
SHAPE = (8, 8)
HG = b"\x07" * 16


@pytest.fixture(params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def _r(*shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _dense(p):
    return [p, _r(*SHAPE, seed=2)], [], tin(0), tin(1), p, None


# name: (param, grad source) -> (inputs, view nodes, param arg, grad arg, dense param, dense grad)
def _expanded_grad(p):
    g = _r(1, seed=2)
    return [p, g], [("aten.expand.default", [tin(1), INTS(*SHAPE), B(False)])], tin(0), tnode(0), p, g.expand(SHAPE)


def _transposed_grad(p):
    g = _r(*SHAPE, seed=2)
    return [p, g], [("aten.t.default", [tin(1)])], tin(0), tnode(0), p, g.t()


def _strided_grad(p):
    g = _r(8, 16, seed=2)
    return ([p, g], [("aten.slice.Tensor", [tin(1), I(1), I(0), I(16), I(2)])], tin(0), tnode(0), p,
            g[:, ::2])


def _transposed_param(p):
    g = _r(*SHAPE, seed=2)
    return [p, g], [("aten.t.default", [tin(0)])], tnode(0), tin(1), p.t(), g


LAYOUTS = {"dense": _dense, "expanded grad": _expanded_grad, "transposed grad": _transposed_grad,
           "strided grad": _strided_grad, "transposed param": _transposed_param}


def _list(*args):
    return gpb.Arg(tensors=gpb.TensorList(items=[a.tensor for a in args]))


def _fused(op, p, g, states, scale):
    """The node's args and the reference step on dense copies; states are
    graph input args, in the order _states(op) makes them."""
    sc = scale if scale is not None else NONE
    if op == "sgd":
        args = [_list(p), _list(g), _list(), F(0.0), F(0.0), F(0.1), F(0.0), B(False), B(False), B(False), sc, NONE]

        def ref(pp, gg, _, s):
            torch._fused_sgd_([pp], [gg], [], weight_decay=0.0, momentum=0.0, lr=0.1, dampening=0.0, nesterov=False,
                              maximize=False, is_first_step=False, grad_scale=s, found_inf=None)
    elif op == "adagrad":
        args = [_list(p), _list(g), _list(states[0]), _list(states[1]), F(0.1), F(0.0), F(0.01), F(1e-10),
                B(False), sc, NONE]

        def ref(pp, gg, st, s):
            torch._fused_adagrad_([pp], [gg], [st[0]], [st[1]], lr=0.1, lr_decay=0.0, weight_decay=0.01, eps=1e-10,
                                  maximize=False, grad_scale=s, found_inf=None)
    else:
        args = [_list(p), _list(g), _list(states[0]), _list(states[1]), _list(), _list(states[2]), F(0.1), F(0.9),
                F(0.999), F(0.01), F(1e-8), B(False), B(False), sc, NONE]
        f = torch._fused_adamw_ if op == "adamw" else torch._fused_adam_

        def ref(pp, gg, st, s):
            f([pp], [gg], [st[0]], [st[1]], [], [st[2]], lr=0.1, beta1=0.9, beta2=0.999, weight_decay=0.01,
              eps=1e-8, amsgrad=False, maximize=False, grad_scale=s, found_inf=None)
    return args, ref


def _states(op):
    if op == "sgd":
        return []
    if op == "adagrad":
        return [torch.full(SHAPE, 0.1), torch.ones(())]
    return [torch.zeros(SHAPE), torch.zeros(SHAPE), torch.ones(())]  # torch.optim bumps the step first


def _build(sess, op, layout, scale):
    p = _r(*SHAPE, seed=1)
    inputs, nodes, parg, garg, dense_p, dense_g = LAYOUTS[layout](p)
    dense_g = inputs[1] if dense_g is None else dense_g
    states = _states(op)
    inputs = inputs + states + ([torch.tensor(4.0)] if scale else [])
    base = len(inputs) - len(states) - (1 if scale else 0)
    st_args = [tin(base + k) for k in range(len(states))]
    args, ref = _fused(op, parg, garg, st_args, tin(len(inputs) - 1) if scale else None)
    nodes = nodes + [(f"reflop.fused_{op}.default", args)]
    g = graph(sess, [(t.dtype, tuple(t.shape)) for t in inputs], nodes, [(F32, SHAPE)],
              outputs=[(len(nodes) - 1, 0)])
    want = dense_p.contiguous().clone()
    ref(want, dense_g.contiguous().clone(), [s.clone() for s in states], torch.tensor(4.0) if scale else None)
    return g, inputs, want


def _execute(sess, g, bindings):
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for b in bindings:
        if isinstance(b, bytes):
            ex.bindings.append(cpb.Binding(handle=b))
        else:
            from helpers import tensor_binding

            ex.bindings.append(tensor_binding(b))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    e = []
    sess.handle(cpb.Envelope(request_id=2, execute=ex), e.append)
    return e[0]


OPS = ["adam", "adamw", "sgd", "adagrad"]


@pytest.mark.parametrize("scale", [False, True], ids=["no scale", "grad_scale"])
@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("op", OPS)
def test_steps_like_dense_tensors(sess, op, layout, scale):
    g, inputs, want = _build(sess, op, layout, scale)
    e = _execute(sess, g, inputs)
    assert e.WhichOneof("body") == "execute_result", e
    torch.testing.assert_close(decode(e.execute_result.returned[0]), want)
    ok_after(sess)


@pytest.mark.parametrize("op", OPS)
def test_grad_scale_leaves_bound_grads_alone(sess, op):
    # ADR-058: the kernel unscales the grads in place; a Guest's handle must
    # keep its gradient.
    g, inputs, want = _build(sess, op, "dense", True)
    grad = inputs[1]
    sess.handles.put_new(HG, grad.to(sess.device).clone())
    held = sess.handles.get(HG)
    e = _execute(sess, g, [inputs[0], HG, *inputs[2:]])
    assert e.WhichOneof("body") == "execute_result", e
    torch.testing.assert_close(decode(e.execute_result.returned[0]), want)
    assert sess.handles.get(HG) is held
    assert torch.equal(held.cpu(), grad)


def test_large_expanded_grad_with_grad_scale(sess):
    n = 1 << 22
    g = graph(sess, [(F32, (1,)), (F32, ())],
              [("aten.expand.default", [tin(0), INTS(n), B(False)]),
               ("reflop.fused_sgd.default", [_list(tnode(0)), _list(tnode(0)), _list(), F(0.0), F(0.0), F(0.1),
                                             F(0.0), B(False), B(False), B(False), tin(1), NONE])],
              [(F32, (n,))], outputs=[(1, 0)])
    e = _execute(sess, g, [torch.tensor([2.0]), torch.tensor(4.0)])
    assert e.WhichOneof("body") == "execute_result", e
    out = decode(e.execute_result.returned[0])
    torch.testing.assert_close(out, torch.full((n,), 2.0 - 0.1 * 0.5))
    ok_after(sess)


def test_the_grad_copies_count_toward_peak_memory(sess, monkeypatch):
    from reflop_worker import cost

    def peak(lr):
        g = graph(sess, [(F32, SHAPE), (F32, SHAPE)],
                  [("reflop.fused_sgd.default", [_list(tin(0)), _list(tin(1)), _list(), F(0.0), F(0.0), F(lr),
                                                 F(0.0), B(False), B(False), B(False), NONE, NONE])],
                  [(F32, SHAPE)], outputs=[(0, 0)])
        r = register(sess, g)
        assert r.WhichOneof("body") == "graph_registered", r
        return r.graph_registered.peak_memory_bytes

    counted = peak(0.1)
    monkeypatch.delitem(cost.WORKSPACE, "reflop.fused_sgd.default")
    assert counted - peak(0.2) == 8 * 8 * 4  # another lr: not the cached graph
