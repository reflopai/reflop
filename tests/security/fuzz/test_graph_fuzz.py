# SPDX-License-Identifier: Apache-2.0
"""Structure-aware fuzzing of the worker's graph pipeline (GH#4, ADR-044):
decode, structure, schema, meta inference, memory analysis, bindings,
runtime checks and execution, on an in-process CPU worker. The properties
are in fuzzrun.py.

CI runs a fixed budget from fixed seeds; the nightly workflow runs a larger
one from a fresh seed:

    REFLOP_FUZZ_SEED=<n> REFLOP_FUZZ_CASES=<n> REFLOP_FUZZ_OUT=<dir> pytest tests/security/fuzz

REFLOP_FUZZ_DEVICE=cuda runs the same cases on CUDA, each seed in child
processes (isolated.py), and replays the corpus with its graphs moved to
CUDA. CI has no GPU; run it on an Owner machine. Odd seeds run with cuDNN's
benchmark mode, TunableOp and a memory fraction on (their replay files end
in -tuned); REFLOP_FUZZ_TUNED=1 or 0 sets that for every seed and for the
corpus.

Before each case its replay file is written to REFLOP_FUZZ_OUT (if set),
so a case that crashes the process is on disk. Add a failing case to
corpus/ as a regression; every file there replays on every run."""

from __future__ import annotations

import os

import pytest
import torch
from fuzzrun import (
    CORPUS,
    decode,
    frames,
    fuzz_device,
    fuzz_graphs,
    load,
    retarget,
    run_frames,
    still_serving,
    tuned,
)
from graphgen import case, make_session
from isolated import run_isolated

SEEDS = [int(s) for s in os.environ.get("REFLOP_FUZZ_SEED", "1,2,3,4").split(",")]
CASES = int(os.environ.get("REFLOP_FUZZ_CASES", "1250"))
DEVICE = fuzz_device()


@pytest.fixture(scope="module")
def sess():
    return make_session(DEVICE, DEVICE == "cuda" and tuned(0))


@pytest.mark.parametrize("seed", SEEDS)
def test_fuzz(request, seed):
    if DEVICE != "cpu":
        failures = run_isolated("graph", DEVICE, seed, CASES)
        assert not failures, "\n".join(failures[:20])
        return
    sess = request.getfixturevalue("sess")
    failures = fuzz_graphs(sess, seed, 0, CASES)
    assert not failures, "\n".join(failures[:20])
    assert still_serving(sess) is None


CORPUS_FILES = sorted(CORPUS.glob("*.bin"))


def corpus_tuned(path) -> bool:
    """A failure saved from a tuned session (-tuned) is replayed in one."""
    if "REFLOP_FUZZ_TUNED" in os.environ:
        return tuned(0)
    return path.stem.endswith("-tuned")


def test_a_saved_failure_keeps_its_tuning(monkeypatch):
    monkeypatch.delenv("REFLOP_FUZZ_TUNED", raising=False)
    assert corpus_tuned(CORPUS / "seed1-case2-tuned.bin") and not corpus_tuned(CORPUS / "seed1-case2.bin")
    monkeypatch.setenv("REFLOP_FUZZ_TUNED", "0")
    assert not corpus_tuned(CORPUS / "seed1-case2-tuned.bin")


@pytest.mark.parametrize("path", CORPUS_FILES, ids=[p.stem for p in CORPUS_FILES])
def test_corpus(request, path):
    if DEVICE == "cuda" and corpus_tuned(path) != tuned(0):
        sess = make_session(DEVICE, corpus_tuned(path))
    else:
        sess = request.getfixturevalue("sess")
    assert run_frames(sess, retarget(load(path), sess.gdevice)) == []
    assert still_serving(sess) is None


@pytest.mark.skipif(bool(os.environ.get("REFLOP_FUZZ_GEN")), reason="one generator does not reach every stage")
def test_generators_reach_every_stage(sess):
    """The cases are not all rejected at the first stage: some register,
    some fail in each validation stage."""
    from reflop_worker._pb import compute_pb2 as cpb

    stages, registered = set(), 0
    for i in range(400):
        c = case(99, i, sess)
        if c.kind == "bytes":
            continue
        out: list = []
        try:
            env = decode(frames(c)[0]).client
        except Exception:  # noqa: BLE001 - rejected at V1 (unknown enum value)
            stages.add(cpb.STAGE_V1_DECODE)
            continue
        sess.handle(env, out.append)
        r = out[-1]
        if r.WhichOneof("body") == "error":
            stages.add(r.error.stage)
        else:
            registered += 1
    assert {cpb.STAGE_V1_DECODE, cpb.STAGE_V2_STRUCTURE, cpb.STAGE_V3_SCHEMA, cpb.STAGE_V4_META} <= stages, stages
    assert registered > 40, registered


def _expanded_mm_case(sess):
    """mm of a (1, 4096) row expanded to (4096, 4096): the kernel copies the
    expanded input to 64 MiB inside, and V5 counts that copy (sweep F-2)."""
    from graphgen import Case
    from helpers import NAME
    from reflop_worker._pb import compute_pb2 as cpb
    from reflop_worker._pb import graph_pb2 as gpb

    def meta(*shape):
        return gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT32, shape=list(shape))

    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    for m in (meta(1, 4096), meta(4096, 4)):
        g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR, meta=m))
    tin = [gpb.Arg(tensor=gpb.ValueRef(graph_input=i)) for i in range(2)]
    g.nodes.append(gpb.Node(op_id=NAME["aten.expand.default"],
                            args=[tin[0], gpb.Arg(ints=gpb.Int64List(values=[4096, 4096])), gpb.Arg(b=False)]))
    g.nodes.append(gpb.Node(op_id=NAME["aten.mm.default"],
                            args=[gpb.Arg(tensor=gpb.ValueRef(node_output=gpb.NodeOutput(node=0))), tin[1]]))
    g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=1)))
    g.output_meta.append(meta(4096, 4))
    return Case("random", g, [torch.randn(1, 4096), torch.randn(4096, 4)], [cpb.OutputSpec.KIND_RETURN])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_device_memory_v5_does_not_count_is_found(monkeypatch):
    # Property 4 measured only storages that aten calls return, so memory a
    # kernel allocates inside could never fail it (BUGS #89 item 2): with
    # V5's count of the copy taken out, as before the F-2 fix, the fuzzer
    # found nothing. On CUDA the allocator's own peak is checked too.
    from reflop_worker import cost

    sess = make_session("cuda")
    assert run_frames(sess, frames(_expanded_mm_case(sess))) == []
    monkeypatch.setattr(cost, "input_copy_bytes", lambda ins: 0)
    sess = make_session("cuda")  # V5's estimate is cached per graph
    found = run_frames(sess, frames(_expanded_mm_case(sess)))
    assert len(found) == 1 and "device bytes" in found[0], found
