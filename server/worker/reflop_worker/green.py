# SPDX-License-Identifier: Apache-2.0
"""CUDA green contexts of a session's worker (ADR-170).

Under reflop run, torch.cuda.green_contexts acts on the session's worker: a
Guest GreenContext is a real green context here, limited to the SMs its
partition names, and the ops the Guest records on its streams run on a
stream of that context. They run in the order the Guest sent them, as all
of the session's work does (ADR-160): before such a node the context's
stream waits for the session's stream, and the session's stream waits for
it before the next node that is not on it. A context limits where kernels
run; it never lets them overlap the session's other work.

An SM partition is a description, not a CUDA object: the Guest sends it as
steps from the whole device (a split by count, a split into groups, a
context's own resource), and the worker computes the resource each time.

Green contexts take device memory outside the caching allocator (about
5 MiB each on an RTX 5070, and a stream about 0.5 MiB), and the CUDA driver
does not give it back when a context is destroyed (measured with driver
595.71: about 4 MiB stays per context created and destroyed). So the worker
never destroys one while the session lasts. Contexts with the same settings
share one native context and one stream; their work never overlaps, so
nothing tells them apart. A session makes at most CONTEXTS_MAX of them,
counting any it had to destroy; the memory goes when the worker exits.

Each context's stream keeps its own caching-allocator cache, as any CUDA
stream does (a GEMM's cuBLAS workspace goes back to it): memory that is
only cached, which empty_cache() and the allocator's retry after an OOM
free.
"""

from __future__ import annotations

import torch

from ._pb import compute_pb2 as cpb
from .errors import ReflopError

try:
    from cuda.bindings import __version__ as _bindings_version
    from cuda.bindings import driver as drv
except ImportError:  # the CPU runtime has no cuda.bindings
    drv = None
    _bindings_version = None

CONTEXTS_MAX = 64  # native green contexts (distinct settings) a session's worker makes
GUEST_CONTEXTS_MAX = 4096  # Guest green contexts alive at once
STEPS_MAX = 16  # steps from the device to an SM resource
GROUPS_MAX = 256  # groups of one split
_WORKQUEUE = {cpb.GreenContextSpec.WORKQUEUE_DEVICE_CTX: 0, cpb.GreenContextSpec.WORKQUEUE_BALANCED: 1}
_STEP = cpb.SmStep


class Refused(Exception):
    """CUDA refused a green-context call. The Guest raises RuntimeError
    with this text, as PyTorch does."""


def _version_of(text: str | None) -> int:
    """'13.5.0' -> 13050, the form of cuDriverGetVersion."""
    if not text:
        return 0
    parts = text.split(".")
    try:
        major, minor = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return 0
    return major * 1000 + minor * 10


def _check(result):
    """A cuda.bindings call's (error, *outputs), as PyTorch's
    _check_cuda_bindings unpacks it; Refused on an error."""
    err, *out = result
    if err.value:
        err2, name = drv.cuGetErrorString(err)
        text = name if err2 == drv.CUresult.CUDA_SUCCESS else "<unknown>"
        if isinstance(text, bytes):
            text = text.decode()
        raise Refused(f"CUDA error: {err} ({text})")
    if not out:
        return None
    return out[0] if len(out) == 1 else out


class _Native:
    """One CUDA green context of the worker and its stream."""

    def __init__(self, ctx, stream: torch.cuda.ExternalStream, sm, sm_key: tuple) -> None:
        self.ctx = ctx
        self.stream = stream
        self.sm = sm  # its SM resource (cuGreenCtxGetDevResource)
        self.sm_key = sm_key  # the canonical steps of that resource


class GreenContexts:
    """A CUDA worker's green contexts."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.index = device.index or 0
        self.natives: dict[tuple, _Native] = {}  # canonical settings -> its native context
        self.guest: dict[int, _Native] = {}  # Guest number -> native context
        self.made = 0  # native contexts CUDA made for this session, kept or not (their memory stays)
        self._version: int | None = None
        self._dev = None

    # ------------------------------------------------------------ support

    def version(self) -> int:
        if self._version is None:
            v = 0
            if drv is not None:
                try:
                    driver = _check(drv.cuDriverGetVersion())
                except Refused:
                    driver = 0
                v = min(int(driver), _version_of(_bindings_version))
            self._version = v
        return self._version

    def _need(self, version: int, message: str) -> None:
        if self.version() < version:
            raise Refused(message)

    def _device(self):
        if self._dev is None:
            self._need(12080, "Green Context requires CUDA driver and cuda.bindings 12.8+")
            torch.cuda.current_stream(self.device)  # PyTorch's CUDA state, and its primary context, exist
            _check(drv.cuInit(0))
            self._dev = _check(drv.cuDeviceGet(self.index))
        return self._dev

    def info(self, out: cpb.GreenInfo) -> None:
        v = self.version()
        out.version = v
        out.locality_domains = 1
        if v < 12080:
            return
        self._describe(self._device_sm(), out.device)
        if v >= 13010:
            wq = _check(drv.cuDeviceGetDevResource(self._device(),
                                                   drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG))
            out.max_workqueue_concurrency = int(wq.wqConfig.wqConcurrencyLimit)
        if v >= 13040:
            attr = drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT
            n = int(_check(drv.cuDeviceGetAttribute(attr, self._device())))
            out.locality_domains = max(n, 1)
            out.localization_supported = n > 1

    def _describe(self, res, out: cpb.SmPartitionInfo) -> None:
        out.sm_count = int(res.sm.smCount)
        v = self.version()
        if v >= 13010:
            out.coscheduled_sm_count = int(res.sm.smCoscheduledAlignment)
        if v >= 13040:
            flag = drv.CUdevSmResourceGroup_flags.CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID
            if int(res.sm.flags) & int(flag):
                out.locality_domain_id = int(res.sm.localityDomainId)

    # ------------------------------------------------------------ SM resources

    def _device_sm(self):
        return _check(drv.cuDeviceGetDevResource(self._device(), drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM))

    def _resource(self, steps, *, last_split: bool = False):
        """The SM resource the steps lead to, and their canonical form. With
        last_split, a final split step is not taken: (resources, remainder)
        of that split come back instead of one resource."""
        if len(steps) > STEPS_MAX:
            raise ReflopError(cpb.ERROR_BINDING, f"an SM resource has at most {STEPS_MAX} steps")
        res = self._device_sm()
        key: list = []
        for n, st in enumerate(steps):
            final = last_split and n == len(steps) - 1
            if st.kind == _STEP.KIND_COUNT:
                total = int(res.sm.smCount)
                if not 0 < st.num_sms <= total:
                    raise Refused(f"Invalid number of SMs requested for green context: {st.num_sms} "
                                  f"(device has {total} SMs)")
                split, groups, _rest = _check(drv.cuDevSmResourceSplitByCount(1, res, 0, st.num_sms))
                if groups != 1:
                    raise Refused("Failed to create single SM resource group")
                res = split[0]
                key.append((1, st.num_sms))
            elif st.kind == _STEP.KIND_SPLIT:
                made, rest = self._split(res, st.groups)
                if final:
                    return (made, rest), tuple(key)
                if st.take == -1:
                    if rest is None:
                        raise ReflopError(cpb.ERROR_BINDING, "the split has no remainder to take")
                    res = rest
                elif 0 <= st.take < len(made):
                    res = made[st.take]
                else:
                    raise ReflopError(cpb.ERROR_BINDING, f"the split has no group {st.take}")
                key.append((2, tuple((g.num_sms, g.coscheduled_sm_count, g.preferred_coscheduled_sm_count,
                                      g.backfill, g.locality_domain_id if g.HasField("locality_domain_id") else -1)
                                     for g in st.groups), st.take))
            elif st.kind == _STEP.KIND_CONTEXT:
                # The context's resource replaces everything before it, and
                # so does its canonical form: a context made from another's
                # resource shares that one's native context.
                nat = self.context(st.context)
                res = nat.sm
                key = list(nat.sm_key)
            else:
                raise ReflopError(cpb.ERROR_BINDING, f"unknown SM resource step {st.kind}")
        return res, tuple(key)

    def _split(self, res, groups):
        self._need(13010, "SM splitting requires CUDA driver and cuda.bindings 13.1+")
        if not 0 < len(groups) <= GROUPS_MAX:
            raise ReflopError(cpb.ERROR_BINDING, f"a split has 1 to {GROUPS_MAX} groups, got {len(groups)}")
        flags = drv.CUdevSmResourceGroup_flags
        params = []
        for i, g in enumerate(groups):
            if g.num_sms == 0 and g.backfill and i < len(groups) - 1:
                raise ReflopError(cpb.ERROR_BINDING, "only the last group may take every remaining SM")
            p = drv.CU_DEV_SM_RESOURCE_GROUP_PARAMS()
            p.smCount = g.num_sms
            p.coscheduledSmCount = g.coscheduled_sm_count
            p.preferredCoscheduledSmCount = g.preferred_coscheduled_sm_count
            if g.backfill:
                p.flags = flags.CU_DEV_SM_RESOURCE_GROUP_BACKFILL
            if g.HasField("locality_domain_id"):
                self._need(13040, "Locality domains require CUDA driver and cuda.bindings 13.4+")
                p.flags |= flags.CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID
                p.localityDomainId = g.locality_domain_id
            params.append(p)
        made, rest = _check(drv.cuDevSmResourceSplit(len(params), res, 0, params))
        made = list(made)[:len(params)]
        if rest.type != drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM or not rest.sm.smCount:
            rest = None
        return made, rest

    def partitions(self, steps, out) -> None:
        """OP_SM_PARTITIONS: describe the resource the steps lead to, or
        every group and the remainder of a final split."""
        if steps and steps[-1].kind == _STEP.KIND_SPLIT:
            (made, rest), _key = self._resource(steps, last_split=True)
            for r in made:
                self._describe(r, out.add())
            if rest is not None:
                info = out.add()
                self._describe(rest, info)
                info.remainder = True
            return
        res, _key = self._resource(steps)
        self._describe(res, out.add())

    # ------------------------------------------------------------ contexts

    def context(self, n: int) -> _Native:
        nat = self.guest.get(n)
        if nat is None:
            raise ReflopError(cpb.ERROR_BINDING, f"green context {n} is not in this session", cpb.STAGE_E1_BINDINGS)
        return nat

    def stream(self, n: int) -> torch.cuda.ExternalStream:
        return self.context(n).stream

    def create(self, spec: cpb.GreenContextSpec, out) -> None:
        """OP_CREATE_GREEN_CONTEXT: Guest context spec.id, described in out."""
        if spec.id == 0 or spec.id in self.guest:
            raise ReflopError(cpb.ERROR_BINDING, f"green context {spec.id} cannot be made")
        if len(self.guest) >= GUEST_CONTEXTS_MAX:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"a session holds at most {GUEST_CONTEXTS_MAX} green contexts")
        if not spec.has_sm and spec.sm:
            raise ReflopError(cpb.ERROR_BINDING, "a green context without an SM resource has no steps")
        scope = _WORKQUEUE.get(spec.workqueue_scope)
        if spec.workqueue_scope != cpb.GreenContextSpec.WORKQUEUE_NONE and scope is None:
            raise ReflopError(cpb.ERROR_BINDING, f"unknown workqueue scope {spec.workqueue_scope}")
        if not spec.has_sm and scope is None:
            raise ReflopError(cpb.ERROR_BINDING, "a green context needs SMs or a workqueue scope")
        if spec.HasField("workqueue_concurrency_limit") and scope is None:
            raise ReflopError(cpb.ERROR_BINDING, "a workqueue concurrency limit needs a workqueue scope")
        self._need(12080, "Green Context requires CUDA driver and cuda.bindings 12.8+")
        if scope is not None:
            self._need(13010, "Workqueue configuration requires CUDA driver and cuda.bindings 13.1+")
        res, sm_key = self._resource(spec.sm) if spec.has_sm else (None, None)
        limit = spec.workqueue_concurrency_limit if spec.HasField("workqueue_concurrency_limit") else -1
        key = (sm_key, scope, limit)
        nat = self.natives.get(key)
        if nat is None:
            if self.made >= CONTEXTS_MAX:
                raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"a session makes green contexts with at most "
                                  f"{CONTEXTS_MAX} different settings: their memory stays until the session ends")
            nat = self.natives[key] = self._make(res, scope, limit, sm_key)
        self.guest[spec.id] = nat
        self._describe(nat.sm, out.add())

    def _make(self, res, scope, limit: int, sm_key) -> _Native:
        dev = self._device()
        resources = []
        if res is not None:
            resources.append(res)
        if scope is not None:
            wq = _check(drv.cuDeviceGetDevResource(dev, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG))
            wq.wqConfig.sharingScope = scope
            if limit >= 0:
                wq.wqConfig.wqConcurrencyLimit = limit
            resources.append(wq)
        desc = _check(drv.cuDevResourceGenerateDesc(resources, len(resources)))
        ctx = _check(drv.cuGreenCtxCreate(desc, dev, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM))
        self.made += 1  # counted even if the rest fails: the driver keeps its memory
        try:
            raw = _check(drv.cuGreenCtxStreamCreate(ctx, drv.CUstream_flags.CU_STREAM_NON_BLOCKING, 0))
            sm = _check(drv.cuGreenCtxGetDevResource(ctx, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM))
        except Refused:
            # Its memory stays with the driver all the same (see above).
            _check(drv.cuGreenCtxDestroy(ctx))
            raise
        stream = torch.cuda.ExternalStream(int(raw), self.device)
        return _Native(ctx, stream, sm, sm_key if sm_key is not None else ())

    def release(self, ids) -> None:
        """The Guest dropped these contexts. Their native contexts stay for
        later contexts with the same settings."""
        if len(ids) > GUEST_CONTEXTS_MAX:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"{len(ids)} green contexts released at once")
        for n in ids:
            self.guest.pop(n, None)
