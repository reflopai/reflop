# The client on PyTorch 2.6–2.9

Can the reFLOP client run on a Guest whose PyTorch is older than 2.10, and what would it cost?

Status: plan written 2026-12-16 against 0.8.8 (GH#337); nothing built. The client requires PyTorch 2.10
(`device.MIN_TORCH`), the oldest it works with in pure Python. The user wants 2.6 and newer if it can be done:
by the user's own survey (2026-12-16), about half of academic PyTorch users run a version older than 2.10,
about 10% run one older than 2.6, and about 70% run one older than 2.13.

## 1. Why 2.10 is the floor today

The `reflop` device is PyTorch's PrivateUse1 dispatch key, renamed and set up as a Python backend
(`client/python/reflop/device.py`). PyTorch 2.10 added
`torch.utils.backend_registration._setup_privateuseone_for_python_backend`. It registers two C++ objects that
PyTorch's core expects of any device, from Python, through `torch._C._acc`:

- a **device guard** (`c10::impl::DeviceGuardImplInterface` for PrivateUse1), which every operator that
  touches a device tensor asks for its device and stream;
- the **PrivateUse1 hooks** (`at::PrivateUse1HooksInterface`): device count, primary context, generators,
  pinned memory.

Before 2.10, `torch._C._acc` does not exist, and nothing in Python can supply either object. Measured
2026-12-16 with PyTorch 2.9.1 and 2.6.0 (CPU wheels): without the 2.10 helper, renaming the backend,
generating its methods and registering `torch.reflop` all work, and so do `reflop.device()` and creating a
tensor. The first `nn.Linear` on the device then aborts the process:

```
terminate called after throwing an instance of 'c10::Error'
  what():  PyTorch is not linked with support for reflop devices
Exception raised from getDeviceGuardImpl at c10/core/impl/DeviceGuardImplInterface.h:366
```

This happens in C++ (`std::terminate`), so the client cannot catch it.

### What else changes below 2.13

The client tests (`tests/client`, `tests/conformance`, `tests/e2e` in process) were run on CPU PyTorch 2.10,
2.11, 2.12, 2.13 and 2.14 for GH#337. The gaps that were in the client code were fixed in the same PR:

| Gap | Versions | Fix |
|---|---|---|
| `F.max_pool3d` deterministic decomposition missing from `torch._decomp` | 2.10–2.12 | mirror native: fused kernel |
| `torch.cuda.get_arch_list()` asks `is_available()` (True under the shim), then a CUDA binding a CPU build lacks | 2.10–2.12 | answer `[]` like 2.13+ |
| DataLoader pins for `current_accelerator()`, `reflop` under the shim | 2.10 | loader pinning accepts it |
| `torch.accelerator.Graph`, `.random`, `graph_annotations.get_kernel_py_stacks` absent | 2.10–2.14 | already guarded in the client; tests guarded |

Expect more of these below 2.10. The client uses `torch.accelerator` throughout, which PyTorch added in 2.6,
and later versions extended it (`current_accelerator(check_available=)`, memory statistics, RNG). An
in-process session (`local=`) also runs the worker on the Guest's PyTorch, and the worker needs bindings that
2.6 lacks (`torch._C._storage_Use_Count`).

## 2. Candidate designs

### O1. A small C++ library that registers the guard and the hooks

A shared library with no Python API: static initializers call `C10_REGISTER_GUARD_IMPL(PrivateUse1, ...)` and
`at::RegisterPrivateUse1HooksInterface(...)`, the way PyTorch's own `openreg` test backend does. The client
loads it with `torch.ops.load_library(path)` before `generate_methods_for_privateuse1_backend()`, only on
PyTorch < 2.10. The guard reports device index 0..n and a null stream. The hooks report the device count from
the session and return no generator (the client already raises its own error for device generators).

- Linked against libtorch's C++ ABI, so one build per PyTorch minor version (2.6, 2.7, 2.8, 2.9) and platform
  (Linux x86_64, Linux aarch64, macOS arm64): 12 binaries. Not tied to the Python version, because it uses
  no Python API.
- Packaging: the client wheel stops being pure Python (`py3-none-any`). Either platform wheels that carry
  all four builds and pick one by `torch.__version__` at runtime, or a separate optional package. pip cannot
  choose a wheel by the installed PyTorch.
- Release: `scripts/verify-release.sh` rebuilds every asset and requires identical bytes (ADR-083). C++
  builds are much harder to make reproducible than a Python wheel, especially for macOS.

### O2. Compile the same library on the Guest at first use

`torch.utils.cpp_extension.load()` builds O1's source on the Guest the first time and caches the result.
Nothing new to sign or rebuild in the release. In exchange, the Guest needs a C++ compiler and PyTorch's
headers (Xcode command-line tools on macOS), the first `reflop.device()` takes tens of seconds, and a failed
build is a support problem on every machine.

### O3. No PrivateUse1 on older PyTorch

Use a device type that needs no registration (for example wrapper tensors that report `meta` or `cpu`).
`torch.device("reflop")`, `model.to("reflop")`, `torch.autocast("reflop")` and the shim's `cuda` mapping
all depend on the PrivateUse1 device, so user code and most of the client would change. Rejected unless O1
and O2 both fail: it would be a second client.

## 3. Costs next to gains

| | O1 | O2 |
|---|---|---|
| Correctness | Each minor version is a separate set of C++ semantics to test; the client gaps of §1 grow | Same as O1 |
| Security | No server change; I1–I13 untouched. Native code in the Guest package: release signing and reproducible rebuild must cover 12 binaries | No new release assets; builds Guest-side code from the package's own source |
| Performance | None after loading | Tens of seconds once per machine and PyTorch version |
| Effort | High: build matrix, packaging, CI for four extra PyTorch versions | Medium: one source, but CI must test the build on each OS |

Both widen what CI must run: the client tests on every supported minor version, not only the floor
(`client-torch-floor` in `ci.yml`) and the newest.

## 4. How to evaluate: spike X8

1. Write O1's library for PyTorch 2.9, Linux x86_64 only, under `research/older-pytorch/guard/`.
2. Load it from a patched `device.register()` on CPU PyTorch 2.9.1 and run `tests/client`,
   `tests/conformance` and the in-process `tests/e2e`, with `local=` sessions skipped (worker on 2.9).
3. List every failure as above: C++ (guard, hooks) or Python (APIs missing before 2.10).
4. Repeat for 2.6.0 to size the gap at the far end.

Gates: the client suite passes on 2.9 with only guarded skips, the library is under ~300 lines, and nothing
the server receives changes. If the gates pass, the user picks O1 or O2 and the minimum version (2.8 or 2.6),
and the work moves into the product through an ADR.

## 5. What the user decides

- Whether to run spike X8 at all, given the effort above.
- O1 (prebuilt, signed binaries) or O2 (built on the Guest).
- The new floor: 2.8 or 2.6.
