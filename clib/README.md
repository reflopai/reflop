# libreflop: the reFLOP C and C++ API

Build operator graphs from C or C++, run them on a reFLOP server, and fetch the
results. Your program runs locally; only graphs and tensors are sent.

```c
#include "reflop.h"

reflop_session s;
reflop_connect(NULL, "auto", &s);              /* default paired server */

int64_t sa[2] = {64, 48}, sb[2] = {48, 32}, sc[2] = {64, 32};
reflop_handle ha, hb;
reflop_upload(s, REFLOP_F32, 2, sa, a, sizeof a, &ha);
reflop_upload(s, REFLOP_F32, 2, sb, b, sizeof b, &hb);

reflop_graph g = reflop_graph_new();
reflop_value x = reflop_graph_input(g, REFLOP_F32, 2, sa);
reflop_value y = reflop_graph_input(g, REFLOP_F32, 2, sb);
reflop_value z;
reflop_op_begin(g, "aten.mm.default");
reflop_arg_tensor(g, x);
reflop_arg_tensor(g, y);
reflop_op_end(g, &z);
reflop_graph_output(g, z, REFLOP_F32, 2, sc);

reflop_graph_id id;
reflop_register(s, g, &id);
reflop_handle in[2] = {ha, hb}, out[1];
reflop_execute(s, id, in, 2, out, 1);
size_t n;
reflop_fetch(s, out[0], c, sizeof c, &n);
```

Every call returns 0 on success, and `reflop_last_error()` says why one
failed; the example skips the checks for brevity. `reflop_graph_input` and
`reflop_op_end` give a value with `node < -1` on error, and every call that
takes that value refuses it.

The C++ header wraps the same calls:

```cpp
#include "reflop.hpp"

reflop::Session s;
reflop::Graph g;
auto x = g.input(REFLOP_F32, {4, 8});
auto w = g.input(REFLOP_F32, {16, 8});
auto b = g.input(REFLOP_F32, {16});
auto h = g.op("aten.addmm.default").tensor(b).tensor(x)
          .tensor(g.op("aten.t.default").tensor(w).end()).i(1).i(1).end();
g.output(g.op("aten.relu.default").tensor(h).end(), REFLOP_F32, {4, 16});
auto out = s.run(g, {s.upload(xs, {4, 8}), s.upload(ws, {16, 8}), s.upload(bs, {16})});
std::vector<float> r = s.fetch<float>(out[0]);
```

## Build

```sh
make -C clib                # build/libreflop.so, build/matmul, build/mlp_forward
make -C clib check          # run both examples and a guard test against your default server
cc -Iclib/include prog.c -Lclib/build -lreflop -Wl,-rpath,clib/build
```

The same `cc` line works on Linux and macOS: on macOS the library's install
name is `@rpath/libreflop.so`, so the `-rpath` you pass decides where it is
found (`@loader_path` for "next to the program").

Building needs Go (cgo) and a C compiler. The library has no runtime
dependencies beyond libc.

## Connecting

`reflop_connect` reads the servers you paired with the Python client
(`reflop pair`), from `~/.config/reflop/servers.json`. A GPU pairing has its own
key in `~/.config/reflop/gpu-keys/`; a host-wide pairing uses
`~/.config/reflop/id_ed25519`. On macOS the Python client stores the latter in the
Keychain; run `reflop key --write-file` once to also store it as that file.
`REFLOP_SERVER` selects a server by name; `device` is `"auto"`, `"cuda"` or
`"cpu"` (the server's CPU). The server key is pinned as in the Python client.

## Building nodes

A node is an opset entry ([docs/OPSET.md](../docs/OPSET.md)) named by its
fully qualified overload, for example `aten.addmm.default`. Push every schema
argument in order, keyword-only ones included:

| Schema type | Call |
|---|---|
| `Tensor` | `reflop_arg_tensor` |
| `Tensor[]`, `Tensor?[]` | `reflop_arg_tensors` |
| `int`, `SymInt`, `Scalar` (integer) | `reflop_arg_int` |
| `int[]`, `SymInt[]` | `reflop_arg_ints` |
| `float`, `Scalar` (float) | `reflop_arg_float` |
| `bool` | `reflop_arg_bool` |
| `ScalarType` | `reflop_arg_dtype` |
| `str` (enum) | `reflop_arg_enum`, e.g. `"tanh"` for `gelu`'s `approximate` |
| `Device` | `reflop_arg_device` (the session's device) |
| an optional argument left as `None` | `reflop_arg_none` |

Nodes nest. Calling `reflop_op_begin` while a node is open starts an inner
node; arguments go to the innermost open node until its `reflop_op_end`, and
the value it returns can be pushed as an argument of the outer node. This is
what lets the C++ wrapper build `g.op("aten.t.default")...end()` inline as an
argument. `reflop_register` rejects a graph with a node still open.

`reflop_op_end` rejects a wrong argument count and names the schema. Declare
each output with `reflop_graph_output`; the server's meta inference checks the
dtype and shape you give and rejects the graph on a mismatch.

Every function returns 0 on success and a negative value on failure;
`reflop_last_error()` describes the last failure on the calling thread. The
pointer stays valid until the next failing call on that thread. An error
inside libreflop itself is returned the same way ("internal error in
libreflop") and does not end your program. If it happened while the call was
talking to the server, the session is closed. So is a session whose server
gave an answer that libreflop refuses.

The pairing and the key are read from `REFLOP_CLIENT_HOME`,
`$XDG_CONFIG_HOME/reflop` or `~/.config/reflop`. Without `HOME`, the home
directory comes from the account database.

Threads may share a session or a graph builder. Calls on one session run one
at a time, as with the Python client; open a session per thread to send
requests in parallel. The handshake, `reflop_free` and `reflop_close` wait at
most 60 seconds for the server (opening the session, 300 seconds). After a
timeout the connection is closed and every later call on the session fails.
`reflop_close` always closes the connection, within about 60 seconds, so a
C++ `Session` destructor returns even when the server has stopped answering.
Uploads, fetches, registration, execution and `reflop_clear_guard` have no time
limit: they may wait for other Guests, an Owner pause or a large tensor. To give up on one,
call `reflop_close` from another thread; the call then fails with "the
session is closed".

Over SSH, an error says what `ssh` printed (for example `Permission denied
(publickey)`), sanitized and cut short.

`reflop_upload` requires `nbytes` to equal the shape times the dtype size.
`reflop_fetch` needs a non-NULL `nbytes`, which receives the tensor size. Pass
`buf = NULL, cap = 0` to ask for the size only. If the tensor is larger than
`cap`, nothing is copied and it returns `REFLOP_ERANGE`. A tensor whose dtype
or shape is not that of the handle is an error, if this session made the
handle. For a handle from elsewhere, compare `nbytes` with the size you expect.
The server validates the graph exactly as it does for the Python client.

A graph may contain `reflop.guard.default`, which compares two tensors. If they
differ, `reflop_execute` fails with `ERROR_GUARD_FAILED`, the graph changes no
tensor and makes none, and the session refuses to execute and to fetch
(`ERROR_GUARD_FENCED`). `reflop_clear_guard` lifts that, and the session goes on
with the tensors it had:

```c
if (reflop_execute(s, id, in, n_in, out, n_out) != 0) {
  if (strstr(reflop_last_error(), "ERROR_GUARD_FAILED") == NULL) return -1;
  reflop_clear_guard(s); /* then run the other branch, on the same tensors */
}
```

Calls on a session run one at a time, so the call waits for one that another
thread has started, and lifts the refusal for all threads. If threads that share a
session depend on a guard's result, decide among them who clears it. Without a
failed guard the call does nothing. Before 0.9.7 the only way on was a new
session.
