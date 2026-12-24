// SPDX-License-Identifier: Apache-2.0
//
// libreflop API checks that need no server:
//  - reflop_connect, reflop_upload and reflop_register refuse a NULL out
//    before doing any work.
//  - The error value of reflop_graph_input (node -2) is refused wherever a
//    reflop_value goes in, not read as graph input 0.
//  - A failed reflop_op_end leaves the error value, not the value the
//    variable held before.
//  - reflop::Graph moves keep the input and output counts that run() uses,
//    and move assignment frees the graph it replaces.
//  - reflop_clear_guard refuses a session that does not exist.
#include <cstdio>
#include <cstring>

#include "reflop.hpp"

static int failures;
#define EXPECT(c, ...) do { if (!(c)) { std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); failures++; } } while (0)

static bool says(const char *what) { return std::strstr(reflop_last_error(), what) != nullptr; }

static void null_out() {
  EXPECT(reflop_connect("no-such-server", "auto", nullptr) != 0, "connect with out NULL succeeded");
  EXPECT(says("out is NULL"), "connect: %s", reflop_last_error());

  const int64_t shape[] = {1};
  const float x = 1;
  EXPECT(reflop_upload(777, REFLOP_F32, 1, shape, &x, sizeof x, nullptr) != 0, "upload with out NULL succeeded");
  EXPECT(says("out is NULL"), "upload: %s", reflop_last_error());

  reflop_graph g = reflop_graph_new();
  EXPECT(reflop_register(777, g, nullptr) != 0, "register with out NULL succeeded");
  EXPECT(says("out is NULL"), "register: %s", reflop_last_error());
  reflop_graph_free(g);
}

static void bad_input_value() {
  reflop_graph g = reflop_graph_new();
  const int64_t shape[] = {2};
  reflop_value bad = reflop_graph_input(g, REFLOP_F32, -1, shape);
  EXPECT(bad.node < -1, "ndim -1 gave node %d", bad.node);

  EXPECT(reflop_op_begin(g, "aten.neg.default") == 0, "op_begin: %s", reflop_last_error());
  EXPECT(reflop_arg_tensor(g, bad) != 0, "arg_tensor took the error value");
  EXPECT(says("invalid value"), "arg_tensor: %s", reflop_last_error());
  reflop_value list[] = {bad};
  EXPECT(reflop_arg_tensors(g, list, 1) != 0, "arg_tensors took the error value");
  EXPECT(reflop_graph_output(g, bad, REFLOP_F32, 1, shape) != 0, "graph_output took the error value");
  EXPECT(says("invalid value"), "graph_output: %s", reflop_last_error());
  reflop_graph_free(g);
}

static void failed_op_end() {
  reflop_graph g = reflop_graph_new();
  const int64_t shape[] = {2, 2};
  reflop_value x = reflop_graph_input(g, REFLOP_F32, 2, shape);
  reflop_value v;
  EXPECT(reflop_op_begin(g, "aten.relu.default") == 0 && reflop_arg_tensor(g, x) == 0 && reflop_op_end(g, &v) == 0,
         "relu: %s", reflop_last_error());
  EXPECT(v.node == 0, "relu is node %d", v.node);
  EXPECT(reflop_op_begin(g, "aten.mm.default") == 0 && reflop_arg_tensor(g, x) == 0, "mm: %s", reflop_last_error());
  EXPECT(reflop_op_end(g, &v) != 0, "op_end took one argument for mm");
  EXPECT(says("takes 2 arguments"), "op_end: %s", reflop_last_error());
  EXPECT(v.node < -1, "a failed op_end left node %d", v.node);
  EXPECT(reflop_graph_output(g, v, REFLOP_F32, 2, shape) != 0, "graph_output took the error value");
  v.node = 0;
  EXPECT(reflop_op_end(777, &v) != 0 && v.node < -1, "op_end on no graph left node %d", v.node);
  reflop_graph_free(g);
}

static void graph_move() {
  reflop::Graph a;
  auto x = a.input(REFLOP_F32, {2});
  a.input(REFLOP_F32, {2});
  a.output(x, REFLOP_F32, {2});

  reflop::Graph b(std::move(a));
  EXPECT(b.inputs() == 2 && b.outputs() == 1, "moved-to graph has %d inputs, %d outputs", b.inputs(), b.outputs());
  EXPECT(a.inputs() == 0 && a.outputs() == 0 && a.raw() == 0, "moved-from graph kept its state");

  reflop::Graph c;
  reflop_graph old = c.raw();
  c = std::move(b);
  EXPECT(c.inputs() == 2 && c.outputs() == 1, "move-assigned graph has %d inputs, %d outputs", c.inputs(), c.outputs());
  EXPECT(b.raw() == 0, "move-assigned-from graph kept its handle");
  EXPECT(reflop_op_begin(old, "aten.neg.default") != 0, "move assignment leaked the graph it replaced");
}

static void clear_guard_needs_a_session() {
  EXPECT(reflop_clear_guard(777) != 0, "clear_guard on no session succeeded");
  EXPECT(says("invalid session"), "clear_guard: %s", reflop_last_error());
}

int main() {
  null_out();
  clear_guard_needs_a_session();
  bad_input_value();
  failed_op_end();
  graph_move();
  if (failures) return 1;
  std::puts("api: ok");
  return 0;
}
