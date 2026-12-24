// SPDX-License-Identifier: Apache-2.0
//
// A failed reflop.guard and reflop_clear_guard, against your default paired
// server (make check). After the failure the session refuses device work;
// after reflop_clear_guard it runs again with the tensors it had (GH#395).
//   test_guard [auto|cuda|cpu]
#include <cstdio>
#include <string>

#include "reflop.hpp"

static int failures;
#define EXPECT(c, ...) do { if (!(c)) { std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); failures++; } } while (0)

template <typename F> static std::string error_of(F f) {
  try { f(); } catch (const reflop::Error &e) { return e.what(); }
  return "no error";
}

static bool has(const std::string &s, const char *what) { return s.find(what) != std::string::npos; }

int main(int argc, char **argv) try {
  reflop::Session s(nullptr, argc > 1 ? argv[1] : "auto");
  s.clear_guard();  // no guard failed: nothing to do

  auto x = s.upload(std::vector<float>{1, 2, 3}, {3});
  auto one = s.upload(std::vector<int64_t>{1}, {1});
  auto two = s.upload(std::vector<int64_t>{2}, {1});

  reflop::Graph g;
  auto gx = g.input(REFLOP_F32, {3});
  auto p = g.input(REFLOP_I64, {1});
  auto q = g.input(REFLOP_I64, {1});
  g.op("reflop.guard.default").tensor(p).tensor(q).end();
  g.output(g.op("aten.neg.default").tensor(gx).end(), REFLOP_F32, {3});

  std::string e = error_of([&] { s.run(g, {x, one, two}); });
  EXPECT(has(e, "ERROR_GUARD_FAILED"), "a guard on 1 and 2: %s", e.c_str());
  e = error_of([&] { s.run(g, {x, one, one}); });
  EXPECT(has(e, "ERROR_GUARD_FENCED"), "an execute behind the failed guard: %s", e.c_str());
  e = error_of([&] { s.fetch<float>(x); });
  EXPECT(has(e, "ERROR_GUARD_FENCED"), "a fetch behind the failed guard: %s", e.c_str());

  s.clear_guard();
  std::vector<float> got = s.fetch<float>(s.run(g, {x, one, one})[0]);
  EXPECT((got == std::vector<float>{-1, -2, -3}), "wrong values after clear_guard");
  got = s.fetch<float>(x);
  EXPECT((got == std::vector<float>{1, 2, 3}), "the input changed");

  if (failures) return 1;
  std::puts("guard: ok");
  return 0;
} catch (const reflop::Error &e) {
  std::fprintf(stderr, "guard: %s\n", e.what());
  return 1;
}
