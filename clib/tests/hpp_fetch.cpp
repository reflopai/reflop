// SPDX-License-Identifier: Apache-2.0
//
// Session::fetch<T> against a stub reflop_fetch (no libreflop, no server).
// The size comes from the server: a size that is not a whole number of T, or
// one that changes between the size query and the fetch, must throw and
// never write past the vector (it used to pass the reported size as cap).
#include <cstdio>
#include <cstring>

#include "reflop.hpp"

static int failures;
#define EXPECT(c, ...) do { if (!(c)) { std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); failures++; } } while (0)

namespace {
// handle byte 0 picks the case: {size reported by the query, size of the data}
struct Case { size_t query, data; };
const Case cases[] = {{16, 16}, {12, 12}, {16, 8}, {16, 24}};
size_t last_cap;
}  // namespace

extern "C" {
const char *reflop_last_error(void) { return "stub error"; }
int reflop_connect(const char *, const char *, reflop_session *out) { *out = 1; return 0; }
int reflop_close(reflop_session) { return 0; }
int reflop_fetch(reflop_session, reflop_handle h, void *buf, size_t cap, size_t *nbytes) {
  const Case &c = cases[h.bytes[0]];
  if (buf == nullptr) { *nbytes = c.query; return 0; }
  last_cap = cap;
  *nbytes = c.data;
  if (c.data > cap) return REFLOP_ERANGE;
  // Only the well-formed case gets data: a wrong cap must show up as a failed
  // check below, not as heap corruption in the test itself.
  if (h.bytes[0] == 0) std::memset(buf, 0x3f, c.data);
  return 0;
}
}

static reflop_handle handle(uint8_t i) { reflop_handle h{}; h.bytes[0] = i; return h; }

template <typename F> static bool throws(F f) {
  try { f(); } catch (const reflop::Error &) { return true; }
  return false;
}

int main() {
  reflop::Session s;
  std::vector<double> ok = s.fetch<double>(handle(0));
  EXPECT(ok.size() == 2, "16 bytes gave %zu doubles", ok.size());
  EXPECT(last_cap == 16, "cap %zu for a 16-byte vector", last_cap);

  last_cap = 0;
  EXPECT(throws([&] { s.fetch<double>(handle(1)); }), "12 bytes as doubles did not throw");
  EXPECT(last_cap == 0, "fetched 12 bytes into a vector of 8 (cap %zu)", last_cap);
  std::vector<float> f = s.fetch<float>(handle(1));
  EXPECT(f.size() == 3, "12 bytes gave %zu floats", f.size());

  EXPECT(throws([&] { s.fetch<double>(handle(2)); }), "a tensor that shrank did not throw");
  EXPECT(throws([&] { s.fetch<double>(handle(3)); }), "a tensor that grew did not throw");
  EXPECT(last_cap == 16, "cap %zu for a 16-byte vector", last_cap);

  if (failures) return 1;
  std::puts("hpp_fetch: ok");
  return 0;
}
