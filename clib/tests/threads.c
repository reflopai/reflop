/* SPDX-License-Identifier: Apache-2.0
 *
 * A graph builder may be used from several threads: calls on it are
 * serialized. Threads adding inputs to one graph at once used to race in
 * the builder, giving two inputs the same index or losing one. Runs
 * without a server.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#include "reflop.h"

#define THREADS 8
#define PER_THREAD 2000

static reflop_graph g;
static uint32_t got[THREADS][PER_THREAD];
static int bad;

static void *add_inputs(void *arg) {
  uint32_t *out = arg;
  const int64_t shape[] = {4};
  for (int i = 0; i < PER_THREAD; i++) {
    reflop_value v = reflop_graph_input(g, REFLOP_F32, 1, shape);
    if (v.node != -1) __atomic_add_fetch(&bad, 1, __ATOMIC_RELAXED);
    out[i] = v.index;
  }
  return NULL;
}

int main(void) {
  g = reflop_graph_new();
  pthread_t t[THREADS];
  for (int i = 0; i < THREADS; i++) pthread_create(&t[i], NULL, add_inputs, got[i]);
  for (int i = 0; i < THREADS; i++) pthread_join(t[i], NULL);

  static unsigned char seen[THREADS * PER_THREAD];
  int failures = bad;
  for (int i = 0; i < THREADS; i++)
    for (int j = 0; j < PER_THREAD; j++) {
      uint32_t x = got[i][j];
      if (x >= THREADS * PER_THREAD || seen[x]++) failures++;
    }
  reflop_graph_free(g);
  if (failures) {
    fprintf(stderr, "threads: %d inputs got a bad or repeated index\n", failures);
    return 1;
  }
  puts("threads: ok");
  return 0;
}
