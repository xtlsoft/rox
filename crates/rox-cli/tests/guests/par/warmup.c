// Many threads translating distinct code at the same time: every thread calls each of
// 4096 small functions, starting at a different one, and all must compute what one thread
// computes. usage: warmup [threads] [rounds]
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define F(n)                                                                  \
  __attribute__((noinline)) static unsigned long f##n(unsigned long x) {      \
    for (int i = 0; i < 3; i++) {                                             \
      x = x * (2 * (n) + 3) + (x >> (((n) % 13) + 1)) + (n);                  \
      if (x & (1ul << ((n) % 17))) x ^= 0x9e3779b97f4a7c15ul + (n);           \
    }                                                                         \
    return x;                                                                 \
  }
#define F4(n) F(n##0) F(n##1) F(n##2) F(n##3)
#define F16(n) F4(n##0) F4(n##1) F4(n##2) F4(n##3)
#define F64(n) F16(n##0) F16(n##1) F16(n##2) F16(n##3)
#define F256(n) F64(n##0) F64(n##1) F64(n##2) F64(n##3)
#define F1024(n) F256(n##0) F256(n##1) F256(n##2) F256(n##3)
F1024(10) F1024(11) F1024(12) F1024(13)

#define P(n) f##n,
#define P4(n) P(n##0) P(n##1) P(n##2) P(n##3)
#define P16(n) P4(n##0) P4(n##1) P4(n##2) P4(n##3)
#define P64(n) P16(n##0) P16(n##1) P16(n##2) P16(n##3)
#define P256(n) P64(n##0) P64(n##1) P64(n##2) P64(n##3)
#define P1024(n) P256(n##0) P256(n##1) P256(n##2) P256(n##3)
static unsigned long (*const table[])(unsigned long) = {P1024(10) P1024(11) P1024(12) P1024(13)};
enum { COUNT = sizeof table / sizeof table[0] };

static int rounds = 2;

// The sum is the same wherever the walk starts.
static unsigned long walk(unsigned first) {
  unsigned long sum = 0;
  for (int round = 0; round < rounds; round++)
    for (unsigned i = 0; i < COUNT; i++) {
      unsigned at = (first + i) % COUNT;
      sum += table[at](at + round);
    }
  return sum;
}

static void *worker(void *arg) { return (void *)walk((unsigned)(unsigned long)arg); }

int main(int argc, char **argv) {
  int threads = argc > 1 ? atoi(argv[1]) : 8;
  if (argc > 2) rounds = atoi(argv[2]);
  if (threads < 1 || threads > 64) return 2;
  pthread_t ids[64];
  for (int i = 0; i < threads; i++)
    if (pthread_create(&ids[i], 0, worker, (void *)(unsigned long)(i * (COUNT / threads) + i))) return 3;
  int bad = 0;
  unsigned long first = 0;
  for (int i = 0; i < threads; i++) {
    void *sum;
    pthread_join(ids[i], &sum);
    if (i == 0) first = (unsigned long)sum;
    bad += (unsigned long)sum != first;
  }
  bad += walk(7) != first;
  printf("functions=%d threads=%d bad=%d sum=%016lx\n", (int)COUNT, threads, bad, first);
  return bad != 0;
}
