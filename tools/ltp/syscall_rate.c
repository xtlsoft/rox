// SPDX-License-Identifier: MIT
/*
 * syscall_rate: a small static aarch64 guest used by tools/ltp.sh to compare
 * guest syscall throughput under qemu-aarch64, rox T0 and rox T1.
 *
 * Every loop counts guest syscall entries (not wall-clock iterations):
 *   getpid        1 syscall per iteration
 *   pipe-pingpong 2 syscalls per iteration (write + read)
 *   openat-close  2 syscalls per iteration (openat + close)
 *   mmap-munmap   2 syscalls per iteration (mmap + munmap)
 *
 * Output is machine-readable: "RATE <name> <calls> <seconds> <calls/s>".
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static double now_s(void)
{
	struct timespec ts;

	if (clock_gettime(CLOCK_MONOTONIC, &ts))
		return -1.0;
	return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void report(const char *name, unsigned long calls, double start)
{
	double end = now_s();
	double secs = end - start;

	if (secs <= 0.0)
		secs = 1e-9;
	printf("RATE %s %lu %.6f %.0f\n", name, calls, secs, (double)calls / secs);
}

int main(int argc, char **argv)
{
	unsigned long scale = 1;
	unsigned long i, calls;
	double t0;
	volatile pid_t sink = 0;
	int pfd[2];
	int fd;

	setvbuf(stdout, NULL, _IONBF, 0);

	if (argc > 1)
		scale = strtoul(argv[1], NULL, 10);
	if (!scale)
		scale = 1;

	t0 = now_s();
	for (i = 0; i < 100000UL * scale; i++)
		sink = getpid();
	report("getpid", 100000UL * scale, t0);

	if (pipe(pfd)) {
		perror("pipe");
		return 1;
	}
	t0 = now_s();
	for (i = 0; i < 20000UL * scale; i++) {
		char c = (char)i;

		if (write(pfd[1], &c, 1) != 1 || read(pfd[0], &c, 1) != 1) {
			perror("pipe pingpong");
			return 1;
		}
	}
	report("pipe-pingpong", 40000UL * scale, t0);
	close(pfd[0]);
	close(pfd[1]);

	fd = open("rate.dat", O_CREAT | O_RDWR | O_TRUNC, 0600);
	if (fd < 0) {
		perror("open rate.dat");
		return 1;
	}
	close(fd);
	t0 = now_s();
	for (i = 0; i < 5000UL * scale; i++) {
		fd = openat(AT_FDCWD, "rate.dat", O_RDONLY);
		if (fd < 0) {
			perror("openat");
			return 1;
		}
		close(fd);
	}
	report("openat-close", 10000UL * scale, t0);

	t0 = now_s();
	for (i = 0; i < 5000UL * scale; i++) {
		void *p = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
			       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

		if (p == MAP_FAILED) {
			perror("mmap");
			return 1;
		}
		munmap(p, 4096);
	}
	report("mmap-munmap", 10000UL * scale, t0);

	printf("NOTE sink=%ld\n", (long)sink);
	return 0;
}
