/* A small stack-bytecode interpreter with switch dispatch, running a sieve and an arithmetic
 * loop. Exercises indirect branches (the switch jump table), loads and stores to the VM stack. */
#include "bench.h"

enum op { PUSH, LOAD, STORE, ADD, SUB, MUL, AND, LT, JZ, JMP, LOADI, STOREI, DUP, POP, HALT };

typedef struct {
    uint8_t op;
    int32_t arg;
} insn;

static int64_t run(const insn *code, int64_t *vars, int64_t *mem) {
    int64_t stack[64];
    int sp = 0;
    int pc = 0;
    for (;;) {
        const insn in = code[pc++];
        switch (in.op) {
        case PUSH: stack[sp++] = in.arg; break;
        case LOAD: stack[sp++] = vars[in.arg]; break;
        case STORE: vars[in.arg] = stack[--sp]; break;
        case ADD: sp--; stack[sp - 1] += stack[sp]; break;
        case SUB: sp--; stack[sp - 1] -= stack[sp]; break;
        case MUL: sp--; stack[sp - 1] *= stack[sp]; break;
        case AND: sp--; stack[sp - 1] &= stack[sp]; break;
        case LT: sp--; stack[sp - 1] = stack[sp - 1] < stack[sp]; break;
        case JZ: if (stack[--sp] == 0) pc = in.arg; break;
        case JMP: pc = in.arg; break;
        case LOADI: stack[sp - 1] = mem[stack[sp - 1]]; break;
        case STOREI: sp -= 2; mem[stack[sp + 1]] = stack[sp]; break;
        case DUP: stack[sp] = stack[sp - 1]; sp++; break;
        case POP: sp--; break;
        case HALT: return sp ? stack[sp - 1] : vars[0];
        }
    }
}

int main(int argc, char **argv) {
    long rounds = bench_scale(argc, argv, 100);
    enum { N = 20000 };
    int64_t *mem = malloc(N * sizeof(int64_t));
    /* vars: 0 = count, 1 = i, 2 = j, 3 = acc */
    const insn sieve[] = {
        /* for i in 0..N: mem[i] = 1 */
        {PUSH, 0}, {STORE, 1},
        /* 2 */ {LOAD, 1}, {PUSH, N}, {LT, 0}, {JZ, 14},
        {PUSH, 1}, {LOAD, 1}, {STOREI, 0},
        {LOAD, 1}, {PUSH, 1}, {ADD, 0}, {STORE, 1},
        /* 13 */ {JMP, 2},
        /* 14: i = 2 */ {PUSH, 2}, {STORE, 1},
        /* 16 */ {LOAD, 1}, {PUSH, N}, {LT, 0}, {JZ, 48},
        {LOAD, 1}, {LOADI, 0}, {JZ, 43},
        /* prime: count++, j = i + i */
        {LOAD, 0}, {PUSH, 1}, {ADD, 0}, {STORE, 0},
        {LOAD, 1}, {DUP, 0}, {ADD, 0}, {STORE, 2},
        /* 31 */ {LOAD, 2}, {PUSH, N}, {LT, 0}, {JZ, 43},
        {PUSH, 0}, {LOAD, 2}, {STOREI, 0},
        {LOAD, 2}, {LOAD, 1}, {ADD, 0}, {STORE, 2}, {JMP, 31},
        /* 43: i++ */ {LOAD, 1}, {PUSH, 1}, {ADD, 0}, {STORE, 1}, {JMP, 16},
        /* 48 */ {HALT, 0},
    };
    const insn arith[] = {
        /* acc = 1; for i in 0..50000: acc = (acc * 31 + i) & 0xffffff */
        {PUSH, 1}, {STORE, 3}, {PUSH, 0}, {STORE, 1},
        /* 4 */ {LOAD, 1}, {PUSH, 50000}, {LT, 0}, {JZ, 22},
        {LOAD, 3}, {PUSH, 31}, {MUL, 0}, {LOAD, 1}, {ADD, 0}, {PUSH, 0xffffff}, {AND, 0},
        {STORE, 3}, {LOAD, 1}, {PUSH, 1}, {ADD, 0}, {STORE, 1}, {JMP, 4}, {POP, 0},
        /* 22 */ {LOAD, 3}, {HALT, 0},
    };
    uint64_t sum = 0;
    for (long r = 0; r < rounds; r++) {
        int64_t vars[4] = {0, 0, 0, 0};
        int64_t primes = run(sieve, vars, mem);
        int64_t vars2[4] = {0, 0, 0, r};
        int64_t acc = run(arith, vars2, mem);
        sum = bench_mix(sum, (uint64_t)primes);
        sum = bench_mix(sum, (uint64_t)acc);
    }
    bench_report("interp", sum);
    return 0;
}
