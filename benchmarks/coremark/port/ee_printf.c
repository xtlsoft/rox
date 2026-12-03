/* Minimal freestanding printf for CoreMark: %s %c %d %u %x %ld %lu %lx %04x. */
#include <stdarg.h>

#include "core_portme.h"

static long write_bytes(const char *buf, unsigned long len) {
#ifdef __x86_64__
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(1L), "D"(1L), "S"(buf), "d"(len) : "rcx", "r11", "memory");
    return r;
#else
    register long x8 __asm__("x8") = 64; /* __NR_write */
    register long x0 __asm__("x0") = 1;
    register long x1 __asm__("x1") = (long)buf;
    register long x2 __asm__("x2") = (long)len;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
#endif
}

static void putc_buf(char *buf, int *len, char c) {
    if (*len >= 500) {
        write_bytes(buf, (unsigned long)*len);
        *len = 0;
    }
    buf[(*len)++] = c;
}

static void puts_buf(char *buf, int *len, const char *s) {
    while (*s) putc_buf(buf, len, *s++);
}

static void pad_buf(char *buf, int *len, char c, int count) {
    while (count-- > 0) putc_buf(buf, len, c);
}

static unsigned long utoa(unsigned long value, unsigned base, char *digits) {
    char tmp[32];
    unsigned long n = 0;
    if (value == 0) {
        digits[0] = '0';
        return 1;
    }
    while (value) {
        unsigned long d = value % base;
        tmp[n++] = (char)(d < 10 ? '0' + d : 'a' + (d - 10));
        value /= base;
    }
    for (unsigned long i = 0; i < n; i++) digits[i] = tmp[n - 1 - i];
    return n;
}

int ee_printf(const char *fmt, ...) {
    char out[512];
    int len = 0;
    va_list ap;
    va_start(ap, fmt);
    for (const char *p = fmt; *p; p++) {
        if (*p != '%') {
            putc_buf(out, &len, *p);
            continue;
        }
        p++;
        int zero = 0;
        int width = 0;
        while (*p == '0') {
            zero = 1;
            p++;
        }
        while (*p >= '0' && *p <= '9') {
            width = width * 10 + (*p - '0');
            p++;
        }
        int is_long = 0;
        if (*p == 'l') {
            is_long = 1;
            p++;
        }
        char conv = *p;
        if (conv == 's') {
            const char *s = va_arg(ap, const char *);
            if (!s) s = "(null)";
            puts_buf(out, &len, s);
            continue;
        }
        if (conv == 'c') {
            putc_buf(out, &len, (char)va_arg(ap, int));
            continue;
        }
        if (conv == '%') {
            putc_buf(out, &len, '%');
            continue;
        }
        unsigned long value;
        int negative = 0;
        if (conv == 'd') {
            long v = is_long ? va_arg(ap, long) : (long)va_arg(ap, int);
            if (v < 0) {
                negative = 1;
                value = (unsigned long)(-v);
            } else {
                value = (unsigned long)v;
            }
        } else if (conv == 'u' || conv == 'x') {
            value = is_long ? va_arg(ap, unsigned long) : (unsigned long)va_arg(ap, unsigned int);
        } else {
            putc_buf(out, &len, '%');
            putc_buf(out, &len, conv);
            continue;
        }
        char digits[32];
        unsigned long n = utoa(value, conv == 'x' ? 16 : 10, digits);
        int total = (int)n + (negative ? 1 : 0);
        if (width > total) pad_buf(out, &len, zero ? '0' : ' ', width - total);
        if (negative) putc_buf(out, &len, '-');
        for (unsigned long i = 0; i < n; i++) putc_buf(out, &len, digits[i]);
    }
    va_end(ap);
    if (len) write_bytes(out, (unsigned long)len);
    return len;
}
