/* SMOV (every W/X lane form) and vector FABS/FNEG (H/S/D, Q=0/1) over NaN, Inf, +-0 and
   sign-boundary patterns, folded into one FNV hash. T1 used to step SMOV and vector FABS/FNEG
   through the interpreter (~40 ns each), which made GCC 13 builds of cpuscore dot16/sqrtdiv 100x
   slower; tests/simd_lane_sign.rs checks the hash against qemu on interp, t1 and t2. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
typedef uint8_t v16 __attribute__((vector_size(16)));
static uint64_t h=1469598103934665603ull;
static void mixv(v16 v){unsigned char b[16];memcpy(b,&v,16);for(int i=0;i<16;i++){h^=b[i];h*=1099511628211ull;}}
static void mixx(uint64_t x){for(int i=0;i<8;i++){h^=(x>>(8*i))&0xff;h*=1099511628211ull;}}
#define V1(ins) { v16 d; __asm__ volatile("movi v9.16b,#0xAA\n mov v9.16b,%1.16b\n " ins " v9, %1\n mov %0.16b, v9.16b":"=w"(d):"w"(a):"v9"); mixv(d);} 
int main(){
  uint64_t pats[][2]={{0x8000000000000000ull,0x7ff8000000000001ull},{0xffc00001ffffffffull,0x0000000180000000ull},{0x7f800000ff800000ull,0x8001000100008000ull},{0xfffffffffffffffeull,0x123456789abcdef0ull},{0x7c00fc007e01fe01ull,0x0001800000008000ull}};
  for(int p=0;p<5;p++){
    v16 a; memcpy(&a,pats[p],16);
#define T(ins) { v16 d; __asm__ volatile("movi %0.16b,#0xAA\n " ins :"=&w"(d):"w"(a)); mixv(d);}
    T("fneg %0.4s, %1.4s") T("fneg %0.2s, %1.2s") T("fneg %0.2d, %1.2d") T("fabs %0.4s, %1.4s") T("fabs %0.2s, %1.2s") T("fabs %0.2d, %1.2d")
    T("fneg %0.8h, %1.8h") T("fneg %0.4h, %1.4h") T("fabs %0.8h, %1.8h") T("fabs %0.4h, %1.4h")
#define S(ins) { uint64_t r=0x5555555555555555ull; __asm__ volatile(ins :"+r"(r):"w"(a)); mixx(r);}
    S("smov %w0, %1.b[0]") S("smov %w0, %1.b[15]") S("smov %w0, %1.h[3]") S("smov %w0, %1.h[7]")
    S("smov %x0, %1.b[7]") S("smov %x0, %1.h[4]") S("smov %x0, %1.s[1]") S("smov %x0, %1.s[3]") S("smov %x0, %1.s[0]")
    S("umov %w0, %1.h[7]") S("umov %w0, %1.b[9]")
  }
  printf("%016llx\n",(unsigned long long)h); return 0;
}
