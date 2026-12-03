/* libmvec SVE variants (tests/sve_gap.rs): GCC vectorises these loops into calls to glibc's
 * _ZGVsMxv_* routines, which use the indexed FMLA/FMUL, CMPHS and gather forms. Prints one
 * running hash per function; rox must match qemu-aarch64 -cpu max. */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#define N 1003
static double x[N], y[N]; static float xf[N], yf[N];
static uint64_t h = 1469598103934665603ull;
static void mixd(void){ for(int i=0;i<N;i++){uint64_t b; memcpy(&b,&y[i],8); h=(h^b)*1099511628211ull;} }
static void mixf(void){ for(int i=0;i<N;i++){uint32_t b; memcpy(&b,&yf[i],4); h=(h^b)*1099511628211ull;} }
#define D(f) __attribute__((noinline)) static void t_##f(void){ for(int i=0;i<N;i++) y[i]=f(x[i]); } 
#define F(f) __attribute__((noinline)) static void t_##f(void){ for(int i=0;i<N;i++) yf[i]=f(xf[i]); }
D(sin) D(cos) D(exp) D(log) D(tan) D(atan) D(exp2) D(log2) D(log10) D(asin) D(acos) D(sinh) D(cosh) D(tanh) D(expm1) D(log1p) D(cbrt) D(erf) D(exp10) D(asinh) D(atanh) D(acosh)
F(sinf) F(cosf) F(expf) F(logf) F(tanf) F(atanf) F(exp2f) F(log2f) F(log10f) F(asinf) F(acosf) F(sinhf) F(coshf) F(tanhf) F(expm1f) F(log1pf) F(cbrtf) F(erff) F(exp10f)
__attribute__((noinline)) static void t_pow(void){ for(int i=0;i<N;i++) y[i]=pow(x[i], x[(i+7)%N]); }
__attribute__((noinline)) static void t_atan2(void){ for(int i=0;i<N;i++) y[i]=atan2(x[i], x[(i+3)%N]); }
__attribute__((noinline)) static void t_powf(void){ for(int i=0;i<N;i++) yf[i]=powf(xf[i], xf[(i+7)%N]); }
#define RD(f) t_##f(); mixd(); printf("%s %016llx\n", #f, (unsigned long long)h);
#define RF(f) t_##f(); mixf(); printf("%s %016llx\n", #f, (unsigned long long)h);
int main(void){
  for(int i=0;i<N;i++){ x[i] = (i%97)/16.0 - 2.5 + i*1e-3; xf[i]=(float)x[i]; }
  RD(sin) RD(cos) RD(exp) RD(log) RD(tan) RD(atan) RD(exp2) RD(log2) RD(log10) RD(asin) RD(acos) RD(sinh) RD(cosh) RD(tanh) RD(expm1) RD(log1p) RD(cbrt) RD(erf) RD(exp10) RD(asinh) RD(atanh) RD(acosh) RD(pow) RD(atan2)
  RF(sinf) RF(cosf) RF(expf) RF(logf) RF(tanf) RF(atanf) RF(exp2f) RF(log2f) RF(log10f) RF(asinf) RF(acosf) RF(sinhf) RF(coshf) RF(tanhf) RF(expm1f) RF(log1pf) RF(cbrtf) RF(erff) RF(exp10f) RF(powf)
  return 0;
}
