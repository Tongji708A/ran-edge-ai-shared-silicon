#define _GNU_SOURCE
#include <asm/prctl.h>
#include <cpuid.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum {M=16,N=16,MAXK=128,SAMPLES=2000};
struct tilecfg {
    uint8_t palette,start,zero[14];
    uint16_t colsb[16];
    uint8_t rows[16];
};
typedef struct {
    uint16_t a[M][MAXK], b[MAXK][N], packed[4][16][2*N];
    float ref[M][N], out[M][N];
} args_t;
static uint32_t state;

static float next(void)
{
    state^=state<<13; state^=state>>17; state^=state<<5;
    return ((int)(state%63)-31)/16.0f;
}
static uint16_t bits(float f,int bf16)
{
    if(bf16){ uint32_t b; memcpy(&b,&f,4);return b>>16; }
    _Float16 h=(_Float16)f;
    uint16_t b;
    memcpy(&b,&h,2);
    return b;
}
static void init(args_t *d,int k,int bf16)
{
    state=0x20261121;
    float a[M][MAXK],b[MAXK][N];
    for(int i=0;i<M;++i) for(int j=0;j<MAXK;++j) {
        a[i][j]=next(); d->a[i][j]=bits(a[i][j],bf16);
    }
    for(int i=0;i<MAXK;++i) for(int j=0;j<N;++j){
        b[i][j]=next(); d->b[i][j]=bits(b[i][j],bf16);
        d->packed[i/32][(i%32)/2][2*j+i%2]=d->b[i][j];
    }
    for(int i=0;i<M;++i) for(int j=0;j<N;++j){
        double accum=0;
        for(int u=0;u<k;++u) accum+=(double)a[i][u]*b[u][j];
        d->ref[i][j]=(float)accum;
    }
}

__attribute__((noinline))
static void vector_fp16(args_t *d,int k)
{
    for(int i=0;i<M;++i){
        __m512 acc=_mm512_setzero_ps();
        for(int u=0;u<k;++u) {
            _Float16 a;
            memcpy(&a,&d->a[i][u],2);
            __m512 w=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)d->b[u]));
            acc=_mm512_fmadd_ps(_mm512_set1_ps((float)a),w,acc);
        }
        _mm512_storeu_ps(d->out[i],acc);
    }
}

__attribute__((noinline))
static void vector_bf16(args_t *d,int k)
{
    for(int i=0;i<M;++i) {
        __m512 acc=_mm512_setzero_ps();
        for(int u=0;u<k;u+=2) {
            uint32_t a;
            memcpy(&a,&d->a[i][u],4);
            __m512bh x=(__m512bh)_mm512_set1_epi32((int)a);
            __m512bh y=(__m512bh)_mm512_loadu_si512(d->packed[u/32][(u%32)/2]);
            acc=_mm512_dpbf16_ps(acc,x,y);
        }
        _mm512_storeu_ps(d->out[i],acc);
    }
}

__attribute__((noinline))
static void amx(args_t *d,int k,int bf16)
{
    _tile_zero(0);
    for(int u=0;u<k;u+=32) {
        _tile_loadd(1,&d->a[0][u],sizeof(d->a[0]));
        _tile_loadd(2,d->packed[u/32],sizeof(d->packed[0][0]));
        if(bf16) _tile_dpbf16ps(0,1,2);
        else _tile_dpfp16ps(0,1,2);
    }
    _tile_stored(0,d->out,sizeof(d->out[0]));
}

static uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static int cmp(const void *a,const void *b)
{
    uint64_t x=*(const uint64_t *)a,y=*(const uint64_t *)b;
    return (x>y)-(x<y);
}
static float validate(const args_t *data)
{
    float err=0;
    for(int m=0;m<M;++m) for(int n=0;n<N;++n)
        err=fmaxf(err,fabsf(data->out[m][n]-data->ref[m][n]));
    return err;
}
int main(void)
{
    unsigned a,b,c,d;
    __cpuid_count(7,1,a,b,c,d);
    if(!(a&(1u<<21)) || syscall(SYS_arch_prctl,ARCH_REQ_XCOMP_PERM,18)) return 2;
    const int ks[]={4,8,12,16,24,32,64,128};
    printf("type,K,arm,samples,p50_ns,p95_ns,p99_ns,max_ns,max_abs_error\n");
    for(int bf16=0;bf16<=1;++bf16) for(int ki=0;ki<8;++ki){
        int k=ks[ki], tile_k=k<32?k:32;
        _Alignas(64) struct tilecfg tc={.palette=1};
        tc.rows[0]=tc.rows[1]=M;
        tc.rows[2]=tile_k/2;
        tc.colsb[0]=tc.colsb[2]=N*4;
        tc.colsb[1]=tile_k*2;
        _tile_loadconfig(&tc);
        _Alignas(64) args_t data;
        init(&data,k,bf16);
        uint64_t t[2][SAMPLES];
        float err[2]={0};
        for(int s=-80;s<SAMPLES;++s){
            for(int i=0;i<2;++i){
                int arm=(s+i)&1;
                uint64_t begin=now_ns();
                if(arm) amx(&data,k,bf16);
                else if(bf16) vector_bf16(&data,k);
                else vector_fp16(&data,k);
                uint64_t elapsed=now_ns()-begin;
                if(s>=0) t[arm][s]=elapsed;
                if(s==-1 || s==SAMPLES-1) err[arm]=fmaxf(err[arm],validate(&data));
            }
        }
        _tile_release();
        for(int arm=0;arm<2;++arm){
            qsort(t[arm],SAMPLES,sizeof(uint64_t),cmp);
            printf("%s,%d,%s,%d,%lu,%lu,%lu,%lu,%.9g\n",bf16?"BF16":"FP16",k,arm?"amx":"avx512",
                   SAMPLES,t[arm][999],t[arm][1899],t[arm][1979],t[arm][1999],err[arm]);
            if(err[arm]!=0) return 3;
        }
    }
    return 0;
}