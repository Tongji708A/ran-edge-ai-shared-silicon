#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <riscv_vector.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "common_oran_vec.h"
#include "f64_3gpp_bg_tables.h"
#include "d5_ldpc_abi.h"
#include "trained_weights.h"

enum { Z=384, K=22*Z, N=68*Z, E=42*Z, RE=E/8, B=K/8, BLOCK=384*1024,
       TILE=64, SAMPLES=400 };
typedef _Float16 half;
typedef struct { float yr, yi, hr, hi, nvar; } iq_t;
typedef struct { int k,m; const uint16_t *w,*b; const int8_t *w8; const float *sw,*bias; } layer_t;
#define LAYER(name,k,m) {k,m,name##_w16,name##_b16,name##_w8,name##_sw,name##_bias}
static const layer_t compact[] = {LAYER(compact_0,8,32), LAYER(compact_1,32,8)};
static const layer_t wide[] = {LAYER(wide_0,16,64), LAYER(wide_1,64,64), LAYER(wide_2,64,8)};
extern void rvv_dot_re(const half *, const half *, int, half *, size_t, int, size_t, float, half);
extern int d5_early_decode(const d5_ldpc_plan_t *, d5_ldpc_work_t *, const int8_t *, int, uint8_t *);

typedef struct {
    uint8_t tb[B], coded[E/8];
    iq_t iq[RE];
} replay_t;

typedef union {
    struct {
        int8_t q[RE*8];
        union { float x[RE*8]; float h[RE*32]; };
    } i8;
    struct {
        half x[RE*16];
        half tiles[2][TILE*64];
    } fp;
    _Alignas(128) uint8_t fec[240*1024];
} scratch_t;

typedef struct {
    replay_t replay;
    int8_t llr[N];
    uint8_t decoded[B];
    _Alignas(128) scratch_t scratch;
} work_t;

_Static_assert(sizeof(work_t) <= BLOCK, "TCM working set exceeds one block");

static uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}

static float uniform(uint64_t *s)
{
    return ((float)(f64_splitmix64(s) >> 40) + .5f) / 16777216.0f;
}

static void gaussian_pair(uint64_t *s,float *a,float *b)
{
    float r=sqrtf(-2.0f*logf(uniform(s)));
    float p=6.283185307179586f*uniform(s);
    *a=r*cosf(p); *b=r*sinf(p);
}

static int bit(const uint8_t *p, int n)
{
    return (p[n>>3]>>(7-(n&7)))&1;
}

static void generate(int snr_step,int cb,replay_t *r)
{
    uint64_t payload=0x20261121ULL+((uint64_t)cb<<22);
    uint64_t channel=0x6f20261121ULL+((uint64_t)cb<<32);
    for (int j=0;j<B-3;++j) r->tb[j]=(uint8_t)f64_splitmix64(&payload);
    uint32_t crc=f64_crc24a_ref_bitwise(r->tb,B-3);
    for(int j=0;j<3;++j) r->tb[B-3+j]=(uint8_t)(crc>>(16-8*j));
    uint8_t info[K], code[N];
    for(int j=0;j<K;++j) info[j]=bit(r->tb,j);
    if(f64_bg1_encode_bits(Z,info,code) || f64_bg1_check_syndrome(Z,code)) {
        fprintf(stderr,"invalid BG1 codeword at cb=%d\n",cb);
        exit(2);
    }
    const float norm=1.0f/sqrtf(170.0f);
    float power=0;
    for(int re=0;re<RE;++re) {
        int label=0;
        float s[8];
        for(int i=0;i<8;++i) {
            int b=code[2*Z+i*RE+re];
            label=(label<<1)|b;
            s[i]=1-2*b;
        }
        r->coded[re]=(uint8_t)label;
        float xr=s[0]*(8-s[2]*(4-s[4]*(2-s[6])))*norm;
        float xi=s[1]*(8-s[3]*(4-s[5]*(2-s[7])))*norm;
        float rr=xr*xr+xi*xi;
        float gain=1.0f/sqrtf(sqrtf(1+rr*rr/(1.5f*1.5f*1.5f*1.5f)));
        float phase=.38f*rr/(1+.50f*rr);
        float c=cosf(phase), si=sinf(phase);
        r->iq[re].yr=gain*(xr*c-xi*si);
        r->iq[re].yi=gain*(xi*c+xr*si);
        power+=rr*gain*gain;
    }
    float var=(power/RE)*powf(10.0f,-snr_step/20.0f);
    float sigma=sqrtf(var*.5f);
    float pilot_amp=1.0f/sqrtf(sqrtf(1+1.0f/(1.5f*1.5f*1.5f*1.5f)));
    float hstd=sqrtf(1.0f/26.0f);
    for(int re=0;re<RE;++re) {
        float hr,hi,pr,unused,nr,ni;
        gaussian_pair(&channel,&hr,&hi);
        gaussian_pair(&channel,&pr,&unused);
        gaussian_pair(&channel,&nr,&ni);
        hr=sqrtf(12.0f/13.0f)+hr*hstd;
        hi=hi*hstd;
        float theta=.38f/1.5f+.018f*pr, c=cosf(theta), s=sinf(theta);
        iq_t *q=&r->iq[re];
        float pa_r=q->yr, pa_i=q->yi;
        *q=(iq_t){hr*pa_r-hi*pa_i+sigma*nr, hr*pa_i+hi*pa_r+sigma*ni,
                  pilot_amp*(hr*c-hi*s),pilot_amp*(hi*c+hr*s),var};
    }
}

static void feature(iq_t x,int width,float *f)
{
    const float norm=1.0f/sqrtf(170.0f);
    float h2=fmaxf(x.hr*x.hr+x.hi*x.hi,1e-4f);
    float r=(x.yr*x.hr+x.yi*x.hi)/h2, i=(x.yi*x.hr-x.yr*x.hi)/h2;
    float n=fmaxf(x.nvar/h2,1e-4f);
    float u=r*r+i*i, ar=fabsf(r), ai=fabsf(i);
    float fr=4*norm-fabsf(ar-8*norm), fi=4*norm-fabsf(ai-8*norm);
    f[0]=r; f[1]=i; f[2]=fr; f[3]=fi; f[4]=u;
    f[5]=r*u; f[6]=i*u; f[7]=fminf(8,fmaxf(.1f,.05f/n));
    if(width==16) {
        float a=sqrtf(u+1e-6f);
        f[8]=a; f[9]=a*u; f[10]=8*norm-ar; f[11]=8*norm-ai;
        f[12]=2*norm-fabsf(fr); f[13]=2*norm-fabsf(fi); f[14]=sqrtf(h2); f[15]=r*i;
    }
}

static long put_llr(work_t *w,int re,int q,float x)
{
    int val=(int)lrintf(fminf(127,fmaxf(-127,5.0f*x)));
    w->llr[2*Z+q*RE+re]=(int8_t)val;
    return (x<0)!=bit(w->replay.coded,8*re+q);
}

static long maxlog(work_t *w)
{
    long errors=0;
    const float norm=1.0f/sqrtf(170.0f);
    for(int re=0;re<RE;++re) {
        float f[8];
        for(int j=0;j<8;++j) f[j]=w->scratch.i8.x[j*RE+re];
        float s=f[7];
        float vals[]={f[0],f[1],8*norm-fabsf(f[0]),8*norm-fabsf(f[1]),f[2],f[3],
                      2*norm-fabsf(f[2]),2*norm-fabsf(f[3])};
        for(int q=0;q<8;++q) errors+=put_llr(w,re,q,vals[q]*s);
    }
    return errors;
}

static void make_features(work_t *w,int mode)
{
    int width=mode==3?16:8;
    for(int re=0;re<RE;++re) {
        float f[16];
        iq_t iq=w->replay.iq[re];
        feature(iq,width,f);
        if(mode==0) {
            float h2=fmaxf(iq.hr*iq.hr+iq.hi*iq.hi,1e-4f);
            f[7]=(4/sqrtf(170.0f))/fmaxf(iq.nvar/h2,1e-4f);
        }
        for(int j=0;j<width;++j) {
            if(mode==0 || mode==2) w->scratch.i8.x[j*RE+re]=f[j];
            else w->scratch.fp.x[j*RE+re]=(half)f[j];
        }
    }
}

static long fp16_demap(work_t *w,int mode)
{
    const layer_t *layers=mode==3?wide:compact;
    int count=mode==3?3:2;
    long errors=0;
    for(int r=0;r<RE;r+=TILE) {
        size_t n=RE-r<TILE ? RE-r : TILE;
        const half *x=w->scratch.fp.x+r;
        int stride=RE;
        half *y=NULL;
        for(int l=0;l<count;++l) {
            const layer_t *a=layers+l;
            y=w->scratch.fp.tiles[l&1];
            for(int j=0;j<a->m;++j) {
                half b;
                memcpy(&b,a->b+j,sizeof(b));
                rvv_dot_re(x,(const half *)a->w+j*a->k,a->k,y+j*TILE,stride*sizeof(half),
                           l+1<count,n,(float)b,(half)0);
            }
            x=y;
            stride=TILE;
        }
        for(int q=0;q<8;++q)
            for(size_t i=0;i<n;++i)
                errors+=put_llr(w,r+(int)i,q,(float)y[q*TILE+i]);
    }
    return errors;
}

static float scale(const float *x, size_t n)
{
    float m=0;
    for(size_t i=0;i<n;++i) m=fmaxf(m,fabsf(x[i]));
    return m/127+1e-8f;
}

static int8_t quant(float x,float s)
{
    return (int8_t)lrintf(fminf(127,fmaxf(-127,x/s)));
}

static long int8_demap(work_t *w,float *sx,float *sh)
{
    float *x=w->scratch.i8.x,*h=w->scratch.i8.h;
    int8_t *q=w->scratch.i8.q;
    *sx=scale(x,8*RE);
    for(int i=0;i<8*RE;++i) q[i]=quant(x[i],*sx);
    for(int j=0;j<32;++j) {
        float s=(*sx)*compact[0].sw[j];
        for(int re=0;re<RE;++re) {
            int32_t z=0;
            for(int k=0;k<8;++k) z+=(int32_t)q[k*RE+re]*compact[0].w8[j*8+k];
            h[j*RE+re]=fmaxf(0,z*s+compact[0].bias[j]);
        }
    }
    *sh=scale(h,32*RE);
    int8_t qh[32];
    long errors=0;
    for(int re=0;re<RE;++re) {
        for(int k=0;k<32;++k) qh[k]=quant(h[k*RE+re],*sh);
        for(int j=0;j<8;++j) {
            int32_t z=0;
            for(int k=0;k<32;++k) z+=(int32_t)qh[k]*compact[1].w8[j*32+k];
            errors+=put_llr(w,re,j,z*((*sh)*compact[1].sw[j])+compact[1].bias[j]);
        }
    }
    return errors;
}

int main(int argc,char **argv)
{
    if(argc!=3) return 2;
    int s0=atoi(argv[1]),s1=atoi(argv[2]);
    if(s0<34 || s1>40 || s0>s1) return 2;
    if(sched_getcpu()!=8) return 3;
    unsigned long vlenb;
    asm volatile("csrr %0,vlenb" : "=r"(vlenb));
    if(vlenb!=128) return 3;
    int fd=open("/dev/tcm",O_RDWR);
    if(fd<0) return 4;
    work_t *w=mmap(NULL,BLOCK,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    close(fd);
    if(w==MAP_FAILED) return 5;
    d5_ldpc_plan_t plan;
    if(d5_ldpc_plan_init(&plan,Z,1) || d5_work_bytes(Z)>sizeof(w->scratch.fec)) return 6;
    d5_ldpc_work_t decoder;
    d5_bind_work_mem(&decoder,Z,w->scratch.fec);
    printf("snr2,cb,mode,cap,iterations,uncoded_errors,crc_pass,correct,feat_ns,demap_ns,fec_ns,crc_ns,total_ns,int8_input_scale,int8_hidden_scale\n");
    fflush(stdout);
    for(int snr=s0;snr<=s1;++snr) {
        char iqpath[40];
        snprintf(iqpath,sizeof(iqpath),"iq_snr_x2_%d.bin",snr);
        FILE *iq=fopen(iqpath,"wb");
        if(!iq) { perror(iqpath); return 7; }
        for(int cb=-6;cb<SAMPLES;++cb) {
            generate(snr,cb<0?-cb+SAMPLES:cb,&w->replay);
            if(cb>=0 && fwrite(&w->replay,sizeof(w->replay),1,iq)!=1) return 8;
            for(int j=0;j<8;++j) {
                int arm=(j+((cb+8)%8))%8, mode=arm%4, cap=(arm<4?8:12);
                memset(w->llr,0,N);
                float sx=0,sh=0;
                uint64_t begin=now_ns();
                make_features(w,mode);
                uint64_t tf=now_ns();
                long biterr=mode==0 ? maxlog(w) : mode==2 ? int8_demap(w,&sx,&sh) : fp16_demap(w,mode);
                uint64_t td=now_ns();
                int it=d5_early_decode(&plan,&decoder,w->llr,cap,w->decoded);
                uint64_t tl=now_ns();
                if(it<1 || it>cap) return 9;
                int pass=f64_crc24a_ref_bitwise(w->decoded,B)==0;
                uint64_t te=now_ns();
                int correct=memcmp(w->decoded,w->replay.tb,B)==0;
                if(cb>=0) {
                    printf("%d,%d,%d,%d,%d,%ld,%d,%d,%lu,%lu,%lu,%lu,%lu,%.9g,%.9g\n",
                           snr,cb,mode,cap,it,biterr,pass,correct,tf-begin,td-tf,tl-td,te-tl,te-begin,sx,sh);
                }
            }
        }
        if(fclose(iq)) return 10;
        fflush(stdout);
    }
    return 0;
}
