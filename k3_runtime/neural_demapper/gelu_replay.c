#define main full_replay_main
#include "closed_loop.c"
#undef main

static float gelu_lookup[513];

static float gelu_exact(float x)
{
    return .5f*x*erfcf(-x*.7071067811865475f);
}

static float gelu_poly(float x)
{
    if(x<-3.0f) return 0;
    if(x>3.0f) return x;
    float u=x*x;
    /* Odd Taylor polynomial for Phi(x) about zero, clipped outside [-3,3]. */
    static const float coefficients[] = {
        1, -1.0f/6, 1.0f/40, -1.0f/336, 1.0f/3456,
        -1.0f/42240, 1.0f/599040, -1.0f/9676800, 1.0f/175472640, -1.0f/3530096640
    };
    float c=coefficients[9];
    for(int k=8;k>=0;--k) c=c*u+coefficients[k];
    c*=.3989422804014327f;
    return x*fmaxf(0,fminf(1,.5f+x*c));
}

static float gelu_lut(float x)
{
    if(x<=-8) return 0;
    if(x>=8) return x;
    float p=(x+8)*32;
    int i=(int)p;
    if(i>=512) return gelu_lookup[512];
    return gelu_lookup[i]+(p-i)*(gelu_lookup[i+1]-gelu_lookup[i]);
}

typedef struct {
    uint64_t act_ns;
    uint32_t values;
    double maxerr,sse;
} approx_metrics_t;

static long compact_gelu(work_t *w,int mode,approx_metrics_t *m,int collect)
{
    long errors=0;
    for(int r=0;r<RE;r+=TILE) {
        size_t n=RE-r<TILE ? RE-r : TILE;
        half *hidden=w->scratch.fp.tiles[0],*out=w->scratch.fp.tiles[1];
        for(int l=0;l<2;++l) {
            const layer_t *a=compact+l;
            for(int j=0;j<a->m;++j) {
                half b;
                memcpy(&b,a->b+j,sizeof(b));
                rvv_dot_re(l?hidden:w->scratch.fp.x+r,(const half *)a->w+j*a->k,a->k,
                           (l?out:hidden)+j*TILE,(l?TILE:RE)*sizeof(half),0,n,(float)b,(half)0);
            }
            if(l==0){
                uint64_t t=now_ns();
                for(int j=0;j<a->m;++j)
                    for(size_t i=0;i<n;++i) {
                        size_t idx=j*TILE+i;
                        float x=(float)hidden[idx];
                        float y=mode==0?gelu_exact(x):mode==1?gelu_poly(x):gelu_lut(x);
                        if(collect) {
                            double err=fabs((double)y-gelu_exact(x));
                            m->maxerr=fmax(m->maxerr,err);
                            m->sse+=err*err;
                            ++m->values;
                        }
                        hidden[idx]=(half)y;
                    }
                m->act_ns+=now_ns()-t;
            }
        }
        for(int q=0;q<8;++q) for(size_t i=0;i<n;++i)
            errors+=put_llr(w,r+(int)i,q,(float)out[q*TILE+i]);
    }
    return errors;
}

int main(void)
{
    if(sched_getcpu()!=8) return 3;
    int fd=open("/dev/tcm",O_RDWR);
    work_t *w=mmap(NULL,BLOCK,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    if(w==MAP_FAILED) return 4;
    close(fd);
    FILE *iq=fopen("iq_snr_x2_39.bin","rb");
    if(!iq) return 5;
    d5_ldpc_plan_t plan;
    if(d5_ldpc_plan_init(&plan,Z,1)) return 6;
    d5_ldpc_work_t decoder;
    d5_bind_work_mem(&decoder,Z,w->scratch.fec);
    for(int i=0;i<=512;++i) gelu_lookup[i]=gelu_exact(-8+i/32.0f);
    const char *labels[]={"exact_erfc","polynomial","lut_linear"};
    puts("cb,mode,correct,uncoded_errors,iterations,act_ns,total_ns,activations,max_error,sse");
    for(int cb=0;cb<SAMPLES;++cb) {
        if(fread(&w->replay,sizeof(w->replay),1,iq)!=1) return 7;
        for(int j=0;j<3;++j) {
            int mode=(j+cb)%3;
            memset(w->llr,0,N);
            approx_metrics_t measured={0}, accuracy={0};
            uint64_t t=now_ns();
            make_features(w,1);
            long ber=compact_gelu(w,mode,&measured,0);
            int iter=d5_early_decode(&plan,&decoder,w->llr,12,w->decoded);
            int crc=f64_crc24a_ref_bitwise(w->decoded,B)==0;
            uint64_t total=now_ns()-t;
            int correct=crc && memcmp(w->decoded,w->replay.tb,B)==0;
            make_features(w,1);
            if(compact_gelu(w,mode,&accuracy,1)!=ber) return 8;
            printf("%d,%s,%d,%ld,%d,%lu,%lu,%u,%.10g,%.10g\n",cb,labels[mode],correct,ber,iter,
                   measured.act_ns,total,accuracy.values,accuracy.maxerr,accuracy.sse);
        }
    }
    fclose(iq);
    return 0;
}
