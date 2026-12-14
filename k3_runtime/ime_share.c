#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
extern void ime_pressure(const _Float16 *,const _Float16 *,int,float *);
static uint64_t ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
int main(int argc,char **argv)
{
    if(argc!=3) return 2;
    const int cpu=atoi(argv[1]);
    const int reps=32000;
    if(cpu<8 || cpu>15 || sched_getcpu()!=cpu) return 3;
    unsigned long vlenb;
    asm volatile("csrr %0,vlenb":"=r"(vlenb));
    if(vlenb!=128) return 4;
    enum { BLOCK=393216 };
    int fd=open("/dev/tcm",O_RDWR);
    _Float16 *a=mmap(NULL,BLOCK,PROT_READ|PROT_WRITE,MAP_SHARED,fd,(cpu-8)*BLOCK);
    int sync=open(argv[2],O_RDWR);
    pthread_barrier_t *p=mmap(NULL,4096,PROT_READ|PROT_WRITE,MAP_SHARED,sync,0);
    if(a==MAP_FAILED || p==MAP_FAILED) return 5;
    _Float16 *b=a+64;
    _Alignas(64) float out[256];
    unsigned int rng=0x20261121;
    for(int i=0;i<128;++i) {
        rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
        a[i]=(_Float16)((int)(rng%9)-4);
    }
    puts("sample,cpu,start_ns,end_ns");
    for(int s=-5;s<101;++s) {
        pthread_barrier_wait(p);
        uint64_t t=ns();
        ime_pressure(a,b,reps,out);
        uint64_t end=ns();
        pthread_barrier_wait(p);
        for(int i=0;i<8;++i) for(int j=0;j<8;++j) {
            int x=0;
            for(int k=0;k<8;++k) x+=(int)a[8*i+k]*(int)b[8*j+k];
            for(int n=0;n<4;++n) if(out[64*n+8*i+j]!=(float)(x*reps)) return 6;
        }
        if(s>=0) printf("%d,%d,%lu,%lu\n",s,cpu,t,end);
    }
    return 0;
}
