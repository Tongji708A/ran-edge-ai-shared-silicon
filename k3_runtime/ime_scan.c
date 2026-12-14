#define _GNU_SOURCE
#include <fcntl.h>
#include <linux/perf_event.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifdef TRAINED_MODELS
#include "trained_weights.h"
#endif

enum { RE = 1024, BLOCK = 384 * 1024, TRIALS = 160, WARMUP = 20 };
typedef _Float16 half;
extern void ime_dot_blocks(const half *, const half *, int, float *);
extern void rvv_dot_re(const half *, const half *, int, half *, size_t, int, size_t, float, half);

typedef struct {
    int k, m;
    const half *w, *packed, *bias;
} layer_t;

typedef struct {
    const char *name;
    layer_t layers[3];
    int count;
} shape_t;

typedef struct {
    double ns[TRIALS], cycles[TRIALS];
} samples_t;

static uint32_t seed;

static half noise(void)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return (half)(((int)(seed >> 18) - 8192) / 8192.0);
}

static void fill(half **mem, size_t n, const uint16_t *bits)
{
    if (bits) memcpy(*mem, bits, n * sizeof(half));
    else for (size_t i = 0; i < n; ++i) (*mem)[i] = noise();
    *mem += n;
}

static layer_t layer(half **mem, int k, int m, const uint16_t *w, const uint16_t *b)
{
    layer_t l = {.k=k, .m=m, .w=*mem};
    fill(mem, (size_t)k * m, w);
    l.bias = *mem;
    fill(mem, m, b);
    l.packed = *mem;
    for (int j = 0; j < m; j += 8)
        for (int p = 0; p < k; p += 8)
            for (int i = 0; i < 8; ++i)
                for (int q = 0; q < 8; ++q)
                    *(*mem)++ = p + q < k ? l.w[(j+i)*k+p+q] : 0;
    return l;
}

static void run_rvv(layer_t l, const half *x, half *y, int relu)
{
    for (int j = 0; j < l.m; ++j)
        for (int r = 0; r < RE; r += 64)
            rvv_dot_re(x+r, l.w+j*l.k, l.k, y+j*RE+r, RE*sizeof(half), relu, 64,
                       (float)l.bias[j], (half)0);
}

static void run_ime(layer_t l, const half *x, half *y, int relu, half *tile)
{
    int kb = (l.k + 7) / 8;
    _Alignas(64) float accum[64];
    for (int r = 0; r < RE; r += 8) {
        for (int p = 0; p < kb; ++p)
            for (int i = 0; i < 8; ++i)
                for (int k = 0; k < 8; ++k)
                    tile[64*p+8*i+k] = 8*p+k < l.k ? x[(8*p+k)*RE + r+i] : 0;
        for (int j = 0; j < l.m; j += 8) {
            ime_dot_blocks(tile, l.packed + (j/8)*kb*64, kb, accum);
            for (int k = 0; k < 8; ++k)
                for (int i = 0; i < 8; ++i) {
                    float v = accum[8*i+k] + (float)l.bias[j+k];
                    y[(j+k)*RE+r+i] = (half)(relu && v < 0 ? 0 : v);
                }
        }
    }
}

static half *run(const shape_t *s, half **b, int arm, half *tile)
{
    const half *in = b[0];
    half *out = NULL;
    for (int i=0; i<s->count; ++i) {
        out = b[1+(i&1)];
        if (arm) run_ime(s->layers[i], in, out, i+1<s->count, tile);
        else run_rvv(s->layers[i], in, out, i+1<s->count);
        in = out;
    }
    return out;
}

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void bench(half *tcm, int perf, int k, int model, int *first)
{
    seed = 0x20261121;
    shape_t s = {.name="k_scan", .count=1};
    half *mem = tcm;
    if (model == 1) {
        s.name = "compact";
        s.count = 2;
#ifdef TRAINED_MODELS
        s.layers[0] = layer(&mem, 8, 32, compact_0_w16, compact_0_b16);
        s.layers[1] = layer(&mem, 32, 8, compact_1_w16, compact_1_b16);
#else
        s.layers[0] = layer(&mem, 8, 32, NULL, NULL);
        s.layers[1] = layer(&mem, 32, 8, NULL, NULL);
#endif
    } else if (model == 2) {
        s.name = "wide";
        s.count = 3;
#ifdef TRAINED_MODELS
        s.layers[0] = layer(&mem, 16, 64, wide_0_w16, wide_0_b16);
        s.layers[1] = layer(&mem, 64, 64, wide_1_w16, wide_1_b16);
        s.layers[2] = layer(&mem, 64, 8, wide_2_w16, wide_2_b16);
#else
        s.layers[0] = layer(&mem, 16, 64, NULL, NULL);
        s.layers[1] = layer(&mem, 64, 64, NULL, NULL);
        s.layers[2] = layer(&mem, 64, 8, NULL, NULL);
#endif
    } else s.layers[0] = layer(&mem, k, 32, NULL, NULL);
    half *b[3];
    int n_temp = model == 2 ? 64 : 32;
    b[0] = mem;
    fill(&mem, (size_t)s.layers[0].k * RE, NULL);
    b[1] = mem;
    mem += n_temp * RE;
    b[2] = mem;
    if (model) mem += n_temp * RE;
    half *tile = mem;
    mem += 64 * ((k+7)/8 + (model ? 8 : 0));
    size_t used = (char *)mem-(char *)tcm;
    if (used > BLOCK) abort();
    samples_t t[2];
    for (int i=-WARMUP; i<TRIALS; ++i) {
        for (int j=0; j<2; ++j) {
            int arm = (i+j)&1;
            uint64_t cycles = 0;
            int en = perf >= 0 && ioctl(perf, PERF_EVENT_IOC_RESET, 0) == 0;
            if (en) en = ioctl(perf, PERF_EVENT_IOC_ENABLE, 0) == 0;
            double start = now_ns();
            run(&s, b, arm, tile);
            double elapsed = now_ns() - start;
            if (en) {
                ioctl(perf, PERF_EVENT_IOC_DISABLE, 0);
                if (read(perf, &cycles, sizeof(cycles)) != sizeof(cycles)) cycles = 0;
            }
            if (i>=0) {
                t[arm].ns[i] = elapsed;
                t[arm].cycles[i] = (double)cycles;
            }
        }
    }
    int n_out = s.layers[s.count-1].m * RE;
    double err = 0, peak = 0;
    half *saved = malloc(n_out * sizeof(*saved));
    if (!saved) abort();
    memcpy(saved, run(&s, b, 0, tile), n_out * sizeof(*saved));
    half *got = run(&s, b, 1, tile);
    for (int i=0; i<n_out; ++i) {
        err = fmax(err, fabs((float)got[i] - (float)saved[i]));
        peak = fmax(peak, fabs((float)saved[i]));
    }
    free(saved);
    int ops = 0;
    for (int i=0; i<s.count; ++i) ops += 2*RE*s.layers[i].k*s.layers[i].m;
    for (int arm=0; arm<2; ++arm) {
        qsort(t[arm].ns, TRIALS, sizeof(double), cmp);
        qsort(t[arm].cycles, TRIALS, sizeof(double), cmp);
        double c = t[arm].cycles[79];
        printf("%s{\"run_id\":\"k3-ime-20261121-%s-%d-%s\",\"config\":{\"path\":\"%s\","
               "\"case\":\"%s\",\"K\":%d,\"M\":%d,\"RE\":%d,\"frequency_khz\":1800000,\"seed\":\"0x20261121\"},"
               "\"cores\":[8],\"samples\":%d,\"p50\":%.6f,\"p95\":%.6f,\"p99\":%.6f,\"max\":%.6f,"
               "\"time_scope\":\"single forward pass, us, includes IME activation packing and output layout\","
               "\"power_w\":null,\"power_scope\":\"unmeasured\",\"tcm_bytes\":%zu,"
               "\"fp16_input_fp32_accumulate\":true,\"max_abs_difference_vs_rvv\":%.8g,\"peak_abs_rvv\":%.8g,"
               "\"useful_flop\":%d,\"dot_kernel_vector_registers\":%d,",
               *first?"":",\n", s.name,k,arm?"ime":"rvv",arm?"ime":"rvv",s.name,k,
               s.layers[s.count-1].m,RE,TRIALS,t[arm].ns[79]/1000,t[arm].ns[151]/1000,
               t[arm].ns[158]/1000,t[arm].ns[159]/1000,used,arm?err:0,peak,ops,arm?4:3);
        if (c>0) printf("\"pmu_cycles_p50\":%.0f,\"useful_flop_per_cycle\":%.5f}",c,ops/c);
        else printf("\"pmu_cycles_p50\":null,\"useful_flop_per_cycle\":null,"
                    "\"useful_flop_per_nominal_cycle\":%.5f}",ops/(1.8*t[arm].ns[79]));
        *first=0;
    }
}

int main(int argc, char **argv)
{
    int core = sched_getcpu();
    unsigned long vlenb;
    asm volatile("csrr %0,vlenb" : "=r"(vlenb));
    if (core != 8 || vlenb != 128) return 2;
    int fd = open("/dev/tcm", O_RDWR|O_SYNC);
    if (fd < 0) return 3;
    half *tcm = mmap(NULL, BLOCK, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
    if (tcm == MAP_FAILED) return 4;
    struct perf_event_attr pe = {.type=PERF_TYPE_HARDWARE, .size=sizeof(pe),
        .config=PERF_COUNT_HW_CPU_CYCLES, .disabled=1, .exclude_kernel=1, .exclude_hv=1};
    int perf = syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);
    const int ks[] = {4,8,16,32,64,128};
    int first = 1;
    puts("{\"board\":\"k3\",\"tcm_block\":0,\"warmup\":20,\"results\":[");
    if (argc > 1 && !strcmp(argv[1], "models")) {
        bench(tcm,perf,8,1,&first);
        bench(tcm,perf,16,2,&first);
    } else for (int i=0;i<6;++i) bench(tcm,perf,ks[i],0,&first);
    puts("\n]}");
    return 0;
}

