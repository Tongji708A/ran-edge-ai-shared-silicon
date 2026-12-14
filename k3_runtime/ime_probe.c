#define _GNU_SOURCE
#include <inttypes.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern void fp_dot(const uint16_t *, const uint16_t *, float *);
extern void int_dot(const int8_t *, const int8_t *, int32_t *);

static uint32_t state = 0x20261121;

static int element(void)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (int)(state % 31) - 15;
}

static int test_fp(int use_bf16)
{
    _Alignas(64) uint16_t a[64], b[64];
    _Alignas(64) float out[64];
    int inputs[2][64];
    for (int t = 0; t < 2; ++t) {
        uint16_t *encoded = t ? b : a;
        for (int i = 0; i < 64; ++i) {
            int n = element();
            inputs[t][i] = n;
            if (use_bf16) {
                float value = (float)n;
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                encoded[i] = bits >> 16;
            } else {
                _Float16 value = (_Float16)n;
                memcpy(&encoded[i], &value, sizeof(value));
            }
        }
    }
    fp_dot(a, b, out);
    int mismatch = 0;
    float max_error = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int expected = 0;
            for (int k = 0; k < 8; ++k)
                expected += inputs[0][i * 8 + k] * inputs[1][j * 8 + k];
            float got = out[i * 8 + j];
            if (got != (float)expected) ++mismatch;
            max_error = fmaxf(max_error, fabsf(got - expected));
        }
    }
    printf("mismatches=%d max_finite_abs_error=%.9g first=%.9g\n", mismatch, max_error, out[0]);
    return mismatch ? 3 : 0;
}

static int test_int(void)
{
    _Alignas(64) int8_t a[128], b[128];
    _Alignas(64) int32_t out[64];
    for (int i = 0; i < 128; ++i) {
        a[i] = element();
        b[i] = element();
    }
    int_dot(a, b, out);
    int mismatch = 0, max_error = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int expected = 0;
            for (int k = 0; k < 16; ++k)
                expected += a[i * 16 + k] * b[j * 16 + k];
            int64_t error = (int64_t)out[i * 8 + j] - expected;
            if (error) ++mismatch;
            if (error < 0) error = -error;
            if (error > max_error) max_error = error > INT32_MAX ? INT32_MAX : (int)error;
        }
    }
    printf("mismatches=%d max_abs_error=%d first=%" PRId32 "\n", mismatch, max_error, out[0]);
    return mismatch ? 3 : 0;
}

int main(int argc, char **argv)
{
    if (argc != 2) return 2;
    setvbuf(stdout, NULL, _IONBF, 0);
    unsigned long vlenb;
    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    int cpu = sched_getcpu();
    printf("probe=%s cpu=%d vlenb=%lu seed=0x20261121\n", argv[1], cpu, vlenb);
    if (cpu < 8 || cpu > 15 || vlenb != 128) return 4;
    if (!strcmp(argv[1], "fp16")) return test_fp(0);
    if (!strcmp(argv[1], "bf16")) return test_fp(1);
    if (!strcmp(argv[1], "int8")) return test_int();
    return 2;
}
