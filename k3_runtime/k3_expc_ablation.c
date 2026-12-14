#define _GNU_SOURCE
static unsigned fixture;
#define main unused_f64_driver
#include "/opt/oai/k3_port/audit_20261121/d5_seeded.c"
#undef main

#include <stdatomic.h>

void gemv_m1_fp16(const _Float16 *, const _Float16 *, _Float16 *, int, int);
void non_gemm_edge_slm_stages(_Float16 *, const _Float16 *, const _Float16 *, const _Float16 *,
                              const _Float16 *, _Float16 *, _Float16 *, int, int);
void dapp_scheduler_actor_fp16(const _Float16 *, const _Float16 *, const _Float16 *, _Float16 *, _Float16 *, int);

enum { FIXTURES = 32, WARM = 80, SLOT_BUDGET_NS = 500000 };

/* Buffer Ownership State Machine */
enum { BUF_FREE = 0, BUF_PRODUCER_OWNED = 1, BUF_READY = 2, BUF_CONSUMER_OWNED = 3 };

typedef struct {
    _Atomic int state;
    uint64_t generation;
    uint64_t input_ts_ns;
    uint64_t ready_ts_ns;
} contract_buf_t;

static uint64_t nano(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}

static void *entry(const char *so, const char *name) {
    void *handle = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    void *fn = handle ? dlsym(handle, name) : NULL;
    if (!fn) { fprintf(stderr, "%s/%s: %s\n", so, name, dlerror()); exit(2); }
    return fn;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static double pct_us(uint64_t *arr, int n, double p) {
    if (n <= 0) return 0.0;
    qsort(arr, (size_t)n, sizeof(uint64_t), cmp_u64);
    int idx = (int)((p / 100.0) * (n - 1));
    if (idx < 0) idx = 0;
    if (idx >= n) idx = n - 1;
    return (double)arr[idx] / 1000.0;
}

/* Execute real RVV FP16 AI workload for tier 0..3 */
static void run_ai_tier(int tier,
                        _Float16 *f, _Float16 *w1, _Float16 *w2, _Float16 *u, _Float16 *a,
                        _Float16 *x, _Float16 *weight, _Float16 *y, _Float16 *q,
                        _Float16 *cs, _Float16 *sn, _Float16 *wr, _Float16 *kv,
                        _Float16 *sc, _Float16 *ffn) {
    (void)x; (void)weight; (void)y; (void)q; (void)cs; (void)sn; (void)wr; (void)kv; (void)sc; (void)ffn;
    if (tier == 0) {
        dapp_scheduler_actor_fp16(f, w1, w2, u, a, 128);
    } else if (tier == 1) {
        for (int r = 0; r < 5; ++r)
            dapp_scheduler_actor_fp16(f, w1, w2, u, a, 128);
    } else if (tier == 2) {
        for (int r = 0; r < 12; ++r)
            dapp_scheduler_actor_fp16(f, w1, w2, u, a, 128);
    } else {
        for (int r = 0; r < 32; ++r)
            dapp_scheduler_actor_fp16(f, w1, w2, u, a, 128);
    }
}

/* Policy IDs:
 * 0: A0_phy_only            (no AI)
 * 1: A1_unguarded           (always admit, no guard, no TTL, no ownership)
 * 2: A2_static_guard        (warmup max + 8us, guard=465us, no TTL, no ownership)
 * 3: A4_c2_dynamic          (dynamic EWMA guard=485us, no TTL, no ownership)
 * 4: A4b_dyn_deliv_ttl      (dynamic EWMA guard=485us, delivery-time TTL filter ONLY; no pre-check, no ownership)
 * 5: A4c_dyn_both_ttl       (dynamic EWMA guard=485us, pre-admission TTL + delivery TTL; no atomic ownership)
 * 6: A6_full_tcm            (dynamic EWMA + pre/post TTL + atomic ownership + TCM AI placement)
 * 7: A7_full_dram           (dynamic EWMA + pre/post TTL + atomic ownership + DRAM AI placement)
 */
int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <policy:0..7> <tier:0..3> <n_slots> [ttl_us=550] [age_max_us=180] [seed_off=0]\n", argv[0]);
        return 2;
    }
    int policy = atoi(argv[1]);
    int tier = atoi(argv[2]);
    int n_slots = atoi(argv[3]);
    uint64_t ttl_ns = (argc >= 5) ? (uint64_t)atoi(argv[4]) * 1000ULL : 550000ULL;
    uint64_t age_max_us = (argc >= 6) ? (uint64_t)atoi(argv[5]) : 180ULL;
    uint64_t seed_off = (argc >= 7) ? (uint64_t)atoll(argv[6]) : 0ULL;

    if (policy < 0 || policy > 7 || tier < 0 || tier > 3 || n_slots <= 0) {
        fprintf(stderr, "Invalid args\n");
        return 2;
    }

    const int use_dram_ai = (policy == 7);
    const int has_ownership = (policy == 6 || policy == 7);
    const int has_pre_ttl   = (policy == 5 || policy == 6 || policy == 7);
    const int has_deliv_ttl = (policy == 4 || policy == 5 || policy == 6 || policy == 7);

    const char *pnames[] = {
        "A0_phy_only", "A1_unguarded", "A2_static_guard", "A4_c2_dynamic",
        "A4b_dyn_deliv_ttl", "A4c_dyn_both_ttl", "A6_full_tcm", "A7_full_dram"
    };
    const char *tnames[] = {"T0_actor_1x", "T1_light_5x", "T2_med_12x", "T3_heavy_32x"};

    if (k3_reg_a100(15)) return 3;
    k3_tcm_t tcm = {-1, -1, NULL};
    if (k3_tcm_open(&tcm)) return 4;

    const char *so_dir = "/opt/oai/k3_port/f64_oran_bench_20261118/track_k3";
    char pbuf[256];
    d2_bailey_ops_t fft; d3_ops_t fe; d4_vec_ops_t bitstream; d5_ldpc_ops_t ldpc;
    snprintf(pbuf, sizeof(pbuf), "%s/libd2_bailey_n1024.so", so_dir);
    ((int(*)(d2_bailey_ops_t *))entry(pbuf, "d2_bailey_fill_ops"))(&fft);
    snprintf(pbuf, sizeof(pbuf), "%s/libd3_n1024.so", so_dir);
    ((int(*)(d3_ops_t *))entry(pbuf, "d3_n1024_fill_ops"))(&fe);
    snprintf(pbuf, sizeof(pbuf), "%s/libd4_n1024_zvbc.so", so_dir);
    ((int(*)(d4_vec_ops_t *))entry(pbuf, "d4_n1024_fill_ops"))(&bitstream);
    snprintf(pbuf, sizeof(pbuf), "%s/libd5_ldpc_n1024.so", so_dir);
    ((int(*)(d5_ldpc_ops_t *))entry(pbuf, "d5_n1024_fill_ops"))(&ldpc);

    int cpus[] = {8, 10};
    fec_pool_t pool;
    pool_warg_t args[MAX_POOL_W];
    d4_crc24a_consts_t crc;
    d4_crc24a_init_consts(&crc);
    if (fec_pool_init(&pool, 1, 1, 2, cpus, tcm.base, &ldpc, bitstream.rr_pack, bitstream.crc24a_256b, &crc, args)) return 5;

    slot_e2e_ctx_t slots[FIXTURES];
    d2_scalar_plan_t *inverse = malloc(sizeof(*inverse));
    int16_t *grid = calloc(14 * 2 * 1024, sizeof(int16_t));
    if (!inverse || !grid || d2_scalar_fft_init(inverse, 1024, +1)) return 6;
    const int k0 = (1024 - 600) / 2;
    for (fixture = 0; fixture < FIXTURES; ++fixture) {
        slot_e2e_ctx_t *s = &slots[fixture];
        init_slot_e2e_ctx(s, 20, 1024, 50, 2, 224, 2);
        for (int i = 0; i < 12; ++i)
            memcpy(grid + 2 * (1024 * i + k0), s->rx_grid + 2 * i * 600, 2 * 600 * sizeof(int16_t));
        d2_scalar_fft_slot14(inverse, grid, s->fft_in);
    }
    free(grid); free(inverse);

    uint8_t *hp = tcm.base + 7 * K3_TCM_BLOCK;
    float *fft_scratch = (float *)hp;
    d2_bailey_plan_t *plan = (d2_bailey_plan_t *)(hp + 65536);
    float *fe_work = (float *)(hp + 131072);
    d5_ldpc_plan_t dplan;
    if (d2_bailey_plan_init(plan, 1024, -1) || d5_ldpc_plan_init(&dplan, 224, 1)) return 7;

    uint8_t *dram_ai_w = NULL, *dram_ai_act = NULL;
    _Float16 *weight, *x;
    if (use_dram_ai) {
        dram_ai_w = aligned_alloc(64, 2 * K3_TCM_BLOCK);
        dram_ai_act = aligned_alloc(64, K3_TCM_BLOCK);
        weight = (_Float16 *)dram_ai_w;
        x = (_Float16 *)dram_ai_act;
    } else {
        weight = (_Float16 *)(tcm.base + 4 * K3_TCM_BLOCK);
        x = (_Float16 *)(tcm.base + 6 * K3_TCM_BLOCK);
    }
    _Float16 *kv = weight + 512 * 512;
    _Float16 *y = x + 512, *q = y + 512, *cs = q + 512, *sn = cs + 256, *wr = sn + 256;
    _Float16 *sc = wr + 512, *ffn = sc + 2048, *f = ffn + 1024, *u = f + 128 * 16, *a = u + 128 * 32;
    _Float16 *w1 = a + 128 * 8, *w2 = w1 + 16 * 32;

    uint64_t seed = 0x20261212ULL;
    for (size_t i = 0; i < 512 * 512 + 256 * 64 * 8; ++i)
        weight[i] = (_Float16)(((int)(f64_splitmix64(&seed) % 201) - 100) / 900.0f);
    for (size_t i = 0; i < (size_t)(w2 + 32 * 8 - x); ++i)
        x[i] = (_Float16)(((int)(f64_splitmix64(&seed) % 201) - 100) / 900.0f);
    for (int i = 0; i < 256; ++i) { cs[i] = (_Float16)cosf(.071f * i); sn[i] = (_Float16)sinf(.071f * i); }
    for (int i = 0; i < 512; ++i) wr[i] = (_Float16)(.85f + .3f * ((i % 17) / 16.0f));

    unsigned int bytes = (22 * 224) / 8;
    uint64_t *phy_arr = calloc((size_t)n_slots, sizeof(uint64_t));
    uint64_t *fin_arr = calloc((size_t)n_slots, sizeof(uint64_t));
    uint64_t *ai_arr  = calloc((size_t)n_slots, sizeof(uint64_t));
    uint64_t *ctrl_arr = calloc((size_t)n_slots, sizeof(uint64_t));

    uint64_t warm_hint_ns = 0;
    uint64_t dyn_budget_ns = 0;
    uint64_t dyn_release_ns = 2000;
    contract_buf_t cbuf;
    atomic_init(&cbuf.state, BUF_FREE);
    cbuf.generation = 0;

    int decode_fail = 0;
    int phy_misses = 0, cur_consec_miss = 0, max_consec_miss = 0;
    int ai_offered = 0, ai_admitted = 0, ai_completed = 0;
    int ai_valid_on_time = 0;
    int ai_stale_dropped_pre = 0, ai_stale_dropped_post = 0;
    int ai_stale_applied = 0;
    int rem_fresh_late_no_haz = 0, rem_fresh_ontime_haz = 0, rem_fresh_late_haz = 0;
    int buf_hazards = 0, guard_crossings = 0, ai_count = 0;
    uint64_t ai_total_ns = 0, ai_useful_ns = 0, ai_wasted_ns = 0;

    uint64_t base = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(tier * 131 + 17) ^ (seed_off * 0x517cc1b727220a95ULL);

    for (int i = -WARM; i < n_slots; ++i) {
        slot_e2e_ctx_t *s = &slots[(i + WARM) % FIXTURES];
        if (i == 0) base = nano() + 2000000ULL;
        uint64_t start = (i < 0) ? nano() : base + (uint64_t)i * SLOT_BUDGET_NS;
        while (nano() < start) asm volatile("" ::: "memory");

        uint64_t input_age_pre_ns = (age_max_us > 0)
            ? ((f64_splitmix64(&rng) % (age_max_us + 1ULL)) * 1000ULL)
            : 0ULL;
        uint64_t ai_input_ts = (start > input_age_pre_ns) ? (start - input_age_pre_ns) : 0;

        /* Execute real 20-MHz 5G NR RX PHY */
        if (fft.run_slot14(plan, s->fft_in, s->fft_out, fft_scratch)) return 9;
        for (int sym = 0; sym < 12; ++sym)
            memcpy(s->rx_grid + 2 * sym * 600, s->fft_out + 2 * (sym * 1024 + k0), 2 * 600 * sizeof(int16_t));
        fe.siso_fe(s->n_re, s->qm, .01f, s->rx_grid, s->ta_rot, s->dmrs_pilots, s->fe_llr, fe_work);
        fec_pool_run_burst(&pool, &dplan, 1, s->C, 5, 1, s->E_cb, s->qm, s->cb_llr_ptrs, s->cb_packed_out, s->crc_rem);
        int bad = 0;
        for (int c = 0; c < s->C; ++c)
            bad += s->crc_rem[c] || memcmp(s->cb_msg_gold[c], s->cb_packed_out[c], bytes);
        uint64_t done_phy = nano();
        decode_fail += bad;

        if (i < 0) {
            if (bad) { fprintf(stderr, "warmup fixture failed\n"); return 10; }
            if (policy != 0) {
                uint64_t t0 = nano();
                run_ai_tier(tier, f, w1, w2, u, a, x, weight, y, q, cs, sn, wr, kv, sc, ffn);
                uint64_t dt = nano() - t0;
                if (dt > warm_hint_ns) warm_hint_ns = dt;
                if (dyn_budget_ns == 0) dyn_budget_ns = dt;
                else dyn_budget_ns = (dyn_budget_ns * 7 + dt) / 8;
            }
            continue;
        }

        uint64_t phy_lat = done_phy - start;
        phy_arr[i] = phy_lat;
        if (phy_lat > SLOT_BUDGET_NS) {
            ++phy_misses;
            ++cur_consec_miss;
            if (cur_consec_miss > max_consec_miss) max_consec_miss = cur_consec_miss;
        } else {
            cur_consec_miss = 0;
        }

        uint64_t c_t0 = nano();
        int admit = 0;
        uint64_t guard_ns = (policy == 2) ? (start + 465000ULL) : (start + 485000ULL);
        if (policy != 0) {
            ++ai_offered;
            uint64_t now_adm = nano();
            if (policy == 1) {
                admit = 1;
            } else if (policy == 2) {
                admit = (now_adm + warm_hint_ns + 8000ULL < guard_ns);
            } else {
                admit = (now_adm + dyn_budget_ns + dyn_release_ns + 6000ULL < guard_ns);
                if (admit && has_pre_ttl) {
                    uint64_t est_delivery_age = (now_adm - ai_input_ts) + dyn_budget_ns;
                    if (est_delivery_age > ttl_ns) {
                        admit = 0;
                        ++ai_stale_dropped_pre;
                    }
                }
            }
        }
        uint64_t ctrl_ns = nano() - c_t0;

        if (admit) {
            ++ai_admitted;
            int hazard = 0;
            uint64_t gen_this = ++cbuf.generation;
            if (has_ownership) {
                int expected = BUF_FREE;
                if (!atomic_compare_exchange_strong(&cbuf.state, &expected, BUF_PRODUCER_OWNED)) {
                    hazard = 1;
                }
                cbuf.input_ts_ns = ai_input_ts;
                atomic_thread_fence(memory_order_acq_rel);
            }

            uint64_t ai_t0 = nano();
            run_ai_tier(tier, f, w1, w2, u, a, x, weight, y, q, cs, sn, wr, kv, sc, ffn);
            uint64_t ai_t1 = nano();
            uint64_t ai_dt = ai_t1 - ai_t0;
            ai_arr[ai_count++] = ai_dt;
            ++ai_completed;
            ai_total_ns += ai_dt;

            uint64_t rel_t0 = nano();
            if (has_ownership) {
                cbuf.ready_ts_ns = ai_t1;
                atomic_store_explicit(&cbuf.state, BUF_READY, memory_order_release);
                int exp_r = BUF_READY;
                if (!atomic_compare_exchange_strong(&cbuf.state, &exp_r, BUF_CONSUMER_OWNED) || cbuf.generation != gen_this) {
                    hazard = 1;
                }
                atomic_store_explicit(&cbuf.state, BUF_FREE, memory_order_release);
            } else {
                if (ai_t1 > start + SLOT_BUDGET_NS) hazard = 1;
            }
            uint64_t rel_dt = nano() - rel_t0;
            ctrl_ns += rel_dt;

            if (ai_dt > dyn_budget_ns) dyn_budget_ns = (dyn_budget_ns + ai_dt) / 2;
            else dyn_budget_ns = (dyn_budget_ns * 31 + ai_dt) / 32;
            if (rel_dt > dyn_release_ns) dyn_release_ns = (dyn_release_ns + rel_dt) / 2;

            if (ai_t1 > guard_ns) ++guard_crossings;
            if (hazard) ++buf_hazards;

            uint64_t delivery_ts = nano();
            int is_stale = ((delivery_ts - ai_input_ts) > ttl_ns);
            int on_time = (delivery_ts <= start + SLOT_BUDGET_NS);

            if (has_deliv_ttl && is_stale) {
                ++ai_stale_dropped_post;
                ai_wasted_ns += ai_dt;
            } else if (is_stale) {
                ++ai_stale_applied;
                ai_wasted_ns += ai_dt;
            } else if (!hazard && on_time) {
                ++ai_valid_on_time;
                ai_useful_ns += ai_dt;
            } else {
                ai_wasted_ns += ai_dt;
                if (!on_time && !hazard) ++rem_fresh_late_no_haz;
                else if (on_time && hazard) ++rem_fresh_ontime_haz;
                else ++rem_fresh_late_haz;
            }
        }
        ctrl_arr[i] = ctrl_ns;
        fin_arr[i] = nano() - start;
    }

    int ai_stale_dropped_total = ai_stale_dropped_pre + ai_stale_dropped_post;
    double wasted_pct = ai_total_ns ? (100.0 * (double)ai_wasted_ns / (double)ai_total_ns) : 0.0;

    printf("{\"policy_id\":%d,\"policy\":\"%s\",\"tier_id\":%d,\"tier\":\"%s\",\"n_slots\":%d,"
           "\"ttl_us\":%lu,\"age_max_us\":%lu,\"seed_off\":%lu,"
           "\"phy_p50_us\":%.3f,\"phy_p99_us\":%.3f,\"phy_p999_us\":%.3f,\"phy_max_us\":%.3f,"
           "\"phy_misses\":%d,\"max_consec_phy_misses\":%d,"
           "\"finish_p50_us\":%.3f,\"finish_p99_us\":%.3f,"
           "\"ai_offered\":%d,\"ai_admitted\":%d,\"ai_completed\":%d,"
           "\"ai_valid_on_time\":%d,\"ai_stale_dropped_pre\":%d,\"ai_stale_dropped_post\":%d,"
           "\"ai_stale_dropped_total\":%d,\"ai_stale_applied\":%d,"
           "\"rem_fresh_late_no_haz\":%d,\"rem_fresh_ontime_haz\":%d,\"rem_fresh_late_haz\":%d,"
           "\"buf_hazards\":%d,\"guard_crossings\":%d,"
           "\"ai_tile_p50_us\":%.3f,\"ai_tile_p99_us\":%.3f,"
           "\"ai_total_compute_ms\":%.3f,\"ai_useful_compute_ms\":%.3f,\"ai_wasted_compute_ms\":%.3f,\"ai_wasted_compute_pct\":%.2f,"
           "\"ctrl_p50_ns\":%.1f,\"ctrl_p99_ns\":%.1f,\"decode_fail\":%d}\n",
           policy, pnames[policy], tier, tnames[tier], n_slots,
           (unsigned long)(ttl_ns / 1000ULL), (unsigned long)age_max_us, (unsigned long)seed_off,
           pct_us(phy_arr, n_slots, 50.0), pct_us(phy_arr, n_slots, 99.0),
           pct_us(phy_arr, n_slots, 99.9), pct_us(phy_arr, n_slots, 100.0),
           phy_misses, max_consec_miss,
           pct_us(fin_arr, n_slots, 50.0), pct_us(fin_arr, n_slots, 99.0),
           ai_offered, ai_admitted, ai_completed,
           ai_valid_on_time, ai_stale_dropped_pre, ai_stale_dropped_post,
           ai_stale_dropped_total, ai_stale_applied,
           rem_fresh_late_no_haz, rem_fresh_ontime_haz, rem_fresh_late_haz,
           buf_hazards, guard_crossings,
           pct_us(ai_arr, ai_count, 50.0), pct_us(ai_arr, ai_count, 99.0),
           (double)ai_total_ns / 1e6, (double)ai_useful_ns / 1e6, (double)ai_wasted_ns / 1e6, wasted_pct,
           pct_us(ctrl_arr, n_slots, 50.0) * 1000.0, pct_us(ctrl_arr, n_slots, 99.0) * 1000.0,
           decode_fail);

    free(phy_arr); free(fin_arr); free(ai_arr); free(ctrl_arr);
    if (dram_ai_w) free(dram_ai_w);
    if (dram_ai_act) free(dram_ai_act);
    fec_pool_destroy(&pool);
    k3_tcm_close(&tcm);
    for (int i = 0; i < FIXTURES; ++i) free_slot_e2e_ctx(&slots[i]);
    return decode_fail ? 11 : 0;
}
