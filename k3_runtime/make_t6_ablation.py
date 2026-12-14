#!/usr/bin/env python3
"""Generate t6_ablation.c cleanly from the archived 40-MHz connected K3 receiver meter.c."""
import pathlib

SRC = pathlib.Path(r"<REPO_ROOT>\notes\dc_20261212\evidence\k3dc_20261212_185652\meter.c")
DST = pathlib.Path(r"<REPO_ROOT>\notes\k3_validation_20261215\t6_ablation.c")

s = SRC.read_text(encoding="utf-8")

# 1. Add scalar FFT option into x100_fft_pool_t and x100_fft_worker_fn
old_pool = """typedef struct {
    d2_fftw_ops_t *fftw_ops;
    void *fw[3][4];
    slot_e2e_ctx_t *slots;"""
new_pool = """typedef struct {
    int use_scalar_fft;
    d2_fftw_ops_t *fftw_ops;
    void *fw[3][4];
    d2_scalar_plan_t *sc_fw[3][4];
    slot_e2e_ctx_t *slots;"""
assert old_pool in s
s = s.replace(old_pool, new_pool, 1)

old_call = "            p->fftw_ops->run_one(p->fw[si][wid], sl->fft_in + s * stride, sl->fft_out + s * stride);"
new_call = """            if (p->use_scalar_fft)
                d2_scalar_fft_run(p->sc_fw[si][wid], sl->fft_in + s * stride, sl->fft_out + s * stride);
            else
                p->fftw_ops->run_one(p->fw[si][wid], sl->fft_in + s * stride, sl->fft_out + s * stride);"""
assert old_call in s
s = s.replace(old_call, new_call, 1)

# 2. Init scalar plans in child when FFT_IMPL=scalar, and measure separate FFT vs FE stage times
old_init = """        fp_pool.fftw_ops = &fftw_ops;
        fp_pool.slots = slots;
        for (int si = 0; si < 3; si++) {
            for (int w = 0; w < 4; w++) {
                fp_pool.fw[si][w] = fftw_ops.create(slots[si].n_fft, -1);
                if (!fp_pool.fw[si][w]) _exit(104);
            }
        }"""
new_init = """        const char *fft_env = getenv("FFT_IMPL");
        fp_pool.use_scalar_fft = (fft_env && !strcmp(fft_env, "scalar"));
        fp_pool.fftw_ops = &fftw_ops;
        fp_pool.slots = slots;
        for (int si = 0; si < 3; si++) {
            for (int w = 0; w < 4; w++) {
                if (fp_pool.use_scalar_fft) {
                    fp_pool.sc_fw[si][w] = (d2_scalar_plan_t *)malloc(sizeof(d2_scalar_plan_t));
                    if (!fp_pool.sc_fw[si][w] || d2_scalar_fft_init(fp_pool.sc_fw[si][w], slots[si].n_fft, -1)) _exit(104);
                } else {
                    fp_pool.fw[si][w] = fftw_ops.create(slots[si].n_fft, -1);
                    if (!fp_pool.fw[si][w]) _exit(104);
                }
            }
        }"""
assert old_init in s
s = s.replace(old_init, new_init, 1)

old_stage = """                while(atomic_load_explicit(&fp_pool.done_syms,memory_order_acquire)<4)
                    __asm__ volatile("" ::: "memory");
                for(int j=0;j<12;j++)memcpy(sl->rx_grid+j*2544,sl->fft_out+2*(2048*j+388),2544*sizeof(int16_t));
                fe_vla.siso_fe(sl->n_re,sl->qm,0.01f,sl->rx_grid,sl->ta_rot,sl->dmrs_pilots,shm->fe_llr,fe_work);
                double t_fe_done=f64_now_us();
                double t2 = f64_now_us();
                shm->last_fe_us  = t_fe_done - t0;
                shm->last_fft_us = t2 - t0;
                shm->last_hp_us  = t2 - t0;"""
new_stage = """                while(atomic_load_explicit(&fp_pool.done_syms,memory_order_acquire)<4)
                    __asm__ volatile("" ::: "memory");
                double t_fft_done = f64_now_us();
                for(int j=0;j<12;j++)memcpy(sl->rx_grid+j*2544,sl->fft_out+2*(2048*j+388),2544*sizeof(int16_t));
                fe_vla.siso_fe(sl->n_re,sl->qm,0.01f,sl->rx_grid,sl->ta_rot,sl->dmrs_pilots,shm->fe_llr,fe_work);
                double t_fe_done = f64_now_us();
                shm->last_fft_us = t_fft_done - t0;
                shm->last_fe_us  = t_fe_done - t_fft_done;
                shm->last_hp_us  = t_fe_done - t0;"""
assert old_stage in s
s = s.replace(old_stage, new_stage, 1)

old_destroy = """        for (int si = 0; si < 3; si++)
            for (int w = 0; w < 4; w++) fftw_ops.destroy(fp_pool.fw[si][w]);"""
new_destroy = """        for (int si = 0; si < 3; si++)
            for (int w = 0; w < 4; w++) {
                if (fp_pool.use_scalar_fft) free(fp_pool.sc_fw[si][w]);
                else fftw_ops.destroy(fp_pool.fw[si][w]);
            }"""
assert old_destroy in s
s = s.replace(old_destroy, new_destroy, 1)

# 3. Allow selecting LDPC implementation (n1024_tcm, n1024_dram, vla_dram) and record stage breakdown
old_ldpc = """    void *dl_ldpc_n = dlopen("./libd5_ldpc_n1024.so", RTLD_NOW | RTLD_LOCAL);
    void *dl_zvbc   = dlopen("./libd4_n1024_zvbc.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl_ldpc_n || !dl_zvbc) { atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 54; }
    d5_ldpc_ops_t ldpc_n1024;
    d4_vec_ops_t zvbc_ops;
    ((int (*)(d5_ldpc_ops_t *))dlsym(dl_ldpc_n, "d5_n1024_fill_ops"))(&ldpc_n1024);
    ((int (*)(d4_vec_ops_t *))dlsym(dl_zvbc, "d4_n1024_fill_ops"))(&zvbc_ops);

    k3_tcm_t tcm = {-1, -1, NULL};
    if (k3_tcm_open(&tcm) != 0) { atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 55; }

    d4_crc24a_consts_t *crc_consts = (d4_crc24a_consts_t *)aligned_alloc(64, sizeof(d4_crc24a_consts_t));
    d4_crc24a_init_consts(crc_consts);

    const int aw_cpus[4] = {8, 10, 12, 14};
    fec_pool_t apool;
    pool_warg_t awargs[4];
    if (fec_pool_init(&apool, 1, 1, 4, aw_cpus, tcm.base, &ldpc_n1024,
                      zvbc_ops.rr_pack, zvbc_ops.crc24a_256b, crc_consts, awargs) != 0) {"""

new_ldpc = """    const char *ldpc_env = getenv("LDPC_IMPL");
    int use_tcm_fec = 1;
    int use_vla_ldpc = 0;
    if (ldpc_env && !strcmp(ldpc_env, "n1024_dram")) { use_tcm_fec = 0; }
    else if (ldpc_env && !strcmp(ldpc_env, "vla_dram")) { use_tcm_fec = 0; use_vla_ldpc = 1; }

    void *dl_ldpc_n = dlopen(use_vla_ldpc ? "./libd5_ldpc_vla.so" : "./libd5_ldpc_n1024.so", RTLD_NOW | RTLD_LOCAL);
    void *dl_zvbc   = dlopen("./libd4_n1024_zvbc.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl_ldpc_n || !dl_zvbc) { atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 54; }
    d5_ldpc_ops_t ldpc_n1024;
    d4_vec_ops_t zvbc_ops;
    ((int (*)(d5_ldpc_ops_t *))dlsym(dl_ldpc_n, use_vla_ldpc ? "d5_vla_fill_ops" : "d5_n1024_fill_ops"))(&ldpc_n1024);
    ((int (*)(d4_vec_ops_t *))dlsym(dl_zvbc, "d4_n1024_fill_ops"))(&zvbc_ops);

    k3_tcm_t tcm = {-1, -1, NULL};
    if (k3_tcm_open(&tcm) != 0) { atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 55; }

    d4_crc24a_consts_t *crc_consts = (d4_crc24a_consts_t *)aligned_alloc(64, sizeof(d4_crc24a_consts_t));
    d4_crc24a_init_consts(crc_consts);

    const int aw_cpus[4] = {8, 10, 12, 14};
    fec_pool_t apool;
    pool_warg_t awargs[4];
    if (fec_pool_init(&apool, 1, use_tcm_fec, 4, aw_cpus, tcm.base, &ldpc_n1024,
                      zvbc_ops.rr_pack, zvbc_ops.crc24a_256b, crc_consts, awargs) != 0) {"""
assert old_ldpc in s
s = s.replace(old_ldpc, new_ldpc, 1)

# 4. Record per-stage arrays and emit clean JSON summary to stdout
old_loop_alloc = """        double *times=calloc(n,sizeof(double));
        if (!times) abort();"""
new_loop_alloc = """        double *times=calloc(n,sizeof(double));
        double *fft_a=calloc(n,sizeof(double));
        double *fe_a=calloc(n,sizeof(double));
        double *hp_a=calloc(n,sizeof(double));
        double *fec_a=calloc(n,sizeof(double));
        if (!times||!fft_a||!fe_a||!hp_a||!fec_a) abort();"""
assert old_loop_alloc in s
s = s.replace(old_loop_alloc, new_loop_alloc, 1)

old_pipe = """                    fec_pool_run_burst(&apool, &lplan, 1, sl->C, iters, 1, sl->E_cb, (uint8_t)sl->qm,
                                       ping_ptrs, sl->cb_packed_out, sl->crc_rem);
                    while (!atomic_load_explicit(&shm->cmd_done, memory_order_acquire)) {
                        __asm__ volatile("" ::: "memory");
                    }"""
new_pipe = """                    double tf0 = f64_now_us();
                    fec_pool_run_burst(&apool, &lplan, 1, sl->C, iters, 1, sl->E_cb, (uint8_t)sl->qm,
                                       ping_ptrs, sl->cb_packed_out, sl->crc_rem);
                    double tf1 = f64_now_us();
                    while (!atomic_load_explicit(&shm->cmd_done, memory_order_acquire)) {
                        __asm__ volatile("" ::: "memory");
                    }
                    if (t >= 0) {
                        fec_a[t] = tf1 - tf0;
                        fft_a[t] = shm->last_fft_us;
                        fe_a[t]  = shm->last_fe_us;
                        hp_a[t]  = shm->last_hp_us;
                    }"""
assert old_pipe in s
s = s.replace(old_pipe, new_pipe, 1)

old_serial_blk = """                    double t1 = f64_now_us();
                    fec_pool_run_burst(&apool, &lplan, 1, sl->C, iters, 1, sl->E_cb, (uint8_t)sl->qm,
                                       shm_ptrs, sl->cb_packed_out, sl->crc_rem);

                cost=f64_now_us()-t0;"""
new_serial_blk = """                    double t1 = f64_now_us();
                    fec_pool_run_burst(&apool, &lplan, 1, sl->C, iters, 1, sl->E_cb, (uint8_t)sl->qm,
                                       shm_ptrs, sl->cb_packed_out, sl->crc_rem);
                    double t2 = f64_now_us();
                    if (t >= 0) {
                        fec_a[t] = t2 - t1;
                        fft_a[t] = shm->last_fft_us;
                        fe_a[t]  = shm->last_fe_us;
                        hp_a[t]  = shm->last_hp_us;
                    }
                cost=t2-t0;"""
assert old_serial_blk in s
s = s.replace(old_serial_blk, new_serial_blk, 1)

old_print = """        double elapsed=f64_now_us()-first;
        printf("end_%s %.0f %d %.3f\\n",mode,f64_now_us(),n,elapsed);fflush(stdout);
        for(int t=0;t<n;t++)fprintf(fp,"%.4f\\n",times[t]);
        free(times);free(llr_ping);"""
new_print = """        double elapsed=f64_now_us()-first;
        int over500=0;
        for(int t=0;t<n;t++) { fprintf(fp,"%.4f\\n",times[t]); if(times[t]>500.0) over500++; }
        f64_stats_t st_tot = f64_compute_stats(times, n);
        f64_stats_t st_fft = f64_compute_stats(fft_a, n);
        f64_stats_t st_fe  = f64_compute_stats(fe_a,  n);
        f64_stats_t st_hp  = f64_compute_stats(hp_a,  n);
        f64_stats_t st_fec = f64_compute_stats(fec_a, n);
        printf("{\\"arm\\":\\"%s\\",\\"fft_impl\\":\\"%s\\",\\"ldpc_impl\\":\\"%s\\",\\"n\\":%d,"
               "\\"tot_p50\\":%.2f,\\"tot_p99\\":%.2f,\\"tot_max\\":%.2f,\\"over500\\":%d,"
               "\\"fft_p50\\":%.2f,\\"fft_p99\\":%.2f,\\"fe_p50\\":%.2f,\\"fe_p99\\":%.2f,"
               "\\"hp_p50\\":%.2f,\\"hp_p99\\":%.2f,\\"fec_p50\\":%.2f,\\"fec_p99\\":%.2f,"
               "\\"elapsed_ms\\":%.2f}\\n",
               mode, getenv("FFT_IMPL")?getenv("FFT_IMPL"):"vec",
               getenv("LDPC_IMPL")?getenv("LDPC_IMPL"):"n1024_tcm", n,
               st_tot.p50_us, st_tot.p99_us, times[n-1], over500,
               st_fft.p50_us, st_fft.p99_us, st_fe.p50_us, st_fe.p99_us,
               st_hp.p50_us, st_hp.p99_us, st_fec.p50_us, st_fec.p99_us, elapsed/1000.0);
        fflush(stdout);
        free(times);free(fft_a);free(fe_a);free(hp_a);free(fec_a);free(llr_ping);"""
assert old_print in s
s = s.replace(old_print, new_print, 1)

DST.write_text(s, encoding="utf-8")
print(f"Generated {DST} ({DST.stat().st_size} bytes)")
