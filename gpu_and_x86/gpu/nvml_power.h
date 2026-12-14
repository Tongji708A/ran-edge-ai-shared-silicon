/*
 * F64 Track C: NVML Hardware Power & Energy Telemetry Helper (dlopen libnvidia-ml.so.1)
 * Uses cudaDeviceGetPCIBusId + nvmlDeviceGetHandleByPciBusId_v2 to guarantee exact physical GPU match
 * under CUDA_VISIBLE_DEVICES=1 isolation.
 */
#ifndef F64_NVML_POWER_H
#define F64_NVML_POWER_H

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

typedef void* nvmlDevice_t;
typedef int nvmlReturn_t;
#define NVML_SUCCESS 0

typedef nvmlReturn_t (*pfn_nvmlInit_v2)(void);
typedef nvmlReturn_t (*pfn_nvmlShutdown)(void);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetHandleByPciBusId_v2)(const char *, nvmlDevice_t *);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetPowerUsage)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetTotalEnergyConsumption)(nvmlDevice_t, unsigned long long *);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetTemperature)(nvmlDevice_t, int, unsigned int *);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetClockInfo)(nvmlDevice_t, int, unsigned int *);

typedef struct {
    void *lib;
    nvmlDevice_t dev;
    char pci_bus_id[64];
    pfn_nvmlInit_v2 init_fn;
    pfn_nvmlShutdown shutdown_fn;
    pfn_nvmlDeviceGetHandleByPciBusId_v2 get_by_pci_fn;
    pfn_nvmlDeviceGetPowerUsage get_power_fn;
    pfn_nvmlDeviceGetTotalEnergyConsumption get_energy_fn;
    pfn_nvmlDeviceGetTemperature get_temp_fn;
    pfn_nvmlDeviceGetClockInfo get_clock_fn;
    int ready;

    volatile int sampling;
    pthread_t thread;
    double sum_watts;
    double max_watts;
    double min_watts;
    int n_samples;
    unsigned int last_sm_mhz;
    unsigned int last_mem_mhz;
    unsigned int last_temp_c;
    unsigned long long energy_start_mj;
    unsigned long long energy_end_mj;
    double t_start_s;
    double t_end_s;
} f64_nvml_t;

static inline double f64_nvml_mono_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int f64_nvml_init(f64_nvml_t *nv, int cuda_dev_idx) {
    memset(nv, 0, sizeof(*nv));
    if (cudaDeviceGetPCIBusId(nv->pci_bus_id, sizeof(nv->pci_bus_id), cuda_dev_idx) != cudaSuccess) {
        return -1;
    }
    nv->lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!nv->lib) return -2;
    nv->init_fn = (pfn_nvmlInit_v2)dlsym(nv->lib, "nvmlInit_v2");
    nv->shutdown_fn = (pfn_nvmlShutdown)dlsym(nv->lib, "nvmlShutdown");
    nv->get_by_pci_fn = (pfn_nvmlDeviceGetHandleByPciBusId_v2)dlsym(nv->lib, "nvmlDeviceGetHandleByPciBusId_v2");
    nv->get_power_fn = (pfn_nvmlDeviceGetPowerUsage)dlsym(nv->lib, "nvmlDeviceGetPowerUsage");
    nv->get_energy_fn = (pfn_nvmlDeviceGetTotalEnergyConsumption)dlsym(nv->lib, "nvmlDeviceGetTotalEnergyConsumption");
    nv->get_temp_fn = (pfn_nvmlDeviceGetTemperature)dlsym(nv->lib, "nvmlDeviceGetTemperature");
    nv->get_clock_fn = (pfn_nvmlDeviceGetClockInfo)dlsym(nv->lib, "nvmlDeviceGetClockInfo");

    if (!nv->init_fn || !nv->get_by_pci_fn || !nv->get_power_fn) return -3;
    if (nv->init_fn() != NVML_SUCCESS) return -4;
    if (nv->get_by_pci_fn(nv->pci_bus_id, &nv->dev) != NVML_SUCCESS) return -5;
    nv->ready = 1;
    return 0;
}

static inline double f64_nvml_read_watts_once(f64_nvml_t *nv) {
    if (!nv->ready) return -1.0;
    unsigned int mw = 0;
    if (nv->get_power_fn(nv->dev, &mw) != NVML_SUCCESS) return -1.0;
    return (double)mw * 1e-3;
}

static void *f64_nvml_sampler_loop(void *arg) {
    f64_nvml_t *nv = (f64_nvml_t *)arg;
    /* Wait 200 ms for GPU boost clocks & VRMs to settle into steady state during 2s burst */
    usleep(200000);
    while (nv->sampling) {
        unsigned int mw = 0;
        if (nv->get_power_fn(nv->dev, &mw) == NVML_SUCCESS) {
            double w = (double)mw * 1e-3;
            nv->sum_watts += w;
            if (nv->n_samples == 0 || w < nv->min_watts) nv->min_watts = w;
            if (nv->n_samples == 0 || w > nv->max_watts) nv->max_watts = w;
            nv->n_samples++;
        }
        if (nv->get_clock_fn) {
            nv->get_clock_fn(nv->dev, 1, &nv->last_sm_mhz);  /* NVML_CLOCK_SM = 1 */
            nv->get_clock_fn(nv->dev, 2, &nv->last_mem_mhz); /* NVML_CLOCK_MEM = 2 */
        }
        if (nv->get_temp_fn) {
            nv->get_temp_fn(nv->dev, 0, &nv->last_temp_c);    /* NVML_TEMPERATURE_GPU = 0 */
        }
        usleep(10000); /* 10 ms = 100 Hz polling */
    }
    return NULL;
}

static inline void f64_nvml_start_burst(f64_nvml_t *nv) {
    if (!nv->ready) return;
    nv->sum_watts = 0.0;
    nv->min_watts = 0.0;
    nv->max_watts = 0.0;
    nv->n_samples = 0;
    nv->energy_start_mj = 0;
    nv->energy_end_mj = 0;
    nv->t_start_s = f64_nvml_mono_s();
    if (nv->get_energy_fn) nv->get_energy_fn(nv->dev, &nv->energy_start_mj);
    nv->sampling = 1;
    pthread_create(&nv->thread, NULL, f64_nvml_sampler_loop, nv);
}

typedef struct {
    double mean_watts;
    double min_watts;
    double max_watts;
    double energy_avg_watts;
    int n_samples;
    unsigned int sm_mhz;
    unsigned int mem_mhz;
    unsigned int temp_c;
} f64_power_reading_t;

static inline f64_power_reading_t f64_nvml_stop_burst(f64_nvml_t *nv) {
    f64_power_reading_t r;
    memset(&r, 0, sizeof(r));
    if (!nv->ready) return r;
    nv->sampling = 0;
    pthread_join(nv->thread, NULL);
    nv->t_end_s = f64_nvml_mono_s();
    if (nv->get_energy_fn) nv->get_energy_fn(nv->dev, &nv->energy_end_mj);
    r.n_samples = nv->n_samples;
    r.mean_watts = (nv->n_samples > 0) ? (nv->sum_watts / (double)nv->n_samples) : f64_nvml_read_watts_once(nv);
    r.min_watts = nv->min_watts;
    r.max_watts = nv->max_watts;
    double dt = nv->t_end_s - nv->t_start_s;
    if (dt > 0.05 && nv->energy_end_mj > nv->energy_start_mj) {
        r.energy_avg_watts = ((double)(nv->energy_end_mj - nv->energy_start_mj) * 1e-3) / dt;
    } else {
        r.energy_avg_watts = r.mean_watts;
    }
    r.sm_mhz = nv->last_sm_mhz;
    r.mem_mhz = nv->last_mem_mhz;
    r.temp_c = nv->last_temp_c;
    return r;
}

static inline double f64_nvml_measure_idle_watts(f64_nvml_t *nv, int duration_ms) {
    if (!nv->ready) return -1.0;
    int steps = duration_ms / 20;
    if (steps < 5) steps = 5;
    double sum = 0.0;
    int cnt = 0;
    for (int i = 0; i < steps; i++) {
        double w = f64_nvml_read_watts_once(nv);
        if (w >= 0.0) { sum += w; cnt++; }
        usleep(20000);
    }
    return (cnt > 0) ? (sum / (double)cnt) : -1.0;
}

static inline void f64_nvml_shutdown(f64_nvml_t *nv) {
    if (nv->ready && nv->shutdown_fn) nv->shutdown_fn();
    if (nv->lib) dlclose(nv->lib);
    nv->ready = 0;
}

#endif /* F64_NVML_POWER_H */
