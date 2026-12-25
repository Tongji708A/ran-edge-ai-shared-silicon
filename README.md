# RAN/Edge-AI Shared Silicon

**PHY Co-Design for the 6G O-RAN AAL**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

This repository provides open-source kernels, measurement harnesses, inline DC power metering scripts, PULP Ara RTL patches, pre-placement synthesis summaries, and primary experimental datasets accompanying the manuscript:

> **Hao Xu**, **Raymond Knopp**, **Luhan Wang**, and **Chih-Lin I**,  
> *"RAN/Edge-AI Shared Silicon: PHY Co-Design for the 6G O-RAN AAL."*

Measurements span three heterogeneous hardware testbeds running the OpenAirInterface (OAI) suite:
- **Tongji University:** Primary multi-architecture measurements (SpacemiT K3, Intel Xeon 6 SoC with VRB2, Dual Xeon 6530, AMD Zen 4 7960X, Core i5-14400F, and NVIDIA RTX 5090), inline FNB58 DC power telemetry, shared runtime for applications for distributed units (dApps), PULP Ara RVV 1.0 RTL sweeps, and dual-library synthesis.
- **OpenXGLab, Beijing University of Posts and Telecommunications (BUPT):** Independent second SpacemiT K3 board and Duranta OAI branch cross-implementation validation of banked-TCM layered BG1 LDPC decoding.
- **EURECOM:** Upstream OpenAirInterface `riscv-k3-port` baseline and embedded Arm reference (Qualcomm IQ-9075).

## Repository Layout

| Directory | Contents | Paper Mapping |
| :--- | :--- | :--- |
| `k3_runtime/` | SpacemiT K3 RVV 1.0 / TCM C & assembly kernels, 40-MHz T6 receiver (`meter_40mhz_t6.c`), 8-arm T6 ablation (`t6_ablation.c`), 20-MHz Exp. B/C shared runtime (`paced_guard.c`, `k3_expc_ablation.c`, `k3_expc_dc.c`), `/dev/ai_dma` & TCM topology probes, IME-2 microbenchmarks, neural demapper closed-loop replay, and FNIRSI FNB58 USB-HID capture/integration scripts (`fnb58_dc/`) | Tests T1–T4, T6, T7; Figs. 2, 4, 6–9; Tables II, IV–VI; Supp. S-C & S-E (Tables S4–S6, S11, S12) |
| `gpu_and_x86/` | NVIDIA RTX 5090 40-MHz CUDA MPS batch pipeline (`B=1..64`) and NVML telemetry harness; Intel Xeon 6 AMX vs. AVX512-FP16 crossover (`xeon_k_scan.c`) and 100-MHz VRB2 7+7 / uncore-floor analysis | Tests T1–T3, T5, T6; Figs. 2, 3, 5, 7; Tables II–IV; Supp. S-A, S-B & S-E (Tables S1–S3, S10; Fig. S1) |
| `rtl_ara/` | PULP Ara RVV 1.0 (`11ce9fab`) RTL patches (`vcmac.vv`, `vfcmac.vv`, `vcrot.vx`, tested `Zvbc` `vclmul`/`vclmulh`, AXI latency injection), 7-configuration Verilator `VLEN`/`DLEN` sweep results (`ara_vlen2048_results.json`), and dual-library Yosys 0.9 + ABC pre-placement synthesis scripts & summaries (ASAP7 7 nm RVT TT & Nangate45) | Section V-A & V-B; Fig. 10; Supp. S-D (Tables S7–S9; Fig. S2) |
| `data/` | Primary JSON, JSONL, CSV, and TSV datasets backing all tables and figures:<br>• `k3_20261215_closure/`: 40-MHz T6 8-arm ablation (16k steps), 20-MHz Exp. C 5-round & TTL/Age sensitivity (114k slots), and synchronized FNB58 DC + 20-MHz Exp. C joint campaign (240k slots, 48k/arm, 3,682 CRC-8-verified HID frames)<br>• `k3_20261212_dc/`: Connected 40-MHz T6 DC runs (37,500 steps, 14.86 W mean DC) and 20-MHz Exp. B DC runs (60k slots)<br>• `cross_platform_t1_t4/`: Seven-engine T1–T4 benchmarks, neural demapper BLER, `VLEN`/`DLEN` scaling<br>• `k3_and_vrb2_audits/` & `host_comparison/`: TCM topology, IME-2 audit, VRB2 7+7 pipeline, and T5 service/nested AAL phase CSVs | All Main Tables I–VII, Figs. 1–11, and Supp. Tables S1–S12 |
| `scripts/` | Plotting (`make_plan_b_figures.py`) and automated manuscript consistency verification (`verify_plan_b.py`) | Reproducible figure generation |

## Headline Verified Measurements

- **40-MHz Paced RISC-V Uplink (T6, SpacemiT K3):** Combining 4× K3-X100 vectorized `FFTW3f` with 4× K3-A100 aligned layered $2Z$-mirrored TCM BG1 LDPC decoding and two-slot overlap meets **37,500/37,500** scheduled $500\;\mu\text{s}$ output deadlines (`446.5–455.8 μs` $p99$, `946.5–955.8 μs` steady-state same-payload $p99$) at **14.86 W** mean DC-branch input (`0.372 W/MHz`). Same-configuration 8-arm ablation (`data/k3_20261215_closure/t6_suite2_20261215.jsonl`) confirms that removing any of vectorization, TCM layout, or two-slot overlap causes missed deadlines.
- **20-MHz Shared PHY+AI Synchronized DC Campaign (T7 / Exp. C, 48,000 slots/arm):** 240,000 hardware-executed, host-paced 20 MHz NR PHY replay slots paired with 3,682 CRC-8-verified FNB58 HID frames (`data/k3_20261215_closure/k3expc_dc_full_20261215_044149/summary.json`):
  - **TTL at Delivery (Filtering Expired Outputs at Delivery Alone):** Prevents stale use (`0`), yet spends **54.4%** of AI compute on unusable results (`1,364.6 ms` total AI time, `22,732` post-execution drops) at `10.82 W`.
  - **Dual-Check (TCM, Pre-Dispatch + Delivery Freshness Checks):** Cuts wasted AI compute to **0.3%** (`550.7 ms`, **59.6% less total AI time than TTL at Delivery**), sustaining **16,757** valid deliveries (`698.2/s`: **12.0% fewer** than TTL-at-delivery's `19,033`, but **23.1% more** than DRAM's `13,616`), **0** expired applications, **0** ownership flags, **0** guard crossings, and `107/48,000` (`0.223%`) PHY misses at **10.78 W** mean DC-branch input (`10.63–10.86 W`, within `0.11 W` of PHY-only's `10.67 W`).
- **Pre-Silicon PULP Ara RTL Sweeps & Synthesis:** Across the 7-point `VLEN`/`DLEN` sweep, scaling from 512b/8L to 2048b/16L speeds up FP32 matrix multiplication by `3.99×` (`24,022` cycles), and through 4096b speeds up SoA complex dot products and polynomial FP16 GeLU by `3.99×` and `5.37×`. Cooperative 16/16 VRF partitioning cuts register-switching sequence cycles from `24,162` to `22,195` with zero spills. Under 40- and 100-cycle AXI latency injection, packed Q15 `vcmac.vv` speedup over unit-stride SoA RVV contracts from `1.97×` to `1.06×` and `1.05×`, falling below the combined ASAP7 delay-ratio threshold (`1.1267`).

## Measurement Boundaries & Open Notes

- **Power Scope:** All reported power figures use silicon-package (x86 RAPL), GPU-card (NVML/polling/energy counter), or board-DC (inline FNIRSI FNB58 on K3) boundaries, excluding server chassis, PSU conversion losses, cooling fans, host DIMMs, and fronthaul optics.
- **Metering Cadence:** The inline FNB58 streams USB-HID reports at 40-ms intervals (averaging four 10-ms voltage-current samples per report), capturing steady-state window power rather than inter-slot transients across $500\;\mu\text{s}$ NR slots.
- **O-RAN Conformance:** Evaluated partitions and proposed AAL extensions represent research prototypes and do not imply O-RAN Alliance certification.

## Related Open-Source Repositories

- **Tongji708A Lab Portal:** <https://github.com/Tongji708A>
- **NVIDIA Aerial cuPHY on RTX 5090 (`sm_120`) Patches & Logs:** <https://github.com/Tongji708A/aerial-cuphy-rtx5090>
- **OAI / Duranta K3 + VRB2 Signed Development Branch (`tongji/k3-vrb2-wip`):** <https://github.com/ab8266339/openairinterface5g/tree/tongji/k3-vrb2-wip>
- **Upstream Duranta / OpenAirInterface:** <https://github.com/duranta-project/openairinterface5g>

## Quick Verification

From the repository root, compare five published fields per run against the T7 summary for the three delivery-TTL and three full-TCM runs. This check reads archived JSON only; it does not reproduce the inline DC measurements or re-run synthesis.

```sh
python3 - <<'PY'
from pathlib import Path
import json

d = Path("data/k3_20261215_closure/k3expc_dc_full_20261215_044149")
rows = json.loads((d / "summary.json").read_text())["runs"]
keys = ("n_slots", "phy_misses", "ai_valid_on_time",
        "ai_total_compute_ms", "ai_wasted_compute_ms")
for tag in ("deliv_ttl", "full_tcm"):
    runs = [json.loads((d / f"{i}_{tag}.json").read_text()) for i in range(3)]
    for i, run in enumerate(runs):
        match = [x for x in rows if x["arm"] == tag and x["seed_off"] == i]
        if len(match) != 1 or any(run[k] != match[0][k] for k in keys):
            raise SystemExit(f"{tag} seed {i} differs from summary")
    print(tag, {k: round(sum(x[k] for x in runs), 3) for k in keys})
PY
```

`k3_runtime/fnb58_dc/recheck_dc.py` is an author-side check requiring the complete raw DC bundle, including paced timing files. `rtl_ara/synthesis/extract_comb_seq.py` is an author-side regeneration tool requiring the original synthesis inputs and writes outputs in place.

On a SpacemiT K3 board (Linux 6.18+, GCC 15+ with RVV 1.0 support and `/dev/tcm` + `/dev/ai_dma` enabled), the standalone C harnesses in `k3_runtime/` compile against the OAI/Duranta K3 operator libraries (`libd2_bailey_n1024.so`, `libd2_fftw_vla.so`, `libd5_ldpc_n1024.so`, `libd5_ldpc_vla.so`).

## Citation

```bibtex
@article{xu2026sharedsilicon,
  author  = {Xu, Hao and Knopp, Raymond and Wang, Luhan and I, Chih-Lin},
  title   = {{RAN/Edge-AI} Shared Silicon: {PHY} Co-Design for the {6G} {O-RAN} {AAL}},
  year    = {2026},
  note    = {Artifact Repository: https://github.com/Tongji708A/ran-edge-ai-shared-silicon}
}
```
