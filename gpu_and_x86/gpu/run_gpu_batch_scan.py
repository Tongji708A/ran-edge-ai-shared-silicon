#!/usr/bin/env python3
"""Build and measure the F64 full-slot RTX 5090 lookaside pipeline at fixed Qm=4."""
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

BATCHES = (1, 8, 16, 32, 39, 42, 48, 64)
ROOT = Path(__file__).resolve().parent

def build():
    source = (ROOT / "bench_e2e_pipeline.cu").read_text()
    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f"Unexpected F64 source anchor: {old}")
        source = source.replace(old, new)

    replace("int main(void) {", "int main(int argc, char **argv) {")
    replace("    const int b_list[4] = {1, 4, 16, 64};",
            '    if (argc != 2) return 2;\n    const int b_list[] = {atoi(argv[1])};\n'
            '    if (b_list[0] < 1 || b_list[0] > 64) return 2;')
    replace("    const int iter_list[2] = {5, 8};", "    const int iter_list[] = {5};")
    replace("for (int ci = 0; ci < 3; ci++)", "for (int ci = 1; ci < 2; ci++)")
    replace("for (int bi = 0; bi < 4; bi++)", "for (int bi = 0; bi < 1; bi++)")
    replace("for (int ii = 0; ii < 2; ii++)", "for (int ii = 0; ii < 1; ii++)")
    replace("40MHz_106PRB_64QAM_C4_Z384\",  40, 2048, 1272,  4, 1, 384, 22896",
            "40MHz_106PRB_16QAM_C4_Z384\",  40, 2048, 1272,  4, 1, 384, 15264")
    replace("sqrtf(42.0f)", "sqrtf(10.0f)")
    replace("6.48074070f; /* sqrt(42) */", "3.16227766f; /* sqrt(10) */")
    replace("(4.0f - (1.0f - 2.0f * b[2]) * (2.0f - (1.0f - 2.0f * b[4])))",
            "(2.0f - (1.0f - 2.0f * b[2]))")
    replace("(4.0f - (1.0f - 2.0f * b[3]) * (2.0f - (1.0f - 2.0f * b[5])))",
            "(2.0f - (1.0f - 2.0f * b[3]))")
    replace("float l[6];", "float l[4];")
    replace("(4.0f - au)", "(2.0f - au)")
    replace("(4.0f - av)", "(2.0f - av)")
    replace("    l[4] = (2.0f - fabsf(au - 4.0f)) * sc;\n"
            "    l[5] = (2.0f - fabsf(av - 4.0f)) * sc;\n", "")
    for token in ("(size_t)idx * 6", "q < 6", "E_cb / 6", "in_cb[r * 6 + q]",
                  "cfg.n_re * 6", "cfg.e_per_cb / 6", "dst_e[r * 6 + q]",
                  "(ds * cfg.n_re + k) * 6"):
        replace(token, token.replace("6", "4"))
    replace("        /* Synthesize 1 golden slot", "        const int input_slots = b_list[0];\n"
            "        const int slot_words = N_TOTAL_SYM * cfg.n_fft;\n"
            "        uint8_t *gold = (uint8_t *)malloc((size_t)input_slots * tb_bytes);\n"
            "        int32_t *iq = (int32_t *)malloc((size_t)input_slots * slot_words * sizeof(int32_t));\n"
            "        for (int slot = 0; slot < input_slots; slot++) {\n"
            "        /* Synthesize 1 golden slot")
    replace("F64_SEED_BASE + (uint64_t)(cfg.bw_mhz * 999);",
            "F64_SEED_BASE + (uint64_t)(cfg.bw_mhz * 999) + ((uint64_t)slot << 32);")
    replace("            f64_bg1_encode_bits(cfg.z, msg_bits, code_bits);",
            "            if (f64_bg1_encode_bits(cfg.z, msg_bits, code_bits) ||\n"
            "                f64_bg1_check_syndrome(cfg.z, code_bits)) return 3;")
    end = source.index("        /* Sweep batch sizes")
    source = source[:end] + """        memcpy(gold + (size_t)slot * tb_bytes, h_gold_tb, tb_bytes);
        memcpy(iq + (size_t)slot * slot_words, h_gold_time_q15, (size_t)slot_words * sizeof(int32_t));
        free(h_gold_time_q15);
        free(h_freq_1slot);
        free(h_slot_coded);
        free(h_gold_tb);
        }

""" + source[end:]
    replace("                       h_gold_time_q15,", "                       iq + (size_t)b * slot_words,")
    replace("if (got_tb[i] != h_gold_tb[i])", "if (got_tb[i] != gold[(size_t)b * tb_bytes + i])")
    replace("        free(h_gold_time_q15);\n        free(h_freq_1slot);\n"
            "        free(h_slot_coded);\n        free(h_gold_tb);",
            "        free(iq);\n        free(gold);", count=2)
    # The first free block is inside fixture construction and must retain the per-slot frees.
    replace("        free(iq);\n        free(gold);\n        }",
            "        free(h_gold_time_q15);\n        free(h_freq_1slot);\n"
            "        free(h_slot_coded);\n        free(h_gold_tb);\n        }")
    replace("int do_pwr = (n_iters == 8 && (B == 1 || B == 16 || B == 64));", "int do_pwr = 1;")
    replace("                    f64_nvml_start_burst(&nv);",
            '                    fprintf(stderr, "POWER_BEGIN\\n");\n'
            "                    f64_nvml_start_burst(&nv);")
    replace("< 2200000.0", "< 6000000.0")
    replace("                    pwr = f64_nvml_stop_burst(&nv);",
            '                    pwr = f64_nvml_stop_burst(&nv);\n'
            '                    fprintf(stderr, "POWER_END\\n");')
    replace('                printf("      \\"batch_slots\\": %d,\\n", B);',
            '                printf("      \\"batch_slots\\": %d,\\n", B);\n'
            '                printf("      \\"host_e2e_max_us\\": %.6f,\\n", e2e_samples[TRIALS - 1]);')
    gen = ROOT / "controlled_40mhz.cu"
    gen.write_text(source)
    toolkit = Path(os.environ["CUDA_HOME"]) if "CUDA_HOME" in os.environ else Path.home() / "venvs/vllm_omni/lib/python3.12/site-packages/nvidia/cu13"
    library = toolkit / ("lib64" if (toolkit / "lib64").is_dir() else "lib")
    subprocess.run([toolkit / "bin/nvcc", "-O3", "-arch=sm_120", "-ccbin=/usr/bin/g++",
                    f"-L{library}", "-Xlinker", f"-rpath={library}", "-o", ROOT / "controlled_40mhz",
                    gen, "-l:libcufft.so.12", "-ldl", "-lpthread"], check=True)
    return hashlib.sha256(gen.read_bytes()).hexdigest()

def query(gpu, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True, timeout=3).strip()

def measure(out, gpu, env, batch, source_hash):
    path = out / f"gpu_B{batch}.raw.json"
    log = out / f"gpu_B{batch}.stderr"
    samples = []
    with path.open("w") as output, log.open("w") as stderr:
        run = subprocess.Popen([ROOT / "controlled_40mhz", str(batch)],
                               stdout=output, stderr=stderr, env=env)
        while run.poll() is None:
            phase = log.read_text()
            if "POWER_BEGIN" in phase and "POWER_END" not in phase:
                started = time.monotonic()
                sample = query(gpu, "power.draw,clocks.sm,temperature.gpu")
                if "POWER_END" not in log.read_text():
                    watts, sm_mhz, temp = map(float, sample.split(", "))
                    samples.append(dict(monotonic_s=started, watts=watts, sm_mhz=sm_mhz, temp_c=temp))
            time.sleep(.15)
        if run.returncode:
            raise RuntimeError(f"B={batch} exit={run.returncode}: {log.read_text()}")
    raw = json.loads(path.read_text())
    row, = raw["results"]
    if row["tb_byte_errors"] or row["tb_crc24a_failures"] or not samples:
        raise RuntimeError(f"B={batch}: correctness or power capture failed, see {path}")
    t = row["host_e2e_pinned_us"]
    return dict(run_id=f"{os.environ.get('RCQ_JOB', 'manual')}.B{batch}",
                config=dict(bw_mhz=40, prb=106, qm=4, C=4, Z=384, I_max=5, B=batch,
                            seed="0x20261118 + 40*999 + (slot<<32)",
                            waveform="Seeded BG1/16QAM OFDM, 14x2048 Q15 per slot, 12 data symbols"),
                cores=dict(host_affinity=sorted(os.sched_getaffinity(0)), gpu=gpu),
                samples=raw["trials"], p50=t["p50_us"], p95=t["p95_us"],
                p99=t["p99_us"], max=row["host_e2e_max_us"], unit="us",
                time_scope="synchronous host submission to batch completion, ready inputs",
                amortized=dict(p50=t["p50_us"]/batch, p95=t["p95_us"]/batch,
                               p99=t["p99_us"]/batch, max=row["host_e2e_max_us"]/batch),
                power_w=statistics.mean(s["watts"] for s in samples),
                power_scope="nvidia-smi card-only, sustained workload window in same process",
                power_samples=samples, raw_file=path.name, source_sha256=source_hash)

def main():
    out = Path("results")
    out.mkdir(exist_ok=True)
    source_hash = build()
    if os.environ.get("AUDIT_BUILD_ONLY") == "1":
        return
    selected = os.environ["CUDA_VISIBLE_DEVICES"]
    if "," in selected:
        raise ValueError("requires exactly one reserved GPU")
    device = query(selected, "uuid,name")
    gpu, name = device.split(", ", 1)
    if name != "NVIDIA GeForce RTX 5090":
        raise RuntimeError(device)
    env = os.environ.copy()
    for label in ("PIPE", "LOG"):
        directory = ROOT / ("mps-" + label.lower())
        directory.mkdir()
        env[f"CUDA_MPS_{label}_DIRECTORY"] = str(directory)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    subprocess.run(["nvidia-cuda-mps-control", "-d"], check=True, env=env)
    try:
        env.pop("CUDA_VISIBLE_DEVICES")
        if not subprocess.check_output(["nvidia-cuda-mps-control"], input="get_server_list\n",
                                       text=True, env=env).strip():
            print("Private MPS control accepted connection; server starts on first client.", flush=True)
        rows = []
        for batch in BATCHES:
            print(f"Starting B={batch}", flush=True)
            rows.append(measure(out, gpu, env, batch, source_hash))
            (out / "gpu_batch_scan.json").write_text(json.dumps(
                dict(machine=platform.node(), device=name, gpu_mode="private single-card CUDA MPS",
                     expected_batches=BATCHES, results=rows), indent=2) + "\n")
    finally:
        subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env, check=False)

if __name__ == "__main__":
    main()
