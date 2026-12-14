#!/usr/bin/env python3
"""Clean true-baseline + full Zvbc (VCLMUL+VCLMULH) + 4-ext RTL/PPA synthesis suite on BRJD313 WSL."""
import concurrent.futures
import datetime
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time

HOME = pathlib.Path.home()
SRC_DIR = HOME / "ara-codesign-ppa"
WORK_ROOT = HOME / "ara-codesign-ppa-v2-20261212"
SV2V = HOME / "ara-vlen2048" / "ppa_tools" / "sv2v"
ASAP7_LIB = WORK_ROOT / "libs" / "asap7_RVT_TT_merged.lib"
NG45_LIB = HOME / "ara-vlen2048" / "ppa_tools" / "nangate45_typical.lib"
OUT_WIN = pathlib.Path("/mnt/d/CodeBase-708a/061-working-paper/R261029-k3-native-radio/notes/rtl_ppa_v2_clean_20261212")

TOP_MODULES = [
    ("lane_compute_true_base", "True baseline (0,0,0,0: no VCMAC/VFCMAC/VCLMUL/VCROT)"),
    ("lane_compute_base_with_rot", "Legacy baseline (0,0,0,1: includes vcrot_unit)"),
    ("lane_compute_vcmac", "VCMAC only (1,0,0,0)"),
    ("lane_compute_vfcmac", "VFCMAC only (0,1,0,0)"),
    ("lane_compute_vclmul_full", "Full Zvbc VCLMUL+VCLMULH only (0,0,1,0)"),
    ("lane_compute_allext4_full", "All 4 extensions w/ full Zvbc (1,1,1,1)"),
    ("simd_alu_base", "Isolated SIMD ALU baseline"),
    ("simd_alu_vclmul_full", "Isolated SIMD ALU w/ full Zvbc (VCLMUL+VCLMULH)"),
]


def setup_rtl():
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    shutil.copytree(SRC_DIR, WORK_ROOT)
    (WORK_ROOT / "work_v2" / "ys").mkdir(parents=True, exist_ok=True)
    (WORK_ROOT / "work_v2" / "logs").mkdir(parents=True, exist_ok=True)

    # 1. Patch ara_pkg.sv: add VCLMULH after VCLMUL
    pkg_p = WORK_ROOT / "rtl" / "include_src" / "ara_pkg.sv"
    pkg_txt = pkg_p.read_text(encoding="utf-8")
    assert "VCLMUL," in pkg_txt, "VCLMUL not found in ara_pkg.sv"
    if "VCLMULH" not in pkg_txt:
        pkg_txt = pkg_txt.replace("VCLMUL,", "VCLMUL, VCLMULH,", 1)
        pkg_p.write_text(pkg_txt, encoding="utf-8")

    # 2. Patch simd_alu.sv: add VCLMULH high-64 XOR tree gated by EnableVCLMUL
    alu_p = WORK_ROOT / "rtl" / "simd_alu.sv"
    alu_txt = alu_p.read_text(encoding="utf-8")
    needle = """        VCLMUL: if (EnableVCLMUL) begin
          logic [63:0] clmul_lo;
          clmul_lo = '0;
          for (int i = 0; i < 64; i++) begin
            clmul_lo = clmul_lo ^ ({64{operand_b_i[i]}} & (operand_a_i << i));
          end
          res = clmul_lo;
        end"""
    replacement = needle + """
        // Zvbc carry-less multiply, high 64 bits of the 128-bit polynomial product.
        VCLMULH: if (EnableVCLMUL) begin
          logic [63:0] clmul_hi;
          clmul_hi = '0;
          for (int i = 1; i < 64; i++) begin
            clmul_hi = clmul_hi ^ ({64{operand_b_i[i]}} & (operand_a_i >> (64 - i)));
          end
          res = clmul_hi;
        end"""
    assert needle in alu_txt, "VCLMUL block not found in simd_alu.sv"
    alu_txt = alu_txt.replace(needle, replacement, 1)
    alu_p.write_text(alu_txt, encoding="utf-8")

    # 3. Patch wrappers.sv: add EnableVCROT parameter to lane_compute_top + full matrix wrappers
    wrap_p = WORK_ROOT / "rtl" / "wrappers.sv"
    wrap_txt = wrap_p.read_text(encoding="utf-8")
    old_params = """module lane_compute_top import ara_pkg::*; import rvv_pkg::*; #(
  parameter bit EnableVCMAC  = 1'b0,
  parameter bit EnableVFCMAC = 1'b0,
  parameter bit EnableVCLMUL = 1'b0
) ("""
    new_params = """module lane_compute_top import ara_pkg::*; import rvv_pkg::*; #(
  parameter bit EnableVCMAC  = 1'b0,
  parameter bit EnableVFCMAC = 1'b0,
  parameter bit EnableVCLMUL = 1'b0,
  parameter bit EnableVCROT  = 1'b0
) ("""
    assert old_params in wrap_txt, "lane_compute_top params not found"
    wrap_txt = wrap_txt.replace(old_params, new_params, 1)

    old_rot = """  vcrot_unit i_rot (
    .data_i(operand_a_i), .shamt_i(shamt_i), .sew_i(vsew_i[1:0]), .data_o(rot_res)
  );"""
    new_rot = """  generate
    if (EnableVCROT) begin : gen_vcrot
      vcrot_unit i_rot (
        .data_i(operand_a_i), .shamt_i(shamt_i), .sew_i(vsew_i[1:0]), .data_o(rot_res)
      );
    end else begin : gen_no_vcrot
      assign rot_res = '0;
    end
  endgenerate"""
    assert old_rot in wrap_txt, "vcrot_unit instantiation not found"
    wrap_txt = wrap_txt.replace(old_rot, new_rot, 1)

    extra_wrappers = """

module simd_alu_vclmul_full import ara_pkg::*; import rvv_pkg::*; (
  input  elen_t operand_a_i, input elen_t operand_b_i, input logic valid_i,
  input  logic vm_i, input logic [7:0] mask_i, input logic narrowing_select_i,
  input  ara_op_e op_i, input vew_e vew_i, output vxsat_t vxsat_o,
  input  logic [7:0] rm, input vxrm_t vxrm_i, output elen_t result_o
);
  simd_alu_top #(.EnableVCLMUL(1'b1)) i (.*);
endmodule

module lane_compute_true_base import ara_pkg::*; import rvv_pkg::*; (
  input  logic clk_i, input logic rst_ni,
  input  elen_t operand_a_i, input elen_t operand_b_i, input elen_t operand_c_i,
  input  logic [7:0] mask_i, input ara_op_e op_i, input vew_e vsew_i,
  input  vxrm_t vxrm_i, input logic valid_i, input logic ready_i,
  input  logic [1:0] unit_sel_i, input logic [5:0] shamt_i,
  output elen_t result_o, output logic valid_o, output logic ready_o, output vxsat_t vxsat_o
);
  lane_compute_top #(.EnableVCMAC(1'b0), .EnableVFCMAC(1'b0), .EnableVCLMUL(1'b0), .EnableVCROT(1'b0)) i (.*);
endmodule

module lane_compute_base_with_rot import ara_pkg::*; import rvv_pkg::*; (
  input  logic clk_i, input logic rst_ni,
  input  elen_t operand_a_i, input elen_t operand_b_i, input elen_t operand_c_i,
  input  logic [7:0] mask_i, input ara_op_e op_i, input vew_e vsew_i,
  input  vxrm_t vxrm_i, input logic valid_i, input logic ready_i,
  input  logic [1:0] unit_sel_i, input logic [5:0] shamt_i,
  output elen_t result_o, output logic valid_o, output logic ready_o, output vxsat_t vxsat_o
);
  lane_compute_top #(.EnableVCMAC(1'b0), .EnableVFCMAC(1'b0), .EnableVCLMUL(1'b0), .EnableVCROT(1'b1)) i (.*);
endmodule

module lane_compute_vcmac import ara_pkg::*; import rvv_pkg::*; (
  input  logic clk_i, input logic rst_ni,
  input  elen_t operand_a_i, input elen_t operand_b_i, input elen_t operand_c_i,
  input  logic [7:0] mask_i, input ara_op_e op_i, input vew_e vsew_i,
  input  vxrm_t vxrm_i, input logic valid_i, input logic ready_i,
  input  logic [1:0] unit_sel_i, input logic [5:0] shamt_i,
  output elen_t result_o, output logic valid_o, output logic ready_o, output vxsat_t vxsat_o
);
  lane_compute_top #(.EnableVCMAC(1'b1), .EnableVFCMAC(1'b0), .EnableVCLMUL(1'b0), .EnableVCROT(1'b0)) i (.*);
endmodule

module lane_compute_vfcmac import ara_pkg::*; import rvv_pkg::*; (
  input  logic clk_i, input logic rst_ni,
  input  elen_t operand_a_i, input elen_t operand_b_i, input elen_t operand_c_i,
  input  logic [7:0] mask_i, input ara_op_e op_i, input vew_e vsew_i,
  input  vxrm_t vxrm_i, input logic valid_i, input logic ready_i,
  input  logic [1:0] unit_sel_i, input logic [5:0] shamt_i,
  output elen_t result_o, output logic valid_o, output logic ready_o, output vxsat_t vxsat_o
);
  lane_compute_top #(.EnableVCMAC(1'b0), .EnableVFCMAC(1'b1), .EnableVCLMUL(1'b0), .EnableVCROT(1'b0)) i (.*);
endmodule

module lane_compute_vclmul_full import ara_pkg::*; import rvv_pkg::*; (
  input  logic clk_i, input logic rst_ni,
  input  elen_t operand_a_i, input elen_t operand_b_i, input elen_t operand_c_i,
  input  logic [7:0] mask_i, input ara_op_e op_i, input vew_e vsew_i,
  input  vxrm_t vxrm_i, input logic valid_i, input logic ready_i,
  input  logic [1:0] unit_sel_i, input logic [5:0] shamt_i,
  output elen_t result_o, output logic valid_o, output logic ready_o, output vxsat_t vxsat_o
);
  lane_compute_top #(.EnableVCMAC(1'b0), .EnableVFCMAC(1'b0), .EnableVCLMUL(1'b1), .EnableVCROT(1'b0)) i (.*);
endmodule

module lane_compute_allext4_full import ara_pkg::*; import rvv_pkg::*; (
  input  logic clk_i, input logic rst_ni,
  input  elen_t operand_a_i, input elen_t operand_b_i, input elen_t operand_c_i,
  input  logic [7:0] mask_i, input ara_op_e op_i, input vew_e vsew_i,
  input  vxrm_t vxrm_i, input logic valid_i, input logic ready_i,
  input  logic [1:0] unit_sel_i, input logic [5:0] shamt_i,
  output elen_t result_o, output logic valid_o, output logic ready_o, output vxsat_t vxsat_o
);
  lane_compute_top #(.EnableVCMAC(1'b1), .EnableVFCMAC(1'b1), .EnableVCLMUL(1'b1), .EnableVCROT(1'b1)) i (.*);
endmodule
"""
    wrap_txt = wrap_txt + extra_wrappers
    wrap_p.write_text(wrap_txt, encoding="utf-8")

    # 4. Run sv2v -> work_v2/ppa_all_v2.v
    inc = WORK_ROOT / "rtl" / "include_src"
    rtl = WORK_ROOT / "rtl"
    sv_files = [
        inc / "cf_math_pkg.sv",
        inc / "riscv_pkg.sv",
        inc / "rvv_pkg.sv",
        inc / "axi_pkg.sv",
        inc / "fpnew_pkg.sv",
        inc / "ara_pkg.sv",
        rtl / "serdiv.sv",
        rtl / "simd_alu.sv",
        rtl / "simd_mul.sv",
        rtl / "simd_div.sv",
        rtl / "wrappers.sv",
    ]
    out_v = WORK_ROOT / "work_v2" / "ppa_all_v2.v"
    cc_inc = "/home/hxu/ara-vlen2048/ara/hardware/deps/common_cells/include"
    cmd = [str(SV2V), "-D", "SYNTHESIS", f"-I{inc}", f"-I{rtl}", f"-I{cc_inc}"] + [str(f) for f in sv_files]
    print("Running sv2v...", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("sv2v STDERR:", res.stderr, flush=True)
        raise RuntimeError(f"sv2v failed: rc={res.returncode}")
    # Append the clean Verilog-2005 lzc module from original ppa_all.v (Yosys 0.9 compatible)
    orig_v = pathlib.Path("/home/hxu/ara-codesign-ppa/work/ppa_all.v").read_text(encoding="utf-8")
    lzc_idx = orig_v.find("\nmodule lzc ")
    if lzc_idx < 0:
        raise RuntimeError("Could not find module lzc in original ppa_all.v")
    full_v = res.stdout + "\n" + orig_v[lzc_idx:]
    out_v.write_text(full_v, encoding="utf-8")
    print(f"sv2v OK: {out_v} ({len(full_v)} bytes)", flush=True)
    return out_v


def parse_lib_areas(lib_path: pathlib.Path) -> dict:
    txt = lib_path.read_text(encoding="utf-8", errors="ignore")
    areas = {}
    cur = None
    for line in txt.splitlines():
        m = re.match(r'\s*cell\s*\(\s*"?([^"\)\s]+)"?\s*\)\s*\{', line)
        if m:
            cur = m.group(1)
            continue
        if cur:
            am = re.match(r'\s*area\s*:\s*([0-9eE\.\+\-]+)\s*;', line)
            if am:
                areas[cur] = float(am.group(1))
                cur = None
    return areas


def run_one_synth(args):
    pdk, lib_path, mod, desc, verilog_v = args
    t0 = time.time()
    ys_p = WORK_ROOT / "work_v2" / "ys" / f"{pdk}__{mod}.ys"
    log_p = WORK_ROOT / "work_v2" / "logs" / f"{pdk}__{mod}.log"
    ys_txt = f"""read_verilog {verilog_v}
hierarchy -check -top {mod}
proc; opt; flatten; opt
techmap; opt
setundef -zero
dfflibmap -liberty {lib_path}
abc -liberty {lib_path} -D 500 -script +strash;dch;map,-D,500;topo;stime
stat -liberty {lib_path}
"""
    ys_p.write_text(ys_txt, encoding="utf-8")
    res = subprocess.run(["yosys", "-s", str(ys_p)], capture_output=True, text=True)
    full_log = res.stdout + "\n" + res.stderr
    log_p.write_text(full_log, encoding="utf-8")
    dt = round(time.time() - t0, 1)
    if res.returncode != 0:
        return {"pdk": pdk, "module": mod, "desc": desc, "ok": False, "rc": res.returncode, "sec": dt, "err": res.stderr[-500:]}

    # Parse final stat block
    cells_m = re.findall(r"Number of cells:\s+(\d+)", full_log)
    area_m = re.findall(r"Chip area for module[^:]*:\s+([0-9\.]+)", full_log)
    seq_area_m = re.findall(r"of which used for sequential elements:\s+([0-9\.]+)", full_log)
    delay_m = re.findall(r"Delay\s*=\s*([0-9\.]+)\s*ps", full_log)
    return {
        "pdk": pdk,
        "module": mod,
        "desc": desc,
        "ok": True,
        "sec": dt,
        "cells": int(cells_m[-1]) if cells_m else None,
        "area_um2": float(area_m[-1]) if area_m else None,
        "seq_area_um2": float(seq_area_m[-1]) if seq_area_m else None,
        "comb_area_um2": round(float(area_m[-1]) - float(seq_area_m[-1]), 4) if (area_m and seq_area_m) else None,
        "abc_delay_ps": float(delay_m[-1]) if delay_m else None,
        "log": str(log_p),
    }


def main():
    t_all = time.time()
    out_v = setup_rtl()
    jobs = []
    for pdk, lib in [("ASAP7_7nm", ASAP7_LIB), ("Nangate45", NG45_LIB)]:
        for mod, desc in TOP_MODULES:
            jobs.append((pdk, lib, mod, desc, out_v))

    print(f"Launching {len(jobs)} parallel Yosys/ABC synthesis jobs...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(run_one_synth, jobs):
            results.append(r)
            print(f"  DONE {r['pdk']} {r['module']}: ok={r['ok']} area={r.get('area_um2')} delay={r.get('abc_delay_ps')}ps ({r['sec']}s)", flush=True)

    # Compute clean deltas vs true_base and vs base_with_rot
    by_pdk = {}
    for r in results:
        by_pdk.setdefault(r["pdk"], {})[r["module"]] = r

    for pdk, d in by_pdk.items():
        tb = d.get("lane_compute_true_base", {}).get("area_um2")
        br = d.get("lane_compute_base_with_rot", {}).get("area_um2")
        ab = d.get("simd_alu_base", {}).get("area_um2")
        for mod, r in d.items():
            a = r.get("area_um2")
            if a and tb and mod.startswith("lane_compute_"):
                r["delta_vs_true_base_pct"] = round((a - tb) / tb * 100.0, 4)
            if a and br and mod.startswith("lane_compute_"):
                r["delta_vs_base_with_rot_pct"] = round((a - br) / br * 100.0, 4)
            if a and ab and mod.startswith("simd_alu_"):
                r["delta_vs_alu_base_pct"] = round((a - ab) / ab * 100.0, 4)

    OUT_WIN.mkdir(parents=True, exist_ok=True)
    (OUT_WIN / "logs").mkdir(exist_ok=True)
    for f in (WORK_ROOT / "work_v2" / "logs").glob("*.log"):
        shutil.copy2(f, OUT_WIN / "logs" / f.name)

    summary = {
        "generated_at": datetime.datetime.now().isoformat(),
        "elapsed_seconds": round(time.time() - t_all, 1),
        "work_root_wsl": str(WORK_ROOT),
        "notes": [
            "true_base has EnableVCMAC=0, EnableVFCMAC=0, EnableVCLMUL=0, EnableVCROT=0 (fixes prior baseline that unconditionally included vcrot_unit).",
            "EnableVCLMUL now includes BOTH VCLMUL (low-64 XOR tree) and VCLMULH (high-64 XOR tree), matching functional Zvbc CRC-24A RTL simulation.",
            "area_um2 is full mapped cell area (combinational + sequential) from Yosys stat -liberty; seq_area_um2 and comb_area_um2 are broken out separately.",
        ],
        "results": results,
    }
    (OUT_WIN / "RTL_PPA_V2_CLEAN_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    lines = ["# Clean True-Baseline + Full Zvbc RTL/PPA Synthesis Report (2026-12-12)\n"]
    for pdk in ["ASAP7_7nm", "Nangate45"]:
        lines.append(f"## {pdk}\n")
        lines.append("| Module | Cells | Total Area (um2) | Comb Area (um2) | Seq Area (um2) | ABC Delay (ps) | vs True Base (%) | vs Legacy Base+Rot (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mod, _ in TOP_MODULES:
            r = by_pdk[pdk][mod]
            lines.append(
                f"| `{mod}` | {r.get('cells')} | {r.get('area_um2')} | {r.get('comb_area_um2')} | {r.get('seq_area_um2')} | {r.get('abc_delay_ps')} | {r.get('delta_vs_true_base_pct', r.get('delta_vs_alu_base_pct', '-'))} | {r.get('delta_vs_base_with_rot_pct', '-')} |"
            )
        lines.append("")
    (OUT_WIN / "RTL_PPA_V2_CLEAN_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"ALL DONE in {round(time.time()-t_all, 1)}s -> {OUT_WIN}", flush=True)


if __name__ == "__main__":
    main()
