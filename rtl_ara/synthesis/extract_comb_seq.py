import json, pathlib, re

out_dir = pathlib.Path("/mnt/d/CodeBase-708a/061-working-paper/R261029-k3-native-radio/notes/rtl_ppa_v2_clean_20261212")
logs_dir = pathlib.Path("/home/hxu/ara-codesign-ppa-v2-20261212/work_v2/logs")
libs = {
    "ASAP7_7nm": pathlib.Path("/home/hxu/ara-codesign-ppa/libs/asap7_RVT_TT_merged.lib"),
    "Nangate45": pathlib.Path("/home/hxu/ara-vlen2048/ppa_tools/nangate45_typical.lib"),
}

def parse_lib(p):
    areas = {}
    cur = None
    for line in p.read_text(errors="ignore").splitlines():
        m = re.match(r'\s*cell\s*\(\s*"?([^"\)\s]+)"?\s*\)\s*\{', line)
        if m:
            cur = m.group(1)
            continue
        if cur:
            am = re.match(r"\s*area\s*:\s*([0-9eE\.\+\-]+)\s*;", line)
            if am:
                areas[cur] = float(am.group(1))
                cur = None
    return areas

lib_areas = {k: parse_lib(v) for k, v in libs.items()}
data = json.loads((out_dir / "RTL_PPA_V2_CLEAN_SUMMARY.json").read_text())

for r in data["results"]:
    log = (logs_dir / f"{r['pdk']}__{r['module']}.log").read_text(errors="ignore")
    st = log.split("Printing statistics.")[-1]
    comb_a = seq_a = 0.0
    comb_c = seq_c = 0
    la = lib_areas[r["pdk"]]
    for m in re.finditer(r"^\s+([A-Za-z0-9_\$]+)\s+(\d+)\s*$", st, re.M):
        cname, cnt = m.group(1), int(m.group(2))
        if cname in la:
            a = la[cname] * cnt
            if "DFF" in cname.upper() or "LATCH" in cname.upper():
                seq_a += a
                seq_c += cnt
            else:
                comb_a += a
                comb_c += cnt
    r["comb_area_um2"] = round(comb_a, 5)
    r["seq_area_um2"] = round(seq_a, 5)
    r["comb_cells"] = comb_c
    r["seq_cells"] = seq_c

(out_dir / "RTL_PPA_V2_CLEAN_SUMMARY.json").write_text(json.dumps(data, indent=2))

# Rewrite clean markdown report with comb & seq area
lines = ["# Clean True-Baseline + Full Zvbc RTL/PPA Synthesis Report (2026-12-12)\n"]
for pdk in ["ASAP7_7nm", "Nangate45"]:
    lines.append(f"## {pdk}\n")
    lines.append("| Module | Cells (Comb/Seq) | Total Area (um2) | Comb Area (um2) | Seq Area (um2) | ABC Delay (ps) | vs True Base (%) | vs Legacy Base+Rot (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    sub = [r for r in data["results"] if r["pdk"] == pdk]
    tb = next(r["area_um2"] for r in sub if r["module"] == "lane_compute_true_base")
    lb = next(r["area_um2"] for r in sub if r["module"] == "lane_compute_base_with_rot")
    ab = next(r["area_um2"] for r in sub if r["module"] == "simd_alu_base")
    for r in sub:
        if r["module"].startswith("simd_alu"):
            vt = round((r["area_um2"] / ab - 1.0) * 100.0, 2)
            vl = "-"
        else:
            vt = round((r["area_um2"] / tb - 1.0) * 100.0, 2)
            vl = round((r["area_um2"] / lb - 1.0) * 100.0, 2)
        lines.append(
            f"| `{r['module']}` | {r['cells']} ({r['comb_cells']}/{r['seq_cells']}) | "
            f"{r['area_um2']:.2f} | {r['comb_area_um2']:.2f} | {r['seq_area_um2']:.2f} | "
            f"{r.get('abc_delay_ps', r.get('delay_ps', 0.0)):.2f} | {vt:+.2f}% | {vl if isinstance(vl, str) else f'{vl:+.2f}%'} |"
        )
    lines.append("")

(out_dir / "RTL_PPA_V2_CLEAN_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
