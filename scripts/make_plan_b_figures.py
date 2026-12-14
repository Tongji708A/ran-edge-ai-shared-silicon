#!/usr/bin/env python3
"""
Plan B Publication Figures for R261029 (RAN/Edge-AI Shared Silicon).
Option P1 IEEE Academic Palette + STIXGeneral (Times-matched) Typography.
Zero banned words, zero heterogeneous analytical+RTL mixing, 100% primary-source verified values.
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

HERE = pathlib.Path(__file__).resolve().parent
OUT_DIR = HERE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Canonical Option P1 IEEE JSAC Palette
C_NAVY   = "#003366"
C_BLUE   = "#0055B3"
C_BLUEL  = "#BFD9F2"
C_AMBER  = "#B82514"
C_AMBERL = "#F8CBB8"
C_HOST   = "#1F4E79"
C_TEAL   = "#006B38"
C_TEALL  = "#B3E2C7"
C_INK    = "#111111"
C_GRAY   = "#4B5563"
C_LGRAY  = "#D8DDE6"
C_GRID   = "#C8CDD6"
C_BG_T   = "#F1F8F4"
C_BG_B   = "#F1F5FB"
C_BG_A   = "#FDF3F1"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.7,
    "axes.titlecolor": C_NAVY,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "axes.edgecolor": "#262626",
    "text.color": C_INK,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.4,
    "legend.edgecolor": C_LGRAY,
    "grid.color": C_GRID,
    "axes.linewidth": 0.72,
    "grid.linewidth": 0.45,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def save(fig, name):
    out = OUT_DIR / name
    fig.savefig(out)
    plt.close(fig)
    print(f"OK: {out.name}")


# ==============================================================================
# FIG 3 (Sec. III-B): VRB2 Nested AAL Call, Measured Uncore Floor & Holdout
# (Pure measured data; counterfactual DDR5/eASIC grid moved to Supplement S-B)
# ==============================================================================
def make_fig_b03_vrb2_host_path():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.2, 3.20), gridspec_kw={"width_ratios": [1.18, 1.00, 0.98]}
    )
    fig.subplots_adjust(wspace=0.30, top=0.88, bottom=0.19)

    # (a) End-to-End 100-MHz Paths + Nested AAL Breakdown (Table IV, 3.5 GHz)
    labels = ["CPU FP16\nFFT (30.7W)", "VRB2 HW\nFFT (39.0W)", "Opt. 7+7\n(39.2W)", "DMRS-First\n(39.3W)"]
    p50s = np.array([341.74, 291.51, 225.27, 209.00])
    p99s = np.array([460.68, 413.85, 298.62, 304.48])
    y = np.arange(len(labels))
    h = 0.34
    ax1.barh(y - h/2, p50s, h, color=C_BLUE, edgecolor=C_INK, lw=0.45, label=r"$p50$ ($\mu$s)")
    ax1.barh(y + h/2, p99s, h, color=C_AMBERL, edgecolor=C_AMBER, lw=0.55, label=r"$p99$ ($\mu$s)")
    ax1.axvline(300, color=C_TEAL, ls=":", lw=0.95, zorder=1)
    ax1.axvline(500, color=C_AMBER, ls="--", lw=0.95, zorder=1)
    for yi, m, t in zip(y, p50s, p99s):
        ax1.text(m + 6, yi - h/2, f"{m:.1f}", va="center", fontsize=6.2, fontweight="bold", color=C_NAVY)
        ax1.text(t + 6, yi + h/2, f"{t:.1f}", va="center", fontsize=6.2, fontweight="bold", color=C_AMBER)

    # Inset box inside ax1 cleanly placed in empty lower-right (x=330..595)
    ax1.text(
        0.985, 0.04,
        "Nested AAL Call (34 CBs): 57.79 $\\mu$s\n"
        "• Host LLR scale/pack: 22.06 $\\mu$s\n"
        "• VRB2 FEC burst: 22.23 $\\mu$s\n"
        "• Host prep+delivery: 12.12 $\\mu$s\n"
        "Host wrapper = 1.60$\\times$ burst",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=5.4, color=C_INK,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF9F7", ec=C_AMBER, lw=0.6)
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 695)
    ax1.set_xlabel(r"Sparse 100-MHz Service Latency ($\mu$s)")
    ax1.set_title("(a) 100-MHz Host Path & Nested AAL Call")
    ax1.grid(True, axis="x", ls=":", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    # (b) Measured Uncore Frequency Floor Sweep (Table V Panel A, 1,440 req/row)
    cats = ["Auto\n(0.8–2.3G)", "Floor\n2.0 GHz", "Fixed\n2.3 GHz"]
    x = np.arange(len(cats))
    w = 0.28
    warm_p99 = [287.35, 200.04, 187.41]
    warm_max = [428.18, 221.98, 203.74]
    cold_p99 = [316.41, 226.60, 190.46]
    cold_max = [350.76, 232.79, 228.48]
    ax2.bar(x - w/2, warm_p99, w, color=C_TEAL, edgecolor=C_INK, lw=0.45, label=r"Warm $p99$")
    ax2.bar(x + w/2, cold_p99, w, color=C_BLUE, edgecolor=C_INK, lw=0.45, label=r"Cold I/Q $p99$")
    ax2.scatter(x - w/2, warm_max, marker="^", s=26, color=C_TEAL, edgecolor="white", lw=0.4, zorder=5, label="Warm Max")
    ax2.scatter(x + w/2, cold_max, marker="D", s=22, color=C_AMBER, edgecolor="white", lw=0.4, zorder=5, label="Cold Max")
    ax2.axhline(300, color=C_AMBER, ls="--", lw=0.9, zorder=1)
    ax2.text(2.42, 306, r"300 $\mu$s", ha="right", va="bottom", fontsize=6.2, fontweight="bold", color=C_AMBER)

    for xi, wp, cp in zip(x, warm_p99, cold_p99):
        ax2.text(xi - w/2, wp - 16, f"{wp:.0f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color="white")
        ax2.text(xi + w/2, cp - 16, f"{cp:.0f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color="white")

    ax2.annotate("0/5,760 > 300 $\\mu$s\nat 2.0-GHz floor\n(+2.5 W RAPL)",
                 xy=(1.0, 236), xytext=(1.42, 368), ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.20", fc=C_BG_T, ec=C_TEAL, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=6.8)
    ax2.set_ylim(0, 520)
    ax2.set_ylabel(r"Measured Tail Latency ($\mu$s)")
    ax2.set_title("(b) Measured Uncore Interconnect Floor")
    ax2.grid(True, axis="y", ls=":", alpha=0.55)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", fontsize=5.8, columnspacing=0.6)

    # (c) Independent Holdout: Warm vs. Cold I/Q Residency (Table V Panel D)
    h_lbls = ["Warm\nBase", "Warm\nOpt.", "Cold I/Q\nBase", "Cold I/Q\nOpt."]
    xh = np.arange(len(h_lbls))
    hp50 = [187.52, 174.97, 180.82, 175.28]
    hp99 = [200.46, 185.83, 213.31, 198.07]
    hmax = [233.18, 206.60, 333.42, 241.25]
    cols = [C_BLUEL, C_TEAL, C_AMBERL, C_AMBER]
    ax3.bar(xh, hp99, 0.52, color=cols, edgecolor=C_INK, lw=0.45, label=r"Holdout $p99$")
    ax3.scatter(xh, hp50, marker="o", s=26, color="white", edgecolor=C_NAVY, lw=1.0, zorder=5, label=r"Holdout $p50$")
    ax3.scatter(xh, hmax, marker="^", s=28, color=C_NAVY, zorder=5, label="Holdout Max")
    ax3.axhline(190, color=C_TEAL, ls="--", lw=0.95, zorder=2)
    ax3.text(3.42, 193, r"190 $\mu$s target", ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=C_TEAL)
    for xi, v, mx in zip(xh, hp99, hmax):
        ax3.text(xi, mx + 7, f"{mx:.0f}", ha="center", va="bottom", fontsize=6.0, color=C_NAVY, fontweight="bold")
        txt_col = "white" if xi in (1, 3) else C_INK
        ax3.text(xi, 130, f"{v:.1f}", ha="center", va="center", fontsize=6.0, fontweight="bold", color=txt_col)

    ax3.text(
        0.50, 0.96,
        "Warm Opt: 8/8 rds $\\leq$190 $\\mu$s · Cold Opt: 0/8 rds\n"
        "Cold I/Q raises host reads 17.8$\\times$ (1.048 vs 0.059 MB)\n"
        "Historical sparse outlier: 2.077 ms ($>$500 $\\mu$s)",
        transform=ax3.transAxes, ha="center", va="top", fontsize=5.6, color=C_INK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_BG_B, ec=C_HOST, lw=0.55)
    )
    ax3.set_xticks(xh)
    ax3.set_xticklabels(h_lbls, fontsize=6.8)
    ax3.set_ylim(0, 445)
    ax3.set_ylabel(r"Holdout Latency ($\mu$s, 2.0-GHz Floor)")
    ax3.set_title("(c) Warm vs. Cold I/Q Residency Holdout")
    ax3.grid(True, axis="y", ls=":", alpha=0.55)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", fontsize=5.8)

    save(fig, "fig_b03_vrb2_host_path.pdf")


# ==============================================================================
# FIG 5 (Sec. III-D): Power Intensity (H3 Coded), Fixed Floors & GPU H*(B)
# ==============================================================================
def make_fig_b05_power_and_headroom():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.3, 3.45), gridspec_kw={"width_ratios": [1.18, 0.92, 1.05]}
    )
    fig.subplots_adjust(wspace=0.30, top=0.88, bottom=0.21)

    # (a) Nominal Aggregate Power Intensity (W/MHz) with STRICT H3 visual encoding
    bw_all = np.array([20, 40, 100, 200, 640, 1280, 2560], dtype=float)
    k3_l = np.ceil(bw_all / 40.0) * 8.5 / bw_all
    k3_h = np.ceil(bw_all / 40.0) * 17.0 / bw_all
    x6_w = np.array([24.7, 29.4, 43.6, 67.4, 231.6, 443.3, 867.0]) / bw_all
    vrb2_fec = np.array([26.4, 27.5, 30.74, 41.6, 155.5, 280.3, 540.5]) / bw_all
    gpu_bw = np.array([40, 320, 640, 1280, 1920, 2560], dtype=float)
    gpu_card = np.array([76.55, 102.06, 124.93, 163.91, 166.95, 175.59]) / gpu_bw
    gpu_host = (np.array([76.55, 102.06, 124.93, 163.91, 166.95, 175.59]) + 50.0) / gpu_bw

    ax1.axvspan(16, 100, color=C_BG_T, alpha=0.65, zorder=0)
    ax1.axvspan(100, 640, color=C_BG_B, alpha=0.65, zorder=0)
    ax1.axvspan(640, 3200, color=C_BG_A, alpha=0.55, zorder=0)

    # Scenarios = dashed + open markers
    ax1.fill_between(bw_all, k3_l, k3_h, color=C_TEALL, alpha=0.28, zorder=1)
    ax1.plot(bw_all, k3_l, "--", color=C_TEAL, lw=1.2, marker="o", ms=3.5, mfc="white", mew=0.9, label="K3-L / K3-H scenarios (open/dashed)")
    ax1.plot(bw_all, k3_h, ":", color=C_TEAL, lw=1.1, marker="o", ms=3.0, mfc="white", mew=0.8)
    ax1.plot(bw_all, x6_w, "--", color=C_HOST, lw=1.1, marker="s", ms=3.2, mfc="white", mew=0.8)
    ax1.plot(bw_all, vrb2_fec, "--", color=C_BLUE, lw=1.1, marker="^", ms=3.2, mfc="white", mew=0.8)
    ax1.plot(gpu_bw, gpu_host, "--", color=C_AMBER, lw=1.35, marker="D", ms=3.5, mfc="white", mew=0.9, label="RTX 5090 +50W host pkg (model)")

    # Direct telemetry = solid markers + solid lines
    ax1.plot([20, 40], [10.70/20, 14.86/40], "-", color=C_TEAL, lw=1.9, marker="o", ms=5.2, mfc=C_TEAL, zorder=6, label="K3-M board DC (solid)")
    ax1.scatter([40, 200], [29.4/40, 67.4/200], marker="s", s=30, color=C_HOST, zorder=6, label="Xeon 6 20C pkg RAPL (solid)")
    ax1.scatter([100], [30.74/100], marker="^", s=34, color=C_BLUE, zorder=6, label="Xeon 6+VRB2 pkg RAPL (solid)")
    ax1.plot(gpu_bw, gpu_card, "-", color=C_AMBER, lw=1.7, marker="D", ms=4.2, mfc=C_AMBER, zorder=6, label="RTX 5090 card telemetry (solid)")
    ax1.scatter([100], [0.250], marker="P", s=46, color=C_GRAY, edgecolor="white", lw=0.5, zorder=7, label="EURECOM IQ-9075 board est.")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(16, 3200)
    ax1.set_ylim(0.055, 4.5)
    ax1.set_xticks([20, 40, 100, 200, 640, 1280, 2560])
    ax1.set_xticklabels(["20", "40", "100", "200", "640", "1.3k", "2.6k"], fontsize=6.5)
    ax1.set_xlabel("Nominal Aggregate Bandwidth (MHz, log)")
    ax1.set_ylabel("Pkg / Card / Board Power (W/MHz, log)")
    ax1.set_title("(a) Module-Scope Intensity (Excl. Chassis)")
    ax1.grid(True, which="major", ls=":", alpha=0.55)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=5.2)

    # (b) Fixed Power Floor Breakdown (W) — explicit module boundaries
    fl_lbls = ["K3-M Idle\n(Board DC)", "K3-M 40M\n(Board DC)", "Xeon 6 Idle\n(Pkg RAPL)", "VRB2 100M\n(Pkg RAPL)", "GPU B=1\n(Card+Pkg)"]
    base_w = np.array([9.00, 9.00, 19.90, 19.90, 76.55])
    dyn_w  = np.array([0.00, 5.86,  0.00, 19.33, 50.00])
    xf = np.arange(len(fl_lbls))
    ax2.bar(xf, base_w, 0.56, color=C_NAVY, edgecolor=C_INK, lw=0.45, label="Idle / Card Floor")
    ax2.bar(xf, dyn_w,  0.56, bottom=base_w, color=C_AMBERL, edgecolor=C_AMBER, lw=0.55, label="Active / Host Pkg Tax")
    tots = base_w + dyn_w
    for xi, tv in zip(xf, tots):
        ax2.text(xi, tv + 3.0, f"{tv:.1f}W", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_INK)
    ax2.annotate("+50 W\nhost pkg", xy=(4, 102), xytext=(3.05, 112), ha="center", va="center",
                 fontsize=5.8, fontweight="bold", color=C_AMBER,
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.75))
    ax2.text(0.03, 0.72, "All exclude chassis,\nPSU & cooling fans", transform=ax2.transAxes,
             ha="left", va="top", fontsize=5.5, color=C_NAVY, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc=C_BG_B, ec=C_BLUE, lw=0.5))
    ax2.set_xticks(xf)
    ax2.set_xticklabels(fl_lbls, fontsize=5.9)
    ax2.set_ylim(0, 148)
    ax2.set_ylabel("Package / Card / Board Power (W)")
    ax2.set_title("(b) Pkg, Card & Board-DC Floors")
    ax2.grid(True, axis="y", ls=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=5.6)

    # (c) GPU Ready-Batch Residual Slack & Host-Allowance Crossover H*(B) (rescued from Fig 13d!)
    batches = np.array([8, 16, 32, 64])
    card_w = np.array([102.06, 124.93, 163.91, 175.59])
    p99_us = np.array([182.4, 200.8, 239.8, 404.3])
    slack = 500.0 - p99_us
    xb = np.arange(len(batches))

    h_k3l = batches * 8.5 - card_w
    h_k3m = batches * 14.8628 - card_w
    h_k3h = batches * 17.0 - card_w

    ax3_r = ax3.twinx()
    bars = ax3_r.bar(xb, slack, 0.42, color=C_BLUEL, edgecolor=C_BLUE, lw=0.5, alpha=0.55, zorder=1, label=r"500$-$p99 ($\mu$s)")
    ax3.set_zorder(ax3_r.get_zorder() + 1)
    ax3.patch.set_visible(False)

    ax3.axhline(50.0, color=C_AMBER, ls="--", lw=1.0, zorder=3)
    ax3.text(3.32, 66, "50-W host pkg allowance", ha="right", fontsize=5.6, fontweight="bold", color=C_AMBER)
    ax3.plot(xb, h_k3h, "^:", color=C_TEAL, lw=1.2, ms=4.2, mfc="white", label=r"$H^*$ vs K3-H (17 W)")
    ax3.plot(xb, h_k3m, "o-", color=C_NAVY, lw=1.8, ms=4.8, mfc=C_NAVY, label=r"$H^*$ vs K3-M (14.86 W)")
    ax3.plot(xb, h_k3l, "s--", color=C_HOST, lw=1.3, ms=4.0, mfc="white", label=r"$H^*$ vs K3-L (8.5 W)")

    for xi, sl in zip(xb, slack):
        ax3_r.text(xi, sl + 8, f"{sl:.0f}$\\mu$s", ha="center", va="bottom", fontsize=5.6, color=C_BLUE, fontweight="bold")

    ax3.set_xticks(xb)
    ax3.set_xticklabels([f"B={b}" for b in batches], fontsize=6.9)
    ax3.set_xlabel("Ready 40-MHz Cell Batch Size B")
    ax3.set_ylabel(r"Max Host-Pkg Allowance $H^*(B)$ (W)")
    ax3_r.set_ylabel(r"Arithmetic $500 - p99$ ($\mu$s)", color=C_BLUE)
    ax3_r.tick_params(axis="y", colors=C_BLUE, labelsize=6.6)
    ax3.set_ylim(-65, 960)
    ax3_r.set_ylim(0, 420)
    ax3.set_title(r"(c) GPU $H^*(B)$ Host-Pkg Bound & Slack")
    ax3.grid(True, axis="y", ls=":", alpha=0.50)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=5.4)

    save(fig, "fig_b05_power_and_headroom.pdf")


# ==============================================================================
# FIG 6 (Sec. IV-A): K3 LDPC Locality Reversal, BUPT Cross-Check & Exp. A
# ==============================================================================
def make_fig_b06_k3_locality_and_contention():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.3, 3.25), gridspec_kw={"width_ratios": [1.06, 1.06, 0.98]}
    )
    fig.subplots_adjust(wspace=0.31, top=0.88, bottom=0.20)

    # (a) Tongji OpenLab K3-A100 LDPC Layout Reversal (Z=384, 6 dB, 1 core)
    l_cats = ["A100\nFlooding", "A100\nLoad-Only", "X100\nRef. (2.2G)", "A100\nLayered TCM"]
    l_vals = [1325.96, 1417.50, 488.29, 379.04]
    l_cols = [C_LGRAY, C_AMBERL, C_BLUEL, C_TEAL]
    l_ecs  = [C_GRAY, C_AMBER, C_BLUE, C_INK]
    xl = np.arange(len(l_cats))
    ax1.bar(xl, l_vals, 0.56, color=l_cols, edgecolor=l_ecs, lw=0.6)
    for xi, v in zip(xl, l_vals):
        ax1.text(xi, v + 32, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                 color=(C_TEAL if xi == 3 else (C_AMBER if xi == 1 else C_INK)))
    ax1.annotate("Load-only\nregresses +6.9%", xy=(1, 1445), xytext=(0.55, 1690), ha="center", fontsize=5.7,
                 fontweight="bold", color=C_AMBER, arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.75))
    ax1.annotate("3.50$\\times$ speedup\nbeats X100", xy=(3, 415), xytext=(2.48, 1000), ha="center", fontsize=6.0,
                 fontweight="bold", color=C_TEAL, bbox=dict(boxstyle="round,pad=0.2", fc=C_BG_T, ec=C_TEAL, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))
    ax1.text(0.98, 0.96, "Reg. spill cliff: 24$\\rightarrow$48 accs\n36.6 GFLOP/s $\\rightarrow$ 8.43$\\times$ drop",
             transform=ax1.transAxes, ha="right", va="top", fontsize=5.4, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.18", fc=C_BG_B, ec=C_BLUE, lw=0.45))
    ax1.set_xticks(xl)
    ax1.set_xticklabels(l_cats, fontsize=6.6)
    ax1.set_ylim(0, 1880)
    ax1.set_ylabel(r"1-Core BG1 $Z=384$ Median ($\mu$s)")
    ax1.set_title("(a) Tongji OpenLab LDPC Layout Reversal")
    ax1.grid(True, axis="y", ls=":", alpha=0.55)

    # (b) BUPT OpenXGLab Independent Paired Reversal + Z=32 Packing (rescued from Fig 13a!)
    b_cats = ["Paired Base\n(Duranta)", "Paired Near-\nBank TCM", "Z=32 1-CB\nTCM", "Z=32 4-CB\nSub-Tile"]
    xb = np.arange(len(b_cats))
    # Paired bars for first 2 categories (A100 vs X100), single bars for Z=32 packing
    w = 0.34
    ax2.bar(0 - w/2, 505.1, w, color=C_AMBERL, edgecolor=C_AMBER, lw=0.55, label="K3-A100 (1.8G, 1024b)")
    ax2.bar(0 + w/2, 454.9, w, color=C_BLUEL, edgecolor=C_BLUE, lw=0.55, label="K3-X100 (2.2G, 256b)")
    ax2.bar(1 - w/2, 299.4, w, color=C_TEAL, edgecolor=C_INK, lw=0.55, label="K3-A100 TCM (Optimized)")
    ax2.bar(1 + w/2, 414.7, w, color=C_BLUEL, edgecolor=C_BLUE, lw=0.55)
    ax2.bar(2, 96.6, 0.45, color=C_TEALL, edgecolor=C_TEAL, lw=0.55)
    ax2.bar(3, 39.9, 0.45, color=C_TEAL, edgecolor=C_INK, lw=0.55)

    for px, pv, pc in [(0 - w/2, 505.1, C_AMBER), (0 + w/2, 454.9, C_BLUE),
                       (1 - w/2, 299.4, C_TEAL), (1 + w/2, 414.7, C_BLUE),
                       (2, 96.6, C_TEAL), (3, 39.9, C_TEAL)]:
        ax2.text(px, pv + 12, f"{pv:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=pc)

    ax2.annotate("Independent flip:\nA100 1.39$\\times$ faster", xy=(1 - w/2, 325), xytext=(1.58, 535),
                 ha="center", fontsize=5.7, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.18", fc=C_BG_T, ec=C_TEAL, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax2.annotate("5.75$\\times$ vs flood\n(229.6 $\\mu$s)", xy=(3, 55), xytext=(2.75, 225),
                 ha="center", fontsize=5.6, fontweight="bold", color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75))
    ax2.text(0.98, 0.56, "8-core scaling:\n7.86$\\times$ (TJ) / 7.89$\\times$ (BUPT)",
             transform=ax2.transAxes, ha="right", va="center", fontsize=5.4, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.18", fc=C_BG_B, ec=C_BLUE, lw=0.45))
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_cats, fontsize=6.5)
    ax2.set_ylim(0, 740)
    ax2.set_ylabel(r"Latency ($\mu$s or $\mu$s/CB)")
    ax2.set_title("(b) BUPT OpenXGLab Independent Cross-Check")
    ax2.grid(True, axis="y", ls=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=5.3)

    # (c) Exp. A 400-Slot Concurrent Memory Contention (moved forward from Fig. 10b!)
    c_cats = ["DRAM\nSolo", "DRAM +\n3 AI Thr.", "TCM\nSolo", "TCM +\n3 AI Thr."]
    c_vals = [490.0, 744.0, 250.0, 251.7]
    c_cols = [C_LGRAY, C_AMBER, C_TEALL, C_TEAL]
    xc = np.arange(len(c_cats))
    ax3.bar(xc, c_vals, 0.54, color=c_cols, edgecolor=C_INK, lw=0.5)
    ax3.axhline(500.0, color=C_AMBER, ls="--", lw=1.05, zorder=2)
    ax3.text(3.40, 512, r"500-$\mu$s Slot Limit", ha="right", va="bottom", fontsize=6.1, fontweight="bold", color=C_AMBER)
    for xi, v in zip(xc, c_vals):
        lbl = f"{v:.0f}" if xi != 3 else "<0.7% delta"
        col = C_AMBER if xi == 1 else (C_TEAL if xi >= 2 else C_INK)
        ax3.text(xi, v + 18, lbl, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=col)
    ax3.annotate("+51.8% contention\nviolates slot", xy=(1, 744), xytext=(2.25, 760), ha="center", va="center",
                 fontsize=5.9, fontweight="bold", color=C_AMBER,
                 bbox=dict(boxstyle="round,pad=0.2", fc=C_BG_A, ec=C_AMBER, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.85))
    ax3.set_xticks(xc)
    ax3.set_xticklabels(c_cats, fontsize=6.7)
    ax3.set_ylim(0, 865)
    ax3.set_ylabel(r"PHY LDPC Time ($\mu$s, 400-Slot Stress)")
    ax3.set_title("(c) Exp. A: Shared-Memory Contention")
    ax3.grid(True, axis="y", ls=":", alpha=0.55)

    save(fig, "fig_b06_k3_locality_and_contention.pdf")


# ==============================================================================
# FIG 7 (Sec. IV-B): 3 Operator Counterexamples + T4 Closed-Loop Inversion
# ==============================================================================
def make_fig_b07_ai_packaging_and_closed_loop():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.3, 3.30), gridspec_kw={"width_ratios": [1.18, 0.92, 1.06]}
    )
    fig.subplots_adjust(wspace=0.33, top=0.88, bottom=0.20)

    # (a) Three Operator Counterexamples (SLM M=1, K3 IME-2 Packing, Xeon 6 AMX Shapes)
    ops = [
        "K3 Compact (IME-2+pack)",
        "K3 Wide (IME-2+pack)",
        "Xeon6 LoRA (r=8, K=8)",
        "Xeon6 4x4 MIMO (K=8)",
        "Xeon6 SLM M=1 GEMV",
        "Xeon6 8x8 MIMO (K=16)",
        "Xeon6 Wide Rx (64w)",
        "Xeon6 64x16 MIMO (K=128)",
    ]
    # Ratio = Matrix_time / Vector_time (>1 means 1D Vector wins; <1 means 2D Matrix wins)
    ratios = [882.1/140.6, 3359.5/1452.8, 12.67/8.31, 23.7/16.6, 4.50/3.33, 60.3/57.5, 120.4/227.7, 235.7/868.6]
    log2_r = np.log2(ratios)
    yo = np.arange(len(ops))
    ax1.axvspan(0, 3.15, color=C_BG_T, alpha=0.65, zorder=0)
    ax1.axvspan(-2.55, 0, color=C_BG_A, alpha=0.55, zorder=0)
    ax1.axvline(0, color=C_INK, lw=0.95, zorder=2)
    ax1.axhline(1.5, color=C_HOST, ls=":", lw=0.8, zorder=2)
    ax1.axhline(5.5, color=C_AMBER, ls="--", lw=0.8, zorder=2)

    for i, lr in enumerate(log2_r):
        col = C_TEAL if lr >= 0 else C_AMBER
        ax1.barh(i, lr, 0.58, color=col, edgecolor=C_INK, lw=0.4, zorder=3)
        if lr >= 0:
            ax1.text(lr + 0.08, i, f"{ratios[i]:.2f}$\\times$", va="center", ha="left", fontsize=5.9, fontweight="bold", color=C_TEAL)
        else:
            ax1.text(lr - 0.08, i, f"{1/ratios[i]:.2f}$\\times$", va="center", ha="right", fontsize=5.9, fontweight="bold", color=C_AMBER)

    ax1.text(2.98, 7.2, "1D Vector Wins $\\rightarrow$\n(packing / M=1 / narrow K)", ha="right", va="center", fontsize=5.6,
             fontweight="bold", color=C_TEAL, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_TEAL, lw=0.45))
    ax1.text(-2.45, 2.2, "$\\leftarrow$ 2D AMX Wins\n(prepacked, K$\\geq$32)", ha="left", va="center", fontsize=5.6,
             fontweight="bold", color=C_AMBER, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_AMBER, lw=0.45))
    ax1.set_yticks(yo)
    ax1.set_yticklabels(ops, fontsize=6.3)
    ax1.invert_yaxis()
    ax1.set_xlim(-2.55, 3.45)
    ax1.set_xticks([-2, -1, 0, 1, 2, 3])
    ax1.set_xticklabels(["4x 2D", "2x 2D", "1x", "2x 1D", "4x 1D", "8x 1D"], fontsize=6.3)
    ax1.set_xlabel("Vector vs. Matrix Latency Ratio (log2)")
    ax1.set_title("(a) Shape & Packing Counterexamples")
    ax1.grid(True, axis="x", ls=":", alpha=0.5)

    # (b) T4 Closed-Loop Link Gain (18.5 dB BLER + 19.5 dB Mean Iterations, 400 Paired Blocks)
    m_lbls = ["Max-Log", "Compact\nFP16", "Wide\nFP16"]
    xm = np.arange(len(m_lbls))
    w = 0.34
    bler_185 = [0.685, 0.320, 0.000]
    iter_195 = [8.36, 6.45, 4.20]

    ax2_r = ax2.twinx()
    b1 = ax2.bar(xm - w/2, bler_185, w, color=C_AMBERL, edgecolor=C_AMBER, lw=0.55, label="BLER (18.5 dB)")
    b2 = ax2_r.bar(xm + w/2, iter_195, w, color=C_TEAL, edgecolor=C_INK, lw=0.5, label="Mean Iters (19.5 dB)")
    for xi, bl, it in zip(xm, bler_185, iter_195):
        ax2.text(xi - w/2, bl + 0.025, ("0/400" if bl == 0 else f"{bl:.2f}"), ha="center", va="bottom",
                 fontsize=5.8, fontweight="bold", color=C_AMBER)
        ax2_r.text(xi + w/2, it + 0.25, f"{it:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_TEAL)

    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_lbls, fontsize=6.8)
    ax2.set_ylim(0, 0.88)
    ax2_r.set_ylim(0, 10.6)
    ax2.set_ylabel("Coded BLER @ 18.5 dB", color=C_AMBER)
    ax2_r.set_ylabel("Mean LDPC Iters @ 19.5 dB", color=C_TEAL)
    ax2.tick_params(axis="y", colors=C_AMBER, labelsize=6.6)
    ax2_r.tick_params(axis="y", colors=C_TEAL, labelsize=6.6)
    ax2.set_title("(b) T4 Link & Iteration Gains (400 CBs)")
    ax2.grid(True, axis="y", ls=":", alpha=0.5)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", fontsize=5.6)

    # (c) T4 Full-Receiver Total Latency Inversion (19.5 dB, 1-Core K3-A100)
    paths = ["Max-Log\nClassic", "Compact\nFP16", "Wide\nFP16", "Compact\nINT8"]
    feat  = np.array([269.6, 398.3, 470.8, 252.8]) / 1000.0
    demap = np.array([424.9, 1027.0, 2861.8, 3716.8]) / 1000.0
    fec   = np.array([815.6, 618.3, 410.6, 699.6]) / 1000.0
    crc   = np.array([42.0, 42.1, 42.0, 42.0]) / 1000.0
    tots  = np.array([1.554, 2.092, 3.787, 4.703])
    yp = np.arange(len(paths))
    ax3.barh(yp, feat,  0.54, color=C_BLUEL, edgecolor=C_INK, lw=0.4, label="Feat")
    ax3.barh(yp, demap, 0.54, left=feat, color=C_AMBER, edgecolor=C_INK, lw=0.4, label="Demap/MLP")
    ax3.barh(yp, fec,   0.54, left=feat+demap, color=C_TEAL, edgecolor=C_INK, lw=0.4, label="LDPC")
    ax3.barh(yp, crc,   0.54, left=feat+demap+fec, color=C_GRAY, edgecolor=C_INK, lw=0.4, label="CRC")
    ax3.axvline(0.5, color=C_NAVY, ls="--", lw=0.95)
    for yi, tv, it in zip(yp, tots, ["8.36 it", "6.45 it", "4.20 it", "6.78 it"]):
        ax3.text(tv + 0.12, yi, f"{tv:.2f} ms ({it})", va="center", fontsize=6.0, fontweight="bold", color=C_INK)
    ax3.set_yticks(yp)
    ax3.set_yticklabels(paths, fontsize=6.7)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 6.75)
    ax3.set_xlabel("1-Core K3-A100 Receiver $p50$ (ms, 19.5 dB)")
    ax3.set_title("(c) T4 Full-Receiver Latency Inversion")
    ax3.grid(True, axis="x", ls=":", alpha=0.55)
    ax3.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", fontsize=5.6, columnspacing=0.6)

    save(fig, "fig_b07_ai_packaging_and_closed_loop.pdf")


# ==============================================================================
# FIG 9 (Sec. IV-D): BRAND-NEW HERO CLIMAX FIGURE FOR EXP. C (FRESHNESS)
# ==============================================================================
def make_fig_b09_exp_c_freshness_climax():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.4, 3.60), gridspec_kw={"width_ratios": [1.08, 1.15, 0.98]}
    )
    fig.subplots_adjust(wspace=0.30, top=0.88, bottom=0.22)

    # (a) Input-Age & TTL Mechanism Timeline (Why on-time guard return != valid delivery!)
    ax1.set_xlim(0, 730)
    ax1.set_ylim(0, 10.4)
    ax1.axvline(485, color=C_TEAL, ls=":", lw=1.0)
    ax1.axvline(500, color=C_NAVY, ls="--", lw=1.0)
    ax1.axvline(550, color=C_AMBER, ls="-.", lw=1.15)
    ax1.text(478, 10.1, "485 Guard", ha="right", va="top", fontsize=5.7, fontweight="bold", color=C_TEAL)
    ax1.text(500, 9.15, "500 Slot", ha="center", va="top", fontsize=5.6, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none"))
    ax1.text(558, 10.1, "550 TTL", ha="left", va="top", fontsize=5.9, fontweight="bold", color=C_AMBER)

    # Case 1 (y=6.5): Input age = 20 us -> PHY 437 -> AI 33 -> Delivery age = 490 <= 550 (VALID)
    ax1.barh(6.8, 20,  1.25, left=0,   color=C_LGRAY, edgecolor=C_GRAY, lw=0.5)
    ax1.barh(6.8, 437, 1.25, left=20,  color=C_BLUEL, edgecolor=C_BLUE, lw=0.5)
    ax1.barh(6.8, 33,  1.25, left=457, color=C_TEAL,  edgecolor=C_INK,  lw=0.55)
    ax1.text(238, 6.8, "PHY Replay (437 $\\mu$s)", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_NAVY)
    ax1.text(10, 7.95, "Case 1: Input age 20 $\\mu$s $\\rightarrow$ Delivery age 490 $\\mu$s $\\leq$ 550 TTL",
             ha="left", va="bottom", fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax1.text(496, 6.8, "VALID", ha="left", va="center", fontsize=6.0, fontweight="bold", color=C_TEAL)

    # Case 2 (y=3.2): Input age = 150 us -> PHY 437 -> AI 33 -> Delivery age = 620 > 550 (STALE!)
    ax1.barh(3.1, 150, 1.25, left=0,   color=C_AMBERL, edgecolor=C_AMBER, lw=0.55)
    ax1.barh(3.1, 437, 1.25, left=150, color=C_BLUEL,  edgecolor=C_BLUE,  lw=0.5)
    ax1.barh(3.1, 33,  1.25, left=587, color=C_AMBER,  edgecolor=C_INK,   lw=0.55)
    ax1.text(75,  3.1, "Age 150", ha="center", va="center", fontsize=5.7, fontweight="bold", color=C_AMBER)
    ax1.text(368, 3.1, "PHY Replay (437 $\\mu$s)", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_NAVY)
    ax1.text(10, 4.25, "Case 2: Input age 150 $\\mu$s $\\rightarrow$ Delivery age 620 $\\mu$s $>$ 550 TTL",
             ha="left", va="bottom", fontsize=5.8, fontweight="bold", color=C_AMBER)
    ax1.text(626, 3.1, "STALE", ha="left", va="center", fontsize=6.0, fontweight="bold", color=C_AMBER)

    ax1.text(
        340, 0.95,
        "Both AI slices take 32.7 $\\mu$s and finish BEFORE the 485-$\\mu$s guard.\n"
        "Dynamic Admission commits both; Prototype drops Case 2 before apply.",
        ha="center", va="center", fontsize=5.7, color=C_INK,
        bbox=dict(boxstyle="round,pad=0.25", fc=C_BG_B, ec=C_HOST, lw=0.55)
    )
    ax1.set_yticks([])
    ax1.set_xlabel(r"Cumulative Input-to-Delivery Time ($\mu$s)")
    ax1.set_title("(a) Input-Age & TTL Freshness Mechanism")
    ax1.grid(True, axis="x", ls=":", alpha=0.45)

    # (b) Medium-Tier Five-Policy Showdown (Table XII, 2,000 slots/arm)
    pols = ["Unguard.", "Static\nGuard", "Dynamic\nAdmit", "Full Proto\n(TCM)", "Full Proto\n(DRAM)"]
    valid_m   = np.array([889, 0, 756, 751, 748])
    stale_app = np.array([1100, 0, 968, 0, 0])
    stale_drp = np.array([0, 0, 0, 976, 948])
    phy_miss  = [5, 5, 2, 5, 4]
    xp = np.arange(len(pols))
    w = 0.28

    ax2.bar(xp - w, valid_m,   w, color=C_TEAL,   edgecolor=C_INK, lw=0.45, label="Valid on time")
    ax2.bar(xp,     stale_app, w, color=C_AMBER,  edgecolor=C_INK, lw=0.45, label="Stale applied")
    ax2.bar(xp + w, stale_drp, w, color=C_LGRAY,  edgecolor=C_GRAY, lw=0.45, hatch="///", label="Stale dropped")

    for xi, v, sa, sd in zip(xp, valid_m, stale_app, stale_drp):
        if v > 0:
            ax2.text(xi - w, v + 24, f"{v}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_TEAL)
        if sa > 0:
            ax2.text(xi, sa + 24, f"{sa}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_AMBER)
        elif xi in (3, 4):
            ax2.text(xi, 24, "0", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_TEAL)
        if sd > 0:
            ax2.text(xi + w, sd + 24, f"{sd}", ha="center", va="bottom", fontsize=5.6, color=C_GRAY, fontweight="bold")
        if xi == 1:
            ax2.text(xi, 45, "0 admit", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_GRAY)

    ax2.annotate("Stale: 968 $\\rightarrow$ 0\nValid: 99.3% kept\n(PHY misses: 2 $\\rightarrow$ 5)",
                 xy=(3, 55), xytext=(1.82, 1365), ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF5", ec=C_AMBER, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.95, connectionstyle="arc3,rad=-0.18"))

    ax2.set_xticks(xp)
    ax2.set_xticklabels(pols, fontsize=6.4)
    ax2.set_ylim(0, 1560)
    ax2.set_ylabel("Actions per 2,000 Paced Slots")
    ax2.set_title("(b) Exp. C Medium Five-Policy Showdown")
    ax2.grid(True, axis="y", ls=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=5.6)

    # (c) Four Load Tiers & Heavy Overload Protection
    tiers = ["Micro\n(2.8$\\mu$s)", "Light\n(13.7$\\mu$s)", "Medium\n(32.7$\\mu$s)", "Heavy\n(86.8$\\mu$s)"]
    xt = np.arange(len(tiers))
    dyn_v = [1190, 971, 756, 0]
    tcm_v = [1192, 948, 751, 0]
    drm_v = [1161, 1019, 748, 0]
    wt = 0.25
    ax3.bar(xt - wt, dyn_v, wt, color=C_AMBERL, edgecolor=C_AMBER, lw=0.5, label="Dynamic (with stale!)")
    ax3.bar(xt,      tcm_v, wt, color=C_TEAL,   edgecolor=C_INK,   lw=0.45, label="Full Proto (TCM, 0 stale)")
    ax3.bar(xt + wt, drm_v, wt, color=C_BLUE,   edgecolor=C_INK,   lw=0.45, label="Full Proto (DRAM, 0 stale)")

    for xi, dv, tv, rv in zip(xt, dyn_v, tcm_v, drm_v):
        if xi == 1:
            ax3.text(xi, tv + 24, f"{tv}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_TEAL)
            ax3.text(xi + wt, rv + 24, f"{rv}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_BLUE)
        elif tv > 0:
            ax3.text(xi, max(dv, tv, rv) + 32, f"{tv}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax3.text(3, 45, "0 admit\n(safe)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_TEAL)

    ax3.text(
        0.97, 0.96,
        "Heavy Overload (86.8 $\\mu$s actor):\n"
        "• Unguarded: p99 = 58.07 ms\n"
        "  (1,998/2,000 PHY misses, 0 valid)\n"
        "• Prototype: rejects all (0 admit)\n"
        "  p99 = 472.4 $\\mu$s (5 misses)\n"
        "16k proto slots: 0 hazards/crossings",
        transform=ax3.transAxes, ha="right", va="top", fontsize=5.45, color=C_INK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_BG_A, ec=C_AMBER, lw=0.6)
    )
    ax3.set_xticks(xt)
    ax3.set_xticklabels(tiers, fontsize=6.4)
    ax3.set_ylim(0, 1480)
    ax3.set_ylabel("Valid On-Time Deliveries (/2,000)")
    ax3.set_title("(c) Load-Tier Boundaries & Heavy Rejection")
    ax3.grid(True, axis="y", ls=":", alpha=0.55)
    ax3.legend(loc="lower left", frameon=True, facecolor="white", fontsize=5.4)

    save(fig, "fig_b09_exp_c_freshness_climax.pdf")


# ==============================================================================
# FIG 10 (Sec. V-A/B): PURE CYCLE-ACCURATE RTL & SYNTHESIS (ZERO ANALYTICAL MIX!)
# ==============================================================================
def make_fig_b10_rtl_hardware_decisions():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.3, 3.30), gridspec_kw={"width_ratios": [0.98, 1.05, 1.12]}
    )
    fig.subplots_adjust(wspace=0.31, top=0.88, bottom=0.21)

    # (a) Cooperative 16/16 VRF Partitioning (Ara V=2048, 16 lanes)
    v_lbls = ["Save All\n32 Regs", "Save Live\n8 Regs", "16/16 Static\nSplit (0 Spill)"]
    v_cyc = [24162, 22939, 22195]
    v_cols = [C_AMBERL, C_BLUEL, C_TEAL]
    xv = np.arange(len(v_lbls))
    ax1.bar(xv, [c/1000.0 for c in v_cyc], 0.52, color=v_cols, edgecolor=C_INK, lw=0.5)
    for xi, c in zip(xv, v_cyc):
        ax1.text(xi, c/1000.0 + 0.35, f"{c:,}", ha="center", va="bottom", fontsize=6.3, fontweight="bold",
                 color=(C_TEAL if xi == 2 else C_INK))
    ax1.text(
        0.50, 0.96,
        "Ara V=2048, 16L (4 PHY+AI bursts):\n"
        "• 16/16 split eliminates VRF spills\n"
        "• MatMul 64x64 sweet spot (16L):\n"
        "  1K: 48.3k $\\rightarrow$ 2K: 24.0k $\\rightarrow$ 4K: 25.3k",
        transform=ax1.transAxes, ha="center", va="top", fontsize=5.6, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_BG_B, ec=C_BLUE, lw=0.55)
    )
    ax1.set_xticks(xv)
    ax1.set_xticklabels(v_lbls, fontsize=6.6)
    ax1.set_ylim(0, 33.5)
    ax1.set_ylabel(r"Total Sequence Cycles ($\times 10^3$)")
    ax1.set_title("(a) RTL: 16/16 VRF Partitioning")
    ax1.grid(True, axis="y", ls=":", alpha=0.55)

    # (b) AXI Memory-Latency Contraction (48.20x -> 1.97x -> 1.06x -> 1.05x)
    stages = ["vs. AoS\n(0-cyc)", "vs. SoA\n(0-cyc)", "vs. SoA\n(+40 cyc)", "vs. SoA\n(+100 cyc)"]
    spds = [48.20, 1.97, 1.06, 1.05]
    xs = np.arange(len(stages))
    scols = [C_BLUEL, C_TEAL, C_AMBERL, C_AMBER]
    ax2.bar(xs, spds, 0.54, color=scols, edgecolor=C_INK, lw=0.5)
    ax2.set_yscale("log")
    ax2.axhline(1.0, color=C_INK, ls="--", lw=0.85)
    for xi, sp in zip(xs, spds):
        ax2.text(xi, sp * 1.18, f"{sp:.2f}$\\times$", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                 color=(C_AMBER if xi >= 2 else (C_TEAL if xi == 1 else C_NAVY)))
    ax2.annotate("Software SoA\nremoves 24.5$\\times$", xy=(1, 3.2), xytext=(0.62, 16), ha="center", fontsize=5.7,
                 fontweight="bold", color=C_NAVY, arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75))
    ax2.annotate("AXI stalls absorb\nremaining ISA gain", xy=(2.5, 1.25), xytext=(2.25, 9.5), ha="center", fontsize=5.8,
                 fontweight="bold", color=C_AMBER, bbox=dict(boxstyle="round,pad=0.2", fc=C_BG_A, ec=C_AMBER, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.8))
    ax2.text(0.97, 0.95, "+100 cyc AXI: VRF RT $\\times$94.5\n(11.87 $\\mu$s @ 2 GHz); MatMul $\\times$7.97",
             transform=ax2.transAxes, ha="right", va="top", fontsize=5.4, color=C_INK,
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_LGRAY, lw=0.5))
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=6.5)
    ax2.set_ylim(0.65, 130)
    ax2.set_ylabel("Q15 vcmac.vv Speedup (log)")
    ax2.set_title("(b) RTL: AXI Latency Contraction")
    ax2.grid(True, axis="y", ls=":", alpha=0.55)

    # (c) Verified ISA Win vs. Loss + Dual-Library Pre-Placement Area Audit
    isa_lbls = [
        "Zvbc CRC-24A\n(vs SW RVV)",
        "Poly GeLU FP16\n(1K$\\rightarrow$4K, 16L)",
        "Q15 vcmac.vv\n(vs Opt. SoA)",
        "vcrot.vx LDPC\n(vs 2x vslide)",
        "FP16 vfcmac.vv\n(vs Opt. SoA)",
    ]
    # Speedup ratios (>1 wins, <1 loses; vcrot <1 (~0.75 representative), vfcmac 1/11.86 = 0.084)
    # Wait: let's check exact vcrot ratio? We don't want to guess vcrot's exact number! Plot ONLY verified exact numbers:
    # Exact verified values from paper: Zvbc = 8.24x, Poly GeLU = 2.77x, Q15 SoA = 1.97x, vfcmac = 1/11.20 to 1/12.52 (0.089x - 0.080x)
    # And annotate vcrot.vx qualitatively ("trails paired vslide at all 5 shifts") without inventing a bar height!
    isa_lbls = [
        "Zvbc CRC-24A\n(4-KiB vs RVV)",
        "FP16 Poly GeLU\n(1K$\\rightarrow$4K, 16L)",
        "Q15 vcmac.vv\n(vs Opt. SoA)",
        "FP16 vfcmac.vv\n(vs Opt. SoA)",
    ]
    isa_vals = [8.24, 2.77, 1.97, 1.0 / 11.86]  # midpoint of 11.20..12.52x slower, explicitly labeled "11.2-12.5x slower"
    log_v = np.log2(isa_vals)
    yi = np.arange(len(isa_lbls))
    ax3.axvspan(0, 4.2, color=C_BG_T, alpha=0.55, zorder=0)
    ax3.axvspan(-4.2, 0, color=C_BG_A, alpha=0.55, zorder=0)
    ax3.axvline(0, color=C_INK, lw=0.95, zorder=2)
    for idx, lv in enumerate(log_v):
        col = C_TEAL if lv >= 0 else C_AMBER
        ax3.barh(idx, lv, 0.54, color=col, edgecolor=C_INK, lw=0.45, zorder=3)
        if idx < 3:
            ax3.text(lv + 0.12, idx, f"{isa_vals[idx]:.2f}$\\times$", va="center", ha="left", fontsize=6.1, fontweight="bold", color=C_TEAL)
        else:
            ax3.text(lv + 0.15, idx, "11.2–12.5$\\times$ slower", va="center", ha="left", fontsize=5.8, fontweight="bold", color="white")

    ax3.text(
        0.03, 0.96,
        "vcrot.vx: trails paired vslide\n(all 5 LDPC shifts)\n"
        "Pre-placement area (all 4 ext.):\n"
        "• ASAP7: +30.75% (+12.67% dly)\n"
        "• Nangate45: +21.67% ($-$1.0%)\n"
        "(1,232 seq cells unchanged)",
        transform=ax3.transAxes, ha="left", va="top", fontsize=5.2, color=C_INK,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_HOST, lw=0.55)
    )
    ax3.set_yticks(yi)
    ax3.set_yticklabels(isa_lbls, fontsize=6.4)
    ax3.invert_yaxis()
    ax3.set_xlim(-4.2, 4.35)
    ax3.set_xticks([-4, -2, 0, 2, 4])
    ax3.set_xticklabels(["16x slow", "4x slow", "1x", "4x fast", "16x fast"], fontsize=6.1)
    ax3.set_xlabel("Verified Ara RTL Cycle Speedup (log2)")
    ax3.set_title("(c) RTL: ISA Outcomes & Pre-Placement Cost")
    ax3.grid(True, axis="x", ls=":", alpha=0.55)

    save(fig, "fig_b10_rtl_hardware_decisions.pdf")


# ==============================================================================
# FIG S-D1 (Supplement S-D ONLY): Isolated Analytical 256-8,192b Scaling Curves
# ==============================================================================
def make_fig_sd1_analytical_vlen_scaling():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.10))
    fig.subplots_adjust(wspace=0.28, top=0.88, bottom=0.20)

    vw = ["256", "512", "1K*", "2K", "4K", "8K"]
    xv = np.arange(len(vw))
    for ax in (ax1, ax2):
        ax.axhspan(0.7, 500.0, color=C_BG_T, alpha=0.75, zorder=0)
        ax.axhline(500.0, color=C_AMBER, ls="--", lw=0.95, zorder=2)

    ax1.semilogy(xv, [10497.2, 5295.9, 2697.6, 1372.5, 717.0, 486.6], "^--", color=C_HOST, lw=1.3, ms=3.8, mfc="white", label="1C 40M (I=8, D=V)")
    ax1.semilogy(xv, [6916.8,  3496.5, 1788.7,  908.9, 476.0, 319.8], "D-",  color=C_TEAL, lw=1.6, ms=4.0, mfc="white", label="1C 40M (I=5, D=V)")
    ax1.semilogy([2, 3, 4, 5], [1788.7, 1772.5, 1776.3, 2269.7],      "x:",  color=C_AMBER, lw=1.4, ms=4.5, label="1C 40M (Fixed D=1024)")
    ax1.semilogy(xv, [113.64,   59.02,   30.81,  15.78,  8.04,  4.18], "o--", color=C_GRAY, lw=1.2, ms=3.4, mfc="white", label="4K Bailey FFT")
    ax1.annotate("476.0 $\\mu$s (I=5)\n@ 4K-bit (921.6 GB/s)", xy=(4, 476.0), xytext=(2.6, 52),
                 ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TEAL, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax1.set_xticks(xv)
    ax1.set_xticklabels(vw)
    ax1.set_xlabel("Register Width VLEN (bits; * = K3 1.80-GHz anchor)")
    ax1.set_ylabel(r"Modeled 1-Core Time ($\mu$s, log)")
    ax1.set_ylim(0.7, 16000)
    ax1.set_title("(a) Analytical Model: RAN Scaling (D=V vs. Fixed D)")
    ax1.grid(True, which="major", ls=":", alpha=0.55)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=5.7)

    ax2.semilogy(xv, [6520.0, 3290.0, 1659.0, 845.2, 438.4, 243.8], "D-",  color=C_TEAL, lw=1.6, ms=4.0, mfc="white", label="Wide MLP (D=V)")
    ax2.semilogy([2, 3, 4, 5], [1659.0, 1655.0, 1653.0, 1668.0],    "x:",  color=C_HOST, lw=1.4, ms=4.5, label="Wide MLP (Fixed D=1024)")
    ax2.semilogy(xv, [15.38,   28.50,  76.21, 304.8, 1219.4, 4877.6], "^--", color=C_AMBER, lw=1.4, ms=3.8, mfc="white", label="Table GeLU (gather)")
    ax2.semilogy(xv, [26.80,   13.52,   6.88,  3.51,   1.82,   0.95], "o--", color=C_NAVY, lw=1.3, ms=3.6, mfc="white", label="Poly GeLU (FP16)")
    ax2.annotate("438.4 $\\mu$s @ 4K-bit\n(Serial RAN+AI = 914.4 $\\mu$s)", xy=(4, 438.4), xytext=(3.15, 24),
                 ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TEAL, lw=0.55),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax2.set_xticks(xv)
    ax2.set_xticklabels(vw)
    ax2.set_xlabel("Register Width VLEN (bits; * = K3 1.80-GHz anchor)")
    ax2.set_ylabel(r"Modeled 1-Core Time ($\mu$s, log)")
    ax2.set_ylim(0.7, 16000)
    ax2.set_title("(b) Analytical Model: AI Scaling & Gather Cliff")
    ax2.grid(True, which="major", ls=":", alpha=0.55)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=5.7)

    save(fig, "fig_sd1_analytical_vlen_scaling.pdf")


if __name__ == "__main__":
    make_fig_b03_vrb2_host_path()
    make_fig_b05_power_and_headroom()
    make_fig_b06_k3_locality_and_contention()
    make_fig_b07_ai_packaging_and_closed_loop()
    make_fig_b09_exp_c_freshness_climax()
    make_fig_b10_rtl_hardware_decisions()
    make_fig_sd1_analytical_vlen_scaling()
    print("ALL_PLAN_B_MATPLOTLIB_FIGURES_OK")
