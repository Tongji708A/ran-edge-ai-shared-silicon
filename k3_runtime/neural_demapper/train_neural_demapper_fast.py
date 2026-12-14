#!/usr/bin/env python3
"""
Fast GPU/Vectorized 6G AI-for-RAN 256QAM Neural Demapper Trainer & Paired 3GPP BG1 LDPC BLER Evaluator.
Evaluates on impaired 256QAM channel (Rapp PA AM/AM + Saleh AM/PM + residual phase error + Rician fading):
  1. Classical 3GPP piecewise-linear Max-Log-MAP soft demapper
  2. Compact per-RE Neural Demapper (8 -> 32 -> 8 ReLU MLP, FP16 & INT8)
  3. Wide per-RE Neural Demapper (16 -> 64 -> 64 -> 8 ReLU MLP, FP16 & INT8)
Paired with bit-exact 3GPP TS 38.212 BG1 (Z=384, iLS=1, Kb=22, M=22 -> R=22/42=0.524, 12-iter layered OMS) LDPC.
"""
import json
import os
import re
import time
import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(20261118)
np.random.seed(20261118)

HDR_PATH = "/tmp/f64_x86_bench/f64_3gpp_bg_tables.h"
if not os.path.exists(HDR_PATH):
    HDR_PATH = r"<LOCAL_WORK_DIR>"

with open(HDR_PATH, "r", encoding="utf-8") as f:
    txt = f.read()

row_ptr = [int(x) for x in re.findall(r"\d+", re.search(r"f64_bg1_row_ptr\[47\]\s*=\s*\{([^}]+)\}", txt).group(1))]
col_idx = [int(x) for x in re.findall(r"\d+", re.search(r"f64_bg1_col_idx\[316\]\s*=\s*\{([^}]+)\}", txt).group(1))]
shifts_block = re.search(r"f64_bg1_shifts\[8\]\[316\]\s*=\s*\{(.*?)\n\};", txt, re.S).group(1)
shift_arrays = re.findall(r"\{([^}]+)\}", shifts_block)
shifts_ils1 = [int(x) for x in re.findall(r"\d+", shift_arrays[1])]

Z = 384
M_ROWS = 22  # 22 parity check rows -> 22 + 22 - 2(punctured) = 42 transmitted circulants -> R = 22/42 = 0.5238 (256QAM ~4.19 bits/s/Hz)
N_COLS = 22 + M_ROWS  # 44 cols (0..1 punctured, 2..43 transmitted -> 42 * 384 = 16,128 bits = 2,016 256QAM REs per CB)


def mod_256qam_gray_torch(bits_n8):
    b = 1.0 - 2.0 * bits_n8.float()
    re_v = b[:, 0] * (8.0 - b[:, 2] * (4.0 - b[:, 4] * (2.0 - b[:, 6])))
    im_v = b[:, 1] * (8.0 - b[:, 3] * (4.0 - b[:, 5] * (2.0 - b[:, 7])))
    norm = float(1.0 / np.sqrt(170.0))
    return re_v * norm, im_v * norm


def classical_maxlog_256qam_llr_torch(yr, yi, noise_var_eq):
    norm = float(1.0 / np.sqrt(170.0))
    d2, d4, d8 = 2.0 * norm, 4.0 * norm, 8.0 * norm
    scale = (4.0 * norm) / torch.clamp(noise_var_eq, min=1e-4)
    ayr, ayi = torch.abs(yr), torch.abs(yi)
    llr = torch.stack([
        yr * scale,
        yi * scale,
        (d8 - ayr) * scale,
        (d8 - ayi) * scale,
        (d4 - torch.abs(ayr - d8)) * scale,
        (d4 - torch.abs(ayi - d8)) * scale,
        (d2 - torch.abs(torch.abs(ayr - d8) - d4)) * scale,
        (d2 - torch.abs(torch.abs(ayi - d8) - d4)) * scale,
    ], dim=1)
    return llr


def pass_impaired_channel_torch(xr, xi, snr_db, gen):
    """Rapp SSPA AM/AM (A_sat=1.50, p=2.0) + Saleh AM/PM (alpha=0.38, beta=0.50) + Rician K=12dB + pilot phase error."""
    n = xr.shape[0]
    r = torch.sqrt(xr * xr + xi * xi + 1e-12)
    ph = torch.atan2(xi, xr)
    a_sat, p_rapp = 1.50, 2.0
    r_pa = r / ((1.0 + (r / a_sat) ** (2.0 * p_rapp)) ** (1.0 / (2.0 * p_rapp)))
    phi_pa = (0.38 * (r * r)) / (1.0 + 0.50 * (r * r))
    xpa_r = r_pa * torch.cos(ph + phi_pa)
    xpa_i = r_pa * torch.sin(ph + phi_pa)

    # Rician fading K=12 linear
    k_ric = 12.0
    h_los = float(np.sqrt(k_ric / (k_ric + 1.0)))
    h_std = float(np.sqrt(1.0 / (2.0 * (k_ric + 1.0))))
    hr = h_los + h_std * torch.randn(n, device=DEVICE, generator=gen)
    hi = h_std * torch.randn(n, device=DEVICE, generator=gen)

    # Average linear pilot channel gain g0 at unit pilot envelope r=1.0
    g0_amp = 1.0 / ((1.0 + (1.0 / a_sat) ** (2.0 * p_rapp)) ** (1.0 / (2.0 * p_rapp)))
    g0_phi = (0.38 * 1.0) / (1.0 + 0.50 * 1.0)
    c0, s0 = float(g0_amp * np.cos(g0_phi)), float(g0_amp * np.sin(g0_phi))
    h_eff_r = hr * c0 - hi * s0
    h_eff_i = hr * s0 + hi * c0

    # Small pilot phase-tracking residual (sigma = 0.018 rad)
    pe = 0.018 * torch.randn(n, device=DEVICE, generator=gen)
    cpe, spe = torch.cos(pe), torch.sin(pe)
    hhat_r = h_eff_r * cpe - h_eff_i * spe
    hhat_i = h_eff_r * spe + h_eff_i * cpe

    # Received signal y = h * x_pa + w
    sig_pow = torch.mean(xpa_r * xpa_r + xpa_i * xpa_i)
    snr_lin = 10.0 ** (snr_db / 10.0)
    nvar = sig_pow / snr_lin
    nstd = torch.sqrt(nvar / 2.0)
    yrx_r = hr * xpa_r - hi * xpa_i + nstd * torch.randn(n, device=DEVICE, generator=gen)
    yrx_i = hr * xpa_i + hi * xpa_r + nstd * torch.randn(n, device=DEVICE, generator=gen)

    # Equalize y_eq = y_rx / h_hat
    h2 = torch.clamp(hhat_r * hhat_r + hhat_i * hhat_i, min=1e-4)
    yeq_r = (yrx_r * hhat_r + yrx_i * hhat_i) / h2
    yeq_i = (yrx_i * hhat_r - yrx_r * hhat_i) / h2
    nvar_eq = nvar / h2
    return yeq_r, yeq_i, torch.sqrt(h2), nvar_eq


def build_features_8_torch(yr, yi, h_mag, nvar_eq):
    """8 physical per-RE inputs for Compact 8->32->8 MLP: I/Q, folded PAM levels, radial envelope r^2, cubic PA warp, SNR."""
    norm = float(1.0 / np.sqrt(170.0))
    d4, d8 = 4.0 * norm, 8.0 * norm
    r2 = yr * yr + yi * yi
    f_pam_r = d4 - torch.abs(torch.abs(yr) - d8)
    f_pam_i = d4 - torch.abs(torch.abs(yi) - d8)
    inv_s = torch.clamp(0.05 / torch.clamp(nvar_eq, min=1e-4), 0.1, 8.0)
    return torch.stack([yr, yi, f_pam_r, f_pam_i, r2, yr * r2, yi * r2, inv_s], dim=1)


def build_features_16_torch(yr, yi, h_mag, nvar_eq):
    norm = float(1.0 / np.sqrt(170.0))
    d2, d4, d8 = 2.0 * norm, 4.0 * norm, 8.0 * norm
    f8 = build_features_8_torch(yr, yi, h_mag, nvar_eq)
    ayr, ayi = torch.abs(yr), torch.abs(yi)
    r2 = yr * yr + yi * yi
    r = torch.sqrt(r2 + 1e-6)
    l2r = d8 - ayr
    l2i = d8 - ayi
    l6r = d2 - torch.abs(torch.abs(ayr - d8) - d4)
    l6i = d2 - torch.abs(torch.abs(ayi - d8) - d4)
    return torch.cat([f8, torch.stack([r, r * r2, l2r, l2i, l6r, l6i, h_mag, yr * yi], dim=1)], dim=1)


class DemapMLP(nn.Module):
    def __init__(self, dims):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def infer_fp16(self, x):
        h = x.half()
        for mod in self.net:
            if isinstance(mod, nn.Linear):
                h = torch.nn.functional.linear(h, mod.weight.half(), mod.bias.half())
            else:
                h = torch.relu(h)
        return h.float()

    @torch.no_grad()
    def infer_int8(self, x):
        """Per-output-channel symmetric INT8 weights + per-batch INT8 activations with INT32 accumulation."""
        h = x.float()
        for mod in self.net:
            if isinstance(mod, nn.Linear):
                sx = torch.max(torch.abs(h)) / 127.0 + 1e-8
                xq = torch.clamp(torch.round(h / sx), -127, 127)
                w = mod.weight.data
                sw = torch.amax(torch.abs(w), dim=1, keepdim=True) / 127.0 + 1e-8  # per-row scale!
                wq = torch.clamp(torch.round(w / sw), -127, 127)
                acc = xq @ wq.t()
                h = acc * (sx * sw.t()) + mod.bias.data
            else:
                h = torch.relu(h)
        return h


@torch.no_grad()
def ldpc_decode_bg1_gpu(llr_tx_blocks, n_iters=12, alpha=0.75):
    """Bit-exact 3GPP BG1 layered normalized min-sum on GPU (NO bug clipping on L_app!)."""
    B = llr_tx_blocks.shape[0]
    L_app = torch.zeros((B, N_COLS, Z), dtype=torch.float32, device=DEVICE)
    # Clip input channel LLRs reasonably to [-24, 24] before BP
    L_app[:, 2:N_COLS, :] = torch.clamp(llr_tx_blocks.view(B, N_COLS - 2, Z), -24.0, 24.0)
    max_edges = row_ptr[M_ROWS]
    c_to_v = torch.zeros((B, max_edges, Z), dtype=torch.float32, device=DEVICE)

    for _ in range(n_iters):
        for r in range(M_ROWS):
            e0, e1 = row_ptr[r], row_ptr[r + 1]
            edges = [e for e in range(e0, e1) if col_idx[e] < N_COLS]
            deg = len(edges)
            msgs = torch.empty((deg, B, Z), dtype=torch.float32, device=DEVICE)
            for k, e in enumerate(edges):
                c = col_idx[e]
                sh = shifts_ils1[e] % Z
                v_rot = torch.roll(L_app[:, c, :], shifts=-sh, dims=1)
                msgs[k] = v_rot - c_to_v[:, e, :]

            abs_m = torch.abs(msgs)
            signs = torch.where(msgs < 0.0, -1.0, 1.0)
            tot_sign = torch.prod(signs, dim=0)
            min2_vals, min2_idx = torch.topk(abs_m, k=2, dim=0, largest=False)
            min1 = min2_vals[0]
            min2 = min2_vals[1]
            idx_min1 = min2_idx[0]

            for k, e in enumerate(edges):
                c = col_idx[e]
                sh = shifts_ils1[e] % Z
                mag = torch.where(idx_min1 == k, min2, min1) * alpha
                new_cv = tot_sign * signs[k] * mag
                c_to_v[:, e, :] = new_cv
                v_post_rot = msgs[k] + new_cv
                L_app[:, c, :] = torch.roll(v_post_rot, shifts=sh, dims=1)

    sys_llr = L_app[:, :22, :]
    bit_errs = torch.sum(sys_llr < 0.0, dim=(1, 2))
    bler = torch.mean((bit_errs > 0).float()).item()
    ber = (torch.mean(bit_errs.float()) / (22 * Z)).item()
    return bler, ber


def main():
    t0 = time.time()
    print(f"[INIT] Running on device: {DEVICE}")
    mlp_c = DemapMLP([8, 32, 8]).to(DEVICE)
    mlp_w = DemapMLP([16, 64, 64, 8]).to(DEVICE)

    opt_c = torch.optim.Adam(mlp_c.parameters(), lr=4e-3)
    opt_w = torch.optim.Adam(mlp_w.parameters(), lr=3e-3)
    bce = nn.BCEWithLogitsLoss()

    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(20261118)

    n_steps = 1500
    batch_syms = 8192
    for step in range(1, n_steps + 1):
        snr_db = float(15.0 + 10.0 * torch.rand(1).item())
        bits = torch.randint(0, 2, (batch_syms, 8), device=DEVICE, generator=gen)
        xr, xi = mod_256qam_gray_torch(bits)
        yr, yi, hmag, nvar = pass_impaired_channel_torch(xr, xi, snr_db, gen)
        target = 1.0 - bits.float()  # +LLR for bit 0

        f8 = build_features_8_torch(yr, yi, hmag, nvar)
        f16 = build_features_16_torch(yr, yi, hmag, nvar)

        opt_c.zero_grad()
        lc = bce(mlp_c(f8), target)
        lc.backward()
        opt_c.step()

        opt_w.zero_grad()
        lw = bce(mlp_w(f16), target)
        lw.backward()
        opt_w.step()

        if step in (500, 1000):
            for pg in opt_c.param_groups: pg["lr"] *= 0.35
            for pg in opt_w.param_groups: pg["lr"] *= 0.35
        if step in (1, 500, 1000, 1500):
            print(f"  step {step:4d}/{n_steps}: BCE compact={lc.item():.4f}, wide={lw.item():.4f}")

    print("\n[EVAL] Paired 3GPP BG1 (Z=384, Kb=22, M=22, R=0.524, 8448 info bits/CB) Coded BLER Sweep...")
    snr_grid = [16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0]
    n_cbs = 800  # 800 CBs * 8448 bits = 6.76 Mbits per SNR point!
    n_tx_bits = (N_COLS - 2) * Z
    n_res_per_cb = n_tx_bits // 8

    sweep = []
    for snr_db in snr_grid:
        egen = torch.Generator(device=DEVICE)
        egen.manual_seed(50000 + int(snr_db * 100))
        scram = torch.randint(0, 2, (n_cbs * n_res_per_cb, 8), device=DEVICE, generator=egen)
        xr, xi = mod_256qam_gray_torch(scram)
        yr, yi, hmag, nvar = pass_impaired_channel_torch(xr, xi, snr_db, egen)
        sign_u = 1.0 - 2.0 * scram.float()

        llr_ml = (classical_maxlog_256qam_llr_torch(yr, yi, nvar) * sign_u).reshape(n_cbs, n_tx_bits)
        f8 = build_features_8_torch(yr, yi, hmag, nvar)
        f16 = build_features_16_torch(yr, yi, hmag, nvar)

        llr_cf16 = (mlp_c.infer_fp16(f8) * sign_u).reshape(n_cbs, n_tx_bits)
        llr_ci8  = (mlp_c.infer_int8(f8) * sign_u).reshape(n_cbs, n_tx_bits)
        llr_wf16 = (mlp_w.infer_fp16(f16) * sign_u).reshape(n_cbs, n_tx_bits)
        llr_wi8  = (mlp_w.infer_int8(f16) * sign_u).reshape(n_cbs, n_tx_bits)

        uber_ml   = torch.mean((llr_ml < 0).float()).item()
        uber_cf16 = torch.mean((llr_cf16 < 0).float()).item()
        uber_wf16 = torch.mean((llr_wf16 < 0).float()).item()

        bler_ml, ber_ml     = ldpc_decode_bg1_gpu(llr_ml)
        bler_cf16, ber_cf16 = ldpc_decode_bg1_gpu(llr_cf16)
        bler_ci8, ber_ci8   = ldpc_decode_bg1_gpu(llr_ci8)
        bler_wf16, ber_wf16 = ldpc_decode_bg1_gpu(llr_wf16)
        bler_wi8, ber_wi8   = ldpc_decode_bg1_gpu(llr_wi8)

        print(f"  SNR={snr_db:4.1f} dB | UBER(ML={uber_ml:.4f}, C={uber_cf16:.4f}, W={uber_wf16:.4f}) | "
              f"BLER: MaxLog={bler_ml:.4f} | Compact(FP16={bler_cf16:.4f}, INT8={bler_ci8:.4f}) | Wide(FP16={bler_wf16:.4f}, INT8={bler_wi8:.4f})")
        sweep.append({
            "snr_db": snr_db,
            "uncoded_ber": {"maxlog": round(uber_ml, 6), "compact_fp16": round(uber_cf16, 6), "wide_fp16": round(uber_wf16, 6)},
            "bler": {
                "classical_maxlog": round(bler_ml, 5),
                "compact_8_32_8_fp16": round(bler_cf16, 5),
                "compact_8_32_8_int8": round(bler_ci8, 5),
                "wide_16_64_64_8_fp16": round(bler_wf16, 5),
                "wide_16_64_64_8_int8": round(bler_wi8, 5),
            },
            "coded_ber": {
                "classical_maxlog": ber_ml,
                "compact_8_32_8_fp16": ber_cf16,
                "wide_16_64_64_8_fp16": ber_wf16,
            }
        })

    out_obj = {
        "device": str(DEVICE),
        "channel": "256QAM + Rician(K=12) + Rapp_PA(Asat=1.50,p=2.0) + Saleh_AMPM(alpha=0.38,beta=0.50) + PhaseErr(0.018rad)",
        "ldpc": "3GPP_TS38.212_BG1_Z384_Kb22_M22_R0.524_12iter_OMS",
        "n_codeblocks_per_snr": n_cbs,
        "info_bits_per_cb": 22 * Z,
        "snr_sweep": sweep,
    }
    with open("/tmp/neural_demapper_bler.json", "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[DONE] Completed in {time.time() - t0:.2f}s -> /tmp/neural_demapper_bler.json")


if __name__ == "__main__":
    main()
