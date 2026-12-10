"""Generate publication-grade vector figures for the ACL 2027 manuscript from archived JSON outputs.

Outputs:
  - paper_acl2027/figures/noise_and_gains.pdf  (Figure 2: E2E vs Paired MDE + 10% depth x hop gain split)
  - paper_acl2027/figures/depth0_pareto.pdf    (Figure 3: Zero-search runtime Pareto frontier on New validation)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/data/zzb/Auto_Research/Auto_1")
RUNS = ROOT / "rag_build/eval_runs/par_acl2027"
OUT = ROOT / "paper_acl2027/figures"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_figure2() -> None:
    # Panel (a): MDE at N=2,700 (80% power) from Table A2 (power_analysis)
    labels_a = [
        "Paired (frozen)",
        "E2E: Tag., raw",
        "E2E: Tag., san.",
        "E2E: Seed",
        "E2E: Search-o1",
    ]
    mdes = [0.35, 1.20, 1.20, 1.26, 1.56]
    var_mult = ["1.0x", "11.7x", "11.7x", "12.9x", "19.8x"]
    colors_a = ["#0072B2", "#B0B8C1", "#B0B8C1", "#98A4B3", "#7B8A9C"]

    # Panel (b): 10% budgeted Retrieve-Keep split by hop x depth (New val., N=2,700) from revision_round2
    r2 = json.loads((RUNS / "revision_round2/analysis.json").read_text())
    hs = r2["budget_hop_split"]["qwen_new_validation"]
    # Extract exact estimates & 95% CIs
    buckets = [
        ("Single-hop\n$d=0$", "single", "zero", "99s, 11 fix\n+8.06/rev"),
        ("Single-hop\n$d\\geq 1$", "single", "searched", "36s, 0 fix\n+1.4–2.0/rev"),
        ("Multi-hop\n$d=0$", "multi", "zero", "72s, 0 fix\n+1.08/rev"),
        ("Multi-hop\n$d\\geq 1$", "multi", "searched", "63s, 1 fix\n+0.3–1.8/rev"),
    ]
    vals_b, lo_b, hi_b = [], [], []
    for _, h_k, d_k, _ in buckets:
        cell = hs["contributions"][f"T_minus_K_{h_k}_{d_k}"]
        est = 100.0 * cell["estimate"]
        c_lo, c_hi = 100.0 * cell["ci95"][0], 100.0 * cell["ci95"][1]
        vals_b.append(est)
        lo_b.append(max(0.0, est - c_lo))
        hi_b.append(max(0.0, c_hi - est))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 1.92), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # --- Panel (a) ---
    y = np.arange(len(labels_a))
    bars = ax1.barh(y, mdes, height=0.58, color=colors_a, edgecolor="#222222", linewidth=0.5)
    ax1.axvline(0.40, color="#D55E00", linestyle="--", linewidth=1.1, zorder=4)
    ax1.text(0.44, -0.58, "+0.40 (10% gain)", color="#D55E00", fontsize=6.9, fontweight="bold", va="center", ha="left")
    for idx, (bar, v, vm) in enumerate(zip(bars, mdes, var_mult)):
        x_txt = max(v, 0.43) + 0.04 if idx == 0 else v + 0.04
        ax1.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{v:.2f} ({vm} var.)",
                 va="center", ha="left", fontsize=6.9, color="#111111" if idx == 0 else "#333333",
                 fontweight="bold" if idx == 0 else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a)
    ax1.set_ylim(4.55, -0.88)
    ax1.set_xlim(0, 2.32)
    ax1.set_xlabel("Min. detectable effect at $N{=}2{,}700$ (macro-F1 pts)")
    ax1.set_title("(a) Paired vs. end-to-end detectability", fontweight="bold", pad=5)
    ax1.grid(axis="x", linestyle=":", alpha=0.45, linewidth=0.5)

    # --- Panel (b) ---
    x = np.arange(len(buckets))
    colors_b = ["#0072B2", "#CBD5E1", "#56B4E9", "#CBD5E1"]
    bars2 = ax2.bar(x, vals_b, width=0.52, color=colors_b, edgecolor="#222222", linewidth=0.5, zorder=3)
    ax2.errorbar(x, vals_b, yerr=[lo_b, hi_b], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5, zorder=4)
    ax2.axhline(0.0, color="#333333", linewidth=0.6)
    for idx, (bar, v, hi, (_, _, _, note)) in enumerate(zip(bars2, vals_b, hi_b, buckets)):
        top_y = max(v + hi, 0.03) + 0.035
        ax2.text(bar.get_x() + bar.get_width() / 2, top_y, f"{v:+.2f}",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold" if idx == 0 else "normal")
        ax2.text(bar.get_x() + bar.get_width() / 2, -0.145, note,
                 ha="center", va="top", fontsize=5.8, color="#333333", linespacing=1.10)
    ax2.set_xticks(x)
    ax2.set_xticklabels([b[0] for b in buckets], fontsize=7.2)
    ax2.set_xlim(-0.64, 3.60)
    ax2.set_ylim(-0.35, 0.72)
    ax2.set_ylabel("Macro-F1 contrib. (pts)")
    ax2.set_title("(b) 10% Retrieve$-$Keep (New val., $+0.40$)", fontweight="bold", pad=5)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, linewidth=0.5)

    fig.tight_layout(w_pad=1.8, pad=0.35)
    out_path = OUT / "noise_and_gains.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_figure3() -> None:
    r3 = json.loads((RUNS / "revision_round3/analysis.json").read_text())
    nv = r3["runtime_hide_short"]["new_validation_2700"]
    dep = nv["rules"]["deployed"]
    costs = nv["costs"]

    # Clean, non-overlapping absolute label positions (x_lbl, y_lbl, ha)
    arms = [
        ("short_q_show", "Show, short\n(6 tok)", "#009E73", "o", (3.0, 0.72), "center"),
        ("short_q_hide", "Hide, short\n(direct RAG, 6 tok)", "#56B4E9", "s", (12.6, 0.44), "center"),
        ("thinking_q_show", "Show, thinking\n(550 tok)", "#0072B2", "D", (2.9, 3.08), "center"),
        ("thinking_q_hide", "Hide, thinking\n(566 tok)", "#3B5998", "^", (8.2, 3.30), "center"),
        ("pre_forced_searchr1", "Force search\n(38 tok)", "#D55E00", "P", (17.2, 2.95), "left"),
    ]

    fig, ax = plt.subplots(figsize=(3.32, 2.34))

    # Pareto frontier: Keep (0,0) -> Show, short -> Show, thinking -> Hide, thinking -> Force search
    frontier_keys = ["short_q_show", "thinking_q_show", "thinking_q_hide", "pre_forced_searchr1"]
    fx = [0.0] + [dep["fix_break"][k]["brk_per_1k"] for k in frontier_keys]
    fy = [0.0] + [100.0 * dep["effects"][k]["estimate"] for k in frontier_keys]
    ax.plot(fx, fy, linestyle="--", color="#888888", linewidth=0.9, zorder=1)
    ax.scatter([0.0], [0.0], color="#444444", s=26, zorder=3)
    ax.text(0.55, 0.02, "Keep", fontsize=6.8, color="#444444", va="center")

    pts = {}
    for key, lbl, col, mk, (lx, ly), ha in arms:
        x = dep["fix_break"][key]["brk_per_1k"]
        est = 100.0 * dep["effects"][key]["estimate"]
        lo = est - 100.0 * dep["effects"][key]["ci95"][0]
        hi = 100.0 * dep["effects"][key]["ci95"][1] - est
        tok = costs[key]["per_stop_generated"]
        ms = 34 if tok < 15 else (56 if tok < 100 else 72)
        ax.errorbar(x, est, yerr=[[lo], [hi]], fmt="none", ecolor=col, elinewidth=1.0, capsize=2.5, alpha=0.85, zorder=2)
        ax.scatter([x], [est], color=col, marker=mk, s=ms, edgecolor="#111111", linewidth=0.5, zorder=4)
        ax.text(lx, ly, lbl, fontsize=6.6, color="#111111", ha=ha, va="center", linespacing=1.06,
                fontweight="bold" if key in ("short_q_show", "thinking_q_show", "pre_forced_searchr1") else "normal")
        pts[key] = (x, est)

    # Highlight Show-short vs Hide-short arrow (similar F1 point estimate, 4.2x fewer breaks)
    x_h, y_h = pts["short_q_hide"]
    x_s, y_s = pts["short_q_show"]
    ax.annotate(
        "", xy=(x_s + 0.60, y_s - 0.03), xytext=(x_h - 0.60, y_h - 0.03),
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.0, ls="-"),
        zorder=3,
    )
    ax.text((x_s + x_h) / 2, y_s - 0.12, "similar F1 (+0.05)\n4.2$\\times$ fewer breaks",
            ha="center", va="top", fontsize=6.0, color="#007A57", style="italic", linespacing=1.08)

    # Off-axis reference marker for E2E Prompt: always search (+2.01 F1, 40.0 brk/1k overall)
    ax.plot([17.4, 22.4], [2.01, 2.01], linestyle=":", color="#CC3311", linewidth=0.9, zorder=2)
    ax.annotate(
        "", xy=(22.85, 2.01), xytext=(21.5, 2.01),
        arrowprops=dict(arrowstyle="-|>", color="#CC3311", lw=1.2),
        zorder=5,
    )
    ax.text(
        22.55, 1.32, "Always-search\nprompt (+2.01;\n40.0 brk/1k $\\rightarrow$)",
        ha="right", va="center", fontsize=5.7, color="#A82010",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F3", edgecolor="#CC3311", lw=0.6),
        linespacing=1.08, zorder=5,
    )

    ax.set_xlim(-0.8, 23.1)
    ax.set_ylim(-0.22, 3.82)
    ax.set_xlabel("Broken correct answers per 1,000 Qs (safer $\\leftarrow$)")
    ax.set_ylabel("Macro-F1 gain vs. Keep (pts)")
    ax.set_title("Zero-search triggers (New val., $N{=}2{,}700$; 796 stops)", fontweight="bold", pad=5, fontsize=7.9)
    ax.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)

    fig.tight_layout(pad=0.35)
    out_path = OUT / "depth0_pareto.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    configure_style()
    make_figure2()
    make_figure3()
