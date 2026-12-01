"""
Step 14: Build 100% Intensive Care Medicine (ICM) Guidelines-Compliant Artwork.
- Font: Helvetica / Arial (TrueType embedded in EPS via ps.fonttype=42;
  crisp vector subscripts/superscripts via mathtext custom Arial — ZERO missing glyphs!)
- Official ICM Color Palette:
    Navy blue        #0c385c
    Light blue       #1770b8
    Dark mauve blue  #6b8ac5
    Light mauve blue #d0d9f0
    High-contrast crimson accent #9e2a2b (WCAG contrast 7.7:1, always paired with
    distinct line styles, marker shapes, or bar hatch patterns for B&W/colorblind accessibility)
- NO titles or captions inside illustrations; lowercase panel labels (a, b) only
- Springer large-journal column width: 174 mm (6.85 in), height <= 234 mm
- Zero transparency (framealpha=1.0, alpha=1.0) so PostScript EPS stays 100% pure vector
- Exports:
    Main manuscript (<=5 illustrations = 2 Tables + 3 Figures):
      outputs/submission_icm/figures_icm/Fig1.eps & Fig1.tif (600 DPI RGB LZW)
      outputs/submission_icm/figures_icm/Fig2.eps & Fig2.tif (600 DPI RGB LZW)
      outputs/submission_icm/figures_icm/Fig3.eps & Fig3.tif (600 DPI RGB LZW)
    Electronic Supplementary Material (Online Resource 1 / ESM_1.pdf):
      outputs/submission_icm/figures_esm/ESM_Fig1.eps & ESM_Fig1.tif (600 DPI RGB LZW)
      outputs/submission_icm/figures_esm/ESM_Fig2.eps & ESM_Fig2.tif (600 DPI RGB LZW)
    Optional Graphical Abstract:
      outputs/submission_icm/figures_icm/Graphical_Abstract.eps & Graphical_Abstract.tif (600 DPI RGB LZW)
"""
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import config

MM_TO_IN = 1.0 / 25.4
W_FULL = 174.0 * MM_TO_IN  # 6.850 in (Springer large-journal full width)

# Official ICM palette + accessible high-contrast accents (100% opaque for clean EPS)
ICM_NAVY = "#0c385c"
ICM_BLUE = "#1770b8"
ICM_DMAUVE = "#6b8ac5"
ICM_LMAUVE = "#d0d9f0"
ICM_CRIMSON = "#9e2a2b"
ICM_RUST = "#c85a17"
ICM_SLATE = "#334155"
ICM_MUTED = "#64748b"
ICM_GRID = "#cbd5e1"
ICM_BOXBG = "#f4f7fb"
ICM_PALE_RED = "#f9ebea"

ICM_DIR = config.OUTPUT_DIR / "submission_icm" / "figures_icm"
ESM_DIR = config.OUTPUT_DIR / "submission_icm" / "figures_esm"
ICM_DIR.mkdir(parents=True, exist_ok=True)
ESM_DIR.mkdir(parents=True, exist_ok=True)


def set_icm_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "font.size": 8.2,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.8,
        "axes.edgecolor": ICM_NAVY,
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
        "text.color": "#1e293b",
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "hatch.linewidth": 0.65,
    })


def save_icm_outputs(fig, out_dir: Path, stem: str, dpi: int = 600):
    eps_path = out_dir / f"{stem}.eps"
    png_path = out_dir / f"{stem}.png"
    tif_path = out_dir / f"{stem}.tif"

    fig.savefig(eps_path, format="eps", facecolor="white", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
        w_px, h_px = rgb.size
    print(f"[OK] {stem}: EPS ({eps_path.stat().st_size:,} B) | {dpi}-DPI TIFF {w_px}x{h_px} px ({w_px/dpi*25.4:.1f}x{h_px/dpi*25.4:.1f} mm)")


def build_fig1_survival_and_meta(res: dict):
    """Fig. 1 (Main): a) 28-day cumulative mortality curves; b) 4-cohort & meta-analytic forest plot."""
    set_icm_style()
    fig = plt.figure(figsize=(W_FULL, 136.0 * MM_TO_IN), dpi=300, facecolor="white")
    ax1 = fig.add_axes([0.11, 0.56, 0.85, 0.39])
    ax2 = fig.add_axes([0.36, 0.08, 0.39, 0.38])

    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    days = np.arange(0, 29)

    ax1.plot(days, 100 * (1 - np.array(p24["surv_early"][:29])), color=ICM_CRIMSON, lw=2.0, ls="-",
             marker="o", markevery=[0, 7, 14, 21, 28], markersize=4.0, label="Early RRT (≤24 h)")
    ax1.plot(days, 100 * (1 - np.array(p24["surv_cons"][:29])), color=ICM_NAVY, lw=2.0, ls="-",
             marker="s", markevery=[0, 7, 14, 21, 28], markersize=3.8, label="Watchful waiting (24 h)")
    ax1.plot(days, 100 * (1 - np.array(p48["surv_early"][:29])), color=ICM_RUST, lw=1.6, ls="--",
             marker="^", markevery=[0, 7, 14, 21, 28], markersize=4.0, label="Early RRT (≤48 h)")
    ax1.plot(days, 100 * (1 - np.array(p48["surv_cons"][:29])), color=ICM_BLUE, lw=1.6, ls=":",
             marker="D", markevery=[0, 7, 14, 21, 28], markersize=3.5, label="Watchful waiting (48 h)")

    ann = (
        "Pooled IPD (N = 3,683; 161 hospitals)\n"
        "24 h: 54.7% vs. 50.2% | RD +4.5% (P = 0.23) | HR 1.14 (0.92–1.39)\n"
        "48 h: 52.5% vs. 49.3% | RD +3.3% (P = 0.23) | HR 1.10 (0.94–1.27)\n"
        "Max weighted SMD: 0.033 (24 h), 0.029 (48 h) | RRT avoided: 83.0%–87.6%"
    )
    ax1.text(0.98, 0.06, ann, transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.38", facecolor=ICM_BOXBG, edgecolor=ICM_DMAUVE, lw=0.8), linespacing=1.35)
    ax1.set_xlim(0, 28)
    ax1.set_ylim(0, 72)
    ax1.set_xticks([0, 7, 14, 21, 28])
    ax1.set_xlabel(r"Days from KDIGO stage 3 AKI onset ($\mathrm{T_0}$)", labelpad=4)
    ax1.set_ylabel("Overlap-weighted cumulative\nmortality (%)")
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.5, columnspacing=1.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls=":", color=ICM_GRID, lw=0.6)
    fig.text(0.01, 0.965, "a", fontsize=11, fontweight="bold", color=ICM_NAVY)

    # Panel b: 4-Database & Pooled Forest Plot
    per24 = res["per_database"]["24h"]
    m24 = res["two_stage_meta"]["24h"]["rd28_meta"]
    items = [
        ("MIMIC-IV v3.1 (US; n = 1,520)", per24["MIMIC-IV"]["rd28"], per24["MIMIC-IV"]["rd28_ci_lo"], per24["MIMIC-IV"]["rd28_ci_hi"], ICM_NAVY, "o", False),
        ("eICU-CRD v2.0 (US, 158 hosp; n = 1,697)", per24["eICU-CRD"]["rd28"], per24["eICU-CRD"]["rd28_ci_lo"], per24["eICU-CRD"]["rd28_ci_hi"], ICM_NAVY, "o", False),
        ("NWICU v0.1.0 (US; n = 183)", per24["NWICU"]["rd28"], per24["NWICU"]["rd28_ci_lo"], per24["NWICU"]["rd28_ci_hi"], ICM_NAVY, "o", False),
        ("SICdb v1.0.8 (Europe; n = 283)", per24["SICdb"]["rd28"], per24["SICdb"]["rd28_ci_lo"], per24["SICdb"]["rd28_ci_hi"], ICM_RUST, "s", False),
        (rf"Two-stage RE meta (24 h; $I^2$ = {m24['I2_pct']:.1f}%, P-het = {m24['p_heterogeneity']:.3f})", m24["pooled_re"], m24["ci_lo_re"], m24["ci_hi_re"], ICM_DMAUVE, "D", True),
        ("Pooled IPD CCW-OW (24 h; N = 3,683)", p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], ICM_CRIMSON, "D", True),
        ("Pooled IPD CCW-OW (48 h; N = 3,683)", p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], ICM_BLUE, "D", True),
    ]
    y_pos = np.arange(len(items))
    ax2.axvline(0, color=ICM_MUTED, ls="--", lw=0.9)
    ax2.axhline(3.5, color=ICM_GRID, ls="-", lw=0.8)
    for i, (lbl, rd, lo, hi, col, mk, is_b) in enumerate(items):
        ax2.errorbar(rd * 100, i, xerr=[[rd * 100 - lo * 100], [hi * 100 - rd * 100]],
                     fmt=mk, color=col, markersize=5.2 if is_b else 4.5, elinewidth=1.4, capsize=2.8)
        ax2.text(1.04, i, f"{rd*100:+.1f}% ({lo*100:+.1f} to {hi*100:+.1f}%)",
                 transform=ax2.get_yaxis_transform(), va="center", ha="left",
                 fontsize=7.4, fontweight="bold" if is_b else "normal", color=col, clip_on=False)

    ax2.text(1.04, -0.82, "28-day RD (95% CI)", transform=ax2.get_yaxis_transform(),
             va="center", ha="left", fontsize=7.6, fontweight="bold", color=ICM_NAVY, clip_on=False)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=7.2)
    ax2.set_ylim(len(items) - 0.5, -0.6)
    ax2.set_xlim(-28, 52)
    ax2.set_xlabel("28-day mortality risk difference (%)", labelpad=4)
    ax2.text(0.0, -0.22, "← Favors early RRT", transform=ax2.transAxes, fontsize=7.4, color=ICM_BLUE, ha="left")
    ax2.text(1.0, -0.22, "Favors watchful waiting →", transform=ax2.transAxes, fontsize=7.4, color=ICM_CRIMSON, ha="right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", ls=":", color=ICM_GRID, lw=0.6)
    fig.text(0.01, 0.475, "b", fontsize=11, fontweight="bold", color=ICM_NAVY)

    save_icm_outputs(fig, ICM_DIR, "Fig1", dpi=600)


def build_fig2_hte_and_kidney(res: dict):
    """Fig. 2 (Main): a) Subgroup & lab-subphenotype HTE; b) MAKE30 & CRRT vs IHD modality (accessible hatches)."""
    set_icm_style()
    fig = plt.figure(figsize=(W_FULL, 146.0 * MM_TO_IN), dpi=300, facecolor="white")
    ax1 = fig.add_axes([0.34, 0.51, 0.62, 0.45])
    ax2 = fig.add_axes([0.11, 0.11, 0.85, 0.30])

    s24 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "24h"}
    s48 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "48h"}
    sp24 = res["pure_lab_subphenotypes"]["hte"]["24h"]
    sp48 = res["pure_lab_subphenotypes"]["hte"]["48h"]

    rows = [
        ("Hematologic malignancy", s24["Hematologic malignancy"], s48["Hematologic malignancy"]),
        ("Metastatic solid tumor", s24["Metastatic solid tumor"], s48["Metastatic solid tumor"]),
        ("Non-metastatic solid tumor", s24["Non-metastatic solid tumor"], s48["Non-metastatic solid tumor"]),
        (r"Vasopressor shock at $\mathrm{T_0^a}$", s24["Vasopressor-dependent shock"], s48["Vasopressor-dependent shock"]),
        (r"No vasopressor at $\mathrm{T_0^a}$", s24["No vasopressor at T0"], s48["No vasopressor at T0"]),
        (r"Invasive ventilation at $\mathrm{T_0^b}$", s24["Invasive mechanical ventilation"], s48["Invasive mechanical ventilation"]),
        (r"No invasive ventilation$\mathrm{^b}$", s24["No invasive ventilation"], s48["No invasive ventilation"]),
        ("Oliguric/anuric stage 3", s24["Oliguric/Anuric Stage 3"], s48["Oliguric/Anuric Stage 3"]),
        ("SCr-only stage 3", s24["SCr-only Stage 3"], s48["SCr-only Stage 3"]),
        (r"Lab SP1: renal-predominant$\mathrm{^c}$", sp24["SP1_Renal_Metabolic"], sp48["SP1_Renal_Metabolic"]),
        (r"Lab SP2: hepato-inflammatory$\mathrm{^c}$", sp24["SP2_Hepato_Inflammatory_MultiOrgan"], sp48["SP2_Hepato_Inflammatory_MultiOrgan"]),
    ]

    ax1.axvline(0, color=ICM_NAVY, ls="--", lw=0.9)
    for sep in [2.5, 6.5, 8.5]:
        ax1.axhline(sep, color=ICM_GRID, lw=0.65)

    for i, (lbl, r24, r48) in enumerate(rows):
        ax1.errorbar(r24["rd28"] * 100, i - 0.15,
                     xerr=[[r24["rd28"] * 100 - r24["rd28_ci_lo"] * 100], [r24["rd28_ci_hi"] * 100 - r24["rd28"] * 100]],
                     fmt="o", color=ICM_CRIMSON, markersize=4.3, elinewidth=1.25, capsize=2.3,
                     label="24 h grace period" if i == 0 else None)
        ax1.errorbar(r48["rd28"] * 100, i + 0.15,
                     xerr=[[r48["rd28"] * 100 - r48["rd28_ci_lo"] * 100], [r48["rd28_ci_hi"] * 100 - r48["rd28"] * 100]],
                     fmt="s", color=ICM_BLUE, markersize=4.1, elinewidth=1.25, capsize=2.3,
                     label="48 h grace period" if i == 0 else None)

    ax1.set_yticks(np.arange(len(rows)))
    ax1.set_yticklabels([f"{lbl} (n = {r24['n_eligible']:,})" for lbl, r24, _ in rows], fontsize=7.4)
    ax1.set_ylim(len(rows) - 0.45, -0.55)
    ax1.set_xlim(-22, 30)
    ax1.set_xlabel("28-day mortality risk difference, % (early RRT vs. watchful waiting)", labelpad=4)
    ax1.legend(frameon=True, facecolor="white", edgecolor=ICM_GRID, framealpha=1.0, loc="lower right", fontsize=7.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", ls=":", color=ICM_GRID, lw=0.6)
    fig.text(0.01, 0.968, "a", fontsize=11, fontweight="bold", color=ICM_NAVY)

    # Panel b: MAKE30 & Initial Modality with accessible color + hatch patterns
    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    mod = res["crrt_vs_ihd_modality"]

    cats = ["MAKE30\n(24 h grace)", "MAKE30\n(48 h grace)", "28-day mortality\n(CRRT vs. IHD)", "MAKE30\n(CRRT vs. IHD)"]
    vals1 = [p24["make30_early"] * 100, p48["make30_early"] * 100, mod["death28_crrt"] * 100, mod["make30_crrt"] * 100]
    vals2 = [p24["make30_cons"] * 100, p48["make30_cons"] * 100, mod["death28_ihd"] * 100, mod["make30_ihd"] * 100]
    pvals = [
        f"P < 0.001 (+{p24['make30_rd']*100:.1f}%)",
        f"P < 0.001 (+{p48['make30_rd']*100:.1f}%)",
        f"P = {mod['rd28_p']:.2f} ({mod['rd28']*100:+.1f}%)",
        f"P = {mod['make30_rd_p']:.2f} ({mod['make30_rd']*100:+.1f}%)",
    ]

    x = np.arange(len(cats))
    w = 0.34
    cols1 = [ICM_CRIMSON, ICM_CRIMSON, ICM_NAVY, ICM_NAVY]
    hatches1 = ["", "", "///", "///"]
    cols2 = [ICM_BLUE, ICM_BLUE, ICM_LMAUVE, ICM_LMAUVE]
    hatches2 = ["...", "...", "xxx", "xxx"]

    for i in range(len(cats)):
        if cols1[i] == ICM_NAVY:
            ax2.bar(x[i] - w / 2, vals1[i], w, color=cols1[i], edgecolor="#d0d9f0", linewidth=0.5, hatch=hatches1[i])
            ax2.bar(x[i] - w / 2, vals1[i], w, facecolor="none", edgecolor=ICM_NAVY, linewidth=0.8)
        else:
            ax2.bar(x[i] - w / 2, vals1[i], w, color=cols1[i], edgecolor=ICM_NAVY, linewidth=0.75, hatch=hatches1[i])
        if cols2[i] == ICM_BLUE:
            ax2.bar(x[i] + w / 2, vals2[i], w, color=cols2[i], edgecolor="#d0d9f0", linewidth=0.5, hatch=hatches2[i])
            ax2.bar(x[i] + w / 2, vals2[i], w, facecolor="none", edgecolor=ICM_NAVY, linewidth=0.8)
        else:
            ax2.bar(x[i] + w / 2, vals2[i], w, color=cols2[i], edgecolor=ICM_NAVY, linewidth=0.75, hatch=hatches2[i])
        ax2.text(x[i] - w / 2, vals1[i] + 1.8, f"{vals1[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax2.text(x[i] + w / 2, vals2[i] + 1.8, f"{vals2[i]:.1f}%", ha="center", va="bottom", fontsize=7.4)
        top_y = max(vals1[i], vals2[i]) + 10.0
        ax2.text(x[i], top_y, pvals[i], ha="center", va="bottom", fontsize=7.4,
                 fontweight="bold" if i < 2 else "normal", color=ICM_CRIMSON if i < 2 else ICM_NAVY)

    ax2.axvline(1.5, color=ICM_MUTED, ls="--", lw=0.85)
    ax2.text(0.5, 103, "Timing strategy (N = 3,683)", ha="center", fontsize=8.0, fontweight="bold", color=ICM_NAVY)
    ax2.text(2.5, 103, "Initial modality (n = 343)", ha="center", fontsize=8.0, fontweight="bold", color=ICM_NAVY)
    ax2.set_ylim(0, 112)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylabel("Overlap-weighted\nincidence (%)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", ls=":", color=ICM_GRID, lw=0.6)

    legend_handles = [
        mpatches.Patch(facecolor=ICM_CRIMSON, edgecolor=ICM_NAVY, lw=0.75, label="Early RRT"),
        mpatches.Patch(facecolor=ICM_BLUE, edgecolor="#d0d9f0", lw=0.75, hatch="...", label="Watchful waiting"),
        mpatches.Patch(facecolor=ICM_NAVY, edgecolor="#d0d9f0", lw=0.75, hatch="///", label="Initial CRRT"),
        mpatches.Patch(facecolor=ICM_LMAUVE, edgecolor=ICM_NAVY, lw=0.75, hatch="xxx", label="Initial IHD"),
    ]
    ax2.legend(handles=legend_handles, ncol=4, frameon=True, facecolor="white", edgecolor=ICM_GRID,
               framealpha=1.0, loc="upper center", bbox_to_anchor=(0.5, -0.21), fontsize=7.4,
               columnspacing=1.1, handlelength=1.5)
    fig.text(0.01, 0.425, "b", fontsize=11, fontweight="bold", color=ICM_NAVY)

    save_icm_outputs(fig, ICM_DIR, "Fig2", dpi=600)


def build_fig3_sensitivity(res: dict):
    """Fig. 3 (Main): 16-specification sensitivity forest plot (no internal title, ICM palette + distinct shapes)."""
    set_icm_style()
    sb = res["sensitivity_battery"]
    alt = res["pooled_alt_estimands"]
    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    p90 = res["pooled_90d_registry_24h"]

    items = [
        ("Primary: pooled IPD CCW-OW (24 h)", p24["n_eligible"], p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], ICM_CRIMSON, "D", True),
        ("Co-primary: pooled IPD CCW-OW (48 h)", p48["n_eligible"], p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], ICM_NAVY, "D", True),
        (r"Full-Code only at $\mathrm{T_0}$ (MIMIC + eICU, 24 h)", sb["FullCode_MIMIC_plus_eICU_24h"]["n_eligible"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28_ci_lo"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28_ci_hi"], ICM_BLUE, "o", False),
        (r"Full-Code only at $\mathrm{T_0}$ (MIMIC + eICU, 48 h)", sb["FullCode_MIMIC_plus_eICU_48h"]["n_eligible"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28_ci_lo"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28_ci_hi"], ICM_BLUE, "o", False),
        ("Active cancer / chemo-ICI (notes + Rx, 24 h)", sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["n_eligible"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28_ci_lo"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28_ci_hi"], ICM_BLUE, "o", False),
        ("Excl. comfort measures / WLST (notes, 24 h)", sb["MIMIC_Excl_CMO_WLST_24h"]["n_eligible"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28_ci_lo"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28_ci_hi"], ICM_BLUE, "o", False),
        ("Excl. obstructive uropathy (notes, 24 h)", sb["MIMIC_Excl_ObstructiveAKI_24h"]["n_eligible"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28_ci_lo"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28_ci_hi"], ICM_NAVY, "s", False),
        ("Excl. back-calculated baseline SCr (24 h)", sb["Pooled_MeasuredBaselineSCr_24h"]["n_eligible"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28_ci_lo"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28_ci_hi"], ICM_NAVY, "s", False),
        ("CRRT-only initiation (excl. IHD, 24 h)", sb["Pooled_CRRT_Only_Excl_IHD_24h"]["n_eligible"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28_ci_lo"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28_ci_hi"], ICM_NAVY, "s", False),
        ("Watchful waiting without rescue (24 h)", sb["Pooled_StrictNoRescue_24h"]["n_eligible"], sb["Pooled_StrictNoRescue_24h"]["rd28"], sb["Pooled_StrictNoRescue_24h"]["rd28_ci_lo"], sb["Pooled_StrictNoRescue_24h"]["rd28_ci_hi"], ICM_NAVY, "s", False),
        ("Alternative estimand: CCW-ATT (24 h)", alt["24h_ATT"]["n_eligible"], alt["24h_ATT"]["rd28"], alt["24h_ATT"]["rd28_ci_lo"], alt["24h_ATT"]["rd28_ci_hi"], ICM_DMAUVE, "^", False),
        ("Alternative estimand: CCW-ATT (48 h)", alt["48h_ATT"]["n_eligible"], alt["48h_ATT"]["rd28"], alt["48h_ATT"]["rd28_ci_lo"], alt["48h_ATT"]["rd28_ci_hi"], ICM_DMAUVE, "^", False),
        ("90-day mortality (registry cohorts, 24 h)", p90["n_eligible"], p90["rd90"], p90["rd90_ci_lo"], p90["rd90_ci_hi"], ICM_DMAUVE, "^", False),
        ("Leave-one-out: excl. SICdb (US only, 24 h)", sb["Pooled_LODO_Excl_SICdb_24h"]["n_eligible"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28_ci_hi"], ICM_SLATE, "v", False),
        ("Leave-one-out: excl. eICU-CRD (24 h)", sb["Pooled_LODO_Excl_eICU_24h"]["n_eligible"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28_ci_hi"], ICM_SLATE, "v", False),
        ("Leave-one-out: excl. MIMIC-IV (24 h)", sb["Pooled_LODO_Excl_MIMIC_24h"]["n_eligible"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28_ci_hi"], ICM_SLATE, "v", False),
    ]

    fig = plt.figure(figsize=(W_FULL, 120.0 * MM_TO_IN), dpi=300, facecolor="white")
    ax = fig.add_axes([0.40, 0.11, 0.36, 0.83])
    y_pos = np.arange(len(items))
    ax.axvline(0, color=ICM_CRIMSON, ls="--", lw=0.95)
    for sep in [1.5, 5.5, 9.5, 12.5]:
        ax.axhline(sep, color=ICM_GRID, lw=0.65)

    for i, (lbl, n_c, rd, lo, hi, col, mk, is_b) in enumerate(items):
        ax.errorbar(rd * 100, i, xerr=[[rd * 100 - lo * 100], [hi * 100 - rd * 100]],
                    fmt=mk, color=col, markersize=4.8 if is_b else 4.2, elinewidth=1.3, capsize=2.5)
        ax.text(1.03, i, f"{rd*100:+.1f}% ({lo*100:+.1f} to {hi*100:+.1f}%)",
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.4,
                fontweight="bold" if is_b else "normal", color=col, clip_on=False)

    ax.text(1.03, -0.82, "Mortality RD (95% CI)", transform=ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=7.6, fontweight="bold", color=ICM_NAVY, clip_on=False)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{it[0]} (n = {it[1]:,})" for it in items], fontsize=7.2)
    ax.set_ylim(len(items) - 0.4, -0.65)
    ax.set_xlim(-22, 24)
    ax.set_xlabel("Mortality risk difference, % (early RRT vs. watchful waiting)", labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls=":", color=ICM_GRID, lw=0.6)

    save_icm_outputs(fig, ICM_DIR, "Fig3", dpi=600)


def build_esm_fig1_strobe_flow():
    """ESM Supplementary Fig. 1 (Online Resource 1): 4-database screening flow (orthogonal CONSORT layout, ICM palette)."""
    set_icm_style()
    fig, ax = plt.subplots(figsize=(W_FULL, 158.0 * MM_TO_IN), dpi=300, facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 126)
    ax.axis("off")

    def box(x, y, w, h, txt, fc=ICM_BOXBG, ec=ICM_NAVY, lw=1.0, fs=6.6, bold=False, tc="#1e293b", ha="center"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        tx = x + w / 2 if ha == "center" else x + 1.4
        ax.text(tx, y + h / 2, txt, ha=ha, va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc, linespacing=1.32)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=ICM_NAVY, lw=1.15, mutation_scale=10))

    dbs = [
        ("MIMIC-IV v3.1 (US)\nBoston Academic ICU", "10,250 cancer patients\n(14,330 ICU stays)", ICM_LMAUVE, ICM_NAVY),
        ("eICU-CRD v2.0 (US)\n158 Eligible Hospitals", "25,065 cancer patients\n(31,387 ICU stays)", ICM_LMAUVE, ICM_NAVY),
        ("NWICU v0.1.0 (US)\nChicago Academic ICU", "2,029 cancer patients\n(2,434 ICU stays)", ICM_LMAUVE, ICM_NAVY),
        ("SICdb v1.0.8 (Europe)\nSalzburg, Austria", "3,286 cancer patients\n(3,983 ICU stays)", "#eef2ff", ICM_DMAUVE),
    ]
    xs = [1.5, 26.2, 50.9, 75.6]
    for x, (hdr, sub, fc, ec) in zip(xs, dbs):
        box(x, 109.5, 22.8, 14.2, f"{hdr}\n{sub}", fc=fc, ec=ec, lw=1.0, fs=6.4)
        arrow(x + 11.4, 108.8, 50, 102.2)

    box(14.0, 90.8, 72.0, 10.6,
        "Total screened critically ill adults with malignancy (2 continents)\n"
        "N = 40,630 unique patients (52,134 ICU stays; 161 hospitals)",
        fc=ICM_BOXBG, ec=ICM_NAVY, lw=1.2, fs=7.1, bold=True, tc=ICM_NAVY)

    # Vertical stem 1 + orthogonal horizontal exclusion branch 1
    arrow(30.25, 90.1, 30.25, 69.2)
    arrow(30.25, 79.6, 62.2, 79.6)
    box(63.0, 71.3, 35.5, 16.6,
        "Excluded before AKI screening:\n"
        "• ESKD, chronic dialysis, or\n"
        "  kidney transplant (n = 1,185)\n"
        "• Did not reach KDIGO stage 3\n"
        "  AKI in ICU (n = 34,838)",
        fc=ICM_PALE_RED, ec=ICM_CRIMSON, lw=0.95, fs=6.3, ha="left")

    box(2.5, 56.2, 55.5, 12.2,
        "Developed KDIGO stage 3 AKI in ICU (first qualifying stay)\n"
        "N = 4,607 unique patients\n"
        "MIMIC-IV: 1,895 | eICU: 2,146 | NWICU: 242 | SICdb: 324",
        fc=ICM_LMAUVE, ec=ICM_BLUE, lw=1.1, fs=6.6, bold=True, tc=ICM_NAVY)

    # Vertical stem 2 + orthogonal horizontal exclusion branch 2
    arrow(30.25, 55.5, 30.25, 34.4)
    arrow(30.25, 45.0, 62.2, 45.0)
    box(63.0, 35.7, 35.5, 18.6,
        r"Excluded at time zero ($\mathrm{T_0}$):" + "\n"
        + r"• RRT or death prior to $\mathrm{T_0}$" + "\n"
        + "  (n = 179)\n"
        + r"• Urgent RRT indication at $\mathrm{T_0}$" + "\n"
        + r"  ($\mathrm{K^+}$ > 6.0, pH < 7.15, or" + "\n"
        + r"  $\mathrm{HCO_3^-}$ < 12.0 mmol/L; n = 745)",
        fc=ICM_PALE_RED, ec=ICM_CRIMSON, lw=0.95, fs=6.3, ha="left")

    box(2.5, 19.6, 55.5, 14.0,
        r"FINAL TARGET TRIAL ELIGIBLE COHORT (cloned at exact $\mathrm{T_0}$)" + "\n"
        "N = 3,683 eligible patients\n"
        "719 hematologic | 931 metastatic | 2,033 non-metastatic solid\n"
        "MIMIC-IV: 1,520 | eICU: 1,697 | NWICU: 183 | SICdb: 283",
        fc="#e6f2fa", ec=ICM_NAVY, lw=1.35, fs=6.5, bold=True, tc=ICM_NAVY)

    # Clean orthogonal fork into Arm A and Arm B
    ax.plot([30.25, 30.25], [18.9, 16.5], color=ICM_NAVY, lw=1.15)
    ax.plot([24.4, 74.2], [16.5, 16.5], color=ICM_NAVY, lw=1.15)
    arrow(24.4, 16.5, 24.4, 14.0)
    arrow(74.2, 16.5, 74.2, 14.0)

    box(1.8, 1.2, 45.2, 12.0,
        "Cloned Arm A: early RRT strategy\n"
        "Initiate RRT ≤24 h (146 adherent; ESS = 140.0)\n"
        "or ≤48 h (210 adherent; ESS = 202.2)\n"
        "Overlap weight h(X) = e(X)[1 − e(X)]",
        fc=ICM_PALE_RED, ec=ICM_CRIMSON, lw=1.0, fs=6.4)
    box(50.2, 1.2, 48.0, 12.0,
        "Cloned Arm B: watchful-waiting strategy\n"
        "Defer RRT ≥24 h / 48 h unless emergent\n"
        + r"($\mathrm{K^+}$ > 6.0, pH < 7.15, or $\mathrm{HCO_3^-}$ < 12 mmol/L)" + "\n"
        "6 h lagged IPCW | 83.0%–87.6% avoided RRT",
        fc=ICM_LMAUVE, ec=ICM_NAVY, lw=1.0, fs=6.4)

    save_icm_outputs(fig, ESM_DIR, "ESM_Fig1", dpi=600)


def build_esm_fig2_love_plot():
    """ESM Supplementary Fig. 2 (Online Resource 1): 22-covariate Love plot (no internal title, ICM palette)."""
    set_icm_style()
    smd24 = pd.read_csv(config.OUTPUT_DIR / "transatlantic_smd_24h.csv")
    smd48 = pd.read_csv(config.OUTPUT_DIR / "transatlantic_smd_48h.csv").rename(
        columns={"smd_unweighted": "smd_unw_48", "smd_weighted": "smd_wtd_48"}
    )
    m = smd24.merge(smd48[["covariate", "smd_unw_48", "smd_wtd_48"]], on="covariate").sort_values("smd_unweighted")
    nice = {
        "age": "Age", "weight_kg": "Body weight", "baseline_scr": "Baseline SCr",
        "hours_icu_to_t0": r"ICU admission to $\mathrm{T_0}$", "scr_t0": r"SCr at $\mathrm{T_0}$", "k_t0": r"Potassium at $\mathrm{T_0}$",
        "hco3_t0": r"Bicarbonate at $\mathrm{T_0}$", "lactate_t0": r"Lactate at $\mathrm{T_0}$", "bun_t0": r"BUN at $\mathrm{T_0}$",
        "platelets_t0": r"Platelets at $\mathrm{T_0}$", "bilirubin_t0": r"Bilirubin at $\mathrm{T_0}$", "map_t0": r"MAP at $\mathrm{T_0}$",
        "is_male": "Male sex", "has_heme_cancer": "Hematologic malignancy",
        "has_metastatic_cancer": "Metastatic solid tumor", "sepsis_icd": "Sepsis diagnosis",
        "vasopressor_t0": r"Vasopressor at $\mathrm{T_0}$", "imv_t0": r"Invasive ventilation at $\mathrm{T_0}$",
        "trigger_uo": "Urine-output stage 3 trigger",
        "db_eICU-CRD": "Cohort: eICU-CRD", "db_NWICU": "Cohort: NWICU", "db_SICdb": "Cohort: SICdb (Europe)",
    }

    fig, ax = plt.subplots(figsize=(150.0 * MM_TO_IN, 120.0 * MM_TO_IN), dpi=300, facecolor="white")
    y = np.arange(len(m))
    ax.scatter(m["smd_unweighted"], y, color=ICM_CRIMSON, marker="^", s=34, label="Unweighted (24 h; max = 0.716)")
    ax.scatter(m["smd_weighted"], y, color=ICM_NAVY, marker="o", s=34, label="CCW-OW (24 h; max = 0.033)")
    ax.scatter(m["smd_wtd_48"], y, color=ICM_BLUE, marker="s", s=26, label="CCW-OW (48 h; max = 0.029)")
    ax.axvline(0.10, ls="--", color=ICM_DMAUVE, lw=1.1, label="Balance threshold (SMD = 0.10)")
    ax.set_yticks(y)
    ax.set_yticklabels([nice.get(c, c) for c in m["covariate"]], fontsize=7.6)
    ax.set_xlabel("Absolute standardized mean difference (SMD)", labelpad=4)
    ax.legend(frameon=True, facecolor="white", edgecolor=ICM_GRID, framealpha=1.0, loc="lower right", fontsize=7.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls=":", color=ICM_GRID, lw=0.6)

    save_icm_outputs(fig, ESM_DIR, "ESM_Fig2", dpi=600)


def build_graphical_abstract_icm(res: dict):
    """ICM-palette 300-DPI & EPS Graphical Abstract (optional visual abstract, separate from 5 main illustrations)."""
    set_icm_style()
    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    p90 = res["pooled_90d_registry_24h"]
    m24 = res["two_stage_meta"]["24h"]["rd28_meta"]
    mod = res["crrt_vs_ihd_modality"]
    s24 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "24h"}
    s48 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "48h"}
    sp24 = res["pure_lab_subphenotypes"]["hte"]["24h"]

    fig = plt.figure(figsize=(15.0, 8.6), dpi=300, facecolor="white")
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 100)
    bg.axis("off")

    def rbox(x, y, w, h, fc, ec, lw=1.1, rad=1.0, z=2):
        bg.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.25,rounding_size={rad}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
        ))

    rbox(1.2, 87.2, 97.6, 11.2, fc=ICM_NAVY, ec=ICM_NAVY, lw=0, rad=1.2)
    bg.text(50.0, 94.6, "Early Versus Watchful-Waiting Renal Replacement Therapy in Cancer-Associated Severe AKI",
            ha="center", va="center", fontsize=14.4, fontweight="bold", color="white", zorder=3)
    bg.text(50.0, 90.0, "Transatlantic Multi-Database Target Trial Emulation   |   4 ICU Databases (MIMIC-IV, eICU-CRD, NWICU, SICdb)   |   161 US & European Hospitals",
            ha="center", va="center", fontsize=9.6, color=ICM_LMAUVE, zorder=3)

    for (x, w, title) in [
        (1.2, 29.4, "1. COHORT & CAUSAL DESIGN"),
        (32.0, 33.4, "2. SURVIVAL, MAKE30 & RRT AVOIDANCE"),
        (66.8, 32.0, "3. SUBGROUP HTE & INITIAL MODALITY"),
    ]:
        rbox(x, 13.8, w, 71.2, fc=ICM_BOXBG, ec=ICM_DMAUVE, lw=1.1, rad=1.1)
        rbox(x + 0.8, 79.4, w - 1.6, 4.7, fc=ICM_LMAUVE, ec=ICM_DMAUVE, lw=0.8, rad=0.7, z=3)
        bg.text(x + w / 2, 81.75, title, ha="center", va="center", fontsize=10.0, fontweight="bold", color=ICM_NAVY, zorder=4)

    # Panel 1
    rbox(2.7, 66.2, 26.4, 10.8, fc="white", ec=ICM_DMAUVE, lw=1.0, rad=0.8, z=3)
    bg.text(15.9, 74.3, "40,630 Oncology ICU Adults Screened", ha="center", va="center", fontsize=9.4, fontweight="bold", color=ICM_NAVY, zorder=4)
    bg.text(15.9, 71.3, "(52,134 ICU stays across 161 hospitals)", ha="center", va="center", fontsize=8.1, color=ICM_SLATE, zorder=4)
    bg.text(15.9, 68.2, "MIMIC-IV: 10,250 | eICU: 25,065 | NWICU: 2,029 | SICdb: 3,286", ha="center", va="center", fontsize=6.7, color=ICM_SLATE, zorder=4)
    bg.annotate("", xy=(15.9, 62.1), xytext=(15.9, 65.9), arrowprops=dict(arrowstyle="-|>", color=ICM_NAVY, lw=1.4), zorder=4)

    rbox(2.7, 50.0, 26.4, 11.8, fc=ICM_LMAUVE, ec=ICM_BLUE, lw=1.1, rad=0.8, z=3)
    bg.text(15.9, 59.5, r"N = 3,683 Target Trial Eligible ($\mathrm{T_0}$)", ha="center", va="center", fontsize=9.6, fontweight="bold", color=ICM_NAVY, zorder=4)
    bg.text(15.9, 56.8, "MIMIC-IV: 1,520 | eICU: 1,697 | NWICU: 183 | SICdb: 283", ha="center", va="center", fontsize=6.9, fontweight="bold", color=ICM_SLATE, zorder=4)
    bg.text(15.9, 54.2, "KDIGO Stage 3 AKI (2021 CKD-EPI + strict UO)", ha="center", va="center", fontsize=7.6, color="#1e293b", zorder=4)
    bg.text(15.9, 51.6, r"Excl. ESKD, prior RRT, $\mathrm{K^+}$ > 6.0, pH < 7.15, $\mathrm{HCO_3^-}$ < 12", ha="center", va="center", fontsize=7.2, color=ICM_SLATE, zorder=4)

    bg.annotate("", xy=(9.0, 45.6), xytext=(13.0, 49.7), arrowprops=dict(arrowstyle="-|>", color=ICM_CRIMSON, lw=1.3), zorder=4)
    bg.annotate("", xy=(22.8, 45.6), xytext=(18.8, 49.7), arrowprops=dict(arrowstyle="-|>", color=ICM_BLUE, lw=1.3), zorder=4)

    rbox(2.7, 34.4, 12.6, 10.8, fc=ICM_PALE_RED, ec=ICM_CRIMSON, lw=1.0, rad=0.8, z=3)
    bg.text(9.0, 42.6, "Early RRT", ha="center", va="center", fontsize=9.1, fontweight="bold", color=ICM_CRIMSON, zorder=4)
    bg.text(9.0, 39.2, "≤24 h (primary)\n≤48 h (co-primary)", ha="center", va="center", fontsize=7.7, color="#1e293b", linespacing=1.35, zorder=4)

    rbox(16.5, 34.4, 12.6, 10.8, fc=ICM_LMAUVE, ec=ICM_BLUE, lw=1.0, rad=0.8, z=3)
    bg.text(22.8, 42.6, "Watchful Waiting", ha="center", va="center", fontsize=8.9, fontweight="bold", color=ICM_NAVY, zorder=4)
    bg.text(22.8, 39.2, "Defer RRT unless\nemergent indication", ha="center", va="center", fontsize=7.7, color="#1e293b", linespacing=1.35, zorder=4)

    rbox(2.7, 15.8, 26.4, 16.4, fc="white", ec=ICM_NAVY, lw=1.1, rad=0.8, z=3)
    bg.text(15.9, 29.8, "Tilted CCW-Overlap Weighting (ATO)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=ICM_NAVY, zorder=4)
    bg.text(15.9, 22.3,
            r"• Cloned at $\mathrm{T_0}$ (zero immortal time bias)" + "\n"
            "• 22 baseline + 8 lagged 6 h IPCW covariates\n"
            "• Max SMD: 0.716 → 0.033  |  ESS > 95%\n"
            "• Verified: Full-Code (n = 2,820), Active\n"
            "  Cancer (n = 1,160) & Non-WLST (n = 1,028)",
            ha="center", va="center", fontsize=7.6, color="#1e293b", linespacing=1.42, zorder=4)

    # Panel 2
    ax_p2 = fig.add_axes([0.365, 0.365, 0.275, 0.385], facecolor="none")
    labels_p2 = ["28d Mort\n(24 h)", "28d Mort\n(48 h)", "90d Mort\n(Reg, 24 h)", "MAKE30\n(24 h)", "MAKE30\n(48 h)"]
    v_early = [p24["risk28_early"]*100, p48["risk28_early"]*100, p90["risk90_early"]*100, p24["make30_early"]*100, p48["make30_early"]*100]
    v_ww = [p24["risk28_cons"]*100, p48["risk28_cons"]*100, p90["risk90_cons"]*100, p24["make30_cons"]*100, p48["make30_cons"]*100]
    diffs_p2 = [
        f"{p24['rd28']*100:+.1f}%\n(P = {p24['rd28_p']:.2f})",
        f"{p48['rd28']*100:+.1f}%\n(P = {p48['rd28_p']:.2f})",
        f"{p90['rd90']*100:+.1f}%\n(P = {p90['rd90_p']:.2f})",
        f"{p24['make30_rd']*100:+.1f}%\n(P < 0.001)",
        f"{p48['make30_rd']*100:+.1f}%\n(P < 0.001)",
    ]
    x2 = np.arange(len(labels_p2))
    bw = 0.35
    ax_p2.bar(x2 - bw / 2, v_early, bw, color=ICM_CRIMSON, edgecolor=ICM_NAVY, lw=0.6, label="Early RRT")
    ax_p2.bar(x2 + bw / 2, v_ww, bw, color=ICM_BLUE, edgecolor=ICM_NAVY, lw=0.6, hatch="...", label="Watchful waiting")
    ax_p2.axvline(2.5, color=ICM_MUTED, ls="--", lw=0.9)
    for i in range(len(labels_p2)):
        ax_p2.text(x2[i] - bw / 2, v_early[i] + 1.4, f"{v_early[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=ICM_CRIMSON)
        ax_p2.text(x2[i] + bw / 2, v_ww[i] + 1.4, f"{v_ww[i]:.1f}", ha="center", va="bottom", fontsize=7.0, color=ICM_NAVY)
        top_y = max(v_early[i], v_ww[i]) + 8.5
        ax_p2.text(x2[i], top_y, diffs_p2[i], ha="center", va="bottom", fontsize=6.9,
                   fontweight="bold" if i >= 3 else "normal", color=ICM_CRIMSON if i >= 3 else ICM_SLATE)
    ax_p2.set_ylim(0, 108)
    ax_p2.set_xticks(x2)
    ax_p2.set_xticklabels(labels_p2, fontsize=7.6)
    ax_p2.set_ylabel("Overlap-weighted risk (%)", fontsize=8.2)
    ax_p2.set_title("Pooled IPD Outcomes (N = 3,683; 90d Registry n = 1,986)", fontsize=8.3, fontweight="bold", color=ICM_NAVY, pad=6)
    ax_p2.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.6)
    ax_p2.spines["top"].set_visible(False)
    ax_p2.spines["right"].set_visible(False)
    ax_p2.grid(axis="y", ls=":", color=ICM_GRID)

    rbox(33.4, 15.8, 30.6, 15.6, fc=ICM_LMAUVE, ec=ICM_NAVY, lw=1.2, rad=0.9, z=3)
    bg.text(48.7, 27.9, "83.0% – 87.6% Avoided RRT", ha="center", va="center", fontsize=12.6, fontweight="bold", color=ICM_NAVY, zorder=4)
    bg.text(48.7, 23.6, "of watchful-waiting grace-period survivors remained RRT-free at Day 28", ha="center", va="center", fontsize=7.7, color="#1e293b", zorder=4)
    bg.text(48.7, 18.8, rf"2-Stage RE Meta: 24 h RD {m24['pooled_re']*100:+.1f}% (P = 0.23, $I^2$ = {m24['I2_pct']:.1f}%) | MAKE30 E-value: 1.63–1.69",
            ha="center", va="center", fontsize=6.8, color=ICM_SLATE, zorder=4)

    # Panel 3
    ax_p3 = fig.add_axes([0.785, 0.455, 0.132, 0.295], facecolor="none")
    hte_rows = [
        (r"Vasopressor shock" + "\n" + r"(48 h, n = 1,078)$\mathrm{^a}$", s48["Vasopressor-dependent shock"], ICM_CRIMSON, "D", True),
        (r"Lab SP1: renal-predom" + "\n" + r"(24 h, n = 2,583)$\mathrm{^b}$", sp24["SP1_Renal_Metabolic"], ICM_CRIMSON, "D", True),
        (r"Lab SP2: hepato-inflam" + "\n" + r"(24 h, n = 1,100)$\mathrm{^b}$", sp24["SP2_Hepato_Inflammatory_MultiOrgan"], ICM_BLUE, "o", False),
        ("Hematologic cancer\n(24 h, n = 719)", s24["Hematologic malignancy"], ICM_NAVY, "s", False),
    ]
    ax_p3.axvline(0, color=ICM_MUTED, ls="--", lw=0.95)
    for idx, (lbl, r, col, mk, is_b) in enumerate(hte_rows):
        rd, lo, hi = r["rd28"] * 100, r["rd28_ci_lo"] * 100, r["rd28_ci_hi"] * 100
        ax_p3.errorbar(rd, idx, xerr=[[rd - lo], [hi - rd]], fmt=mk, color=col, markersize=4.8, elinewidth=1.4, capsize=2.6)
        ax_p3.text(1.05, idx, f"{rd:+.1f}%", transform=ax_p3.get_yaxis_transform(),
                   va="center", ha="left", fontsize=7.8, fontweight="bold" if is_b else "normal", color=col, clip_on=False)
    ax_p3.set_yticks(np.arange(len(hte_rows)))
    ax_p3.set_yticklabels([x[0] for x in hte_rows], fontsize=7.4)
    ax_p3.set_ylim(len(hte_rows) - 0.5, -0.5)
    ax_p3.set_xlim(-18, 25)
    ax_p3.set_xlabel("28d mortality RD (%)", fontsize=7.5)
    ax_p3.set_title("Subgroup & Subphenotype HTE", fontsize=8.3, fontweight="bold", color=ICM_NAVY, pad=6)
    ax_p3.spines["top"].set_visible(False)
    ax_p3.spines["right"].set_visible(False)
    ax_p3.grid(axis="x", ls=":", color=ICM_GRID)

    bg.text(82.8, 37.8,
            r"$\mathrm{^a}$Shock 48 h P = 0.020 (P-int = 0.055)  |  $\mathrm{^b}$SP1 24 h P = 0.037 (P-int = 0.054)" + "\n"
            "Metastatic vs. non-metastatic solid tumor: no interaction (P-int = 0.74)",
            ha="center", va="center", fontsize=7.1, style="italic", color=ICM_SLATE, linespacing=1.38, zorder=4)

    rbox(67.9, 15.8, 29.8, 18.8, fc="white", ec=ICM_BLUE, lw=1.1, rad=0.9, z=3)
    bg.text(82.8, 32.1, "Initial RRT Modality: CRRT vs. IHD (n = 343)", ha="center", va="center", fontsize=8.9, fontweight="bold", color=ICM_NAVY, zorder=4)
    bg.text(82.8, 29.3, "214 CRRT vs. 129 IHD (US cohorts; Max SMD 0.817 → 0.018)", ha="center", va="center", fontsize=7.3, color=ICM_SLATE, zorder=4)
    tiles = [
        ("28d Mortality", f"{mod['death28_crrt']*100:.1f}% vs. {mod['death28_ihd']*100:.1f}%", f"RD {mod['rd28']*100:+.1f}% (P = {mod['rd28_p']:.2f})", ICM_BOXBG),
        (r"Hosp Mortality$\mathrm{^c}$", f"{mod['hosp_crrt']*100:.1f}% vs. {mod['hosp_ihd']*100:.1f}%", f"RD {mod['hosp_rd']*100:+.1f}% (P = {mod['hosp_rd_p']:.2f})", ICM_BOXBG),
        ("MAKE30", f"{mod['make30_crrt']*100:.1f}% vs. {mod['make30_ihd']*100:.1f}%", f"RD {mod['make30_rd']*100:+.1f}% (P = {mod['make30_rd_p']:.2f})", ICM_LMAUVE),
    ]
    for idx, (t_hdr, t_val, t_sub, t_fc) in enumerate(tiles):
        tx = 68.8 + idx * 9.55
        rbox(tx, 18.6, 8.9, 8.9, fc=t_fc, ec=ICM_DMAUVE, lw=0.8, rad=0.6, z=4)
        bg.text(tx + 4.45, 25.8, t_hdr, ha="center", va="center", fontsize=7.2, fontweight="bold", color=ICM_NAVY, zorder=5)
        bg.text(tx + 4.45, 22.9, t_val, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1e293b", zorder=5)
        bg.text(tx + 4.45, 20.1, t_sub, ha="center", va="center", fontsize=6.6, color=ICM_SLATE, zorder=5)
    bg.text(82.8, 16.9, r"$\mathrm{^c}$In-hospital mortality restricted to MIMIC-IV + eICU-CRD (n = 307)", ha="center", va="center", fontsize=6.7, style="italic", color=ICM_SLATE, zorder=4)

    rbox(1.2, 2.0, 97.6, 9.8, fc=ICM_NAVY, ec=ICM_NAVY, lw=0, rad=1.1)
    bg.text(50.0, 8.4, "CLINICAL CONCLUSION: Findings support watchful waiting as the default initial strategy in non-urgent cancer Stage 3 AKI.",
            ha="center", va="center", fontsize=10.8, fontweight="bold", color="white", zorder=3)
    bg.text(50.0, 4.4, "Deferring RRT spared >80% of watchful-waiting survivors from dialysis without a survival penalty and avoided excess MAKE30; CRRT and IHD gave similar survival.",
            ha="center", va="center", fontsize=8.6, color=ICM_LMAUVE, zorder=3)

    save_icm_outputs(fig, ICM_DIR, "Graphical_Abstract", dpi=300)


def main():
    with open(config.OUTPUT_DIR / "transatlantic_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    build_fig1_survival_and_meta(res)
    build_fig2_hte_and_kidney(res)
    build_fig3_sensitivity(res)
    build_esm_fig1_strobe_flow()
    build_esm_fig2_love_plot()
    build_graphical_abstract_icm(res)
    print("ALL ICM-COMPLIANT EPS & 600-DPI TIFF ARTWORK GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
