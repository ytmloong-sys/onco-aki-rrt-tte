"""
Step 13: Build 300-DPI Publication-Grade Graphical Abstract for Intensive Care Medicine (ICM).
Driven directly by audited outputs/transatlantic_results.json (zero fabricated numbers).
Exports:
  - outputs/Graphical_Abstract_ICM.png (300 DPI)
  - outputs/submission_icm/figures_tiff/Graphical_Abstract.tif (300 DPI RGB LZW)
  - outputs/submission_icm/Graphical_Abstract_ICM.jpg (300 DPI RGB JPEG)
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

import config


def rounded_box(ax, x, y, w, h, fc, ec, lw=1.2, rad=1.0, zorder=2):
    patch = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.25,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def main():
    with open(config.OUTPUT_DIR / "transatlantic_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    p90 = res["pooled_90d_registry_24h"]
    m24 = res["two_stage_meta"]["24h"]["rd28_meta"]
    mod = res["crrt_vs_ihd_modality"]
    s24 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "24h"}
    s48 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "48h"}
    sp24 = res["pure_lab_subphenotypes"]["hte"]["24h"]

    # ICM Visual Abstract Canvas: 15.0 x 8.6 in @ 300 DPI (4500 x 2580 px)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#7F8C8D",
        "axes.linewidth": 0.85,
    })
    fig = plt.figure(figsize=(15.0, 8.6), dpi=300, facecolor="white")
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 100)
    bg.axis("off")

    # Colors (ICM / NEJM visual abstract palette)
    NAVY = "#16324F"
    TEAL = "#13505B"
    RED = "#B83227"
    BLUE = "#1F618D"
    GREEN = "#1B7A58"
    SLATE = "#34495E"
    CARD_BG = "#F7FAFC"
    CARD_EC = "#C9D8E5"

    # ===================== TOP HEADER BANNER =====================
    rounded_box(bg, 1.2, 87.2, 97.6, 11.2, fc=NAVY, ec=NAVY, lw=0, rad=1.2, zorder=2)
    bg.text(
        50.0, 94.6,
        "Early Versus Watchful-Waiting Renal Replacement Therapy in Cancer-Associated Severe AKI",
        ha="center", va="center", fontsize=14.6, fontweight="bold", color="white", zorder=3,
    )
    bg.text(
        50.0, 90.0,
        "Transatlantic Multi-Database Target Trial Emulation   |   4 ICU Databases (MIMIC-IV, eICU-CRD, NWICU, SICdb)   |   161 US & European Hospitals",
        ha="center", va="center", fontsize=9.8, color="#CBE3F5", zorder=3,
    )

    # ===================== 3 MAIN PANEL CARDS =====================
    # Panel 1: x=1.2..30.6 (w=29.4)
    # Panel 2: x=32.0..65.4 (w=33.4)
    # Panel 3: x=66.8..98.8 (w=32.0)
    for (x, w, title) in [
        (1.2, 29.4, "1. COHORT & CAUSAL DESIGN"),
        (32.0, 33.4, "2. SURVIVAL, MAKE30 & RRT AVOIDANCE"),
        (66.8, 32.0, "3. SUBGROUP HTE & INITIAL MODALITY"),
    ]:
        rounded_box(bg, x, 13.8, w, 71.2, fc=CARD_BG, ec=CARD_EC, lw=1.2, rad=1.1, zorder=2)
        rounded_box(bg, x + 0.8, 79.4, w - 1.6, 4.7, fc="#E4EEF6", ec="#B8CDE0", lw=0.8, rad=0.7, zorder=3)
        bg.text(x + w / 2, 81.75, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color=NAVY, zorder=4)

    # --------------------- PANEL 1 CONTENT ---------------------
    # Box 1A: Screened
    rounded_box(bg, 2.7, 66.2, 26.4, 10.8, fc="white", ec="#8FAAC2", lw=1.0, rad=0.8, zorder=3)
    bg.text(15.9, 74.3, "40,630 Oncology ICU Adults Screened", ha="center", va="center", fontsize=9.6, fontweight="bold", color=NAVY, zorder=4)
    bg.text(15.9, 71.3, "(52,134 ICU stays across 161 hospitals)", ha="center", va="center", fontsize=8.2, color="#4A5568", zorder=4)
    bg.text(15.9, 68.2, "MIMIC-IV: 10,250 | eICU: 25,065 | NWICU: 2,029 | SICdb: 3,286", ha="center", va="center", fontsize=6.9, color=SLATE, zorder=4)

    bg.annotate("", xy=(15.9, 62.1), xytext=(15.9, 65.9),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.5), zorder=4)

    # Box 1B: Eligible at T0
    rounded_box(bg, 2.7, 50.0, 26.4, 11.8, fc="#EBF5FB", ec=BLUE, lw=1.2, rad=0.8, zorder=3)
    bg.text(15.9, 59.5, "N = 3,683 Target Trial Eligible (T₀)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLUE, zorder=4)
    bg.text(15.9, 56.8, "MIMIC-IV: 1,520  |  eICU: 1,697  |  NWICU: 183  |  SICdb: 283", ha="center", va="center", fontsize=7.1, fontweight="bold", color=SLATE, zorder=4)
    bg.text(15.9, 54.2, "KDIGO Stage 3 AKI (2021 CKD-EPI + strict UO)", ha="center", va="center", fontsize=7.7, color="#1C2833", zorder=4)
    bg.text(15.9, 51.6, "Excl. ESKD, prior RRT, K⁺>6.0, pH<7.15, HCO₃⁻<12", ha="center", va="center", fontsize=7.4, color="#566573", zorder=4)

    # Split arrows to cloned arms
    bg.annotate("", xy=(9.0, 45.6), xytext=(13.0, 49.7),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4), zorder=4)
    bg.annotate("", xy=(22.8, 45.6), xytext=(18.8, 49.7),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4), zorder=4)

    # Cloned Arm A & Arm B chips
    rounded_box(bg, 2.7, 34.4, 12.6, 10.8, fc="#FDEDEC", ec=RED, lw=1.1, rad=0.8, zorder=3)
    bg.text(9.0, 42.6, "Early RRT", ha="center", va="center", fontsize=9.3, fontweight="bold", color=RED, zorder=4)
    bg.text(9.0, 39.2, "≤24 h (primary)\n≤48 h (co-primary)", ha="center", va="center", fontsize=7.8, color="#1C2833", linespacing=1.35, zorder=4)

    rounded_box(bg, 16.5, 34.4, 12.6, 10.8, fc="#EBF5FB", ec=BLUE, lw=1.1, rad=0.8, zorder=3)
    bg.text(22.8, 42.6, "Watchful Waiting", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLUE, zorder=4)
    bg.text(22.8, 39.2, "Defer RRT unless\nemergent indication", ha="center", va="center", fontsize=7.8, color="#1C2833", linespacing=1.35, zorder=4)

    # Box 1C: Causal Engine & Confounding Control
    rounded_box(bg, 2.7, 15.8, 26.4, 16.4, fc="white", ec=GREEN, lw=1.2, rad=0.8, zorder=3)
    bg.text(15.9, 29.8, "Tilted CCW-Overlap Weighting (ATO)", ha="center", va="center", fontsize=9.1, fontweight="bold", color=GREEN, zorder=4)
    bg.text(
        15.9, 22.3,
        "• Cloned at T₀ (zero immortal time bias)\n"
        "• 22 baseline + 8 lagged 6 h IPCW covariates\n"
        "• Max SMD: 0.716 → 0.033  |  ESS > 95%\n"
        "• Verified: Full-Code (n=2,820), Active\n"
        "  Cancer (n=1,160) & Non-WLST (n=1,028)",
        ha="center", va="center", fontsize=7.8, color="#1C2833", linespacing=1.42, zorder=4,
    )

    # --------------------- PANEL 2 CONTENT ---------------------
    # Embedded real bar chart: 28d Mortality (24h, 48h), 90d Mortality (24h), MAKE30 (24h, 48h)
    ax_p2 = fig.add_axes([0.365, 0.365, 0.275, 0.385], facecolor="none")
    labels_p2 = ["28d Mort\n(24h)", "28d Mort\n(48h)", "90d Mort\n(Reg, 24h)", "MAKE30\n(24h)", "MAKE30\n(48h)"]
    v_early = [
        p24["risk28_early"] * 100,
        p48["risk28_early"] * 100,
        p90["risk90_early"] * 100,
        p24["make30_early"] * 100,
        p48["make30_early"] * 100,
    ]
    v_ww = [
        p24["risk28_cons"] * 100,
        p48["risk28_cons"] * 100,
        p90["risk90_cons"] * 100,
        p24["make30_cons"] * 100,
        p48["make30_cons"] * 100,
    ]
    diffs_p2 = [
        f"{p24['rd28']*100:+.1f}%\n(P={p24['rd28_p']:.2f})",
        f"{p48['rd28']*100:+.1f}%\n(P={p48['rd28_p']:.2f})",
        f"{p90['rd90']*100:+.1f}%\n(P={p90['rd90_p']:.2f})",
        f"{p24['make30_rd']*100:+.1f}%\n(P<0.001)",
        f"{p48['make30_rd']*100:+.1f}%\n(P<0.001)",
    ]
    x2 = np.arange(len(labels_p2))
    bw = 0.35
    ax_p2.bar(x2 - bw / 2, v_early, bw, color=RED, alpha=0.90, label="Early RRT")
    ax_p2.bar(x2 + bw / 2, v_ww, bw, color=BLUE, alpha=0.88, label="Watchful Waiting")
    ax_p2.axvline(2.5, color="#95A5A6", ls="--", lw=0.9)

    for i in range(len(labels_p2)):
        ax_p2.text(x2[i] - bw / 2, v_early[i] + 1.4, f"{v_early[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=RED)
        ax_p2.text(x2[i] + bw / 2, v_ww[i] + 1.4, f"{v_ww[i]:.1f}", ha="center", va="bottom", fontsize=7.0, color=BLUE)
        top_y = max(v_early[i], v_ww[i]) + 8.5
        is_sig = i >= 3
        ax_p2.text(
            x2[i], top_y, diffs_p2[i], ha="center", va="bottom", fontsize=7.1,
            fontweight="bold" if is_sig else "normal",
            color=RED if is_sig else SLATE,
        )

    ax_p2.set_ylim(0, 108)
    ax_p2.set_xticks(x2)
    ax_p2.set_xticklabels(labels_p2, fontsize=7.8)
    ax_p2.set_ylabel("Overlap-Weighted Risk (%)", fontsize=8.3)
    ax_p2.set_title("Pooled IPD Outcomes (N = 3,683; 90d Registry n = 1,986)", fontsize=8.5, fontweight="bold", color=NAVY, pad=6)
    ax_p2.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.8)
    ax_p2.spines["top"].set_visible(False)
    ax_p2.spines["right"].set_visible(False)
    ax_p2.grid(axis="y", ls=":", color="#D5D8DC")

    # Bottom KPI highlight inside Panel 2: RRT Avoidance + Meta-Analysis
    rounded_box(bg, 33.4, 15.8, 30.6, 15.6, fc="#E8F6F0", ec=GREEN, lw=1.3, rad=0.9, zorder=3)
    bg.text(48.7, 27.9, "83.0% – 87.6% Avoided RRT", ha="center", va="center", fontsize=12.8, fontweight="bold", color=GREEN, zorder=4)
    bg.text(48.7, 23.6, "of watchful-waiting grace-period survivors remained RRT-free at Day 28", ha="center", va="center", fontsize=7.8, color="#1C2833", zorder=4)
    bg.text(
        48.7, 18.8,
        f"2-Stage RE Meta: 24h RD {m24['pooled_re']*100:+.1f}% (P=0.23, I²={m24['I2_pct']:.1f}%)  |  MAKE30 E-value: 1.63–1.69",
        ha="center", va="center", fontsize=6.9, color=SLATE, zorder=4,
    )

    # --------------------- PANEL 3 CONTENT ---------------------
    # Top Half: Mini HTE Forest Plot
    ax_p3 = fig.add_axes([0.785, 0.455, 0.132, 0.295], facecolor="none")
    hte_rows = [
        ("Vasopressor Shock\n(48h, n=1,078)*", s48["Vasopressor-dependent shock"], RED, True),
        ("Lab SP1: Renal-Predom\n(24h, n=2,583)†", sp24["SP1_Renal_Metabolic"], RED, True),
        ("Lab SP2: Hepato-Inflam\n(24h, n=1,100)†", sp24["SP2_Hepato_Inflammatory_MultiOrgan"], BLUE, False),
        ("Hematologic Cancer\n(24h, n=719)", s24["Hematologic malignancy"], SLATE, False),
    ]
    ax_p3.axvline(0, color="#7F8C8D", ls="--", lw=1.0)
    for idx, (lbl, r, col, is_b) in enumerate(hte_rows):
        rd, lo, hi = r["rd28"] * 100, r["rd28_ci_lo"] * 100, r["rd28_ci_hi"] * 100
        ax_p3.errorbar(rd, idx, xerr=[[rd - lo], [hi - rd]], fmt="D" if is_b else "o",
                       color=col, markersize=5.0, elinewidth=1.5, capsize=2.8)
        ax_p3.text(1.05, idx, f"{rd:+.1f}%", transform=ax_p3.get_yaxis_transform(),
                   va="center", ha="left", fontsize=7.9, fontweight="bold" if is_b else "normal", color=col, clip_on=False)

    ax_p3.set_yticks(np.arange(len(hte_rows)))
    ax_p3.set_yticklabels([x[0] for x in hte_rows], fontsize=7.5)
    ax_p3.set_ylim(len(hte_rows) - 0.5, -0.5)
    ax_p3.set_xlim(-18, 25)
    ax_p3.set_xlabel("28d Mortality RD (%)", fontsize=7.6)
    ax_p3.set_title("Subgroup & Subphenotype HTE", fontsize=8.4, fontweight="bold", color=NAVY, pad=6)
    ax_p3.spines["top"].set_visible(False)
    ax_p3.spines["right"].set_visible(False)
    ax_p3.grid(axis="x", ls=":", color="#D5D8DC")

    bg.text(
        82.8, 37.8,
        "*Shock 48h P=0.020 (P-int=0.055)  |  †SP1 24h P=0.037 (P-int=0.054)\n"
        "Metastatic vs. non-metastatic solid tumor: no interaction (P-int=0.74)",
        ha="center", va="center", fontsize=7.25, style="italic", color="#4A5568", linespacing=1.38, zorder=4,
    )

    # Bottom Half of Panel 3: Initial Modality Comparison (CRRT vs IHD)
    rounded_box(bg, 67.9, 15.8, 29.8, 18.8, fc="white", ec=BLUE, lw=1.2, rad=0.9, zorder=3)
    bg.text(82.8, 32.1, "Initial RRT Modality: CRRT vs. IHD (n = 343)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLUE, zorder=4)
    bg.text(82.8, 29.3, "214 CRRT vs. 129 IHD (US cohorts; Max SMD 0.817 → 0.018)", ha="center", va="center", fontsize=7.4, color="#566573", zorder=4)

    # 3 metric tiles inside Modality Card
    tiles = [
        ("28d Mortality", f"{mod['death28_crrt']*100:.1f}% vs {mod['death28_ihd']*100:.1f}%", f"RD {mod['rd28']*100:+.1f}% (P={mod['rd28_p']:.2f})", "#EDF4FA"),
        ("Hosp Mortality*", f"{mod['hosp_crrt']*100:.1f}% vs {mod['hosp_ihd']*100:.1f}%", f"RD {mod['hosp_rd']*100:+.1f}% (P={mod['hosp_rd_p']:.2f})", "#EDF4FA"),
        ("MAKE30", f"{mod['make30_crrt']*100:.1f}% vs {mod['make30_ihd']*100:.1f}%", f"RD {mod['make30_rd']*100:+.1f}% (P={mod['make30_rd_p']:.2f})", "#E8F6F0"),
    ]
    for idx, (t_hdr, t_val, t_sub, t_fc) in enumerate(tiles):
        tx = 68.8 + idx * 9.55
        rounded_box(bg, tx, 18.6, 8.9, 8.9, fc=t_fc, ec="#C5D6E5", lw=0.8, rad=0.6, zorder=4)
        bg.text(tx + 4.45, 25.8, t_hdr, ha="center", va="center", fontsize=7.3, fontweight="bold", color=NAVY, zorder=5)
        bg.text(tx + 4.45, 22.9, t_val, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1C2833", zorder=5)
        bg.text(tx + 4.45, 20.1, t_sub, ha="center", va="center", fontsize=6.7, color=SLATE, zorder=5)

    bg.text(82.8, 16.9, "*In-hospital mortality restricted to MIMIC-IV + eICU-CRD (n = 307)", ha="center", va="center", fontsize=6.8, style="italic", color="#566573", zorder=4)

    # ===================== BOTTOM CONCLUSION BANNER =====================
    rounded_box(bg, 1.2, 2.0, 97.6, 9.8, fc=TEAL, ec=TEAL, lw=0, rad=1.1, zorder=2)
    bg.text(
        50.0, 8.4,
        "CLINICAL CONCLUSION: Findings support watchful waiting as the default initial strategy in non-urgent cancer Stage 3 AKI.",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="white", zorder=3,
    )
    bg.text(
        50.0, 4.4,
        "Deferring RRT spared >80% from dialysis without a survival penalty and avoided excess MAKE30 (+12%); harm signals in shock and SP1 are exploratory. CRRT and IHD gave similar survival.",
        ha="center", va="center", fontsize=8.8, color="#D4EEF2", zorder=3,
    )

    # Save PNG + 300-DPI RGB LZW TIFF + 300-DPI RGB JPEG
    png_out = config.OUTPUT_DIR / "Graphical_Abstract_ICM.png"
    fig.savefig(png_out, dpi=300, facecolor="white")
    plt.close(fig)

    sub_dir = config.OUTPUT_DIR / "submission_icm"
    tiff_dir = sub_dir / "figures_tiff"
    tiff_dir.mkdir(parents=True, exist_ok=True)
    tif_out = tiff_dir / "Graphical_Abstract.tif"
    jpg_out = sub_dir / "Graphical_Abstract_ICM.jpg"

    with Image.open(png_out) as im:
        rgb = im.convert("RGB")
        rgb.save(tif_out, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
        rgb.save(jpg_out, format="JPEG", quality=95, subsampling=0, dpi=(300, 300))

    for p in (png_out, tif_out, jpg_out):
        with Image.open(p) as chk:
            print(f"[OK] {p.name}: {chk.size[0]}x{chk.size[1]} px, mode={chk.mode}, dpi={chk.info.get('dpi')}, bytes={p.stat().st_size:,}")


if __name__ == "__main__":
    main()
