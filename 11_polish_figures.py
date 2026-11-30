"""Fast 3-second redraw of Figures 2, 4, and AKI_CRRT_2027_Figure1 with pixel-perfect spacing."""
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import config


def redraw_all():
    with open(config.OUTPUT_DIR / "transatlantic_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    # ---- FIGURE 2 (Clean spacing between Panel A & Panel B, clean title & bottom arrows) ----
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.linewidth": 0.9})
    fig = plt.figure(figsize=(14.2, 5.6), dpi=300, facecolor="white")
    ax1 = fig.add_axes([0.06, 0.16, 0.34, 0.72])
    ax2 = fig.add_axes([0.55, 0.16, 0.29, 0.72])

    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    days = np.arange(0, 29)
    ax1.plot(days, 100 * (1 - np.array(p24["surv_early"][:29])), color="#C0392B", lw=2.4, label="Early RRT (<=24h)")
    ax1.plot(days, 100 * (1 - np.array(p24["surv_cons"][:29])), color="#1F618D", lw=2.4, label="Watchful-Waiting (24h)")
    ax1.plot(days, 100 * (1 - np.array(p48["surv_early"][:29])), color="#E67E22", lw=1.7, ls="--", label="Early RRT (<=48h)")
    ax1.plot(days, 100 * (1 - np.array(p48["surv_cons"][:29])), color="#2E86C1", lw=1.7, ls="--", label="Watchful-Waiting (48h)")

    ann = (
        "Pooled IPD (N = 3,683; 161 hospitals)\n"
        "24h: 54.7% vs 50.2% | RD +4.5% (P=0.23)\n"
        "     HR 1.14 (0.92-1.39) | Max SMD 0.033\n"
        "48h: 52.5% vs 49.3% | RD +3.3% (P=0.23)\n"
        "     HR 1.10 (0.94-1.27) | Max SMD 0.029\n"
        "Watchful-Waiting: 83.0%-87.6% RRT-free"
    )
    ax1.text(0.97, 0.05, ann, transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.9,
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8F9F9", edgecolor="#BDC3C7", lw=0.8), linespacing=1.32)
    ax1.set_xlim(0, 28)
    ax1.set_ylim(0, 75)
    ax1.set_xticks([0, 7, 14, 21, 28])
    ax1.set_xlabel("Days from KDIGO Stage 3 AKI Onset (Time Zero)", labelpad=6)
    ax1.set_ylabel("Overlap-Weighted Cumulative Mortality (%)")
    ax1.set_title("A. Pooled Transatlantic Cumulative Mortality", loc="left", fontweight="bold", fontsize=11, pad=12)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls=":", color="#D5D8DC")

    per24 = res["per_database"]["24h"]
    m24 = res["two_stage_meta"]["24h"]["rd28_meta"]
    items = [
        ("MIMIC-IV v3.1 (US, Boston)", per24["MIMIC-IV"]["n_eligible"], per24["MIMIC-IV"]["rd28"], per24["MIMIC-IV"]["rd28_ci_lo"], per24["MIMIC-IV"]["rd28_ci_hi"], "#2C3E50", False),
        ("eICU-CRD 2.0 (US, 158 hosp)", per24["eICU-CRD"]["n_eligible"], per24["eICU-CRD"]["rd28"], per24["eICU-CRD"]["rd28_ci_lo"], per24["eICU-CRD"]["rd28_ci_hi"], "#2C3E50", False),
        ("NWICU 0.1.0 (US, Chicago)", per24["NWICU"]["n_eligible"], per24["NWICU"]["rd28"], per24["NWICU"]["rd28_ci_lo"], per24["NWICU"]["rd28_ci_hi"], "#2C3E50", False),
        ("SICdb 1.0.8 (Austria, Europe)", per24["SICdb"]["n_eligible"], per24["SICdb"]["rd28"], per24["SICdb"]["rd28_ci_lo"], per24["SICdb"]["rd28_ci_hi"], "#B7950B", False),
        ("Two-Stage RE Meta (24h)", 3683, m24["pooled_re"], m24["ci_lo_re"], m24["ci_hi_re"], "#8E44AD", True),
        ("Pooled IPD CCW-OW (24h)", 3683, p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], "#C0392B", True),
        ("Pooled IPD CCW-OW (48h)", 3683, p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], "#1F618D", True),
    ]
    y_pos = np.arange(len(items))
    ax2.axvline(0, color="#7F8C8D", ls="--", lw=1.1)
    ax2.axhline(3.5, color="#BDC3C7", ls="-", lw=0.9)
    for i, (lbl, n_c, rd, lo, hi, col, is_d) in enumerate(items):
        ax2.errorbar(rd * 100, i, xerr=[[rd * 100 - lo * 100], [hi * 100 - rd * 100]],
                     fmt="D" if is_d else "o", color=col, markersize=6.3 if is_d else 5.3, elinewidth=1.7, capsize=3.3)
        ax2.text(1.04, i, f"{rd*100:+.1f}% ({lo*100:+.1f} to {hi*100:+.1f}%)",
                 transform=ax2.get_yaxis_transform(), va="center", ha="left",
                 fontsize=8.3, fontweight="bold" if is_d else "normal", color=col, clip_on=False)

    ax2.text(1.04, -0.78, "28d RD (95% CI)", transform=ax2.get_yaxis_transform(),
             va="center", ha="left", fontsize=8.4, fontweight="bold", color="#2C3E50", clip_on=False)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{it[0]}\n(n={it[1]:,})" if i < 4 else it[0] for i, it in enumerate(items)], fontsize=8.4)
    ax2.set_ylim(len(items) - 0.5, -0.6)
    ax2.set_xlim(-28, 52)
    ax2.set_xlabel("28-Day Mortality Risk Difference, %", labelpad=6)
    fig.text(0.46, 0.92, f"B. Cohort-Specific & Pooled 28-Day Mortality (I² = {m24['I2_pct']:.1f}%, P-het = {m24['p_heterogeneity']:.2f})",
             fontsize=11, fontweight="bold", ha="left")
    ax2.text(0.0, -0.20, "<- Favors Early RRT", transform=ax2.transAxes, fontsize=8.3, color="#1E8449", ha="left")
    ax2.text(1.0, -0.20, "Favors Watchful-Waiting ->", transform=ax2.transAxes, fontsize=8.3, color="#C0392B", ha="right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", ls=":", color="#D5D8DC")

    fig.savefig(config.OUTPUT_DIR / "Figure2_Primary_Survival_and_Meta.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # ---- FIGURE 4 (Lift title cleanly above column header!) ----
    sb = res["sensitivity_battery"]
    alt = res["pooled_alt_estimands"]
    p90 = res["pooled_90d_registry_24h"]
    f4_items = [
        ("Primary: Pooled IPD CCW-OW (24h)", p24["n_eligible"], p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], "#C0392B", True),
        ("Co-Primary: Pooled IPD CCW-OW (48h)", p48["n_eligible"], p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], "#1F618D", True),
        ("Full-Code Only at T0 (MIMIC+eICU, 24h)", sb["FullCode_MIMIC_plus_eICU_24h"]["n_eligible"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28_ci_lo"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28_ci_hi"], "#1E8449", False),
        ("Full-Code Only at T0 (MIMIC+eICU, 48h)", sb["FullCode_MIMIC_plus_eICU_48h"]["n_eligible"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28_ci_lo"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28_ci_hi"], "#1E8449", False),
        ("Strict Active Cancer/Chemo-ICI (Notes, 24h)", sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["n_eligible"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28_ci_lo"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28_ci_hi"], "#1E8449", False),
        ("Excl. Comfort Measures / WLST (Notes, 24h)", sb["MIMIC_Excl_CMO_WLST_24h"]["n_eligible"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28_ci_lo"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28_ci_hi"], "#1E8449", False),
        ("Excl. Obstructive Uropathy (Notes, 24h)", sb["MIMIC_Excl_ObstructiveAKI_24h"]["n_eligible"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28_ci_lo"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28_ci_hi"], "#2C3E50", False),
        ("Measured Baseline SCr Only (24h)", sb["Pooled_MeasuredBaselineSCr_24h"]["n_eligible"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28_ci_lo"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28_ci_hi"], "#2C3E50", False),
        ("CRRT-Only Initiation (Excl. IHD, 24h)", sb["Pooled_CRRT_Only_Excl_IHD_24h"]["n_eligible"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28_ci_lo"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28_ci_hi"], "#2C3E50", False),
        ("Strict Watchful-Waiting (No Rescue, 24h)", sb["Pooled_StrictNoRescue_24h"]["n_eligible"], sb["Pooled_StrictNoRescue_24h"]["rd28"], sb["Pooled_StrictNoRescue_24h"]["rd28_ci_lo"], sb["Pooled_StrictNoRescue_24h"]["rd28_ci_hi"], "#2C3E50", False),
        ("Alternative Estimand: CCW-ATT (24h)", alt["24h_ATT"]["n_eligible"], alt["24h_ATT"]["rd28"], alt["24h_ATT"]["rd28_ci_lo"], alt["24h_ATT"]["rd28_ci_hi"], "#7D3C98", False),
        ("Alternative Estimand: CCW-ATT (48h)", alt["48h_ATT"]["n_eligible"], alt["48h_ATT"]["rd28"], alt["48h_ATT"]["rd28_ci_lo"], alt["48h_ATT"]["rd28_ci_hi"], "#7D3C98", False),
        ("90-Day Mortality (Registry Cohorts, 24h)", p90["n_eligible"], p90["rd90"], p90["rd90_ci_lo"], p90["rd90_ci_hi"], "#7D3C98", False),
        ("Leave-One-Out: Excl. SICdb (US Only, 24h)", sb["Pooled_LODO_Excl_SICdb_24h"]["n_eligible"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28_ci_hi"], "#566573", False),
        ("Leave-One-Out: Excl. eICU-CRD (24h)", sb["Pooled_LODO_Excl_eICU_24h"]["n_eligible"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28_ci_hi"], "#566573", False),
        ("Leave-One-Out: Excl. MIMIC-IV (24h)", sb["Pooled_LODO_Excl_MIMIC_24h"]["n_eligible"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28_ci_hi"], "#566573", False),
    ]
    fig = plt.figure(figsize=(10.8, 7.2), dpi=300, facecolor="white")
    ax = fig.add_axes([0.36, 0.10, 0.41, 0.78])
    y_pos = np.arange(len(f4_items))
    ax.axvline(0, color="#922B21", ls="--", lw=1.1, alpha=0.8)
    for sep in [1.5, 5.5, 9.5, 12.5]:
        ax.axhline(sep, color="#D5D8DC", lw=0.7)
    for i, (lbl, n_c, rd, lo, hi, col, is_d) in enumerate(f4_items):
        ax.errorbar(rd * 100, i, xerr=[[rd * 100 - lo * 100], [hi * 100 - rd * 100]],
                    fmt="D" if is_d else "o", color=col, markersize=6.0 if is_d else 4.8, elinewidth=1.6, capsize=3.0)
        ax.text(1.03, i, f"{rd*100:+.1f}% ({lo*100:+.1f} to {hi*100:+.1f}%)",
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.4,
                fontweight="bold" if is_d else "normal", color=col, clip_on=False)
    ax.text(1.03, -0.85, "Mortality RD (95% CI)", transform=ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=8.6, fontweight="bold", color="#2C3E50", clip_on=False)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{it[0]} (n={it[1]:,})" for it in f4_items], fontsize=8.5)
    ax.set_ylim(len(f4_items) - 0.4, -0.65)
    ax.set_xlim(-22, 24)
    ax.set_xlabel("Mortality Risk Difference, % (Early RRT vs Watchful-Waiting)", labelpad=6)
    fig.text(0.04, 0.94, "Figure 4. Comprehensive Sensitivity Analyses: Goals of Care, Active Cancer, Modality, Estimands & Leave-One-Out",
             fontsize=10.6, fontweight="bold", ha="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls=":", color="#D5D8DC")
    fig.savefig(config.OUTPUT_DIR / "Figure4_Sensitivity_and_GOC_Forest.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # ---- AKI & CRRT 2027 FIGURE 1 (Place Panel A legend cleanly above bars with zero overlap!) ----
    fig = plt.figure(figsize=(1000 / 150.0, 1220 / 150.0), dpi=150, facecolor="white")
    ax1 = fig.add_axes([0.13, 0.56, 0.83, 0.34])
    ax2 = fig.add_axes([0.36, 0.11, 0.48, 0.33])

    dbs = ["MIMIC-IV\n(US)", "eICU-CRD\n(158 US hosp)", "NWICU\n(US)", "SICdb\n(Europe)", "Pooled IPD\n(N=3,683)"]
    rrt_avoid = [per24["MIMIC-IV"]["rrt_avoidance_28d"] * 100, per24["eICU-CRD"]["rrt_avoidance_28d"] * 100,
                 per24["NWICU"]["rrt_avoidance_28d"] * 100, per24["SICdb"]["rrt_avoidance_28d"] * 100,
                 p24["rrt_avoidance_28d"] * 100]
    make_e = [per24["MIMIC-IV"]["make30_early"] * 100, per24["eICU-CRD"]["make30_early"] * 100,
              per24["NWICU"]["make30_early"] * 100, per24["SICdb"]["make30_early"] * 100,
              p24["make30_early"] * 100]
    make_c = [per24["MIMIC-IV"]["make30_cons"] * 100, per24["eICU-CRD"]["make30_cons"] * 100,
              per24["NWICU"]["make30_cons"] * 100, per24["SICdb"]["make30_cons"] * 100,
              p24["make30_cons"] * 100]

    x = np.arange(len(dbs))
    w = 0.26
    ax1.bar(x - w, make_e, w, color="#C0392B", alpha=0.88, label="MAKE30: Early RRT")
    ax1.bar(x, make_c, w, color="#5DADE2", alpha=0.9, label="MAKE30: Watchful-Waiting")
    ax1.bar(x + w, rrt_avoid, w, color="#27AE60", alpha=0.88, label="RRT Avoided (WW, %)")
    for i in range(len(dbs)):
        ax1.text(x[i] + w, rrt_avoid[i] + 1.8, f"{rrt_avoid[i]:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E8449")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dbs, fontsize=8.4)
    ax1.set_ylabel("Overlap-Weighted Rate (%)")
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=7.6, columnspacing=0.9, handletextpad=0.4)
    fig.text(0.13, 0.955, "A. Transatlantic MAKE30 (+11.8%, P<0.001) & RRT Avoidance", fontsize=10.8, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls=":", color="#D5D8DC")

    s48 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "48h"}
    mod = res["crrt_vs_ihd_modality"]
    sp24 = res["pure_lab_subphenotypes"]["hte"]["24h"]
    rows = [
        ("Pooled Timing <=24h (N=3,683)", p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], "#1F618D", True),
        ("Pooled Timing <=48h (N=3,683)", p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], "#2874A6", True),
        ("Vasopressor shock, 48h (n=1,078)*", s48["Vasopressor-dependent shock"]["rd28"], s48["Vasopressor-dependent shock"]["rd28_ci_lo"], s48["Vasopressor-dependent shock"]["rd28_ci_hi"], "#C0392B", True),
        ("Lab SP1: Renal-Metab, 24h (n=2,583)", sp24["SP1_Renal_Metabolic"]["rd28"], sp24["SP1_Renal_Metabolic"]["rd28_ci_lo"], sp24["SP1_Renal_Metabolic"]["rd28_ci_hi"], "#C0392B", True),
        ("Lab SP2: Hepato-Inflam, 24h (n=1,100)", sp24["SP2_Hepato_Inflammatory_MultiOrgan"]["rd28"], sp24["SP2_Hepato_Inflammatory_MultiOrgan"]["rd28_ci_lo"], sp24["SP2_Hepato_Inflammatory_MultiOrgan"]["rd28_ci_hi"], "#1E8449", False),
        ("CRRT vs IHD: 28d Mort (n=343)", mod["rd28"], mod["rd28_ci_lo"], mod["rd28_ci_hi"], "#7D3C98", False),
        ("CRRT vs IHD: MAKE30 (n=343)", mod["make30_rd"], mod["make30_rd_ci_lo"], mod["make30_rd_ci_hi"], "#7D3C98", True),
    ]
    ax2.axvline(0, color="#7F8C8D", ls="--", lw=1.1)
    ax2.axhline(1.5, color="#D5D8DC", lw=0.8)
    ax2.axhline(4.5, color="#D5D8DC", lw=0.8)
    for i, (lbl, rd, lo, hi, col, bold) in enumerate(rows):
        ax2.errorbar(rd * 100, i, xerr=[[rd * 100 - lo * 100], [hi * 100 - rd * 100]],
                     fmt="D" if bold else "o", color=col, markersize=5.2, elinewidth=1.6, capsize=3.0)
        ax2.text(1.04, i, f"{rd*100:+.1f}%", transform=ax2.get_yaxis_transform(), va="center", ha="left",
                 fontsize=8.6, fontweight="bold" if bold else "normal", color=col, clip_on=False)
    ax2.set_yticks(np.arange(len(rows)))
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.1)
    ax2.set_ylim(len(rows) - 0.5, -0.5)
    ax2.set_xlim(-20, 26)
    ax2.set_xlabel("Overlap-Weighted Risk Difference, % (95% CI)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", ls=":", color="#D5D8DC")
    fig.text(0.13, 0.465, "B. Timing, Shock/Lab-Subphenotype HTE & CRRT vs IHD", fontsize=10.8, fontweight="bold")
    fig.text(0.13, 0.022, "*48h Shock: +11.3% (P=0.020); Lab SP1 vs SP2 P-int=0.054; CRRT vs IHD Max SMD=0.018",
             fontsize=8.0, style="italic", color="#2C3E50")

    tmp = config.OUTPUT_DIR / "_tmp_akicrrt2.png"
    out_jpg = config.OUTPUT_DIR / "AKI_CRRT_2027_Figure1.jpg"
    fig.savefig(tmp, dpi=150, facecolor="white")
    plt.close(fig)
    img = Image.open(tmp).convert("RGB")
    img.save(out_jpg, format="JPEG", quality=95, subsampling=0, dpi=(300, 300))
    tmp.unlink(missing_ok=True)
    print("REDREW ALL 3 FIGURES CLEANLY!")


if __name__ == "__main__":
    redraw_all()
