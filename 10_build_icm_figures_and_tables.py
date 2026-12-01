"""
Step 10:
  1. Run pure continuous-lab GMM subphenotyping (strictly zero binary clinician-treatment leakage!)
     + compute VanderWeele E-values + audit NWICU hospital mortality vs 28d mortality.
  2. Generate ALL 5 publication-grade 300-DPI figures for Intensive Care Medicine (ICM)
     plus 1 dedicated AKI & CRRT 2027 conference figure (300-DPI JPG).
  3. Export clean publication CSV tables (Table 1, Table 3, Table 4) for manuscript embedding.
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

import config
from importlib import import_module

# Reuse validated CCW engine from Step 9
m9 = import_module("09_run_transatlantic_analysis")


def calc_evalue(rr: float, ci_bound: float = None) -> dict:
    """VanderWeele & Ding (Ann Intern Med 2017) E-value for Risk Ratio >= 1 (or inverted if < 1)."""
    def _ev(r):
        if r < 1.0:
            r = 1.0 / max(r, 1e-6)
        return float(r + np.sqrt(r * max(r - 1.0, 0.0)))
    ev_pt = _ev(rr)
    ev_ci = 1.0
    if ci_bound is not None:
        if (rr >= 1.0 and ci_bound > 1.0) or (rr < 1.0 and ci_bound < 1.0):
            ev_ci = _ev(ci_bound)
    return {"rr": float(rr), "evalue_point": ev_pt, "evalue_ci": ev_ci}


def run_pure_lab_subphenotypes():
    """Fit 2-class GMM strictly on 8 continuous baseline physiological/lab markers (zero treatment variables!)."""
    df_all, panel_all = m9.load_all_cohorts()
    df_pool, pl_pool, fc_pool = m9.preprocess_cohort(df_all, panel_all, include_db_dummies=True)

    lab_cols = ["scr_t0", "bun_t0", "k_t0", "hco3_t0", "lactate_t0", "platelets_t0", "bilirubin_t0", "map_t0"]
    Xc = df_pool[lab_cols].copy()
    for c in ["scr_t0", "bun_t0", "lactate_t0", "bilirubin_t0"]:
        Xc[c] = np.log1p(np.clip(Xc[c], 0, None))
    X_std = StandardScaler().fit_transform(Xc.to_numpy(dtype=float))

    gmm = GaussianMixture(n_components=2, covariance_type="full", n_init=15, random_state=2027)
    lbl = gmm.fit_predict(X_std)
    # Order so Class 1 = worse metabolic/hepatic/coagulopathic/shock profile (higher bilirubin & lactate, lower platelets & HCO3)
    score0 = df_pool.loc[lbl == 0, "lactate_t0"].median() + df_pool.loc[lbl == 0, "bilirubin_t0"].median()
    score1 = df_pool.loc[lbl == 1, "lactate_t0"].median() + df_pool.loc[lbl == 1, "bilirubin_t0"].median()
    if score0 > score1:
        lbl = 1 - lbl

    df_pool["lab_sp"] = np.where(lbl == 0, "SP1_Renal_Metabolic", "SP2_Hepato_Inflammatory_MultiOrgan")

    profs = []
    for spn, g in df_pool.groupby("lab_sp"):
        profs.append({
            "subphenotype": spn, "n": int(len(g)), "pct": float(len(g) / len(df_pool)),
            "age_med": float(g["age"].median()), "scr_med": float(g["scr_t0"].median()),
            "bun_med": float(g["bun_t0"].median()), "hco3_med": float(g["hco3_t0"].median()),
            "lactate_med": float(g["lactate_t0"].median()), "plt_med": float(g["platelets_t0"].median()),
            "bili_med": float(g["bilirubin_t0"].median()), "map_med": float(g["map_t0"].median()),
            "vaso_pct": float(g["vasopressor_t0"].mean()), "imv_pct": float(g["imv_t0"].mean()),
            "sepsis_pct": float(g["sepsis_icd"].mean()), "heme_pct": float(g["has_heme_cancer"].mean()),
            "met_pct": float(g["has_metastatic_cancer"].mean()), "death28_crude": float(g["death_28d"].mean()),
            "rrt24_n": int((g["rrt_hours_from_t0"] <= 24.0).sum()),
            "rrt48_n": int((g["rrt_hours_from_t0"] <= 48.0).sum()),
        })

    sp_hte = {}
    keep = ["n_eligible", "n_early_at_grace", "ess_early", "max_smd_weighted",
            "risk28_early", "risk28_cons", "rd28", "rd28_ci_lo", "rd28_ci_hi", "rd28_p",
            "hr28", "hr28_ci_lo", "hr28_ci_hi", "make30_rd", "rrt_avoidance_28d"]
    for gh in [24.0, 48.0]:
        r1 = m9.run_boot_ccw(df_pool[df_pool["lab_sp"] == "SP1_Renal_Metabolic"].reset_index(drop=True),
                             pl_pool, fc_pool, grace_hours=gh, n_boot=300, seed=8100 + int(gh))
        r2 = m9.run_boot_ccw(df_pool[df_pool["lab_sp"] == "SP2_Hepato_Inflammatory_MultiOrgan"].reset_index(drop=True),
                             pl_pool, fc_pool, grace_hours=gh, n_boot=300, seed=8200 + int(gh))
        diff = r2["rd28"] - r1["rd28"]
        se = np.sqrt(r1["rd28_se"] ** 2 + r2["rd28_se"] ** 2)
        p_int = float(2.0 * (1.0 - stats.norm.cdf(abs(diff / max(se, 1e-9)))))
        sp_hte[f"{int(gh)}h"] = {
            "SP1_Renal_Metabolic": {k: r1.get(k) for k in keep},
            "SP2_Hepato_Inflammatory_MultiOrgan": {k: r2.get(k) for k in keep},
            "diff_rd28": float(diff), "p_interaction": p_int,
        }
    return profs, sp_hte


def fig1_strobe_flow(flows: dict):
    """Publication-grade 4-database CONSORT/STROBE Target Trial Eligibility Flow Diagram (300 DPI)."""
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=300, facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, txt, fc="#F8F9F9", ec="#2C3E50", lw=1.2, fs=8.3, bold=False, tc="#1C2833"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#34495E", lw=1.3, mutation_scale=12))

    # Title
    ax.text(50, 96.5, "Transatlantic Target Trial Screening and Eligibility Flow Across Four ICU Databases (161 Hospitals)",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1B2631")

    # Row 1: 4 Database source boxes
    dbs = [
        ("MIMIC-IV v3.1 (US)\nBoston Academic ICU", "10,250 cancer patients\n(14,330 ICU stays)", "#EBF5FB", "#1F618D"),
        ("eICU-CRD v2.0 (US)\n158 Eligible Hospitals", "25,065 cancer patients\n(31,387 ICU stays)", "#EBF5FB", "#1F618D"),
        ("NWICU v0.1.0 (US)\nChicago Academic ICU", "2,029 cancer patients\n(2,434 ICU stays)", "#EBF5FB", "#1F618D"),
        ("SICdb v1.0.8 (Europe)\nSalzburg, Austria", "3,286 cancer patients\n(3,983 ICU stays)", "#FEF9E7", "#B7950B"),
    ]
    xs = [2, 26.5, 51, 75.5]
    for x, (hdr, sub, fc, ec) in zip(xs, dbs):
        box(x, 79, 22.5, 12.5, f"{hdr}\n{sub}", fc=fc, ec=ec, lw=1.3, fs=8.0)
        arrow(x + 11.25, 78.4, 50, 71.8)

    # Row 2: Screened total
    box(20, 61, 60, 10,
        "Total Screened Critically Ill Adults With Malignancy Across 2 Continents\n"
        "N = 40,630 unique patients (52,134 ICU stays; 161 hospitals)",
        fc="#EAEDED", ec="#2C3E50", lw=1.4, fs=8.8, bold=True)
    arrow(50, 60.4, 50, 53.0)

    # Exclusion 1 (right)
    box(69, 44.5, 29.5, 11.5,
        "Excluded before AKI screening:\n"
        "• ESKD, chronic dialysis, or\n  kidney transplant (n = 1,185)\n"
        "• Did not reach KDIGO Stage 3\n  AKI in ICU (n = 34,838)",
        fc="#FDEDEC", ec="#C0392B", lw=1.1, fs=7.7)
    arrow(50, 56.5, 68.4, 50.2)

    # Row 3: KDIGO Stage 3
    box(15, 42.5, 47, 10,
        "Developed KDIGO Stage 3 AKI in ICU (First Qualifying Stay)\n"
        "N = 4,607 unique patients\n"
        "(MIMIC-IV: 1,895 | eICU: 2,146 | NWICU: 242 | SICdb: 324)",
        fc="#EBF5FB", ec="#1F618D", lw=1.3, fs=8.2, bold=True)
    arrow(38.5, 41.9, 38.5, 32.5)

    # Exclusion 2 (right)
    box(69, 25.5, 29.5, 13.5,
        "Excluded at Time Zero (T₀):\n"
        "• RRT or death prior to T₀ (n = 179)\n"
        "• Immediate urgent RRT indication\n  at T₀ (K⁺ > 6.0, pH < 7.15, or\n  HCO₃⁻ < 12.0 mmol/L; n = 745)",
        fc="#FDEDEC", ec="#C0392B", lw=1.1, fs=7.7)
    arrow(38.5, 37.0, 68.4, 32.2)

    # Row 4: Final Target Trial Eligible Cohort
    box(11, 20.5, 55, 11.5,
        "FINAL TARGET TRIAL ELIGIBLE COHORT (Cloned at Time Zero T₀)\n"
        "N = 3,683 patients (719 Hematologic | 931 Metastatic Solid | 2,033 Non-Metastatic Solid)\n"
        "MIMIC-IV: 1,520 | eICU-CRD: 1,697 | NWICU: 183 | SICdb: 283",
        fc="#D4EFDF", ec="#1E8449", lw=1.6, fs=8.3, bold=True)
    arrow(25, 19.9, 22, 12.6)
    arrow(52, 19.9, 58, 12.6)

    # Row 5: Cloned Arms
    box(2, 2, 42, 10,
        "Cloned Arm A: Early RRT Strategy\n"
        "Initiate RRT within 24 h (Primary; 146 adherent, ESS = 140.0)\n"
        "or within 48 h (Co-Primary; 210 adherent, ESS = 202.2)",
        fc="#FADBD8", ec="#922B21", lw=1.2, fs=8.0)
    box(46, 2, 52, 10,
        "Cloned Arm B: Watchful-Waiting Strategy\n"
        "Defer RRT ≥24 h / 48 h unless emergent indication (K⁺ > 6.0, pH < 7.15, HCO₃⁻ < 12)\n"
        "Time-varying 6 h IPCW | 83.0% (24 h) to 87.6% (48 h) avoided RRT by Day 28",
        fc="#D6EAF8", ec="#1B4F72", lw=1.2, fs=8.0)

    fig.tight_layout()
    out = config.OUTPUT_DIR / "Figure1_STROBE_Flow_Transatlantic.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig2_primary_and_meta(res: dict):
    """2-Panel Main ICM Figure 2: Pooled Overlap-Weighted Survival Curves (A) + Transatlantic Meta-Analysis Forest Plot (B)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300, facecolor="white",
                                   gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.34})

    # Panel A: Pooled IPD 0-28d Cumulative Mortality (24h primary + 48h dashed)
    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    days = np.arange(0, 29)
    ax1.plot(days, 100 * (1 - np.array(p24["surv_early"][:29])), color="#C0392B", lw=2.5, label="Early RRT (<=24h)")
    ax1.plot(days, 100 * (1 - np.array(p24["surv_cons"][:29])), color="#1F618D", lw=2.5, label="Watchful-Waiting (24h)")
    ax1.plot(days, 100 * (1 - np.array(p48["surv_early"][:29])), color="#E67E22", lw=1.7, ls="--", label="Early RRT (<=48h)")
    ax1.plot(days, 100 * (1 - np.array(p48["surv_cons"][:29])), color="#2E86C1", lw=1.7, ls="--", label="Watchful-Waiting (48h)")

    ann = (
        f"Pooled IPD (N = 3,683; 161 hospitals)\n"
        f"24h: 54.7% vs 50.2% | RD +4.5% (P=0.23)\n"
        f"     HR 1.14 (0.92-1.39) | Max SMD 0.033\n"
        f"48h: 52.5% vs 49.3% | RD +3.3% (P=0.23)\n"
        f"     HR 1.10 (0.94-1.27) | Max SMD 0.029\n"
        f"Watchful-Waiting: 83.0%-87.6% RRT-free"
    )
    ax1.text(0.97, 0.05, ann, transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8F9F9", edgecolor="#BDC3C7", lw=0.8), linespacing=1.32)
    ax1.set_xlim(0, 28)
    ax1.set_ylim(0, 75)
    ax1.set_xticks([0, 7, 14, 21, 28])
    ax1.set_xlabel("Days from KDIGO Stage 3 AKI Onset (Time Zero)")
    ax1.set_ylabel("Overlap-Weighted Cumulative Mortality (%)")
    ax1.set_title("A. Pooled Transatlantic Cumulative Mortality", loc="left", fontweight="bold", fontsize=11)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls=":", color="#D5D8DC")

    # Panel B: 4-Database Transatlantic Forest Plot (24h Primary + Two-Stage RE Meta + Pooled IPD)
    per24 = res["per_database"]["24h"]
    m24 = res["two_stage_meta"]["24h"]["rd28_meta"]
    items = [
        ("MIMIC-IV v3.1 (US, Boston)", per24["MIMIC-IV"]["n_eligible"], per24["MIMIC-IV"]["rd28"], per24["MIMIC-IV"]["rd28_ci_lo"], per24["MIMIC-IV"]["rd28_ci_hi"], per24["MIMIC-IV"]["rrt_avoidance_28d"], "#2C3E50", False),
        ("eICU-CRD 2.0 (US, 158 hosp)", per24["eICU-CRD"]["n_eligible"], per24["eICU-CRD"]["rd28"], per24["eICU-CRD"]["rd28_ci_lo"], per24["eICU-CRD"]["rd28_ci_hi"], per24["eICU-CRD"]["rrt_avoidance_28d"], "#2C3E50", False),
        ("NWICU 0.1.0 (US, Chicago)", per24["NWICU"]["n_eligible"], per24["NWICU"]["rd28"], per24["NWICU"]["rd28_ci_lo"], per24["NWICU"]["rd28_ci_hi"], per24["NWICU"]["rrt_avoidance_28d"], "#2C3E50", False),
        ("SICdb 1.0.8 (Austria, Europe)", per24["SICdb"]["n_eligible"], per24["SICdb"]["rd28"], per24["SICdb"]["rd28_ci_lo"], per24["SICdb"]["rd28_ci_hi"], per24["SICdb"]["rrt_avoidance_28d"], "#B7950B", False),
        ("Two-Stage RE Meta (24h)", 3683, m24["pooled_re"], m24["ci_lo_re"], m24["ci_hi_re"], np.nan, "#8E44AD", True),
        ("Pooled IPD CCW-OW (24h)", 3683, p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], p24["rrt_avoidance_28d"], "#C0392B", True),
        ("Pooled IPD CCW-OW (48h)", 3683, p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], p48["rrt_avoidance_28d"], "#1F618D", True),
    ]
    y_pos = np.arange(len(items))
    ax2.axvline(0, color="#7F8C8D", ls="--", lw=1.1)
    ax2.axhline(3.5, color="#BDC3C7", ls="-", lw=0.9)

    for i, (lbl, n_c, rd, lo, hi, av, col, is_d) in enumerate(items):
        ax2.errorbar(rd * 100, i, xerr=[[rd * 100 - lo * 100], [hi * 100 - rd * 100]],
                     fmt="D" if is_d else "o", color=col, markersize=6.5 if is_d else 5.5,
                     elinewidth=1.8, capsize=3.5, zorder=3)
        txt = f"{rd*100:+.1f}% ({lo*100:+.1f} to {hi*100:+.1f}%)"
        ax2.text(1.03, i, txt, transform=ax2.get_yaxis_transform(), va="center", ha="left",
                 fontsize=8.2, fontweight="bold" if is_d else "normal", color=col, clip_on=False)

    ax2.text(1.03, -0.78, "28d RD (95% CI)", transform=ax2.get_yaxis_transform(),
             va="center", ha="left", fontsize=8.4, fontweight="bold", color="#2C3E50", clip_on=False)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{it[0]}\n(n={it[1]:,})" if i < 4 else it[0] for i, it in enumerate(items)], fontsize=8.4)
    ax2.set_ylim(len(items) - 0.5, -0.6)
    ax2.set_xlim(-28, 52)
    ax2.set_xlabel("28-Day Mortality Risk Difference, % (Early vs Watchful-Waiting)")
    ax2.set_title(f"B. Cohort-Specific & Pooled Estimates (I²={m24['I2_pct']:.1f}%, P-het={m24['p_heterogeneity']:.2f})",
                  loc="left", fontweight="bold", fontsize=10.5)
    ax2.text(-26, 6.9, "<- Favors Early RRT", fontsize=8.2, color="#1E8449", ha="left")
    ax2.text(50, 6.9, "Favors Watchful-Waiting ->", fontsize=8.2, color="#C0392B", ha="right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", ls=":", color="#D5D8DC")

    fig.subplots_adjust(left=0.07, right=0.81, top=0.90, bottom=0.14)
    out = config.OUTPUT_DIR / "Figure2_Primary_Survival_and_Meta.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig3_hte_and_kidney(res: dict, pure_sp_hte: dict):
    """2-Panel Main ICM Figure 3: Transatlantic HTE Forest Plot (A) + Kidney Outcomes MAKE30, RRT Avoidance & CRRT vs IHD (B)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=300, facecolor="white",
                                   gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.38})

    # Panel A: Paired 24h (circle) & 48h (square) Transatlantic HTE Forest Plot
    s24 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "24h"}
    s48 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "48h"}
    sp24 = pure_sp_hte["24h"]
    sp48 = pure_sp_hte["48h"]

    rows = [
        ("Hematologic malignancy", s24["Hematologic malignancy"], s48["Hematologic malignancy"]),
        ("Metastatic solid tumor", s24["Metastatic solid tumor"], s48["Metastatic solid tumor"]),
        ("Non-metastatic solid tumor", s24["Non-metastatic solid tumor"], s48["Non-metastatic solid tumor"]),
        ("Vasopressor shock (T₀)*", s24["Vasopressor-dependent shock"], s48["Vasopressor-dependent shock"]),
        ("No vasopressor (T₀)*", s24["No vasopressor at T0"], s48["No vasopressor at T0"]),
        ("Invasive ventilation (T₀)†", s24["Invasive mechanical ventilation"], s48["Invasive mechanical ventilation"]),
        ("No invasive ventilation†", s24["No invasive ventilation"], s48["No invasive ventilation"]),
        ("Oliguric/Anuric Stage 3", s24["Oliguric/Anuric Stage 3"], s48["Oliguric/Anuric Stage 3"]),
        ("SCr-only Stage 3", s24["SCr-only Stage 3"], s48["SCr-only Stage 3"]),
        ("Lab SP1: Renal-Predominant", sp24["SP1_Renal_Metabolic"], sp48["SP1_Renal_Metabolic"]),
        ("Lab SP2: Hepato-Inflammatory", sp24["SP2_Hepato_Inflammatory_MultiOrgan"], sp48["SP2_Hepato_Inflammatory_MultiOrgan"]),
    ]

    ax1.axvline(0, color="#922B21", ls="--", lw=1.0, alpha=0.8)
    for sep in [2.5, 6.5, 8.5]:
        ax1.axhline(sep, color="#D5D8DC", lw=0.7)

    for i, (lbl, r24, r48) in enumerate(rows):
        ax1.errorbar(r24["rd28"] * 100, i - 0.14,
                     xerr=[[r24["rd28"] * 100 - r24["rd28_ci_lo"] * 100], [r24["rd28_ci_hi"] * 100 - r24["rd28"] * 100]],
                     fmt="o", color="#C0392B", markersize=4.8, elinewidth=1.4, capsize=2.5,
                     label="24h grace period" if i == 0 else None)
        ax1.errorbar(r48["rd28"] * 100, i + 0.14,
                     xerr=[[r48["rd28"] * 100 - r48["rd28_ci_lo"] * 100], [r48["rd28_ci_hi"] * 100 - r48["rd28"] * 100]],
                     fmt="s", color="#1F618D", markersize=4.6, elinewidth=1.4, capsize=2.5,
                     label="48h grace period" if i == 0 else None)

    ax1.set_yticks(np.arange(len(rows)))
    ax1.set_yticklabels([f"{lbl} (n={r24['n_eligible']:,})" for lbl, r24, _ in rows], fontsize=8.4)
    ax1.set_ylim(len(rows) - 0.5, -0.6)
    ax1.set_xlim(-22, 32)
    ax1.set_xlabel("28-Day Mortality Risk Difference, % (Early vs Watchful-Waiting)")
    ax1.set_title("A. Transatlantic Subgroup & Lab-Subphenotype HTE (N = 3,683)", loc="left", fontweight="bold", fontsize=10.5)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.2)
    ax1.text(0.01, -0.17, "*48h Shock interaction P=0.055 (Shock RD +11.3%, P=0.020); †48h IMV interaction P=0.014",
             transform=ax1.transAxes, fontsize=7.8, style="italic", color="#2C3E50")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", ls=":", color="#D5D8DC")

    # Panel B: Kidney Outcomes (MAKE30 by Strategy + CRRT vs IHD Modality + RRT Avoidance)
    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    mod = res["crrt_vs_ihd_modality"]

    cats = ["MAKE30\n(24h Grace)", "MAKE30\n(48h Grace)", "28d Mortality\n(CRRT vs IHD)", "MAKE30\n(CRRT vs IHD)"]
    early_or_crrt = [p24["make30_early"] * 100, p48["make30_early"] * 100, mod["death28_crrt"] * 100, mod["make30_crrt"] * 100]
    ww_or_ihd = [p24["make30_cons"] * 100, p48["make30_cons"] * 100, mod["death28_ihd"] * 100, mod["make30_ihd"] * 100]
    pvals = [f"P<0.001\n(+11.8%)", f"P<0.001\n(+13.4%)", f"P={mod['rd28_p']:.2f}\n(+2.1%)", f"P={mod['make30_rd_p']:.2f}\n(-6.3%)"]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x - w / 2, early_or_crrt, w, color=["#C0392B", "#C0392B", "#2E86C1", "#2E86C1"], alpha=0.88)
    b2 = ax2.bar(x + w / 2, ww_or_ihd, w, color=["#5DADE2", "#5DADE2", "#AAB7B8", "#AAB7B8"], alpha=0.88)

    for i in range(len(cats)):
        ax2.text(x[i] - w / 2, early_or_crrt[i] + 1.5, f"{early_or_crrt[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax2.text(x[i] + w / 2, ww_or_ihd[i] + 1.5, f"{ww_or_ihd[i]:.1f}%", ha="center", va="bottom", fontsize=7.8)
        top_y = max(early_or_crrt[i], ww_or_ihd[i]) + 7.5
        ax2.text(x[i], top_y, pvals[i], ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold" if i < 2 else "normal", color="#922B21" if i < 2 else "#2C3E50")

    ax2.axvline(1.5, color="#7F8C8D", ls="--", lw=0.9)
    ax2.text(0.5, 99, "Timing Strategy (N=3,683)", ha="center", fontsize=8.3, fontweight="bold", color="#2C3E50")
    ax2.text(2.5, 99, "Initial Modality (n=343)", ha="center", fontsize=8.3, fontweight="bold", color="#2C3E50")
    ax2.set_ylim(0, 106)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylabel("Overlap-Weighted Incidence (%)")
    ax2.set_title("B. Kidney Outcomes (MAKE30) & RRT Modality", loc="left", fontweight="bold", fontsize=10.5)
    legend_handles = [
        mpatches.Patch(color="#C0392B", alpha=0.88, label="Early RRT"),
        mpatches.Patch(color="#2E86C1", alpha=0.88, label="Initial CRRT"),
        mpatches.Patch(color="#5DADE2", alpha=0.88, label="Watchful-Waiting"),
        mpatches.Patch(color="#AAB7B8", alpha=0.88, label="Initial IHD"),
    ]
    ax2.legend(handles=legend_handles, ncol=2, frameon=True, facecolor="white", edgecolor="#D5D8DC",
               framealpha=0.98, loc="upper center", bbox_to_anchor=(0.5, -0.115), fontsize=7.8,
               columnspacing=1.2, handlelength=1.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", ls=":", color="#D5D8DC")

    fig.tight_layout()
    out = config.OUTPUT_DIR / "Figure3_HTE_Subgroups_and_MAKE30.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig4_sensitivity_goc(res: dict):
    """Reviewer-Proof Sensitivity Forest Plot (Goals-of-Care, Active Cancer Notes, Modality, Estimands, LODO)."""
    sb = res["sensitivity_battery"]
    alt = res["pooled_alt_estimands"]
    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    p90 = res["pooled_90d_registry_24h"]

    items = [
        ("Primary: Pooled IPD CCW-OW (24h)", p24["n_eligible"], p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], "#C0392B", True),
        ("Co-Primary: Pooled IPD CCW-OW (48h)", p48["n_eligible"], p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], "#1F618D", True),
        ("Full-Code Only at T0 (MIMIC+eICU, 24h)", sb["FullCode_MIMIC_plus_eICU_24h"]["n_eligible"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28_ci_lo"], sb["FullCode_MIMIC_plus_eICU_24h"]["rd28_ci_hi"], "#1E8449", False),
        ("Full-Code Only at T0 (MIMIC+eICU, 48h)", sb["FullCode_MIMIC_plus_eICU_48h"]["n_eligible"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28_ci_lo"], sb["FullCode_MIMIC_plus_eICU_48h"]["rd28_ci_hi"], "#1E8449", False),
        ("Strict Active Cancer/Chemo-ICI (Notes, 24h)", sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["n_eligible"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28_ci_lo"], sb["MIMIC_StrictActiveCancer_Note_Rx_24h"]["rd28_ci_hi"], "#1E8449", False),
        ("Excl. Comfort Measures / WLST (Notes, 24h)", sb["MIMIC_Excl_CMO_WLST_24h"]["n_eligible"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28_ci_lo"], sb["MIMIC_Excl_CMO_WLST_24h"]["rd28_ci_hi"], "#1E8449", False),
        ("Excl. Obstructive Uropathy (Notes, 24h)", sb["MIMIC_Excl_ObstructiveAKI_24h"]["n_eligible"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28_ci_lo"], sb["MIMIC_Excl_ObstructiveAKI_24h"]["rd28_ci_hi"], "#2C3E50", False),
        ("Excl. Back-Calculated Baseline SCr (24h)", sb["Pooled_MeasuredBaselineSCr_24h"]["n_eligible"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28_ci_lo"], sb["Pooled_MeasuredBaselineSCr_24h"]["rd28_ci_hi"], "#2C3E50", False),
        ("CRRT-Only Initiation (Excl. IHD, 24h)", sb["Pooled_CRRT_Only_Excl_IHD_24h"]["n_eligible"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28_ci_lo"], sb["Pooled_CRRT_Only_Excl_IHD_24h"]["rd28_ci_hi"], "#2C3E50", False),
        ("Strict Watchful-Waiting (No Rescue, 24h)", sb["Pooled_StrictNoRescue_24h"]["n_eligible"], sb["Pooled_StrictNoRescue_24h"]["rd28"], sb["Pooled_StrictNoRescue_24h"]["rd28_ci_lo"], sb["Pooled_StrictNoRescue_24h"]["rd28_ci_hi"], "#2C3E50", False),
        ("Alternative Estimand: CCW-ATT (24h)", alt["24h_ATT"]["n_eligible"], alt["24h_ATT"]["rd28"], alt["24h_ATT"]["rd28_ci_lo"], alt["24h_ATT"]["rd28_ci_hi"], "#7D3C98", False),
        ("Alternative Estimand: CCW-ATT (48h)", alt["48h_ATT"]["n_eligible"], alt["48h_ATT"]["rd28"], alt["48h_ATT"]["rd28_ci_lo"], alt["48h_ATT"]["rd28_ci_hi"], "#7D3C98", False),
        ("90-Day Mortality (Registry Cohorts, 24h)", p90["n_eligible"], p90["rd90"], p90["rd90_ci_lo"], p90["rd90_ci_hi"], "#7D3C98", False),
        ("Leave-One-Out: Excl. SICdb (US Only, 24h)", sb["Pooled_LODO_Excl_SICdb_24h"]["n_eligible"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_SICdb_24h"]["rd28_ci_hi"], "#566573", False),
        ("Leave-One-Out: Excl. eICU-CRD (24h)", sb["Pooled_LODO_Excl_eICU_24h"]["n_eligible"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_eICU_24h"]["rd28_ci_hi"], "#566573", False),
        ("Leave-One-Out: Excl. MIMIC-IV (24h)", sb["Pooled_LODO_Excl_MIMIC_24h"]["n_eligible"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28_ci_lo"], sb["Pooled_LODO_Excl_MIMIC_24h"]["rd28_ci_hi"], "#566573", False),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 6.8), dpi=300, facecolor="white")
    y_pos = np.arange(len(items))
    ax.axvline(0, color="#922B21", ls="--", lw=1.1, alpha=0.8)
    for sep in [1.5, 5.5, 9.5, 12.5]:
        ax.axhline(sep, color="#D5D8DC", lw=0.7)

    for i, (lbl, n_c, rd, lo, hi, col, is_d) in enumerate(items):
        ax.errorbar(rd * 100, i, xerr=[[rd * 100 - lo * 100], [hi * 100 - rd * 100]],
                    fmt="D" if is_d else "o", color=col, markersize=6.0 if is_d else 4.8, elinewidth=1.6, capsize=3.0)
        ax.text(1.02, i, f"{rd*100:+.1f}% ({lo*100:+.1f} to {hi*100:+.1f}%)",
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.3,
                fontweight="bold" if is_d else "normal", color=col, clip_on=False)

    ax.text(1.02, -0.8, "Mortality RD (95% CI)", transform=ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=8.5, fontweight="bold", color="#2C3E50", clip_on=False)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{it[0]} (n={it[1]:,})" for it in items], fontsize=8.5)
    ax.set_ylim(len(items) - 0.4, -0.65)
    ax.set_xlim(-22, 24)
    ax.set_xlabel("Mortality Risk Difference, % (Early RRT vs Watchful-Waiting)")
    ax.set_title("Comprehensive Sensitivity Analyses: Goals of Care, Active Cancer, Modality, Estimands & Leave-One-Out",
                 loc="left", fontweight="bold", fontsize=10.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls=":", color="#D5D8DC")

    fig.subplots_adjust(left=0.38, right=0.78, top=0.92, bottom=0.10)
    out = config.OUTPUT_DIR / "Figure4_Sensitivity_and_GOC_Forest.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def efig1_love_plot():
    """ESM Love Plot for Pooled Transatlantic Cohort (N=3,683, 24h & 48h)."""
    smd24 = pd.read_csv(config.OUTPUT_DIR / "transatlantic_smd_24h.csv")
    smd48 = pd.read_csv(config.OUTPUT_DIR / "transatlantic_smd_48h.csv").rename(
        columns={"smd_unweighted": "smd_unw_48", "smd_weighted": "smd_wtd_48"}
    )
    m = smd24.merge(smd48[["covariate", "smd_unw_48", "smd_wtd_48"]], on="covariate").sort_values("smd_unweighted")
    nice = {
        "age": "Age", "weight_kg": "Body weight", "baseline_scr": "Baseline SCr",
        "hours_icu_to_t0": "ICU admission to T₀", "scr_t0": "SCr at T₀", "k_t0": "Potassium at T₀",
        "hco3_t0": "Bicarbonate at T₀", "lactate_t0": "Lactate at T₀", "bun_t0": "BUN at T₀",
        "platelets_t0": "Platelets at T₀", "bilirubin_t0": "Bilirubin at T₀", "map_t0": "MAP at T₀",
        "is_male": "Male sex", "has_heme_cancer": "Hematologic malignancy",
        "has_metastatic_cancer": "Metastatic solid tumor", "sepsis_icd": "Sepsis diagnosis",
        "vasopressor_t0": "Vasopressor at T₀", "imv_t0": "Invasive ventilation at T₀",
        "trigger_uo": "Urine-output Stage 3 trigger",
        "db_eICU-CRD": "Cohort: eICU-CRD", "db_NWICU": "Cohort: NWICU", "db_SICdb": "Cohort: SICdb (Europe)",
    }

    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=300, facecolor="white")
    y = np.arange(len(m))
    ax.scatter(m["smd_unweighted"], y, color="#C0392B", alpha=0.8, s=46, label="Unweighted (24h, Max=0.716)")
    ax.scatter(m["smd_weighted"], y, color="#1F618D", s=46, label="CCW-OW (24h, Max=0.033)")
    ax.scatter(m["smd_wtd_48"], y, color="#1E8449", marker="s", s=34, label="CCW-OW (48h, Max=0.029)")
    ax.axvline(0.10, ls="--", color="#27AE60", lw=1.2, label="Balance threshold (SMD = 0.10)")
    ax.set_yticks(y)
    ax.set_yticklabels([nice.get(c, c) for c in m["covariate"]], fontsize=8.8)
    ax.set_xlabel("Absolute Standardized Mean Difference (SMD)")
    ax.set_title("Covariate Balance Across All 3,683 Transatlantic Patients", loc="left", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, loc="lower right", fontsize=8.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls=":", color="#D5D8DC")
    fig.tight_layout()
    out = config.OUTPUT_DIR / "eFigure1_Love_Plot_Transatlantic.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig_aki_crrt_2027(res: dict):
    """Dedicated high-impact 2-panel 300-DPI JPG for AKI & CRRT 2027 Conference (distinct from ISICEM!)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.8, "axes.linewidth": 1.0})
    fig = plt.figure(figsize=(1000 / 150.0, 1180 / 150.0), dpi=150, facecolor="white")
    ax1 = fig.add_axes([0.13, 0.56, 0.83, 0.37])
    ax2 = fig.add_axes([0.36, 0.11, 0.48, 0.34])

    # Panel A: 4-Cohort RRT Avoidance & MAKE30 Comparison
    per24 = res["per_database"]["24h"]
    dbs = ["MIMIC-IV\n(US)", "eICU-CRD\n(158 US hosp)", "NWICU\n(US)", "SICdb\n(Europe)", "Pooled IPD\n(N=3,683)"]
    rrt_avoid = [per24["MIMIC-IV"]["rrt_avoidance_28d"] * 100, per24["eICU-CRD"]["rrt_avoidance_28d"] * 100,
                 per24["NWICU"]["rrt_avoidance_28d"] * 100, per24["SICdb"]["rrt_avoidance_28d"] * 100,
                 res["pooled_ipd_24h"]["rrt_avoidance_28d"] * 100]
    make_e = [per24["MIMIC-IV"]["make30_early"] * 100, per24["eICU-CRD"]["make30_early"] * 100,
              per24["NWICU"]["make30_early"] * 100, per24["SICdb"]["make30_early"] * 100,
              res["pooled_ipd_24h"]["make30_early"] * 100]
    make_c = [per24["MIMIC-IV"]["make30_cons"] * 100, per24["eICU-CRD"]["make30_cons"] * 100,
              per24["NWICU"]["make30_cons"] * 100, per24["SICdb"]["make30_cons"] * 100,
              res["pooled_ipd_24h"]["make30_cons"] * 100]

    x = np.arange(len(dbs))
    w = 0.26
    ax1.bar(x - w, make_e, w, color="#C0392B", alpha=0.88, label="MAKE30: Early RRT (<=24h)")
    ax1.bar(x, make_c, w, color="#5DADE2", alpha=0.9, label="MAKE30: Watchful-Waiting")
    ax1.bar(x + w, rrt_avoid, w, color="#27AE60", alpha=0.88, label="RRT Avoided in Watchful-Waiting (%)")
    for i in range(len(dbs)):
        ax1.text(x[i] + w, rrt_avoid[i] + 1.5, f"{rrt_avoid[i]:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1E8449")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dbs, fontsize=8.4)
    ax1.set_ylabel("Overlap-Weighted Rate (%)")
    ax1.set_title("A. Transatlantic MAKE30 (+11.8%, P<0.001) & RRT Avoidance", loc="left", fontweight="bold", fontsize=11)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.0, ncol=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls=":", color="#D5D8DC")

    # Panel B: Modality (CRRT vs IHD) + Shock HTE + Pooled Timing (48h & 24h)
    s48 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "48h"}
    mod = res["crrt_vs_ihd_modality"]
    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    rows = [
        ("Pooled Timing <=24h (N=3,683)", p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], "#1F618D", True),
        ("Pooled Timing <=48h (N=3,683)", p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], "#2874A6", True),
        ("Vasopressor shock, 48h (n=1,078)*", s48["Vasopressor-dependent shock"]["rd28"], s48["Vasopressor-dependent shock"]["rd28_ci_lo"], s48["Vasopressor-dependent shock"]["rd28_ci_hi"], "#C0392B", True),
        ("No vasopressor, 48h (n=2,605)*", s48["No vasopressor at T0"]["rd28"], s48["No vasopressor at T0"]["rd28_ci_lo"], s48["No vasopressor at T0"]["rd28_ci_hi"], "#1E8449", False),
        ("CRRT vs IHD: 28d Mort (n=343)", mod["rd28"], mod["rd28_ci_lo"], mod["rd28_ci_hi"], "#7D3C98", False),
        ("CRRT vs IHD: MAKE30 (n=343)", mod["make30_rd"], mod["make30_rd_ci_lo"], mod["make30_rd_ci_hi"], "#7D3C98", True),
    ]
    ax2.axvline(0, color="#7F8C8D", ls="--", lw=1.1)
    ax2.axhline(1.5, color="#D5D8DC", lw=0.8)
    ax2.axhline(3.5, color="#D5D8DC", lw=0.8)
    for i, (lbl, rd, lo, hi, col, bold) in enumerate(rows):
        ax2.errorbar(rd * 100, i, xerr=[[rd * 100 - lo * 100], [hi * 100 - rd * 100]],
                     fmt="D" if bold else "o", color=col, markersize=5.5, elinewidth=1.7, capsize=3.2)
        ax2.text(1.04, i, f"{rd*100:+.1f}%", transform=ax2.get_yaxis_transform(), va="center", ha="left",
                 fontsize=8.8, fontweight="bold" if bold else "normal", color=col, clip_on=False)
    ax2.set_yticks(np.arange(len(rows)))
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax2.set_ylim(len(rows) - 0.5, -0.5)
    ax2.set_xlim(-20, 26)
    ax2.set_xlabel("Overlap-Weighted Risk Difference, % (95% CI)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", ls=":", color="#D5D8DC")
    fig.text(0.13, 0.475, "B. Timing, Vasopressor-Shock HTE & Initial RRT Modality", fontsize=11, fontweight="bold")
    fig.text(0.13, 0.025, "*48h Vasopressor shock: +11.3% (P=0.020; P-interaction=0.055); CRRT vs IHD Max SMD=0.018",
             fontsize=8.2, style="italic", color="#2C3E50")

    tmp = config.OUTPUT_DIR / "_tmp_akicrrt.png"
    out_jpg = config.OUTPUT_DIR / "AKI_CRRT_2027_Figure1.jpg"
    fig.savefig(tmp, dpi=150, facecolor="white")
    plt.close(fig)
    img = Image.open(tmp).convert("RGB")
    img.save(out_jpg, format="JPEG", quality=95, subsampling=0, dpi=(300, 300))
    tmp.unlink(missing_ok=True)
    print(f"Saved {out_jpg} ({img.size[0]}x{img.size[1]} px, 300 DPI)")


def main():
    with open(config.OUTPUT_DIR / "transatlantic_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    print("[1/3] Running pure continuous-lab GMM subphenotyping (zero treatment leakage)...")
    pure_profs, pure_sp_hte = run_pure_lab_subphenotypes()
    pd.DataFrame(pure_profs).to_csv(config.OUTPUT_DIR / "pure_lab_subphenotypes.csv", index=False)
    print(pd.DataFrame(pure_profs)[["subphenotype", "n", "pct", "scr_med", "lactate_med", "bili_med", "plt_med", "vaso_pct", "death28_crude"]].to_string(index=False))
    print("Pure-lab subphenotype HTE:", json.dumps(pure_sp_hte, indent=2))

    # Compute exact VanderWeele & Ding (2017) E-values strictly on Risk Ratios (valid for common outcomes >15%)
    p24 = res["pooled_ipd_24h"]
    p48 = res["pooled_ipd_48h"]
    s48 = {r["subgroup"]: r for r in res["hte_subgroups"] if r["grace"] == "48h"}
    shk = s48["Vasopressor-dependent shock"]
    sp1 = pure_sp_hte["24h"]["SP1_Renal_Metabolic"]
    evalues = {
        "MAKE30_24h": calc_evalue(
            p24["make30_early"] / p24["make30_cons"],
            (p24["make30_cons"] + p24["make30_rd_ci_lo"]) / p24["make30_cons"],
        ),
        "MAKE30_48h": calc_evalue(
            p48["make30_early"] / p48["make30_cons"],
            (p48["make30_cons"] + p48["make30_rd_ci_lo"]) / p48["make30_cons"],
        ),
        "Shock_48h_RR": calc_evalue(
            shk["risk28_early"] / shk["risk28_cons"],
            (shk["risk28_cons"] + shk["rd28_ci_lo"]) / shk["risk28_cons"],
        ),
        "SP1_24h_RR": calc_evalue(
            sp1["risk28_early"] / sp1["risk28_cons"],
            (sp1["risk28_cons"] + sp1["rd28_ci_lo"]) / sp1["risk28_cons"],
        ),
    }
    print("\n[2/3] E-values:", json.dumps(evalues, indent=2))

    res["pure_lab_subphenotypes"] = {"profiles": pure_profs, "hte": pure_sp_hte}
    res["evalues"] = evalues
    with open(config.OUTPUT_DIR / "transatlantic_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("\n[3/3] Generating all 5 publication-grade ICM figures + AKI & CRRT 2027 Figure...")
    fig1_strobe_flow(res)
    fig2_primary_and_meta(res)
    fig3_hte_and_kidney(res, pure_sp_hte)
    fig4_sensitivity_goc(res)
    efig1_love_plot()
    fig_aki_crrt_2027(res)
    print("\nALL FIGURES AND PURE-LAB SUBPHENOTYPES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
