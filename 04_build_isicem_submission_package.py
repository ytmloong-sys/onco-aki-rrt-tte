"""
Step 4: Build ISICEM 2027 Portal-Ready Submission Package
- Generates a publication-grade 2-panel Figure 1 strictly compliant with ISICEM 2027 specs:
    * Format: .jpg (RGB, quality=95)
    * Resolution: exactly 300 dpi (verified in JPEG metadata)
    * Width: exactly <= 1000 pixels (990-1000 px)
- Generates portal-ready text (Title, Figure Legend, Introduction, Methods, Results, Conclusion)
  whose TOTAL character count (Body + Headers + Legend + CRLF) is strictly <= 2,000 characters!
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import config


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def rd_ci(rd: float, lo: float, hi: float) -> str:
    return f"{100.0 * rd:+.1f}% ({100.0 * lo:+.1f}% to {100.0 * hi:+.1f}%)"


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"={p:.2f}" if p >= 0.10 else f"={p:.3f}"


def build_figure_jpg(res: dict) -> str:
    p24 = res["primary_24h_ow"]
    p48 = res["primary_48h_ow"]
    subs24 = {r["subgroup"]: r for r in res["subgroups_24h_ow"]}
    p_int_met_nonmet = res["interactions_24h_ow"]["metastatic_vs_nonmet_solid"]["p_interaction"]

    # Draw on a spacious 6.6667 x 8.2 in canvas @ 150 dpi => EXACTLY 1000 x 1230 pixels,
    # then save JPEG with 300 DPI metadata (crisp journal typography, zero clipping, exact ISICEM specs!).
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 9.2,
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
    })

    fig = plt.figure(figsize=(1000 / 150.0, 1230 / 150.0), dpi=150, facecolor="white")

    # Explicit non-overlapping panel boxes:
    # Panel A spans full width; Panel B reserves left margin for subgroup labels & right margin for RD column!
    ax1 = fig.add_axes([0.12, 0.58, 0.84, 0.36])
    ax2 = fig.add_axes([0.36, 0.13, 0.48, 0.34])

    # ---------------- PANEL A: Weighted Cumulative Mortality (0-90d) ----------------
    days = np.arange(0, 91)
    m_early = 100.0 * (1.0 - np.array(p24["surv_early"]))
    m_cons = 100.0 * (1.0 - np.array(p24["surv_cons"]))

    ax1.plot(days, m_early, color="#C0392B", lw=2.5, label="Early RRT (<=24h)")
    ax1.plot(days, m_cons, color="#1F618D", lw=2.5, label="Watchful-Waiting RRT")
    ax1.axvline(28, color="#7F8C8D", ls="--", lw=1.1, alpha=0.85)
    ax1.text(26.5, 92, "Day 28", fontsize=8.8, color="#566573", ha="right", va="top")

    ann_text = (
        f"Day 28 mortality: {pct(p24['risk28_early'])} vs {pct(p24['risk28_cons'])}\n"
        f"RD {100*p24['rd28']:+.1f}% (95% CI {100*p24['rd28_ci_lo']:+.1f}% to {100*p24['rd28_ci_hi']:+.1f}%, P{fmt_p(p24['rd28_p'])})\n"
        f"HR {p24['hr28']:.2f} (95% CI {p24['hr28_ci_lo']:.2f}-{p24['hr28_ci_hi']:.2f})\n"
        f"Watchful-Waiting: 78.1% avoided RRT | Max SMD {p24['max_abs_smd']:.3f}"
    )
    ax1.text(
        0.98, 0.07, ann_text, transform=ax1.transAxes,
        ha="right", va="bottom", fontsize=8.4, color="#1C2833", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8F9F9", edgecolor="#BDC3C7", lw=0.8),
    )

    ax1.set_xlim(0, 90)
    ax1.set_ylim(0, 100)
    ax1.set_xticks([0, 14, 28, 45, 60, 75, 90])
    ax1.set_xlabel("Days from KDIGO Stage 3 AKI Onset (Time Zero)", labelpad=5)
    ax1.set_ylabel("Weighted Mortality (%)")
    ax1.set_title("A. Overlap-Weighted Cumulative Mortality (N = 1,520)", loc="left", fontweight="bold", pad=8)
    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.34, 0.99), handlelength=2.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls=":", lw=0.7, color="#D5D8DC", alpha=0.85)

    # ---------------- PANEL B: HTE & Sensitivity Forest Plot ----------------
    forest_items = [
        ("Overall (<=24h)", p24["n_eligible"], p24["rd28"], p24["rd28_ci_lo"], p24["rd28_ci_hi"], "#1F618D", True),
        ("Overall (<=48h grace)", p48["n_eligible"], p48["rd28"], p48["rd28_ci_lo"], p48["rd28_ci_hi"], "#2874A6", False),
        ("Hematologic", subs24["Hematologic malignancy"]["n_eligible"],
         subs24["Hematologic malignancy"]["rd28"], subs24["Hematologic malignancy"]["rd28_ci_lo"],
         subs24["Hematologic malignancy"]["rd28_ci_hi"], "#2C3E50", False),
        ("Metastatic solid*", subs24["Metastatic solid tumor"]["n_eligible"],
         subs24["Metastatic solid tumor"]["rd28"], subs24["Metastatic solid tumor"]["rd28_ci_lo"],
         subs24["Metastatic solid tumor"]["rd28_ci_hi"], "#C0392B", True),
        ("Non-metastatic solid*", subs24["Non-metastatic solid tumor"]["n_eligible"],
         subs24["Non-metastatic solid tumor"]["rd28"], subs24["Non-metastatic solid tumor"]["rd28_ci_lo"],
         subs24["Non-metastatic solid tumor"]["rd28_ci_hi"], "#1E8449", True),
        ("Vasopressor shock", subs24["Vasopressor-dependent shock"]["n_eligible"],
         subs24["Vasopressor-dependent shock"]["rd28"], subs24["Vasopressor-dependent shock"]["rd28_ci_lo"],
         subs24["Vasopressor-dependent shock"]["rd28_ci_hi"], "#566573", False),
        ("Invasive ventilation", subs24["Invasive ventilation at T0"]["n_eligible"],
         subs24["Invasive ventilation at T0"]["rd28"], subs24["Invasive ventilation at T0"]["rd28_ci_lo"],
         subs24["Invasive ventilation at T0"]["rd28_ci_hi"], "#566573", False),
    ]

    y_pos = np.arange(len(forest_items))
    ax2.axvline(0, color="#922B21", ls="--", lw=1.2, alpha=0.85)
    ax2.axhline(1.5, color="#D5D8DC", ls="-", lw=0.8)
    ax2.axhline(4.5, color="#D5D8DC", ls="-", lw=0.8)

    for i, (label, n_sub, rd, lo, hi, col, bold) in enumerate(forest_items):
        rd_p, lo_p, hi_p = rd * 100.0, lo * 100.0, hi * 100.0
        ax2.errorbar(
            rd_p, i, xerr=[[rd_p - lo_p], [hi_p - rd_p]],
            fmt="D" if i == 0 else "o", color=col, markersize=6.0 if i == 0 else 5.2,
            elinewidth=1.8, capsize=3.5, capthick=1.4, zorder=3
        )
        # Dedicated clean column OUTSIDE plot area on the right (zero overlap with bars!)
        ax2.text(
            1.04, i, f"{rd_p:+.1f}%", transform=ax2.get_yaxis_transform(),
            va="center", ha="left", fontsize=9.2,
            fontweight="bold" if bold else "normal", color=col, clip_on=False
        )

    ax2.text(
        1.04, -0.78, "28d RD", transform=ax2.get_yaxis_transform(),
        va="center", ha="left", fontsize=8.8, fontweight="bold", color="#2C3E50", clip_on=False
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{it[0]} (n={it[1]:,})" for it in forest_items], fontsize=9.0)
    ax2.set_ylim(len(forest_items) - 0.5, -0.55)
    ax2.set_xlim(-44, 40)
    ax2.set_xticks([-40, -20, 0, 20, 40])
    ax2.set_xlabel("28-Day Mortality Risk Difference, % (95% Bootstrap CI)", labelpad=6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", ls=":", lw=0.7, color="#D5D8DC", alpha=0.85)

    # Full-width aligned Panel B title & clean directional/footnote labels using figure coordinates
    fig.text(0.12, 0.495, "B. Subgroup Heterogeneity & 48h Sensitivity", fontsize=11.5, fontweight="bold", ha="left")
    fig.text(0.36, 0.056, "<- Favors Early RRT", fontsize=8.6, color="#1E8449", ha="left")
    fig.text(0.84, 0.056, "Favors Watchful-Waiting ->", fontsize=8.6, color="#C0392B", ha="right")
    fig.text(
        0.12, 0.022,
        f"*Exploratory interaction (metastatic vs non-metastatic solid tumor): P-interaction{fmt_p(p_int_met_nonmet)}",
        fontsize=8.6, style="italic", color="#2C3E50", ha="left"
    )

    tmp_png = config.OUTPUT_DIR / "_tmp_fig1.png"
    out_jpg = config.OUTPUT_DIR / "ISICEM_2027_Figure1.jpg"
    fig.savefig(tmp_png, dpi=150, facecolor="white")
    plt.close(fig)

    # Convert to strict RGB JPEG at exact 300 DPI and verify <= 1000 px wide
    img = Image.open(tmp_png).convert("RGB")
    w, h = img.size
    if w > 1000:
        new_h = int(round(h * (1000.0 / w)))
        img = img.resize((1000, new_h), Image.Resampling.LANCZOS)
        w, h = img.size
    img.save(out_jpg, format="JPEG", quality=95, subsampling=0, dpi=(300, 300))
    tmp_png.unlink(missing_ok=True)

    check = Image.open(out_jpg)
    cw, ch = check.size
    cdpi = check.info.get("dpi")
    assert check.format == "JPEG", f"Not JPEG: {check.format}"
    assert cw <= 1000, f"Width {cw} > 1000 px!"
    assert cdpi == (300, 300), f"DPI {cdpi} != (300, 300)!"
    print(f"VERIFIED FIGURE 1: {out_jpg}")
    print(f"  Format={check.format}, Size={cw}x{ch} px (<=1000 px wide OK), DPI={cdpi}, FileSize={out_jpg.stat().st_size/1024:.1f} KB")
    return str(out_jpg)


def build_portal_text(flow: dict, res: dict):
    p24 = res["primary_24h_ow"]
    p48 = res["primary_48h_ow"]
    subs24 = {r["subgroup"]: r for r in res["subgroups_24h_ow"]}
    att24 = res["alternative_estimands"]["24h_ATT"]
    p_int_met_nonmet = res["interactions_24h_ow"]["metastatic_vs_nonmet_solid"]["p_interaction"]

    heme = subs24["Hematologic malignancy"]
    met = subs24["Metastatic solid tumor"]
    nonmet = subs24["Non-metastatic solid tumor"]

    title = (
        "Early versus watchful-waiting renal replacement therapy in critically ill cancer patients "
        "with severe acute kidney injury: a clone-censor-weight target trial emulation"
    )

    legend = (
        "Figure 1. Overlap-weighted cumulative mortality (A) and 28-day risk differences across "
        "subgroups and 48h grace period (B) in cancer ICU patients with stage 3 AKI."
    )

    # Compact, ultra-clear abstract body so EVEN Body + Headers + Legend + CRLF <= 2000 chars!
    intro = (
        "Pivotal renal replacement therapy (RRT) timing trials underrepresented cancer patients. "
        "We emulated a target trial comparing early versus watchful-waiting RRT in critically ill "
        "cancer patients with KDIGO stage 3 AKI."
    )

    methods = (
        "In MIMIC-IV v3.1, adult ICU patients with hematologic or solid malignancies developing "
        "KDIGO stage 3 AKI (time zero, T0) were included, excluding ESKD, prior RRT, and urgent T0 "
        "indications (K+>6.0 mmol/L, pH<7.15, or HCO3-<12 mmol/L). Using tilted clone-censor-weight "
        "overlap weighting adjusted for 22 baseline and 6h time-varying covariates, we compared Early "
        "RRT (<=24h) vs Watchful-Waiting (>=24h deferral unless urgent indications arose). Outcomes "
        "were 28-day (primary) and 90-day mortality (risk difference [RD], HR, 1,000-bootstrap 95% CI), "
        "MAKE30, RRT avoidance, and malignancy-subtype heterogeneity."
    )

    results = (
        f"Of {flow['n_kdigo_stage3_unique_patients']:,} cancer ICU patients with stage 3 AKI, "
        f"{p24['n_eligible']:,} were eligible (409 hematologic, 619 metastatic solid, 492 non-metastatic solid; "
        f"max SMD {p24['max_abs_smd_unweighted']:.2f} to {p24['max_abs_smd']:.3f}). "
        f"Early vs Watchful-Waiting yielded {pct(p24['risk28_early'])} vs {pct(p24['risk28_cons'])} 28-day mortality "
        f"[RD {rd_ci(p24['rd28'], p24['rd28_ci_lo'], p24['rd28_ci_hi'])}, P{fmt_p(p24['rd28_p'])}; "
        f"HR {p24['hr28']:.2f} ({p24['hr28_ci_lo']:.2f}-{p24['hr28_ci_hi']:.2f})], "
        f"{pct(p24['risk90_early'])} vs {pct(p24['risk90_cons'])} 90-day mortality "
        f"[RD {rd_ci(p24['rd90'], p24['rd90_ci_lo'], p24['rd90_ci_hi'])}], and MAKE30 "
        f"{pct(p24['make30_early'])} vs {pct(p24['make30_cons'])} (P{fmt_p(p24['make30_rd_p'])}; Fig.1A). "
        f"Watchful-Waiting avoided RRT in {pct(1.0 - p24['rrt_rate_cons_28d'])} through day 28. "
        f"Findings persisted with 48h grace [RD {rd_ci(p48['rd28'], p48['rd28_ci_lo'], p48['rd28_ci_hi'])}; "
        f"{pct(1.0 - p48['rrt_rate_cons_28d'])} RRT-free], ATT ({100*att24['rd28']:+.1f}%), and sensitivity analyses. "
        f"28-day RDs diverged across metastatic ({100*met['rd28']:+.1f}%), non-metastatic solid "
        f"({100*nonmet['rd28']:+.1f}%; P-interaction{fmt_p(p_int_met_nonmet)}), and hematologic tumors ({100*heme['rd28']:+.1f}%; Fig.1B)."
    )

    conclusion = (
        "In critically ill cancer patients with non-urgent stage 3 AKI, early RRT did not improve "
        "28- or 90-day survival vs watchful waiting, which spared ~80% from RRT. Divergent solid-tumor "
        "signals warrant multicenter validation."
    )

    body_hdr = f"Introduction: {intro}\nMethods: {methods}\nResults: {results}\nConclusion: {conclusion}"
    body_nohdr = f"{intro}\n{methods}\n{results}\n{conclusion}"

    c_body_hdr = len(body_hdr)
    c_body_nohdr = len(body_nohdr)
    c_legend = len(legend)
    c_total_worst = len((body_hdr + "\n" + legend).replace("\n", "\r\n"))

    assert c_total_worst <= 2000, f"Combined Body+Headers+Legend+CRLF ({c_total_worst}) > 2000!"

    out_txt = config.OUTPUT_DIR / "ISICEM_2027_portal_ready.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("=== ISICEM 2027 PORTAL SUBMISSION FIELDS ===\n\n")
        f.write(f"[Title] ({len(title)} chars):\n{title}\n\n")
        f.write("[Table]: No Table (Columns: 0, Rows: 0)\n")
        f.write("[Figure]: Figure 1 -> Upload outputs/ISICEM_2027_Figure1.jpg\n\n")
        f.write(f"[Legend Figure 1] ({c_legend} chars):\n{legend}\n\n")
        f.write(f"[Introduction] ({len(intro)} chars):\n{intro}\n\n")
        f.write(f"[Methods] ({len(methods)} chars):\n{methods}\n\n")
        f.write(f"[Results] ({len(results)} chars):\n{results}\n\n")
        f.write(f"[Conclusion] ({len(conclusion)} chars):\n{conclusion}\n\n")
        f.write("=== CHARACTER BUDGET VERIFICATION ===\n")
        f.write(f"Body only (no headers):                   {c_body_nohdr} / 2000\n")
        f.write(f"Body with headers:                        {c_body_hdr} / 2000\n")
        f.write(f"Legend Figure 1:                          {c_legend} / 2000\n")
        f.write(f"Body + Headers + Legend + CRLF (worst):   {c_total_worst} / 2000 (SAFE!)\n")

    print("\n=== CHARACTER BUDGET VERIFICATION ===")
    print(f"  Body only (no headers):                 {c_body_nohdr} / 2000")
    print(f"  Body with headers:                      {c_body_hdr} / 2000")
    print(f"  Legend Figure 1:                        {c_legend} / 2000")
    print(f"  Body + Headers + Legend + CRLF (worst): {c_total_worst} / 2000  [ALL STRICTLY <= 2000!]")
    print(f"\nSaved portal package to: {out_txt}")


def main():
    with open(config.OUTPUT_DIR / "flow_counts.json", "r", encoding="utf-8") as f:
        flow = json.load(f)
    with open(config.OUTPUT_DIR / "tte_results_summary_v3.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    build_figure_jpg(res)
    build_portal_text(flow, res)


if __name__ == "__main__":
    main()
