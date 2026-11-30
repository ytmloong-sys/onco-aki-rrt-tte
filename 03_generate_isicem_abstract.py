"""
Step 3 (Final): Generate strictly <= 2,000-character ISICEM 2027 Abstract (incl. spaces & CRLF)
from locked 1,000-bootstrap CCW-OW results. Also outputs separate section boxes for easy portal paste.
"""
import json
import config


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def rd_ci(rd: float, lo: float, hi: float) -> str:
    return f"{100.0 * rd:+.1f}% (95% CI {100.0 * lo:+.1f}% to {100.0 * hi:+.1f}%)"


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"={p:.2f}" if p >= 0.10 else f"={p:.3f}"


def main():
    with open(config.OUTPUT_DIR / "flow_counts.json", "r", encoding="utf-8") as f:
        flow = json.load(f)
    with open(config.OUTPUT_DIR / "tte_results_summary_v3.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    p24 = res["primary_24h_ow"]
    p48 = res["primary_48h_ow"]
    subs24 = {r["subgroup"]: r for r in res["subgroups_24h_ow"]}
    int24 = res["interactions_24h_ow"]
    att24 = res["alternative_estimands"]["24h_ATT"]

    heme = subs24["Hematologic malignancy"]
    met = subs24["Metastatic solid tumor"]
    nonmet = subs24["Non-metastatic solid tumor"]
    p_int_met_nonmet = int24["metastatic_vs_nonmet_solid"]["p_interaction"]

    title = (
        "Early versus watchful-waiting renal replacement therapy in critically ill cancer patients "
        "with severe acute kidney injury: a clone-censor-weight target trial emulation"
    )

    intro = (
        "Pivotal trials of renal replacement therapy (RRT) timing in severe acute kidney injury (AKI) "
        "underrepresented patients with malignancy. We emulated a target trial comparing early versus "
        "watchful-waiting RRT initiation in critically ill cancer patients with KDIGO stage 3 AKI."
    )

    methods = (
        "Using MIMIC-IV v3.1, we included adult ICU patients with hematologic or solid malignancies "
        "developing KDIGO stage 3 AKI (time zero, T0), excluding end-stage kidney disease, prior RRT, "
        "and urgent T0 indications (K+>6.0 mmol/L, pH<7.15, or HCO3-<12 mmol/L). In a tilted "
        "clone-censor-weight overlap-weighted target trial, we compared Early RRT (<=24h from T0) "
        "versus Watchful-Waiting (deferral >=24h unless urgent indications arose), adjusting for "
        "22 baseline and 6h time-varying covariates. Primary outcome was 28-day mortality (risk "
        "difference [RD], HR, 1,000-bootstrap 95% CI); secondary outcomes were 90-day mortality, "
        "MAKE30, RRT avoidance, and malignancy-subtype heterogeneity."
    )

    results = (
        f"Among {flow['n_kdigo_stage3_unique_patients']:,} cancer ICU patients with stage 3 AKI, "
        f"{p24['n_eligible']:,} met eligibility (409 hematologic, 619 metastatic solid, 492 non-metastatic solid; "
        f"max SMD {p24['max_abs_smd_unweighted']:.2f} reduced to {p24['max_abs_smd']:.3f}). "
        f"Early vs Watchful-Waiting RRT yielded {pct(p24['risk28_early'])} vs {pct(p24['risk28_cons'])} 28-day mortality "
        f"[RD {rd_ci(p24['rd28'], p24['rd28_ci_lo'], p24['rd28_ci_hi'])}, P{fmt_p(p24['rd28_p'])}; "
        f"HR {p24['hr28']:.2f} ({p24['hr28_ci_lo']:.2f}-{p24['hr28_ci_hi']:.2f})], "
        f"{pct(p24['risk90_early'])} vs {pct(p24['risk90_cons'])} 90-day mortality "
        f"[RD {rd_ci(p24['rd90'], p24['rd90_ci_lo'], p24['rd90_ci_hi'])}], and MAKE30 "
        f"{pct(p24['make30_early'])} vs {pct(p24['make30_cons'])} (P{fmt_p(p24['make30_rd_p'])}). "
        f"Under Watchful-Waiting, {pct(1.0 - p24['rrt_rate_cons_28d'])} avoided RRT through day 28. "
        f"Results held for 48h grace [28-day RD {rd_ci(p48['rd28'], p48['rd28_ci_lo'], p48['rd28_ci_hi'])}; "
        f"{pct(1.0 - p48['rrt_rate_cons_28d'])} RRT avoidance], ATT (RD {100*att24['rd28']:+.1f}%), and sensitivity analyses. "
        f"Exploratory 28-day RDs diverged across metastatic solid ({100*met['rd28']:+.1f}%), non-metastatic solid "
        f"({100*nonmet['rd28']:+.1f}%; P-interaction{fmt_p(p_int_met_nonmet)}), and hematologic malignancies ({100*heme['rd28']:+.1f}%)."
    )

    conclusion = (
        "In critically ill cancer patients with non-urgent stage 3 AKI, early RRT did not improve 28- or "
        "90-day survival versus watchful waiting, which spared ~80% from RRT. Divergent solid-tumor signals "
        "warrant multicenter external validation."
    )

    body_with_headers = (
        f"Introduction: {intro}\n"
        f"Methods: {methods}\n"
        f"Results: {results}\n"
        f"Conclusion: {conclusion}"
    )
    body_without_headers = f"{intro}\n{methods}\n{results}\n{conclusion}"

    chars_with_headers = len(body_with_headers)
    chars_with_crlf = len(body_with_headers.replace("\n", "\r\n"))
    chars_without_headers = len(body_without_headers)

    assert chars_with_crlf <= 2000, f"Exceeds 2000 chars with CRLF: {chars_with_crlf}"

    out_path = config.OUTPUT_DIR / "ISICEM_2027_abstract_FINAL.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"TITLE ({len(title)} chars):\n{title}\n\n")
        f.write(f"ABSTRACT BODY (with headers: {chars_with_headers} chars / {chars_with_crlf} w/ CRLF; without headers: {chars_without_headers} chars; limit: 2000):\n")
        f.write(body_with_headers + "\n")

    print("=" * 76)
    print(f"TITLE ({len(title)} chars):\n{title}\n")
    print(f"CHARACTER AUDIT: with headers={chars_with_headers} (CRLF={chars_with_crlf}) / 2000 | without headers={chars_without_headers}")
    print("-" * 76)
    print(body_with_headers)
    print("=" * 76)
    print(f"VERIFIED & SAVED: {out_path}")


if __name__ == "__main__":
    main()
