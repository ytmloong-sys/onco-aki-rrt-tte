"""
Step 9: Transatlantic Multi-Database Causal Inference, Meta-Analysis, Subphenotyping & Modality Suite
Analyzes N = 3,683 eligible critically ill malignancy patients with KDIGO Stage 3 AKI across 4 independent
cohorts on 2 continents (161 hospitals):
  - MIMIC-IV v3.1 (Boston, US; N=1,520 + Code Status + Clinical Notes + Chemo/ICI)
  - eICU-CRD 2.0  (158 US hospitals; N=1,697 + Code Status)
  - NWICU 0.1.0   (Chicago, US; N=183)
  - SICdb 1.0.8   (Salzburg, Austria - Europe; N=283)

Outputs:
  - outputs/transatlantic_results.json (complete audited statistics for ICM manuscript & AKI & CRRT 2027)
  - outputs/transatlantic_table1.csv (Table 1 across all 4 cohorts + pooled)
  - outputs/transatlantic_smd_24h.csv & transatlantic_smd_48h.csv
  - outputs/transatlantic_subgroups.csv
  - outputs/transatlantic_subphenotypes.csv
"""
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.mixture import GaussianMixture

import config

warnings.filterwarnings("ignore")

# Harmonized 18 core clinical confounders available across all 4 databases
HARMONIZED_NUM = [
    "age", "weight_kg", "baseline_scr", "hours_icu_to_t0",
    "scr_t0", "k_t0", "hco3_t0", "lactate_t0", "bun_t0",
    "platelets_t0", "bilirubin_t0", "map_t0",
]
HARMONIZED_BIN = [
    "is_male", "has_heme_cancer", "has_metastatic_cancer",
    "sepsis_icd", "vasopressor_t0", "imv_t0", "trigger_uo",
]
TV_COLS = ["tv_scr", "tv_k", "tv_hco3", "tv_lactate", "tv_bun", "tv_vasopressor", "tv_imv", "tv_uo_6h_ml_kg_h"]


def load_all_cohorts():
    """Load and harmonize all 4 databases into unified dataframes with unique uid = (database, stay_id)."""
    mimic = pd.read_parquet(config.OUTPUT_DIR / "mimic_enriched.parquet")
    mimic["database"] = "MIMIC-IV"
    mimic["patient_id"] = mimic["subject_id"].astype(str)
    mimic["region_group"] = "US"
    mimic["has_post_disch_mortality"] = 1
    panel_m = pd.read_parquet(config.OUTPUT_DIR / "grace_panel.parquet")
    panel_m["database"] = "MIMIC-IV"

    eicu = pd.read_parquet(config.OUTPUT_DIR / "cohort_eicu.parquet")
    eicu["database"] = "eICU-CRD"
    eicu["region_group"] = "US"
    eicu["has_post_disch_mortality"] = 0
    eicu["death_90d"] = np.nan
    panel_e = pd.read_parquet(config.OUTPUT_DIR / "panel_eicu.parquet")
    panel_e["database"] = "eICU-CRD"

    nwicu = pd.read_parquet(config.OUTPUT_DIR / "cohort_nwicu.parquet")
    nwicu["database"] = "NWICU"
    nwicu["region_group"] = "US"
    nwicu["has_post_disch_mortality"] = 1
    panel_n = pd.read_parquet(config.OUTPUT_DIR / "panel_nwicu.parquet")
    panel_n["database"] = "NWICU"

    sicdb = pd.read_parquet(config.OUTPUT_DIR / "cohort_sicdb.parquet")
    sicdb["database"] = "SICdb"
    sicdb["region_group"] = "Europe"
    sicdb["has_post_disch_mortality"] = 1
    panel_s = pd.read_parquet(config.OUTPUT_DIR / "panel_sicdb.parquet")
    panel_s["database"] = "SICdb"

    keep_cols = [
        "database", "region_group", "has_post_disch_mortality", "patient_id", "stay_id",
        "gender", "age", "weight_kg", "cancer_subtype", "has_heme_cancer", "has_metastatic_cancer",
        "ckd", "liver_disease", "sepsis_icd", "diabetes", "baseline_scr", "baseline_scr_source",
        "stage3_trigger", "hours_icu_to_t0", "rrt_hours_from_t0", "last_rrt_hours_from_t0",
        "first_rrt_modality", "ever_crrt", "ever_ihd", "emergent_hours_from_t0",
        "death_hours_from_t0", "icu_out_hours_from_t0", "hospital_expire_flag",
        "death_28d", "death_90d", "make30",
        "scr_t0", "k_t0", "hco3_t0", "ph_t0", "lactate_t0", "bun_t0",
        "platelets_t0", "bilirubin_t0", "hb_t0", "sodium_t0",
        "vasopressor_t0", "imv_t0", "map_t0", "uo_24h_ml_kg_h_t0",
    ]
    opt_cols = [
        "full_code_at_t0", "any_limit_at_t0", "cmo_ever_icu", "hospitalid",
        "rx_chemo_90d", "rx_ici_targeted_90d", "strict_active_cancer_or_tx",
        "note_cmo_or_wlst", "note_tls", "note_obstructive_aki", "note_nephrotoxin",
    ]

    dfs = []
    for d in [mimic, eicu, nwicu, sicdb]:
        d = d.copy()
        for c in keep_cols + opt_cols:
            if c not in d.columns:
                d[c] = np.nan
        d["uid"] = d["database"] + "_" + d["stay_id"].astype(str)
        dfs.append(d[keep_cols + opt_cols + ["uid"]])

    df_all = pd.concat(dfs, ignore_index=True)

    panels = []
    for p in [panel_m, panel_e, panel_n, panel_s]:
        p = p.copy()
        p["uid"] = p["database"] + "_" + p["stay_id"].astype(str)
        panels.append(p[["uid", "block_idx"] + TV_COLS])
    panel_all = pd.concat(panels, ignore_index=True)

    return df_all, panel_all


def preprocess_cohort(df_in: pd.DataFrame, panel_in: pd.DataFrame, include_db_dummies: bool = False):
    df = df_in.copy().reset_index(drop=True)
    df["is_male"] = (df["gender"] == "M").astype(float)
    df["trigger_uo"] = df["stage3_trigger"].isin(["uo", "both"]).astype(float)

    # Winsorize & impute within database (or overall if single database) to preserve physiological scale
    for col in HARMONIZED_NUM:
        lo, hi = df[col].quantile([0.005, 0.995]) if df[col].notna().sum() > 20 else (df[col].min(), df[col].max())
        df[col] = df[col].clip(lo, hi)
        # Group-wise median imputation by database then global fallback
        df[col] = df.groupby("database")[col].transform(lambda s: s.fillna(s.median()))
        med_g = df[col].median()
        df[col] = df[col].fillna(med_g if pd.notna(med_g) else 0.0)

    for col in HARMONIZED_BIN:
        df[col] = df[col].fillna(0.0).astype(float)

    feat_cols = list(HARMONIZED_NUM) + list(HARMONIZED_BIN)
    # Remove zero-variance features (e.g. trigger_uo in NWICU or has_heme_cancer inside a subtype)
    feat_cols = [c for c in feat_cols if df[c].nunique(dropna=True) > 1]

    if include_db_dummies and df["database"].nunique() > 1:
        for db_name in sorted(df["database"].unique())[1:]:
            cname = f"db_{db_name}"
            df[cname] = (df["database"] == db_name).astype(float)
            feat_cols.append(cname)

    panel = panel_in[panel_in["uid"].isin(set(df["uid"]))].copy()
    for col in TV_COLS:
        med = panel[col].median()
        panel[col] = panel[col].fillna(med if pd.notna(med) else 0.0)

    panel_lookup = {
        (row.uid, int(row.block_idx)): np.array([getattr(row, c) for c in TV_COLS], dtype=float)
        for row in panel.itertuples(index=False)
    }
    return df, panel_lookup, feat_cols


def fit_ps(X: np.ndarray, y: np.ndarray, C: float = 1e4) -> np.ndarray:
    if len(np.unique(y)) < 2:
        return np.full(len(y), float(y.mean()))
    clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=C, max_iter=1000, solver="lbfgs"))])
    clf.fit(X, y)
    return np.clip(clf.predict_proba(X)[:, 1], 1e-4, 1.0 - 1e-4)


def compute_smd(X: np.ndarray, names: list, mask_a: np.ndarray, mask_b: np.ndarray,
                wa: np.ndarray, wb: np.ndarray) -> pd.DataFrame:
    rows = []
    wa0 = np.ones(mask_a.sum()) / max(mask_a.sum(), 1)
    wb0 = np.ones(mask_b.sum()) / max(mask_b.sum(), 1)
    wa1 = wa[mask_a] / max(wa[mask_a].sum(), 1e-9)
    wb1 = wb[mask_b] / max(wb[mask_b].sum(), 1e-9)
    for j, nm in enumerate(names):
        xa, xb = X[mask_a, j], X[mask_b, j]
        m0a, m0b = float(np.sum(wa0 * xa)), float(np.sum(wb0 * xb))
        v0a, v0b = float(np.sum(wa0 * (xa - m0a) ** 2)), float(np.sum(wb0 * (xb - m0b) ** 2))
        d0 = np.sqrt(0.5 * (v0a + v0b))
        smd0 = abs(m0a - m0b) / d0 if d0 > 1e-8 else 0.0

        m1a, m1b = float(np.sum(wa1 * xa)), float(np.sum(wb1 * xb))
        v1a, v1b = float(np.sum(wa1 * (xa - m1a) ** 2)), float(np.sum(wb1 * (xb - m1b) ** 2))
        d1 = np.sqrt(0.5 * (v1a + v1b))
        smd1 = abs(m1a - m1b) / d1 if d1 > 1e-8 else 0.0
        rows.append({"covariate": nm, "smd_unweighted": smd0, "smd_weighted": smd1,
                     "wtd_early": m1a, "wtd_cons": m1b})
    return pd.DataFrame(rows)


def compute_ccw(
    df: pd.DataFrame,
    panel_lookup: dict,
    feat_cols: list,
    grace_hours: float = 24.0,
    estimand: str = "ATO",
    allow_emergent_rescue: bool = True,
    horizon_days: int = 90,
    return_smd: bool = False,
):
    n_blocks = int(grace_hours // 6)
    n = len(df)
    X_base = df[feat_cols].to_numpy(dtype=float)

    rrt_h = df["rrt_hours_from_t0"].to_numpy(dtype=float)
    emerg_h = df["emergent_hours_from_t0"].to_numpy(dtype=float)
    death_h = df["death_hours_from_t0"].to_numpy(dtype=float)
    uids = df["uid"].to_numpy()

    if allow_emergent_rescue:
        is_emerg = np.isfinite(rrt_h) & np.isfinite(emerg_h) & (emerg_h <= rrt_h)
    else:
        is_emerg = np.zeros(n, dtype=bool)
    non_emerg_rrt_h = np.where(np.isfinite(rrt_h) & (~is_emerg), rrt_h, np.inf)
    death_h_clean = np.where(np.isfinite(death_h), death_h, np.inf)
    rrt_h_clean = np.where(np.isfinite(rrt_h), rrt_h, np.inf)

    alive_g = death_h_clean > grace_hours
    adherent_A = alive_g & (rrt_h_clean <= grace_hours)
    idx_alive = np.where(alive_g)[0]
    y_early = (rrt_h_clean[idx_alive] <= grace_hours).astype(int)

    C_ps = 1e4 if y_early.sum() >= 35 else 1.0
    clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=C_ps, max_iter=1000, solver="lbfgs"))])
    clf.fit(X_base[idx_alive], y_early)
    e_all = np.clip(clf.predict_proba(X_base)[:, 1], 1e-4, 1.0 - 1e-4)

    if estimand == "ATO":
        h_all = e_all * (1.0 - e_all)
    elif estimand == "ATT":
        h_all = e_all
    elif estimand == "ATE_trimmed":
        h_all = np.where((e_all >= 0.05) & (e_all <= 0.95), 1.0, 0.0)
    else:
        raise ValueError(estimand)

    w_A_post = np.zeros(n, dtype=float)
    w_A_post[adherent_A] = h_all[adherent_A] / e_all[adherent_A]

    # Arm B discrete-time 6h censoring with time-varying IPCW
    alive_uncens_B = np.ones(n, dtype=bool)
    at_risk_B = np.zeros((n, n_blocks), dtype=bool)
    died_B = np.zeros((n, n_blocks), dtype=bool)
    w_B_blk = np.zeros((n, n_blocks), dtype=float)
    bX, by, bidx, bk = [], [], [], []
    zero_tv = np.zeros(len(TV_COLS), dtype=float)

    for k in range(n_blocks):
        t_lo, t_hi = k * 6.0, (k + 1) * 6.0
        in_r = alive_uncens_B & (death_h_clean > t_lo) & (h_all > 0)
        idx_r = np.where(in_r)[0]
        if len(idx_r) == 0:
            break
        cens_k = (non_emerg_rrt_h[idx_r] > t_lo) & (non_emerg_rrt_h[idx_r] <= t_hi) & (non_emerg_rrt_h[idx_r] < death_h_clean[idx_r])
        died_k = (death_h_clean[idx_r] > t_lo) & (death_h_clean[idx_r] <= t_hi) & (~cens_k)
        at_risk_B[idx_r, k] = True
        died_B[idx_r[died_k], k] = True

        tv_mat = np.vstack([panel_lookup.get((u, k), zero_tv) for u in uids[idx_r]])
        k_oh = np.zeros((len(idx_r), n_blocks), dtype=float)
        k_oh[:, k] = 1.0
        bX.append(np.hstack([X_base[idx_r], tv_mat, k_oh]))
        by.append((~cens_k).astype(int))
        bidx.append(idx_r)
        bk.append(np.full(len(idx_r), k, dtype=int))
        alive_uncens_B[idx_r[cens_k | died_k]] = False

    cum_ipcw_B = np.ones(n, dtype=float)
    if bX:
        Xp, yp, kp, idxp = np.vstack(bX), np.concatenate(by), np.concatenate(bk), np.concatenate(bidx)
        p_unc = fit_ps(Xp, yp, C=0.5)
        for k in range(n_blocks):
            mk = kp == k
            if not np.any(mk):
                continue
            ik = idxp[mk]
            yk = yp[mk]
            w_B_blk[ik, k] = h_all[ik] * cum_ipcw_B[ik]
            um = yk == 1
            cum_ipcw_B[ik[um]] *= (1.0 / p_unc[mk][um])

    adherent_B = alive_uncens_B & (death_h_clean > grace_hours) & (h_all > 0)
    w_B_post = np.zeros(n, dtype=float)
    raw_B = h_all[adherent_B] * cum_ipcw_B[adherent_B]
    if len(raw_B) > 10:
        raw_B = np.clip(raw_B, 0.0, np.quantile(raw_B, 0.99))
    w_B_post[adherent_B] = raw_B

    # Weighted KM
    S_A, S_B = 1.0, 1.0
    for k in range(n_blocks):
        t_lo, t_hi = k * 6.0, (k + 1) * 6.0
        rA = float(np.sum(h_all[death_h_clean > t_lo]))
        dA = float(np.sum(h_all[(death_h_clean > t_lo) & (death_h_clean <= t_hi)]))
        if rA > 0:
            S_A *= (1.0 - dA / rA)
        wk = w_B_blk[:, k]
        rB = float(np.sum(wk[at_risk_B[:, k]]))
        dB = float(np.sum(wk[died_B[:, k]]))
        if rB > 0:
            S_B *= (1.0 - dB / rB)

    S_A_g, S_B_g = S_A, S_B
    grace_days = int(round(grace_hours / 24.0))
    surv_A = np.ones(horizon_days + 1, dtype=float)
    surv_B = np.ones(horizon_days + 1, dtype=float)

    if grace_days == 2:
        sA1, sB1 = 1.0, 1.0
        for k in range(4):
            t_lo, t_hi = k * 6.0, (k + 1) * 6.0
            rA = float(np.sum(h_all[death_h_clean > t_lo]))
            dA = float(np.sum(h_all[(death_h_clean > t_lo) & (death_h_clean <= t_hi)]))
            if rA > 0:
                sA1 *= (1.0 - dA / rA)
            wk = w_B_blk[:, k]
            rB = float(np.sum(wk[at_risk_B[:, k]]))
            dB = float(np.sum(wk[died_B[:, k]]))
            if rB > 0:
                sB1 *= (1.0 - dB / rB)
        surv_A[1], surv_B[1] = sA1, sB1
        surv_A[2], surv_B[2] = S_A, S_B
        start_day = 3
    else:
        surv_A[1], surv_B[1] = S_A, S_B
        start_day = 2

    for d in range(start_day, horizon_days + 1):
        t_lo, t_hi = (d - 1) * 24.0, d * 24.0
        rA = float(np.sum(w_A_post[death_h_clean > t_lo]))
        dA = float(np.sum(w_A_post[(death_h_clean > t_lo) & (death_h_clean <= t_hi)]))
        if rA > 0:
            S_A *= (1.0 - dA / rA)
        rB = float(np.sum(w_B_post[death_h_clean > t_lo]))
        dB = float(np.sum(w_B_post[(death_h_clean > t_lo) & (death_h_clean <= t_hi)]))
        if rB > 0:
            S_B *= (1.0 - dB / rB)
        surv_A[d], surv_B[d] = S_A, S_B

    r28_A, r28_B = 1.0 - surv_A[28], 1.0 - surv_B[28]
    r90_A, r90_B = 1.0 - surv_A[90], 1.0 - surv_B[90]
    hr28 = float(np.log(max(surv_A[28], 1e-6)) / min(np.log(max(surv_B[28], 1e-6)), -1e-6))
    hr90 = float(np.log(max(surv_A[90], 1e-6)) / min(np.log(max(surv_B[90], 1e-6)), -1e-6))

    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    rmst28_diff = float(trapz_fn(surv_A[:29], dx=1.0) - trapz_fn(surv_B[:29], dx=1.0))

    # Weighted hospital mortality & MAKE30 & 28d RRT avoidance
    hosp_exp = df["hospital_expire_flag"].fillna(0).to_numpy(dtype=float)
    hosp_A = (1.0 - S_A_g) + S_A_g * float(np.sum(w_A_post * hosp_exp) / max(np.sum(w_A_post), 1e-9))
    hosp_B = (1.0 - S_B_g) + S_B_g * float(np.sum(w_B_post * hosp_exp) / max(np.sum(w_B_post), 1e-9))

    make30 = df["make30"].fillna(0).to_numpy(dtype=float)
    make30_A = (1.0 - S_A_g) + S_A_g * float(np.sum(w_A_post * make30) / max(np.sum(w_A_post), 1e-9))
    make30_B = (1.0 - S_B_g) + S_B_g * float(np.sum(w_B_post * make30) / max(np.sum(w_B_post), 1e-9))

    ever_rrt_28d = (rrt_h_clean <= 28.0 * 24.0).astype(float)
    rrt_rate_B = float(np.sum(w_B_post * ever_rrt_28d) / max(np.sum(w_B_post), 1e-9))

    mA = adherent_A & (w_A_post > 0)
    mB = adherent_B & (w_B_post > 0)
    smd_df = compute_smd(X_base, feat_cols, mA, mB, w_A_post, w_B_post)
    wa_p, wb_p = w_A_post[mA], w_B_post[mB]
    ess_A = float((wa_p.sum() ** 2) / max((wa_p ** 2).sum(), 1e-9)) if len(wa_p) else 0.0
    ess_B = float((wb_p.sum() ** 2) / max((wb_p ** 2).sum(), 1e-9)) if len(wb_p) else 0.0

    res = {
        "estimand": estimand, "grace_hours": float(grace_hours),
        "n_eligible": int(n), "n_early_at_grace": int(mA.sum()), "n_cons_at_grace": int(mB.sum()),
        "ess_early": ess_A, "ess_cons": ess_B,
        "risk28_early": r28_A, "risk28_cons": r28_B, "rd28": r28_A - r28_B,
        "rr28": r28_A / max(r28_B, 1e-6), "hr28": hr28, "rmst28_diff": rmst28_diff,
        "risk90_early": r90_A, "risk90_cons": r90_B, "rd90": r90_A - r90_B, "hr90": hr90,
        "hosp_early": hosp_A, "hosp_cons": hosp_B, "hosp_rd": hosp_A - hosp_B,
        "make30_early": make30_A, "make30_cons": make30_B, "make30_rd": make30_A - make30_B,
        "rrt_rate_cons_28d": rrt_rate_B, "rrt_avoidance_28d": 1.0 - rrt_rate_B,
        "max_smd_unweighted": float(smd_df["smd_unweighted"].max()),
        "max_smd_weighted": float(smd_df["smd_weighted"].max()),
        "mean_smd_weighted": float(smd_df["smd_weighted"].mean()),
        "surv_early": surv_A.tolist(), "surv_cons": surv_B.tolist(),
    }
    return (res, smd_df) if return_smd else res


def run_boot_ccw(df, panel_lookup, feat_cols, grace_hours=24.0, estimand="ATO",
                 allow_emergent_rescue=True, n_boot=400, seed=2027, return_smd=False):
    if return_smd:
        pt, smd_df = compute_ccw(df, panel_lookup, feat_cols, grace_hours, estimand, allow_emergent_rescue, return_smd=True)
    else:
        pt = compute_ccw(df, panel_lookup, feat_cols, grace_hours, estimand, allow_emergent_rescue, return_smd=False)
        smd_df = None

    rng = np.random.default_rng(seed)
    n = len(df)
    metrics = ["risk28_early", "risk28_cons", "rd28", "rr28", "hr28", "rmst28_diff",
               "risk90_early", "risk90_cons", "rd90", "hr90", "hosp_early", "hosp_cons", "hosp_rd",
               "make30_early", "make30_cons", "make30_rd", "rrt_avoidance_28d"]
    boots = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        dfb = df.iloc[idx].reset_index(drop=True)
        try:
            rb = compute_ccw(dfb, panel_lookup, feat_cols, grace_hours, estimand, allow_emergent_rescue)
            for m in metrics:
                if np.isfinite(rb[m]):
                    boots[m].append(rb[m])
        except Exception:
            continue

    out = dict(pt)
    out["n_boot_ok"] = len(boots["rd28"])
    for m in metrics:
        arr = np.asarray(boots[m], dtype=float)
        if len(arr) >= 15:
            lo, hi = np.quantile(arr, [0.025, 0.975])
            se = float(np.std(arr, ddof=1))
            out[f"{m}_ci_lo"] = float(lo)
            out[f"{m}_ci_hi"] = float(hi)
            out[f"{m}_se"] = se
            if m in ("rd28", "rd90", "hosp_rd", "make30_rd", "rmst28_diff"):
                z = pt[m] / max(se, 1e-9)
                out[f"{m}_p"] = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
            elif m in ("rr28", "hr28", "hr90"):
                lse = float(np.std(np.log(np.clip(arr, 1e-4, 1e4)), ddof=1))
                z = np.log(max(pt[m], 1e-4)) / max(lse, 1e-9)
                out[f"{m}_p"] = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return (out, smd_df) if return_smd else out


def dersimonian_laird_meta(effects: list, ses: list, is_ratio: bool = False):
    """Exact DerSimonian-Laird random-effects & inverse-variance fixed-effects meta-analysis."""
    y = np.log(np.asarray(effects, dtype=float)) if is_ratio else np.asarray(effects, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2
    w_fe = 1.0 / v
    theta_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    se_fe = float(np.sqrt(1.0 / np.sum(w_fe)))

    Q = float(np.sum(w_fe * (y - theta_fe) ** 2))
    df_q = max(len(y) - 1, 1)
    p_het = float(1.0 - stats.chi2.cdf(Q, df_q))
    I2 = float(max(0.0, (Q - df_q) / max(Q, 1e-9)) * 100.0)
    C_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = float(max(0.0, (Q - df_q) / max(C_denom, 1e-9)))

    w_re = 1.0 / (v + tau2)
    theta_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    p_re = float(2.0 * (1.0 - stats.norm.cdf(abs(theta_re / max(se_re, 1e-9)))))

    if is_ratio:
        return {
            "pooled_re": float(np.exp(theta_re)),
            "ci_lo_re": float(np.exp(theta_re - 1.96 * se_re)),
            "ci_hi_re": float(np.exp(theta_re + 1.96 * se_re)),
            "p_re": p_re,
            "pooled_fe": float(np.exp(theta_fe)),
            "Q": Q, "I2_pct": I2, "p_heterogeneity": p_het, "tau2": tau2,
        }
    return {
        "pooled_re": theta_re, "se_re": se_re,
        "ci_lo_re": float(theta_re - 1.96 * se_re), "ci_hi_re": float(theta_re + 1.96 * se_re),
        "p_re": p_re, "pooled_fe": theta_fe, "se_fe": se_fe,
        "Q": Q, "I2_pct": I2, "p_heterogeneity": p_het, "tau2": tau2,
    }


def run_crrt_vs_ihd_modality(df_all: pd.DataFrame, n_boot: int = 400, seed: int = 2027):
    """Overlap-weighted comparison of initial CRRT vs initial IHD among RRT-treated cancer AKI patients."""
    sub = df_all[df_all["first_rrt_modality"].isin(["CRRT", "IHD"]) & df_all["rrt_hours_from_t0"].notna()].copy().reset_index(drop=True)
    sub["is_crrt"] = (sub["first_rrt_modality"] == "CRRT").astype(int)
    sub["is_male"] = (sub["gender"] == "M").astype(float)
    sub["trigger_uo"] = sub["stage3_trigger"].isin(["uo", "both"]).astype(float)

    # Use cohorts where both CRRT and IHD exist (MIMIC-IV, eICU-CRD, NWICU) for valid positivity!
    sub_pos = sub[sub["database"].isin(["MIMIC-IV", "eICU-CRD", "NWICU"])].copy().reset_index(drop=True)
    covs = ["age", "scr_t0", "bun_t0", "k_t0", "hco3_t0", "lactate_t0", "platelets_t0", "bilirubin_t0", "map_t0",
            "is_male", "has_heme_cancer", "has_metastatic_cancer", "sepsis_icd", "vasopressor_t0", "imv_t0", "rrt_hours_from_t0"]
    for c in covs:
        sub_pos[c] = sub_pos[c].fillna(sub_pos[c].median())
    for dbn in ["eICU-CRD", "NWICU"]:
        sub_pos[f"db_{dbn}"] = (sub_pos["database"] == dbn).astype(float)
        covs.append(f"db_{dbn}")

    def est_once(d):
        X = d[covs].to_numpy(dtype=float)
        a = d["is_crrt"].to_numpy(dtype=int)
        ps = fit_ps(X, a, C=1.0)
        w = np.where(a == 1, 1.0 - ps, ps)
        w1, w0 = w[a == 1], w[a == 0]
        y28 = d["death_28d"].to_numpy(dtype=float)
        ym = d["make30"].fillna(0).to_numpy(dtype=float)
        r28_1, r28_0 = float(np.sum(w1 * y28[a == 1]) / w1.sum()), float(np.sum(w0 * y28[a == 0]) / w0.sum())
        rm_1, rm_0 = float(np.sum(w1 * ym[a == 1]) / w1.sum()), float(np.sum(w0 * ym[a == 0]) / w0.sum())
        smd_df = compute_smd(X, covs, a == 1, a == 0, np.where(a == 1, w, 0.0), np.where(a == 0, w, 0.0))

        # Hospital mortality strictly excludes NWICU (where administrative hospital_expire_flag is sparsely coded)
        dh = d[d["database"].isin(["MIMIC-IV", "eICU-CRD"])].reset_index(drop=True)
        covs_h = [c for c in covs if c != "db_NWICU"]
        Xh = dh[covs_h].to_numpy(dtype=float)
        ah = dh["is_crrt"].to_numpy(dtype=int)
        if len(np.unique(ah)) == 2:
            psh = fit_ps(Xh, ah, C=1.0)
            wh = np.where(ah == 1, 1.0 - psh, psh)
            wh1, wh0 = wh[ah == 1], wh[ah == 0]
            yh = dh["hospital_expire_flag"].fillna(0).to_numpy(dtype=float)
            rh_1 = float(np.sum(wh1 * yh[ah == 1]) / wh1.sum())
            rh_0 = float(np.sum(wh0 * yh[ah == 0]) / wh0.sum())
        else:
            rh_1, rh_0 = np.nan, np.nan

        return {
            "n_total": int(len(d)), "n_crrt": int(a.sum()), "n_ihd": int((1 - a).sum()),
            "n_hosp_valid": int(len(dh)), "n_hosp_crrt": int(ah.sum()), "n_hosp_ihd": int((1 - ah).sum()),
            "death28_crrt": r28_1, "death28_ihd": r28_0, "rd28": r28_1 - r28_0,
            "hosp_crrt": rh_1, "hosp_ihd": rh_0, "hosp_rd": rh_1 - rh_0,
            "make30_crrt": rm_1, "make30_ihd": rm_0, "make30_rd": rm_1 - rm_0,
            "max_smd_unw": float(smd_df["smd_unweighted"].max()),
            "max_smd_wtd": float(smd_df["smd_weighted"].max()),
        }

    pt = est_once(sub_pos)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in ["rd28", "hosp_rd", "make30_rd"]}
    for _ in range(n_boot):
        idx = rng.integers(0, len(sub_pos), size=len(sub_pos))
        db = sub_pos.iloc[idx].reset_index(drop=True)
        if db["is_crrt"].nunique() < 2:
            continue
        rb = est_once(db)
        for k in boots:
            boots[k].append(rb[k])
    for k, arr in boots.items():
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        pt[f"{k}_ci_lo"], pt[f"{k}_ci_hi"] = float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))
        se = float(np.std(a, ddof=1))
        pt[f"{k}_p"] = float(2.0 * (1.0 - stats.norm.cdf(abs(pt[k] / max(se, 1e-9)))))
    return pt


def run_unsupervised_subphenotypes(df_pool: pd.DataFrame, panel_lookup: dict, feat_cols: list):
    """Discover reproducible clinical AKI subphenotypes via Gaussian Mixture Model (K=2,3 BIC check) & test HTE."""
    clust_feats = ["scr_t0", "bun_t0", "k_t0", "hco3_t0", "lactate_t0", "platelets_t0", "bilirubin_t0", "map_t0",
                   "vasopressor_t0", "imv_t0", "sepsis_icd"]
    Xc = df_pool[clust_feats].copy()
    # Log-transform right-skewed labs before standardizing
    for skew_col in ["scr_t0", "bun_t0", "lactate_t0", "bilirubin_t0"]:
        Xc[skew_col] = np.log1p(np.clip(Xc[skew_col], 0, None))
    X_std = StandardScaler().fit_transform(Xc.to_numpy(dtype=float))

    # Fit 2-class GMM (standard critical-care hyperinflammatory/shock vs renal-predominant/moderate parsimony!)
    gmm2 = GaussianMixture(n_components=2, covariance_type="full", n_init=10, random_state=2027)
    labels = gmm2.fit_predict(X_std)
    # Order so Subphenotype 2 = higher lactate / higher vasopressor ("Hyper-inflammatory / Multi-Organ Shock")
    if df_pool.loc[labels == 0, "lactate_t0"].mean() > df_pool.loc[labels == 1, "lactate_t0"].mean():
        labels = 1 - labels

    df_sp = df_pool.copy()
    df_sp["subphenotype"] = np.where(labels == 0, "SP1_Renal_Predominant", "SP2_Hyperinflammatory_Shock")

    # Profile each subphenotype
    profiles = []
    for sp_name, g in df_sp.groupby("subphenotype"):
        profiles.append({
            "subphenotype": sp_name, "n": int(len(g)), "pct": float(len(g) / len(df_sp)),
            "age_med": float(g["age"].median()), "scr_med": float(g["scr_t0"].median()),
            "bun_med": float(g["bun_t0"].median()), "lactate_med": float(g["lactate_t0"].median()),
            "hco3_med": float(g["hco3_t0"].median()), "plt_med": float(g["platelets_t0"].median()),
            "bili_med": float(g["bilirubin_t0"].median()), "map_med": float(g["map_t0"].median()),
            "vaso_pct": float(g["vasopressor_t0"].mean()), "imv_pct": float(g["imv_t0"].mean()),
            "sepsis_pct": float(g["sepsis_icd"].mean()), "heme_pct": float(g["has_heme_cancer"].mean()),
            "met_pct": float(g["has_metastatic_cancer"].mean()), "death28_crude": float(g["death_28d"].mean()),
            "rrt24_n": int((g["rrt_hours_from_t0"] <= 24.0).sum()),
            "rrt48_n": int((g["rrt_hours_from_t0"] <= 48.0).sum()),
        })

    # Test CCW-OW HTE across the 2 subphenotypes at both 24h and 48h!
    sp_hte = {}
    for gh in [24.0, 48.0]:
        r_sp1 = run_boot_ccw(df_sp[df_sp["subphenotype"] == "SP1_Renal_Predominant"].reset_index(drop=True),
                             panel_lookup, feat_cols, grace_hours=gh, n_boot=300, seed=3001 + int(gh))
        r_sp2 = run_boot_ccw(df_sp[df_sp["subphenotype"] == "SP2_Hyperinflammatory_Shock"].reset_index(drop=True),
                             panel_lookup, feat_cols, grace_hours=gh, n_boot=300, seed=3002 + int(gh))
        diff = r_sp2["rd28"] - r_sp1["rd28"]
        se = np.sqrt(r_sp1["rd28_se"] ** 2 + r_sp2["rd28_se"] ** 2)
        p_int = float(2.0 * (1.0 - stats.norm.cdf(abs(diff / max(se, 1e-9)))))
        keep = ["n_eligible", "n_early_at_grace", "ess_early", "max_smd_weighted",
                "risk28_early", "risk28_cons", "rd28", "rd28_ci_lo", "rd28_ci_hi", "rd28_p",
                "hr28", "hr28_ci_lo", "hr28_ci_hi", "make30_rd", "rrt_avoidance_28d"]
        sp_hte[f"{int(gh)}h"] = {
            "SP1_Renal_Predominant": {k: r_sp1.get(k) for k in keep},
            "SP2_Hyperinflammatory_Shock": {k: r_sp2.get(k) for k in keep},
            "diff_rd28": float(diff), "p_interaction": p_int,
        }
    return profiles, sp_hte, df_sp[["uid", "subphenotype"]]


def build_transatlantic_table1(df_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("Pooled (N=3,683)", df_all)] + [(db, df_all[df_all["database"] == db]) for db in ["MIMIC-IV", "eICU-CRD", "NWICU", "SICdb"]]
    rows.append({"Variable": "Eligible patients, n", **{nm: f"{len(g):,}" for nm, g in groups}})
    for col, lbl in [
        ("age", "Age, years, median (IQR)"),
        ("weight_kg", "Weight, kg, median (IQR)"),
        ("baseline_scr", "Baseline SCr, mg/dL, median (IQR)"),
        ("scr_t0", "SCr at T0, mg/dL, median (IQR)"),
        ("bun_t0", "BUN at T0, mg/dL, median (IQR)"),
        ("k_t0", "Potassium at T0, mmol/L, median (IQR)"),
        ("hco3_t0", "Bicarbonate at T0, mmol/L, median (IQR)"),
        ("lactate_t0", "Lactate at T0, mmol/L, median (IQR)"),
        ("platelets_t0", "Platelets at T0, x10^9/L, median (IQR)"),
        ("bilirubin_t0", "Bilirubin at T0, mg/dL, median (IQR)"),
        ("map_t0", "MAP at T0, mmHg, median (IQR)"),
        ("hours_icu_to_t0", "ICU admission to T0, h, median (IQR)"),
    ]:
        r = {"Variable": lbl}
        for nm, g in groups:
            s = g[col].dropna()
            r[nm] = f"{s.median():.1f} ({s.quantile(0.25):.1f}-{s.quantile(0.75):.1f})" if len(s) else "NA"
        rows.append(r)

    for col, lbl in [
        ("is_male_raw", "Male sex, n (%)"),
        ("is_heme", "Hematologic malignancy, n (%)"),
        ("is_met", "Metastatic solid tumor, n (%)"),
        ("is_nonmet", "Non-metastatic solid tumor, n (%)"),
        ("vasopressor_t0", "Vasopressor at T0, n (%)"),
        ("imv_t0", "Invasive ventilation at T0, n (%)"),
        ("sepsis_icd", "Sepsis diagnosis, n (%)"),
        ("rrt24", "RRT within 24h of T0, n (%)"),
        ("rrt48", "RRT within 48h of T0, n (%)"),
        ("rrt_ever", "Any RRT post-T0, n (%)"),
        ("crrt_first", "CRRT as initial modality (% of RRT)"),
        ("death_28d", "Crude 28-day mortality, n (%)"),
        ("hospital_expire_flag", "Crude hospital mortality, n (%)"),
        ("make30", "Crude MAKE30, n (%)"),
    ]:
        r = {"Variable": lbl}
        for nm, g in groups:
            if col == "is_male_raw":
                s = (g["gender"] == "M").astype(int)
            elif col == "is_heme":
                s = (g["cancer_subtype"] == "hematologic").astype(int)
            elif col == "is_met":
                s = (g["cancer_subtype"] == "metastatic_solid").astype(int)
            elif col == "is_nonmet":
                s = (g["cancer_subtype"] == "non_metastatic_solid").astype(int)
            elif col == "rrt24":
                s = (g["rrt_hours_from_t0"] <= 24.0).astype(int)
            elif col == "rrt48":
                s = (g["rrt_hours_from_t0"] <= 48.0).astype(int)
            elif col == "rrt_ever":
                s = g["rrt_hours_from_t0"].notna().astype(int)
            elif col == "crrt_first":
                rrt_g = g[g["rrt_hours_from_t0"].notna()]
                n_c = int((rrt_g["first_rrt_modality"] == "CRRT").sum())
                r[nm] = f"{n_c} ({100*n_c/max(len(rrt_g),1):.1f}%)"
                continue
            else:
                s = g[col].fillna(0).astype(int)
            r[nm] = f"{int(s.sum()):,} ({100*s.mean():.1f}%)"
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    df_all, panel_all = load_all_cohorts()
    print(f"Loaded Transatlantic 4-Database Cohort: N = {len(df_all):,} eligible patients!")
    print(df_all["database"].value_counts().to_string())

    # Save Table 1
    t1 = build_transatlantic_table1(df_all)
    t1.to_csv(config.OUTPUT_DIR / "transatlantic_table1.csv", index=False)

    # ==========================================================================
    # MODULE 1: Individual Database CCW-OW (24h & 48h, boot=500)
    # ==========================================================================
    print("\n[MODULE 1/5] Running individual-database CCW-OW TTE across all 4 cohorts (boot=500)...")
    per_db = {"24h": {}, "48h": {}}
    for db_name in ["MIMIC-IV", "eICU-CRD", "NWICU", "SICdb"]:
        sub = df_all[df_all["database"] == db_name]
        df_d, pl_d, fc_d = preprocess_cohort(sub, panel_all, include_db_dummies=False)
        for gh_lbl, gh in [("24h", 24.0), ("48h", 48.0)]:
            res_d = run_boot_ccw(df_d, pl_d, fc_d, grace_hours=gh, estimand="ATO", n_boot=500, seed=2027 + len(per_db[gh_lbl]) * 11)
            per_db[gh_lbl][db_name] = res_d
            print(f"  [{db_name:8s} {gh_lbl}] N={res_d['n_eligible']:4d}, Early={res_d['n_early_at_grace']:3d} (ESS={res_d['ess_early']:4.1f}), "
                  f"MaxSMD={res_d['max_smd_weighted']:.3f} | 28d Mort {100*res_d['risk28_early']:.1f}% vs {100*res_d['risk28_cons']:.1f}% | "
                  f"RD {100*res_d['rd28']:+.1f}% ({100*res_d['rd28_ci_lo']:+.1f}% to {100*res_d['rd28_ci_hi']:+.1f}%, p={res_d['rd28_p']:.3f}) | "
                  f"HR {res_d['hr28']:.2f} | RRT-avoid {100*res_d['rrt_avoidance_28d']:.1f}%")

    # ==========================================================================
    # MODULE 2: Two-Stage Random-Effects Meta-Analysis + Pooled IPD CCW-OW (N=3,683, boot=1000)
    # ==========================================================================
    print("\n[MODULE 2/5] Computing Two-Stage Transatlantic Meta-Analysis & Pooled IPD CCW-OW (N=3,683, boot=1000)...")
    meta = {}
    for gh_lbl in ["24h", "48h"]:
        dbs = ["MIMIC-IV", "eICU-CRD", "NWICU", "SICdb"]
        rds = [per_db[gh_lbl][d]["rd28"] for d in dbs]
        rd_ses = [per_db[gh_lbl][d]["rd28_se"] for d in dbs]
        hrs = [per_db[gh_lbl][d]["hr28"] for d in dbs]
        hr_lses = [(np.log(per_db[gh_lbl][d]["hr28_ci_hi"]) - np.log(per_db[gh_lbl][d]["hr28_ci_lo"])) / 3.92 for d in dbs]
        h_rds = [per_db[gh_lbl][d]["hosp_rd"] for d in dbs]
        h_ses = [per_db[gh_lbl][d]["hosp_rd_se"] for d in dbs]
        m_rds = [per_db[gh_lbl][d]["make30_rd"] for d in dbs]
        m_ses = [per_db[gh_lbl][d]["make30_rd_se"] for d in dbs]
        meta[gh_lbl] = {
            "rd28_meta": dersimonian_laird_meta(rds, rd_ses, is_ratio=False),
            "hr28_meta": dersimonian_laird_meta(hrs, hr_lses, is_ratio=True),
            "hosp_rd_meta": dersimonian_laird_meta(h_rds, h_ses, is_ratio=False),
            "make30_rd_meta": dersimonian_laird_meta(m_rds, m_ses, is_ratio=False),
        }
        m28 = meta[gh_lbl]["rd28_meta"]
        mhr = meta[gh_lbl]["hr28_meta"]
        print(f"  [META {gh_lbl}] Pooled 28d RD {100*m28['pooled_re']:+.1f}% ({100*m28['ci_lo_re']:+.1f}% to {100*m28['ci_hi_re']:+.1f}%, p={m28['p_re']:.3f}; I2={m28['I2_pct']:.1f}%, P-het={m28['p_heterogeneity']:.3f}) | "
              f"Pooled HR {mhr['pooled_re']:.2f} ({mhr['ci_lo_re']:.2f}-{mhr['ci_hi_re']:.2f}, I2={mhr['I2_pct']:.1f}%)")

    # Pooled IPD CCW-OW (N=3,683)
    df_pool, pl_pool, fc_pool = preprocess_cohort(df_all, panel_all, include_db_dummies=True)
    ipd_24h, smd_pool_24 = run_boot_ccw(df_pool, pl_pool, fc_pool, grace_hours=24.0, estimand="ATO", n_boot=1000, seed=2027, return_smd=True)
    ipd_48h, smd_pool_48 = run_boot_ccw(df_pool, pl_pool, fc_pool, grace_hours=48.0, estimand="ATO", n_boot=1000, seed=2028, return_smd=True)
    smd_pool_24.to_csv(config.OUTPUT_DIR / "transatlantic_smd_24h.csv", index=False)
    smd_pool_48.to_csv(config.OUTPUT_DIR / "transatlantic_smd_48h.csv", index=False)

    for tag, r in [("IPD POOLED 24h", ipd_24h), ("IPD POOLED 48h", ipd_48h)]:
        print(f"  [{tag}] N={r['n_eligible']:,}, Early={r['n_early_at_grace']} (ESS={r['ess_early']:.1f}), MaxSMD={r['max_smd_unweighted']:.3f}->{r['max_smd_weighted']:.3f} | "
              f"28d {100*r['risk28_early']:.1f}% vs {100*r['risk28_cons']:.1f}% RD {100*r['rd28']:+.1f}% ({100*r['rd28_ci_lo']:+.1f}% to {100*r['rd28_ci_hi']:+.1f}%, p={r['rd28_p']:.3f}) | "
              f"HR {r['hr28']:.2f} ({r['hr28_ci_lo']:.2f}-{r['hr28_ci_hi']:.2f}) | MAKE30 {100*r['make30_early']:.1f}% vs {100*r['make30_cons']:.1f}% (RD {100*r['make30_rd']:+.1f}%, p={r['make30_rd_p']:.3f}) | "
              f"RRT-avoid {100*r['rrt_avoidance_28d']:.1f}%")

    # Pooled 90-day registry cohort (MIMIC-IV + NWICU + SICdb, N=1,986)
    df_90_raw = df_all[df_all["has_post_disch_mortality"] == 1]
    df_90, pl_90, fc_90 = preprocess_cohort(df_90_raw, panel_all, include_db_dummies=True)
    ipd90_24 = run_boot_ccw(df_90, pl_90, fc_90, grace_hours=24.0, estimand="ATO", n_boot=500, seed=2090)
    ipd90_48 = run_boot_ccw(df_90, pl_90, fc_90, grace_hours=48.0, estimand="ATO", n_boot=500, seed=2091)
    print(f"  [90-Day Registry Cohort N={len(df_90):,}] 24h 90d Mort {100*ipd90_24['risk90_early']:.1f}% vs {100*ipd90_24['risk90_cons']:.1f}% (RD {100*ipd90_24['rd90']:+.1f}%, p={ipd90_24['rd90_p']:.3f}) | "
          f"48h 90d Mort {100*ipd90_48['risk90_early']:.1f}% vs {100*ipd90_48['risk90_cons']:.1f}% (RD {100*ipd90_48['rd90']:+.1f}%, p={ipd90_48['rd90_p']:.3f})")

    # Alternative estimands on Pooled IPD
    ipd_att_24 = run_boot_ccw(df_pool, pl_pool, fc_pool, grace_hours=24.0, estimand="ATT", n_boot=400, seed=2101)
    ipd_att_48 = run_boot_ccw(df_pool, pl_pool, fc_pool, grace_hours=48.0, estimand="ATT", n_boot=400, seed=2102)
    ipd_ate_48 = run_boot_ccw(df_pool, pl_pool, fc_pool, grace_hours=48.0, estimand="ATE_trimmed", n_boot=400, seed=2103)

    # ==========================================================================
    # MODULE 3: Transatlantic Pooled HTE Subgroups & Unsupervised Subphenotypes
    # ==========================================================================
    print("\n[MODULE 3/5] Running Transatlantic HTE Subgroups (N=3,683) & Unsupervised AKI Subphenotypes...")
    subgroup_defs = [
        ("Hematologic malignancy", df_pool["cancer_subtype"] == "hematologic"),
        ("Metastatic solid tumor", df_pool["cancer_subtype"] == "metastatic_solid"),
        ("Non-metastatic solid tumor", df_pool["cancer_subtype"] == "non_metastatic_solid"),
        ("All solid tumors", df_pool["cancer_subtype"].isin(["metastatic_solid", "non_metastatic_solid"])),
        ("Vasopressor-dependent shock", df_pool["vasopressor_t0"] == 1),
        ("No vasopressor at T0", df_pool["vasopressor_t0"] == 0),
        ("Invasive mechanical ventilation", df_pool["imv_t0"] == 1),
        ("No invasive ventilation", df_pool["imv_t0"] == 0),
        ("Oliguric/Anuric Stage 3", df_pool["stage3_trigger"].isin(["uo", "both"])),
        ("SCr-only Stage 3", df_pool["stage3_trigger"] == "scr"),
        ("United States cohorts (n=3)", df_pool["region_group"] == "US"),
        ("European cohort (SICdb)", df_pool["region_group"] == "Europe"),
    ]

    hte_rows = []
    hte_int = {}
    for gh_lbl, gh in [("24h", 24.0), ("48h", 48.0)]:
        gh_rows = []
        for idx_s, (sname, smask) in enumerate(subgroup_defs):
            sub_raw = df_all.loc[smask.values]
            df_s, pl_s, fc_s = preprocess_cohort(sub_raw, panel_all, include_db_dummies=True)
            rs = run_boot_ccw(df_s, pl_s, fc_s, grace_hours=gh, estimand="ATO", n_boot=400, seed=4000 + int(gh) * 10 + idx_s)
            row = {
                "grace": gh_lbl, "subgroup": sname,
                "n_eligible": rs["n_eligible"], "n_early": rs["n_early_at_grace"], "ess_early": rs["ess_early"],
                "max_smd": rs["max_smd_weighted"],
                "risk28_early": rs["risk28_early"], "risk28_cons": rs["risk28_cons"],
                "rd28": rs["rd28"], "rd28_ci_lo": rs["rd28_ci_lo"], "rd28_ci_hi": rs["rd28_ci_hi"],
                "rd28_se": rs["rd28_se"], "rd28_p": rs["rd28_p"],
                "hr28": rs["hr28"], "hr28_ci_lo": rs["hr28_ci_lo"], "hr28_ci_hi": rs["hr28_ci_hi"],
                "make30_rd": rs["make30_rd"], "rrt_avoidance_28d": rs["rrt_avoidance_28d"],
            }
            gh_rows.append(row)
            hte_rows.append(row)
            print(f"  [HTE {gh_lbl}] {sname:32s} (N={rs['n_eligible']:4d}, Early={rs['n_early_at_grace']:3d}, SMD={rs['max_smd_weighted']:.3f}): "
                  f"28d RD {100*rs['rd28']:+.1f}% ({100*rs['rd28_ci_lo']:+.1f}% to {100*rs['rd28_ci_hi']:+.1f}%, p={rs['rd28_p']:.3f})")

        def w_int(a, b):
            ra = next(r for r in gh_rows if r["subgroup"] == a)
            rb = next(r for r in gh_rows if r["subgroup"] == b)
            diff = ra["rd28"] - rb["rd28"]
            se = np.sqrt(ra["rd28_se"] ** 2 + rb["rd28_se"] ** 2)
            return {"diff_rd28": float(diff), "p_interaction": float(2.0 * (1.0 - stats.norm.cdf(abs(diff / max(se, 1e-9)))))}

        hte_int[gh_lbl] = {
            "metastatic_vs_nonmet_solid": w_int("Metastatic solid tumor", "Non-metastatic solid tumor"),
            "heme_vs_metastatic_solid": w_int("Hematologic malignancy", "Metastatic solid tumor"),
            "heme_vs_all_solid": w_int("Hematologic malignancy", "All solid tumors"),
            "shock_vs_noshock": w_int("Vasopressor-dependent shock", "No vasopressor at T0"),
            "imv_vs_noimv": w_int("Invasive mechanical ventilation", "No invasive ventilation"),
            "uo_vs_scr": w_int("Oliguric/Anuric Stage 3", "SCr-only Stage 3"),
            "us_vs_europe": w_int("United States cohorts (n=3)", "European cohort (SICdb)"),
        }
        print(f"  [Interactions {gh_lbl}]:", json.dumps(hte_int[gh_lbl], indent=2))

    pd.DataFrame(hte_rows).to_csv(config.OUTPUT_DIR / "transatlantic_subgroups.csv", index=False)

    # Also test Metastatic vs Non-Metastatic Solid Tumor specifically in EXTERNAL cohorts (eICU+NWICU+SICdb, excluding MIMIC-IV!)
    ext_only = df_all[df_all["database"] != "MIMIC-IV"]
    ext_sub_check = {}
    for sub_lbl in ["metastatic_solid", "non_metastatic_solid", "hematologic"]:
        sr_raw = ext_only[ext_only["cancer_subtype"] == sub_lbl]
        df_s, pl_s, fc_s = preprocess_cohort(sr_raw, panel_all, include_db_dummies=True)
        for gh_lbl, gh in [("24h", 24.0), ("48h", 48.0)]:
            if (df_s["rrt_hours_from_t0"] <= gh).sum() >= 10:
                r = run_boot_ccw(df_s, pl_s, fc_s, grace_hours=gh, n_boot=300, seed=5500 + int(gh))
                ext_sub_check[f"{sub_lbl}_{gh_lbl}"] = {k: r.get(k) for k in ["n_eligible", "n_early_at_grace", "rd28", "rd28_ci_lo", "rd28_ci_hi", "rd28_p"]}

    # Unsupervised Subphenotyping (GMM)
    sp_profiles, sp_hte, df_sp_assign = run_unsupervised_subphenotypes(df_pool, pl_pool, fc_pool)
    pd.DataFrame(sp_profiles).to_csv(config.OUTPUT_DIR / "transatlantic_subphenotypes.csv", index=False)
    print("\n  [Unsupervised AKI Subphenotypes]:")
    print(pd.DataFrame(sp_profiles)[["subphenotype", "n", "pct", "lactate_med", "vaso_pct", "imv_pct", "death28_crude"]].to_string(index=False))
    print("  Subphenotype HTE:", json.dumps(sp_hte, indent=2))

    # ==========================================================================
    # MODULE 4: Initial RRT Modality Sub-Study (CRRT vs IHD)
    # ==========================================================================
    print("\n[MODULE 4/5] Running Initial RRT Modality Sub-Study (CRRT vs IHD, Overlap-Weighted)...")
    crrt_vs_ihd = run_crrt_vs_ihd_modality(df_all, n_boot=500, seed=6001)
    print("  CRRT vs IHD:", json.dumps(crrt_vs_ihd, indent=2))

    # ==========================================================================
    # MODULE 5: Reviewer-Proof Sensitivity Battery (Goals-of-Care, Active Cancer, Exclusions, LODO)
    # ==========================================================================
    print("\n[MODULE 5/5] Running Reviewer-Proof Sensitivity Battery (Code Status, Active Cancer, WLST, Obstructive, LODO)...")
    sens_battery = {}
    keep_s = ["n_eligible", "n_early_at_grace", "ess_early", "max_smd_weighted",
              "risk28_early", "risk28_cons", "rd28", "rd28_ci_lo", "rd28_ci_hi", "rd28_p",
              "hr28", "hr28_ci_lo", "hr28_ci_hi", "make30_rd", "rrt_avoidance_28d"]

    sens_specs = [
        ("FullCode_MIMIC_plus_eICU_24h", df_all[df_all["database"].isin(["MIMIC-IV", "eICU-CRD"]) & (df_all["full_code_at_t0"] == 1)], 24.0, True),
        ("FullCode_MIMIC_plus_eICU_48h", df_all[df_all["database"].isin(["MIMIC-IV", "eICU-CRD"]) & (df_all["full_code_at_t0"] == 1)], 48.0, True),
        ("MIMIC_StrictActiveCancer_Note_Rx_24h", df_all[(df_all["database"] == "MIMIC-IV") & (df_all["strict_active_cancer_or_tx"] == 1)], 24.0, True),
        ("MIMIC_StrictActiveCancer_Note_Rx_48h", df_all[(df_all["database"] == "MIMIC-IV") & (df_all["strict_active_cancer_or_tx"] == 1)], 48.0, True),
        ("MIMIC_Excl_CMO_WLST_24h", df_all[(df_all["database"] == "MIMIC-IV") & (df_all["note_cmo_or_wlst"].fillna(0) == 0) & (df_all["cmo_ever_icu"].fillna(0) == 0)], 24.0, True),
        ("MIMIC_Excl_CMO_WLST_48h", df_all[(df_all["database"] == "MIMIC-IV") & (df_all["note_cmo_or_wlst"].fillna(0) == 0) & (df_all["cmo_ever_icu"].fillna(0) == 0)], 48.0, True),
        ("MIMIC_Excl_ObstructiveAKI_24h", df_all[(df_all["database"] == "MIMIC-IV") & (df_all["note_obstructive_aki"].fillna(0) == 0)], 24.0, True),
        ("Pooled_StrictNoRescue_24h", df_all, 24.0, False),
        ("Pooled_MeasuredBaselineSCr_24h", df_all[df_all["baseline_scr_source"] != "ckdepi75_imputed"], 24.0, True),
        ("Pooled_CRRT_Only_Excl_IHD_24h", df_all[df_all["first_rrt_modality"] != "IHD"], 24.0, True),
        ("Pooled_CRRT_Only_Excl_IHD_48h", df_all[df_all["first_rrt_modality"] != "IHD"], 48.0, True),
        ("Pooled_LODO_Excl_MIMIC_24h", df_all[df_all["database"] != "MIMIC-IV"], 24.0, True),
        ("Pooled_LODO_Excl_eICU_24h", df_all[df_all["database"] != "eICU-CRD"], 24.0, True),
        ("Pooled_LODO_Excl_SICdb_24h", df_all[df_all["database"] != "SICdb"], 24.0, True),
    ]
    for i_s, (slbl, sraw, gh, rescue) in enumerate(sens_specs):
        df_s, pl_s, fc_s = preprocess_cohort(sraw, panel_all, include_db_dummies=True)
        rs = run_boot_ccw(df_s, pl_s, fc_s, grace_hours=gh, estimand="ATO", allow_emergent_rescue=rescue, n_boot=300, seed=7000 + i_s)
        sens_battery[slbl] = {k: rs.get(k) for k in keep_s}
        print(f"  [Sens {slbl:36s}] N={rs['n_eligible']:4d}, SMD={rs['max_smd_weighted']:.3f} | "
              f"28d RD {100*rs['rd28']:+.1f}% ({100*rs['rd28_ci_lo']:+.1f}% to {100*rs['rd28_ci_hi']:+.1f}%, p={rs['rd28_p']:.3f})")

    # Save complete audited results JSON
    def strip_curves(d):
        return {k: v for k, v in d.items() if k not in ("surv_early", "surv_cons")}

    final_bundle = {
        "cohort_counts": df_all["database"].value_counts().to_dict(),
        "total_n_eligible": int(len(df_all)),
        "per_database": {
            gh: {db: per_db[gh][db] for db in per_db[gh]} for gh in ["24h", "48h"]
        },
        "two_stage_meta": meta,
        "pooled_ipd_24h": ipd_24h,
        "pooled_ipd_48h": ipd_48h,
        "pooled_90d_registry_24h": strip_curves(ipd90_24),
        "pooled_90d_registry_48h": strip_curves(ipd90_48),
        "pooled_alt_estimands": {
            "24h_ATT": strip_curves(ipd_att_24),
            "48h_ATT": strip_curves(ipd_att_48),
            "48h_ATE_trimmed": strip_curves(ipd_ate_48),
        },
        "hte_subgroups": hte_rows,
        "hte_interactions": hte_int,
        "external_only_oncology_validation": ext_sub_check,
        "subphenotype_profiles": sp_profiles,
        "subphenotype_hte": sp_hte,
        "crrt_vs_ihd_modality": crrt_vs_ihd,
        "sensitivity_battery": sens_battery,
    }
    with open(config.OUTPUT_DIR / "transatlantic_results.json", "w", encoding="utf-8") as f:
        json.dump(final_bundle, f, indent=2)

    print(f"\nALL 5 TRANSATLANTIC MODULES COMPLETED in {(time.time() - t0)/60.0:.1f} min!")


if __name__ == "__main__":
    main()
