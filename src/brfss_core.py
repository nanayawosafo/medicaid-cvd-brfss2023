"""
Medicaid expansion x CVD, BRFSS 2023 - survey-weighted exploratory analysis.
Design-based (Taylor linearization) variance using _STSTR strata, _PSU, _LLCPWT.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_parquet("brfss2023_subset.parquet")

# ---------------- Expansion status (as of Jan 1, 2023; KFF) ----------------
NONEXP = {1: "AL", 12: "FL", 13: "GA", 20: "KS", 28: "MS", 37: "NC",
          45: "SC", 46: "SD", 47: "TN", 48: "TX", 55: "WI", 56: "WY"}
df["expansion"] = (~df["_STATE"].isin(NONEXP)).astype(int)

# ---------------- Recodes ----------------
def rec(s, one, zero):
    out = pd.Series(np.nan, index=s.index)
    out[s.isin(one)] = 1
    out[s.isin(zero)] = 0
    return out

df["mi"] = rec(df.CVDINFR4, [1], [2])
df["chd"] = rec(df.CVDCRHD4, [1], [2])
df["stroke"] = rec(df.CVDSTRK3, [1], [2])
df["michd"] = rec(df._MICHD, [1], [2])
anyyes = (df[["mi", "chd", "stroke"]] == 1).any(axis=1)
allno = (df[["mi", "chd", "stroke"]] == 0).all(axis=1)
df["cvd_any"] = np.where(anyyes, 1, np.where(allno, 0, np.nan))
df["checkup"] = rec(df.CHECKUP1, [1], [2, 3, 4, 8])
df["cholchk"] = rec(df._CHOLCH3, [1], [2, 3])
df["persdoc"] = rec(df.PERSDOC3, [1, 2], [3])
df["costbar"] = rec(df.MEDCOST1, [1], [2])
df["uninsured"] = rec(df._HLTHPL1, [2], [1])
df["medicaid"] = np.where(df.PRIMINS1.isin([77, 99]) | df.PRIMINS1.isna(), np.nan,
                          (df.PRIMINS1 == 5).astype(float))

inc_map = {1: "<$25k", 2: "<$25k", 3: "$25k-<50k", 4: "$25k-<50k",
           5: "$50k-<100k", 6: "$100k+", 7: "$100k+", 9: "Missing"}
df["income"] = df._INCOMG1.map(inc_map)
race_map = {1: "White", 2: "Black", 5: "Hispanic", 3: "Other/Multiracial", 4: "Other/Multiracial"}
df["race"] = df._RACEGR3.map(race_map)
df["agegrp"] = df._AGEG5YR.where(df._AGEG5YR.between(1, 13))
df["female"] = rec(df.SEXVAR, [2], [1])
df["diabetes"] = rec(df.DIABETE4, [1], [2, 3, 4])
df["smoke"] = df._SMOKER3.map({1: "Current", 2: "Current", 3: "Former", 4: "Never"})
df["bmi"] = df._BMI5CAT.map({1: "Under", 2: "Normal", 3: "Over", 4: "Obese"})

w = df._LLCPWT.to_numpy(float)
strata = df._STSTR.to_numpy()
psu = df._PSU.to_numpy()

# ---------------- Linearization variance ----------------
_key = pd.MultiIndex.from_arrays([strata, psu])
_psu_codes, _psu_uni = pd.factorize(_key)
_psu_stratum = _psu_uni.get_level_values(0).to_numpy()
_nh = pd.Series(_psu_stratum).value_counts()
N_SINGLETON = int((_nh == 1).sum())


def lin_cov(Z):
    """Design-based covariance of column totals of score matrix Z (n x k)."""
    Z = np.atleast_2d(np.asarray(Z, float).T).T
    Zp = np.zeros((len(_psu_uni), Z.shape[1]))
    np.add.at(Zp, _psu_codes, Z)
    zp = pd.DataFrame(Zp)
    zp["h"] = _psu_stratum
    nh = zp.groupby("h")[0].transform("size").to_numpy()
    grand = Zp.mean(axis=0)
    means = zp.groupby("h").transform("mean").to_numpy().copy()
    # singleton strata: centre on grand mean (like survey.lonely.psu="adjust")
    means[nh == 1] = grand
    D = Zp - means
    f = np.where(nh > 1, nh / (nh - 1), 1.0)[:, None]
    return (D * f).T @ D


def prop_scores(y, d):
    """Mean of y in domain d, plus linearization scores."""
    m = d & ~np.isnan(y)
    W = w[m].sum()
    p = (w[m] * y[m]).sum() / W
    z = np.zeros(len(y))
    z[m] = w[m] * (y[m] - p) / W
    return p, z


# Standard population for age adjustment: pooled weighted age distribution
age_ok = df.agegrp.notna().to_numpy()
AGES = np.arange(1, 14)
std = np.array([w[age_ok & (df.agegrp.to_numpy() == a)].sum() for a in AGES])
std = std / std.sum()


def adj_scores(y, d):
    """Age-standardized mean of y in domain d, plus scores."""
    p, z = 0.0, np.zeros(len(y))
    ag = df.agegrp.to_numpy()
    for s, a in zip(std, AGES):
        pa, za = prop_scores(y, d & (ag == a))
        p += s * pa
        z += s * za
    return p, z


def compare(var, domain=None, adjust=True):
    y = df[var].to_numpy(float)
    base = np.ones(len(df), bool) if domain is None else domain
    if adjust:
        base = base & age_ok
    fn = adj_scores if adjust else prop_scores
    e = df.expansion.to_numpy() == 1
    p1, z1 = fn(y, base & e)
    p0, z0 = fn(y, base & ~e)
    V = lin_cov(np.column_stack([z1, z0]))
    se1, se0 = np.sqrt(V[0, 0]), np.sqrt(V[1, 1])
    diff = p0 - p1
    se_d = np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    chi2 = (diff / se_d) ** 2
    n = int((base & ~np.isnan(y)).sum())
    return dict(var=var, n=n, exp=p1 * 100, exp_lo=(p1 - 1.96 * se1) * 100, exp_hi=(p1 + 1.96 * se1) * 100,
                non=p0 * 100, non_lo=(p0 - 1.96 * se0) * 100, non_hi=(p0 + 1.96 * se0) * 100,
                gap=diff * 100, gap_lo=(diff - 1.96 * se_d) * 100, gap_hi=(diff + 1.96 * se_d) * 100,
                wald_chi2=chi2, p=stats.chi2.sf(chi2, 1))


# ---------------- Survey logistic regression ----------------
def design_matrix(data, interact=None):
    X = pd.DataFrame({"const": 1.0, "expansion": data.expansion.astype(float)}, index=data.index)
    X = X.join(pd.get_dummies(data.agegrp.astype(int), prefix="age", drop_first=True, dtype=float))
    X["female"] = data.female
    X = X.join(pd.get_dummies(data.race, prefix="race", dtype=float).drop(columns="race_White"))
    X = X.join(pd.get_dummies(data.income, prefix="inc", dtype=float).drop(columns="inc_$100k+"))
    X["diabetes"] = data.diabetes
    X = X.join(pd.get_dummies(data.smoke, prefix="smk", dtype=float).drop(columns="smk_Never"))
    X = X.join(pd.get_dummies(data.bmi, prefix="bmi", dtype=float).drop(columns="bmi_Normal"))
    if interact:
        cols = [c for c in X.columns if c.startswith(interact + "_")]
        for c in cols:
            X[f"expansion:{c}"] = X.expansion * X[c]
    return X


def svy_logit(outcome, interact=None):
    covs = ["agegrp", "female", "race", "income", "diabetes", "smoke", "bmi", outcome]
    m = df[covs].notna().all(axis=1).to_numpy()
    data = df[m]
    X = design_matrix(data, interact).to_numpy(float)
    cols = design_matrix(data.head(200), interact).columns if False else design_matrix(data, interact).columns
    y = data[outcome].to_numpy(float)
    ww = w[m]
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-X @ beta))
        H = (X * (ww * mu * (1 - mu))[:, None]).T @ X
        g = X.T @ (ww * (y - mu))
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    mu = 1 / (1 + np.exp(-X @ beta))
    H = (X * (ww * mu * (1 - mu))[:, None]).T @ X
    U = np.zeros((len(df), X.shape[1]))
    U[m] = X * (ww * (y - mu))[:, None]
    Binv = np.linalg.inv(H)
    V = Binv @ lin_cov(U) @ Binv
    return pd.Series(beta, index=cols), pd.DataFrame(V, index=cols, columns=cols), int(m.sum())


def or_row(b, V, terms, label):
    L = pd.Series(0.0, index=b.index)
    for t in terms:
        L[t] = 1
    est = L @ b
    se = np.sqrt(L @ V @ L)
    return dict(term=label, OR=np.exp(est), lo=np.exp(est - 1.96 * se), hi=np.exp(est + 1.96 * se),
                p=2 * stats.norm.sf(abs(est / se)))


if __name__ == "__main__":
    out = {"n_total": len(df), "n_singleton_strata": N_SINGLETON}
    outcomes = ["cvd_any", "michd", "mi", "chd", "stroke", "checkup", "cholchk", "persdoc", "costbar",
                "uninsured", "medicaid"]
    rows = []
    for v in outcomes:
        for adj in (False, True):
            r = compare(v, adjust=adj)
            r["age_adjusted"] = adj
            rows.append(r)
    overall = pd.DataFrame(rows)
    overall.to_csv("results_overall.csv", index=False)
    pd.set_option("display.width", 200)
    print(overall.round(2).to_string())

    # Subgroup gaps (age-adjusted)
    sub = []
    for grp in ["income", "race"]:
        for level in df[grp].dropna().unique():
            if level == "Missing":
                continue
            d = (df[grp] == level).to_numpy()
            for v in ["cvd_any", "cholchk", "checkup", "costbar", "uninsured"]:
                r = compare(v, domain=d, adjust=True)
                r.update(group=grp, level=level)
                sub.append(r)
    sub = pd.DataFrame(sub)
    sub.to_csv("results_subgroups.csv", index=False)
    print(sub[["group", "level", "var", "n", "exp", "non", "gap", "gap_lo", "gap_hi", "p"]].round(2).to_string())

    # Adjusted models
    mods = []
    for v in ["cvd_any", "michd", "stroke", "cholchk", "checkup", "persdoc", "costbar"]:
        b, V, n = svy_logit(v)
        r = or_row(b, V, ["expansion"], "expansion (all adults)")
        r.update(outcome=v, n=n, model="main")
        mods.append(r)
        for inter, levels in [("inc", ["<$25k", "$25k-<50k", "$50k-<100k", "$100k+"]),
                              ("race", ["White", "Black", "Hispanic", "Other/Multiracial"])]:
            b2, V2, n2 = svy_logit(v, interact=inter)
            iterms = [c for c in b2.index if c.startswith("expansion:")]
            bi = b2[iterms].to_numpy()
            Vi = V2.loc[iterms, iterms].to_numpy()
            wchi = float(bi @ np.linalg.solve(Vi, bi))
            p_int = stats.chi2.sf(wchi, len(iterms))
            for lv in levels:
                t = f"expansion:{inter}_{lv}"
                terms = ["expansion"] + ([t] if t in b2.index else [])
                r = or_row(b2, V2, terms, f"expansion | {inter}={lv}")
                r.update(outcome=v, n=n2, model=f"x{inter}", p_interaction=p_int, wald_int=wchi)
                mods.append(r)
    mods = pd.DataFrame(mods)
    mods.to_csv("results_models.csv", index=False)
    print(mods.round(3).to_string())
    json.dump(out, open("meta.json", "w"))
    print(out)
