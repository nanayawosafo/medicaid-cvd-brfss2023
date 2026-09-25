"""
ml_models.py - Logistic regression vs random forest vs XGBoost, with SHAP.
BRFSS 2023, Medicaid expansion x CVD / access to care.
Survey weights (_LLCPWT, normalized) are used as sample weights for training
and for weighted evaluation metrics. 5-fold stratified cross-validation.
"""
import json
import sys
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
import brfss_core as A  # recodes + expansion flag

df = A.df.copy()
df["w"] = A.w
REGION = {  # Census regions
    "Northeast": [9, 23, 25, 33, 34, 36, 42, 44, 50],
    "Midwest": [17, 18, 19, 20, 26, 27, 29, 31, 38, 39, 46, 55],
    "South": [1, 5, 10, 11, 12, 13, 21, 22, 24, 28, 37, 40, 45, 47, 48, 51, 54],
    "West": [2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56],
}
df["region"] = None
for r, fips in REGION.items():
    df.loc[df._STATE.isin(fips), "region"] = r
df["bmi"] = df.bmi.fillna("Missing")


def features(d):
    X = pd.DataFrame(index=d.index)
    X["Medicaid expansion state"] = d.expansion
    X["Age group (18-24 ... 80+)"] = d.agegrp
    X["Female"] = d.female
    for lv in ["Black", "Hispanic", "Other/Multiracial"]:
        X[f"Race: {lv}"] = (d.race == lv).astype(int)
    for lv in ["<$25k", "$25k-<50k", "$50k-<100k", "Missing"]:
        X[f"Income: {lv.replace('<', 'under ')}"] = (d.income == lv).astype(int)
    X["Diabetes"] = d.diabetes
    X["Smoking: current"] = (d.smoke == "Current").astype(int)
    X["Smoking: former"] = (d.smoke == "Former").astype(int)
    for lv in ["Under", "Over", "Obese", "Missing"]:
        X[f"BMI: {lv}"] = (d.bmi == lv).astype(int)
    X["Uninsured"] = d.uninsured
    X["Medicaid primary insurance"] = d.medicaid
    for lv in ["Midwest", "South", "West"]:
        X[f"Region: {lv}"] = (d.region == lv).astype(int)
    return X.astype(float)


def weighted_calibration(y, p, w, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "w": w, "q": q})
    g = t.groupby("q").apply(lambda s: pd.Series({
        "pred": np.average(s.p, weights=s.w), "obs": np.average(s.y, weights=s.w)}))
    return g


def run(outcome, label):
    need = ["agegrp", "female", "race", "diabetes", "smoke", "uninsured", "medicaid", outcome]
    d = df[df[need].notna().all(axis=1)].reset_index(drop=True)
    X = features(d)
    y = d[outcome].to_numpy(int)
    w = (d.w / d.w.mean()).to_numpy()
    print(f"\n=== {label}: n={len(d):,}, weighted prevalence={np.average(y, weights=w):.3%} ===", flush=True)

    models = {
        "Logistic regression": lambda: LogisticRegression(max_iter=2000, C=1.0),
        "Random forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=50, max_features="sqrt",
                                                        max_samples=0.5, n_jobs=-1, random_state=42),
        "XGBoost": lambda: xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                                             colsample_bytree=0.8, min_child_weight=20, tree_method="hist",
                                             eval_metric="logloss", n_jobs=-1, random_state=42),
    }
    oof = {m: np.zeros(len(y)) for m in models}
    fold_auc = {m: [] for m in models}
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(skf.split(X, y), 1):
        for m, make in models.items():
            t0 = time.time()
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            if m == "Logistic regression":
                sc = StandardScaler().fit(Xtr)
                Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
            clf = make().fit(Xtr, y[tr], sample_weight=w[tr])
            p = clf.predict_proba(Xte)[:, 1]
            oof[m][te] = p
            fold_auc[m].append(roc_auc_score(y[te], p, sample_weight=w[te]))
            print(f"  fold {k} {m:20s} AUC={fold_auc[m][-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for m in models:
        rows.append(dict(outcome=label, model=m, n=len(y),
                         auc_mean=np.mean(fold_auc[m]), auc_sd=np.std(fold_auc[m], ddof=1),
                         pr_auc=average_precision_score(y, oof[m], sample_weight=w),
                         brier=brier_score_loss(y, oof[m], sample_weight=w)))
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(), flush=True)

    # ROC + calibration figure
    colors = {"Logistic regression": "#8A9BAE", "Random forest": "#1F3A5F", "XGBoost": "#D9772B"}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for m in models:
        fpr, tpr, _ = roc_curve(y, oof[m], sample_weight=w)
        ax[0].plot(fpr, tpr, color=colors[m], lw=1.6, label=f"{m} (AUC {res.set_index('model').auc_mean[m]:.3f})")
        cal = weighted_calibration(y, oof[m], w)
        ax[1].plot(cal.pred, cal.obs, "o-", color=colors[m], ms=4, lw=1.3, label=m)
    ax[0].plot([0, 1], [0, 1], ":", color="#999")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC: {label}")
    ax[0].legend(fontsize=7.5, loc="lower right", frameon=False)
    mx = max(ax[1].get_xlim()[1], ax[1].get_ylim()[1])
    ax[1].plot([0, mx], [0, mx], ":", color="#999")
    ax[1].set(xlabel="Mean predicted risk (decile)", ylabel="Observed rate (weighted)", title="Calibration (5-fold out-of-fold)")
    ax[1].legend(fontsize=7.5, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"ml_roc_cal_{outcome}.png", dpi=200)
    plt.close()

    # Calibration heatmap: observed vs predicted by decile for each model
    heat = pd.DataFrame({m: weighted_calibration(y, oof[m], w).eval("obs - pred").to_numpy() * 100 for m in models}).T
    fig, ax = plt.subplots(figsize=(7, 1.9))
    lim = np.abs(heat.values).max()
    im = ax.imshow(heat.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(heat))); ax.set_yticklabels(heat.index)
    ax.set_xticks(range(heat.shape[1])); ax.set_xticklabels([f"D{i + 1}" for i in range(heat.shape[1])])
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j, i, f"{heat.values[i, j]:+.1f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"Calibration heatmap, {label}: observed - predicted (percentage points) by risk decile", fontsize=8.5, loc="left")
    plt.colorbar(im, ax=ax, fraction=0.02)
    plt.tight_layout()
    plt.savefig(f"ml_calheat_{outcome}.png", dpi=200)
    plt.close()

    # SHAP on XGBoost fit to all data
    final = models["XGBoost"]().fit(X, y, sample_weight=w)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), 5000, replace=False)
    Xs = X.iloc[idx]
    expl = shap.TreeExplainer(final)
    sv = expl.shap_values(Xs)
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
    imp.to_csv(f"shap_importance_{outcome}.csv", header=["mean_abs_shap"])
    print("\nSHAP mean |value| (log-odds):\n", imp.round(4).to_string(), flush=True)

    plt.figure()
    shap.summary_plot(sv, Xs, max_display=15, show=False, plot_size=(7.5, 5))
    plt.title(f"SHAP summary (XGBoost): {label}", fontsize=10, loc="left")
    plt.tight_layout(); plt.savefig(f"shap_summary_{outcome}.png", dpi=200); plt.close()

    # SHAP interaction values: which features interact with insurance / expansion
    iv = expl.shap_interaction_values(Xs.iloc[:1500])
    inter = pd.DataFrame(np.abs(iv).mean(0), index=X.columns, columns=X.columns)
    top = {}
    for f in ["Medicaid expansion state", "Uninsured", "Medicaid primary insurance"]:
        s = inter[f].drop(f).sort_values(ascending=False).head(5)
        top[f] = s.round(5).to_dict()
    print("Top SHAP interactions:", json.dumps(top, indent=1), flush=True)
    return res, imp, top


if __name__ == "__main__":
    outs = sys.argv[1:] or ["cvd_any", "costbar"]
    labels = {"cvd_any": "Heart attack, CHD, or stroke", "costbar": "Skipped doctor due to cost",
              "cholchk": "Cholesterol checked (5 yrs)"}
    allres, summary = [], {}
    for o in outs:
        r, imp, top = run(o, labels[o])
        allres.append(r)
        summary[o] = {"shap_rank_expansion": int(list(imp.index).index("Medicaid expansion state")) + 1,
                      "n_features": len(imp), "top_interactions": top}
    pd.concat(allres).to_csv("ml_performance.csv", index=False)
    json.dump(summary, open("ml_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
