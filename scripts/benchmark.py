import json, sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             precision_recall_curve)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
DATA = sys.argv[1]
OUT = sys.argv[2]
SEED = 42

df = pd.read_excel(DATA)
df["Churn"] = df["Churn"].astype(int)
print("rows", len(df), "churn", df["Churn"].sum(), round(df["Churn"].mean() * 100, 2), "%")

# Same feature set as the saved model (13 features, charges kept, minutes dropped)
FEATURES = [
    "Account length", "International plan", "Voice mail plan", "Number vmail messages",
    "Total day calls", "Total day charge", "Total eve calls", "Total eve charge",
    "Total night calls", "Total night charge", "Total intl calls", "Total intl charge",
    "Customer service calls",
]
d = df.copy()
d["International plan"] = (d["International plan"].astype(str).str.lower() == "yes").astype(int)
d["Voice mail plan"] = (d["Voice mail plan"].astype(str).str.lower() == "yes").astype(int)
X = d[FEATURES].astype(float)
y = d["Churn"].values

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
print("train", len(X_tr), "test", len(X_te), "test churners", int(y_te.sum()))

neg, pos = (y_tr == 0).sum(), (y_tr == 1).sum()
spw = neg / pos

models = {
    "Logistic Regression": Pipeline([("sc", StandardScaler()),
        ("m", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED))]),
    "SVM (RBF)": Pipeline([("sc", StandardScaler()),
        ("m", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED))]),
    "Decision Tree": Pipeline([
        ("m", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED))]),
    "Random Forest": Pipeline([
        ("m", RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2,
                                     class_weight="balanced", random_state=SEED, n_jobs=-1))]),
    "Gradient Boosting": Pipeline([
        ("m", GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=SEED))]),
    "XGBoost": Pipeline([
        ("m", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
                            colsample_bytree=0.9, scale_pos_weight=spw, eval_metric="logloss",
                            random_state=SEED, n_jobs=4))]),
    "Random Forest + SMOTE": ImbPipeline([
        ("smote", SMOTE(random_state=SEED)),
        ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1))]),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"f1": "f1", "precision": "precision", "recall": "recall",
           "roc_auc": "roc_auc", "pr_auc": "average_precision", "accuracy": "accuracy"}

results = {}
oof_probs = {}
for name, pipe in models.items():
    cv = cross_validate(pipe, X_tr, y_tr, cv=skf, scoring=scoring, n_jobs=1)
    oof = cross_val_predict(pipe, X_tr, y_tr, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
    oof_probs[name] = oof
    pipe.fit(X_tr, y_tr)
    p = pipe.predict_proba(X_te)[:, 1]
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    results[name] = {
        "cv": {k: [float(np.mean(cv[f"test_{k}"])), float(np.std(cv[f"test_{k}"]))] for k in scoring},
        "test": {
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, p),
            "pr_auc": average_precision_score(y_te, p),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
        "_proba": p.tolist(),
    }
    t = results[name]["test"]
    print(f"{name:24s} CV-F1 {results[name]['cv']['f1'][0]:.3f}±{results[name]['cv']['f1'][1]:.3f} | "
          f"TEST acc {t['accuracy']:.4f} P {t['precision']:.4f} R {t['recall']:.4f} F1 {t['f1']:.4f} "
          f"ROC {t['roc_auc']:.4f} PR {t['pr_auc']:.4f} cm[{tn},{fp},{fn},{tp}]")

# Threshold tuned on out-of-fold train predictions (no test leakage) for the chosen model
best = "Random Forest"
prec, rec, thr = precision_recall_curve(y_tr, oof_probs[best])
f1s = 2 * prec * rec / (prec + rec + 1e-12)
t_best = float(thr[np.argmax(f1s[:-1])])
p_te = np.array(results[best]["_proba"])
pred_t = (p_te >= t_best).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred_t).ravel()
results["_tuned_threshold"] = {
    "model": best, "threshold": t_best,
    "test": {"accuracy": accuracy_score(y_te, pred_t), "precision": precision_score(y_te, pred_t),
             "recall": recall_score(y_te, pred_t), "f1": f1_score(y_te, pred_t),
             "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}
print("tuned thr", round(t_best, 3), {k: round(v, 4) if isinstance(v, float) else v for k, v in results["_tuned_threshold"]["test"].items()})

# Bootstrap 95% CI on test for F1 and ROC-AUC (Random Forest, thr 0.5)
rng = np.random.default_rng(SEED)
f1b, aucb = [], []
for _ in range(2000):
    idx = rng.integers(0, len(y_te), len(y_te))
    if y_te[idx].sum() == 0:
        continue
    pb = (p_te[idx] >= 0.5).astype(int)
    f1b.append(f1_score(y_te[idx], pb))
    aucb.append(roc_auc_score(y_te[idx], p_te[idx]))
results["_bootstrap_rf"] = {"f1_ci95": [float(np.percentile(f1b, 2.5)), float(np.percentile(f1b, 97.5))],
                            "roc_auc_ci95": [float(np.percentile(aucb, 2.5)), float(np.percentile(aucb, 97.5))]}
print("bootstrap", results["_bootstrap_rf"])

# EDA facts for README
eda = {
    "churn_rate_overall": float(y.mean()),
    "churn_rate_intl_yes": float(d.loc[d["International plan"] == 1, "Churn"].mean()),
    "churn_rate_intl_no": float(d.loc[d["International plan"] == 0, "Churn"].mean()),
    "churn_rate_vm_yes": float(d.loc[d["Voice mail plan"] == 1, "Churn"].mean()),
    "churn_rate_vm_no": float(d.loc[d["Voice mail plan"] == 0, "Churn"].mean()),
    "churn_rate_cs_ge4": float(d.loc[d["Customer service calls"] >= 4, "Churn"].mean()),
    "churn_rate_cs_lt4": float(d.loc[d["Customer service calls"] < 4, "Churn"].mean()),
    "share_cs_ge4": float((d["Customer service calls"] >= 4).mean()),
    "n_cs_ge4": int((d["Customer service calls"] >= 4).sum()),
    "n_churn": int(y.sum()),
    "n_total": int(len(y)),
}
results["_eda"] = eda
print(json.dumps(eda, indent=1))

for k in list(results):
    if isinstance(results[k], dict) and "_proba" in results[k]:
        del results[k]["_proba"]
json.dump(results, open(OUT, "w"), indent=1, default=float)
print("saved", OUT)
