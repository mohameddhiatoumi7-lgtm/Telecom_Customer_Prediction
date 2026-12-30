"""Entraîne le modèle de prédiction du churn et sauvegarde savedmodel.sav.

Le modèle prend en entrée les 13 variables de FEATURES (charges en euros/dollars,
sans mise à l'échelle). Le split est stratifié 80/20 avec random_state=42 :
seul le jeu d'entraînement sert à l'apprentissage.
"""
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "Account length", "International plan", "Voice mail plan", "Number vmail messages",
    "Total day calls", "Total day charge", "Total eve calls", "Total eve charge",
    "Total night calls", "Total night charge", "Total intl calls", "Total intl charge",
    "Customer service calls",
]


def prepare(df):
    d = df.copy()
    d["International plan"] = (d["International plan"].astype(str).str.lower() == "yes").astype(int)
    d["Voice mail plan"] = (d["Voice mail plan"].astype(str).str.lower() == "yes").astype(int)
    return d[FEATURES].astype(float), d["Churn"].astype(int)


def main():
    df = pd.read_excel("data.xlsx")
    X, y = prepare(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"Test : accuracy={accuracy_score(y_te, pred):.4f} precision={precision_score(y_te, pred):.4f} "
          f"recall={recall_score(y_te, pred):.4f} f1={f1_score(y_te, pred):.4f} "
          f"roc_auc={roc_auc_score(y_te, proba):.4f}")

    with open("savedmodel.sav", "wb") as f:
        pickle.dump(model, f)
    print("Modèle sauvegardé dans savedmodel.sav")


if __name__ == "__main__":
    main()
