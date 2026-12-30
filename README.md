# 📡 Télécom Churn Prediction — Anticiper le départ des clients

> **Un modèle de machine learning qui repère plus de 8 clients partants sur 10 (rappel 82 %), dont 85 % des alertes sont de vrais départs (précision 85 %).**
> F1-score **0,84** · ROC-AUC **0,93** · Accuracy **95 %** — mesurés sur des clients jamais vus à l'entraînement.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-3.x-brightgreen)
![Flask](https://img.shields.io/badge/Flask-web%20app-black)

---

## 🎯 Résultats clés

Évaluation sur un jeu de test de **667 clients (dont 97 désabonnés)**, jamais utilisé pour entraîner ni choisir les modèles.

| Modèle | Accuracy | Précision | Rappel | **F1 (churn)** | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **XGBoost** ⭐ | **0,954** | **0,851** | **0,825** | **0,838** | **0,929** | **0,868** |
| Gradient Boosting | 0,946 | 0,918 | 0,691 | 0,788 | 0,932 | 0,872 |
| Random Forest (famille du modèle déployé) | 0,945 | 0,813 | 0,804 | 0,808 | 0,940 | 0,881 |
| Random Forest + seuil optimisé | 0,949 | 0,880 | 0,753 | 0,811 | — | — |
| Régression logistique (baseline) | 0,783 | 0,381 | 0,794 | 0,515 | 0,836 | 0,460 |

> Le **F1-score** est la métrique principale : les clients qui partent ne représentent que **14,5 %** des données, donc l'accuracy seule serait trompeuse (un modèle qui ne prédit jamais de départ aurait déjà 85,5 % d'accuracy).

### 🔁 Stabilité : 5 découpages aléatoires différents

| Modèle | F1 (moyenne ± écart-type) | ROC-AUC | Précision | Rappel |
|---|---|---|---|---|
| **XGBoost** | **0,819 ± 0,017** | 0,913 ± 0,014 | 0,831 ± 0,011 | 0,808 ± 0,036 |
| Gradient Boosting | 0,810 ± 0,011 | 0,914 ± 0,014 | 0,923 ± 0,027 | 0,724 ± 0,028 |
| Random Forest | 0,804 ± 0,029 | 0,916 ± 0,012 | 0,800 ± 0,024 | 0,808 ± 0,037 |
| Régression logistique | 0,495 ± 0,024 | 0,825 ± 0,030 | 0,369 ± 0,018 | 0,753 ± 0,046 |

Le classement se maintient sur les 5 découpages : les modèles d'ensemble (XGBoost, Random Forest, Gradient Boosting) dominent nettement la régression logistique (F1 ≈ 0,50).

---

## 💼 Pourquoi c'est utile

- **Le problème :** 483 clients sur 3 333 (**14,5 %**) ont quitté l'opérateur. Chaque départ coûte plus cher à remplacer qu'à retenir.
- **Le signal :** les variables les plus prédictives sont très lisibles pour un service marketing :
  - **Plan international souscrit** → churn de **42 %** contre **11 %** sans ce plan.
  - **4 appels ou plus au service client** → churn de **52 %** contre **11 %**. Ces clients ne représentent que 8 % de la base : un cas idéal pour un ciblage prioritaire.
  - **Messagerie vocale souscrite** → churn de **9 %** contre **17 %** sans.
- **Le gain opérationnel :** sur le jeu de test, XGBoost identifie **80 départs sur 97**, avec seulement **14 fausses alertes**. Les équipes de rétention concentrent leurs efforts sur les clients réellement à risque.

---

## 🧠 Démarche méthodologique

1. **Données** : 3 333 clients, 20 variables (usage voix jour/soir/nuit/international, plans, appels au service client…). Aucune valeur manquante.
2. **Sélection des variables** :
   - suppression de `State` et `Area code` (pas de signal exploitable, cardinalité élevée) ;
   - suppression des **minutes**, redondantes avec les **charges** (corrélation ≈ 1 : la charge est une fonction linéaire des minutes) ;
   - **13 variables** retenues.
3. **Encodage** : plans *Oui/Non* convertis en 0/1.
4. **Découpage** : split stratifié **80/20** (`random_state=42`) → 2 666 clients pour l'entraînement, 667 pour le test, avec la même proportion de départs.
5. **Déséquilibre des classes, sans fuite de données** :
   - pondération des classes (`class_weight="balanced"`, `scale_pos_weight` pour XGBoost) ;
   - SMOTE testé **uniquement à l'intérieur d'un pipeline**, donc appliqué sur le train de chaque fold, jamais sur le test.
6. **Validation** : validation croisée stratifiée à 5 plis sur l'entraînement. Le jeu de test n'a servi qu'à l'évaluation finale.
7. **Déploiement** : application web Flask qui renvoie la prédiction pour un client saisi dans un formulaire.

---

## 📊 Comparatif complet (validation croisée 5 plis, entraînement uniquement)

| Modèle | F1 CV (moyenne ± écart-type) |
|---|---|
| Gradient Boosting | 0,811 ± 0,015 |
| XGBoost | 0,809 ± 0,013 |
| Random Forest | 0,804 ± 0,011 |
| Random Forest + SMOTE | 0,766 ± 0,018 |
| Arbre de décision (profondeur 5) | 0,737 ± 0,017 |
| SVM à noyau RBF | 0,668 ± 0,026 |
| Régression logistique | 0,487 ± 0,021 |

Les trois meilleurs modèles sont statistiquement très proches (écarts inférieurs à l'écart-type). **XGBoost est retenu** car il obtient le meilleur F1 sur le jeu de test principal et le meilleur F1 moyen sur les 5 découpages, avec un bon équilibre précision/rappel.

---

## 🔍 Ce que le modèle a appris

Importance des variables (Random Forest, entraînement) :

| Variable | Importance |
|---|---|
| Charge journée (`Total day charge`) | 26,0 % |
| Appels au service client (`Customer service calls`) | 14,3 % |
| Plan international (`International plan`) | 10,7 % |
| Charge soirée (`Total eve charge`) | 9,3 % |
| Charge international (`Total intl charge`) | 6,6 % |
| Charge nuit (`Total night charge`) | 6,2 % |
| Appels en journée (`Total day calls`) | 4,6 % |
| Ancienneté du compte (`Account length`) | 4,5 % |

Lecture métier : **le coût de la consommation** (surtout en journée) et **l'insatisfaction** (appels au service client) sont les deux moteurs principaux du départ.

---

## 🎚️ Matrice de confusion (XGBoost, seuil 0,5, jeu de test)

|  | Prédit : reste | Prédit : départ |
|---|---|---|
| **Réel : reste** (570) | 556 ✅ vrais négatifs | 14 ❌ fausses alertes |
| **Réel : départ** (97) | 17 ❌ départs manqués | 80 ✅ départs détectés |

Pour un programme de rétention, **le rappel** (ne pas rater un client qui part) est souvent prioritaire. Le seuil de décision peut être ajusté selon le coût d'une offre de rétention par rapport à la perte d'un client : sur le Random Forest, un seuil de **0,555** (choisi sur la validation croisée, sans toucher au test) donne une précision de 0,88 pour un rappel de 0,75.

---

## 🔬 Robustesse et incertitude

Avec seulement 97 départs dans le jeu de test, les mesures ont une marge d'erreur. Intervalle de confiance à 95 % (bootstrap, 2 000 rééchantillonnages) pour le Random Forest :

- **F1** : [0,74 ; 0,87]
- **ROC-AUC** : [0,90 ; 0,97]

C'est pourquoi les résultats sont donnés sur **5 découpages** et en validation croisée, et non sur un seul split.

---

## 🏗️ Application web (Flask)

| Route | Méthode | Rôle |
|---|---|---|
| `/` | GET | Formulaire de saisie d'un client |
| `/predict` | POST | Renvoie « risque de départ » ou « client fidèle » |
| `/dashboards` | GET | Tableaux de bord (Santé clients, Rétention) |
| `/retention-tips` | GET | Stratégies de rétention recommandées |

Le modèle est chargé une fois au démarrage depuis `savedmodel.sav` (pickle scikit-learn).

---

## 🚀 Installation et lancement

Prérequis : Python 3.10+ et Git.

```bash
git clone https://github.com/<votre-compte>/machine-learning-project.git
cd machine-learning-project
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py   # optionnel : régénère savedmodel.sav
python deploy.py
```

Puis ouvrir **http://127.0.0.1:5000** dans le navigateur.

### Reproduire les mesures

```bash
python scripts/benchmark.py data.xlsx results.json
```

Le script recrée le même découpage (`random_state=42`), entraîne les modèles, et écrit toutes les métriques de ce README dans `results.json`.

---

## 📁 Structure du projet

```
machine-learning-project/
├── deploy.py                       # Application Flask (routes et prédiction)
├── savedmodel.sav                  # Modèle Random Forest sérialisé
├── train_model.py                  # Entraînement et sauvegarde du modèle
├── requirements.txt                # Dépendances Python
├── machine_learning_churn-2.ipynb  # Analyse exploratoire, modélisation, comparaison
├── data.xlsx                       # Jeu de données (3 333 clients)
├── scripts/
│   └── benchmark.py                # Benchmark reproductible des modèles
├── templates/                      # Pages HTML (index, result, dashboards, retention_tips)
└── static/assets/                  # CSS, JavaScript, images
```


---

## 👤 Auteur

**[Votre nom]** · [LinkedIn] · [Email]

---

