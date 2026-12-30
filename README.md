# Prédiction du churn télécom

Modèle de machine learning qui identifie les clients d'un opérateur télécom susceptibles de résilier leur abonnement, avec une application web pour tester une prédiction.

## Résultats

Évaluation sur **667 clients de test** (97 départs), jamais utilisés pour l'entraînement.

| Modèle | Accuracy | Précision | Rappel | **F1** | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **XGBoost** | **0,954** | **0,851** | **0,825** | **0,838** | 0,929 | 0,868 |
| Gradient Boosting | 0,946 | 0,918 | 0,691 | 0,788 | 0,932 | 0,872 |
| **Random Forest** (modèle déployé) | 0,945 | 0,813 | 0,804 | 0,808 | **0,940** | **0,881** |
| Random Forest + seuil optimisé (0,555) | 0,949 | 0,880 | 0,753 | 0,811 | — | — |
| Régression logistique | 0,783 | 0,381 | 0,794 | 0,515 | 0,836 | 0,460 |

**Stabilité sur 5 découpages aléatoires (moyenne ± écart-type)**

| Modèle | F1 | ROC-AUC | Précision | Rappel |
|---|---|---|---|---|
| XGBoost | **0,819 ± 0,017** | 0,913 ± 0,014 | 0,831 ± 0,011 | 0,808 ± 0,036 |
| Gradient Boosting | 0,810 ± 0,011 | 0,914 ± 0,014 | 0,923 ± 0,027 | 0,724 ± 0,028 |
| Random Forest | 0,804 ± 0,029 | 0,916 ± 0,012 | 0,800 ± 0,024 | 0,808 ± 0,037 |
| Régression logistique | 0,495 ± 0,024 | 0,825 ± 0,030 | 0,369 ± 0,018 | 0,753 ± 0,046 |

**Matrice de confusion du Random Forest (seuil 0,5)**

| | Prédit : reste | Prédit : départ |
|---|---|---|
| **Réel : reste** (570) | 552 | 18 |
| **Réel : départ** (97) | 19 | 78 |

## Variables les plus importantes

| Variable | Importance |
|---|---|
| Charge journée | 26,0 % |
| Appels au service client | 14,3 % |
| Plan international | 10,7 % |
| Charge soirée | 9,3 % |
| Charge international | 6,6 % |
| Charge nuit | 6,2 % |

Taux de départ observés : **42 %** avec plan international contre **11 %** sans ; **52 %** à partir de 4 appels au service client contre **11 %** en dessous.

## Méthode

1. **Données** : 3 333 clients, 20 variables, aucune valeur manquante.
2. **Variables retenues** : 13 variables. `State`, `Area code` et les minutes sont retirées ; les charges, qui sont proportionnelles aux minutes, sont conservées.
3. **Découpage** : 80 % entraînement, 20 % test, stratifié (`random_state=42`).
4. **Déséquilibre** : pondération des classes (`class_weight="balanced"`, `scale_pos_weight` pour XGBoost).
5. **Validation** : validation croisée 5 plis sur l'entraînement, puis évaluation sur le test.

## Application web

Le formulaire demande les minutes d'usage ; l'application les convertit en charges avec les tarifs du jeu de données (jour 0,17 · soirée 0,085 · nuit 0,045 · international 0,27), puis appelle le modèle.

| Route | Rôle |
|---|---|
| `/` | Formulaire de saisie d'un client |
| `/predict` | Prédiction : client à risque ou client fidèle |
| `/dashboards` | Tableaux de bord |
| `/retention-tips` | Stratégies de rétention |

## Installation

```bash
git clone https://github.com/mohameddhiatoumi7-lgtm/telecom_customer_prediction.git
cd telecom_customer_prediction
pip install -r requirements.txt
python deploy.py
```

Ouvrir ensuite http://127.0.0.1:5000.

## Reproduire les résultats

```bash
python train_model.py                              # entraîne et sauvegarde savedmodel.sav
python scripts/benchmark.py data.xlsx results.json # compare les modèles
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `deploy.py` | Application Flask |
| `train_model.py` | Entraînement du modèle |
| `savedmodel.sav` | Random Forest entraîné |
| `scripts/benchmark.py` | Comparaison des modèles |
| `scripts/robustness_5_splits.py` | Stabilité sur 5 découpages |
| `results.json` | Métriques du benchmark |
| `machine_learning_churn-2.ipynb` | Exploration et modélisation |
| `data.xlsx` | Données (3 333 clients) |
| `templates/`, `static/` | Interface web |
