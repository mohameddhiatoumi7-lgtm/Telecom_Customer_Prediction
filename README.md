# Prédiction du churn télécom

Projet de machine learning qui entraîne un classificateur Random Forest afin
d'estimer si un client d'un opérateur télécom risque de résilier son
abonnement (« churn »). Le projet suit les expériences et versions du modèle
avec MLflow et expose une API HTTP avec FastAPI.

## Fonctionnalités

- Préparation des jeux de données d'entraînement et de test.
- Entraînement et évaluation du modèle (accuracy, précision, rappel et F1).
- Suivi des expériences et enregistrement des modèles avec MLflow.
- Prédiction avec une version MLflow en staging.
- API pour prédire le churn et réentraîner le modèle.
- Tests automatisés avec pytest et pipeline CI Jenkins.

## Structure du projet

| Fichier ou dossier | Rôle |
| --- | --- |
| `main.py` | Point d'entrée pour préparer les données, entraîner le modèle et prédire avec une version staging. |
| `model_pipeline.py` | Préparation des données, entraînement, évaluation et sauvegarde du modèle. |
| `app.py` | API FastAPI : accueil, prédiction et réentraînement. |
| `makefile` | Commandes de configuration, préparation, entraînement, tests et lancement de l'API. |
| `Jenkinsfile` | Pipeline CI qui exécute setup, tests, préparation, entraînement MLflow et smoke test de l'API via Makefile. |
| `requirements.txt` | Dépendances Python. |
| `churn-bigml-80.csv` | Données d'entraînement. |
| `churn-bigml-20.csv` | Données de test. |
| `churn_model.pkl` | Modèle local chargé par l'API, puis remplacé lors d'un réentraînement réussi. |
| `tests/` | Tests automatisés. |
| `mlruns/`, `mlartifacts/` | Données locales d'expériences et artefacts MLflow. |

## Prérequis

- Python 3 et `pip`.
- GNU Make pour utiliser les commandes Makefile.
- Pour la CI : un agent Jenkins Linux avec Python 3, GNU Make et accès aux
  dépendances Python déclarées dans `requirements.txt`, ainsi que `curl`.
- Pour l'entraînement via `main.py` et les prédictions staging : un serveur
  MLflow accessible à `http://127.0.0.1:5000` (URI configurée dans `main.py`).

## Installation

Depuis la racine du projet, sur Linux ou macOS :

```bash
make setup
```

Cette commande crée l'environnement virtuel `venv` et installe les dépendances.
Les cibles Makefile utilisent directement `venv/bin/python`; elles sont donc
conçues pour un environnement Unix, comme l'agent Jenkins décrit ci-dessus.

Sur Windows, créez plutôt l'environnement et installez les dépendances avec
PowerShell :

```powershell
py -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Utilisation

Les commandes suivantes s'exécutent depuis la racine du projet, après
l'installation.

```bash
make prepare_data
make train
make predict
make test
```

- `make prepare_data` charge les fichiers CSV et affiche le nombre de lignes
  préparées.
- `make train` entraîne le modèle, enregistre les métriques dans MLflow,
  sauvegarde `churn_model.pkl` et enregistre la version dans le registre
  MLflow. La version passe en `Production` si l'accuracy dépasse `0.88`,
  sinon en `Staging`.
- `make predict` cherche une version staging de `RandomForestClassifier` dans
  MLflow et prédit le premier exemple du jeu de test.
- `make test` exécute la suite pytest.

L'entraînement et la prédiction staging nécessitent le serveur MLflow configuré
dans `main.py`. L'API charge le fichier local `churn_model.pkl`; assurez-vous
qu'il existe avant de lancer l'API.

## API FastAPI

Lancer le serveur de développement :

```bash
make deploy
```

L'API est disponible à `http://localhost:8000` et sa documentation interactive
à `http://localhost:8000/docs`.

### Routes

| Méthode | Route | Description |
| --- | --- | --- |
| `GET` | `/` | Message de bienvenue. |
| `POST` | `/predict/` | Prédit le churn à partir des caractéristiques du client. |
| `POST` | `/retrain/` | Réentraîne et remplace le modèle local. |

Exemple de requête `POST /predict/` :

```json
{
  "Account_length": 100,
  "Number_vmail_messages": 0,
  "Total_day_calls": 80,
  "Total_day_charge": 45.5,
  "Total_eve_calls": 90,
  "Total_eve_charge": 18.2,
  "Total_night_calls": 100,
  "Total_night_charge": 9.5,
  "Total_intl_calls": 3,
  "Total_intl_charge": 2.7,
  "Customer_service_calls": 1,
  "International_plan": 0,
  "Voice_mail_plan": 0
}
```

Les champs `International_plan` et `Voice_mail_plan` sont des entiers
représentant les valeurs 0 ou 1. La réponse contient la classe prédite et un
message indiquant si le client risque de résilier.

## Jenkins

Créer un job Pipeline ou Multibranch Pipeline pointant vers le `Jenkinsfile`
situé à la racine de ce projet. Le pipeline s'appuie sur le checkout SCM
standard de Jenkins et exécute toutes les opérations CI :

1. `make setup` crée l'environnement virtuel et installe les dépendances.
2. `make test` exécute pytest sur `tests/`.
3. `make prepare_data` charge et prépare les fichiers CSV.
4. Jenkins démarre temporairement un serveur MLflow local avec une base SQLite,
   puis `make train` entraîne le modèle et enregistre ses paramètres, métriques
   et artefacts.
5. Si le registre contient une version `Staging`, `make predict` exécute une
   prédiction sur celle-ci.
6. `make deploy` lance temporairement l'API ; Jenkins vérifie la route d'accueil,
   puis arrête le serveur.

L'agent doit être Linux, avoir Python 3, GNU Make et `curl`, et pouvoir accéder
aux dépendances Python. MLflow et l'API ne restent pas actifs après le job.
