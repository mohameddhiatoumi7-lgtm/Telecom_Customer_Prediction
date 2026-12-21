# Définition des variables
PYTHON ?= python3
VENV = venv
VENV_PYTHON = $(VENV)/bin/python

.PHONY: setup prepare_data train predict deploy test help

# Installation de l'environnement et des dépendances
setup:
	@echo "🔧 Installation de l'environnement..."
	@$(PYTHON) -m venv $(VENV)
	@$(VENV_PYTHON) -m pip install --upgrade pip
	@$(VENV_PYTHON) -m pip install -r requirements.txt
	@echo "✅ Setup terminé."

# Préparation des données en appelant la fonction prepare_data() dans main.py
prepare_data:
	@echo "📦 Préparation des données..."
	@$(VENV_PYTHON) main.py prepare_data
	@echo "✅ Données préparées."

# Entraînement du modèle en appelant la fonction train() dans main.py
train:
	@echo "🚀 Entraînement du modèle..."
	@$(VENV_PYTHON) main.py train
	@echo "✅ Entraînement terminé."

# Prédiction avec la dernière version en "staging"
predict:
	@echo "🔮 Prédiction avec la version Staging du modèle..."
	@$(VENV_PYTHON) main.py predict_staging
	@echo "✅ Prédiction effectuée."

# Déploiement de l'API FastAPI avec Uvicorn
deploy:
	@echo "🚀 Déploiement de l'API..."
	@$(VENV_PYTHON) -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
	@echo "✅ API déployée à http://127.0.0.1:8000"

# Exécution des tests unitaires avec pytest
test:
	@echo "🧪 Exécution des tests..."
	@$(VENV_PYTHON) -m pytest tests/
	@echo "✅ Tests terminés."

# Aide pour afficher les commandes disponibles
help:
	@echo "💡 Commandes disponibles :"
	@echo "  make setup         - Installer l'environnement"
	@echo "  make prepare_data  - Préparer les données"
	@echo "  make train         - Entraîner le modèle"
	@echo "  make predict       - Charger la version Staging et faire une prédiction"
	@echo "  make deploy        - Déployer l'API FastAPI"
	@echo "  make test          - Exécuter les tests avec pytest"
