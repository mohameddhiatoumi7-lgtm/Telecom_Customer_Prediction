from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import logging
from model_pipeline import prepare_data, train_model, save_model

# Configuration des logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Charger le modèle existant
MODEL_FILE = "churn_model.pkl"
try:
    model = joblib.load(MODEL_FILE)
    logger.info("✅ Modèle chargé avec succès.")
except Exception as e:
    logger.error(f"❌ Erreur lors du chargement du modèle : {str(e)}")
    model = None  # Gestion si le modèle n'est pas trouvé

# Initialisation de l'application FastAPI
app = FastAPI(title="API de Prédiction de Churn")

# Définition du modèle de données avec Pydantic
class ClientData(BaseModel):
    Account_length: int
    Number_vmail_messages: int
    Total_day_calls: int
    Total_day_charge: float
    Total_eve_calls: int
    Total_eve_charge: float
    Total_night_calls: int
    Total_night_charge: float
    Total_intl_calls: int
    Total_intl_charge: float
    Customer_service_calls: int
    International_plan: int
    Voice_mail_plan: int

@app.get("/")
def home():
    return {"message": "Bienvenue dans l'API de prédiction de churn 🚀"}

@app.post("/predict/")
def predict(data: ClientData):
    """Prédit si un client va faire du churn ou non."""
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé. Réentraînez le modèle.")

    try:
        # Convertir les données en DataFrame
        df = pd.DataFrame([data.dict()])

        # Mapping des colonnes pour correspondre au modèle
        column_mapping = {
            "Account_length": "Account length",
            "International_plan": "International plan",
            "Voice_mail_plan": "Voice mail plan",
            "Number_vmail_messages": "Number vmail messages",
            "Total_day_calls": "Total day calls",
            "Total_day_charge": "Total day charge",
            "Total_eve_calls": "Total eve calls",
            "Total_eve_charge": "Total eve charge",
            "Total_night_calls": "Total night calls",
            "Total_night_charge": "Total night charge",
            "Total_intl_calls": "Total intl calls",
            "Total_intl_charge": "Total intl charge",
            "Customer_service_calls": "Customer service calls"
        }

        df.rename(columns=column_mapping, inplace=True)

        # Vérifier et réorganiser les colonnes
        expected_columns = model.feature_names_in_
        df = df[expected_columns]  # S'assurer du bon ordre

        # Faire la prédiction
        prediction = model.predict(df)[0]
        message = "Le client risque de partir (Churn)" if prediction == 1 else "Le client reste fidèle (Non-Churn)"

        return {"prediction": int(prediction), "message": message}

    except Exception as e:
        logger.error(f"❌ Erreur lors de la prédiction : {str(e)}")
        raise HTTPException(status_code=400, detail=f"Erreur lors de la prédiction : {str(e)}")

@app.post("/retrain/")
def retrain(train_path: str = "churn-bigml-80.csv", test_path: str = "churn-bigml-20.csv"):
    """Réentraîne le modèle avec de nouvelles données."""
    global model
    try:
        logger.info("🔄 Début du réentraînement du modèle...")

        # Préparer les données
        X_train, X_test, y_train, y_test = prepare_data(train_path, test_path)

        # Entraîner le modèle
        new_model = train_model(X_train, y_train)

        # Sauvegarder le nouveau modèle
        save_model(new_model, MODEL_FILE)

        # Recharger le modèle mis à jour
        model = joblib.load(MODEL_FILE)

        logger.info("✅ Modèle réentraîné et sauvegardé avec succès.")

        return {"message": "Modèle réentraîné avec succès et mis à jour."}

    except Exception as e:
        logger.error(f"❌ Erreur lors du réentraînement : {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur lors du réentraînement : {str(e)}")
