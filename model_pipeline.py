from sklearn.preprocessing import LabelEncoder
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import pandas as pd

def prepare_data(train_path, test_path):
    """Charge et prépare les données pour l'entraînement et le test."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=['Churn'])
    y_train = train_df['Churn']
    X_test = test_df.drop(columns=['Churn'])
    y_test = test_df['Churn']

    for col in X_train.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col])
        X_test[col] = le.transform(X_test[col])

    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train, n_estimators=100, max_depth=5):
    """Entraîne le modèle et retourne son URI pour Model Registry."""
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
    model.fit(X_train, y_train)

    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)

    model_uri = "random_forest_model"
    mlflow.sklearn.log_model(model, model_uri)

    return model, model_uri

def evaluate_model(model, X_test, y_test):
    """Évalue le modèle et enregistre les métriques dans MLflow."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    return accuracy, precision, recall, f1

def save_model(model, filename):
    """Sauvegarde le modèle localement."""
    joblib.dump(model, filename)

def load_model(filename):
    """Charge un modèle sauvegardé."""
    return joblib.load(filename)

def predict_model(model, X_new):
    """Fait des prédictions avec le modèle donné."""
    return model.predict(X_new)
