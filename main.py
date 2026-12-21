import mlflow
from mlflow.tracking import MlflowClient
from model_pipeline import prepare_data, train_model, evaluate_model, save_model, predict_model
import sys

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Churn Prediction")

def predict_staging():
    """Charge la version Staging du modèle et effectue des prédictions."""
    client = MlflowClient()

    model_name = "RandomForestClassifier"
    latest_version = None

    for mv in client.search_model_versions(f"name='{model_name}'"):
        if mv.current_stage == "Staging":
            latest_version = mv.version
            break

    if latest_version is None:
        print("⚠️ Aucune version en Staging disponible.")
        return

    model_uri = f"models:/{model_name}/{latest_version}"
    model = mlflow.sklearn.load_model(model_uri)

    _, X_test, _, _ = prepare_data("churn-bigml-80.csv", "churn-bigml-20.csv")

    predictions = predict_model(model, X_test[:1])
    print(f"🎯 Prédictions Staging : {predictions}")

if __name__ == "__main__":
    train_path = 'churn-bigml-80.csv'
    test_path = 'churn-bigml-20.csv'
    command = sys.argv[1] if len(sys.argv) > 1 else "train"

    if command == "predict_staging":
        predict_staging()
        sys.exit(0)

    if command not in ("train", "prepare_data"):
        raise SystemExit(f"Commande inconnue : {command}")

    print("Preparing data...")
    X_train, X_test, y_train, y_test = prepare_data(train_path, test_path)

    if command == "prepare_data":
        print(f"Prepared {len(X_train)} training rows and {len(X_test)} test rows.")
        sys.exit(0)

    print("Training model...")
    with mlflow.start_run() as run:
        model, model_uri = train_model(X_train, y_train, n_estimators=2, max_depth=None)
        accuracy, precision, recall, f1 = evaluate_model(model, X_test, y_test)

        print(f"✅ Accuracy: {accuracy:.4f}")
        print(f"✅ Precision: {precision:.4f}")
        print(f"✅ Recall: {recall:.4f}")
        print(f"✅ F1 Score: {f1:.4f}")

        save_model(model, 'churn_model.pkl')

        client = MlflowClient()
        registered_model = mlflow.register_model(f"runs:/{run.info.run_id}/{model_uri}", "RandomForestClassifier")

        if accuracy > 0.88:
            stage = "Production"
        else:
            stage = "Staging"

        client.transition_model_version_stage("RandomForestClassifier", registered_model.version, stage)
        client.set_model_version_tag("RandomForestClassifier", registered_model.version, "stage", stage)

        print(f"🎉 Version {registered_model.version} promue en '{stage}' avec tag '{stage.lower()}' !")
