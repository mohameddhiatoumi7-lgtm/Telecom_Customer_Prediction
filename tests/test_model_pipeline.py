import pytest
import pandas as pd
from model_pipeline import prepare_data, train_model

# Données factices pour les tests
sample_data = pd.DataFrame({
    "State": ["CA", "NY", "TX"],
    "Area code": [408, 415, 510],
    "Account length": [107, 213, 148],
    "Total day minutes": [200, 150, 180],
    "Total eve minutes": [180, 160, 170],
    "Total night minutes": [220, 190, 210],
    "Total intl minutes": [10, 20, 15],
    "Total day charge": [50.5, 40.2, 45.3],
    "Total eve charge": [30.2, 25.5, 28.7],
    "Total night charge": [20.1, 18.9, 19.5],
    "Total intl charge": [1.5, 2.0, 1.8],
    "Total day calls": [50, 45, 40],
    "Total eve calls": [40, 35, 38],
    "Total night calls": [30, 28, 32],
    "Total intl calls": [5, 8, 6],  # Ajout de 'Total intl calls'
    "International plan": ["No", "Yes", "No"],
    "Voice mail plan": ["Yes", "No", "Yes"],
    "Number vmail messages": [25, 0, 35],
    "Customer service calls": [1, 3, 0],
    "Churn": [False, True, False]
})




@pytest.fixture
def mock_data(tmp_path):
    """Crée des fichiers CSV temporaires pour les tests."""
    train_path = tmp_path / "mock_train.csv"
    test_path = tmp_path / "mock_test.csv"

    sample_data.to_csv(train_path, index=False)
    sample_data.to_csv(test_path, index=False)

    return train_path, test_path

def test_prepare_data(mock_data):
    """Test de la fonction prepare_data()"""
    train_path, test_path = mock_data
    X_train, X_test, y_train, y_test = prepare_data(train_path, test_path)

    assert not X_train.empty, "X_train ne doit pas être vide"
    assert not X_test.empty, "X_test ne doit pas être vide"
    assert not y_train.empty, "y_train ne doit pas être vide"
    assert not y_test.empty, "y_test ne doit pas être vide"



if __name__ == "__main__":
    pytest.main()
