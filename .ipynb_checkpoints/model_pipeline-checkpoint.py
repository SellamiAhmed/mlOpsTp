import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def prepare_data(data_path="Churn_Modelling.csv"):
    """Charge et prétraite les données depuis un fichier CSV."""
    data = pd.read_csv(data_path)

    # Suppression des colonnes inutiles pour la prédiction
    cols_to_drop = [
        col
        for col in ["RowNumber", "CustomerId", "Surname", "Geography"]
        if col in data.columns
    ]
    data = data.drop(columns=cols_to_drop)

    # Encodage de la colonne Gender (Male / Female -> 1 / 0)
    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # Suppression des lignes avec valeurs manquantes
    data = data.dropna()

    # Séparation caractéristiques (X) et cible (y)
    X = data.drop(columns=["Exited"])
    y = data["Exited"]

    # Division entraînement (80%) / test (20%)
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    # Normalisation des données
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler pour réutilisation ultérieure
    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un modèle RandomForestClassifier."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test et affiche l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné sur disque."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé depuis le disque."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path="model.joblib"):
    """Exécute une prédiction à partir d'un modèle sauvegardé."""
    model = load_model(model_path)
    return model.predict(features)
