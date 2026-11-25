import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


def prepare_data(filepath):
    """
    Charge et prépare les données pour l'entraînement.
    """
    print(f"Chargement des données depuis {filepath}...")
    df = pd.read_csv(filepath)

    # Prétraitement basé sur customer_churn.ipynb
    df = df.drop(["Surname", "Geography"], axis=1)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Séparation des features et de la cible
    X = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    # Suppression des colonnes inutiles pour l'entraînement
    X = X.drop(["RowNumber", "CustomerId"], axis=1)

    # Split Train/Test
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    print("Données préparées avec succès.")
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    """
    Entraîne un modèle RandomForestClassifier.
    """
    print("Entraînement du modèle...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    print("Modèle entraîné.")
    return model


def evaluate_model(model, x_test, y_test):
    """
    Évalue le modèle et affiche les performances.
    """
    print("Évaluation du modèle...")
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy: {accuracy:.4f}")
    print("\nRapport de classification:")
    print(classification_report(y_test, predictions))

    return accuracy


def save_model(model, filepath):
    """
    Sauvegarde le modèle entraîné sur le disque avec joblib.
    """
    joblib.dump(model, filepath)
    print(f"Modèle sauvegardé dans {filepath}")


def load_model(filepath):
    """
    Charge un modèle sauvegardé depuis le disque.
    """
    print(f"Chargement du modèle depuis {filepath}...")
    return joblib.load(filepath)
