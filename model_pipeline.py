import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import mlflow
import mlflow.sklearn
import os

# Configuration de MLflow pour utiliser SQLite (demandé à l'étape 3)
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///mlflow.db"


def prepare_data(filepath):
    print(f"Chargement des données depuis {filepath}...")
    df = pd.read_csv(filepath)
    df = df.drop(["Surname", "Geography"], axis=1)
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])
    X = df.drop(["Exited"], axis=1)
    y = df["Exited"]
    X = X.drop(["RowNumber", "CustomerId"], axis=1)
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )
    print("Données préparées avec succès.")
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    print("Entraînement du modèle...")

    # --- INTÉGRATION MLFLOW ---
    mlflow.set_experiment("Churn_Prediction")

    with mlflow.start_run():
        # 1. Log des paramètres
        n_estimators = 100
        random_state = 42
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)

        # 2. Entraînement
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
        model.fit(x_train, y_train)

        # 3. Log du modèle dans MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # 4. Log d'un artefact texte (demandé étape 3)
        with open("artifact_info.txt", "w") as f:
            f.write("Modèle RandomForest entraîné pour la prédiction du Churn.")
        mlflow.log_artifact("artifact_info.txt")

    print("Modèle entraîné et loggé dans MLflow.")
    return model


def evaluate_model(model, x_test, y_test):
    print("Évaluation du modèle...")
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    # --- INTÉGRATION MLFLOW ---
    # On log la métrique dans le run actif
    mlflow.log_metric("accuracy", accuracy)

    print(f"Accuracy: {accuracy:.4f}")
    print("\nRapport de classification:")
    print(classification_report(y_test, predictions))
    return accuracy


def save_model(model, filepath):
    joblib.dump(model, filepath)
    print(f"Modèle sauvegardé dans {filepath}")


def load_model(filepath):
    print(f"Chargement du modèle depuis {filepath}...")
    return joblib.load(filepath)
