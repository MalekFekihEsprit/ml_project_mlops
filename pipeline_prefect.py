import subprocess
import sys
from prefect import flow, task
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


@task
def fetch_code_from_git():
    """Récupère la dernière version du code depuis GitHub."""
    print("Récupération du code depuis Git...")
    subprocess.run(["git", "pull", "origin", "main"], check=True)


@task
def install_dependencies():
    print("Installation des dépendances...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True
    )


@task
def format_code():
    print("Formatage du code avec Black...")
    subprocess.run(
        ["black", "model_pipeline.py", "main.py", "pipeline_prefect.py"], check=True
    )


@task
def check_quality():
    print("Vérification de la qualité avec Flake8...")
    subprocess.run(
        [
            "flake8",
            "--max-line-length=120",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
        ],
        check=False,
    )


@task
def security_check():
    print("Analyse de sécurité avec Bandit...")
    subprocess.run(
        ["bandit", "-r", "model_pipeline.py", "main.py", "pipeline_prefect.py"],
        check=False,
    )


@task
def run_unit_tests():
    print("Exécution des tests unitaires...")
    subprocess.run(["pytest", "test_model_pipeline.py", "-v"], check=True)


@task
def prepare_data_task():
    return prepare_data("Churn_Modelling.csv")


@task
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task
def save_model_task(model):
    save_model(model, "random_forest_model.joblib")


@task
def load_model_task():
    return load_model("random_forest_model.joblib")


@task
def run_api_task():
    """Lance l'API FastAPI avec Uvicorn."""
    print("Lancement de l'API FastAPI sur le port 8000...")
    subprocess.run(
        ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"], check=True
    )


@task
def cleanup_environment_task():
    """Nettoie les processus et conteneurs qui utilisent le port 8000."""
    print("Nettoyage de l'environnement (libération du port 8000)...")
    # 1. Arrêter et supprimer le conteneur Docker s'il existe
    subprocess.run(
        ["docker", "stop", "mon_api_conteneur"], check=False, capture_output=True
    )
    subprocess.run(
        ["docker", "rm", "mon_api_conteneur"], check=False, capture_output=True
    )

    # 2. Tuer les processus Uvicorn locaux résiduels (si lancés manuellement)
    subprocess.run(["pkill", "-f", "uvicorn"], check=False, capture_output=True)
    print("Nettoyage terminé.")


@task
def docker_build_task():
    """Construit l'image Docker."""
    print("Construction de l'image Docker...")
    subprocess.run(
        ["docker", "build", "-t", "malek_fekih_4das8_mlops", "."], check=True
    )


@task
def docker_push_task():
    """Pousse l'image sur Docker Hub (nécessite d'être connecté)."""
    print("Push de l'image sur Docker Hub...")
    # Remplace par ton username Docker Hub réel
    image_name = "malekfekihesprit/malek_fekih_4das8_mlops:latest"
    subprocess.run(["docker", "tag", "malek_fekih_4das8_mlops", image_name], check=True)
    subprocess.run(["docker", "push", image_name], check=True)


@task
def docker_run_task():
    """Lance le conteneur Docker."""
    print("Lancement du conteneur Docker...")
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "-p",
            "8000:8000",
            "--name",
            "mon_api_conteneur",
            "malek_fekih_4das8_mlops",
        ],
        check=True,
    )


@task
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# ==========================FLOWS===============================
@flow(name="ml-pipeline-code")
def code_quality_flow():
    format_code()
    check_quality()
    security_check()
    run_unit_tests()


@flow(name="ml-pipeline-all")
def all_flow():
    """Flow complet : Git -> Qualité -> Préparation -> Entraînement -> Sauvegarde -> Évaluation."""
    fetch_code_from_git()
    code_quality_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


@flow(name="ml-pipeline-train")
def train_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="ml-pipeline-evaluate")
def evaluate_flow():
    model = load_model_task()
    x_train, x_test, y_train, y_test = prepare_data_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="ml-pipeline-api")
def api_flow():
    """Flow pour lancer l'API REST."""
    cleanup_environment_task()  # <--- LIGNE AJOUTÉE
    run_api_task()


@flow(name="ml-pipeline-cd")
def cd_flow():
    """Flow pour le déploiement continu (CD)."""
    cleanup_environment_task()  # <--- LIGNE AJOUTÉE
    docker_build_task()
    docker_push_task()
    docker_run_task()


# ==========================CLIS===============================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Lancement des flows Prefect")
    parser.add_argument(
        "--flow",
        type=str,
        choices=["all", "train", "evaluate", "code", "api", "cd"],
        required=True,
        help="Flow à exécuter",
    )
    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow == "train":
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_quality_flow()
    elif args.flow == "api":
        api_flow()
    elif args.flow == "cd":
        cd_flow()
