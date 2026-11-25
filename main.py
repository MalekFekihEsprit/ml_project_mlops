import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    # Configuration des arguments de la ligne de commande
    parser = argparse.ArgumentParser(
        description="Pipeline ML pour la prédiction du Churn"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="Churn_Modelling.csv",
        help="Chemin vers le fichier CSV",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="random_forest_model.joblib",
        help="Chemin pour sauvegarder/charger le modèle",
    )
    parser.add_argument(
        "--action",
        type=str,
        choices=["all", "prepare", "train", "evaluate"],
        default="all",
        help="Action à exécuter",
    )

    args = parser.parse_args()

    if args.action == "all":
        # 1. Préparation
        x_train, x_test, y_train, y_test = prepare_data(args.data)

        # 2. Entraînement
        model = train_model(x_train, y_train)

        # 3. Évaluation
        evaluate_model(model, x_test, y_test)

        # 4. Sauvegarde
        save_model(model, args.model_path)

    elif args.action == "prepare":
        x_train, x_test, y_train, y_test = prepare_data(args.data)

    elif args.action == "train":
        x_train, x_test, y_train, y_test = prepare_data(args.data)
        model = train_model(x_train, y_train)
        save_model(model, args.model_path)

    elif args.action == "evaluate":
        x_train, x_test, y_train, y_test = prepare_data(args.data)
        model = load_model(args.model_path)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
