"""
main.py
-------
Point d'entrée : exécute les étapes du pipeline via des arguments CLI.

Exemples :
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
    python main.py --predict 850 0 43 2 125510.82 1 1 1 79084.10
    python main.py --all
"""

import argparse
import sys

from model_pipeline import (
    FEATURE_COLUMNS,
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn Modelling")
    parser.add_argument("--data", default="Churn_Modelling.csv", help="chemin du CSV")
    parser.add_argument("--model", default="classifier.joblib", help="chemin du modèle")
    parser.add_argument("--prepare", action="store_true", help="préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="évaluer le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict",
        nargs=len(FEATURE_COLUMNS),
        type=float,
        metavar="VAL",
        help="prédire : " + " ".join(FEATURE_COLUMNS),
    )
    parser.add_argument("--all", action="store_true", help="prepare + train + evaluate")
    return parser.parse_args()


def main():
    args = parse_args()
    if not any([args.prepare, args.train, args.evaluate, args.predict, args.all]):
        print("Aucune action demandée. Utilisez --help.")
        sys.exit(1)

    try:
        if args.prepare:
            prepare_data(args.data)

        if args.train or args.all:
            x_train, x_test, y_train, y_test = prepare_data(args.data)
            model = train_model(x_train, y_train)
            save_model(model, args.model)
            if args.all:
                evaluate_model(model, x_test, y_test)

        if args.evaluate and not args.all:
            _, x_test, _, y_test = prepare_data(args.data)
            model = load_model(args.model)
            evaluate_model(model, x_test, y_test)

        if args.predict:
            model = load_model(args.model)
            result = predict(model, [args.predict])[0]
            print(
                "Prédiction :",
                (
                    "Le client va QUITTER la banque (1)"
                    if result == 1
                    else "Le client RESTE (0)"
                ),
            )
    except (FileNotFoundError, ValueError) as err:
        print(f"Erreur : {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
