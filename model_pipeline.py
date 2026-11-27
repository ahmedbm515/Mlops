"""
model_pipeline.py
-----------------
Pipeline ML modulaire pour la prédiction du churn bancaire
(modularisation du notebook customer_churn.ipynb).

Fonctions :
    - prepare_data()   : charger et prétraiter les données
    - train_model()    : entraîner le modèle
    - evaluate_model() : évaluer les performances
    - save_model()     : sauvegarder le modèle avec joblib
    - load_model()     : charger un modèle sauvegardé
    - predict()        : prédire pour de nouveaux clients (bonus)
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Colonnes de features, dans l'ordre utilisé à l'entraînement
FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
TARGET_COLUMN = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """
    Charger et prétraiter les données.

    Étapes (identiques au notebook) : lecture du CSV, vérification des valeurs
    manquantes et doublons, encodage de 'Gender', suppression des colonnes
    inutiles, séparation features/cible, découpage train/test.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine pour la reproductibilité.

    Returns:
        tuple: (x_train, x_test, y_train, y_test)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fichier de données introuvable : {csv_path}")

    df = pd.read_csv(csv_path)

    # Vérifications de qualité
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"La colonne cible '{TARGET_COLUMN}' est absente du fichier.")
    missing = df.isna().sum().sum()
    if missing > 0:
        print(f"[prepare_data] {missing} valeurs manquantes -> lignes supprimées")
        df = df.dropna()
    n_dup = df.duplicated().sum()
    if n_dup > 0:
        print(f"[prepare_data] {n_dup} doublons supprimés")
        df = df.drop_duplicates()

    # Encodage de la variable catégorielle Gender (Female=0, Male=1)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # Suppression des colonnes non pertinentes
    df = df.drop(columns=COLUMNS_TO_DROP)

    # Features / cible
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    print(f"[prepare_data] train={x_train.shape}, test={x_test.shape}")
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîner un RandomForestClassifier.

    Args:
        x_train (DataFrame): features d'entraînement.
        y_train (Series): cible d'entraînement.
        n_estimators (int): nombre d'arbres.
        random_state (int): graine pour la reproductibilité.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    print("[train_model] Modèle entraîné.")
    return model


def evaluate_model(model, x_test, y_test):
    """
    Évaluer les performances du modèle.

    Args:
        model: modèle entraîné.
        x_test (DataFrame): features de test.
        y_test (Series): cible de test.

    Returns:
        dict: accuracy, matrice de confusion et rapport de classification.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"[evaluate_model] Accuracy : {accuracy * 100:.2f} %")
    print("Matrice de confusion :\n", matrix)
    print("Rapport de classification :\n", report)
    return {"accuracy": accuracy, "confusion_matrix": matrix, "report": report}


def save_model(model, path="classifier.joblib"):
    """
    Sauvegarder le modèle entraîné avec joblib.

    Args:
        model: modèle à sauvegarder.
        path (str): chemin du fichier de sortie.
    """
    joblib.dump(model, path)
    print(f"[save_model] Modèle sauvegardé dans '{path}'.")


def load_model(path="classifier.joblib"):
    """
    Charger un modèle sauvegardé.

    Args:
        path (str): chemin du fichier joblib.

    Returns:
        Le modèle chargé.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Lancez d'abord l'entraînement (--train)."
        )
    model = joblib.load(path)
    print(f"[load_model] Modèle chargé depuis '{path}'.")
    return model


def predict(model, features):
    """
    Prédire le churn pour un ou plusieurs clients.

    Args:
        model: modèle entraîné.
        features (list[list]): valeurs dans l'ordre de FEATURE_COLUMNS.

    Returns:
        ndarray: 0 = reste, 1 = quitte la banque.
    """
    return model.predict(pd.DataFrame(features, columns=FEATURE_COLUMNS))
