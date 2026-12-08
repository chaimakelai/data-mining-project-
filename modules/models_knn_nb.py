"""Partie membre 4 : tout l'entraînement KNN et Naïve Bayes.

Ce fichier reçoit un DataFrame prétraité, entraîne le modèle choisi et renvoie
les prédictions. Les métriques et l'interface sont gérées ailleurs.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def train_model(dataframe, target_column, algorithm, train_percentage=80, k=5,
                naive_bayes_type="gaussian"):
    """Entraîne KNN ou Naïve Bayes et retourne le modèle et ses prédictions."""
    if target_column not in dataframe.columns:
        raise ValueError("Choisis une colonne cible valide.")
    if not 70 <= train_percentage <= 80:
        raise ValueError("Le pourcentage d'entraînement doit être entre 70 et 80.")
    if algorithm == "knn" and (k < 1 or k % 2 == 0):
        raise ValueError("k doit être un nombre impair positif.")

    # Séparation des variables d'entrée X et de la variable cible y.
    data = dataframe.dropna(subset=[target_column]).copy()
    X = data.drop(columns=[target_column])
    y = data[target_column]

    if X.empty:
        raise ValueError("Le dataset ne contient pas de variables d'entrée.")
    if not all(pd.api.types.is_numeric_dtype(X[column]) for column in X.columns):
        raise ValueError("Les variables d'entrée doivent être numériques après le prétraitement.")
    if y.nunique() < 2:
        raise ValueError("La variable cible doit contenir au moins deux classes.")

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_percentage / 100, random_state=42, stratify=stratify
    )

    scaler = None
    if algorithm == "knn":
        if k > len(X_train):
            raise ValueError("k ne peut pas être supérieur au nombre de lignes d'entraînement.")
        # Normalisation obligatoire avant le calcul des distances KNN.
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        model = KNeighborsClassifier(n_neighbors=k)
    elif algorithm == "naive_bayes":
        if naive_bayes_type == "gaussian":
            model = GaussianNB()
        elif naive_bayes_type == "categorical":
            model = CategoricalNB()
        else:
            raise ValueError("Type de Naïve Bayes non reconnu.")
    else:
        raise ValueError("Choisis KNN ou Naïve Bayes.")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "model": model,
        "scaler": scaler,
        "predictions": predictions,
        "actual_values": y_test,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "parameters": (
            {"Algorithme": "KNN", "Nombre de voisins k": k, "Normalisation": "StandardScaler"}
            if algorithm == "knn"
            else {"Algorithme": "Naïve Bayes", "Type": naive_bayes_type}
        ),
    }


def save_model(training_result, filename):
    """Sauvegarde le modèle et son scaler éventuel pour le module prédiction."""
    folder = Path(__file__).resolve().parent.parent / "models"
    folder.mkdir(exist_ok=True)
    path = folder / filename
    joblib.dump({"model": training_result["model"], "scaler": training_result["scaler"]}, path)
    return str(path)
