

import base64
from io import BytesIO
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier


def train_model(X_train, X_test, y_train, y_test, algorithm, k=5,
                naive_bayes_type="gaussian"):
    """Entraine KNN ou Naive Bayes sur X_train/y_train et predit sur X_test."""
    X_train_df = pd.DataFrame(X_train).copy()
    X_test_df = pd.DataFrame(X_test).copy()
    y_train_s = pd.Series(y_train).reset_index(drop=True)
    y_test_s = pd.Series(y_test).reset_index(drop=True)

    if X_train_df.empty or X_test_df.empty:
        raise ValueError("Les ensembles d'entrainement ou de test sont vides.")
    if set(X_test_df.columns) != set(X_train_df.columns):
        raise ValueError("Les ensembles d'entrainement et de test doivent avoir les memes colonnes.")
    if y_train_s.isna().any() or y_test_s.isna().any():
        raise ValueError("La variable cible ne doit pas contenir de valeurs manquantes.")
    if y_train_s.nunique() < 2:
        raise ValueError("La variable cible doit contenir au moins deux classes.")
    if algorithm == "knn" and (k < 1 or k % 2 == 0):
        raise ValueError("k doit etre un nombre impair positif.")

    if algorithm == "knn":
        used_cols = [
            column for column in X_train_df.columns
            if pd.api.types.is_numeric_dtype(X_train_df[column])
            and not pd.api.types.is_bool_dtype(X_train_df[column])
        ]
        if not used_cols:
            raise ValueError("Aucune variable numerique disponible pour l'entrainement.")
        X_train_df = X_train_df[used_cols]
        X_test_df = X_test_df[used_cols]
        if k > len(X_train_df):
            raise ValueError("k ne peut pas etre superieur au nombre de lignes d'entrainement.")
        model = KNeighborsClassifier(n_neighbors=k)
    elif algorithm == "naive_bayes":
        if naive_bayes_type == "gaussian":
            used_cols = [
                column for column in X_train_df.columns
                if pd.api.types.is_numeric_dtype(X_train_df[column])
                and not pd.api.types.is_bool_dtype(X_train_df[column])
                and X_train_df[column].notna().all()
                and X_test_df[column].notna().all()
            ]
            model = GaussianNB()
        elif naive_bayes_type == "categorical":
            used_cols = []
            for column in X_train_df.columns:
                train_values = X_train_df[column]
                test_values = X_test_df[column]
                if (
                    not pd.api.types.is_numeric_dtype(train_values)
                    or pd.api.types.is_bool_dtype(train_values)
                ):
                    continue
                train_array = train_values.to_numpy(dtype="float64")
                test_array = test_values.to_numpy(dtype="float64")
                if (
                    np.isfinite(train_array).all()
                    and np.isfinite(test_array).all()
                    and np.all(train_array >= 0)
                    and np.all(test_array >= 0)
                    and np.all(train_array == np.floor(train_array))
                    and np.all(test_array == np.floor(test_array))
                ):
                    used_cols.append(column)
            if not used_cols:
                raise ValueError(
                    "Aucune variable compatible disponible pour ce type de Naive Bayes."
                )
            X_train_df = X_train_df[used_cols].astype(int)
            X_test_df = X_test_df[used_cols].astype(int)
            min_categories = [
                max(2, int(max(X_train_df[col].max(), X_test_df[col].max())) + 1)
                for col in used_cols
            ]
            model = CategoricalNB(min_categories=min_categories)
        else:
            raise ValueError("Type de Naive Bayes non reconnu.")
        if not used_cols:
            raise ValueError(
                "Aucune variable compatible disponible pour ce type de Naive Bayes."
            )
        if naive_bayes_type != "categorical":
            X_train_df = X_train_df[used_cols]
            X_test_df = X_test_df[used_cols]
    else:
        raise ValueError("Choisis KNN ou Naive Bayes.")

    model.fit(X_train_df, y_train_s)
    predictions = model.predict(X_test_df)

    return {
        "model": model,
        "scaler": None,
        "predictions": predictions,
        "actual_values": y_test_s,
        "train_rows": len(X_train_df),
        "test_rows": len(X_test_df),
        "used_cols": [str(column) for column in used_cols],
        "parameters": (
            {"Algorithme": "KNN", "Nombre de voisins k": k}
            if algorithm == "knn"
            else {"Algorithme": "Naive Bayes", "Type": naive_bayes_type}
        ),
    }


def save_model(training_result, filename):
    """Sauvegarde le modele (et le scaler eventuel) pour le module prediction."""
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    path = folder / filename
    joblib.dump(
        {
            "model": training_result["model"],
            "scaler": training_result.get("scaler"),
            "used_cols": training_result.get("used_cols", []),
            "class_names": training_result.get("class_names", {}),
        },
        path,
    )
    return str(path)


def compute_knn_k_curve(X_train, y_train, max_k=20):
    """Calcule la precision par validation croisee selon k et genere le graphique base64."""
    X_train_df = pd.DataFrame(X_train).copy()
    y_train_s = pd.Series(y_train).reset_index(drop=True)

    if X_train_df.empty or y_train_s.isna().any() or y_train_s.nunique() < 2:
        return None
    if not all(pd.api.types.is_numeric_dtype(X_train_df[col]) for col in X_train_df.columns):
        return None

    min_class_count = int(y_train_s.value_counts().min())
    cv = min(5, min_class_count)
    if cv < 2:
        return None

    max_fold_train = len(X_train_df) - int(np.ceil(len(X_train_df) / cv))
    upper_k = min(max_k, max_fold_train)
    if upper_k < 1:
        return None

    k_values = np.arange(1, upper_k + 1, 2)
    accuracies = []
    for k_val in k_values:
        knn = KNeighborsClassifier(n_neighbors=int(k_val))
        scores = cross_val_score(knn, X_train_df, y_train_s, cv=cv, scoring="accuracy")
        accuracies.append(float(scores.mean()))

    best_idx = int(np.argmax(accuracies))
    best_k = int(k_values[best_idx])
    best_accuracy = float(accuracies[best_idx])

    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=120)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fbfdf9")
    ax.plot(
        k_values,
        accuracies,
        marker="o",
        linestyle="-",
        linewidth=2.2,
        markersize=6,
        color="#668957",
    )
    ax.scatter([best_k], [best_accuracy], color="#344337", s=70, zorder=5)
    ax.set_title("Precision en fonction du nombre de voisins (k)", fontsize=13, fontweight="bold", color="#344337", pad=12)
    ax.set_xlabel("Nombre de voisins (k)", fontsize=11, color="#344337")
    ax.set_ylabel(f"Precision moyenne (CV={cv})", fontsize=11, color="#344337")
    ax.set_xticks(k_values)
    ax.tick_params(colors="#758174")
    ax.grid(True, linestyle="--", alpha=0.55, color="#cfe0c6")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#dfe9da")
    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    chart_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    return {
        "chart_b64": chart_b64,
        "best_k": best_k,
        "best_accuracy": best_accuracy,
        "cv": cv,
        "k_values": [int(val) for val in k_values],
        "accuracies": accuracies,
    }
