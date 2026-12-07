# ==========================================
# IMPORTATION DES BIBLIOTHEQUES
# ==========================================

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc
)

from sklearn.preprocessing import label_binarize


# ==========================================
# 1. EVALUATION DES MODELES
# ==========================================

def evaluate_model(y_true, y_pred, y_score=None):

    results = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(y_true, y_pred),

        "auc": None
    }

    if y_score is not None:

        try:
            classes = np.unique(y_true)

            if len(classes) == 2:

                if y_score.ndim == 2:
                    y_score = y_score[:, 1]

                results["auc"] = roc_auc_score(
                    y_true,
                    y_score
                )

            else:

                results["auc"] = roc_auc_score(
                    y_true,
                    y_score,
                    multi_class="ovr",
                    average="weighted"
                )

        except (ValueError, IndexError):
            results["auc"] = None

    return results


# ==========================================
# 2. EVALUATION DES QUATRE ALGORITHMES
# ==========================================

def evaluate_all_models(models, X_test, y_test):

    all_results = {}

    for name, model in models.items():

        y_pred = model.predict(X_test)

        y_score = None

        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)

        results = evaluate_model(
            y_test,
            y_pred,
            y_score
        )

        all_results[name] = results

        print("\nEvaluation de", name)
        print("----------------------")

        for metric, value in results.items():
            print(metric, ":", value)

    return all_results


# ==========================================
# 3. PREDICTION D'UN NOUVEL EXEMPLE
# ==========================================

def predict_sample(model, sample):

    if isinstance(sample, dict):

        sample = pd.DataFrame([sample])

    elif isinstance(sample, pd.DataFrame):

        if len(sample) != 1:
            raise ValueError(
                "Une seule observation est attendue."
            )

    else:

        sample = np.asarray(sample).reshape(1, -1)

    prediction = model.predict(sample)

    return prediction[0]


# ==========================================
# 4. MATRICE DE CONFUSION
# ==========================================

def plot_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Matrice de confusion")
    plt.xlabel("Valeurs prédites")
    plt.ylabel("Valeurs réelles")

    plt.tight_layout()
    plt.show()


# ==========================================
# 5. COURBE ROC
# ==========================================

def plot_roc_curve(y_true, y_score):

    classes = np.unique(y_true)

    plt.figure(figsize=(7, 5))

    if len(classes) == 2:

        scores = (
            y_score[:, 1]
            if y_score.ndim == 2
            else y_score
        )
        fpr, tpr, thresholds = roc_curve(
            y_true,
            scores,
            pos_label=classes[1]
        )

        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            label=f"ROC curve (AUC = {roc_auc:.2f})"
        )

    else:

        y_true_bin = label_binarize(
            y_true,
            classes=classes
        )

        for i, class_label in enumerate(classes):

            fpr, tpr, thresholds = roc_curve(
                y_true_bin[:, i],
                y_score[:, i]
            )

            roc_auc = auc(fpr, tpr)

            plt.plot(
                fpr,
                tpr,
                label=f"Classe {class_label} (AUC = {roc_auc:.2f})"
            )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Courbe ROC")

    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()


# ==========================================
# 6. COMPARAISON DES MODELES
# ==========================================

def compare_models(models_results):

    df = pd.DataFrame(models_results).T

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "auc"
    ]

    df = df[metrics]

    print("\nComparaison des modèles :")

    print(df.round(4))

    return df


# ==========================================
# 7. VISUALISATION DE LA COMPARAISON
# ==========================================

def plot_model_comparison(models_results):

    df = compare_models(models_results)

    df[
        ["accuracy", "precision", "recall", "f1_score"]
    ].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title(
        "Comparaison des performances des modèles"
    )

    plt.xlabel("Algorithmes")
    plt.ylabel("Scores")

    plt.ylim(0, 1)

    plt.xticks(rotation=0)

    plt.legend(loc="lower right")

    plt.tight_layout()
    plt.show()


# ==========================================
# 8. PRECISION SELON K POUR KNN
# ==========================================

def plot_knn_k_curve(
    X_train,
    X_test,
    y_train,
    y_test
):

    k_values = range(1, 21)

    precision_scores = []

    for k in k_values:

        model = KNeighborsClassifier(
            n_neighbors=k
        )

        model.fit(
            X_train,
            y_train
        )

        y_pred = model.predict(X_test)

        precision = precision_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        precision_scores.append(precision)

    plt.figure(figsize=(8, 5))

    plt.plot(
        k_values,
        precision_scores,
        marker="o"
    )

    plt.title("Précision selon K - KNN")
    plt.xlabel("Nombre de voisins (K)")
    plt.ylabel("Precision")

    plt.xticks(list(k_values))

    plt.grid()

    plt.tight_layout()
    plt.show()


# ==========================================
# 9. PRECISION SELON LA PROFONDEUR DES ARBRES
# ==========================================

def plot_tree_depth_curve(
    X_train,
    X_test,
    y_train,
    y_test
):

    depths = range(1, 21)

    c45_scores = []
    cart_scores = []

    for depth in depths:

        # C4.5 (approximation avec entropy)

        c45_model = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=depth,
            random_state=42
        )

        c45_model.fit(
            X_train,
            y_train
        )

        c45_pred = c45_model.predict(X_test)

        c45_precision = precision_score(
            y_test,
            c45_pred,
            average="weighted",
            zero_division=0
        )

        c45_scores.append(c45_precision)

        # CART

        cart_model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            random_state=42
        )

        cart_model.fit(
            X_train,
            y_train
        )

        cart_pred = cart_model.predict(X_test)
        cart_precision = precision_score(
            y_test,
            cart_pred,
            average="weighted",
            zero_division=0
        )

        cart_scores.append(cart_precision)

    plt.figure(figsize=(9, 5))

    plt.plot(
        depths,
        c45_scores,
        marker="o",
        label="C4.5"
    )

    plt.plot(
        depths,
        cart_scores,
        marker="s",
        label="CART"
    )

    plt.title("Précision selon la profondeur")
    plt.xlabel("Profondeur de l'arbre")
    plt.ylabel("Precision")

    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()


# ==========================================
# 10. CHARGEMENT DU MODELE
# ==========================================

def load_model(model_path):

    model = joblib.load(model_path)

    return model


# ==========================================
# 11. PREDICTION AVEC UN MODELE CHOISI
# ==========================================

def predict_with_model(model_path, sample):

    model = load_model(model_path)

    result = predict_sample(
        model,
        sample
    )

    return result
