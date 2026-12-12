# ==========================================
# IMPORTATION DES BIBLIOTHEQUES
# ==========================================

import base64
from io import BytesIO

import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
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


def _figure_to_base64(fig):
    """Convertit une figure Matplotlib en image PNG encodée en base64."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _style_axis(ax):
    """Applique le thème visuel clair et vert doux aux axes Matplotlib."""
    ax.set_facecolor("#fbfdf9")
    ax.tick_params(colors="#758174")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#dfe9da")


# ==========================================
# 1. EVALUATION DES MODELES
# ==========================================

def _align_probability_scores(y_true, y_score, model_classes=None):
    """Aligne les colonnes de probabilités sur les classes présentes dans y_true."""
    if y_score is None:
        return None

    scores = np.asarray(y_score)
    if scores.ndim != 2 or scores.shape[0] != len(y_true):
        return None

    classes = np.unique(y_true)
    fitted_classes = (
        np.asarray(model_classes)
        if model_classes is not None
        else classes
    )
    if scores.shape[1] != len(fitted_classes):
        return None

    class_indices = []
    for label in classes:
        matches = np.flatnonzero(fitted_classes == label)
        if len(matches) != 1:
            return None
        class_indices.append(int(matches[0]))

    return scores[:, class_indices]


def evaluate_model(y_true, y_pred, y_score=None, model_classes=None):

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
            aligned_scores = _align_probability_scores(
                y_true, y_score, model_classes
            )
            if aligned_scores is None:
                return results

            if len(classes) == 2:
                results["auc"] = roc_auc_score(
                    y_true,
                    aligned_scores[:, 1]
                )

            else:

                results["auc"] = roc_auc_score(
                    y_true,
                    aligned_scores,
                    multi_class="ovr",
                    average="weighted"
                )

        except (ValueError, IndexError):
            results["auc"] = None

    return results


# ==========================================
# 2. EVALUATION DES QUATRE ALGORITHMES
# ==========================================

def prepare_model_input(model, features):
    """Aligne les colonnes d'entrée sur celles utilisées pendant l'entraînement."""
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        return features
    if not isinstance(features, pd.DataFrame):
        raise ValueError(
            "Ce modèle attend un tableau avec les mêmes colonnes qu'à l'entraînement."
        )

    missing_columns = [
        column for column in feature_names if column not in features.columns
    ]
    if missing_columns:
        raise ValueError(
            "Colonnes utilisées lors de l'entraînement absentes des données "
            f"d'évaluation : {', '.join(map(str, missing_columns))}."
        )
    return features.loc[:, list(feature_names)]


def evaluate_all_models(models, X_test, y_test):

    all_results = {}

    for name, model in models.items():
        model_features = prepare_model_input(model, X_test)

        y_pred = model.predict(model_features)

        y_score = None

        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(model_features)

        results = evaluate_model(
            y_test,
            y_pred,
            y_score,
            getattr(model, "classes_", None),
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

def plot_confusion_matrix(
    y_true, y_pred, title="Matrice de confusion", class_names=None
):

    cm = confusion_matrix(y_true, y_pred)
    class_labels = np.unique(
        np.concatenate([np.asarray(y_true), np.asarray(y_pred)])
    )
    names_by_label = {str(key): value for key, value in (class_names or {}).items()}
    labels = [
        names_by_label.get(str(label), str(label))
        for label in class_labels
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    fig.patch.set_facecolor("#ffffff")
    cmap = sns.light_palette("#668957", as_cmap=True)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        linewidths=0.8,
        linecolor="#e8efe4",
        ax=ax,
    )

    ax.set_title(title, fontsize=13, fontweight="bold", color="#344337", pad=12)
    ax.set_xlabel("Valeurs prédites", fontsize=11, color="#344337")
    ax.set_ylabel("Valeurs réelles", fontsize=11, color="#344337")

    fig.tight_layout()
    return _figure_to_base64(fig)


# ==========================================
# 5. COURBE ROC
# ==========================================

def plot_roc_curve(
    y_true, y_score, title="Courbe ROC", model_classes=None, class_names=None
):

    if y_score is None:
        return None

    classes = np.unique(y_true)
    if len(classes) < 2:
        return None

    aligned_scores = _align_probability_scores(y_true, y_score, model_classes)
    if aligned_scores is None:
        return None

    names_by_label = {str(key): value for key, value in (class_names or {}).items()}
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    fig.patch.set_facecolor("#ffffff")
    _style_axis(ax)

    if len(classes) == 2:

        fpr, tpr, thresholds = roc_curve(
            y_true,
            aligned_scores[:, 1],
            pos_label=classes[1]
        )

        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            color="#668957",
            linewidth=2.2,
            label=(
                f"ROC — {names_by_label.get(str(classes[1]), str(classes[1]))} "
                f"(AUC = {roc_auc:.2f})"
            )
        )

    else:

        y_true_bin = label_binarize(
            y_true,
            classes=classes
        )
        palette = ["#668957", "#344337", "#8fb37e", "#c29b45", "#6e8b9c"]

        for i, class_label in enumerate(classes):

            fpr, tpr, thresholds = roc_curve(
                y_true_bin[:, i],
                aligned_scores[:, i]
            )

            roc_auc = auc(fpr, tpr)

            ax.plot(
                fpr,
                tpr,
                color=palette[i % len(palette)],
                linewidth=2.0,
                label=(
                    f"{names_by_label.get(str(class_label), str(class_label))} "
                    f"(AUC = {roc_auc:.2f})"
                )
            )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#9aa596",
        linewidth=1.3,
    )

    ax.set_xlabel("False Positive Rate", fontsize=11, color="#344337")
    ax.set_ylabel("True Positive Rate", fontsize=11, color="#344337")
    ax.set_title(title, fontsize=13, fontweight="bold", color="#344337", pad=12)

    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e8efe4")
    ax.grid(True, linestyle="--", alpha=0.5, color="#cfe0c6")

    fig.tight_layout()
    return _figure_to_base64(fig)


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

    if not models_results:
        return None

    df = compare_models(models_results)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    fig.patch.set_facecolor("#ffffff")
    _style_axis(ax)

    df[
        ["accuracy", "precision", "recall", "f1_score"]
    ].plot(
        kind="bar",
        color=["#668957", "#8fb37e", "#b5cfa7", "#d8e5c5"],
        edgecolor="#ffffff",
        ax=ax,
    )

    ax.set_title(
        "Comparaison des performances des modèles",
        fontsize=13,
        fontweight="bold",
        color="#344337",
        pad=34,
    )

    ax.set_xlabel("Algorithmes", fontsize=11, color="#344337")
    ax.set_ylabel("Scores", fontsize=11, color="#344337")

    ax.set_ylim(0, 1.05)

    ax.tick_params(axis="x", rotation=0)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e8efe4",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.5, color="#cfe0c6")

    fig.tight_layout()
    return _figure_to_base64(fig)


# ==========================================
# 8. PRECISION SELON K POUR KNN
# ==========================================

def plot_knn_k_curve(
    X_train,
    X_test,
    y_train,
    y_test
):

    upper_k = min(20, len(X_train))
    if upper_k < 1:
        return None

    k_values = range(1, upper_k + 1)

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

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.patch.set_facecolor("#ffffff")
    _style_axis(ax)

    ax.plot(
        list(k_values),
        precision_scores,
        marker="o",
        color="#668957",
        linewidth=2.2,
    )

    ax.set_title("Précision selon K - KNN", fontsize=13, fontweight="bold", color="#344337", pad=12)
    ax.set_xlabel("Nombre de voisins (K)", fontsize=11, color="#344337")
    ax.set_ylabel("Precision", fontsize=11, color="#344337")

    ax.set_xticks(list(k_values))

    ax.grid(True, linestyle="--", alpha=0.5, color="#cfe0c6")

    fig.tight_layout()
    return _figure_to_base64(fig)


# ==========================================
# 8. PRECISION SELON K POUR KNN
# ==========================================

def plot_knn_k_curve(
    X_train,
    X_test,
    y_train,
    y_test
):

    k_values = range(1, 21,2)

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

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    fig.patch.set_facecolor("#ffffff")
    _style_axis(ax)

    ax.plot(
        list(depths),
        c45_scores,
        marker="o",
        color="#668957",
        linewidth=2.2,
        label="C4.5"
    )

    ax.plot(
        list(depths),
        cart_scores,
        marker="s",
        color="#344337",
        linewidth=2.0,
        linestyle="--",
        label="CART"
    )

    ax.set_title("Précision selon la profondeur", fontsize=13, fontweight="bold", color="#344337", pad=12)
    ax.set_xlabel("Profondeur de l'arbre", fontsize=11, color="#344337")
    ax.set_ylabel("Precision", fontsize=11, color="#344337")
    ax.set_xticks(list(depths))

    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e8efe4")
    ax.grid(True, linestyle="--", alpha=0.5, color="#cfe0c6")

    fig.tight_layout()
    return _figure_to_base64(fig)
