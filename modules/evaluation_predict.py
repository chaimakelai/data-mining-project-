"""Entraînement unifié, évaluation complète et prédiction sur de nouvelles données."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, label_binarize

from modules.data_loader import MODELS_DIR, ensure_storage_dirs, fig_to_base64
from modules.models_trees import train_decision_tree

LEGACY_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _prepare_xy(
    dataframe: pd.DataFrame,
    target_column: str,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, LabelEncoder | None, list[str]]:
    """Valide et sépare X et y à partir du dataset prétraité."""
    if target_column not in dataframe.columns:
        raise ValueError("Choisissez une colonne cible valide.")

    data = dataframe.dropna(subset=[target_column]).copy()
    if data.empty:
        raise ValueError("La colonne cible ne contient aucune valeur exploitable.")

    if feature_columns:
        selected_features = [c for c in feature_columns if c in data.columns and c != target_column]
    else:
        selected_features = [c for c in data.columns if c != target_column]

    if not selected_features:
        raise ValueError("Sélectionnez au moins une variable d'entrée (X).")

    X = data[selected_features].copy()
    if X.isna().any().any():
        missing_cols = [c for c in X.columns if X[c].isna().any()]
        raise ValueError(
            f"Valeurs manquantes détectées dans {', '.join(missing_cols)}. "
            "Veuillez d'abord les imputer dans l'onglet Prétraitement."
        )

    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise ValueError(
            f"Les colonnes d'entrée suivantes ne sont pas numériques : {', '.join(non_numeric)}. "
            "Encodez-les d'abord dans l'onglet Prétraitement (One-Hot / Ordinal)."
        )

    y_raw = data[target_column]
    if y_raw.nunique() < 2:
        raise ValueError("La variable cible doit contenir au moins 2 classes distinctes.")

    if pd.api.types.is_float_dtype(y_raw) and y_raw.nunique() > 20:
        raise ValueError(
            f"La variable cible « {target_column} » semble continue ({y_raw.nunique()} valeurs). "
            "Choisissez une colonne de classes discrètes pour la classification."
        )

    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y_raw.astype(str))
    class_names = [str(c) for c in target_encoder.classes_]
    return X, y_encoded, target_encoder, class_names


def _fit_scaler_no_leakage(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler_option: str,
) -> tuple[np.ndarray, np.ndarray, Any, str]:
    """Applique la normalisation uniquement sur Train puis transforme Test (zéro Data Leakage)."""
    X_tr = X_train.to_numpy(dtype=float)
    X_te = X_test.to_numpy(dtype=float)
    if scaler_option == "standard":
        scaler = StandardScaler()
        return scaler.fit_transform(X_tr), scaler.transform(X_te), scaler, "StandardScaler (fit sur Train)"
    if scaler_option == "minmax":
        scaler = MinMaxScaler()
        return scaler.fit_transform(X_tr), scaler.transform(X_te), scaler, "MinMaxScaler (fit sur Train)"
    return X_tr, X_te, None, "Aucune (données déjà préparées)"


def _plot_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], title: str) -> str:
    """Trace la matrice de confusion brute et normalisée côte à côte."""
    cm = confusion_matrix(y_true, y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
    )
    axes[0].set_title("Matrice de confusion (Effectifs)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Classe prédite")
    axes[0].set_ylabel("Classe réelle")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        vmin=0,
        vmax=1,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
    )
    axes[1].set_title("Matrice de confusion (Normalisée)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Classe prédite")
    axes[1].set_ylabel("Classe réelle")

    fig.suptitle(title, fontsize=12, fontweight="bold", color="#4a5d43")
    fig.tight_layout()
    return fig_to_base64(fig)


def _plot_roc_curve(
    y_true: np.ndarray,
    probabilities: np.ndarray | None,
    class_names: list[str],
    title: str,
) -> tuple[str | None, float | None]:
    """Trace la courbe ROC (binaire ou multiclasse OvR) et retourne (image_b64, auc_score)."""
    if probabilities is None or len(np.unique(y_true)) < 2:
        return None, None

    n_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    auc_value: float | None = None

    try:
        if n_classes == 2:
            probs_pos = probabilities[:, 1]
            fpr, tpr, _ = roc_curve(y_true, probs_pos)
            auc_value = round(float(auc(fpr, tpr)), 4)
            ax.plot(fpr, tpr, lw=2.3, color="#527741", label=f"ROC {class_names[1]} (AUC = {auc_value:.4f})")
        else:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            aucs = []
            palette = sns.color_palette("tab10", n_classes)
            for idx in range(n_classes):
                if y_bin[:, idx].sum() == 0 or y_bin[:, idx].sum() == len(y_true):
                    continue
                fpr, tpr, _ = roc_curve(y_bin[:, idx], probabilities[:, idx])
                c_auc = auc(fpr, tpr)
                aucs.append(c_auc)
                ax.plot(fpr, tpr, lw=1.8, color=palette[idx], label=f"{class_names[idx]} (AUC = {c_auc:.3f})")
            if aucs:
                auc_value = round(float(np.mean(aucs)), 4)

        ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Aléatoire (AUC = 0.50)")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.03])
        ax.set_xlabel("Taux de faux positifs (FPR)")
        ax.set_ylabel("Taux de vrais positifs (TPR)")
        ax.set_title(title, fontsize=11, fontweight="bold", color="#4a5d43")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.45)
        fig.tight_layout()
        return fig_to_base64(fig), auc_value
    except Exception:
        plt.close(fig)
        return None, None


def _plot_knn_k_curve(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    metric: str,
    chosen_k: int,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Trace l'évolution de l'Accuracy KNN pour k impair de 1 à 15."""
    max_k = min(15, len(X_train_scaled))
    ks = [k for k in range(1, max_k + 1, 2)]
    if not ks:
        return None, []
    points = []
    for k_val in ks:
        clf = KNeighborsClassifier(n_neighbors=k_val, metric=metric)
        clf.fit(X_train_scaled, y_train)
        pred = clf.predict(X_test_scaled)
        points.append({"k": k_val, "accuracy": round(float(accuracy_score(y_test, pred)), 4)})

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.plot([p["k"] for p in points], [p["accuracy"] for p in points], marker="o", lw=2.3, color="#e0aa3e")
    if chosen_k in ks:
        chosen_acc = next(p["accuracy"] for p in points if p["k"] == chosen_k)
        ax.scatter([chosen_k], [chosen_acc], color="#527741", s=95, zorder=5, label=f"k choisi = {chosen_k}")
        ax.legend(loc="lower right")
    ax.set_xticks(ks)
    ax.set_title("Accuracy KNN en fonction du nombre de voisins k", fontsize=11, fontweight="bold", color="#4a5d43")
    ax.set_xlabel("Nombre de voisins (k)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig_to_base64(fig), points


def _compute_metrics(
    y_test: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray | None,
    class_names: list[str],
    algo_label: str,
) -> dict[str, Any]:
    """Calcule l'ensemble des métriques de classification et génère Confusion Matrix + ROC."""
    acc = round(float(accuracy_score(y_test, predictions)), 4)
    prec_w = round(float(precision_score(y_test, predictions, average="weighted", zero_division=0)), 4)
    rec_w = round(float(recall_score(y_test, predictions, average="weighted", zero_division=0)), 4)
    f1_w = round(float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4)
    prec_m = round(float(precision_score(y_test, predictions, average="macro", zero_division=0)), 4)
    rec_m = round(float(recall_score(y_test, predictions, average="macro", zero_division=0)), 4)
    f1_m = round(float(f1_score(y_test, predictions, average="macro", zero_division=0)), 4)

    labels_idx = list(range(len(class_names)))
    report_dict = classification_report(
        y_test,
        predictions,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = [
        {
            "class_name": cname,
            "precision": round(float(report_dict[cname]["precision"]), 4),
            "recall": round(float(report_dict[cname]["recall"]), 4),
            "f1_score": round(float(report_dict[cname]["f1-score"]), 4),
            "support": int(report_dict[cname]["support"]),
        }
        for cname in class_names
        if cname in report_dict
    ]

    cm_plot = _plot_confusion_matrices(y_test, predictions, class_names, f"Matrice de confusion — {algo_label}")
    roc_plot, roc_auc = _plot_roc_curve(y_test, probabilities, class_names, f"Courbe ROC & AUC — {algo_label}")

    if roc_auc is None and probabilities is not None:
        try:
            if len(class_names) == 2:
                roc_auc = round(float(roc_auc_score(y_test, probabilities[:, 1])), 4)
            else:
                roc_auc = round(float(roc_auc_score(y_test, probabilities, multi_class="ovr", average="macro")), 4)
        except Exception:
            roc_auc = None

    return {
        "metrics": {
            "accuracy": acc,
            "precision_weighted": prec_w,
            "recall_weighted": rec_w,
            "f1_weighted": f1_w,
            "precision_macro": prec_m,
            "recall_macro": rec_m,
            "f1_macro": f1_m,
            "roc_auc": roc_auc,
        },
        "per_class": per_class,
        "confusion_matrix_plot": cm_plot,
        "roc_plot": roc_plot,
    }


def train_and_evaluate_model(
    dataframe: pd.DataFrame,
    target_column: str,
    algorithm: str,
    feature_columns: list[str] | None = None,
    train_percentage: int = 80,
    scaler_option: str = "standard",
    k: int = 5,
    knn_metric: str = "euclidean",
    nb_type: str = "gaussian",
    max_depth: int | None = None,
    min_samples_split: int = 2,
    save_bundle: bool = True,
) -> dict[str, Any]:
    """Entraîne et évalue l'un des 4 modèles (KNN, Naïve Bayes, C4.5, CART) sans Data Leakage."""
    if not 50 <= train_percentage <= 90:
        raise ValueError("Le pourcentage d'entraînement doit être compris entre 50% et 90%.")

    X, y, target_encoder, class_names = _prepare_xy(dataframe, target_column, feature_columns)
    feature_names = X.columns.tolist()

    # Calcul des statistiques des features pour préremplir le formulaire de prédiction
    feature_stats = []
    for col in feature_names:
        s = X[col]
        uniq = sorted(s.unique().tolist())
        is_binary = set(uniq).issubset({0, 1, 0.0, 1.0}) and len(uniq) <= 2
        feature_stats.append({
            "name": col,
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "median": round(float(s.median()), 4),
            "is_binary": is_binary,
            "is_integer": pd.api.types.is_integer_dtype(s),
        })

    # Stratification si chaque classe possède au moins 2 exemples
    counts = np.bincount(y)
    stratify = y if counts.min() >= 2 else None
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, train_size=train_percentage / 100.0, random_state=42, stratify=stratify
    )

    # Normalisation sans Data Leakage (apprise sur Train uniquement)
    effective_scaler = scaler_option
    if algorithm == "naive_bayes" and nb_type in ("categorical", "multinomial"):
        effective_scaler = "none"
    X_train_arr, X_test_arr, scaler, scaler_desc = _fit_scaler_no_leakage(X_train_df, X_test_df, effective_scaler)

    extra_plots: dict[str, Any] = {}
    if algorithm == "knn":
        if k < 1 or k % 2 == 0:
            raise ValueError("Pour KNN, k doit être un entier impair positif (1, 3, 5, 7…).")
        if k > len(X_train_arr):
            raise ValueError(f"k ({k}) ne peut pas dépasser le nombre de lignes d'entraînement ({len(X_train_arr)}).")
        model = KNeighborsClassifier(n_neighbors=k, metric=knn_metric)
        model.fit(X_train_arr, y_train)
        predictions = model.predict(X_test_arr)
        probabilities = model.predict_proba(X_test_arr) if hasattr(model, "predict_proba") else None
        algo_label = "KNN (K-Nearest Neighbors)"
        parameters = {
            "Algorithme": algo_label,
            "Nombre de voisins (k)": k,
            "Distance": knn_metric,
            "Normalisation": scaler_desc,
        }
        k_plot, k_points = _plot_knn_k_curve(X_train_arr, X_test_arr, y_train, y_test, knn_metric, k)
        extra_plots["k_curve_plot"] = k_plot
        extra_plots["k_points"] = k_points

    elif algorithm == "naive_bayes":
        nb_map = {
            "gaussian": ("GaussianNB", GaussianNB),
            "categorical": ("CategoricalNB", CategoricalNB),
            "bernoulli": ("BernoulliNB", BernoulliNB),
            "multinomial": ("MultinomialNB", MultinomialNB),
        }
        if nb_type not in nb_map:
            raise ValueError("Type de Naïve Bayes invalide.")
        nb_name, nb_cls = nb_map[nb_type]
        if nb_type in ("categorical", "multinomial") and (X_train_arr.min() < 0 or X_test_arr.min() < 0):
            raise ValueError(
                f"{nb_name} exige des valeurs positives ou nulles (>= 0). "
                "Utilisez GaussianNB pour des données continues/standardisées, ou MinMaxScaler."
            )
        if nb_type == "categorical":
            # CategoricalNB exige des catégories entières >= 0 et échoue si une modalité test n'était pas en train
            n_cats = np.maximum(X_train_arr.max(axis=0), X_test_arr.max(axis=0)).astype(int) + 1
            model = CategoricalNB(min_categories=n_cats)
        else:
            model = nb_cls()
        model.fit(X_train_arr, y_train)
        predictions = model.predict(X_test_arr)
        probabilities = model.predict_proba(X_test_arr) if hasattr(model, "predict_proba") else None
        algo_label = f"Naïve Bayes ({nb_name})"
        parameters = {
            "Algorithme": "Naïve Bayes",
            "Variante": nb_name,
            "Normalisation": scaler_desc,
        }

    elif algorithm in ("c45", "cart"):
        tree_res = train_decision_tree(
            X_train_arr,
            X_test_arr,
            y_train,
            y_test,
            algorithm=algorithm,
            feature_names=feature_names,
            class_names=class_names,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
        )
        model = tree_res["model"]
        predictions = tree_res["predictions"]
        probabilities = tree_res["probabilities"]
        parameters = tree_res["parameters"]
        parameters["Normalisation"] = scaler_desc
        algo_label = parameters["Algorithme"]
        extra_plots["depth_curve_plot"] = tree_res["depth_curve_plot"]
        extra_plots["tree_plot"] = tree_res["tree_plot"]
        extra_plots["tree_display_note"] = tree_res["tree_display_note"]
        extra_plots["depth_points"] = tree_res["depth_points"]
    else:
        raise ValueError("Algorithme invalide. Choisissez knn, naive_bayes, c45 ou cart.")

    eval_data = _compute_metrics(y_test, predictions, probabilities, class_names, algo_label)
    model_id = None
    if save_bundle:
        ensure_storage_dirs()
        model_id = f"{algorithm}_{datetime.now().strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
        bundle = {
            "model_id": model_id,
            "algorithm": algorithm,
            "algo_label": algo_label,
            "model": model,
            "scaler": scaler,
            "target_column": target_column,
            "target_encoder": target_encoder,
            "feature_names": feature_names,
            "feature_stats": feature_stats,
            "class_names": class_names,
            "parameters": parameters,
            "metrics": eval_data["metrics"],
            "train_rows": int(len(X_train_arr)),
            "test_rows": int(len(X_test_arr)),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        joblib.dump(bundle, MODELS_DIR / f"{model_id}.joblib")

    return {
        "model_id": model_id,
        "algorithm": algorithm,
        "algo_label": algo_label,
        "train_rows": int(len(X_train_arr)),
        "test_rows": int(len(X_test_arr)),
        "train_percentage": train_percentage,
        "test_percentage": 100 - train_percentage,
        "target_column": target_column,
        "feature_names": feature_names,
        "class_names": class_names,
        "parameters": parameters,
        "metrics": eval_data["metrics"],
        "per_class": eval_data["per_class"],
        "confusion_matrix_plot": eval_data["confusion_matrix_plot"],
        "roc_plot": eval_data["roc_plot"],
        **extra_plots,
    }


def compare_all_algorithms(
    dataframe: pd.DataFrame,
    target_column: str,
    feature_columns: list[str] | None = None,
    train_percentage: int = 80,
    scaler_option: str = "standard",
    k: int = 5,
    max_depth: int | None = None,
) -> dict[str, Any]:
    """Compare KNN, Naïve Bayes (GaussianNB), C4.5 et CART sur le même découpage Train/Test."""
    configs = [
        ("knn", {"k": k, "knn_metric": "euclidean", "scaler_option": scaler_option if scaler_option != "none" else "standard"}),
        ("naive_bayes", {"nb_type": "gaussian", "scaler_option": scaler_option}),
        ("c45", {"max_depth": max_depth, "scaler_option": scaler_option}),
        ("cart", {"max_depth": max_depth, "scaler_option": scaler_option}),
    ]
    rows = []
    for algo, kwargs in configs:
        res = train_and_evaluate_model(
            dataframe=dataframe,
            target_column=target_column,
            algorithm=algo,
            feature_columns=feature_columns,
            train_percentage=train_percentage,
            save_bundle=True,
            **kwargs,
        )
        m = res["metrics"]
        rows.append({
            "model_id": res["model_id"],
            "algorithm": algo,
            "label": res["algo_label"],
            "accuracy": m["accuracy"],
            "precision": m["precision_weighted"],
            "recall": m["recall_weighted"],
            "f1": m["f1_weighted"],
            "roc_auc": m["roc_auc"],
        })

    # Graphique comparatif des 4 algorithmes
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    labels = [r["label"].replace("Arbre de décision ", "") for r in rows]
    x = np.arange(len(labels))
    width = 0.2
    ax.bar(x - 1.5 * width, [r["accuracy"] for r in rows], width, label="Accuracy", color="#527741")
    ax.bar(x - 0.5 * width, [r["precision"] for r in rows], width, label="Precision", color="#3b82f6")
    ax.bar(x + 0.5 * width, [r["recall"] for r in rows], width, label="Recall", color="#e0aa3e")
    ax.bar(x + 1.5 * width, [r["f1"] for r in rows], width, label="F1-Score", color="#c95b5b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des 4 algorithmes sur le même jeu Train/Test", fontsize=11.5, fontweight="bold", color="#4a5d43")
    ax.legend(loc="lower right", ncol=4)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    fig.tight_layout()

    best = max(rows, key=lambda r: (r["accuracy"], r["f1"]))
    return {
        "rows": rows,
        "best_model": best,
        "comparison_plot": fig_to_base64(fig),
    }


def list_saved_models() -> list[dict[str, Any]]:
    """Liste tous les modèles sauvegardés (principaux + module KNN/NB existant)."""
    ensure_storage_dirs()
    models = []
    for path in sorted(MODELS_DIR.glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            bundle = joblib.load(path)
            models.append({
                "model_id": bundle.get("model_id", path.stem),
                "source": "principal",
                "algo_label": bundle.get("algo_label", bundle.get("algorithm", "Modèle")),
                "target_column": bundle.get("target_column", "—"),
                "accuracy": bundle.get("metrics", {}).get("accuracy"),
                "f1": bundle.get("metrics", {}).get("f1_weighted"),
                "feature_count": len(bundle.get("feature_names", [])),
                "created_at": bundle.get("created_at", ""),
            })
        except Exception:
            continue

    if LEGACY_MODELS_DIR.exists():
        for path in sorted(LEGACY_MODELS_DIR.glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True):
            models.append({
                "model_id": f"legacy::{path.stem}",
                "source": "knn_nb",
                "algo_label": f"Module KNN/NB ({path.stem})",
                "target_column": "Définie lors de l'entraînement",
                "accuracy": None,
                "f1": None,
                "feature_count": None,
                "created_at": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            })
    return models


def load_saved_model(model_id: str) -> dict[str, Any]:
    """Charge un bundle de modèle par son identifiant."""
    ensure_storage_dirs()
    if model_id.startswith("legacy::"):
        name = model_id.split("::", 1)[1]
        path = LEGACY_MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            raise ValueError("Modèle introuvable.")
        raw = joblib.load(path)
        model = raw["model"]
        n_features = getattr(model, "n_features_in_", None)
        classes = [str(c) for c in getattr(model, "classes_", [])]
        return {
            "model_id": model_id,
            "algo_label": f"Module KNN/NB ({name})",
            "model": model,
            "scaler": raw.get("scaler"),
            "target_column": "Cible",
            "target_encoder": None,
            "feature_names": [f"feature_{i + 1}" for i in range(n_features or 0)],
            "feature_stats": [{"name": f"feature_{i + 1}", "min": 0, "max": 100, "median": 0, "is_binary": False, "is_integer": False} for i in range(n_features or 0)],
            "class_names": classes,
            "parameters": {"Origine": "Module /knn-nb/"},
            "metrics": {},
        }

    path = MODELS_DIR / f"{model_id}.joblib"
    if not path.exists():
        raise ValueError("Modèle entraîné introuvable. Entraînez d'abord un modèle.")
    return joblib.load(path)


def predict_single_sample(bundle: dict[str, Any], raw_inputs: dict[str, Any]) -> dict[str, Any]:
    """Prédit la classe et les probabilités pour une nouvelle observation saisie par l'utilisateur."""
    feature_names = bundle.get("feature_names", [])
    if not feature_names:
        raise ValueError("Ce modèle ne contient pas la liste des variables d'entrée.")

    values = []
    for feat in feature_names:
        val_str = str(raw_inputs.get(feat, "")).strip().replace(",", ".")
        if val_str == "":
            raise ValueError(f"Veuillez saisir une valeur pour l'attribut « {feat} ».")
        try:
            values.append(float(val_str))
        except ValueError:
            raise ValueError(f"La valeur saisie pour « {feat} » doit être numérique (reçu : {val_str}).")

    X_new = np.array([values], dtype=float)
    scaler = bundle.get("scaler")
    if scaler is not None:
        X_new = scaler.transform(X_new)

    model = bundle["model"]
    pred_raw = model.predict(X_new)[0]

    target_encoder: LabelEncoder | None = bundle.get("target_encoder")
    if target_encoder is not None:
        predicted_label = str(target_encoder.inverse_transform([int(pred_raw)])[0])
    else:
        predicted_label = str(pred_raw)

    class_probabilities = []
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_new)[0]
        class_names = bundle.get("class_names") or [str(c) for c in getattr(model, "classes_", range(len(probs)))]
        for cname, prob in zip(class_names, probs):
            class_probabilities.append({
                "class_name": str(cname),
                "probability": round(float(prob) * 100, 2),
            })
        class_probabilities.sort(key=lambda item: item["probability"], reverse=True)

    return {
        "predicted_class": predicted_label,
        "probabilities": class_probabilities,
        "inputs_used": dict(zip(feature_names, values)),
    }


def predict_batch_dataframe(bundle: dict[str, Any], df_new: pd.DataFrame) -> pd.DataFrame:
    """Effectue une prédiction par lot sur un DataFrame contenant les colonnes attendues."""
    feature_names = bundle.get("feature_names", [])
    missing_cols = [c for c in feature_names if c not in df_new.columns]
    if missing_cols:
        raise ValueError(f"Colonnes manquantes dans le fichier à prédire : {', '.join(missing_cols)}")

    X_new = df_new[feature_names].copy()
    for col in feature_names:
        X_new[col] = pd.to_numeric(X_new[col], errors="coerce")
    if X_new.isna().any().any():
        raise ValueError("Le fichier à prédire contient des valeurs manquantes ou non numériques.")

    X_arr = X_new.to_numpy(dtype=float)
    if bundle.get("scaler") is not None:
        X_arr = bundle["scaler"].transform(X_arr)

    preds = bundle["model"].predict(X_arr)
    target_encoder: LabelEncoder | None = bundle.get("target_encoder")
    if target_encoder is not None:
        labels = [str(x) for x in target_encoder.inverse_transform(preds.astype(int))]
    else:
        labels = [str(x) for x in preds]

    out = df_new.copy()
    out["Prediction"] = labels
    return out
