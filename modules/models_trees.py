"""Module Arbres de Décision : C4.5 (criterion='entropy') et CART (criterion='gini')."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

from modules.data_loader import fig_to_base64


def train_decision_tree(
    X_train,
    X_test,
    y_train,
    y_test,
    algorithm: str,
    feature_names: list[str],
    class_names: list[str],
    max_depth: int | None = None,
    min_samples_split: int = 2,
) -> dict[str, Any]:
    """Entraîne un arbre C4.5 (entropy) ou CART (gini) et génère ses courbes/visualisation."""
    if algorithm == "c45":
        criterion = "entropy"
        algo_label = "Arbre de décision C4.5"
    elif algorithm == "cart":
        criterion = "gini"
        algo_label = "Arbre de décision CART"
    else:
        raise ValueError("Algorithme d'arbre non reconnu (choisissez 'c45' ou 'cart').")

    if min_samples_split < 2:
        raise ValueError("min_samples_split doit être supérieur ou égal à 2.")
    if max_depth is not None and max_depth < 1:
        raise ValueError("La profondeur maximale (max_depth) doit être >= 1.")

    # Arbre complet pour connaître la profondeur maximale possible
    full_tree = DecisionTreeClassifier(criterion=criterion, random_state=42)
    full_tree.fit(X_train, y_train)
    max_possible_depth = max(1, int(full_tree.get_depth()))

    # Modèle final avec la profondeur choisie (ou illimitée si None)
    model = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    # Courbe d'évolution des métriques en fonction de la profondeur
    depth_upper = min(max_possible_depth, 25)
    depth_points = []
    for depth in range(1, depth_upper + 1):
        probe = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=depth,
            min_samples_split=min_samples_split,
            random_state=42,
        )
        probe.fit(X_train, y_train)
        pred_d = probe.predict(X_test)
        depth_points.append({
            "depth": depth,
            "accuracy": round(float(accuracy_score(y_test, pred_d)), 4),
            "precision": round(float(precision_score(y_test, pred_d, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred_d, average="weighted", zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred_d, average="weighted", zero_division=0)), 4),
        })

    depth_curve_b64 = _plot_depth_metrics_curve(depth_points, algo_label)
    tree_plot_b64, display_note = _plot_tree_diagram(model, feature_names, class_names, algo_label)

    actual_depth = int(model.get_depth())
    return {
        "model": model,
        "predictions": predictions,
        "probabilities": probabilities,
        "parameters": {
            "Algorithme": algo_label,
            "Critère": f"{criterion} ({'Gain information / Entropie' if criterion == 'entropy' else 'Impureté de Gini'})",
            "Profondeur demandée": max_depth if max_depth is not None else "Illimitée",
            "Profondeur obtenue": actual_depth,
            "Profondeur max possible": max_possible_depth,
            "Nombre de feuilles": int(model.get_n_leaves()),
            "min_samples_split": min_samples_split,
        },
        "depth_points": depth_points,
        "depth_curve_plot": depth_curve_b64,
        "tree_plot": tree_plot_b64,
        "tree_display_note": display_note,
    }


def _plot_depth_metrics_curve(depth_points: list[dict[str, Any]], algo_label: str) -> str | None:
    """Trace Accuracy, Precision, Recall et F1 selon la profondeur de l'arbre."""
    if not depth_points:
        return None
    depths = [p["depth"] for p in depth_points]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(depths, [p["accuracy"] for p in depth_points], marker="o", label="Accuracy (Exactitude)", color="#527741")
    ax.plot(depths, [p["precision"] for p in depth_points], marker="s", label="Precision", color="#3b82f6")
    ax.plot(depths, [p["recall"] for p in depth_points], marker="^", label="Recall (Rappel)", color="#e0aa3e")
    ax.plot(depths, [p["f1"] for p in depth_points], marker="d", label="F1-Score", color="#c95b5b")
    ax.set_title(f"Évolution des métriques selon la profondeur — {algo_label}", fontsize=11, fontweight="bold", color="#4a5d43")
    ax.set_xlabel("Profondeur de l'arbre (max_depth)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig_to_base64(fig)


def _plot_tree_diagram(
    model: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    algo_label: str,
) -> tuple[str, str | None]:
    """Génère le graphique de l'arbre de décision (limité à 4 niveaux pour la lisibilité)."""
    actual_depth = int(model.get_depth())
    display_depth = min(actual_depth, 4) if actual_depth > 4 else None
    note = (
        f"L'arbre réel a une profondeur de {actual_depth}. Affichage limité aux 4 premiers niveaux pour préserver la lisibilité."
        if display_depth is not None
        else None
    )

    width = min(22, max(10, 4 + 2.5 * (display_depth or actual_depth)))
    height = min(12, max(5.5, 2.2 * ((display_depth or actual_depth) + 1)))
    fig, ax = plt.subplots(figsize=(width, height))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=[str(c) for c in class_names],
        filled=True,
        rounded=True,
        max_depth=display_depth,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(f"{algo_label} (profondeur = {actual_depth})", fontsize=12, fontweight="bold", color="#4a5d43")
    fig.tight_layout()
    return fig_to_base64(fig), note
