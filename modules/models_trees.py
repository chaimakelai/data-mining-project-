import base64
import io
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree


ALGORITHMS = {
    "cart": {
        "label": "CART",
        "full_name": "Arbre de Décision CART",
        "criterion": "gini",
        "criterion_label": "Indice de Gini",
    },
    "c45": {
        "label": "C4.5",
        "full_name": "Arbre de Décision C4.5",
        "criterion": "entropy",
        "criterion_label": "Entropie / Gain d'information",
    },
}


def _figure_to_base64(fig):
    """Convertit une figure Matplotlib en image PNG encodee en base64."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _validate_inputs(X_train, y_train):
    """Verifie que les donnees fournies sont pretes pour lentrainement """
    if X_train is None or y_train is None or len(X_train) < 2:
        raise ValueError("Les donnees d'entrenement doivent contenir au moins 2 echantillons.")

    if isinstance(X_train, pd.DataFrame):
        if X_train.shape[1] < 1:
            raise ValueError("Les donnees doivent contenir au moins une variable explicative.")
        if X_train.isna().any().any():
            raise ValueError(
                "Les variables explicatives contiennent des valeurs manquantes. "
                "Veuillez d'abord effectuer le pretraitement."
            )
        non_numeric_cols = X_train.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()
        if non_numeric_cols:
            raise ValueError(
                "Certaines variables explicatives ne sont pas numeriques "
                f"({', '.join(map(str, non_numeric_cols))}). "
                "Veuillez d'abord effectuer le pretraitement (encodage)."
            )
        feature_names = [str(col) for col in X_train.columns]
    else:
        arr = np.asarray(X_train)
        if arr.ndim != 2 or arr.shape[1] < 1:
            raise ValueError("Les donnees doivent contenir au moins une variable explicative.")
        feature_names = [f"x{i}" for i in range(arr.shape[1])]

    y_series = pd.Series(y_train)
    if y_series.isna().any():
        raise ValueError("La variable cible contient des valeurs manquantes.")
    if (
        pd.api.types.is_numeric_dtype(y_series)
        and not pd.api.types.is_bool_dtype(y_series)
        and y_series.nunique() > 30
    ):
        raise ValueError(
            f"La variable cible semble continue ({y_series.nunique()} valeurs numériques distinctes). "
            "Veuillez sélectionner une colonne de classe discrete."
        )
    if y_series.nunique() < 2:
        raise ValueError("La variable cible doit contenir au moins 2 classes distinctes.")

    return feature_names


def _render_tree_plot(clf, feature_names, class_names, algo_label):
    """Tracer l'arbre"""
    actual_depth = int(clf.get_depth())
    n_leaves = int(clf.get_n_leaves())
    display_depth = min(actual_depth, 6) if actual_depth > 0 else 1

    width = min(28, max(10, min(n_leaves, 2 ** display_depth) * 1.7))
    height = min(18, max(5, (display_depth + 1) * 2.1))
    fontsize = 9 if display_depth <= 3 else (7 if display_depth <= 5 else 6)

    fig, ax = plt.subplots(figsize=(width, height))
    plot_tree(
        clf,
        max_depth=6 if actual_depth > 6 else None,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=fontsize,
        ax=ax,
    )
    title = f"Arbre de Decision ({algo_label}) — Profondeur {actual_depth}"
    if actual_depth > 6:
        title += " (affichage limité aux 6 premiers niveaux)"
    ax.set_title(title, fontsize=13, fontweight="bold", color="#4e7338", pad=12)
    return _figure_to_base64(fig)


def get_max_possible_depth(
    X_train, y_train, model_type="cart", min_samples_split=2, random_state=42
):
    """Calcule la profondeur de l'arbre non limite avec les parametres choisis."""
    if model_type not in ALGORITHMS:
        raise ValueError("Algorithme invalide. Choisissez CART ou C4.5.")
    if min_samples_split < 2:
        raise ValueError("min_samples_split doit être superieur ou egal à 2.")

    _validate_inputs(X_train, y_train)
    full_tree = DecisionTreeClassifier(
        criterion=ALGORITHMS[model_type]["criterion"],
        min_samples_split=min_samples_split,
        random_state=random_state,
    )
    full_tree.fit(X_train, y_train)
    return max(1, int(full_tree.get_depth()))


def train_decision_tree_model(
    df=None,
    target_col=None,
    model_type="cart",
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    X_train=None,
    y_train=None,
    X_test=None,
):
    """Entraîner CART ou C4.5 et tracer l'arbre"""
    if model_type not in ALGORITHMS:
        raise ValueError("Algorithme invalide. Choisissez CART ou C4.5.")
    if min_samples_split < 2:
        raise ValueError("min_samples_split doit être superieur ou égal à 2.")

    if X_train is None or y_train is None:
        if df is None or df.empty:
            raise ValueError("Aucun dataset n'est disponible.")
        if target_col not in df.columns:
            raise ValueError("La variable cible sélectionnée est introuvable dans le dataset.")
        X_train = df.drop(columns=[target_col])
        y_train = df[target_col]

    feature_names = _validate_inputs(X_train, y_train)
    algo = ALGORITHMS[model_type]
    criterion = algo["criterion"]
    algo_label = algo["label"]

    max_possible_depth = get_max_possible_depth(
        X_train, y_train, model_type, min_samples_split, random_state
    )

    depth_warning = None
    if max_depth is None:
        chosen_depth = max_possible_depth
    elif max_depth < 1 or max_depth > max_possible_depth:
        depth_warning = (
            f"Profondeur demandee ({max_depth}) hors de [1, {max_possible_depth}]. "
            f"Utilisation de la profondeur maximale possible ({max_possible_depth})."
        )
        chosen_depth = max_possible_depth
    else:
        chosen_depth = int(max_depth)

    # Apprentissage avec la profondeur choisie
    clf = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=chosen_depth,
        min_samples_split=min_samples_split,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)

    class_names = [str(label) for label in clf.classes_]
    tree_image = _render_tree_plot(clf, feature_names, class_names, algo_label)

    return {
        "model": clf,
        "model_type": model_type,
        "algo_label": algo_label,
        "full_name": algo["full_name"],
        "criterion": criterion,
        "criterion_label": algo["criterion_label"],
        "max_possible_depth": max_possible_depth,
        "chosen_depth": chosen_depth,
        "actual_depth": int(clf.get_depth()),
        "n_leaves": int(clf.get_n_leaves()),
        "min_samples_split": min_samples_split,
        "random_state": random_state,
        "train_count": int(len(X_train)),
        "test_count": int(len(X_test)) if X_test is not None else "—",
        "feature_count": int(len(feature_names)),
        "feature_names": feature_names,
        "class_names": class_names,
        "depth_warning": depth_warning,
        "tree_image": tree_image,
    }


def save_tree_model(
    tree_result,
    filename,
    feature_names=None,
    target_name=None,
    class_names_map=None,
    scaler=None,
):
    """Sauvegarde l'arbre entraîné et ses métadonnées au format .joblib."""
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    path = folder / filename
    used_cols = [
        str(col)
        for col in (feature_names or tree_result.get("feature_names") or [])
    ]
    joblib.dump(
        {
            "model": tree_result["model"],
            "feature_names": used_cols,
            "used_cols": used_cols,
            "scaler": scaler,
            "target_name": str(target_name) if target_name is not None else None,
            "target_col": str(target_name) if target_name is not None else None,
            "class_names": dict(class_names_map or {}),
            "model_type": tree_result.get("model_type"),
            "algo_label": tree_result.get("algo_label"),
        },
        path,
    )
    return str(path)