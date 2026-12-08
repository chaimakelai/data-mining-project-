"""Routes Flask du module KNN / Naïve Bayes (Blueprint autonome).

Pour l'activer, dans app.py :
    from modules.knn_nb_routes import knn_nb_bp
    app.register_blueprint(knn_nb_bp)
La page est ensuite disponible sur /knn-nb/
"""

import pandas as pd
from flask import Blueprint, jsonify, render_template, request
from sklearn.metrics import accuracy_score

from modules.models_knn_nb import save_model, train_model

knn_nb_bp = Blueprint("knn_nb", __name__, url_prefix="/knn-nb")

# Dataset propre à ce module (n'utilise pas la config des autres membres).
_state = {"dataset": None}


@knn_nb_bp.get("/")
def page():
    return render_template("knn_nb.html")


@knn_nb_bp.post("/api/load-dataset")
def load_dataset():
    file = request.files.get("dataset")
    if not file or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Choisis un fichier CSV prétraité."}), 400
    try:
        # sep=None détecte ',' ou ';' ; decimal=',' lit aussi les fichiers européens.
        dataframe = pd.read_csv(file, sep=None, engine="python", decimal=",")
        _state["dataset"] = dataframe
        return jsonify({"filename": file.filename, "rows": len(dataframe),
                        "columns": dataframe.columns.tolist()})
    except Exception as error:
        return jsonify({"error": f"Impossible de lire le CSV : {error}"}), 400


@knn_nb_bp.post("/api/train")
def train():
    payload = request.get_json(silent=True) or {}
    try:
        algorithm = payload.get("algorithm")
        target = payload.get("target_column")
        train_percentage = int(payload.get("train_percentage", 80))
        if _state["dataset"] is None:
            raise ValueError("Charge d'abord un dataset prétraité.")
        k = int(payload.get("k", 5))
        model_type = payload.get("model_type", "gaussian")
        training = train_model(_state["dataset"], target, algorithm, train_percentage, k, model_type)
        model_path = save_model(training, "knn_model.joblib" if algorithm == "knn" else "naive_bayes_model.joblib")
        return jsonify({
            "message": "Modèle entraîné et sauvegardé avec succès.",
            "model_path": model_path,
            "train_rows": training["train_rows"],
            "test_rows": training["test_rows"],
            "predictions": training["predictions"].tolist(),
            "actual_values": training["actual_values"].tolist(),
            "model_parameters": training["parameters"],
        })
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400


def score_model(algorithm, target, train_percentage, k=5):
    """Retourne l'accuracy pour les graphiques comparatifs."""
    if _state["dataset"] is None:
        raise ValueError("Charge d'abord un dataset prétraité.")
    result = train_model(_state["dataset"], target, algorithm, train_percentage, k, "gaussian")
    return round(float(accuracy_score(result["actual_values"], result["predictions"])), 4)


@knn_nb_bp.post("/api/comparison")
def comparison():
    """Compare KNN et GaussianNB pour tous les taux de 70 % à 80 %."""
    payload = request.get_json(silent=True) or {}
    try:
        target = payload.get("target_column")
        k = int(payload.get("k", 5))
        points = [{"train_percentage": p,
                   "knn": score_model("knn", target, p, k),
                   "naive_bayes": score_model("naive_bayes", target, p)} for p in range(70, 81)]
        return jsonify({"points": points})
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400


@knn_nb_bp.post("/api/k-curve")
def k_curve():
    """Accuracy KNN pour les k impairs de 1 à 15."""
    payload = request.get_json(silent=True) or {}
    try:
        target = payload.get("target_column")
        train_percentage = int(payload.get("train_percentage", 80))
        points = [{"k": k, "accuracy": score_model("knn", target, train_percentage, k)}
                  for k in range(1, 16, 2)]
        return jsonify({"points": points})
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400
