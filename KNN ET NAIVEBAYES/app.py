from pathlib import Path

from flask import Flask, jsonify, render_template, request
from sklearn.metrics import accuracy_score

from models_knn_nb import save_model, train_model


app = Flask(__name__)
app.config["DATASET"] = None


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/load-dataset")
def load_dataset():
    file = request.files.get("dataset")
    if not file or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Choisis un fichier CSV prétraité."}), 400
    try:
        # sep=None détecte automatiquement ',' ou ';'. Le paramètre decimal=','
        # permet aussi de lire les fichiers européens (ex. 5,1 dans Iris).
        import pandas as pd
        dataframe = pd.read_csv(file, sep=None, engine="python", decimal=",")
        app.config["DATASET"] = dataframe
        return jsonify({"filename": file.filename, "rows": len(dataframe), "columns": dataframe.columns.tolist()})
    except Exception as error:
        return jsonify({"error": f"Impossible de lire le CSV : {error}"}), 400


@app.post("/api/train")
def train():
    payload = request.get_json(silent=True) or {}
    try:
        algorithm = payload.get("algorithm")
        target = payload.get("target_column")
        train_percentage = int(payload.get("train_percentage", 80))
        if app.config["DATASET"] is None:
            raise ValueError("Charge d'abord un dataset prétraité.")
        k = int(payload.get("k", 5))
        model_type = payload.get("model_type", "gaussian")
        training = train_model(app.config["DATASET"], target, algorithm, train_percentage, k, model_type)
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
    """Retourne l'accuracy pour les graphiques comparatifs KNN / Naïve Bayes."""
    result = train_model(app.config["DATASET"], target, algorithm, train_percentage, k, "gaussian")
    return round(float(accuracy_score(result["actual_values"], result["predictions"])), 4)


@app.post("/api/comparison")
def comparison():
    """Compare KNN et GaussianNB pour tous les taux de 70 % à 80 %."""
    payload = request.get_json(silent=True) or {}
    try:
        target = payload.get("target_column")
        k = int(payload.get("k", 5))
        points = []
        for train_percentage in range(70, 81):
            points.append({
                "train_percentage": train_percentage,
                "knn": score_model("knn", target, train_percentage, k),
                "naive_bayes": score_model("naive_bayes", target, train_percentage),
            })
        return jsonify({"points": points})
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400


@app.post("/api/k-curve")
def k_curve():
    """Calcule l'accuracy KNN pour les k impairs de 1 à 15."""
    payload = request.get_json(silent=True) or {}
    try:
        target = payload.get("target_column")
        train_percentage = int(payload.get("train_percentage", 80))
        points = []
        for k in range(1, 16, 2):
            points.append({"k": k, "accuracy": score_model("knn", target, train_percentage, k)})
        return jsonify({"points": points})
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(debug=True)
