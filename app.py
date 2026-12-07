from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}

MODEL_NAMES = {
    "knn": "KNN",
    "naive_bayes": "Naive Bayes",
    "c45": "C4.5",
    "cart": "CART"
}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def read_dataset(file):
    extension = file.filename.rsplit(".", 1)[1].lower()

    if extension == "csv":
        return pd.read_csv(file)

    if extension == "xlsx":
        return pd.read_excel(file, engine="openpyxl")

    if extension == "xls":
        return pd.read_excel(file, engine="xlrd")

    raise ValueError("Format de fichier non accepté.")


@app.route("/")
def home():
    return render_template("predict.html")


# =====================================
# API FEATURES
# =====================================

@app.route("/api/features", methods=["GET"])
def get_features():
    return jsonify({
        "features": []
    })


# =====================================
# PREDICTION D'UNE OBSERVATION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "error": "Données manquantes."
            }), 400

        model_name = data.get("model")
        sample = data.get("sample")

        if model_name not in MODEL_NAMES:
            return jsonify({
                "error": "Modèle invalide."
            }), 400

        if not sample:
            return jsonify({
                "error": "Veuillez saisir les caractéristiques."
            }), 400

        return jsonify({
            "error": "Le modèle n'est pas encore disponible. En attente des codes Training."
        }), 503

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 400


# =====================================
# PREDICTION D'UN FICHIER COMPLET
# =====================================

@app.route("/predict-file", methods=["POST"])
def predict_file():

    try:

        if "file" not in request.files:
            return jsonify({
                "error": "Aucun fichier envoyé."
            }), 400

        file = request.files["file"]

        if file.filename == "":
            return jsonify({
                "error": "Veuillez choisir un fichier."
            }), 400

        if not allowed_file(file.filename):
            return jsonify({
                "error": "Format non accepté. Utilisez CSV, XLSX ou XLS."
            }), 400

        model_name = request.form.get("model")

        if model_name not in MODEL_NAMES:
            return jsonify({
                "error": "Veuillez choisir un modèle valide."
            }), 400

        df = read_dataset(file)

        if df.empty:
            return jsonify({
                "error": "Le fichier est vide."
            }), 400

        if len(df.columns) == 0:
            return jsonify({
                "error": "Aucune colonne trouvée."
            }), 400

        target_column = request.form.get(
            "targetColumn", ""
        ).strip()

        if target_column and target_column not in df.columns:
            return jsonify({
                "error": "La colonne cible n'existe pas dans le fichier."
            }), 400

        if target_column:
            X = df.drop(columns=[target_column])
        else:
            X = df.copy()

        if X.empty:
            return jsonify({
                "error": "Aucune caractéristique disponible."
            }), 400

        return jsonify({
            "message": "Fichier importé et vérifié avec succès.",
            "model": MODEL_NAMES[model_name],
            "filename": secure_filename(file.filename),
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "features": list(X.columns),
            "target_column": target_column or None,
            "status": "waiting_for_training"
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400


# =====================================
# PAGE NOT FOUND
# =====================================

@app.errorhandler(404)
def page_not_found(error):
    return jsonify({
        "error": "Page introuvable."
    }), 404


# =====================================
# FILE TOO LARGE
# =====================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Le fichier dépasse la taille maximale de 20 MB."
    }), 413


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":
    app.run(debug=True)