from flask import Flask, render_template, request, redirect, url_for, flash, session
from src.data_loader import load_dataset
from src.visualization import build_visualization
import uuid

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

# Stockage temporaire en mémoire : les datasets disparaissent à l'arrêt du serveur.
datasets = {}


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        uploaded = request.files.get("dataset")

        if not uploaded or uploaded.filename == "":
            flash("Choisis un fichier CSV, Excel ou ARFF.", "error")
            return redirect(url_for("index"))

        try:
            df = load_dataset(uploaded)
            token = session.get("dataset_token")

            if not token:
                token = str(uuid.uuid4())
                session["dataset_token"] = token

            datasets[token] = df
            session["filename"] = uploaded.filename
            flash("Fichier importé avec succès.", "success")
            return redirect(url_for("visualisation"))

        except Exception as error:
            flash(f"Impossible de lire le fichier : {error}", "error")
            return redirect(url_for("index"))

    return render_template("index.html", filename=session.get("filename"))


@app.route("/visualisation")
def visualisation():
    token = session.get("dataset_token")
    df = datasets.get(token)

    if df is None:
        flash("Importe d'abord un dataset.", "error")
        return redirect(url_for("index"))

    selected_col = request.args.get("col", "")
    content = build_visualization(df, selected_col)

    return render_template(
        "visualization.html",
        filename=session.get("filename", "dataset"),
        **content
    )


@app.route("/reset")
def reset():
    token = session.get("dataset_token")

    if token in datasets:
        del datasets[token]

    session.pop("dataset_token", None)
    session.pop("filename", None)
    flash("Dataset supprimé. Tu peux importer un autre fichier.", "success")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
