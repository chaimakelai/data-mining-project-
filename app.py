import io
from pathlib import Path
import uuid
from flask import Flask, flash, redirect, render_template, request, session, url_for
import pandas as pd
from scipy.io import arff

from src.decision_trees import train_decision_tree_model


app = Flask(__name__)
app.secret_key = "les-arbres-de-decision-secret-key"

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".arff"}

# stockage temporaire en memoire par session 
workspace_store = {}


def _default_params():
    return {
        "max_depth": 3,
        "min_samples_split": 2,
        "random_state": 42,
    }


def _list_available_datasets():
    if not DATASETS_DIR.exists():
        return []
    return sorted(
        path.name
        for path in DATASETS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _read_dataset_file(file_path):
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path, sep=None, engine="python")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    if suffix == ".arff":
        records, _ = arff.loadarff(io.StringIO(file_path.read_text(encoding="utf-8")))
        df = pd.DataFrame(records)
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
        return df
    raise ValueError("Format non pris en charge.")


def _load_local_dataset(state, filename):
    file_path = DATASETS_DIR / filename
    if not file_path.is_file():
        raise ValueError(f"Fichier introuvable : {filename}")
    df = _read_dataset_file(file_path)
    if df.empty or len(df.columns) < 2:
        raise ValueError("Le dataset doit contenir au moins 2 colonnes et des lignes valides.")
    df.columns = [str(col) for col in df.columns]
    state["df"] = df
    state["filename"] = filename
    state["target_col"] = df.columns[-1]
    state["X_train"] = None
    state["X_test"] = None
    state["y_train"] = None
    state["y_test"] = None
    state["results"] = {"cart": None, "c45": None}


def _get_state():
    token = session.get("dataset_token")
    if not token or token not in workspace_store:
        token = str(uuid.uuid4())
        session["dataset_token"] = token
        workspace_store[token] = {
            "df": None,
            "filename": None,
            "target_col": None,
            "X_train": None,
            "X_test": None,
            "y_train": None,
            "y_test": None,
            "active_tab": "cart",
            "params": {
                "cart": _default_params(),
                "c45": _default_params(),
            },
            "results": {
                "cart": None,
                "c45": None,
            },
        }
    state = workspace_store[token]
    if state["df"] is None:
        available = _list_available_datasets()
        if available:
            try:
                _load_local_dataset(state, available[0])
            except Exception:
                pass
    return state


def _dataset_context(state):
    available_files = _list_available_datasets()
    df = state["df"]
    has_presplit = state.get("X_train") is not None and state.get("y_train") is not None

    if df is None and not has_presplit:
        return {
            "has_dataset": False,
            "filename": state["filename"],
            "available_files": available_files,
            "columns": [],
            "target_col": state["target_col"],
        }

    if df is not None:
        columns = [str(col) for col in df.columns]
        target_col = state["target_col"] if state["target_col"] in columns else columns[-1]
    else:
        target_col = state["target_col"] or "y"
        columns = [target_col]

    filename = state["filename"] or "Dataset préparé"
    if filename not in available_files:
        available_files = [filename] + available_files
    return {
        "has_dataset": True,
        "filename": filename,
        "available_files": available_files,
        "columns": columns,
        "target_col": target_col,
    }


def _parse_int(value, default, label):
    if value is None or str(value).strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Le paramètre '{label}' doit être un entier valide.") from exc


@app.route("/")
def index():
    return render_template("index.html", active_page="home")


@app.route("/select-dataset", methods=["POST"])
def select_dataset():
    state = _get_state()
    selected_file = request.form.get("dataset_name", "")
    available = _list_available_datasets()

    if selected_file not in available:
        flash("Fichier sélectionné introuvable.", "error")
        return redirect(url_for("arbres_decision"))

    try:
        _load_local_dataset(state, selected_file)
        flash(f"Fichier actif : {selected_file}", "success")
    except Exception as error:
        flash(f"Impossible de charger le fichier : {error}", "error")

    return redirect(url_for("arbres_decision"))


@app.route("/set-target", methods=["POST"])
def set_target():
    state = _get_state()
    df = state["df"]
    if df is None:
        flash("Aucun dataset actif.", "error")
        return redirect(url_for("arbres_decision"))

    selected_target = request.form.get("target_col", "")
    columns = [str(col) for col in df.columns]
    if selected_target not in columns:
        flash("Variable cible invalide.", "error")
        return redirect(url_for("arbres_decision"))

    state["target_col"] = selected_target
    state["results"] = {"cart": None, "c45": None}
    return redirect(url_for("arbres_decision"))


@app.route("/arbres-de-decision", methods=["GET", "POST"])
def arbres_decision():
    state = _get_state()

    if request.method == "POST":
        model_type = request.form.get("model_type", "cart").strip().lower()
        if model_type not in ("cart", "c45"):
            model_type = "cart"
        state["active_tab"] = model_type

        try:
            max_depth = _parse_int(request.form.get("max_depth"), 3, "Profondeur (max_depth)")
            min_samples_split = _parse_int(
                request.form.get("min_samples_split"), 2, "min_samples_split"
            )
            random_state = _parse_int(request.form.get("random_state"), 42, "random_state")

            state["params"][model_type] = {
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "random_state": random_state,
            }

            has_presplit = state.get("X_train") is not None and state.get("y_train") is not None
            if not has_presplit and state["df"] is None:
                flash(
                    "Aucun dataset actif. Les données doivent être chargées et préparées avant l'entraînement.",
                    "error",
                )
                return redirect(url_for("arbres_decision"))

            target_col = (
                state["target_col"]
                or (str(state["df"].columns[-1]) if state["df"] is not None else None)
            )
            result = train_decision_tree_model(
                df=state["df"],
                target_col=target_col,
                model_type=model_type,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=random_state,
                X_train=state.get("X_train"),
                y_train=state.get("y_train"),
                X_test=state.get("X_test"),
            )
            state["params"][model_type]["max_depth"] = result["chosen_depth"]
            state["results"][model_type] = result

            if result["depth_warning"]:
                flash(result["depth_warning"], "warning")
            flash(
                f"Modèle {result['algo_label']} entraîné avec succès (profondeur = {result['chosen_depth']}).",
                "success",
            )
        except Exception as error:
            flash(f"Erreur lors de l'entraînement : {error}", "error")

        return redirect(url_for("arbres_decision"))

    return render_template(
        "decision_trees.html",
        active_page="arbres_decision",
        active_tab=state["active_tab"],
        params=state["params"],
        results=state["results"],
        dataset_info=_dataset_context(state),
    )


if __name__ == "__main__":
    app.run(debug=True)
