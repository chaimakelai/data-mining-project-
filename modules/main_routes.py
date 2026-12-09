"""Routes principales de l'application Flask (Import, Visualisation, Prétraitement, Modèles/Évaluation, Prédiction)."""

from __future__ import annotations

import io
import uuid
from typing import Any

import pandas as pd
from flask import (
    Blueprint,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from modules.data_loader import (
    generate_overview_plots,
    get_dataset_summary,
    load_dataset_from_upload,
    load_session_state,
    save_session_state,
    split_column_types,
)
from modules.evaluation_predict import (
    compare_all_algorithms,
    list_saved_models,
    load_saved_model,
    predict_batch_dataframe,
    predict_single_sample,
    train_and_evaluate_model,
)
from modules.preprocessing import (
    convert_column_type,
    detect_outliers_iqr,
    drop_columns,
    encode_categorical_columns,
    impute_missing_values,
    normalize_columns,
    remove_duplicates,
    treat_outliers_iqr,
)

main_bp = Blueprint("main", __name__)


def _get_sid() -> str:
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    return session["sid"]


def _get_state() -> dict[str, Any] | None:
    return load_session_state(_get_sid())


def _sidebar_context(state: dict[str, Any] | None, active_page: str) -> dict[str, Any]:
    dataset_badge = None
    if state and state.get("current_df") is not None:
        df = state["current_df"]
        dataset_badge = {
            "filename": state.get("meta", {}).get("filename", "dataset"),
            "format": state.get("meta", {}).get("format", ""),
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
        }
    return {"active_page": active_page, "dataset_badge": dataset_badge}


@main_bp.route("/", methods=["GET", "POST"])
def index():
    """Étape 1 & 2 : Importation (CSV, Excel 1 feuille, ARFF) et Visualisation exploratoire."""
    state = _get_state()
    selected_var = request.args.get("var") or request.args.get("cat_col") or "all"
    active_tab = request.args.get("tab") or "apercu"
    show_upload = request.args.get("import") == "1"

    if request.method == "POST":
        file = request.files.get("dataset")
        try:
            df, meta = load_dataset_from_upload(file)
            state = {
                "meta": meta,
                "raw_df": df.copy(),
                "current_df": df.copy(),
                "binary_encoded_cols": set(),
                "target_col": df.columns[-1],
                "history": [
                    f"Importation du fichier « {meta['filename']} » ({meta['format']}, {meta['rows']} lignes × {meta['cols']} colonnes)."
                ],
                "last_norm_comparison": None,
                "last_eval": None,
                "last_comparison": None,
                "last_model_id": None,
            }
            save_session_state(_get_sid(), state)
            flash(
                f"Dataset « {meta['filename']} » ({meta['format']}) importé avec succès : "
                f"{meta['rows']} lignes et {meta['cols']} colonnes.",
                "success",
            )
            return redirect(url_for("main.index"))
        except Exception as exc:
            flash(f"Erreur d'importation : {exc}", "error")

    summary = None
    plots = None
    if state and state.get("current_df") is not None and not show_upload:
        df = state["current_df"]
        binary_cols = state.get("binary_encoded_cols", set())
        summary = get_dataset_summary(df, binary_cols)
        plots = generate_overview_plots(df, binary_cols, selected_cat_col=selected_var)

    return render_template(
        "index.html",
        **_sidebar_context(state, "index"),
        state=state,
        summary=summary,
        plots=plots,
        selected_var=selected_var,
        active_tab=active_tab,
        show_upload=show_upload,
    )


@main_bp.route("/preprocess", methods=["GET", "POST"])
def preprocess():
    """Prétraitement séquentiel en 6 étapes ordonnées."""
    state = _get_state()
    if not state or state.get("current_df") is None:
        flash("Importez d'abord un dataset sur la page Accueil / Importation.", "error")
        return redirect(url_for("main.index"))

    df: pd.DataFrame = state["current_df"]
    binary_cols: set[str] = state.setdefault("binary_encoded_cols", set())
    try:
        step = max(1, min(6, int(request.values.get("step", 1))))
    except ValueError:
        step = 1

    if request.method == "POST":
        action = request.form.get("action")
        next_step = step
        try:
            if action == "reset":
                df = state["raw_df"].copy()
                state["current_df"] = df
                state["binary_encoded_cols"] = set()
                state["target_col"] = df.columns[-1] if len(df.columns) else None
                state["last_norm_comparison"] = None
                state["completed_steps"] = set()
                state["history"] = [
                    f"Réinitialisation au dataset original « {state['meta']['filename']} »."
                ]
                save_session_state(_get_sid(), state)
                flash("Le dataset a été réinitialisé à son état d'origine.", "success")
                return redirect(url_for("main.preprocess", step=1))

            elif action == "set_target":
                target = request.form.get("target_col")
                if target not in df.columns:
                    raise ValueError("Colonne cible invalide.")
                state["target_col"] = target
                msg = f"Étape 1 · Variable cible définie sur « {target} »."

            elif action == "drop_columns":
                cols = request.form.getlist("cols_to_drop")
                df, msg = drop_columns(df, cols, binary_cols)
                if state.get("target_col") not in df.columns:
                    state["target_col"] = df.columns[-1]
                msg = f"Étape 1 · {msg}"

            elif action == "convert_type":
                col = request.form.get("col_to_convert", "")
                target_type = request.form.get("target_type", "")
                df, msg = convert_column_type(df, col, target_type, binary_cols)
                msg = f"Étape 1 · {msg}"

            elif action == "remove_duplicates":
                df, msg = remove_duplicates(df)
                msg = f"Étape 2 · {msg}"
                if request.form.get("advance") == "1":
                    next_step = 3

            elif action == "impute_missing":
                cols = request.form.getlist("missing_cols")
                strategy = request.form.get("missing_strategy", "median")
                df, msg = impute_missing_values(df, cols, strategy)
                msg = f"Étape 3 · {msg}"
                if request.form.get("advance") == "1" and int(df.isna().sum().sum()) == 0:
                    next_step = 4

            elif action == "encode_categorical":
                cols = request.form.getlist("cat_cols")
                method = request.form.get("encode_method", "onehot")
                drop_first = request.form.get("drop_first") == "on"
                order_raw = request.form.get("ordinal_order", "").strip()
                ordinal_order = [x.strip() for x in order_raw.split(",") if x.strip()] if order_raw else None
                df, msg = encode_categorical_columns(
                    df, cols, method, binary_cols, drop_first=drop_first, ordinal_order=ordinal_order
                )
                msg = f"Étape 4 · {msg}"
                if request.form.get("advance") == "1":
                    next_step = 5

            elif action == "treat_outliers":
                cols = request.form.getlist("outlier_cols")
                method = request.form.get("outlier_method", "capping")
                df, msg = treat_outliers_iqr(df, cols, method, binary_cols)
                msg = f"Étape 5 · {msg}"
                if request.form.get("advance") == "1":
                    next_step = 6

            elif action == "normalize":
                cols = request.form.getlist("norm_cols")
                method = request.form.get("norm_method", "standard")
                replace = request.form.get("norm_mode", "replace") == "replace"
                df, msg, comp = normalize_columns(df, cols, method, replace=replace)
                state["last_norm_comparison"] = comp
                msg = f"Étape 6 · {msg}"

            else:
                raise ValueError("Action de prétraitement inconnue.")

            state["current_df"] = df
            state.setdefault("completed_steps", set()).add(step)
            state.setdefault("history", []).append(msg)
            save_session_state(_get_sid(), state)
            flash(msg, "success")
            return redirect(url_for("main.preprocess", step=next_step))

        except Exception as exc:
            flash(str(exc), "error")

    summary = get_dataset_summary(df, binary_cols)
    num_cols, bin_cols, cat_cols = split_column_types(df, binary_cols)
    outliers_report = detect_outliers_iqr(df, binary_cols)
    plots = generate_overview_plots(df, binary_cols)
    missing_cols = [c["name"] for c in summary["columns_info"] if c["null_count"] > 0]
    total_outliers = sum(o["outliers_count"] for o in outliers_report)

    return render_template(
        "preprocess.html",
        **_sidebar_context(state, "preprocess"),
        state=state,
        step=step,
        completed_steps=state.get("completed_steps", set()),
        summary=summary,
        num_cols=num_cols,
        bin_cols=bin_cols,
        cat_cols=cat_cols,
        missing_cols=missing_cols,
        outliers_report=outliers_report,
        total_outliers=total_outliers,
        plots=plots,
    )


@main_bp.get("/preprocess/download")
def download_preprocessed():
    """Télécharge le dataset prétraité courant au format CSV."""
    state = _get_state()
    if not state or state.get("current_df") is None:
        flash("Aucun dataset à télécharger.", "error")
        return redirect(url_for("main.index"))

    csv_bytes = state["current_df"].to_csv(index=False).encode("utf-8-sig")
    orig_name = state.get("meta", {}).get("filename", "dataset").rsplit(".", 1)[0]
    return send_file(
        io.BytesIO(csv_bytes),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"{orig_name}_pretraite.csv",
    )


@main_bp.route("/train-eval", methods=["GET", "POST"])
def train_eval():
    """Étape 4 & 5 : Entraînement (KNN, Naïve Bayes, C4.5, CART) et Évaluation complète."""
    state = _get_state()
    if not state or state.get("current_df") is None:
        flash("Importez et préparez d'abord un dataset avant l'entraînement.", "error")
        return redirect(url_for("main.index"))

    df: pd.DataFrame = state["current_df"]

    if request.method == "POST":
        action = request.form.get("action", "train_single")
        target_col = request.form.get("target_column") or state.get("target_col") or df.columns[-1]
        feature_cols = request.form.getlist("feature_columns")
        train_pct = int(request.form.get("train_percentage", 80))
        scaler_option = request.form.get("scaler_option", "standard")
        algorithm = request.form.get("algorithm", "knn")
        k = int(request.form.get("k_value", 5) or 5)
        knn_metric = request.form.get("knn_metric", "euclidean")
        nb_type = request.form.get("nb_type", "gaussian")
        max_depth_raw = request.form.get("max_depth", "").strip()
        max_depth = int(max_depth_raw) if max_depth_raw else None
        min_samples_split = int(request.form.get("min_samples_split", 2) or 2)

        state["target_col"] = target_col

        try:
            if action == "compare_all":
                comparison = compare_all_algorithms(
                    dataframe=df,
                    target_column=target_col,
                    feature_columns=feature_cols or None,
                    train_percentage=train_pct,
                    scaler_option=scaler_option,
                    k=k,
                    max_depth=max_depth,
                )
                state["last_comparison"] = comparison
                state["last_model_id"] = comparison["best_model"]["model_id"]
                save_session_state(_get_sid(), state)
                flash(
                    f"Comparaison des 4 algorithmes terminée ! Meilleur modèle : "
                    f"{comparison['best_model']['label']} (Accuracy = {comparison['best_model']['accuracy'] * 100:.2f}%).",
                    "success",
                )
            else:
                eval_res = train_and_evaluate_model(
                    dataframe=df,
                    target_column=target_col,
                    algorithm=algorithm,
                    feature_columns=feature_cols or None,
                    train_percentage=train_pct,
                    scaler_option=scaler_option,
                    k=k,
                    knn_metric=knn_metric,
                    nb_type=nb_type,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    save_bundle=True,
                )
                state["last_eval"] = eval_res
                state["last_model_id"] = eval_res["model_id"]
                save_session_state(_get_sid(), state)
                flash(
                    f"Modèle {eval_res['algo_label']} entraîné et évalué avec succès "
                    f"(Accuracy = {eval_res['metrics']['accuracy'] * 100:.2f}%).",
                    "success",
                )
            return redirect(url_for("main.train_eval"))
        except Exception as exc:
            flash(f"Impossible d'entraîner le modèle : {exc}", "error")

    summary = get_dataset_summary(df, state.get("binary_encoded_cols", set()))
    saved_models = list_saved_models()
    return render_template(
        "train_eval.html",
        **_sidebar_context(state, "train_eval"),
        state=state,
        summary=summary,
        saved_models=saved_models,
        last_eval=state.get("last_eval"),
        last_comparison=state.get("last_comparison"),
    )


@main_bp.route("/predict", methods=["GET", "POST"])
def predict():
    """Étape 6 : Prédiction sur de nouvelles données saisies manuellement ou par lot CSV."""
    state = _get_state()
    saved_models = list_saved_models()
    if not saved_models:
        flash("Aucun modèle entraîné disponible. Entraînez d'abord un modèle dans l'onglet Classification.", "error")
        return redirect(url_for("main.train_eval") if state else url_for("main.index"))

    selected_id = (
        request.values.get("model_id")
        or (state.get("last_model_id") if state else None)
        or saved_models[0]["model_id"]
    )
    bundle = None
    try:
        bundle = load_saved_model(selected_id)
    except Exception:
        selected_id = saved_models[0]["model_id"]
        bundle = load_saved_model(selected_id)

    prediction_result = None
    batch_preview = None
    sample_values: dict[str, Any] = {}

    # Option : pré-remplir avec une ligne aléatoire du dataset courant pour faciliter la démonstration
    if request.args.get("fill_sample") == "1" and state and state.get("current_df") is not None and bundle:
        df = state["current_df"]
        feats = [f for f in bundle.get("feature_names", []) if f in df.columns]
        if feats:
            row = df[feats].dropna().sample(1).iloc[0]
            sample_values = {f: row[f] for f in feats}

    if request.method == "POST":
        action = request.form.get("action", "single_predict")
        try:
            if action == "single_predict":
                inputs = {feat: request.form.get(f"feat__{feat}", "") for feat in bundle.get("feature_names", [])}
                sample_values = inputs
                prediction_result = predict_single_sample(bundle, inputs)
            elif action == "batch_predict":
                file = request.files.get("batch_file")
                if not file or not file.filename.lower().endswith(".csv"):
                    raise ValueError("Sélectionnez un fichier CSV contenant les colonnes d'entrée.")
                df_batch = pd.read_csv(file)
                out_df = predict_batch_dataframe(bundle, df_batch)
                batch_preview = {
                    "columns": out_df.columns.tolist(),
                    "rows": out_df.head(20).to_dict(orient="records"),
                    "total": len(out_df),
                }
                flash(f"Prédiction par lot réussie sur {len(out_df)} observation(s).", "success")
        except Exception as exc:
            flash(f"Erreur de prédiction : {exc}", "error")

    return render_template(
        "predict.html",
        **_sidebar_context(state, "predict"),
        state=state,
        saved_models=saved_models,
        selected_id=selected_id,
        bundle=bundle,
        sample_values=sample_values,
        prediction_result=prediction_result,
        batch_preview=batch_preview,
    )
