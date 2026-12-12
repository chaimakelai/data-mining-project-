from flask import Flask, render_template, request, redirect, url_for, session, send_file
from datetime import datetime
from io import BytesIO
from pathlib import Path
import pandas as pd
from src.data_loader import load_dataset
from src.data_operations import (
    change_column_dtype,
    delete_archive,
    drop_column,
    drop_duplicate_rows,
    merge_unique_values,
    normalize_unique_variants,
    restore_archive,
)
from modules.visualization import build_visualization
from modules.preprocessing import (
    encoder_cible,
    encoder_colonnes_categorielles,
    imputer_valeurs_manquantes,
    normaliser_donnees,
    split_train_test,
    traiter_outliers_train,
)
from modules.evaluation import (
    evaluate_all_models,
    prepare_model_input,
    plot_confusion_matrix,
    plot_knn_k_curve,
    plot_model_comparison,
    plot_roc_curve,
    plot_tree_depth_curve,
)
from modules.models_knn_nb import compute_knn_k_curve, save_model, train_model
from modules.models_trees import (
    get_max_possible_depth,
    save_tree_model,
    train_decision_tree_model,
)
from modules.prediction import (
    build_feature_specs,
    build_feature_specs_from_model,
    get_model_features,
    load_model,
    predict_with_model,
    validate_and_predict_batch,
    validate_and_prepare_sample,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from werkzeug.utils import secure_filename
import uuid

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

# Stockage temporaire en mémoire : les datasets et archives disparaissent à l'arrêt du serveur.
datasets = {}
archives = {}
preprocessing_states = {}
knn_nb_results = {}
tree_results = {}
trained_models = {}
imported_models = {}
evaluation_results = {}
prediction_results = {}
batch_prediction_results = {}
prediction_curves = {}
PREPROCESSING_TEST_SIZE = 0.20

NAV_ITEMS = (
    {"label": "Visualisation", "endpoint": "visualisation", "icon": "◫"},
    {"label": "Prétraitement", "endpoint": "preprocessing", "icon": "✳"},
    {"label": "KNN & Naïve Bayes", "endpoint": "knn_nb", "icon": "◈"},
    {"label": "Arbres de Décision", "endpoint": "trees", "icon": "❖"},
    {"label": "Évaluation", "endpoint": "evaluation", "icon": "◉"},
    {"label": "Prédiction", "endpoint": "prediction", "icon": "↗"},
)

VALID_TABS = {
    "preview", "info", "stats", "missing", "duplicates",
    "histograms", "distributions", "correlation", "boxplots",
    "unique-values", "archives",
}


@app.context_processor
def inject_navigation():
    return {
        "sidebar_items": NAV_ITEMS,
        "active_filename": session.get("filename"),
    }


def _get_active_state():
    """Retourne (token, df, token_archives) pour la session courante."""
    token = session.get("dataset_token")
    df = datasets.get(token)
    token_archives = archives.setdefault(token, {}) if token else {}
    return token, df, token_archives


def _redirect_visualisation(df, tab="preview", selected_col="", unique_col=""):
    """Redirige vers /visualisation en conservant l'onglet et les filtres valides."""
    params = {}
    if tab in VALID_TABS and tab != "preview":
        params["tab"] = tab
    col_names = {str(c) for c in df.columns}
    if selected_col and selected_col in col_names:
        params["col"] = selected_col
    if unique_col and unique_col in col_names:
        params["ucol"] = unique_col
    return redirect(url_for("visualisation", **params))


def _missing_dataset_redirect():
    return redirect(url_for("index"))


def _build_target_class_names(preprocessing_state, encoded_y_train):
    original_labels = pd.Series(
        preprocessing_state["y_train_original"]
    ).reindex(pd.Series(encoded_y_train).index)
    class_names = {}
    for encoded_label, original_label in zip(encoded_y_train, original_labels):
        if pd.notna(original_label):
            class_names.setdefault(str(encoded_label), str(original_label))
    return class_names


def _set_local_feedback(scope, location, message, category="success"):
    session["_local_feedback"] = {
        "scope": scope,
        "location": location,
        "message": message,
        "category": category,
    }


def _take_local_feedback(scope):
    feedback = session.pop("_local_feedback", None)
    if feedback and feedback["scope"] == scope:
        return feedback
    return None


def _sync_column_values(target_df, column, train_series, test_series):
    """Répercute les valeurs imputées (train + test) sur une colonne du DataFrame."""
    combined = pd.concat([train_series, test_series])
    if (
        target_df.index.is_unique
        and len(combined) == len(target_df)
        and combined.index.isin(target_df.index).all()
    ):
        target_df[column] = combined.reindex(target_df.index)
        return
    if target_df[column].dtype != combined.dtype:
        try:
            target_df[column] = target_df[column].astype(combined.dtype)
        except (ValueError, TypeError):
            target_df[column] = target_df[column].astype(object)
    target_df.loc[combined.index, column] = combined


def _sync_imputation_to_dataset(
    source_df,
    X_train,
    X_test,
    imputed_columns,
    target_col=None,
    y_train=None,
    y_test=None,
    impute_target=False,
):
    """Retourne une copie du dataset de visualisation avec les colonnes imputées."""
    synced_df = source_df.copy()
    for column in imputed_columns:
        if column in synced_df.columns:
            _sync_column_values(synced_df, column, X_train[column], X_test[column])
    if impute_target and target_col is not None and target_col in synced_df.columns:
        _sync_column_values(synced_df, target_col, y_train, y_test)
    return synced_df


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        uploaded = request.files.get("dataset")

        if not uploaded or uploaded.filename == "":
            _set_local_feedback(
                "upload", "upload", "Choisis un fichier à importer.", "error"
            )
            return redirect(url_for("index"))

        try:
            df = load_dataset(uploaded)
            token = session.get("dataset_token")

            if not token:
                token = str(uuid.uuid4())
                session["dataset_token"] = token

            datasets[token] = df
            archives[token] = {}
            preprocessing_states.pop(token, None)
            knn_nb_results.pop(token, None)
            tree_results.pop(token, None)
            trained_models.pop(token, None)
            evaluation_results.pop(token, None)
            prediction_results.pop(token, None)
            prediction_curves.pop(token, None)
            session["filename"] = uploaded.filename
            _set_local_feedback(
                "visualisation", "preview", "Fichier importé.", "success"
            )
            return redirect(url_for("visualisation"))

        except Exception:
            _set_local_feedback(
                "upload",
                "upload",
                "Import impossible. Vérifie le format du fichier.",
                "error",
            )
            return redirect(url_for("index"))

    return render_template(
        "index.html",
        filename=session.get("filename"),
        feedback=_take_local_feedback("upload"),
    )


@app.route("/import-model", methods=["POST"])
def import_model():
    uploaded = request.files.get("model_file")
    if not uploaded or uploaded.filename == "":
        _set_local_feedback(
            "upload", "upload", "Choisis un fichier modèle (.joblib ou .pkl).", "error"
        )
        return redirect(url_for("index"))

    ext = Path(uploaded.filename).suffix.lower()
    if ext not in {".joblib", ".pkl"}:
        _set_local_feedback(
            "upload",
            "upload",
            "Format de modèle non pris en charge. Utilise un fichier .joblib ou .pkl.",
            "error",
        )
        return redirect(url_for("index"))

    try:
        uploaded.stream.seek(0)
        loaded_model = load_model(uploaded.stream)
    except Exception as exc:
        _set_local_feedback(
            "upload",
            "upload",
            f"Impossible de charger ce modèle : {exc}",
            "error",
        )
        return redirect(url_for("index"))

    token = session.get("dataset_token")
    if not token:
        token = str(uuid.uuid4())
        session["dataset_token"] = token

    safe_name = secure_filename(uploaded.filename) or f"modele{ext}"
    model_id = f"imported:{safe_name}"
    imported_models.setdefault(token, {})[model_id] = {
        "label": f"{safe_name} (importé)",
        "filename": safe_name,
        "model": loaded_model,
    }
    prediction_results.pop(token, None)
    batch_prediction_results.pop(token, None)
    _set_local_feedback(
        "prediction",
        "predict",
        f"Modèle « {safe_name} » importé et prêt pour la prédiction.",
    )
    return redirect(url_for("prediction", model=model_id))


@app.route("/visualisation")
def visualisation():
    token, df, token_archives = _get_active_state()

    if df is None:
        return _missing_dataset_redirect()

    selected_col = request.args.get("col", "")
    unique_col = request.args.get("ucol", "")
    active_tab = request.args.get("tab", "preview")
    if active_tab not in VALID_TABS:
        active_tab = "preview"

    preprocessing_state = preprocessing_states.get(token)
    target_col = (
        str(preprocessing_state["target_col"])
        if preprocessing_state is not None
        and preprocessing_state["target_col"] in df.columns
        else ""
    )

    content = build_visualization(
        df,
        selected_col,
        unique_col,
        token_archives,
        histogram_column=request.args.get("histogram_column", "all"),
        categorical_column=request.args.get("categorical_column", "all"),
        boxplot_column=request.args.get("boxplot_column", ""),
        target_col=target_col,
    )

    return render_template(
        "visualization.html",
        filename=session.get("filename", "dataset"),
        active_tab=active_tab,
        feedback=_take_local_feedback("visualisation"),
        **content
    )


@app.route("/preprocessing", methods=["GET", "POST"])
def preprocessing():
    token, df, _ = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    columns = [str(column) for column in df.columns]
    preprocessing_state = preprocessing_states.get(token)
    if (
        preprocessing_state is not None
        and preprocessing_state["source_df"] is not df
    ):
        preprocessing_states.pop(token, None)
        preprocessing_state = None
        _set_local_feedback(
            "preprocessing", "split", "Les données ont changé. Refais le split.", "error"
        )

    if request.method == "POST":
        stage = request.form.get("stage", "")
        try:
            if stage == "split":
                target_label = request.form.get("target_col", "")
                target_map = {str(column): column for column in df.columns}
                if target_label not in target_map:
                    raise ValueError("Choisis un attribut cible valide.")
                target_col = target_map[target_label]
                X_train, X_test, y_train, y_test, split_summary = split_train_test(
                    df,
                    target_col,
                    test_size=PREPROCESSING_TEST_SIZE,
                    stratify_option=request.form.get("stratify") == "on",
                )
                preprocessing_state = {
                    "source_df": df,
                    "target_col": target_col,
                    "X_train": X_train,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_test": y_test,
                    "y_train_original": y_train.copy(),
                    "y_test_original": y_test.copy(),
                    "split": split_summary,
                    "summaries": {},
                    "options": {
                        "split": {
                            "stratify": request.form.get("stratify") == "on"
                        }
                    },
                }
                preprocessing_states[token] = preprocessing_state
                _set_local_feedback(
                    "preprocessing", "split", "Split effectué : 80 % train, 20 % test."
                )
            else:
                if preprocessing_state is None:
                    raise ValueError("Effectue d'abord l'étape 1 : le split train/test.")

                next_state = dict(preprocessing_state)
                summaries = dict(preprocessing_state["summaries"])
                options = dict(preprocessing_state["options"])
                X_train = preprocessing_state["X_train"]
                X_test = preprocessing_state["X_test"]

                def resolve_columns(field_name, frame):
                    submitted = request.form.getlist(field_name)
                    column_map = {str(column): column for column in frame.columns}
                    invalid = [value for value in submitted if value not in column_map]
                    if invalid:
                        raise ValueError(f"Attribut(s) non valide(s) : {invalid}.")
                    return [column_map[value] for value in submitted]

                if stage == "impute":
                    selected_numeric = resolve_columns("numeric_columns", X_train)
                    selected_categorical = resolve_columns("categorical_columns", X_train)
                    numeric_method = request.form.get("numeric_method", "mediane")
                    if numeric_method not in {"moyenne", "mediane"}:
                        raise ValueError(
                            "Pour les attributs numériques, choisis moyenne ou médiane."
                        )
                    impute_target = request.form.get("impute_target") == "on"
                    target_method = request.form.get("target_method", "")
                    selected = selected_numeric + selected_categorical
                    if not selected and not impute_target:
                        raise ValueError("Sélectionne des attributs ou active l'imputation de la cible.")

                    X_train_result, X_test_result = X_train, X_test
                    imputation_summaries = []
                    for selected_columns, method in (
                        (selected_numeric, numeric_method),
                        (selected_categorical, "mode"),
                    ):
                        if not selected_columns:
                            continue
                        X_train_result, X_test_result, summary = imputer_valeurs_manquantes(
                            X_train_result,
                            X_test_result,
                            selected_columns,
                            methode=method,
                        )
                        imputation_summaries.append(summary)

                    target_summary = None
                    if impute_target:
                        (
                            _,
                            _,
                            next_y_train,
                            next_y_test,
                            target_summary,
                        ) = imputer_valeurs_manquantes(
                            X_train_result,
                            X_test_result,
                            [],
                            methode=numeric_method,
                            y_train=preprocessing_state["y_train"],
                            y_test=preprocessing_state["y_test"],
                            imputer_cible_flag=True,
                            methode_cible=target_method or None,
                        )
                        next_state["y_train"] = next_y_train
                        next_state["y_test"] = next_y_test
                        next_state["y_train_original"] = next_y_train.copy()
                        next_state["y_test_original"] = next_y_test.copy()

                    next_state["X_train"] = X_train_result
                    next_state["X_test"] = X_test_result
                    summaries["imputation"] = {
                        "methode": numeric_method,
                        "colonnes_traitees": selected,
                        "nb_na_train_avant": sum(
                            summary["nb_na_train_avant"]
                            for summary in imputation_summaries
                        ),
                        "nb_na_train_apres": sum(
                            summary["nb_na_train_apres"]
                            for summary in imputation_summaries
                        ),
                        "nb_na_test_avant": sum(
                            summary["nb_na_test_avant"]
                            for summary in imputation_summaries
                        ),
                        "nb_na_test_apres": sum(
                            summary["nb_na_test_apres"]
                            for summary in imputation_summaries
                        ),
                        "cible": target_summary["cible"] if target_summary else None,
                    }

                    synced_df = _sync_imputation_to_dataset(
                        df,
                        next_state["X_train"],
                        next_state["X_test"],
                        selected,
                        target_col=preprocessing_state["target_col"],
                        y_train=next_state["y_train"],
                        y_test=next_state["y_test"],
                        impute_target=impute_target,
                    )
                    datasets[token] = synced_df
                    next_state["source_df"] = synced_df
                    df = synced_df

                    options["imputation"] = {
                        "numeric_method": numeric_method,
                        "numeric_columns": [str(column) for column in selected_numeric],
                        "categorical_columns": [
                            str(column) for column in selected_categorical
                        ],
                        "impute_target": impute_target,
                        "target_method": target_method or numeric_method,
                    }
                    _set_local_feedback(
                        "preprocessing", "impute", "Valeurs manquantes traitées."
                    )
                elif stage == "encode":
                    encode_target = request.form.get("encode_target") == "on"
                    selected = resolve_columns("columns", X_train)
                    if not encode_target and not selected:
                        raise ValueError("Choisis la cible ou au moins un attribut catégoriel.")
                    method = request.form.get("method", "label")
                    y_train = preprocessing_state["y_train_original"].copy()
                    y_test = preprocessing_state["y_test_original"].copy()
                    if encode_target:
                        y_train, y_test, target_summary = encoder_cible(
                            y_train, y_test, methode=method
                        )
                        summaries["target_encoding"] = target_summary
                    else:
                        summaries.pop("target_encoding", None)
                    if selected:
                        next_state["X_train"], next_state["X_test"], summaries["feature_encoding"] = (
                            encoder_colonnes_categorielles(
                                X_train, X_test, selected, methode=method
                            )
                        )
                    else:
                        summaries.pop("feature_encoding", None)
                    next_state["y_train"] = y_train
                    next_state["y_test"] = y_test
                    options["encoding"] = {
                        "method": method,
                        "encode_target": encode_target,
                        "columns": [str(column) for column in selected],
                    }
                    _set_local_feedback(
                        "preprocessing", "encode", "Encodage appliqué."
                    )
                elif stage == "outliers":
                    selected = resolve_columns("columns", X_train)
                    original_numeric_names = {
                        str(column)
                        for column in preprocessing_state["source_df"]
                        .select_dtypes(include="number")
                        .columns
                        if str(column) != str(preprocessing_state["target_col"])
                    }
                    selected = [
                        column for column in selected
                        if str(column) in original_numeric_names
                    ]
                    action = request.form.get("action", "")
                    if not selected:
                        raise ValueError("Sélectionne au moins un attribut numérique.")

                    cur_X_train = X_train
                    cur_y_train = preprocessing_state["y_train"]
                    cur_y_test = preprocessing_state["y_test"]
                    cur_y_train_orig = preprocessing_state["y_train_original"]
                    cur_y_test_orig = preprocessing_state["y_test_original"]
                    synced_df = df.copy()
                    outlier_summary = {"action": action, "cible": None}

                    if selected:
                        cur_X_train, cur_y_train, feat_summary = traiter_outliers_train(
                            cur_X_train,
                            cur_y_train,
                            selected,
                            action,
                        )
                        outlier_summary.update(feat_summary)
                        if action == "drop":
                            dropped = feat_summary["outliers_train_idx"]
                            cur_y_train_orig = cur_y_train_orig.drop(index=dropped, errors="ignore")
                            synced_df = synced_df.drop(index=dropped, errors="ignore")
                        elif action == "clip":
                            for column in selected:
                                if column in synced_df.columns:
                                    _sync_column_values(
                                        synced_df,
                                        column,
                                        cur_X_train[column],
                                        X_test[column],
                                    )

                    next_state["X_train"] = cur_X_train
                    next_state["y_train"] = cur_y_train
                    next_state["y_test"] = cur_y_test
                    next_state["y_train_original"] = cur_y_train_orig
                    next_state["y_test_original"] = cur_y_test_orig
                    summaries["outliers"] = outlier_summary

                    if action in {"clip", "drop"}:
                        datasets[token] = synced_df
                        next_state["source_df"] = synced_df
                        df = synced_df

                    options["outliers"] = {
                        "action": action,
                        "columns": [str(column) for column in selected],
                    }
                    _set_local_feedback(
                        "preprocessing", "outliers", "Outliers traités."
                    )
                elif stage == "scale":
                    selected = resolve_columns("columns", X_train)
                    original_numeric_names = {
                        str(column)
                        for column in preprocessing_state["source_df"]
                        .select_dtypes(include="number")
                        .columns
                        if str(column) != str(preprocessing_state["target_col"])
                    }
                    selected = [
                        column for column in selected
                        if str(column) in original_numeric_names
                    ]
                    method = request.form.get("method", "")
                    if not selected:
                        raise ValueError("Sélectionne au moins un attribut numérique.")

                    scaling_summary = {"methode": method, "colonnes": []}
                    if selected:
                        raw_bounds = {
                            str(col): {
                                "min": float(X_train[col].min()),
                                "max": float(X_train[col].max()),
                            }
                            for col in selected
                        }
                        next_state["X_train"], next_state["X_test"], scaler, feat_scale_summary = (
                            normaliser_donnees(X_train, X_test, selected, methode=method)
                        )
                        scaling_summary["methode"] = feat_scale_summary["methode"]
                        scaling_summary["colonnes"] = feat_scale_summary["colonnes"]
                        scalers = list(preprocessing_state.get("scalers") or [])
                        scalers.append(
                            {
                                "scaler": scaler,
                                "columns": [str(col) for col in feat_scale_summary["colonnes"]],
                                "method": feat_scale_summary["methode"],
                                "raw_bounds": raw_bounds,
                            }
                        )
                        next_state["scalers"] = scalers

                    synced_df = _sync_imputation_to_dataset(
                        df,
                        next_state["X_train"],
                        next_state["X_test"],
                        selected,
                        target_col=preprocessing_state["target_col"],
                        y_train=next_state["y_train"],
                        y_test=next_state["y_test"],
                        impute_target=False,
                    )
                    datasets[token] = synced_df
                    next_state["source_df"] = synced_df
                    df = synced_df

                    summaries["scaling"] = scaling_summary
                    options["scaling"] = {
                        "method": method,
                        "columns": [str(column) for column in selected],
                    }
                    _set_local_feedback(
                        "preprocessing", "scale", "Normalisation appliquée."
                    )
                elif stage == "reset":
                    preprocessing_states.pop(token, None)
                    preprocessing_state = None
                    _set_local_feedback(
                        "preprocessing", "split", "Prétraitement réinitialisé."
                    )
                else:
                    raise ValueError("Étape de prétraitement inconnue.")

                if stage != "reset":
                    next_state["summaries"] = summaries
                    next_state["options"] = options
                    preprocessing_state = next_state
                    preprocessing_states[token] = next_state

            return redirect(url_for("preprocessing"))
        except (ValueError, TypeError) as error:
            error_messages = {
                "split": "Vérifie la cible et réessaie.",
                "impute": "Vérifie la méthode et les attributs choisis.",
                "encode": "Vérifie la cible et les colonnes choisies.",
                "outliers": "Choisis des colonnes numériques et une action.",
                "scale": "Choisis des colonnes numériques et une méthode.",
                "reset": "Le prétraitement n'a pas pu être réinitialisé.",
            }
            message = str(error).strip() or error_messages.get(
                stage, "Cette étape n'a pas pu être appliquée."
            )
            _set_local_feedback(
                "preprocessing",
                stage
                if preprocessing_state is not None
                and stage in {"split", "impute", "encode", "outliers", "scale"}
                else "split",
                message,
                "error",
            )
            return redirect(url_for("preprocessing"))

    result = None
    if preprocessing_state is not None:
        X_train = preprocessing_state["X_train"]
        X_test = preprocessing_state["X_test"]
        y_train = preprocessing_state["y_train"]
        y_test = preprocessing_state["y_test"]
        target_train_frame = (
            y_train if isinstance(y_train, pd.DataFrame) else y_train.to_frame()
        )
        target_test_frame = (
            y_test if isinstance(y_test, pd.DataFrame) else y_test.to_frame()
        )

        def preview(frame):
            preview_frame = frame.head(8).astype(object)
            preview_frame = preview_frame.where(preview_frame.notna(), "—").astype(str)
            return (
                [str(column) for column in preview_frame.columns],
                preview_frame.values.tolist(),
            )

        train_headers, train_rows = preview(X_train)
        test_headers, test_rows = preview(X_test)
        target_train_headers, target_train_rows = preview(target_train_frame)
        target_test_headers, target_test_rows = preview(target_test_frame)
        numeric_columns = [
            str(column) for column in X_train.select_dtypes(include="number").columns
        ]
        original_numeric_columns = [
            str(column)
            for column in preprocessing_state["source_df"]
            .select_dtypes(include="number")
            .columns
            if str(column) != str(preprocessing_state["target_col"])
            and str(column) in numeric_columns
        ]
        categorical_columns = [
            str(column)
            for column in X_train.select_dtypes(
                include=["object", "category", "string", "bool"]
            ).columns
        ]
        result = {
            "split": preprocessing_state["split"],
            "summaries": preprocessing_state["summaries"],
            "current_train_count": len(X_train),
            "current_test_count": len(X_test),
            "train_headers": train_headers,
            "train_rows": train_rows,
            "test_headers": test_headers,
            "test_rows": test_rows,
            "target_train_headers": target_train_headers,
            "target_train_rows": target_train_rows,
            "target_test_headers": target_test_headers,
            "target_test_rows": target_test_rows,
        }
        default_target_impute_method = (
            "mediane"
            if (
                not isinstance(y_train, pd.DataFrame)
                and pd.api.types.is_numeric_dtype(y_train)
                and not pd.api.types.is_bool_dtype(y_train)
            )
            else "mode"
        )
        options = {
            "split": {"stratify": True},
            "imputation": {
                "numeric_method": "mediane",
                "numeric_columns": [],
                "categorical_columns": [],
                "impute_target": False,
                "target_method": default_target_impute_method,
            },
            "encoding": {"method": "label", "columns": [], "encode_target": False},
            "outliers": {"action": "keep", "columns": []},
            "scaling": {"method": "standard", "columns": []},
        }
        options.update(preprocessing_state["options"])
    else:
        numeric_columns = [
            str(column) for column in df.select_dtypes(include="number").columns
        ]
        original_numeric_columns = list(numeric_columns)
        categorical_columns = [
            str(column)
            for column in df.select_dtypes(
                include=["object", "category", "string", "bool"]
            ).columns
        ]
        options = {
            "split": {"stratify": True},
            "imputation": {
                "numeric_method": "mediane",
                "numeric_columns": [],
                "categorical_columns": [],
                "impute_target": False,
                "target_method": "mediane",
            },
            "encoding": {"method": "label", "columns": [], "encode_target": False},
            "outliers": {"action": "keep", "columns": []},
            "scaling": {"method": "standard", "columns": []},
        }
    default_target = (
        str(preprocessing_state["target_col"])
        if preprocessing_state is not None
        else (columns[0] if columns else "")
    )
    target_column = (
        preprocessing_state["target_col"]
        if preprocessing_state is not None
        else (df.columns[0] if len(df.columns) else None)
    )
    target_is_numeric = (
        not isinstance(preprocessing_state["y_train"], pd.DataFrame)
        and pd.api.types.is_numeric_dtype(preprocessing_state["y_train"])
        and not pd.api.types.is_bool_dtype(preprocessing_state["y_train"])
        if preprocessing_state is not None
        else (
            target_column is not None
            and pd.api.types.is_numeric_dtype(df[target_column])
            and not pd.api.types.is_bool_dtype(df[target_column])
        )
    )

    return render_template(
        "preprocess.html",
        filename=session.get("filename", "dataset"),
        columns=columns,
        numeric_columns=numeric_columns,
        original_numeric_columns=original_numeric_columns,
        categorical_columns=categorical_columns,
        result=result,
        options=options,
        default_target=default_target,
        target_is_numeric=target_is_numeric,
        feedback=_take_local_feedback("preprocessing"),
    )


@app.route("/action/drop-duplicates", methods=["POST"])
def action_drop_duplicates():
    token, df, token_archives = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    save_backup = request.form.get("save_backup") == "on"
    backup_name = request.form.get("backup_name", "")
    selected_col = request.form.get("selected_col", "")
    unique_col = request.form.get("unique_col", "")

    new_df, removed_count, _ = drop_duplicate_rows(
        df, token_archives, save_backup=save_backup, backup_name=backup_name
    )
    datasets[token] = new_df

    if removed_count == 0:
        _set_local_feedback(
            "visualisation", "duplicates", "Aucun doublon à supprimer.", "error"
        )
    else:
        _set_local_feedback(
            "visualisation",
            "duplicates",
            f"{removed_count} doublon(s) supprimé(s).",
        )

    return _redirect_visualisation(new_df, tab="duplicates", selected_col=selected_col, unique_col=unique_col)


@app.route("/action/drop-column", methods=["POST"])
def action_drop_column():
    token, df, token_archives = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    column = request.form.get("column", "")
    save_backup = request.form.get("save_backup") == "on"
    backup_name = request.form.get("backup_name", "")
    tab = request.form.get("tab", "correlation")
    selected_col = request.form.get("selected_col", "")
    unique_col = request.form.get("unique_col", "")

    try:
        new_df, _ = drop_column(
            df, column, token_archives, save_backup=save_backup, backup_name=backup_name
        )
        datasets[token] = new_df
        _set_local_feedback(
            "visualisation", tab, f"Colonne « {column} » supprimée."
        )
    except ValueError:
        new_df = df
        _set_local_feedback(
            "visualisation", tab, "Cette colonne ne peut pas être supprimée.", "error"
        )

    return _redirect_visualisation(new_df, tab=tab, selected_col=selected_col, unique_col=unique_col)


@app.route("/action/change-dtype", methods=["POST"])
def action_change_dtype():
    token, df, _ = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    column = request.form.get("column", "")
    target_type = request.form.get("target_type", "")
    selected_col = request.form.get("selected_col", "")
    unique_col = request.form.get("unique_col", "")

    try:
        new_df, result_info = change_column_dtype(df, column, target_type)
        datasets[token] = new_df
        coerced_count = result_info["invalid_count"]
        if coerced_count > 0:
            message = (
                f"Type modifié ; {coerced_count} valeur(s) non reconnue(s) laissée(s) vide(s)."
            )
        else:
            message = f"Type de « {column} » modifié."
        _set_local_feedback("visualisation", "info", message)
    except ValueError:
        new_df = df
        _set_local_feedback(
            "visualisation", "info", "Conversion impossible. Vérifie la colonne et le type.", "error"
        )

    return _redirect_visualisation(new_df, tab="info", selected_col=selected_col, unique_col=unique_col)


@app.route("/action/normalize-unique", methods=["POST"])
def action_normalize_unique():
    token, df, _ = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    column = request.form.get("column", "")
    strategy = request.form.get("strategy", "most_frequent")
    selected_col = request.form.get("selected_col", "")

    try:
        new_df, changed_rows, _ = normalize_unique_variants(df, column, strategy)
        datasets[token] = new_df
        if changed_rows == 0:
            _set_local_feedback(
                "visualisation", "unique-values", "Aucune variante à regrouper.", "error"
            )
        else:
            _set_local_feedback(
                "visualisation", "unique-values", "Variantes regroupées."
            )
    except ValueError:
        new_df = df
        _set_local_feedback(
            "visualisation", "unique-values", "Regroupement impossible. Vérifie la colonne.", "error"
        )

    return _redirect_visualisation(new_df, tab="unique-values", selected_col=selected_col, unique_col=column)


@app.route("/action/merge-unique", methods=["POST"])
def action_merge_unique():
    token, df, _ = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    column = request.form.get("column", "")
    selected_values = request.form.getlist("values")
    target_value = request.form.get("target_value", "")
    selected_col = request.form.get("selected_col", "")

    try:
        new_df, changed_rows = merge_unique_values(df, column, selected_values, target_value)
        datasets[token] = new_df
        if changed_rows == 0:
            _set_local_feedback(
                "visualisation", "unique-values", "Aucune valeur modifiée.", "error"
            )
        else:
            _set_local_feedback(
                "visualisation", "unique-values", "Valeurs sélectionnées regroupées."
            )
    except ValueError:
        new_df = df
        _set_local_feedback(
            "visualisation",
            "unique-values",
            "Regroupement impossible. Vérifie les valeurs choisies.",
            "error",
        )

    return _redirect_visualisation(new_df, tab="unique-values", selected_col=selected_col, unique_col=column)


@app.route("/action/restore-archive", methods=["POST"])
def action_restore_archive():
    token, df, token_archives = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    archive_name = request.form.get("archive_name", "")
    selected_col = request.form.get("selected_col", "")
    unique_col = request.form.get("unique_col", "")

    try:
        new_df, _ = restore_archive(df, token_archives, archive_name)
        datasets[token] = new_df
        _set_local_feedback("visualisation", "archives", "Archive restaurée.")
    except ValueError:
        new_df = df
        _set_local_feedback(
            "visualisation", "archives", "Restauration impossible.", "error"
        )

    return _redirect_visualisation(new_df, tab="archives", selected_col=selected_col, unique_col=unique_col)


@app.route("/action/delete-archive", methods=["POST"])
def action_delete_archive():
    token, df, token_archives = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    archive_name = request.form.get("archive_name", "")
    selected_col = request.form.get("selected_col", "")
    unique_col = request.form.get("unique_col", "")

    try:
        delete_archive(token_archives, archive_name)
        _set_local_feedback("visualisation", "archives", "Archive supprimée.")
    except ValueError:
        _set_local_feedback(
            "visualisation", "archives", "Archive introuvable.", "error"
        )

    return _redirect_visualisation(df, tab="archives", selected_col=selected_col, unique_col=unique_col)


@app.route("/reset")
def reset():
    token = session.get("dataset_token")

    if token in datasets:
        del datasets[token]
    if token in archives:
        del archives[token]
    preprocessing_states.pop(token, None)
    knn_nb_results.pop(token, None)
    tree_results.pop(token, None)
    trained_models.pop(token, None)
    evaluation_results.pop(token, None)
    prediction_results.pop(token, None)
    prediction_curves.pop(token, None)

    session.pop("dataset_token", None)
    session.pop("filename", None)
    _set_local_feedback("upload", "upload", "Dataset supprimé.")
    return redirect(url_for("index"))




@app.route("/knn-nb", methods=["GET", "POST"])
def knn_nb():
    token, df, _ = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    preprocessing_state = preprocessing_states.get(token)
    preprocessing_ready = (
        preprocessing_state is not None
        and preprocessing_state.get("source_df") is df
    )

    stored_result = knn_nb_results.get(token)
    if stored_result is not None and (
        not preprocessing_ready
        or stored_result.get("source_state") is not preprocessing_state
    ):
        knn_nb_results.pop(token, None)
        stored_result = None

    if request.method == "POST":
        if not preprocessing_ready:
            _set_local_feedback(
                "knn_nb",
                "train",
                "Effectue d'abord le split train/test dans l'onglet Prétraitement.",
                "error",
            )
            return redirect(url_for("knn_nb"))

        action = request.form.get("action", "train")

        if action == "save":
            if stored_result is None:
                _set_local_feedback(
                    "knn_nb",
                    "save",
                    "Entraîne d'abord un modèle avant de le sauvegarder.",
                    "error",
                )
                return redirect(url_for("knn_nb"))

            raw_name = request.form.get("model_filename", "").strip()
            safe_name = secure_filename(raw_name) or "knn_nb_model.joblib"
            if not safe_name.endswith(".joblib"):
                safe_name = f"{safe_name}.joblib"
            saved_path = save_model(stored_result["training_result"], safe_name)
            stored_result["saved_filename"] = safe_name
            stored_result["saved_path"] = saved_path
            _set_local_feedback(
                "knn_nb",
                "save",
                f"Modèle sauvegardé sous « {safe_name} ».",
            )
            return send_file(
                saved_path,
                mimetype="application/octet-stream",
                as_attachment=True,
                download_name=safe_name,
            )

        algorithm = request.form.get("algorithm", "knn")
        naive_bayes_type = request.form.get("naive_bayes_type", "gaussian")
        raw_k = request.form.get("k", "5").strip()

        saved_path = None
        saved_filename = None
        try:
            k_value = int(raw_k) if algorithm == "knn" else 5
        except ValueError:
            _set_local_feedback(
                "knn_nb",
                "train",
                "k doit être un entier positif impair.",
                "error",
            )
            return redirect(url_for("knn_nb"))

        try:
            y_train_model = preprocessing_state["y_train"]
            y_test_model = preprocessing_state["y_test"]
            if isinstance(y_train_model, pd.DataFrame):
                y_train_model = pd.Series(
                    y_train_model.to_numpy().argmax(axis=1),
                    index=y_train_model.index,
                    name=str(preprocessing_state["target_col"]),
                )
            if isinstance(y_test_model, pd.DataFrame):
                y_test_model = pd.Series(
                    y_test_model.to_numpy().argmax(axis=1),
                    index=y_test_model.index,
                    name=str(preprocessing_state["target_col"]),
                )

            training_result = train_model(
                preprocessing_state["X_train"],
                preprocessing_state["X_test"],
                y_train_model,
                y_test_model,
                algorithm=algorithm,
                k=k_value,
                naive_bayes_type=naive_bayes_type,
            )
            training_result["class_names"] = _build_target_class_names(
                preprocessing_state, y_train_model
            )

            preds = list(training_result["predictions"])
            actuals = list(training_result["actual_values"])
            total_test = len(actuals)
            correct_count = sum(
                1 for actual, pred in zip(actuals, preds) if str(actual) == str(pred)
            )
            accuracy_pct = (
                round((correct_count / total_test) * 100, 2) if total_test else 0.0
            )
            preview_rows = [
                {
                    "index": idx + 1,
                    "actual": str(actual),
                    "predicted": str(pred),
                    "match": str(actual) == str(pred),
                }
                for idx, (actual, pred) in enumerate(zip(actuals[:15], preds[:15]))
            ]

            if request.form.get("save_after_train") == "on":
                raw_name = request.form.get("model_filename", "").strip()
                default_name = (
                    f"knn_k{k_value}.joblib"
                    if algorithm == "knn"
                    else f"nb_{naive_bayes_type}.joblib"
                )
                safe_name = secure_filename(raw_name) or default_name
                if not safe_name.endswith(".joblib"):
                    safe_name = f"{safe_name}.joblib"
                saved_path = save_model(training_result, safe_name)
                saved_filename = safe_name

            if algorithm == "knn":
                model_label = "KNN"
            elif naive_bayes_type == "categorical":
                model_label = "Naïve Bayes Catégoriel"
            else:
                model_label = "Naïve Bayes Numérique"
            trained_models.setdefault(token, {})[model_label] = {
                "source_state": preprocessing_state,
                "model": training_result["model"],
            }

            knn_nb_results[token] = {
                "source_state": preprocessing_state,
                "training_result": training_result,
                "algorithm": algorithm,
                "k": k_value,
                "naive_bayes_type": naive_bayes_type,
                "parameters": training_result["parameters"],
                "train_rows": training_result["train_rows"],
                "test_rows": training_result["test_rows"],
                "correct_count": correct_count,
                "accuracy_pct": accuracy_pct,
                "preview_rows": preview_rows,
                "saved_filename": saved_filename,
                "saved_path": saved_path,
            }
            _set_local_feedback(
                "knn_nb",
                "train",
                "Modèle entraîné et prédictions générées sur l'ensemble de test.",
            )
        except (ValueError, TypeError) as exc:
            _set_local_feedback("knn_nb", "train", str(exc), "error")

        if saved_path is not None:
            return send_file(
                saved_path,
                mimetype="application/octet-stream",
                as_attachment=True,
                download_name=saved_filename,
            )

        return redirect(url_for("knn_nb"))

    dataset_summary = None
    if preprocessing_ready:
        X_train = preprocessing_state["X_train"]
        X_test = preprocessing_state["X_test"]
        non_numeric_cols = [
            str(col)
            for col in X_train.columns
            if not pd.api.types.is_numeric_dtype(X_train[col])
        ]
        dataset_summary = {
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "nb_features": len(X_train.columns),
            "target_col": str(preprocessing_state["target_col"]),
            "non_numeric_cols": non_numeric_cols,
        }

    options = {
        "algorithm": stored_result["algorithm"] if stored_result else "knn",
        "k": stored_result["k"] if stored_result else 5,
        "naive_bayes_type": (
            stored_result["naive_bayes_type"] if stored_result else "gaussian"
        ),
    }

    return render_template(
        "knn_nb.html",
        preprocessing_ready=preprocessing_ready,
        dataset_summary=dataset_summary,
        options=options,
        result=stored_result,
        feedback=_take_local_feedback("knn_nb"),
    )


@app.route("/trees", methods=["GET", "POST"])
def trees():
    token, df, _ = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    preprocessing_state = preprocessing_states.get(token)
    preprocessing_ready = (
        preprocessing_state is not None
        and preprocessing_state.get("source_df") is df
    )

    stored_result = tree_results.get(token)
    if stored_result is not None and (
        not preprocessing_ready
        or stored_result.get("source_state") is not preprocessing_state
    ):
        tree_results.pop(token, None)
        stored_result = None

    if request.method == "POST":
        if not preprocessing_ready:
            _set_local_feedback(
                "trees",
                "train",
                "Effectue d'abord le split train/test dans l'onglet Prétraitement.",
                "error",
            )
            return redirect(url_for("trees"))

        if request.form.get("action") == "save":
            if stored_result is None or not preprocessing_ready:
                _set_local_feedback(
                    "trees",
                    "save",
                    "Entraîne d'abord un arbre avant de le sauvegarder.",
                    "error",
                )
                return redirect(url_for("trees"))

            raw_name = request.form.get("model_filename", "").strip()
            default_name = f"tree_{stored_result['model_type']}.joblib"
            safe_name = secure_filename(raw_name) or default_name
            if not safe_name.endswith(".joblib"):
                safe_name = f"{safe_name}.joblib"
            saved_path = save_tree_model(
                stored_result,
                safe_name,
                feature_names=stored_result.get("feature_names"),
                target_name=stored_result.get("target_name"),
                class_names_map=stored_result.get("class_names_map"),
                scaler=stored_result.get("scaler"),
            )
            stored_result["saved_filename"] = safe_name
            stored_result["saved_path"] = saved_path
            _set_local_feedback(
                "trees",
                "save",
                f"Modèle sauvegardé sous « {safe_name} » (emplacement : {saved_path}).",
            )
            return send_file(
                saved_path,
                mimetype="application/octet-stream",
                as_attachment=True,
                download_name=safe_name,
            )

        model_type = request.form.get("model_type", "cart")
        raw_max_depth = request.form.get("max_depth", "").strip()
        raw_min_samples_split = request.form.get("min_samples_split", "2").strip()

        saved_path = None
        saved_filename = None
        try:
            max_depth_val = int(raw_max_depth) if raw_max_depth else None
        except ValueError:
            _set_local_feedback(
                "trees",
                "train",
                "max_depth doit être un nombre entier.",
                "error",
            )
            return redirect(url_for("trees"))

        try:
            min_samples_split_val = int(raw_min_samples_split)
        except ValueError:
            _set_local_feedback(
                "trees",
                "train",
                "min_samples_split doit être un entier supérieur ou égal à 2.",
                "error",
            )
            return redirect(url_for("trees"))

        try:
            y_train_model = preprocessing_state["y_train"]
            if isinstance(y_train_model, pd.DataFrame):
                y_train_model = pd.Series(
                    y_train_model.to_numpy().argmax(axis=1),
                    index=y_train_model.index,
                    name=str(preprocessing_state["target_col"]),
                )

            tree_result = train_decision_tree_model(
                model_type=model_type,
                max_depth=max_depth_val,
                min_samples_split=min_samples_split_val,
                X_train=preprocessing_state["X_train"],
                y_train=y_train_model,
                X_test=preprocessing_state["X_test"],
            )

            class_names_map = _build_target_class_names(
                preprocessing_state, y_train_model
            )
            tree_label = "CART" if model_type == "cart" else "C4.5"
            trained_models.setdefault(token, {})[tree_label] = {
                "source_state": preprocessing_state,
                "model": tree_result["model"],
            }

            if request.form.get("save_after_train") == "on":
                raw_name = request.form.get("model_filename", "").strip()
                default_name = f"tree_{model_type}.joblib"
                safe_name = secure_filename(raw_name) or default_name
                if not safe_name.endswith(".joblib"):
                    safe_name = f"{safe_name}.joblib"
                saved_path = save_tree_model(
                    tree_result,
                    safe_name,
                    feature_names=list(preprocessing_state["X_train"].columns),
                    target_name=preprocessing_state["target_col"],
                    class_names_map=class_names_map,
                    scaler=None,
                )
                saved_filename = safe_name

            tree_results[token] = {
                "source_state": preprocessing_state,
                "model_type": model_type,
                "max_depth_input": raw_max_depth if raw_max_depth else "",
                "min_samples_split": min_samples_split_val,
                "target_name": str(preprocessing_state["target_col"]),
                "class_names_map": class_names_map,
                "scaler": None,
                "saved_filename": saved_filename,
                "saved_path": saved_path,
                **tree_result,
            }
            if saved_filename:
                _set_local_feedback(
                    "trees",
                    "save",
                    f"Modèle sauvegardé sous « {saved_filename} » (emplacement : {saved_path}).",
                )
            _set_local_feedback(
                "trees",
                "train",
                f"{tree_result['full_name']} entraîné avec succès.",
            )
        except (ValueError, TypeError) as exc:
            _set_local_feedback("trees", "train", str(exc), "error")

        if saved_path is not None:
            return send_file(
                saved_path,
                mimetype="application/octet-stream",
                as_attachment=True,
                download_name=saved_filename,
            )

        return redirect(url_for("trees"))

    dataset_summary = None
    max_possible_depth = None
    max_depth_error = None
    model_type = stored_result["model_type"] if stored_result else "cart"
    min_samples_split_value = (
        stored_result["min_samples_split"] if stored_result else 2
    )
    if preprocessing_ready:
        X_train = preprocessing_state["X_train"]
        X_test = preprocessing_state["X_test"]
        non_numeric_cols = [
            str(col)
            for col in X_train.columns
            if not pd.api.types.is_numeric_dtype(X_train[col])
        ]
        dataset_summary = {
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "nb_features": len(X_train.columns),
            "target_col": str(preprocessing_state["target_col"]),
            "non_numeric_cols": non_numeric_cols,
        }
        y_train_for_depth = preprocessing_state["y_train"]
        if isinstance(y_train_for_depth, pd.DataFrame):
            y_train_for_depth = pd.Series(
                y_train_for_depth.to_numpy().argmax(axis=1),
                index=y_train_for_depth.index,
                name=str(preprocessing_state["target_col"]),
            )
        try:
            max_possible_depth = (
                stored_result["max_possible_depth"]
                if stored_result
                else get_max_possible_depth(
                    X_train,
                    y_train_for_depth,
                    model_type=model_type,
                    min_samples_split=min_samples_split_value,
                )
            )
        except (ValueError, TypeError) as exc:
            max_depth_error = str(exc)

    options = {
        "model_type": model_type,
        "max_depth": stored_result["max_depth_input"] if stored_result else "",
        "min_samples_split": min_samples_split_value,
    }

    return render_template(
        "trees.html",
        preprocessing_ready=preprocessing_ready,
        dataset_summary=dataset_summary,
        options=options,
        result=stored_result,
        max_possible_depth=max_possible_depth,
        max_depth_error=max_depth_error,
        feedback=_take_local_feedback("trees"),
    )


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    token, df, _ = _get_active_state()
    token_imported_models = imported_models.get(token, {})
    if df is None and not token_imported_models:
        return _missing_dataset_redirect()

    preprocessing_state = preprocessing_states.get(token) if df is not None else None
    preprocessing_ready = (
        df is not None
        and preprocessing_state is not None
        and preprocessing_state.get("source_df") is df
    )
    if not preprocessing_ready and not token_imported_models:
        prediction_results.pop(token, None)
        batch_prediction_results.pop(token, None)

    candidates = {}
    model_options = []
    feature_specs = []
    dataset_summary = None
    selected_id = ""
    has_models_context = preprocessing_ready or bool(token_imported_models)

    if has_models_context:
        X_train = preprocessing_state["X_train"] if preprocessing_ready else None
        column_lookup = (
            {str(column): column for column in X_train.columns}
            if X_train is not None
            else {}
        )
        model_sources = []

        if preprocessing_ready:
            session_entries = {
                name: entry
                for name, entry in trained_models.get(token, {}).items()
                if entry.get("source_state") is preprocessing_state
            }
            for name in ("KNN", "Naïve Bayes Numérique", "Naïve Bayes Catégoriel", "CART", "C4.5"):
                if name in session_entries:
                    model_sources.append(
                        (f"session:{name}", name, session_entries[name]["model"], False)
                    )

        for model_id, entry in token_imported_models.items():
            model_sources.append((model_id, entry["label"], entry["model"], True))

        for model_id, label, model, is_imported in model_sources:
            features = get_model_features(model)
            if not features and X_train is not None and not is_imported:
                features = list(X_train.columns)

            if is_imported:
                if (
                    preprocessing_ready
                    and X_train is not None
                    and features
                    and all(str(f) in column_lookup for f in features)
                    and all(
                        pd.api.types.is_numeric_dtype(X_train[column_lookup[str(f)]])
                        and not pd.api.types.is_bool_dtype(X_train[column_lookup[str(f)]])
                        for f in features
                    )
                ):
                    feature_data = build_feature_specs(
                        X_train,
                        features,
                        preprocessing_state=preprocessing_state,
                        column_lookup=column_lookup,
                    )
                    matches_preprocessing = True
                else:
                    feature_data = build_feature_specs_from_model(model)
                    matches_preprocessing = False

                candidate = {
                    "id": model_id,
                    "label": label,
                    "model": model,
                    "features": feature_data,
                    "compatible": bool(feature_data),
                    "missing": [] if feature_data else ["Colonnes d'entrée inconnues"],
                    "is_imported": True,
                    "matches_preprocessing": matches_preprocessing,
                }
            else:
                missing = [
                    feature for feature in features
                    if str(feature) not in column_lookup
                ]
                non_numeric = [
                    feature for feature in features
                    if str(feature) in column_lookup
                    and (
                        not pd.api.types.is_numeric_dtype(
                            X_train[column_lookup[str(feature)]]
                        )
                        or pd.api.types.is_bool_dtype(
                            X_train[column_lookup[str(feature)]]
                        )
                    )
                ]
                feature_data = []
                if not missing and not non_numeric:
                    feature_data = build_feature_specs(
                        X_train,
                        features,
                        preprocessing_state=preprocessing_state,
                        column_lookup=column_lookup,
                    )
                candidate = {
                    "id": model_id,
                    "label": label,
                    "model": model,
                    "features": feature_data,
                    "compatible": not missing and not non_numeric,
                    "missing": [
                        *[str(feature) for feature in missing],
                        *[
                            f"{feature} (non numérique)"
                            for feature in non_numeric
                        ],
                    ],
                    "is_imported": False,
                    "matches_preprocessing": True,
                }

            candidates[model_id] = candidate
            model_options.append(
                {
                    "id": model_id,
                    "label": label,
                    "compatible": candidate["compatible"],
                    "missing": candidate["missing"],
                }
            )

        requested_model = (
            request.form.get("model", "")
            if request.method == "POST"
            else request.args.get("model", "")
        )
        selected_candidate = candidates.get(requested_model)
        if (
            request.method != "POST"
            and (
                selected_candidate is None
                or not selected_candidate["compatible"]
            )
        ):
            selected_candidate = next(
                (item for item in candidates.values() if item["compatible"]),
                None,
            )
        selected_id = selected_candidate["id"] if selected_candidate else requested_model
        if selected_candidate is not None:
            feature_specs = selected_candidate["features"]

        if preprocessing_ready and X_train is not None:
            dataset_summary = {
                "train_rows": len(X_train),
                "target_col": str(preprocessing_state["target_col"]),
                "nb_features": len(X_train.columns),
            }

    if request.method == "POST":
        if not has_models_context:
            _set_local_feedback(
                "prediction",
                "predict",
                "Effectue d'abord le prétraitement ou importe un modèle enregistré.",
                "error",
            )
            return redirect(url_for("prediction"))

        action = request.form.get("action", "predict")
        candidate = candidates.get(selected_id)

        def _resolve_class_names(cand):
            model_obj = cand["model"]
            if isinstance(model_obj, dict) and model_obj.get("class_names"):
                return dict(model_obj.get("class_names") or {})
            if preprocessing_ready:
                y_train = preprocessing_state["y_train"]
                if isinstance(y_train, pd.DataFrame):
                    y_train = pd.Series(
                        y_train.to_numpy().argmax(axis=1),
                        index=y_train.index,
                        name=str(preprocessing_state["target_col"]),
                    )
                return _build_target_class_names(preprocessing_state, y_train)
            return {}

        if action == "predict_batch":
            try:
                if candidate is None or not candidate["compatible"]:
                    raise ValueError(
                        "Choisis un modèle compatible avant d'importer un fichier de données."
                    )
                batch_file = request.files.get("batch_file")
                if not batch_file or batch_file.filename == "":
                    raise ValueError("Choisis un fichier CSV ou Excel (.csv, .xlsx, .xls).")
                ext = Path(batch_file.filename).suffix.lower()
                if ext not in {".csv", ".xlsx", ".xls"}:
                    raise ValueError(
                        "Format non pris en charge pour la prédiction par lot. Utilise CSV ou Excel (.xlsx, .xls)."
                    )
                df_batch = load_dataset(batch_file)
                class_names = _resolve_class_names(candidate)
                prep_for_batch = (
                    preprocessing_state
                    if (preprocessing_ready and candidate.get("matches_preprocessing"))
                    else None
                )
                target_for_batch = (
                    preprocessing_state["target_col"]
                    if (preprocessing_ready and candidate.get("matches_preprocessing"))
                    else None
                )
                result_df, label_is_original = validate_and_predict_batch(
                    candidate["model"],
                    df_batch,
                    target_col=target_for_batch,
                    preprocessing_state=prep_for_batch,
                    class_names=class_names,
                )
                batch_prediction_results[token] = {
                    "source_state": preprocessing_state if preprocessing_ready else None,
                    "model_id": selected_id,
                    "model_name": candidate["label"],
                    "source_filename": batch_file.filename,
                    "result_df": result_df,
                    "total_rows": len(result_df),
                    "label_is_original": label_is_original,
                    "saved_filename": None,
                    "saved_path": None,
                }
                _set_local_feedback(
                    "prediction",
                    "batch",
                    f"{len(result_df)} ligne(s) prédite(s) avec succès pour « {batch_file.filename} ».",
                )
            except (ValueError, TypeError) as exc:
                batch_prediction_results.pop(token, None)
                _set_local_feedback("prediction", "batch", str(exc), "error")
            except Exception as exc:
                batch_prediction_results.pop(token, None)
                _set_local_feedback(
                    "prediction",
                    "batch",
                    f"Erreur lors de la lecture ou de la prédiction du fichier : {exc}",
                    "error",
                )
            return redirect(url_for("prediction", model=selected_id or None))

        if action == "save_batch_csv":
            stored_batch = batch_prediction_results.get(token)
            if not stored_batch or stored_batch.get("model_id") != selected_id:
                _set_local_feedback(
                    "prediction",
                    "batch",
                    "Aucun résultat de prédiction par lot à sauvegarder.",
                    "error",
                )
                return redirect(url_for("prediction", model=selected_id or None))

            save_dir = Path(__file__).resolve().parent / "uploads" / "predictions"
            save_dir.mkdir(parents=True, exist_ok=True)
            base_model = secure_filename(stored_batch["model_name"]) or "modele"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_filename = f"predictions_{base_model}_{timestamp}.csv"
            save_path = save_dir / csv_filename
            stored_batch["result_df"].to_csv(save_path, index=False, encoding="utf-8-sig")
            stored_batch["saved_filename"] = csv_filename
            stored_batch["saved_path"] = str(save_path)
            _set_local_feedback(
                "prediction",
                "batch",
                f"Résultats sauvegardés dans « {csv_filename} » (emplacement : {save_path}).",
            )
            return redirect(url_for("prediction", model=selected_id or None))

        prediction_results.pop(token, None)
        try:
            if candidate is None or not candidate["compatible"]:
                raise ValueError(
                    "Choisis un modèle compatible avec les colonnes attendues."
                )

            raw_inputs = {
                feature["column"]: request.form.get(f"feature_{index}", "")
                for index, feature in enumerate(candidate["features"])
            }
            prepared_sample = validate_and_prepare_sample(
                raw_inputs, candidate["features"]
            )

            predicted = predict_with_model(
                candidate["model"],
                prepared_sample,
            )
            class_names = _resolve_class_names(candidate)
            prediction_results[token] = {
                "source_state": preprocessing_state if preprocessing_ready else None,
                "model_id": selected_id,
                "model_name": candidate["label"],
                "predicted_label": class_names.get(
                    str(predicted), str(predicted)
                ),
                "label_is_original": str(predicted) in class_names,
            }
            _set_local_feedback(
                "prediction",
                "predict",
                "La classe a été prédite avec succès.",
            )
        except (ValueError, TypeError) as exc:
            _set_local_feedback(
                "prediction",
                "predict",
                str(exc),
                "error",
            )

        return redirect(url_for("prediction", model=selected_id or None))

    result = prediction_results.get(token)
    if result is not None and (
        (preprocessing_ready and result.get("source_state") is not preprocessing_state and not str(result.get("model_id", "")).startswith("imported:"))
        or result.get("model_id") != selected_id
    ):
        prediction_results.pop(token, None)
        result = None

    batch_result_data = batch_prediction_results.get(token)
    if batch_result_data is not None and batch_result_data.get("model_id") != selected_id:
        batch_result_data = None

    batch_preview = None
    if batch_result_data is not None:
        df_res = batch_result_data["result_df"]
        preview_limit = 200
        batch_preview = {
            "source_filename": batch_result_data["source_filename"],
            "model_name": batch_result_data["model_name"],
            "total_rows": batch_result_data["total_rows"],
            "displayed_rows": min(len(df_res), preview_limit),
            "columns": [str(c) for c in df_res.columns],
            "rows": df_res.head(preview_limit).values.tolist(),
            "saved_filename": batch_result_data.get("saved_filename"),
            "saved_path": batch_result_data.get("saved_path"),
        }

    return render_template(
        "predict.html",
        preprocessing_ready=preprocessing_ready,
        has_models_context=has_models_context,
        dataset_summary=dataset_summary,
        model_options=model_options,
        selected_model=selected_id if has_models_context else "",
        feature_specs=feature_specs,
        result=result,
        batch_result=batch_preview,
        feedback=_take_local_feedback("prediction"),
    )


@app.route("/prediction/download-csv")
def download_batch_predictions():
    token = session.get("dataset_token")
    stored_batch = batch_prediction_results.get(token) if token else None
    if not stored_batch:
        _set_local_feedback(
            "prediction",
            "batch",
            "Aucun résultat de prédiction par lot à télécharger.",
            "error",
        )
        return redirect(url_for("prediction"))

    csv_bytes = stored_batch["result_df"].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    download_name = stored_batch.get("saved_filename") or "predictions_resultats.csv"
    return send_file(
        BytesIO(csv_bytes),
        mimetype="text/csv; charset=utf-8",
        as_attachment=True,
        download_name=download_name,
    )


@app.route("/evaluation", methods=["GET", "POST"])
def evaluation():
    token, df, _ = _get_active_state()
    if df is None:
        return _missing_dataset_redirect()

    preprocessing_state = preprocessing_states.get(token)
    preprocessing_ready = (
        preprocessing_state is not None
        and preprocessing_state.get("source_df") is df
    )

    session_models = {}
    if preprocessing_ready:
        for name, entry in trained_models.get(token, {}).items():
            if entry.get("source_state") is preprocessing_state:
                session_models[name] = entry["model"]

    stored_result = evaluation_results.get(token)
    if stored_result is not None and (
        not preprocessing_ready
        or stored_result.get("source_state") is not preprocessing_state
    ):
        evaluation_results.pop(token, None)
        stored_result = None

    if request.method == "POST":
        if not preprocessing_ready:
            _set_local_feedback(
                "evaluation",
                "eval",
                "Effectue d'abord le split train/test dans l'onglet Prétraitement.",
                "error",
            )
            return redirect(url_for("evaluation"))

        action = request.form.get("action", "evaluate")
        selected_model = request.form.get("selected_model", "")

        if action == "analyze_k":
            try:
                y_train_curve = preprocessing_state["y_train"]
                if isinstance(y_train_curve, pd.DataFrame):
                    y_train_curve = pd.Series(
                        y_train_curve.to_numpy().argmax(axis=1),
                        index=y_train_curve.index,
                        name=str(preprocessing_state["target_col"]),
                    )
                curve = compute_knn_k_curve(
                    preprocessing_state["X_train"],
                    y_train_curve,
                )
                if curve is None:
                    raise ValueError(
                        "La courbe KNN nécessite des données numériques complètes "
                        "et au moins deux exemples par classe."
                    )
                prediction_curves[token] = {
                    "source_state": preprocessing_state,
                    **curve,
                }
                _set_local_feedback(
                    "evaluation",
                    "curve",
                    "La précision moyenne a été calculée pour chaque valeur de k.",
                )
            except (ValueError, TypeError) as exc:
                _set_local_feedback("evaluation", "curve", str(exc), "error")
            return redirect(url_for("evaluation"))

        if action == "select_model" and stored_result is not None:
            models_map = stored_result["models_map"]
            if selected_model in models_map:
                y_test_eval = stored_result["y_test_eval"]
                X_test = preprocessing_state["X_test"]
                focus_estimator = models_map[selected_model]
                focus_features = prepare_model_input(focus_estimator, X_test)
                y_pred_focus = focus_estimator.predict(focus_features)
                y_score_focus = (
                    focus_estimator.predict_proba(focus_features)
                    if hasattr(focus_estimator, "predict_proba")
                    else None
                )
                stored_result["focus_model"] = selected_model
                stored_result["cm_image"] = plot_confusion_matrix(
                    y_test_eval,
                    y_pred_focus,
                    title=f"Matrice de confusion — {selected_model}",
                    class_names=stored_result["target_class_names"],
                )
                stored_result["roc_image"] = plot_roc_curve(
                    y_test_eval,
                    y_score_focus,
                    title=f"Courbe ROC — {selected_model}",
                    model_classes=getattr(focus_estimator, "classes_", None),
                    class_names=stored_result["target_class_names"],
                )
                stored_result["focus_cm"] = stored_result["raw_results"][selected_model][
                    "confusion_matrix"
                ].tolist()
            return redirect(url_for("evaluation"))

        eval_scope = request.form.get("eval_scope", "all")

        try:
            X_train = preprocessing_state["X_train"]
            X_test = preprocessing_state["X_test"]
            y_train_eval = preprocessing_state["y_train"]
            y_test_eval = preprocessing_state["y_test"]

            if isinstance(y_train_eval, pd.DataFrame):
                y_train_eval = pd.Series(
                    y_train_eval.to_numpy().argmax(axis=1),
                    index=y_train_eval.index,
                    name=str(preprocessing_state["target_col"]),
                )
            if isinstance(y_test_eval, pd.DataFrame):
                y_test_eval = pd.Series(
                    y_test_eval.to_numpy().argmax(axis=1),
                    index=y_test_eval.index,
                    name=str(preprocessing_state["target_col"]),
                )
            target_class_names = _build_target_class_names(
                preprocessing_state, y_train_eval
            )

            if X_train.empty or X_test.empty:
                raise ValueError("Les ensembles d'entraînement ou de test sont vides.")
            if X_train.isna().any().any() or X_test.isna().any().any():
                raise ValueError(
                    "Les variables explicatives contiennent des valeurs manquantes. Impute-les dans Prétraitement."
                )
            if not all(
                pd.api.types.is_numeric_dtype(X_train[col]) for col in X_train.columns
            ):
                raise ValueError(
                    "Certaines variables explicatives ne sont pas numériques. Encode-les dans Prétraitement."
                )
            if pd.Series(y_train_eval).isna().any() or pd.Series(y_test_eval).isna().any():
                raise ValueError(
                    "La variable cible contient des valeurs manquantes. Impute-les dans Prétraitement."
                )
            if pd.Series(y_train_eval).nunique() < 2:
                raise ValueError("La variable cible doit contenir au moins 2 classes.")

            if eval_scope == "trained_only":
                if not session_models:
                    raise ValueError(
                        "Aucun modèle n'a encore été entraîné dans les onglets dédiés. "
                        "Entraîne au moins un modèle ou choisis « Évaluer les 4 modèles »."
                    )
                models_to_eval = dict(session_models)
            else:
                k_default = min(5, len(X_train))
                if k_default % 2 == 0:
                    k_default = max(1, k_default - 1)
                default_factories = {
                    "CART": lambda: DecisionTreeClassifier(criterion="gini", random_state=42),
                    "C4.5": lambda: DecisionTreeClassifier(criterion="entropy", random_state=42),
                    "KNN": lambda: KNeighborsClassifier(n_neighbors=k_default),
                    "Naïve Bayes Numérique": lambda: GaussianNB(),
                }
                models_to_eval = {}
                for model_name in (
                    "CART",
                    "C4.5",
                    "KNN",
                    "Naïve Bayes Numérique",
                    "Naïve Bayes Catégoriel",
                ):
                    if model_name in session_models:
                        models_to_eval[model_name] = session_models[model_name]
                    elif model_name == "Naïve Bayes Catégoriel":
                        try:
                            cat_result = train_model(
                                X_train,
                                X_test,
                                y_train_eval,
                                y_test_eval,
                                algorithm="naive_bayes",
                                naive_bayes_type="categorical",
                            )
                            models_to_eval[model_name] = cat_result["model"]
                        except ValueError:
                            pass
                    else:
                        est = default_factories[model_name]()
                        est.fit(X_train, y_train_eval)
                        models_to_eval[model_name] = est

            all_results = evaluate_all_models(models_to_eval, X_test, y_test_eval)

            focus_model = (
                selected_model
                if selected_model in all_results
                else max(all_results, key=lambda name: all_results[name]["accuracy"])
            )
            focus_estimator = models_to_eval[focus_model]
            focus_features = prepare_model_input(focus_estimator, X_test)
            y_pred_focus = focus_estimator.predict(focus_features)
            y_score_focus = (
                focus_estimator.predict_proba(focus_features)
                if hasattr(focus_estimator, "predict_proba")
                else None
            )

            cm_image = plot_confusion_matrix(
                y_test_eval,
                y_pred_focus,
                title=f"Matrice de confusion — {focus_model}",
                class_names=target_class_names,
            )
            roc_image = plot_roc_curve(
                y_test_eval,
                y_score_focus,
                title=f"Courbe ROC — {focus_model}",
                model_classes=getattr(focus_estimator, "classes_", None),
                class_names=target_class_names,
            )
            comparison_image = plot_model_comparison(all_results)
            tree_curve_image = plot_tree_depth_curve(
                X_train, X_test, y_train_eval, y_test_eval
            )

            metrics_rows = [
                {
                    "name": name,
                    "accuracy": round(res["accuracy"] * 100, 2),
                    "precision": round(res["precision"] * 100, 2),
                    "recall": round(res["recall"] * 100, 2),
                    "f1_score": round(res["f1_score"] * 100, 2),
                    "auc": round(res["auc"], 4) if res["auc"] is not None else "—",
                    "from_session": name in session_models,
                }
                for name, res in all_results.items()
            ]

            evaluation_results[token] = {
                "source_state": preprocessing_state,
                "eval_scope": eval_scope,
                "focus_model": focus_model,
                "models_map": models_to_eval,
                "raw_results": all_results,
                "y_test_eval": y_test_eval,
                "target_class_names": target_class_names,
                "metrics_rows": metrics_rows,
                "focus_cm": all_results[focus_model]["confusion_matrix"].tolist(),
                "cm_image": cm_image,
                "roc_image": roc_image,
                "comparison_image": comparison_image,
                "tree_curve_image": tree_curve_image,
            }
            _set_local_feedback(
                "evaluation",
                "eval",
                f"Évaluation terminée ({len(all_results)} modèle(s) analysé(s)).",
            )
        except (ValueError, TypeError) as exc:
            _set_local_feedback("evaluation", "eval", str(exc), "error")

        return redirect(url_for("evaluation"))

    dataset_summary = None
    if preprocessing_ready:
        X_train = preprocessing_state["X_train"]
        X_test = preprocessing_state["X_test"]
        non_numeric_cols = [
            str(col)
            for col in X_train.columns
            if not pd.api.types.is_numeric_dtype(X_train[col])
        ]
        dataset_summary = {
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "nb_features": len(X_train.columns),
            "target_col": str(preprocessing_state["target_col"]),
            "non_numeric_cols": non_numeric_cols,
        }

    model_statuses = [
        {"name": name, "trained": name in session_models}
        for name in (
            "CART",
            "C4.5",
            "KNN",
            "Naïve Bayes Numérique",
            "Naïve Bayes Catégoriel",
        )
    ]

    curve = prediction_curves.get(token)
    if curve is not None and (
        not preprocessing_ready
        or curve.get("source_state") is not preprocessing_state
    ):
        prediction_curves.pop(token, None)
        curve = None

    return render_template(
        "evaluation.html",
        preprocessing_ready=preprocessing_ready,
        dataset_summary=dataset_summary,
        model_statuses=model_statuses,
        has_session_models=bool(session_models),
        result=stored_result,
        curve=curve,
        feedback=_take_local_feedback("evaluation"),
    )


if __name__ == "__main__":
    app.run(debug=True)
