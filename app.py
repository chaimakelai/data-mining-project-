from flask import Flask, render_template, request, redirect, url_for, session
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
    normaliser_cible,
    normaliser_donnees,
    split_train_test,
    traiter_outliers_cible,
    traiter_outliers_train,
)
import uuid

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

# Stockage temporaire en mémoire : les datasets et archives disparaissent à l'arrêt du serveur.
datasets = {}
archives = {}
preprocessing_states = {}
PREPROCESSING_TEST_SIZE = 0.20

NAV_ITEMS = (
    {"label": "Visualisation", "endpoint": "visualisation", "icon": "◫"},
    {"label": "Prétraitement", "endpoint": "preprocessing", "icon": "✳"},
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
                    outliers_target = request.form.get("outliers_target") == "on"
                    action = request.form.get("action", "")
                    if not selected and not outliers_target:
                        raise ValueError(
                            "Sélectionne au moins un attribut numérique ou coche la cible."
                        )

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

                    if outliers_target:
                        cur_X_train, cur_y_train, cur_y_test, target_outlier_summary = (
                            traiter_outliers_cible(
                                cur_X_train,
                                cur_y_train,
                                cur_y_test,
                                action,
                            )
                        )
                        outlier_summary["cible"] = target_outlier_summary
                        if action == "drop":
                            dropped_t = target_outlier_summary["outliers_train_idx"]
                            cur_y_train_orig = cur_y_train_orig.drop(index=dropped_t, errors="ignore")
                            synced_df = synced_df.drop(index=dropped_t, errors="ignore")
                        elif action == "clip":
                            cur_y_train_orig = cur_y_train.copy()
                            cur_y_test_orig = cur_y_test.copy()
                            target_col = preprocessing_state["target_col"]
                            if target_col in synced_df.columns:
                                _sync_column_values(
                                    synced_df, target_col, cur_y_train, cur_y_test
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
                        "outliers_target": outliers_target,
                    }
                    _set_local_feedback(
                        "preprocessing", "outliers", "Outliers traités."
                    )
                elif stage == "scale":
                    selected = resolve_columns("columns", X_train)
                    scale_target = request.form.get("scale_target") == "on"
                    method = request.form.get("method", "")
                    if not selected and not scale_target:
                        raise ValueError(
                            "Sélectionne au moins un attribut numérique ou coche la cible."
                        )

                    scaling_summary = {"methode": method, "colonnes": [], "cible": None}
                    if selected:
                        next_state["X_train"], next_state["X_test"], _, feat_scale_summary = (
                            normaliser_donnees(X_train, X_test, selected, methode=method)
                        )
                        scaling_summary["methode"] = feat_scale_summary["methode"]
                        scaling_summary["colonnes"] = feat_scale_summary["colonnes"]

                    if scale_target:
                        next_y_train, next_y_test, _, target_scale_summary = (
                            normaliser_cible(
                                preprocessing_state["y_train"],
                                preprocessing_state["y_test"],
                                methode=method,
                            )
                        )
                        next_state["y_train"] = next_y_train
                        next_state["y_test"] = next_y_test
                        next_state["y_train_original"] = next_y_train.copy()
                        next_state["y_test_original"] = next_y_test.copy()
                        scaling_summary["methode"] = target_scale_summary["methode"]
                        scaling_summary["cible"] = target_scale_summary

                    synced_df = _sync_imputation_to_dataset(
                        df,
                        next_state["X_train"],
                        next_state["X_test"],
                        selected,
                        target_col=preprocessing_state["target_col"],
                        y_train=next_state["y_train"],
                        y_test=next_state["y_test"],
                        impute_target=scale_target,
                    )
                    datasets[token] = synced_df
                    next_state["source_df"] = synced_df
                    df = synced_df

                    summaries["scaling"] = scaling_summary
                    options["scaling"] = {
                        "method": method,
                        "columns": [str(column) for column in selected],
                        "scale_target": scale_target,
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
        except (ValueError, TypeError):
            error_messages = {
                "split": "Vérifie la cible et réessaie.",
                "impute": "Vérifie la méthode et les attributs choisis.",
                "encode": "Vérifie la cible et les colonnes choisies.",
                "outliers": "Choisis des colonnes numériques et une action.",
                "scale": "Choisis des colonnes numériques et une méthode.",
                "reset": "Le prétraitement n'a pas pu être réinitialisé.",
            }
            _set_local_feedback(
                "preprocessing",
                stage
                if preprocessing_state is not None
                and stage in {"split", "impute", "encode", "outliers", "scale"}
                else "split",
                error_messages.get(stage, "Cette étape n'a pas pu être appliquée."),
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
                pd.api.types.is_numeric_dtype(y_train)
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
            "outliers": {"action": "keep", "columns": [], "outliers_target": False},
            "scaling": {"method": "standard", "columns": [], "scale_target": False},
        }
        options.update(preprocessing_state["options"])
    else:
        numeric_columns = [
            str(column) for column in df.select_dtypes(include="number").columns
        ]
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
            "outliers": {"action": "keep", "columns": [], "outliers_target": False},
            "scaling": {"method": "standard", "columns": [], "scale_target": False},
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
        target_column is not None
        and pd.api.types.is_numeric_dtype(df[target_column])
        and not pd.api.types.is_bool_dtype(df[target_column])
    )

    return render_template(
        "preprocess.html",
        filename=session.get("filename", "dataset"),
        columns=columns,
        numeric_columns=numeric_columns,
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

    session.pop("dataset_token", None)
    session.pop("filename", None)
    _set_local_feedback("upload", "upload", "Dataset supprimé.")
    return redirect(url_for("index"))




if __name__ == "__main__":
    app.run(debug=True)
