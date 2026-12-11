from flask import Flask, render_template, request, redirect, url_for, flash, session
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
import uuid

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

# Stockage temporaire en mémoire : les datasets et archives disparaissent à l'arrêt du serveur.
datasets = {}
archives = {}

VALID_TABS = {
    "preview", "info", "stats", "missing", "duplicates",
    "histograms", "distributions", "correlation", "boxplots",
    "unique-values", "archives",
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
    flash("Importe d'abord un dataset.", "error")
    return redirect(url_for("index"))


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
            archives[token] = {}
            session["filename"] = uploaded.filename
            flash("Fichier importé avec succès.", "success")
            return redirect(url_for("visualisation"))

        except Exception as error:
            flash(f"Impossible de lire le fichier : {error}", "error")
            return redirect(url_for("index"))

    return render_template("index.html", filename=session.get("filename"))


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

    content = build_visualization(
        df,
        selected_col,
        unique_col,
        token_archives,
        histogram_column=request.args.get("histogram_column", "all"),
        categorical_column=request.args.get("categorical_column", "all"),
        boxplot_column=request.args.get("boxplot_column", ""),
    )

    return render_template(
        "visualization.html",
        filename=session.get("filename", "dataset"),
        active_tab=active_tab,
        **content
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

    new_df, removed_count, archive_name = drop_duplicate_rows(
        df, token_archives, save_backup=save_backup, backup_name=backup_name
    )
    datasets[token] = new_df

    if removed_count == 0:
        flash("Aucun doublon à supprimer.", "error")
    else:
        msg = f"{removed_count} doublon(s) supprimé(s) du DataFrame actif."
        if archive_name:
            msg += f" Sauvegarde enregistrée sous « {archive_name} »."
        flash(msg, "success")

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
        new_df, archive_name = drop_column(
            df, column, token_archives, save_backup=save_backup, backup_name=backup_name
        )
        datasets[token] = new_df
        msg = f"Colonne « {column} » supprimée du DataFrame actif."
        if archive_name:
            msg += f" Sauvegarde enregistrée sous « {archive_name} »."
        flash(msg, "success")
    except ValueError as error:
        new_df = df
        flash(str(error), "error")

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
        new_dtype = result_info["new_dtype"]
        coerced_count = result_info["invalid_count"]
        samples = result_info["invalid_samples"]
        msg = f"Colonne « {column} » convertie en « {new_dtype} »."
        if coerced_count > 0:
            msg += (
                f" {coerced_count} valeur(s) non convertible(s) remplacée(s) par NaN"
                f" ({', '.join(samples)})."
            )
        flash(msg, "success")
    except ValueError as error:
        new_df = df
        flash(str(error), "error")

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
        new_df, changed_rows, merged_groups = normalize_unique_variants(df, column, strategy)
        datasets[token] = new_df
        if changed_rows == 0:
            flash(f"Aucune variante à regrouper dans « {column} ».", "error")
        else:
            flash(
                f"{merged_groups} groupe(s) de variantes regroupé(s) dans « {column} » "
                f"({changed_rows} cellule(s) mise(s) à jour).",
                "success",
            )
    except ValueError as error:
        new_df = df
        flash(str(error), "error")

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
            flash("Aucune cellule modifiée.", "error")
        else:
            flash(
                f"{len(selected_values)} valeur(s) regroupée(s) en « {target_value.strip()} » "
                f"({changed_rows} cellule(s) mise(s) à jour).",
                "success",
            )
    except ValueError as error:
        new_df = df
        flash(str(error), "error")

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
        new_df, msg = restore_archive(df, token_archives, archive_name)
        datasets[token] = new_df
        flash(msg, "success")
    except ValueError as error:
        new_df = df
        flash(str(error), "error")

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
        flash(f"Sauvegarde « {archive_name} » supprimée.", "success")
    except ValueError as error:
        flash(str(error), "error")

    return _redirect_visualisation(df, tab="archives", selected_col=selected_col, unique_col=unique_col)


@app.route("/reset")
def reset():
    token = session.get("dataset_token")

    if token in datasets:
        del datasets[token]
    if token in archives:
        del archives[token]

    session.pop("dataset_token", None)
    session.pop("filename", None)
    flash("Dataset supprimé. Tu peux importer un autre fichier.", "success")
    return redirect(url_for("index"))




if __name__ == "__main__":
    app.run(debug=True)
