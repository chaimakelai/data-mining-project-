import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from src.data_operations import (
    NORMALIZE_STRATEGIES,
    SUPPORTED_DTYPES,
    analyze_unique_values,
    detect_columns_with_variants,
)


MAX_DUPLICATE_ROWS = 200


def _format_value(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _mpl_figure_to_base64(fig):
    """Encode une figure Matplotlib en PNG base64 puis libère la mémoire."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _build_histogram_image(df, column):
    """Trace un histogramme pour une seule colonne numérique."""
    if not column:
        return None

    series = df[column].astype("float64").dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    if series.empty:
        ax.text(0.5, 0.5, "Aucune valeur non nulle", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.hist(series, bins=20, color="#75975e", edgecolor="#ddead1")
        ax.set_xlabel(str(column))
        ax.set_ylabel("Effectif")
        ax.grid(axis="y", color="#ddead1", alpha=0.6)
        ax.set_axisbelow(True)
    ax.set_title(f"Histogramme — {column}", color="#493b4b")
    fig.tight_layout()
    return _mpl_figure_to_base64(fig)


def _build_categorical_distribution_image(df, column):
    """Trace la distribution des modalités d'une colonne catégorielle."""
    if not column:
        return None

    counts = (
        df[column]
        .fillna("Valeur manquante")
        .astype(str)
        .value_counts()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    if counts.empty:
        ax.text(0.5, 0.5, "Aucune valeur à afficher", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.bar(counts.index, counts.values, color="#75975e", edgecolor="#ddead1")
        ax.set_xlabel(str(column))
        ax.set_ylabel("Effectif")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", color="#ddead1", alpha=0.6)
        ax.set_axisbelow(True)
    ax.set_title(f"Distribution catégorielle — {column}", color="#493b4b")
    fig.tight_layout()
    return _mpl_figure_to_base64(fig)

def _build_boxplot_image(df, column):
    """Trace un box plot Seaborn pour une seule colonne numérique."""
    if not column:
        return None

    series = df[column].astype("float64").dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    if series.empty:
        ax.text(0.5, 0.5, "Aucune valeur non nulle", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        sns.boxplot(y=series, ax=ax, color="#b3cf99")
        ax.set_ylabel(str(column))
        ax.grid(axis="y", color="#ddead1", alpha=0.6)
        ax.set_axisbelow(True)
    ax.set_title(f"Box Plot — {column}", color="#493b4b")
    fig.tight_layout()
    return _mpl_figure_to_base64(fig)


def _build_grouped_boxplot_image(df, category_col, value_col):
    """Trace un box plot Seaborn d'une variable numérique regroupée par une colonne catégorielle."""
    if not category_col or not value_col:
        return None

    plot_df = pd.DataFrame({
        "category": df[category_col].fillna("Valeur manquante").astype(str),
        "value": pd.to_numeric(df[value_col], errors="coerce"),
    }).dropna(subset=["value"])

    fig, ax = plt.subplots(figsize=(8, 4))
    if plot_df.empty:
        ax.text(0.5, 0.5, "Aucune valeur non nulle", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        sns.boxplot(data=plot_df, x="category", y="value", ax=ax, color="#b3cf99")
        ax.set_xlabel(str(category_col))
        ax.set_ylabel(str(value_col))
        if plot_df["category"].nunique() > 5:
            ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", color="#ddead1", alpha=0.6)
        ax.set_axisbelow(True)
    ax.set_title(f"Box Plot — {value_col} selon {category_col}", color="#493b4b")
    fig.tight_layout()
    return _mpl_figure_to_base64(fig)


def _figure_html(fig):
    return fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={
            "displayModeBar": True,
            "displaylogo": False,
            "responsive": True,
            "modeBarButtons": [["toImage", "zoomIn2d", "zoomOut2d"]],
        },
    )


def _build_duplicates_table(df, columns):
    """Construit le tableau des lignes en double (conservées + doublons à supprimer)."""
    dup_all_mask = df.duplicated(keep=False)
    if not dup_all_mask.any():
        return ["Ligne", "Statut"] + columns, [], 0, False

    dup_extra_mask = df.duplicated(keep="first")
    dup_df = df.loc[dup_all_mask]
    sortable = []
    for idx, row in zip(dup_df.index, dup_df.itertuples(index=False, name=None)):
        formatted = [_format_value(value) for value in row]
        status = "Doublon" if bool(dup_extra_mask.loc[idx]) else "Conservée (1ère)"
        sortable.append((tuple(formatted), [int(idx) + 1, status] + formatted))

    sortable.sort(key=lambda item: (item[0], item[1][0]))
    total = len(sortable)
    truncated = total > MAX_DUPLICATE_ROWS
    rows = [item[1] for item in sortable[:MAX_DUPLICATE_ROWS]]
    return ["Ligne", "Statut"] + columns, rows, total, truncated


def _build_archives_view(archives_dict):
    """Formate les sauvegardes en mémoire pour l'affichage dans l'interface."""
    if not archives_dict:
        return []

    items = []
    for entry in archives_dict.values():
        data = entry["data"]
        if isinstance(data, pd.Series):
            preview_headers = [entry["source"]]
            preview_rows = [[_format_value(v)] for v in data.head(5).tolist()]
        else:
            preview_headers = [str(c) for c in data.columns]
            preview_rows = [
                [_format_value(v) for v in row]
                for row in data.head(5).itertuples(index=False, name=None)
            ]
        items.append({
            "name": entry["name"],
            "kind": entry["kind"],
            "source": entry["source"],
            "rows": entry["rows"],
            "cols": entry["cols"],
            "created_at": entry["created_at"],
            "preview_headers": preview_headers,
            "preview_rows": preview_rows,
        })
    return items


def build_visualization(
    df,
    selected_col="",
    unique_col="",
    archives_dict=None,
    histogram_column="all",
    categorical_column="all",
    boxplot_column="",
    target_col="",
):
    """Prépare toutes les données affichées dans visualization.html."""
    if df is None:
        raise ValueError("Aucun dataset n'a été fourni.")

    columns = [str(column) for column in df.columns]
    numeric_columns = list(df.select_dtypes(include="number").columns)
    categorical_columns = [
        col for col in df.columns
        if col not in numeric_columns and df[col].nunique(dropna=True) <= 30
    ]

    # Aperçu
    preview_headers = columns
    preview = [
        [_format_value(value) for value in row]
        for row in df.head(5).itertuples(index=False, name=None)
    ]

    # Informations générales
    info_headers = ["Attribut", "Type", "Valeurs non nulles", "Valeurs manquantes"]
    info = []
    for col in df.columns:
        info.append([
            str(col),
            str(df[col].dtype),
            int(df[col].notna().sum()),
            int(df[col].isna().sum())
        ])

    # Statistiques descriptives : uniquement les six mesures demandées.
    stats_headers = ["Attribut", "Minimum", "Q1 (25%)", "Médiane (50%)",
                     "Q3 (75%)", "Maximum"]
    stats = []
    if numeric_columns:
        for col in numeric_columns:
            series = df[col].dropna()
            if series.empty:
                values = ["—"] * 5
            else:
                values = [
                    _format_value(series.min()),
                    _format_value(series.quantile(0.25)),
                    _format_value(series.median()),
                    _format_value(series.quantile(0.75)),                   
                    _format_value(series.max())
                ]
            stats.append([str(col)] + values)

    # Valeurs manquantes
    missing_headers = ["Attribut", "Nombre de valeurs manquantes"]
    missing = []
    for col in df.columns:
        count = int(df[col].isna().sum())
        missing.append([str(col), count])

    # Doublons
    duplicate_count = int(df.duplicated().sum())
    duplicates_headers = ["Indicateur", "Valeur"]
    duplicates = [
        ["Nombre de lignes", int(len(df))],
        ["Nombre de doublons", duplicate_count]
    ]
    (
        duplicate_rows_headers,
        duplicate_rows,
        duplicate_rows_total,
        duplicate_rows_truncated,
    ) = _build_duplicates_table(df, columns)

    numeric_column_names = [str(column) for column in numeric_columns]
    histogram_column = str(histogram_column or "all")
    if histogram_column != "all" and histogram_column not in numeric_column_names:
        histogram_column = "all"
    histogram_columns = (
        numeric_columns
        if histogram_column == "all"
        else [column for column in numeric_columns if str(column) == histogram_column]
    )
    histograms = [
        {"column": str(column), "image": _build_histogram_image(df, column)}
        for column in histogram_columns
    ]

    categorical_column_names = [str(column) for column in categorical_columns]
    categorical_column = str(categorical_column or "all")
    if categorical_column != "all" and categorical_column not in categorical_column_names:
        categorical_column = "all"
    distribution_columns = (
        categorical_columns
        if categorical_column == "all"
        else [
            column for column in categorical_columns
            if str(column) == categorical_column
        ]
    )
    distributions = [
        {
            "column": str(column),
            "image": _build_categorical_distribution_image(df, column),
        }
        for column in distribution_columns
    ]

    default_plot_column = (
        selected_col if selected_col in numeric_column_names
        else numeric_column_names[0] if numeric_column_names
        else ""
    )
    if boxplot_column not in numeric_column_names:
        boxplot_column = default_plot_column
    boxplot_data_column = next(
        (column for column in numeric_columns if str(column) == boxplot_column),
        None,
    )

    correlation_html = None
    if len(numeric_columns) >= 2 and (not selected_col or selected_col in numeric_columns):
        corr = df[numeric_columns].corr(numeric_only=True)
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            title="Matrice de corrélation",
            color_continuous_scale=[
                "#b7655b", "#f3d77d", "#ffffff", "#ddead1", "#75975e"
            ],
            color_continuous_midpoint=0,
        )
        fig.update_layout(
            font={"family": "Poppins, sans-serif", "color": "#493b4b"},
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
        )
        correlation_html = _figure_html(fig)

    boxplots_image = _build_boxplot_image(df, boxplot_data_column)
    target_is_numeric = any(str(column) == str(target_col) for column in numeric_columns)
    target_data_column = next(
        (column for column in df.columns if str(column) == str(target_col)),
        None,
    )
    if target_data_column is None:
        target_boxplot_image = None
    elif target_is_numeric:
        target_boxplot_image = _build_boxplot_image(df, target_data_column)
    elif boxplot_data_column is not None:
        target_boxplot_image = _build_grouped_boxplot_image(
            df, target_data_column, boxplot_data_column
        )
    else:
        target_boxplot_image = None

    variant_columns = detect_columns_with_variants(df)
    if unique_col and unique_col in df.columns:
        chosen_unique_col = unique_col
    elif selected_col and selected_col in df.columns:
        chosen_unique_col = selected_col
    elif variant_columns:
        chosen_unique_col = variant_columns[0]
    elif categorical_columns:
        chosen_unique_col = str(categorical_columns[0])
    elif columns:
        chosen_unique_col = columns[0]
    else:
        chosen_unique_col = ""

    unique_analysis = analyze_unique_values(df, chosen_unique_col)
    archives_list = _build_archives_view(archives_dict)

    return {
        "columns": columns,
        "numeric_columns": numeric_column_names,
        "histogram_column": histogram_column,
        "categorical_columns": categorical_column_names,
        "categorical_column": categorical_column,
        "boxplot_column": boxplot_column,
        "target_col": str(target_col) if target_col else "",
        "selected_col": selected_col,
        "unique_col": chosen_unique_col,
        "unique_analysis": unique_analysis,
        "variant_columns": variant_columns,
        "supported_dtypes": SUPPORTED_DTYPES,
        "normalize_strategies": NORMALIZE_STRATEGIES,
        "row_count": len(df),
        "column_count": len(df.columns),
        "archive_count": len(archives_list),
        "archives_list": archives_list,
        "preview_headers": preview_headers,
        "preview": preview,
        "info_headers": info_headers,
        "info": info,
        "stats_headers": stats_headers,
        "stats": stats,
        "missing_headers": missing_headers,
        "missing": missing,
        "duplicates_headers": duplicates_headers,
        "duplicates": duplicates,
        "duplicate_count": duplicate_count,
        "duplicate_rows_headers": duplicate_rows_headers,
        "duplicate_rows": duplicate_rows,
        "duplicate_rows_total": duplicate_rows_total,
        "duplicate_rows_truncated": duplicate_rows_truncated,
        "histograms": histograms,
        "distributions": distributions,
        "correlation_html": correlation_html,
        "boxplots_image": boxplots_image,
        "target_boxplot_image": target_boxplot_image,
    }

