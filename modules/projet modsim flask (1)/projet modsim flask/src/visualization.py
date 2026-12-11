import pandas as pd
import plotly.express as px


def _format_value(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _figure_html(fig):
    return fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={"displayModeBar": True, "responsive": True}
    )


def build_visualization(df, selected_col=""):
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
                     "Q3 (75%)", "Moyenne", "Maximum"]
    stats = []
    if numeric_columns:
        for col in numeric_columns:
            series = df[col].dropna()
            if series.empty:
                values = ["—"] * 6
            else:
                values = [
                    _format_value(series.min()),
                    _format_value(series.quantile(0.25)),
                    _format_value(series.median()),
                    _format_value(series.quantile(0.75)),
                    _format_value(series.mean()),
                    _format_value(series.max())
                ]
            stats.append([str(col)] + values)

    # Valeurs manquantes
    missing_headers = ["Attribut", "Nombre de valeurs manquantes", "Pourcentage"]
    missing = []
    for col in df.columns:
        count = int(df[col].isna().sum())
        percentage = (count / len(df) * 100) if len(df) else 0
        missing.append([str(col), count, f"{percentage:.2f} %"])

    # Doublons
    duplicates_headers = ["Indicateur", "Valeur"]
    duplicates = [
        ["Nombre de lignes", int(len(df))],
        ["Nombre de doublons", int(df.duplicated().sum())]
    ]

    # Si une colonne est choisie, les graphiques sont filtrés sur cette colonne.
    plot_numeric = numeric_columns
    plot_categorical = categorical_columns
    if selected_col and selected_col in df.columns:
        if selected_col in numeric_columns:
            plot_numeric = [selected_col]
            plot_categorical = []
        elif selected_col in categorical_columns:
            plot_numeric = []
            plot_categorical = [selected_col]
        else:
            plot_numeric = []
            plot_categorical = []

    histograms = []
    for col in plot_numeric:
        fig = px.histogram(df, x=col, title=f"Histogramme — {col}",
                           color_discrete_sequence=["#d98ab5"])
        histograms.append({"title": f"Histogramme — {col}", "html": _figure_html(fig)})

    distributions = []
    for col in plot_categorical:
        counts = df[col].fillna("Valeur manquante").astype(str).value_counts().head(15)
        fig = px.bar(
            x=counts.index, y=counts.values,
            labels={"x": str(col), "y": "Effectif"},
            title=f"Distribution — {col}",
            color_discrete_sequence=["#e8bd55"]
        )
        distributions.append({"title": f"Distribution — {col}", "html": _figure_html(fig)})

    correlation_html = None
    if len(numeric_columns) >= 2 and (not selected_col or selected_col in numeric_columns):
        corr = df[numeric_columns].corr(numeric_only=True)
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            title="Matrice de corrélation",
            color_continuous_scale="RdPu"
        )
        correlation_html = _figure_html(fig)

    boxplots = []
    for col in plot_numeric:
        fig = px.box(df, y=col, title=f"Box Plot — {col}",
                     color_discrete_sequence=["#a987c5"])
        boxplots.append({"title": f"Box Plot — {col}", "html": _figure_html(fig)})

    return {
        "columns": columns,
        "selected_col": selected_col,
        "row_count": len(df),
        "column_count": len(df.columns),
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
        "histograms": histograms,
        "distributions": distributions,
        "correlation_html": correlation_html,
        "boxplots": boxplots
    }
