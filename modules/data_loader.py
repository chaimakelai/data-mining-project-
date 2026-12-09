"""Chargement, validation, persistance et visualisation exploratoire des datasets.

Formats supportés :
- CSV (.csv)
- Excel à une seule feuille (.xlsx, .xls)
- ARFF (.arff)
"""

from __future__ import annotations

import base64
import csv
import io
import json
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.io import arff

BASE_DIR = Path(__file__).resolve().parent.parent
SESSIONS_DIR = BASE_DIR / "uploads" / "sessions"
MODELS_DIR = BASE_DIR / "uploads" / "models"


def ensure_storage_dirs() -> None:
    """Crée les dossiers de travail nécessaires sous uploads/."""
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def fig_to_base64(fig: plt.Figure) -> str:
    """Convertit une figure Matplotlib en image PNG base64 et ferme la figure."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def get_session_dir(session_id: str) -> Path:
    """Retourne le répertoire de persistance pour l'identifiant de session."""
    ensure_storage_dirs()
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", session_id) or str(uuid.uuid4())
    folder = SESSIONS_DIR / safe_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_session_state(session_id: str, state: dict[str, Any]) -> None:
    """Sauvegarde l'état complet (dataset brut, courant, historique, cible) sur disque."""
    folder = get_session_dir(session_id)
    joblib.dump(state, folder / "state.joblib")


def load_session_state(session_id: str) -> dict[str, Any] | None:
    """Charge l'état de session s'il existe."""
    if not session_id:
        return None
    path = get_session_dir(session_id) / "state.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def _decode_bytes(raw: bytes) -> str:
    """Décode des octets texte en testant UTF-8, UTF-8 BOM puis Latin-1."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _load_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Lit un fichier CSV en détectant le séparateur et les éventuelles décimales européennes."""
    text = _decode_bytes(raw)
    sample = "\n".join(text.splitlines()[:20])
    sep = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        sep = dialect.delimiter
    except csv.Error:
        if sample.count(";") > sample.count(","):
            sep = ";"
        elif sample.count("\t") > sample.count(","):
            sep = "\t"

    df = pd.read_csv(io.StringIO(text), sep=sep, na_values=["?", "NA", "N/A", "null", ""])
    # Si le séparateur est ';' et des nombres utilisent ',' comme séparateur décimal
    if sep == ";":
        for col in df.select_dtypes(include=["object", "string"]).columns:
            series = df[col].dropna().astype(str).str.strip()
            if not series.empty and series.str.match(r"^-?\d+,\d+$").mean() > 0.8:
                df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    return df


def _read_single_sheet_xlsx_fallback(raw: bytes) -> pd.DataFrame:
    """Lecteur XML minimal pour fichiers .xlsx à une seule feuille si openpyxl est absent."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        workbook_xml = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = workbook_xml.findall(".//main:sheets/main:sheet", ns)
        if len(sheets) != 1:
            raise ValueError(
                f"Ce fichier Excel contient {len(sheets)} feuilles. "
                "Seuls les fichiers Excel avec une seule feuille sont acceptés."
            )

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst.findall("main:si", ns):
                parts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(parts))

        sheet_files = sorted(
            name for name in zf.namelist() if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        if not sheet_files:
            raise ValueError("Aucune feuille exploitable trouvée dans le fichier Excel.")

        sheet_xml = ET.fromstring(zf.read(sheet_files[0]))
        rows_dict: dict[int, dict[int, Any]] = {}
        max_col = 0
        for row_el in sheet_xml.findall(".//main:sheetData/main:row", ns):
            r_idx = int(row_el.attrib.get("r", len(rows_dict) + 1))
            row_map: dict[int, Any] = {}
            for cell in row_el.findall("main:c", ns):
                ref = cell.attrib.get("r", "")
                col_letters = "".join(ch for ch in ref if ch.isalpha())
                c_idx = 0
                for ch in col_letters:
                    c_idx = c_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                c_idx = max(0, c_idx - 1) if c_idx else len(row_map)
                max_col = max(max_col, c_idx + 1)

                cell_type = cell.attrib.get("t")
                val_el = cell.find("main:v", ns)
                inline_el = cell.find("main:is/main:t", ns)
                if cell_type == "s" and val_el is not None and val_el.text is not None:
                    val = shared_strings[int(val_el.text)]
                elif cell_type == "inlineStr" and inline_el is not None:
                    val = inline_el.text or ""
                elif cell_type == "b" and val_el is not None:
                    val = bool(int(val_el.text or "0"))
                elif val_el is not None and val_el.text is not None:
                    txt = val_el.text
                    try:
                        num = float(txt)
                        val = int(num) if num.is_integer() and "." not in txt else num
                    except ValueError:
                        val = txt
                else:
                    val = np.nan
                row_map[c_idx] = val
            rows_dict[r_idx] = row_map

        if not rows_dict:
            return pd.DataFrame()
        ordered_rows = [
            [rows_dict[r].get(c, np.nan) for c in range(max_col)]
            for r in sorted(rows_dict)
        ]
        headers = [str(h) if pd.notna(h) else f"col_{i}" for i, h in enumerate(ordered_rows[0])]
        return pd.DataFrame(ordered_rows[1:], columns=headers)


def _load_excel_bytes(raw: bytes, filename: str) -> pd.DataFrame:
    """Lit un fichier Excel en imposant exactement une seule feuille."""
    try:
        excel = pd.ExcelFile(io.BytesIO(raw))
        sheet_names = excel.sheet_names
        if len(sheet_names) != 1:
            raise ValueError(
                f"Ce fichier Excel contient {len(sheet_names)} feuilles ({', '.join(sheet_names)}). "
                "Le projet exige un fichier Excel ne contenant qu'une seule feuille."
            )
        return excel.parse(sheet_names[0], na_values=["?", "NA", "N/A", "null", ""])
    except ImportError:
        if filename.lower().endswith(".xlsx"):
            return _read_single_sheet_xlsx_fallback(raw)
        raise ValueError(
            "Le module 'openpyxl' ou 'xlrd' est requis pour lire ce fichier Excel."
        )


def _parse_arff_fallback(text: str) -> pd.DataFrame:
    """Parseur ARFF robuste gérant les attributs string, nominaux, numériques et '?'."""
    attributes: list[tuple[str, str]] = []
    data_rows: list[list[Any]] = []
    in_data = False

    attr_pattern = re.compile(r"^@attribute\s+(?:'([^']+)'|\"([^\"]+)\"|(\S+))\s+(.+)$", re.IGNORECASE)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if not in_data:
            lower = line.lower()
            if lower.startswith("@data"):
                in_data = True
                continue
            match = attr_pattern.match(line)
            if match:
                name = match.group(1) or match.group(2) or match.group(3)
                attr_type = match.group(4).strip()
                attributes.append((name, attr_type))
        else:
            if line.startswith("{") and line.endswith("}"):
                row = ["?" for _ in attributes]
                inner = line[1:-1].strip()
                if inner:
                    for item in next(csv.reader([inner])):
                        idx_str, val_str = item.strip().split(None, 1)
                        row[int(idx_str)] = val_str.strip().strip("'\"")
            else:
                parsed = next(csv.reader([line], quotechar="'" if "'" in line and '"' not in line else '"'))
                row = [cell.strip().strip("'\"") for cell in parsed]
            if len(row) == len(attributes):
                data_rows.append(row)

    if not attributes:
        raise ValueError("Aucun attribut @attribute valide trouvé dans le fichier ARFF.")

    col_names = [name for name, _ in attributes]
    df = pd.DataFrame(data_rows, columns=col_names)
    df.replace("?", np.nan, inplace=True)
    for name, attr_type in attributes:
        t_low = attr_type.lower()
        if any(k in t_low for k in ("numeric", "real", "integer")):
            df[name] = pd.to_numeric(df[name], errors="coerce")
    return df


def _load_arff_bytes(raw: bytes) -> pd.DataFrame:
    """Lit un fichier ARFF via scipy.io.arff puis un parseur de repli si nécessaire."""
    text = _decode_bytes(raw)
    try:
        data, _meta = arff.loadarff(io.StringIO(text))
        df = pd.DataFrame(data)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(
                    lambda v: v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else v
                )
                df[col] = df[col].replace({"?": np.nan, "b'?'": np.nan, "": np.nan})
        return df
    except Exception:
        return _parse_arff_fallback(text)


def load_dataset_from_upload(file_storage) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Charge un fichier uploadé (.csv, .xlsx, .xls, .arff) et retourne (df, metadata)."""
    if not file_storage or not file_storage.filename:
        raise ValueError("Veuillez sélectionner un fichier à importer.")

    filename = file_storage.filename
    ext = Path(filename).suffix.lower()
    raw = file_storage.read()
    if not raw:
        raise ValueError("Le fichier importé est vide.")

    if ext == ".csv":
        df = _load_csv_bytes(raw)
        fmt = "CSV"
    elif ext in (".xlsx", ".xls"):
        df = _load_excel_bytes(raw, filename)
        fmt = "Excel (1 feuille)"
    elif ext == ".arff":
        df = _load_arff_bytes(raw)
        fmt = "ARFF"
    else:
        raise ValueError("Format non supporté. Utilisez un fichier .csv, .xlsx/.xls (1 feuille) ou .arff.")

    if df.empty or len(df.columns) < 2:
        raise ValueError("Le dataset doit contenir au moins une ligne et deux colonnes.")

    # Nettoyage léger des noms de colonnes
    df.columns = [str(c).strip() for c in df.columns]
    meta = {
        "filename": filename,
        "format": fmt,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
    }
    return df, meta


def split_column_types(df: pd.DataFrame, binary_encoded_cols: set[str] | None = None) -> tuple[list[str], list[str], list[str]]:
    """Sépare colonnes numériques continues, colonnes binaires encodées (0/1) et catégorielles.

    Les attributs catégoriels encodés en 0/1 ne doivent pas être traités comme
    des variables quantitatives continues (IQR = 1 => faux outliers).
    """
    binary_encoded_cols = binary_encoded_cols or set()
    cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    all_num = df.select_dtypes(include=[np.number]).columns.tolist()

    binary_cols: list[str] = []
    num_cols: list[str] = []
    for col in all_num:
        unique_vals = set(df[col].dropna().unique().tolist())
        if col in binary_encoded_cols or (unique_vals and unique_vals.issubset({0, 1, 0.0, 1.0}) and len(unique_vals) <= 2):
            binary_cols.append(col)
        else:
            num_cols.append(col)
    return num_cols, binary_cols, cat_cols


def get_dataset_summary(df: pd.DataFrame, binary_encoded_cols: set[str] | None = None) -> dict[str, Any]:
    """Construit le résumé statistique et structurel complet pour l'affichage IHM."""
    num_cols, binary_cols, cat_cols = split_column_types(df, binary_encoded_cols)
    all_num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Info par colonne (équivalent df.info() + df.dtypes + df.isna().sum())
    columns_info = []
    total_rows = len(df)
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        non_null = total_rows - null_count
        null_pct = round((null_count / total_rows) * 100, 2) if total_rows else 0.0
        role = (
            "Binaire (0/1)"
            if col in binary_cols
            else ("Numérique" if col in num_cols else "Catégorielle")
        )
        columns_info.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "role": role,
            "non_null": non_null,
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": int(df[col].nunique(dropna=True)),
        })

    # 5 valeurs statistiques (min, Q1, médiane, Q3, max) + moyenne et écart-type
    five_values = []
    for col in all_num_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        five_values.append({
            "column": col,
            "is_binary": col in binary_cols,
            "count": int(s.count()),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
            "min": round(float(s.min()), 4),
            "q1": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "q3": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
        })

    # Détails des colonnes catégorielles (valeurs uniques + fréquences)
    categorical_details = []
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False).head(8)
        categorical_details.append({
            "column": col,
            "unique_count": int(df[col].nunique(dropna=True)),
            "top_values": [
                {"value": "NaN" if pd.isna(k) else str(k), "count": int(v)}
                for k, v in vc.items()
            ],
        })

    preview_df = df.head(15).copy()
    preview_rows = [
        {col: ("NaN" if pd.isna(val) else val) for col, val in row.items()}
        for row in preview_df.to_dict(orient="records")
    ]

    dup_mask = df.duplicated(keep=False)
    dup_df = df.loc[dup_mask].head(20).copy()
    duplicate_rows = [
        {col: ("NaN" if pd.isna(val) else val) for col, val in row.items()}
        for row in dup_df.to_dict(orient="records")
    ]

    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "total_missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "duplicate_rows": duplicate_rows,
        "numeric_cols": num_cols,
        "binary_cols": binary_cols,
        "all_numeric_cols": all_num_cols,
        "categorical_cols": cat_cols,
        "columns": df.columns.tolist(),
        "columns_info": columns_info,
        "five_values": five_values,
        "categorical_details": categorical_details,
        "preview_rows": preview_rows,
    }


def generate_overview_plots(df: pd.DataFrame, binary_encoded_cols: set[str] | None = None,
                            selected_cat_col: str | None = None) -> dict[str, str | None]:
    """Génère les graphiques exploratoires (histogrammes, boxplots, corrélation, distributions)."""
    sns.set_theme(style="whitegrid")
    num_cols, _binary_cols, cat_cols = split_column_types(df, binary_encoded_cols)
    all_num = df.select_dtypes(include=[np.number]).columns.tolist()
    selected_var = selected_cat_col if (selected_cat_col and selected_cat_col != "all" and selected_cat_col in df.columns) else None

    plots: dict[str, str | None] = {
        "histograms": None,
        "boxplots": None,
        "correlation": None,
        "categorical": None,
    }

    # 1. Histogrammes des attributs numériques
    if selected_var and selected_var in all_num:
        plot_num_cols = [selected_var]
    else:
        plot_num_cols = (num_cols or all_num)[:12]

    if plot_num_cols:
        n = len(plot_num_cols)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.3 * nrows))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, col in zip(axes_arr, plot_num_cols):
            sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#6e9956")
            ax.set_title(col, fontsize=10, fontweight="bold", color="#3c3445")
            ax.set_xlabel("")
        for ax in axes_arr[len(plot_num_cols):]:
            ax.axis("off")
        fig.suptitle("Distribution des attributs numériques (Histogrammes)", fontsize=12, fontweight="bold", color="#3c3445")
        fig.tight_layout()
        plots["histograms"] = fig_to_base64(fig)

    # 2. Box plots des attributs numériques (hors colonnes binaires 0/1)
    if plot_num_cols:
        n = len(plot_num_cols)
        ncols = min(4, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.9 * ncols, 3.4 * nrows))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, col in zip(axes_arr, plot_num_cols):
            sns.boxplot(y=df[col].dropna(), ax=ax, color="#9dc189")
            ax.set_title(col, fontsize=10, fontweight="bold", color="#3c3445")
        for ax in axes_arr[len(plot_num_cols):]:
            ax.axis("off")
        fig.suptitle("Box plots et détection visuelle des outliers", fontsize=12, fontweight="bold", color="#3c3445")
        fig.tight_layout()
        plots["boxplots"] = fig_to_base64(fig)

    # 3. Matrice de corrélation
    corr_cols = all_num[:18]
    if len(corr_cols) >= 2:
        corr = df[corr_cols].corr()
        size = max(6.0, min(12.0, 0.75 * len(corr_cols) + 2))
        fig, ax = plt.subplots(figsize=(size, size * 0.8))
        sns.heatmap(
            corr,
            annot=len(corr_cols) <= 14,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=ax,
            linewidths=0.4,
        )
        ax.set_title("Matrice de corrélation (attributs numériques)", fontsize=12, fontweight="bold", color="#3c3445")
        fig.tight_layout()
        plots["correlation"] = fig_to_base64(fig)

    # 4. Distribution d'un attribut (catégoriel par défaut, ou variable choisie)
    dist_cols = [selected_var] if selected_var else (cat_cols[:4] if cat_cols else [df.columns[-1]])
    dist_cols = [c for c in dist_cols if c in df.columns]
    if dist_cols:
        n = len(dist_cols)
        ncols = min(2, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 3.5 * nrows))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, col in zip(axes_arr, dist_cols):
            vc = df[col].astype(str).value_counts().head(12)
            sns.barplot(x=vc.index, y=vc.values, ax=ax, color="#6e9956")
            ax.set_title(f"Distribution de « {col} »", fontsize=10.5, fontweight="bold", color="#3c3445")
            ax.set_ylabel("Effectif")
            ax.tick_params(axis="x", rotation=25)
        for ax in axes_arr[len(dist_cols):]:
            ax.axis("off")
        fig.tight_layout()
        plots["categorical"] = fig_to_base64(fig)

    return plots
