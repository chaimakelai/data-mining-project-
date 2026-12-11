from datetime import datetime
import re
import pandas as pd


SUPPORTED_DTYPES = {
    "float": "Décimal (float)",
    "int": "Entier (int)",
    "string": "Texte (string)",
    "bool": "Booléen (bool)",
    "category": "Catégorie (category)",
    "datetime": "Date / Heure (datetime)",
}


NA_TEXT_TOKENS = {
    "", "na", "n/a", "nan", "none", "null", "nil",
    "?", "-", "--", "—", "inconnu", "inconnue", "unknown", "vide", "missing", "indisponible",
}
#ta3i 
def apply_manual_replacement(df, column, selected_values, target_value, normalize_case=True):
    """Applique un remplacement manuel puis une uniformisation style TP."""
    if column not in df.columns:
        raise ValueError(f"La colonne « {column} » n'existe pas.")
    cleaned_target = (target_value or "").strip()
    if not cleaned_target:
        raise ValueError("Écris la valeur cible souhaitée.")
    if not selected_values:
        raise ValueError("Sélectionne au moins une valeur.")

    new_df = df.copy()
    replace_map = {str(val): cleaned_target for val in selected_values}
    new_df[column] = new_df[column].replace(replace_map)

    if normalize_case:
        new_df[column] = (
            new_df[column]
            .astype(str)
            .str.lower()
            .str.strip()
            .replace({"nan": pd.NA, "<na>": pd.NA, "none": pd.NA})
        )

    return new_df

#hna takhlas 




def _unique_archive_name(existing_names, base_name):
    """Garantit un nom unique parmi existing_names (dict ou set)."""
    if base_name not in existing_names:
        return base_name
    index = 2
    while f"{base_name}_{index}" in existing_names:
        index += 1
    return f"{base_name}_{index}"


def save_to_archive(archives_dict, data, kind, source, custom_name=""):
    """Enregistre une copie d'une colonne ou de doublons dans les archives en mémoire."""
    """Enregistre une copie d'une colonne ou de doublons dans les archives en mémoire."""
    raw = (custom_name or "").strip().replace(" ", "_")
    base_name = raw if raw else (f"col_{source}" if kind == "colonne" else "doublons")
    archive_name = _unique_archive_name(archives_dict, base_name)

    copied = data.copy()
    archives_dict[archive_name] = {
        "name": archive_name,
        "kind": kind,
        "source": str(source),
        "data": copied,
        "rows": int(len(copied)),
        "cols": 1 if isinstance(copied, pd.Series) else int(copied.shape[1]),
        "created_at": datetime.now().strftime("%H:%M:%S"),
    }
    return archive_name


def drop_duplicate_rows(df, archives_dict=None, save_backup=False, backup_name=""):
    """Supprime les doublons du DataFrame actif avec sauvegarde facultative préalable."""
    dup_mask = df.duplicated(keep="first")
    removed_count = int(dup_mask.sum())
    if removed_count == 0:
        return df, 0, None

    archive_name = None
    if save_backup and archives_dict is not None:
        archive_name = save_to_archive(
            archives_dict,
            df.loc[dup_mask],
            kind="doublons",
            source="Lignes en double",
            custom_name=backup_name,
        )

    new_df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return new_df, removed_count, archive_name


def drop_column(df, column, archives_dict=None, save_backup=False, backup_name=""):
    """Supprime une colonne du DataFrame actif avec sauvegarde facultative préalable."""
    if column not in df.columns:
        raise ValueError(f"La colonne « {column} » n'existe pas dans le dataset.")
    if len(df.columns) <= 1:
        raise ValueError("Impossible de supprimer la dernière colonne du dataset.")

    archive_name = None
    if save_backup and archives_dict is not None:
        archive_name = save_to_archive(
            archives_dict,
            df[column],
            kind="colonne",
            source=column,
            custom_name=backup_name,
        )

    new_df = df.drop(columns=[column])
    return new_df, archive_name

#pour rendre tous les vide par des NA et les valeurs manquantes usuelles
def _prepare_text_for_parsing(series):
    """Nettoie les chaînes vides et marqueurs manquants usuels en NA avant conversion."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series
    text = series.astype("string").str.strip()
    lowered = text.str.lower()
    return text.mask(lowered.isin(NA_TEXT_TOKENS), pd.NA)



#covertir le type d'une colonne vers un type cible
def _to_numeric_series(series):
    """Convertit une série vers float64 simplement (style TP + sécurité)."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("float64"), 0, []
    if pd.api.types.is_numeric_dtype(series):
        converted = pd.to_numeric(series, errors="coerce").astype("float64")
        invalid_mask = series.notna() & converted.isna()
        samples = [str(v) for v in series[invalid_mask].head(3).tolist()]
        return converted, int(invalid_mask.sum()), samples

    prepared = _prepare_text_for_parsing(series)
    cleaned = (
        prepared.astype("string")
        .str.strip(" \t\r\n'\"")
        .str.replace("[\\s\u00a0\u202f]+", "", regex=True)
        .str.replace(",", ".", regex=False)
    )
    converted = pd.to_numeric(cleaned, errors="coerce").astype("float64")
    invalid_mask = prepared.notna() & converted.isna()
    samples = [str(v) for v in prepared[invalid_mask].head(3).tolist()]
    return converted, int(invalid_mask.sum()), samples


def _to_int_series(series):
    """Convertit une série vers int64/Int64 si possible, sinon signale les valeurs problématiques."""
    num_series, invalid_count, samples = _to_numeric_series(series)
    non_integer_mask = num_series.notna() & (num_series % 1 != 0)
    if non_integer_mask.any():
        extra_samples = [str(v) for v in series[non_integer_mask].head(3).tolist()]
        return num_series, int(non_integer_mask.sum()), extra_samples

    if invalid_count > 0 or num_series.isna().any():
        # Conserve les valeurs manquantes avec le type entier nullable Int64
        bad_mask = series.notna() & num_series.isna()
        bad_count = int(bad_mask.sum())
        bad_samples = [str(v) for v in series[bad_mask].head(3).tolist()]
        return num_series.astype("Int64"), bad_count, bad_samples

    return num_series.astype("int64"), 0, []


def _to_bool_series(series):
    """Convertit des valeurs simples vers booléen."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("bool"), 0, []

    cleaned = series.astype("string").str.lower().str.strip(" \t\r\n'\"")
    true_vals = {"true", "1", "yes", "y", "oui", "o", "vrai"}
    false_vals = {"false", "0", "no", "n", "non", "faux"}

    mapped = cleaned.map(lambda x: True if x in true_vals else (False if x in false_vals else pd.NA))
    invalid_mask = series.notna() & mapped.isna()
    samples = [str(v) for v in series[invalid_mask].head(3).tolist()]
    dtype_name = "boolean" if mapped.isna().any() else "bool"
    return mapped.astype(dtype_name), int(invalid_mask.sum()), samples


def change_column_dtype(df, column, target_dtype, date_format=None):
    """Change le type d'une colonne selon toutes les cibles usuelles."""
    if column not in df.columns:
        raise ValueError(f"La colonne « {column} » n'existe pas.")

    new_df = df.copy()
    series = new_df[column]
    dtype_key = (target_dtype or "").strip().lower()

    if dtype_key in {"float", "float64"}:
        converted, invalid_count, samples = _to_numeric_series(series)
    elif dtype_key in {"int", "int64"}:
        converted, invalid_count, samples = _to_int_series(series)
    elif dtype_key in {"str", "string", "object"}:
        converted = series.astype("string").str.strip()
        invalid_count, samples = 0, []
    elif dtype_key in {"bool", "boolean"}:
        converted, invalid_count, samples = _to_bool_series(series)
    elif dtype_key in {"datetime", "datetime64", "date"}:
        converted = pd.to_datetime(series, format=date_format or None, errors="coerce")
        invalid_mask = series.notna() & converted.isna()
        invalid_count = int(invalid_mask.sum())
        samples = [str(v) for v in series[invalid_mask].head(3).tolist()]
    elif dtype_key in {"category", "cat"}:
        converted = series.astype("string").str.strip().astype("category")
        invalid_count, samples = 0, []
    else:
        raise ValueError(f"Type cible non supporté : « {target_dtype} ».")

    new_df[column] = converted
    return new_df, {
        "column": column,
        "target_dtype": dtype_key,
        "new_dtype": str(new_df[column].dtype),
        "invalid_count": invalid_count,
        "invalid_samples": samples,
    }





def _norm_key(value):
    """Clé de regroupement insensible à la casse et aux espaces superflus."""
    return " ".join(str(value).strip().lower().split())


def analyze_unique_values(df, column):
    """Analyse les valeurs uniques et détecte les variantes de casse/espaces d'une colonne."""
    if column not in df.columns:
        return {"rows": [], "variant_groups": [], "total_unique": 0, "truncated": False}

    series = df[column].dropna()
    if series.empty:
        return {"rows": [], "variant_groups": [], "total_unique": 0, "truncated": False}

    value_counts = series.astype(str).value_counts()
    groups = {}
    for raw_val, count in value_counts.items():
        key = _norm_key(raw_val)
        groups.setdefault(key, []).append((raw_val, int(count)))

    variant_groups = [
        {"key": key, "variants": items}
        for key, items in groups.items()
        if len(items) > 1 or any(val != " ".join(val.strip().split()) for val, _ in items)
    ]

    # Place les groupes avec variantes en premier pour garantir leur visibilité.
    variant_keys = {g["key"] for g in variant_groups}
    ordered_items = []
    for raw_val, count in value_counts.items():
        key = _norm_key(raw_val)
        ordered_items.append({
            "value": raw_val,
            "count": int(count),
            "norm_key": key,
            "has_variants": key in variant_keys,
        })
    ordered_items.sort(key=lambda item: (not item["has_variants"], item["norm_key"], -item["count"]))

    max_items = 120
    truncated = len(ordered_items) > max_items
    return {
        "rows": ordered_items[:max_items],
        "variant_groups": variant_groups,
        "total_unique": len(ordered_items),
        "truncated": truncated,
    }


def detect_columns_with_variants(df):
    """Retourne les colonnes contenant des variantes de casse ou d'espaces."""
    flagged = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            continue
        series = df[col].dropna()
        if series.empty or series.nunique() > 500:
            continue
        raw_values = [str(v) for v in series.unique()]
        keys = {_norm_key(v) for v in raw_values}
        has_whitespace_diff = any(v != " ".join(v.strip().split()) for v in raw_values)
        if len(keys) < len(raw_values) or has_whitespace_diff:
            flagged.append(str(col))
    return flagged


def _apply_value_mapping(series, mapping):
    """Applique un mapping {ancienne_str: nouvelle_str} en préservant les NA et le type catégorie."""
    was_category = isinstance(series.dtype, pd.CategoricalDtype)
    updated = series.astype("object") if was_category else series.copy()

    non_na = updated.notna()
    mapped = updated[non_na].map(lambda v: mapping.get(str(v), v))
    updated = updated.astype("object")
    updated.loc[non_na] = mapped

    if was_category:
        return updated.astype("category")
    if isinstance(series.dtype, pd.StringDtype):
        return updated.astype("string")
    return updated


NORMALIZE_STRATEGIES = {
    "most_frequent": "Variante la plus fréquente",
    "lower": "Tout en minuscules (ex : furnished)",
    "capitalize": "Majuscule initiale (ex : Furnished)",
    "upper": "Tout en majuscules (ex : FURNISHED)",
}

def normalize_unique_variants(df, column, strategy="most_frequent"):
    """Regroupe automatiquement les variantes de casse/espaces d'une colonne."""
    if column not in df.columns:
        raise ValueError(f"La colonne « {column} » n'existe pas.")
    if strategy not in NORMALIZE_STRATEGIES:
        raise ValueError("Stratégie de normalisation inconnue.")

    series = df[column]
    non_na = series.dropna()
    if non_na.empty:
        return df, 0, 0

    counts = non_na.astype(str).value_counts()
    groups = {}
    for raw_val, count in counts.items():
        groups.setdefault(_norm_key(raw_val), []).append((raw_val, int(count)))

    mapping = {}
    merged_groups = 0
    for key, items in groups.items():
        most_freq_raw = " ".join(items[0][0].strip().split())
        if strategy == "most_frequent":
            target = most_freq_raw
        elif strategy == "lower":
            target = most_freq_raw.lower()
        elif strategy == "capitalize":
            target = most_freq_raw.capitalize()
        else:  # upper
            target = most_freq_raw.upper()

        group_changed = False
        for raw_val, _ in items:
            if raw_val != target:
                mapping[raw_val] = target
                group_changed = True
        if group_changed:
            merged_groups += 1

    if not mapping:
        return df, 0, 0

    changed_rows = int(non_na.astype(str).isin(mapping).sum())
    new_df = df.copy()
    new_df[column] = _apply_value_mapping(series, mapping)
    return new_df, changed_rows, merged_groups


def merge_unique_values(df, column, selected_values, target_value):
    """Regroupe manuellement les valeurs sélectionnées d'une colonne en une seule écriture."""
    if column not in df.columns:
        raise ValueError(f"La colonne « {column} » n'existe pas.")
    cleaned_target = (target_value or "").strip()
    if not cleaned_target:
        raise ValueError("Saisis une écriture cible non vide.")
    if not selected_values:
        raise ValueError("Sélectionne au moins une valeur à regrouper.")

    selected_set = {str(v) for v in selected_values}
    series = df[column]
    non_na = series.dropna()
    changed_rows = int(non_na.astype(str).isin(selected_set).sum())
    if changed_rows == 0:
        return df, 0

    mapping = {val: cleaned_target for val in selected_set}
    new_df = df.copy()
    new_df[column] = _apply_value_mapping(series, mapping)
    return new_df, changed_rows


def restore_archive(df, archives_dict, archive_name):
    """Restaure une colonne ou des doublons archivés dans le DataFrame actif."""
    entry = archives_dict.get(archive_name)
    if entry is None:
        raise ValueError(f"Archive « {archive_name} » introuvable.")

    new_df = df.copy()
    if entry["kind"] == "colonne":
        series = entry["data"].copy()
        if len(series) != len(new_df):
            raise ValueError(
                f"Impossible de restaurer « {entry['source']} » : "
                f"l'archive contient {len(series)} lignes contre {len(new_df)} actuellement."
            )
        col_name = entry["source"]
        if col_name in new_df.columns:
            col_name = _unique_archive_name(set(new_df.columns), f"{col_name}_restaure")
        series.index = new_df.index
        new_df[col_name] = series
        return new_df, f"Colonne « {col_name} » restaurée dans le dataset."

    dup_df = entry["data"].copy()
    if list(dup_df.columns) != list(new_df.columns):
        if set(dup_df.columns) >= set(new_df.columns):
            dup_df = dup_df[new_df.columns]
        else:
            raise ValueError(
                "Impossible de restaurer ces doublons : les colonnes du dataset actif ont changé."
            )
    new_df = pd.concat([new_df, dup_df], ignore_index=True)
    return new_df, f"{len(dup_df)} ligne(s) restaurée(s) dans le dataset."


def delete_archive(archives_dict, archive_name):
    """Supprime une archive de la mémoire."""
    if archive_name not in archives_dict:
        raise ValueError(f"Archive « {archive_name} » introuvable.")
    del archives_dict[archive_name]
