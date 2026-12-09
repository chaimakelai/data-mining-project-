"""Module de prétraitement séquentiel des données.

Regroupe toutes les opérations interactives demandées :
- Suppression des doublons
- Suppression ou conversion de type de colonnes
- Imputation / suppression des valeurs manquantes (médiane, moyenne, mode, suppression)
- Encodage des variables catégorielles (One-Hot, Label Encoding, Ordinal Encoding)
- Détection et traitement des outliers par la méthode IQR (plafonnement / suppression)
- Normalisation des données numériques (StandardScaler Z-score, MinMaxScaler [0, 1])
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OrdinalEncoder, StandardScaler

from modules.data_loader import split_column_types


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Supprime les lignes dupliquées et retourne le nouveau DataFrame + résumé."""
    before = len(df)
    dup_count = int(df.duplicated().sum())
    if dup_count == 0:
        return df, "Aucun doublon détecté dans le dataset."
    cleaned = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(cleaned)
    return cleaned, f"Suppression de {removed} ligne(s) dupliquée(s) ({before} → {len(cleaned)} lignes)."


def drop_columns(df: pd.DataFrame, columns: list[str], binary_cols: set[str]) -> tuple[pd.DataFrame, str]:
    """Supprime les colonnes sélectionnées (ex: identifiants ou attributs redondants)."""
    valid = [c for c in columns if c in df.columns]
    if not valid:
        raise ValueError("Sélectionnez au moins une colonne valide à supprimer.")
    if len(df.columns) - len(valid) < 2:
        raise ValueError("Conservez au moins deux colonnes (variables d'entrée + cible).")
    updated = df.drop(columns=valid)
    for col in valid:
        binary_cols.discard(col)
    return updated, f"Colonne(s) supprimée(s) : {', '.join(valid)}."


def convert_column_type(df: pd.DataFrame, column: str, target_type: str,
                        binary_cols: set[str]) -> tuple[pd.DataFrame, str]:
    """Corrige le type d'un attribut (numérique ou catégoriel/texte)."""
    if column not in df.columns:
        raise ValueError("Colonne introuvable.")
    updated = df.copy()
    if target_type == "numeric":
        updated[column] = pd.to_numeric(updated[column], errors="coerce")
        binary_cols.discard(column)
        return updated, f"Type de « {column} » converti en numérique ({updated[column].dtype})."
    if target_type == "categorical":
        updated[column] = updated[column].where(updated[column].isna(), updated[column].astype(str))
        binary_cols.discard(column)
        return updated, f"Type de « {column} » converti en catégoriel (object)."
    raise ValueError("Type cible non reconnu (choisissez 'numeric' ou 'categorical').")


def impute_missing_values(df: pd.DataFrame, columns: list[str], strategy: str) -> tuple[pd.DataFrame, str]:
    """Traite les valeurs manquantes sur les colonnes choisies selon la stratégie retenue."""
    valid = [c for c in columns if c in df.columns]
    if not valid:
        raise ValueError("Sélectionnez au moins une colonne à traiter.")

    updated = df.copy()
    missing_before = int(updated[valid].isna().sum().sum())
    if missing_before == 0:
        return updated, "Aucune valeur manquante dans les colonnes sélectionnées."

    if strategy == "drop_rows":
        before_rows = len(updated)
        updated = updated.dropna(subset=valid).reset_index(drop=True)
        removed = before_rows - len(updated)
        return updated, f"Suppression de {removed} ligne(s) contenant des valeurs manquantes dans {', '.join(valid)}."

    treated_cols = []
    for col in valid:
        if updated[col].isna().sum() == 0:
            continue
        is_num = pd.api.types.is_numeric_dtype(updated[col])
        if strategy == "median":
            if not is_num:
                raise ValueError(f"La médiane ne s'applique qu'aux colonnes numériques (« {col} » est catégorielle).")
            fill_val = updated[col].median()
        elif strategy == "mean":
            if not is_num:
                raise ValueError(f"La moyenne ne s'applique qu'aux colonnes numériques (« {col} » est catégorielle).")
            fill_val = updated[col].mean()
        elif strategy == "mode":
            modes = updated[col].mode(dropna=True)
            if modes.empty:
                raise ValueError(f"Impossible de calculer le mode pour « {col} » (colonne entièrement vide).")
            fill_val = modes.iloc[0]
        else:
            raise ValueError("Stratégie d'imputation non reconnue.")

        updated[col] = updated[col].fillna(fill_val)
        treated_cols.append(col)

    missing_after = int(updated[valid].isna().sum().sum())
    labels = {"median": "médiane", "mean": "moyenne", "mode": "mode"}
    return updated, (
        f"Imputation par {labels[strategy]} appliquée sur {', '.join(treated_cols)} "
        f"({missing_before} → {missing_after} valeur(s) manquante(s))."
    )


def encode_categorical_columns(
    df: pd.DataFrame,
    columns: list[str],
    method: str,
    binary_cols: set[str],
    drop_first: bool = True,
    ordinal_order: list[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """Encode les variables catégorielles : One-Hot, Label Encoding ou Ordinal Encoding."""
    valid = [c for c in columns if c in df.columns]
    if not valid:
        raise ValueError("Sélectionnez au moins une colonne catégorielle à encoder.")

    updated = df.copy()
    for col in valid:
        if updated[col].isna().any():
            raise ValueError(
                f"La colonne « {col} » contient encore des valeurs manquantes. "
                "Traitez d'abord les valeurs manquantes avant l'encodage."
            )

    if method == "onehot":
        before_cols = set(updated.columns)
        updated = pd.get_dummies(updated, columns=valid, drop_first=drop_first, dtype=int)
        new_cols = set(updated.columns) - before_cols
        binary_cols.update(new_cols)
        return updated, (
            f"Encodage One-Hot (drop_first={drop_first}) appliqué sur {', '.join(valid)} "
            f"→ {len(new_cols)} colonne(s) binaire(s) créée(s)."
        )

    if method == "label":
        mappings = []
        for col in valid:
            encoder = LabelEncoder()
            updated[col] = encoder.fit_transform(updated[col].astype(str))
            binary_cols.discard(col)
            sample_map = ", ".join(f"{cls}→{i}" for i, cls in enumerate(encoder.classes_[:6]))
            mappings.append(f"{col} ({sample_map})")
        return updated, f"Label Encoding appliqué : {'; '.join(mappings)}."

    if method == "ordinal":
        if len(valid) != 1:
            raise ValueError("L'encodage Ordinal s'applique colonne par colonne avec un ordre explicite.")
        col = valid[0]
        if not ordinal_order:
            categories = sorted(updated[col].astype(str).unique().tolist())
        else:
            present = set(updated[col].astype(str).unique().tolist())
            missing_cats = present - set(ordinal_order)
            if missing_cats:
                raise ValueError(
                    f"L'ordre saisi ne contient pas toutes les catégories de « {col} » : "
                    f"manquantes = {', '.join(sorted(missing_cats))}."
                )
            categories = ordinal_order
        encoder = OrdinalEncoder(categories=[categories])
        updated[col] = encoder.fit_transform(updated[[col]].astype(str)).astype(int).ravel()
        binary_cols.discard(col)
        return updated, f"Encodage Ordinal appliqué sur « {col} » (ordre : {' < '.join(categories)})."

    raise ValueError("Méthode d'encodage non reconnue (utilisez onehot, label ou ordinal).")


def detect_outliers_iqr(df: pd.DataFrame, binary_cols: set[str] | None = None) -> list[dict[str, Any]]:
    """Détecte les valeurs aberrantes (Outliers) via la méthode IQR sur les attributs numériques continus."""
    num_cols, _b, _c = split_column_types(df, binary_cols)
    report = []
    for col in num_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((s < lower) | (s > upper)).sum())
        pct = round((outliers / len(s)) * 100, 2) if len(s) else 0.0
        report.append({
            "column": col,
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outliers_count": outliers,
            "outliers_pct": pct,
        })
    return report


def treat_outliers_iqr(df: pd.DataFrame, columns: list[str], method: str,
                       binary_cols: set[str] | None = None) -> tuple[pd.DataFrame, str]:
    """Traite les outliers détectés par IQR : plafonnement (capping) ou suppression."""
    num_cols, _, _ = split_column_types(df, binary_cols)
    valid = [c for c in columns if c in num_cols]
    if not valid:
        raise ValueError(
            "Sélectionnez au moins un attribut numérique continu (les colonnes binaires 0/1 sont exclues)."
        )

    updated = df.copy()
    if method == "capping":
        capped_total = 0
        for col in valid:
            s = updated[col].dropna()
            if s.empty:
                continue
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            capped_total += int(((updated[col] < lower) | (updated[col] > upper)).sum())
            updated[col] = updated[col].clip(lower=lower, upper=upper)
        return updated, (
            f"Plafonnement IQR (Capping) appliqué sur {', '.join(valid)} "
            f"({capped_total} valeur(s) bornée(s))."
        )

    if method == "remove":
        before = len(updated)
        mask = pd.Series(True, index=updated.index)
        for col in valid:
            s = updated[col].dropna()
            if s.empty:
                continue
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask &= updated[col].isna() | ((updated[col] >= lower) & (updated[col] <= upper))
        updated = updated.loc[mask].reset_index(drop=True)
        removed = before - len(updated)
        return updated, f"Suppression IQR : {removed} ligne(s) aberrante(s) retirée(s) ({before} → {len(updated)})."

    raise ValueError("Méthode de traitement des outliers non reconnue ('capping' ou 'remove').")


def normalize_columns(
    df: pd.DataFrame,
    columns: list[str],
    method: str,
    replace: bool = True,
) -> tuple[pd.DataFrame, str, list[dict[str, Any]]]:
    """Applique StandardScaler (Z-score) ou MinMaxScaler [0, 1] et compare avant/après."""
    valid = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not valid:
        raise ValueError("Sélectionnez au moins une colonne numérique à normaliser.")

    updated = df.copy()
    for col in valid:
        if updated[col].isna().any():
            raise ValueError(
                f"La colonne « {col} » contient des valeurs manquantes. Imputez-les avant la normalisation."
            )

    scaler = StandardScaler() if method == "standard" else MinMaxScaler() if method == "minmax" else None
    if scaler is None:
        raise ValueError("Méthode de normalisation non reconnue ('standard' ou 'minmax').")

    comparison = []
    suffix = "_z" if method == "standard" else "_mm"
    for col in valid:
        before_s = updated[col]
        transformed = scaler.fit_transform(updated[[col]]).ravel()
        target_col = col if replace else f"{col}{suffix}"
        updated[target_col] = transformed
        after_s = updated[target_col]
        comparison.append({
            "column": col,
            "output_column": target_col,
            "before_min": round(float(before_s.min()), 4),
            "before_max": round(float(before_s.max()), 4),
            "before_mean": round(float(before_s.mean()), 4),
            "before_std": round(float(before_s.std(ddof=1)), 4) if len(before_s) > 1 else 0.0,
            "after_min": round(float(after_s.min()), 4),
            "after_max": round(float(after_s.max()), 4),
            "after_mean": round(float(after_s.mean()), 4),
            "after_std": round(float(after_s.std(ddof=1)), 4) if len(after_s) > 1 else 0.0,
        })

    label = "StandardScaler (Z-score)" if method == "standard" else "MinMaxScaler [0, 1]"
    mode_txt = "en place" if replace else f"dans de nouvelles colonnes (*{suffix})"
    return updated, f"Normalisation {label} appliquée {mode_txt} sur {', '.join(valid)}.", comparison
