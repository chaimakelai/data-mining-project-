import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_model(model_path):
    """Charge un estimateur ou le paquet sauvegardé par les modules d'entraînement."""
    return joblib.load(model_path)


def _estimator(model):
    if isinstance(model, dict) and "model" in model:
        return model["model"]
    return model


def get_model_features(model):
    """Retourne les colonnes attendues, dans l'ordre appris par le modèle."""
    estimator = _estimator(model)
    feature_names = getattr(estimator, "feature_names_in_", None)
    if feature_names is not None:
        return list(feature_names)
    if isinstance(model, dict):
        return list(model.get("used_cols") or [])
    return []


def _format_bound(value):
    return f"{value:g}"


def build_feature_specs(X_train, features, preprocessing_state=None, column_lookup=None):
    """Construit les métadonnées de saisie et de validation alignées sur le Prétraitement."""
    if column_lookup is None:
        column_lookup = {str(col): col for col in X_train.columns}

    summaries = (preprocessing_state or {}).get("summaries", {})
    feature_encoding = summaries.get("feature_encoding", {})
    scalers = (preprocessing_state or {}).get("scalers") or []

    one_hot_cols = set()
    label_encoded_cols = {}
    for orig_col, info in feature_encoding.items():
        method = (info or {}).get("methode")
        if method == "onehot":
            one_hot_cols.update(str(c) for c in info.get("colonnes", []))
        elif method == "label":
            label_encoded_cols[str(orig_col)] = dict(info.get("mapping", {}))

    scaled_cols = {}
    scaling_summary = summaries.get("scaling", {})
    if isinstance(scaling_summary, dict):
        summary_method = scaling_summary.get("methode", "")
        for col_name in scaling_summary.get("colonnes", []):
            scaled_cols[str(col_name)] = summary_method
    for entry in scalers:
        method = entry.get("method", "")
        for col_name in entry.get("columns", []):
            scaled_cols[str(col_name)] = method

    specs = []
    for feature in features:
        label = str(feature)
        column = column_lookup[label]
        series = X_train[column]
        is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

        unique_vals = set(pd.Series(series).dropna().unique().tolist())
        is_binary_domain = is_num and len(unique_vals) > 0 and unique_vals.issubset({0, 1, 0.0, 1.0})

        if label in one_hot_cols or (is_binary_domain and label not in scaled_cols and label not in label_encoded_cols):
            specs.append(
                {
                    "label": label,
                    "column": column,
                    "numeric": True,
                    "kind": "binary",
                    "input_type": "number",
                    "step": "1",
                    "min": 0,
                    "max": 1,
                    "hint": "0 ou 1",
                }
            )
        elif label in label_encoded_cols:
            mapping = label_encoded_cols[label]
            preview_items = list(mapping.items())[:5]
            hint_parts = [f"{k} ({v})" for k, v in preview_items]
            if len(mapping) > 5:
                hint_parts.append("...")
            specs.append(
                {
                    "label": label,
                    "column": column,
                    "numeric": False,
                    "kind": "label",
                    "mapping": mapping,
                    "input_type": "text",
                    "step": None,
                    "min": None,
                    "max": None,
                    "hint": ", ".join(hint_parts),
                }
            )
        else:
            numeric_series = pd.to_numeric(series, errors="coerce").dropna()
            min_val = float(numeric_series.min()) if not numeric_series.empty else None
            max_val = float(numeric_series.max()) if not numeric_series.empty else None
            if label in scaled_cols:
                scale_method = scaled_cols[label]
                hint = (
                    f"Échelle normalisée ({scale_method}) : {_format_bound(min_val)} à {_format_bound(max_val)}"
                    if min_val is not None and max_val is not None
                    else f"Échelle normalisée ({scale_method})"
                )
            else:
                hint = (
                    f"Plage : {_format_bound(min_val)} à {_format_bound(max_val)}"
                    if min_val is not None and max_val is not None
                    else ""
                )
            specs.append(
                {
                    "label": label,
                    "column": column,
                    "numeric": True,
                    "kind": "numeric",
                    "input_type": "number",
                    "step": "any",
                    "min": min_val,
                    "max": max_val,
                    "hint": hint,
                }
            )

    return specs


def validate_and_prepare_sample(raw_values_by_col, feature_specs):
    """Valide chaque saisie selon les règles du Prétraitement et retourne un DataFrame prêt."""
    prepared = {}
    for spec in feature_specs:
        col = spec["column"]
        label = spec["label"]
        kind = spec.get("kind", "numeric")
        raw_val = raw_values_by_col.get(col, raw_values_by_col.get(label))

        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            raise ValueError(f"Saisis une valeur pour l'attribut « {label} ».")

        if kind == "binary":
            if isinstance(raw_val, bool):
                raise ValueError(
                    f"La valeur de « {label} » doit être 0 ou 1 (colonne binaire / one-hot)."
                )
            try:
                num = float(str(raw_val).strip())
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"La valeur de « {label} » doit être 0 ou 1 (colonne binaire / one-hot)."
                ) from exc
            if not math.isfinite(num) or num not in (0.0, 1.0):
                raise ValueError(
                    f"La valeur de « {label} » doit être 0 ou 1 (colonne binaire / one-hot)."
                )
            prepared[col] = int(num)

        elif kind == "label":
            mapping = spec.get("mapping", {})
            text_val = str(raw_val).strip()
            if text_val in mapping:
                prepared[col] = mapping[text_val]
            else:
                allowed_codes = set(mapping.values())
                parsed_code = None
                try:
                    num = float(text_val)
                    if math.isfinite(num) and num.is_integer() and int(num) in allowed_codes:
                        parsed_code = int(num)
                except (ValueError, TypeError):
                    parsed_code = None
                if parsed_code is None:
                    allowed_str = ", ".join(f"{k} ({v})" for k, v in mapping.items())
                    raise ValueError(
                        f"Valeur invalide pour « {label} ». Valeurs attendues : {allowed_str}."
                    )
                prepared[col] = parsed_code

        else:
            if isinstance(raw_val, bool):
                raise ValueError(f"La valeur de « {label} » doit être numérique.")
            try:
                num = float(str(raw_val).strip())
            except (ValueError, TypeError) as exc:
                raise ValueError(f"La valeur de « {label} » doit être numérique.") from exc
            if not math.isfinite(num):
                raise ValueError(f"La valeur de « {label} » doit être un nombre fini.")

            min_val = spec.get("min")
            max_val = spec.get("max")
            if min_val is not None and max_val is not None:
                tol = 1e-9
                if num < min_val - tol or num > max_val + tol:
                    raise ValueError(
                        f"La valeur de « {label} » ({_format_bound(num)}) est hors plage : "
                        f"elle doit être comprise entre {_format_bound(min_val)} et "
                        f"{_format_bound(max_val)} (bornes issues du prétraitement)."
                    )
            prepared[col] = num

    return pd.DataFrame([prepared])


def predict_with_model(model_path, sample, feature_specs=None, preprocessing_scalers=None):
    """Valide, applique les transformations du Prétraitement et prédit une classe."""
    model = (
        load_model(model_path)
        if isinstance(model_path, (str, Path))
        else model_path
    )
    estimator = _estimator(model)

    if isinstance(sample, pd.DataFrame):
        sample_frame = sample.copy()
    elif isinstance(sample, pd.Series):
        sample_frame = sample.to_frame().T
    elif isinstance(sample, dict):
        if feature_specs is not None:
            sample_frame = validate_and_prepare_sample(sample, feature_specs)
        else:
            sample_frame = pd.DataFrame([sample])
    else:
        sample_frame = pd.DataFrame(sample)

    if len(sample_frame) != 1:
        raise ValueError("La prédiction attend exactement une observation.")

    features = get_model_features(model)
    if features:
        columns_by_name = {str(column): column for column in sample_frame.columns}
        missing = [name for name in features if str(name) not in columns_by_name]
        if missing:
            raise ValueError(
                "Colonnes absentes après prétraitement : "
                + ", ".join(map(str, missing))
            )
        aligned = sample_frame.loc[
            :, [columns_by_name[str(name)] for name in features]
        ].copy()
        aligned.columns = features
    else:
        aligned = sample_frame.copy()

    for col in aligned.columns:
        try:
            aligned[col] = pd.to_numeric(aligned[col], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"La valeur de « {col} » doit être numérique après encodage."
            ) from exc
        if not np.isfinite(aligned[col].to_numpy(dtype="float64")).all():
            raise ValueError(f"La valeur de « {col} » doit être un nombre fini.")

    model_scaler = model.get("scaler") if isinstance(model, dict) else None
    if model_scaler is not None:
        aligned = model_scaler.transform(aligned)
    elif preprocessing_scalers:
        for entry in preprocessing_scalers:
            scaler = entry.get("scaler")
            cols = [c for c in entry.get("columns", []) if c in aligned.columns]
            if scaler is not None and cols:
                aligned[cols] = scaler.transform(aligned[cols])

    n_categories = getattr(estimator, "n_categories_", None)
    if n_categories is not None:
        arr = aligned.to_numpy(dtype="float64") if isinstance(aligned, pd.DataFrame) else np.asarray(aligned, dtype="float64")
        col_names = list(aligned.columns) if isinstance(aligned, pd.DataFrame) else [f"x{i}" for i in range(arr.shape[1])]
        for idx, (val, max_cats) in enumerate(zip(arr[0], n_categories)):
            if val < 0 or val != math.floor(val) or int(val) >= int(max_cats):
                raise ValueError(
                    f"La valeur de « {col_names[idx]} » ({val:g}) est incompatible avec Naïve Bayes Catégoriel "
                    f"(entier attendu entre 0 et {int(max_cats) - 1})."
                )
        if isinstance(aligned, pd.DataFrame):
            aligned = aligned.astype(int)

    predictions = estimator.predict(aligned)
    if len(predictions) != 1:
        raise ValueError("La prédiction attend exactement un échantillon.")
    return predictions[0]
