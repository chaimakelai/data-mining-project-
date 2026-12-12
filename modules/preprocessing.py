import base64
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler


def split_train_test(
    df: pd.DataFrame,
    target_col,
    test_size: float = 0.20,
    random_state: int = 42,
    stratify_option: bool = True,
):
    if target_col not in df.columns:
        raise ValueError(f"La colonne cible « {target_col} » est introuvable.")
    if len(df) < 2:
        raise ValueError("Il faut au moins deux lignes pour créer un split train/test.")

    X = df.drop(columns=[target_col])
    y = df[target_col]
    strat = None
    if stratify_option:
        counts = y.value_counts(dropna=False)
        if len(counts) > 1 and counts.min() >= 2:
            strat = y

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=strat,
        )
    except ValueError as error:
        if strat is not None:
            raise ValueError(
                "La stratification n'est pas possible avec cette distribution de classes. "
                "Décoche « Stratifier » puis relance le split."
            ) from error
        raise

    summary = {
        "target_col": str(target_col),
        "test_size": len(X_test) / len(df),
        "train_size": len(X_train) / len(df),
        "stratify_utilise": strat is not None,
        "nb_lignes_total": len(df),
        "nb_train": len(X_train),
        "nb_test": len(X_test),
        "nb_features": X.shape[1],
    }
    return X_train, X_test, y_train, y_test, summary

def imputer_valeurs_manquantes(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    colonnes,
    methode: str = "mediane",
    y_train=None,
    y_test=None,
    imputer_cible_flag: bool = False,
    methode_cible: str = None,
):
    strategies = {
        "moyenne": "mean",
        "mean": "mean",
        "mediane": "median",
        "médiane": "median",
        "median": "median",
        "mode": "most_frequent",
        "most_frequent": "most_frequent",
    }
    methode_clean = (methode or "").strip().lower()
    if methode_clean not in strategies:
        raise ValueError("Choisis une méthode : moyenne, médiane ou mode.")

    selected = list(dict.fromkeys(colonnes or []))
    if not selected and not imputer_cible_flag:
        raise ValueError("Sélectionne au moins un attribut à imputer ou active l'imputation de la cible.")

    missing_columns = [column for column in selected if column not in X_train.columns]
    if missing_columns:
        raise ValueError(f"Attribut(s) introuvable(s) : {missing_columns}.")

    X_tr = X_train.copy()
    X_te = X_test.copy()

    before_train = 0
    before_test = 0
    after_train = 0
    after_test = 0

    if selected:
        strategy = strategies[methode_clean]
        if strategy in {"mean", "median"}:
            non_numeric = [
                column for column in selected
                if not pd.api.types.is_numeric_dtype(X_tr[column])
                or pd.api.types.is_bool_dtype(X_tr[column])
            ]
            if non_numeric:
                raise ValueError(
                    f"La méthode {methode_clean} requiert des attributs numériques : "
                    f"{non_numeric}."
                )
        else:
            numeric_columns = [
                column for column in selected
                if pd.api.types.is_numeric_dtype(X_tr[column])
                and not pd.api.types.is_bool_dtype(X_tr[column])
            ]
            if numeric_columns:
                raise ValueError(
                    "Pour les attributs numériques, choisis moyenne ou médiane."
                )

        before_train = int(X_tr[selected].isna().sum().sum())
        before_test = int(X_te[selected].isna().sum().sum())
        for column in selected:
            if X_tr[column].isna().all():
                raise ValueError(
                    f"« {column} » ne contient aucune valeur exploitable dans train."
                )
            imputer = SimpleImputer(strategy=strategy)
            X_tr[column] = imputer.fit_transform(X_tr[[column]]).ravel()
            X_te[column] = imputer.transform(X_te[[column]]).ravel()

        after_train = int(X_tr[selected].isna().sum().sum())
        after_test = int(X_te[selected].isna().sum().sum())

    y_tr_out = y_train.copy() if y_train is not None else None
    y_te_out = y_test.copy() if y_test is not None else None
    cible_resume = None

    if imputer_cible_flag:
        if y_tr_out is None or y_te_out is None:
            raise ValueError("y_train et y_test sont requis pour imputer la cible.")
        if isinstance(y_tr_out, pd.DataFrame) or isinstance(y_te_out, pd.DataFrame):
            raise ValueError("La cible a déjà été encodée et ne peut plus être imputée.")

        s_tr = pd.Series(y_tr_out).copy()
        s_te = pd.Series(y_te_out).copy()

        cible_methode_raw = (methode_cible or methode_clean).strip().lower()
        if cible_methode_raw not in strategies:
            raise ValueError("Choisis une méthode valide pour la cible : moyenne, médiane ou mode.")

        cible_strategy = strategies[cible_methode_raw]
        if cible_strategy in {"mean", "median"} and (
            not pd.api.types.is_numeric_dtype(s_tr)
            or pd.api.types.is_bool_dtype(s_tr)
        ):
            if methode_cible is not None:
                raise ValueError(
                    f"La méthode {cible_methode_raw} requiert une cible numérique."
                )
            cible_strategy = "most_frequent"
        elif (
            cible_strategy == "most_frequent"
            and pd.api.types.is_numeric_dtype(s_tr)
            and not pd.api.types.is_bool_dtype(s_tr)
        ):
            raise ValueError(
                "Pour une cible numérique, choisis moyenne ou médiane."
            )

        if s_tr.isna().all():
            raise ValueError("La cible ne contient aucune valeur exploitable dans train.")

        nb_y_na_tr_avant = int(s_tr.isna().sum())
        nb_y_na_te_avant = int(s_te.isna().sum())

        y_imputer = SimpleImputer(strategy=cible_strategy)
        tr_vals = y_imputer.fit_transform(s_tr.to_frame()).ravel()
        te_vals = y_imputer.transform(s_te.to_frame()).ravel()

        s_tr = pd.Series(tr_vals, index=s_tr.index, name=s_tr.name)
        s_te = pd.Series(te_vals, index=s_te.index, name=s_te.name)

        # الحفاظ على نوع البيانات الأصلي إذا أمكن
        if pd.api.types.is_integer_dtype(y_train) and cible_strategy == "most_frequent":
            s_tr = s_tr.astype(y_train.dtype)
            s_te = s_te.astype(y_test.dtype)

        y_tr_out = s_tr
        y_te_out = s_te

        cible_resume = {
            "nom": str(s_tr.name or "cible"),
            "methode": cible_strategy,
            "nb_na_train_avant": nb_y_na_tr_avant,
            "nb_na_train_apres": int(s_tr.isna().sum()),
            "nb_na_test_avant": nb_y_na_te_avant,
            "nb_na_test_apres": int(s_te.isna().sum()),
        }

    resume = {
        "methode": methode_clean,
        "colonnes_traitees": selected,
        "nb_na_train_avant": before_train,
        "nb_na_train_apres": after_train,
        "nb_na_test_avant": before_test,
        "nb_na_test_apres": after_test,
        "cible": cible_resume,
    }

    if y_train is not None or y_test is not None:
        return X_tr, X_te, y_tr_out, y_te_out, resume

    return X_tr, X_te, resume

def _one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def encoder_cible(y_train, y_test, methode="label"):
    train = pd.Series(y_train).copy()
    test = pd.Series(y_test).copy()
    if train.isna().any() or test.isna().any():
        raise ValueError(
            "La cible contient des valeurs manquantes. Impute ou retire-les avant l'encodage."
        )

    method = (methode or "").strip().lower()
    if method in {"label", "labelencoder"}:
        encoder = LabelEncoder()
        train_text = train.astype(str)
        test_text = test.astype(str)
        train_encoded = encoder.fit_transform(train_text)
        mapping = {str(value): int(index) for index, value in enumerate(encoder.classes_)}
        test_encoded = test_text.map(mapping).fillna(-1).astype(int)
        return (
            pd.Series(train_encoded, index=train.index, name=train.name),
            pd.Series(test_encoded, index=test.index, name=test.name),
            {"methode": "label", "mapping": mapping, "valeurs_inconnues": int((test_encoded == -1).sum())},
        )

    if method in {"onehot", "one-hot"}:
        encoder = _one_hot_encoder()
        train_encoded = encoder.fit_transform(train.astype(str).to_frame())
        test_encoded = encoder.transform(test.astype(str).to_frame())
        names = [f"{train.name or 'cible'}_{value}" for value in encoder.categories_[0]]
        return (
            pd.DataFrame(train_encoded, index=train.index, columns=names),
            pd.DataFrame(test_encoded, index=test.index, columns=names),
            {"methode": "onehot", "colonnes": names},
        )

    raise ValueError("Choisis un encodage de cible : label ou onehot.")


def encoder_colonnes_categorielles(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    colonnes,
    methode: str = "onehot",
):
    selected = list(dict.fromkeys(colonnes or []))
    if not selected:
        raise ValueError("Sélectionne au moins un attribut catégoriel à encoder.")
    missing_columns = [column for column in selected if column not in X_train.columns]
    if missing_columns:
        raise ValueError(f"Attribut(s) introuvable(s) : {missing_columns}.")
    method = (methode or "").strip().lower()
    if method not in {"label", "onehot", "one-hot"}:
        raise ValueError("Choisis un encodage catégoriel : label ou onehot.")

    X_tr = X_train.copy()
    X_te = X_test.copy()
    summaries = {}
    for column in selected:
        if X_tr[column].isna().any() or X_te[column].isna().any():
            raise ValueError(
                f"« {column} » contient des valeurs manquantes. Impute-les avant l'encodage."
            )
        train_values = X_tr[column].astype(str)
        test_values = X_te[column].astype(str)

        if method == "label":
            encoder = LabelEncoder()
            X_tr[column] = encoder.fit_transform(train_values)
            mapping = {str(value): int(index) for index, value in enumerate(encoder.classes_)}
            X_te[column] = test_values.map(mapping).fillna(-1).astype(int)
            summaries[str(column)] = {
                "methode": "label",
                "mapping": mapping,
                "valeurs_inconnues": int((X_te[column] == -1).sum()),
            }
            continue

        encoder = _one_hot_encoder()
        train_encoded = encoder.fit_transform(train_values.to_frame())
        test_encoded = encoder.transform(test_values.to_frame())
        output_names = [
            f"{column}_{category}" for category in encoder.categories_[0]
        ]
        X_tr = X_tr.drop(columns=[column])
        X_te = X_te.drop(columns=[column])
        train_frame = pd.DataFrame(train_encoded, index=X_tr.index, columns=output_names)
        test_frame = pd.DataFrame(test_encoded, index=X_te.index, columns=output_names)
        X_tr = pd.concat([X_tr, train_frame], axis=1)
        X_te = pd.concat([X_te, test_frame], axis=1)
        summaries[str(column)] = {"methode": "onehot", "colonnes": output_names}

    return X_tr, X_te, summaries


def detecter_outliers_iqr(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame = None,
    colonnes=None,
):
    selected = list(colonnes or [])
    if not selected:
        selected = list(X_train.select_dtypes(include="number").columns)
    invalid = [
        column for column in selected
        if column not in X_train.columns
        or not pd.api.types.is_numeric_dtype(X_train[column])
    ]
    if invalid:
        raise ValueError(f"Les attributs IQR doivent être numériques : {invalid}.")

    if not selected:
        return {
            "num_cols": [],
            "outliers_train_idx": [],
            "outliers_test_idx": [],
            "nb_outliers_train": 0,
            "nb_outliers_test": 0,
            "lower_bound": {},
            "upper_bound": {},
        }

    q1 = X_train[selected].quantile(0.25)
    q3 = X_train[selected].quantile(0.75)
    spread = q3 - q1
    lower = q1 - 1.5 * spread
    upper = q3 + 1.5 * spread
    train_mask = X_train[selected].lt(lower, axis=1) | X_train[selected].gt(upper, axis=1)
    train_indices = X_train.index[train_mask.any(axis=1)].tolist()

    test_indices = []
    if X_test is not None and not X_test.empty:
        test_mask = X_test[selected].lt(lower, axis=1) | X_test[selected].gt(upper, axis=1)
        test_indices = X_test.index[test_mask.any(axis=1)].tolist()
    return {
        "num_cols": selected,
        "outliers_train_idx": train_indices,
        "outliers_test_idx": test_indices,
        "nb_outliers_train": len(train_indices),
        "nb_outliers_test": len(test_indices),
        "lower_bound": lower.to_dict(),
        "upper_bound": upper.to_dict(),
    }


def traiter_outliers_train(
    X_train: pd.DataFrame,
    y_train,
    colonnes,
    action: str,
):
    if not colonnes:
        raise ValueError("Sélectionne au moins un attribut numérique pour l'IQR.")
    summary = detecter_outliers_iqr(X_train, colonnes=colonnes)
    method = (action or "").strip().lower()
    X_tr = X_train.copy()
    y_tr = y_train.copy()

    if method == "clip" and summary["num_cols"]:
        lower = pd.Series(summary["lower_bound"])
        upper = pd.Series(summary["upper_bound"])
        X_tr.loc[:, summary["num_cols"]] = X_tr[summary["num_cols"]].clip(
            lower=lower, upper=upper, axis=1
        )
    elif method == "drop":
        X_tr = X_tr.drop(index=summary["outliers_train_idx"])
        y_tr = y_tr.drop(index=summary["outliers_train_idx"])
    elif method != "keep":
        raise ValueError("Choisis une action outlier : garder, clip ou supprimer.")

    summary["action"] = method
    summary["nb_lignes_supprimees_train"] = (
        len(summary["outliers_train_idx"]) if method == "drop" else 0
    )
    return X_tr, y_tr, summary


def traiter_outliers_cible(
    X_train: pd.DataFrame,
    y_train,
    y_test,
    action: str,
):
    if isinstance(y_train, pd.DataFrame) or isinstance(y_test, pd.DataFrame):
        raise ValueError("La cible a déjà été encodée et ne peut plus être traitée par IQR.")

    s_tr = pd.Series(y_train).copy()
    s_te = pd.Series(y_test).copy()
    if not pd.api.types.is_numeric_dtype(s_tr) or pd.api.types.is_bool_dtype(s_tr):
        raise ValueError("La détection d'outliers IQR sur la cible requiert une cible numérique.")
    if s_tr.dropna().empty:
        raise ValueError("La cible ne contient aucune valeur exploitable dans train.")

    method = (action or "").strip().lower()
    if method not in {"keep", "clip", "drop"}:
        raise ValueError("Choisis une action outlier : garder, clip ou supprimer.")

    q1 = float(s_tr.quantile(0.25))
    q3 = float(s_tr.quantile(0.75))
    spread = q3 - q1
    lower = q1 - 1.5 * spread
    upper = q3 + 1.5 * spread

    train_mask = (s_tr < lower) | (s_tr > upper)
    train_indices = s_tr.index[train_mask.fillna(False)].tolist()
    test_indices = []
    if not s_te.empty:
        test_mask = (s_te < lower) | (s_te > upper)
        test_indices = s_te.index[test_mask.fillna(False)].tolist()

    X_tr = X_train.copy()
    if method == "clip":
        if pd.api.types.is_integer_dtype(s_tr) and (lower % 1 != 0 or upper % 1 != 0):
            s_tr = s_tr.astype(float)
            s_te = s_te.astype(float)
        s_tr = s_tr.clip(lower=lower, upper=upper)
        s_te = s_te.clip(lower=lower, upper=upper)
    elif method == "drop":
        X_tr = X_tr.drop(index=train_indices)
        s_tr = s_tr.drop(index=train_indices)

    summary = {
        "nom": str(s_tr.name or "cible"),
        "action": method,
        "lower_bound": lower,
        "upper_bound": upper,
        "outliers_train_idx": train_indices,
        "outliers_test_idx": test_indices,
        "nb_outliers_train": len(train_indices),
        "nb_outliers_test": len(test_indices),
        "nb_lignes_supprimees_train": len(train_indices) if method == "drop" else 0,
    }
    return X_tr, s_tr, s_te, summary


def normaliser_donnees(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    num_cols,
    methode: str = "standard",
):
    selected = list(dict.fromkeys(num_cols or []))
    if not selected:
        raise ValueError("Sélectionne au moins un attribut numérique à normaliser.")
    invalid = [
        column for column in selected
        if column not in X_train.columns
        or not pd.api.types.is_numeric_dtype(X_train[column])
    ]
    if invalid:
        raise ValueError(f"La normalisation requiert des attributs numériques : {invalid}.")

    method = (methode or "").strip().lower()
    if method == "minmax":
        scaler = MinMaxScaler()
    elif method in {"standard", "zscore", "z-score"}:
        scaler = StandardScaler()
    else:
        raise ValueError("Choisis une normalisation : standard ou minmax.")

    X_tr = X_train.copy()
    X_te = X_test.copy()
    X_tr[selected] = scaler.fit_transform(X_tr[selected])
    X_te[selected] = scaler.transform(X_te[selected])
    return X_tr, X_te, scaler, {"methode": method, "colonnes": selected}


def normaliser_cible(
    y_train,
    y_test,
    methode: str = "standard",
):
    if isinstance(y_train, pd.DataFrame) or isinstance(y_test, pd.DataFrame):
        raise ValueError("La cible a déjà été encodée et ne peut plus être normalisée.")

    s_tr = pd.Series(y_train).copy()
    s_te = pd.Series(y_test).copy()
    if not pd.api.types.is_numeric_dtype(s_tr) or pd.api.types.is_bool_dtype(s_tr):
        raise ValueError("La normalisation de la cible requiert une cible numérique.")
    if s_tr.dropna().empty:
        raise ValueError("La cible ne contient aucune valeur exploitable dans train.")

    method = (methode or "").strip().lower()
    if method == "minmax":
        scaler = MinMaxScaler()
    elif method in {"standard", "zscore", "z-score"}:
        scaler = StandardScaler()
    else:
        raise ValueError("Choisis une normalisation : standard ou minmax.")

    tr_scaled = scaler.fit_transform(s_tr.to_frame()).ravel()
    te_scaled = scaler.transform(s_te.to_frame()).ravel()
    y_tr_out = pd.Series(tr_scaled, index=s_tr.index, name=s_tr.name)
    y_te_out = pd.Series(te_scaled, index=s_te.index, name=s_te.name)
    return y_tr_out, y_te_out, scaler, {
        "nom": str(s_tr.name or "cible"),
        "methode": method,
    }


def generer_boxplots_base64(
    X_train: pd.DataFrame,
    num_cols,
    titre: str = "Boxplots Train",
):
    columns = [
        column for column in (num_cols or [])
        if column in X_train.columns
        and pd.api.types.is_numeric_dtype(X_train[column])
    ][:6]
    if not columns or X_train.empty or X_train[columns].dropna(how="all").empty:
        return None

    fig, axes = plt.subplots(1, len(columns), figsize=(3.6 * len(columns), 3.6))
    if len(columns) == 1:
        axes = [axes]
    for axis, column in zip(axes, columns):
        sns.boxplot(y=X_train[column].dropna(), ax=axis, color="#a9c999")
        axis.set_title(str(column), fontsize=10)

    plt.suptitle(titre, fontsize=12)
    plt.tight_layout()
    buffer = BytesIO()
    plt.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")
