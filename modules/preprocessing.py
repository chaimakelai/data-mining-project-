import base64
from io import BytesIO
import matplotlib
matplotlib.use("Agg")  # Backend non-interactif obligatoire avec Flask
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


# 1. SÉPARATION TRAIN / TEST
def split_train_test(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.20,
    random_state: int = 42,
    stratify_option: bool = True,
):
    if target_col not in df.columns:
        raise ValueError(f"La colonne cible '{target_col}' est introuvable.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    strat = None
    if stratify_option:
        # Évite une erreur sklearn si une classe a moins de 2 exemples
        counts = y.value_counts(dropna=False)
        if len(counts) > 1 and counts.min() >= 2:
            strat = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=strat,
    )

    resume_split = {
        "target_col": target_col,
        "test_size": test_size,
        "train_size": round(1.0 - test_size, 2),
        "random_state": random_state,
        "stratify_utilise": strat is not None,
        "nb_lignes_total": len(df),
        "nb_train": len(X_train),
        "nb_test": len(X_test),
        "nb_features": X.shape[1],
    }

    return X_train, X_test, y_train, y_test, resume_split


# 2. VALEURS MANQUANTES
def imputer_valeurs_manquantes(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    colonnes: list[str],
    methode: str = "mediane",
):
    X_train_res = X_train.copy()
    X_test_res = X_test.copy()
    methode_clean = methode.lower().strip()

    if methode_clean in ["moyenne", "mean"]:
        strategy = "mean"
        cols_valides = [
            c for c in colonnes
            if c in X_train_res.columns and pd.api.types.is_numeric_dtype(X_train_res[c])
        ]
    elif methode_clean in ["mediane", "médiane", "median"]:
        strategy = "median"
        cols_valides = [
            c for c in colonnes
            if c in X_train_res.columns and pd.api.types.is_numeric_dtype(X_train_res[c])
        ]
    elif methode_clean in ["mode", "most_frequent"]:
        strategy = "most_frequent"
        cols_valides = [c for c in colonnes if c in X_train_res.columns]
    else:
        raise ValueError("Méthode invalide. Choisis : 'moyenne', 'mediane' ou 'mode'.")

    if not cols_valides:
        return X_train_res, X_test_res, {
            "methode": methode_clean,
            "colonnes_traitees": [],
            "nb_na_train_avant": 0,
            "nb_na_train_apres": 0,
            "nb_na_test_avant": 0,
            "nb_na_test_apres": 0,
        }

    nb_na_train_avant = int(X_train_res[cols_valides].isna().sum().sum())
    nb_na_test_avant = int(X_test_res[cols_valides].isna().sum().sum())

    imputer = SimpleImputer(strategy=strategy)
    X_train_res[cols_valides] = imputer.fit_transform(X_train_res[cols_valides])
    X_test_res[cols_valides] = imputer.transform(X_test_res[cols_valides])

    resume = {
        "methode": methode_clean,
        "colonnes_traitees": cols_valides,
        "nb_na_train_avant": nb_na_train_avant,
        "nb_na_train_apres": int(X_train_res[cols_valides].isna().sum().sum()),
        "nb_na_test_avant": nb_na_test_avant,
        "nb_na_test_apres": int(X_test_res[cols_valides].isna().sum().sum()),
    }

    return X_train_res, X_test_res, resume


# 3. ENCODAGE DE LA CIBLE CATÉGORIELLE
def encoder_cible(y_train, y_test, ordonnee: bool = False, ordre=None):
    s_train = pd.Series(y_train)
    s_test = pd.Series(y_test)

    if ordonnee:
        le = LabelEncoder()
        if ordre and len(ordre) > 0:
            le.classes_ = pd.Index(ordre)
            y_train_enc = pd.Series(le.transform(s_train), index=s_train.index)
            y_test_enc = pd.Series(le.transform(s_test), index=s_test.index)
        else:
            y_train_enc = pd.Series(le.fit_transform(s_train), index=s_train.index)
            y_test_enc = pd.Series(le.transform(s_test), index=s_test.index)

        mapping = {str(cls): int(idx) for idx, cls in enumerate(le.classes_)}
        return y_train_enc, y_test_enc, {"methode": "label_encoding", "mapping": mapping}

    y_train_enc = pd.get_dummies(s_train, dtype=int)
    y_test_enc = pd.get_dummies(s_test, dtype=int).reindex(
        columns=y_train_enc.columns, fill_value=0
    )
    return y_train_enc, y_test_enc, {
        "methode": "one_hot_encoding",
        "colonnes": list(y_train_enc.columns),
    }


# 4. DÉTECTION & TRAITEMENT DES OUTLIERS (IQR)
def detecter_outliers_iqr(X_train: pd.DataFrame, X_test: pd.DataFrame, colonnes=None):
    if colonnes:
        num_cols = [c for c in colonnes if c in X_train.columns and pd.api.types.is_numeric_dtype(X_train[c])]
    else:
        num_cols = list(X_train.select_dtypes(include="number").columns)

    if not num_cols:
        return {
            "num_cols": [],
            "outliers_train_idx": [],
            "outliers_test_idx": [],
            "nb_outliers_train": 0,
            "nb_outliers_test": 0,
            "lower_bound": {},
            "upper_bound": {},
        }

    q1 = X_train[num_cols].quantile(0.25)
    q3 = X_train[num_cols].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask_train = (X_train[num_cols].lt(lower, axis=1)) | (X_train[num_cols].gt(upper, axis=1))
    mask_test = (X_test[num_cols].lt(lower, axis=1)) | (X_test[num_cols].gt(upper, axis=1))

    idx_train = X_train.index[mask_train.any(axis=1)].tolist()
    idx_test = X_test.index[mask_test.any(axis=1)].tolist()

    return {
        "num_cols": num_cols,
        "outliers_train_idx": idx_train,
        "outliers_test_idx": idx_test,
        "nb_outliers_train": len(idx_train),
        "nb_outliers_test": len(idx_test),
        "lower_bound": lower.to_dict(),
        "upper_bound": upper.to_dict(),
    }


def traiter_outliers_iqr(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    colonnes=None,
    clip_train_idx=None,
    clip_test_idx=None,
):
    X_tr = X_train.copy()
    X_te = X_test.copy()
    clip_train_idx = clip_train_idx or []
    clip_test_idx = clip_test_idx or []

    info = detecter_outliers_iqr(X_tr, X_te, colonnes=colonnes)
    num_cols = info["num_cols"]
    if not num_cols:
        return X_tr, X_te, None, None, info

    lower = pd.Series(info["lower_bound"])
    upper = pd.Series(info["upper_bound"])

    # Sauvegarde des outliers non clippés avant clipping
    saved_train = X_tr.loc[[i for i in info["outliers_train_idx"] if i not in clip_train_idx], num_cols]
    saved_test = X_te.loc[[i for i in info["outliers_test_idx"] if i not in clip_test_idx], num_cols]

    valid_tr_idx = [i for i in clip_train_idx if i in X_tr.index]
    valid_te_idx = [i for i in clip_test_idx if i in X_te.index]

    if valid_tr_idx:
        X_tr.loc[valid_tr_idx, num_cols] = X_tr.loc[valid_tr_idx, num_cols].clip(
            lower=lower, upper=upper, axis=1
        )
    if valid_te_idx:
        X_te.loc[valid_te_idx, num_cols] = X_te.loc[valid_te_idx, num_cols].clip(
            lower=lower, upper=upper, axis=1
        )

    info["nb_clippes_train"] = len(valid_tr_idx)
    info["nb_clippes_test"] = len(valid_te_idx)
    info["nb_sauvegardes_train"] = len(saved_train)
    info["nb_sauvegardes_test"] = len(saved_test)

    return X_tr, X_te, saved_train, saved_test, info


# 5. BOXPLOTS EN BASE64 POUR AFFICHAGE HTML
def generer_boxplots_base64(X_train: pd.DataFrame, num_cols: list[str], titre: str = "Boxplots Train"):
    cols = [c for c in num_cols if c in X_train.columns and pd.api.types.is_numeric_dtype(X_train[c])]
    if not cols:
        return None

    fig, axes = plt.subplots(1, len(cols), figsize=(3.6 * len(cols), 3.6))
    if len(cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        sns.boxplot(y=X_train[col].dropna(), ax=ax)
        ax.set_title(col, fontsize=10)

    plt.suptitle(titre, fontsize=12)
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# 6. NORMALISATION / STANDARDISATION
def normaliser_donnees(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    num_cols,
    methode: str = "standard",
):
    X_tr = X_train.copy()
    X_te = X_test.copy()

    cols = [
        c for c in num_cols
        if c in X_tr.columns and pd.api.types.is_numeric_dtype(X_tr[c])
    ]
    if not cols:
        return X_tr, X_te, None, {"methode": methode, "colonnes": []}

    methode_clean = methode.lower().strip()
    if methode_clean == "minmax":
        scaler = MinMaxScaler()
    elif methode_clean in ["standard", "zscore", "z-score"]:
        scaler = StandardScaler()
    else:
        raise ValueError("Méthode inconnue : choisir 'standard' ou 'minmax'.")

    avant_train = X_tr[cols].agg(["min", "max", "mean", "std"]).round(4)

    X_tr[cols] = scaler.fit_transform(X_tr[cols])
    X_te[cols] = scaler.transform(X_te[cols])

    apres_train = X_tr[cols].agg(["min", "max", "mean", "std"]).round(4)

    resume = {
        "methode": methode_clean,
        "colonnes": cols,
        "avant_train": avant_train.to_dict(),
        "apres_train": apres_train.to_dict(),
    }

    return X_tr, X_te, scaler, resume