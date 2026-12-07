import numpy as np
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

from modules.preprocessing import (
    detecter_outliers_iqr,
    encoder_cible,
    generer_boxplots_base64,
    imputer_valeurs_manquantes,
    normaliser_donnees,
    split_train_test,
    traiter_outliers_iqr,
)

app = Flask(__name__)
app.secret_key = "dev-data-mining-secret"

# حالة التطبيق في الذاكرة أثناء الاختبار (تقدر تتصل بـ data_loader.py لاحقاً)
STATE = {
    "df": None,
    "dataset_name": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "split_info": None,
    "impute_info": None,
    "encode_info": None,
    "outliers_info": None,
    "scale_info": None,
    "boxplot_b64": None,
    "ordre_text": "",
    "clip_train_text": "",
    "clip_test_text": "",
}


def _parse_int_list(raw: str) -> list[int]:
  if not raw or not raw.strip():
    return []
  result = []
  for part in raw.split(","):
    token = part.strip()
    if token.isdigit():
      result.append(int(token))
  return result


def _clean_area_column(df: pd.DataFrame) -> pd.DataFrame:
  """تنظيف عمود area إذا كان نصياً يحتوي على علامات تنصيص مثل "7420"."""
  df_clean = df.copy()
  if "area" in df_clean.columns and not pd.api.types.is_numeric_dtype(
      df_clean["area"]
  ):
    cleaned = (
        df_clean["area"]
        .astype(str)
        .str.replace('"', "", regex=False)
        .str.strip()
    )
    converted = pd.to_numeric(cleaned, errors="coerce")
    # نحوله إلى رقم فقط إذا نجح تحويل أغلب القيم
    if converted.notna().sum() > 0:
      df_clean["area"] = converted
  return df_clean


@app.route("/")
def index():
  return redirect(url_for("preprocess"))


@app.route("/preprocess", methods=["GET", "POST"])
def preprocess():
  # تحميل housing_data2.csv تلقائياً إذا لم يتم تحميل dataset بعد
  if STATE["df"] is None:
    try:
      raw_df = pd.read_csv("housing_data2.csv")
      if "Unnamed: 0" in raw_df.columns:
        raw_df = raw_df.drop(columns=["Unnamed: 0"])
      STATE["df"] = _clean_area_column(raw_df)
      STATE["dataset_name"] = "housing_data2.csv"
    except Exception as exc:
      flash(f"Erreur chargement dataset : {exc}", "error")
      STATE["df"] = pd.DataFrame()

  df = STATE["df"]

  if request.method == "POST" and not df.empty:
    action = request.form.get("action", "")

    try:
      # 1. SÉPARATION TRAIN / TEST
      if action == "split":
        target_col = request.form.get("target_col")
        test_size = float(request.form.get("test_size", 0.20))
        random_state = int(request.form.get("random_state", 42))
        stratify_option = request.form.get("stratify_option") == "true"

        X_tr, X_te, y_tr, y_te, info = split_train_test(
            df,
            target_col=target_col,
            test_size=test_size,
            random_state=random_state,
            stratify_option=stratify_option,
        )
        STATE.update({
            "X_train": X_tr,
            "X_test": X_te,
            "y_train": y_tr,
            "y_test": y_te,
            "split_info": info,
            "impute_info": None,
            "encode_info": None,
            "outliers_info": None,
            "scale_info": None,
            "boxplot_b64": None,
        })
        flash(
            "Séparation Train / Test effectuée avec succès.", "success"
        )

      # 2. VALEURS MANQUANTES
      elif action == "impute":
        if STATE["X_train"] is None:
          raise ValueError(
              "Commence d'abord par la séparation Train / Test."
          )

        cols = request.form.getlist("colonnes")
        methode = request.form.get("methode", "mediane")

        X_tr, X_te, info = imputer_valeurs_manquantes(
            STATE["X_train"],
            STATE["X_test"],
            colonnes=cols,
            methode=methode,
        )
        STATE["X_train"] = X_tr
        STATE["X_test"] = X_te
        STATE["impute_info"] = info
        flash(
            "Traitement des valeurs manquantes appliqué.", "success"
        )

      # 3. ENCODAGE DE LA CIBLE
      elif action == "encode_target":
        if STATE["y_train"] is None:
          raise ValueError(
              "Commence d'abord par la séparation Train / Test."
          )

        ordonnee = request.form.get("ordonnee") == "true"
        ordre_raw = request.form.get("ordre", "").strip()
        STATE["ordre_text"] = ordre_raw

        ordre = None
        if ordre_raw:
          ordre = [
              item.strip() for item in ordre_raw.split(",") if item.strip()
          ]

        # إصلاح توافق pandas/sklearn عند تمرير ordre نصي
        y_tr_enc, y_te_enc, info = encoder_cible(
            STATE["y_train"],
            STATE["y_test"],
            ordonnee=ordonnee,
            ordre=ordre,
        )
        STATE["y_train_enc"] = y_tr_enc
        STATE["y_test_enc"] = y_te_enc
        STATE["encode_info"] = info
        flash("Encodage de la cible effectué.", "success")

      # 4. OUTLIERS IQR + BOXPLOTS
      elif action == "outliers":
        if STATE["X_train"] is None:
          raise ValueError(
              "Commence d'abord par la séparation Train / Test."
          )

        selected_cols = request.form.getlist("colonnes") or None
        clip_tr_raw = request.form.get("clip_train_idx", "")
        clip_te_raw = request.form.get("clip_test_idx", "")
        STATE["clip_train_text"] = clip_tr_raw
        STATE["clip_test_text"] = clip_te_raw

        mode_outliers = request.form.get("mode_outliers", "detect")
        clip_tr_idx = _parse_int_list(clip_tr_raw)
        clip_te_idx = _parse_int_list(clip_te_raw)

        if mode_outliers == "treat":
          X_tr, X_te, _, _, info = traiter_outliers_iqr(
              STATE["X_train"],
              STATE["X_test"],
              colonnes=selected_cols,
              clip_train_idx=clip_tr_idx,
              clip_test_idx=clip_te_idx,
          )
          STATE["X_train"] = X_tr
          STATE["X_test"] = X_te
          STATE["outliers_info"] = info
          STATE["boxplot_b64"] = generer_boxplots_base64(
              X_tr, info["num_cols"], titre="Boxplots Train (après traitement)"
          )
          flash(
              "Clipping IQR appliqué et boxplots mis à jour.", "success"
          )
        else:
          info = detecter_outliers_iqr(
              STATE["X_train"],
              STATE["X_test"],
              colonnes=selected_cols,
          )
          STATE["outliers_info"] = info
          STATE["boxplot_b64"] = generer_boxplots_base64(
              STATE["X_train"], info["num_cols"], titre="Boxplots Train"
          )
          flash(
              "Détection des outliers et génération des boxplots terminées.",
              "success",
          )

      # 5. NORMALISATION / STANDARDISATION
      elif action == "scale":
        if STATE["X_train"] is None:
          raise ValueError(
              "Commence d'abord par la séparation Train / Test."
          )

        selected_num = request.form.getlist("num_cols")
        if not selected_num:
          selected_num = list(
              STATE["X_train"].select_dtypes(include="number").columns
          )
        methode = request.form.get("methode", "standard")

        X_tr_sc, X_te_sc, _, info = normaliser_donnees(
            STATE["X_train"],
            STATE["X_test"],
            num_cols=selected_num,
            methode=methode,
        )
        STATE["X_train"] = X_tr_sc
        STATE["X_test"] = X_te_sc
        STATE["scale_info"] = info
        flash(
            f"Mise à l'échelle ({methode}) appliquée.", "success"
        )

    except Exception as exc:
      flash(f"Erreur : {exc}", "error")

  # تجهيز البيانات للعرض في القالب
  columns = list(df.columns) if not df.empty else []
  feature_columns = (
      list(STATE["X_train"].columns) if STATE["X_train"] is not None else columns
  )
  numeric_columns = (
      list(STATE["X_train"].select_dtypes(include="number").columns)
      if STATE["X_train"] is not None
      else list(df.select_dtypes(include="number").columns)
  )

  na_counts = {}
  if STATE["X_train"] is not None:
    na_counts = STATE["X_train"].isna().sum().to_dict()

  train_preview_html = (
      STATE["X_train"].head(5).to_html(classes="table", index=True)
      if STATE["X_train"] is not None
      else None
  )

  target_preview_html = None
  if STATE.get("y_train_enc") is not None:
    y_enc = STATE["y_train_enc"]
    if isinstance(y_enc, pd.DataFrame):
      target_preview_html = (
          y_enc.head(5).to_html(classes="table", index=True)
      )
    else:
      target_preview_html = (
          pd.Series(y_enc, name="target_encoded")
          .head(5)
          .to_frame()
          .to_html(classes="table", index=True)
      )

  scale_preview_html = (
      STATE["X_train"][numeric_columns]
      .head(5)
      .to_html(classes="table", index=True)
      if (STATE.get("scale_info") and STATE["X_train"] is not None)
      else None
  )

  return render_template(
      "preprocess.html",
      dataset_name=STATE["dataset_name"],
      columns=columns,
      feature_columns=feature_columns,
      numeric_columns=numeric_columns,
      na_counts=na_counts,
      split_info=STATE["split_info"],
      impute_info=STATE["impute_info"],
      encode_info=STATE["encode_info"],
      outliers_info=STATE["outliers_info"],
      scale_info=STATE["scale_info"],
      boxplot_b64=STATE["boxplot_b64"],
      ordre_text=STATE["ordre_text"],
      clip_train_text=STATE["clip_train_text"],
      clip_test_text=STATE["clip_test_text"],
      train_preview_html=train_preview_html,
      impute_preview_html=train_preview_html
      if STATE.get("impute_info")
      else None,
      target_preview_html=target_preview_html,
      scale_preview_html=scale_preview_html,
  )


if __name__ == "__main__":
  app.run(debug=True)