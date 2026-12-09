# Projet Data Mining — IHM Prétraitement & Classification (Flask)

Application web développée avec **Flask** permettant d'importer, explorer, prétraiter séquentiellement et classifier des jeux de données.

## Fonctionnalités implémentées

1. **Importation des données (`/`)**
   - Formats pris en charge : **CSV** (`.csv`), **Excel à une seule feuille** (`.xlsx`, `.xls`) et **ARFF** (`.arff`).
   - Validation automatique des fichiers Excel pour garantir une seule feuille.
2. **Visualisation exploratoire (`/`)**
   - Aperçu du dataset (`df.head`), types et valeurs non nulles (`df.info`, `df.dtypes`), doublons et valeurs manquantes.
   - Statistiques descriptives et les **5 valeurs** (`min`, `Q1`, `médiane`, `Q3`, `max`).
   - Distribution des variables, histogrammes, box plots et matrice de corrélation (heatmap).
3. **Prétraitement séquentiel en 6 étapes (`/preprocess`)**
   - **Étape 1** : Définition de la variable cible, correction de type, suppression de colonnes.
   - **Étape 2** : Suppression des doublons (`drop_duplicates`).
   - **Étape 3** : Traitement des valeurs manquantes (médiane, moyenne, mode, suppression de lignes).
   - **Étape 4** : Encodage catégoriel (**One-Hot Encoding**, **Label Encoding**, **Ordinal Encoding**).
   - **Étape 5** : Détection et traitement des outliers par la méthode **IQR** (plafonnement / suppression), en excluant automatiquement les colonnes binaires `0/1`.
   - **Étape 6** : Normalisation (**StandardScaler** Z-score et **MinMaxScaler**) avec comparaison avant/après et export CSV.
4. **Classification & Évaluation (`/train-eval`)**
   - Séparation Train / Test paramétrable et normalisation sans **Data Leakage** (`fit` sur Train uniquement).
   - Algorithmes : **KNN**, **Naïve Bayes** (Gaussian, Categorical, Bernoulli, Multinomial), **Arbre de décision C4.5** (`criterion="entropy"`) et **Arbre de décision CART** (`criterion="gini"`).
   - Métriques : Accuracy, Precision, Recall, F1-Score, rapport par classe, matrices de confusion (effectifs & normalisée), courbe ROC + AUC, courbe selon `k` (KNN), courbe selon la profondeur + visualisation de l'arbre (C4.5 / CART), et comparaison des 4 algorithmes.
   - Le module autonome existant reste accessible sur `/knn-nb/`.
5. **Prédiction (`/predict`)**
   - Formulaire dynamique pour saisir une nouvelle observation et obtenir la classe prédite ainsi que les probabilités associées.
   - Prédiction par lot depuis un fichier CSV.

## Installation et exécution

```bash
pip install -r requirements.txt
python app.py
```

Puis ouvrir : `http://127.0.0.1:5000/`
