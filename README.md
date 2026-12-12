# Interface Flask — Importation et visualisation des données

Cette application Flask permet d'importer des fichiers CSV, Excel (.xlsx/.xls) et ARFF, puis d'explorer le dataset.

## Fonctionnalités
- Importation CSV, Excel et ARFF
- Aperçu des 5 premières lignes
- Informations sur les attributs et leurs types
- Statistiques descriptives : minimum, Q1 (25 %), médiane (50 %), Q3 (75 %), moyenne et maximum
- Valeurs manquantes et doublons
- Histogrammes des variables numériques
- Matrice de corrélation
- Box Plot
- Navigation par onglets et filtre par variable
- Prétraitement par étapes : split fixe 80/20, imputation et encodage ajustés sur train, gestion des outliers sur train, normalisation ajustée sur train puis appliquée à train/test
- État train/test conservé en mémoire et isolé du dataset de visualisation
- Onglet Prédiction dédié : réutilisation des modèles entraînés, alignement des colonnes préparées, affichage de la classe d'origine et précision KNN selon k
- Navigation latérale extensible entre Visualisation et Prétraitement

## Installation sous Windows
Ouvre le terminal dans le dossier du projet et exécute :

```cmd
"C:\Users\hp\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m pip install -r requirements.txt
```

## Lancement

```cmd
"C:\Users\hp\AppData\Local\Python\pythoncore-3.14-64\python.exe" app.py
```

Puis ouvre http://127.0.0.1:5000 dans ton navigateur.

## Structure

```text
projet_modsim_flask/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   └── visualization.py
├── modules/
│   ├── preprocessing.py
│   └── visualization.py
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── preprocess.html
│   └── visualization.html
└── static/
    └── style.css
```

## Remarque
Les datasets sont conservés temporairement en mémoire. Ils sont perdus lorsque le serveur Flask s'arrête.
