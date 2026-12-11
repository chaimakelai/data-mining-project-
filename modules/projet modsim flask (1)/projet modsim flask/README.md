# Interface Flask — Importation et visualisation des données

Cette application Flask permet d'importer des fichiers CSV, Excel (.xlsx/.xls) et ARFF, puis d'explorer le dataset.

## Fonctionnalités
- Importation CSV, Excel et ARFF
- Aperçu des 5 premières lignes
- Informations sur les attributs et leurs types
- Statistiques descriptives : minimum, Q1 (25 %), médiane (50 %), Q3 (75 %), moyenne et maximum
- Valeurs manquantes et doublons
- Histogrammes des variables numériques
- Distribution des variables catégorielles
- Matrice de corrélation
- Box Plot
- Navigation par onglets et filtre par variable

Il n'y a pas de section de prétraitement ni de bouton de téléchargement dans cette version.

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
├── templates/
│   ├── base.html
│   ├── index.html
│   └── visualization.html
└── static/
    └── style.css
```

## Remarque
Les datasets sont conservés temporairement en mémoire. Ils sont perdus lorsque le serveur Flask s'arrête.
