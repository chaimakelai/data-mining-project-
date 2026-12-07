# LES ARBRES DE DECISION — (CART & C4.5)

Application Flask dédiée à la partie **Membre 5** du projet final Data Mining : arbres de décision **CART** (`criterion="gini"`) et **C4.5** (`criterion="entropy"`), conforme au **TP 3** (sans importation, sans prétraitement, sans séparation Train/Test et sans évaluation).

## Fonctionnalités
- Panneau latéral gauche contenant **Algorithms** et **Arbres De Decision**
- Sous le titre **Arbres De Decision** : sélecteurs **Fichier chargé** et **Variable cible (y)**
- Deux onglets **CART** et **C4.5** avec leurs paramètres (`max_depth`, `min_samples_split`, `random_state`) et le bouton **Entraîner**
- Affichage des paramètres appliqués (`Critère`, `Profondeur max possible`, `Profondeur effective`, `Nombre de feuilles`, `Train / Test`) et du tracé graphique de l'arbre (`plot_tree`)

## Lancement

```cmd
.venv\Scripts\python.exe app.py
```

Puis ouvrir `http://127.0.0.1:5000` dans le navigateur.
