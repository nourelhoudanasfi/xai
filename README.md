# XAI : prédire et expliquer le churn bancaire

TP d'IA explicable (chapitre 6 – eXplainable Artificial Intelligence).
On prédit si un client va quitter la banque (`Exited`), puis on explique le modèle de façon **globale** et **locale**, et on l'évalue selon les critères XAI du cours : **fairness**, **user control & trust**, **adversarial robustness**.

🔗 **Interface web en ligne** : https://nourelhoudanasfi.github.io/xai/
(ou ouvrir `index.html` directement dans un navigateur, sans installation)

![Simulateur de l'interface web](captures/simulateur.jpg)

---

## Sommaire

- [Interface web](#interface-web)
- [Contenu du dépôt](#contenu-du-dépôt)
- [Démarche](#démarche)
- [Résultats clés](#résultats-clés)
- [Lancer le notebook](#lancer-le-notebook)
- [Technologies](#technologies)

---

## Interface web

L'interface reprend tout le TP en 8 onglets. Le modèle XGBoost du notebook (400 arbres) est exporté tel quel et tourne directement dans le navigateur : les prédictions et les valeurs SHAP sont **identiques** à celles de Python (écart < 10⁻⁵).

| Onglet | Contenu |
|---|---|
| **Simulateur** | On règle le profil d'un client (âge, produits, activité, solde, score de crédit, genre, pays) → probabilité calibrée de départ, décision, zone grise, explication SHAP exacte, courbes ICE et recours actionnable |
| **Données & tests** | Déséquilibre de la cible, découpage train / validation / test, tests t et χ² avec p-values, justification du seuil α = 0,05 |
| **Modèles** | Comparaison de 6 modèles avec 10 puis 8 variables, évaluation finale sur le test, courbe d'apprentissage |
| **Explication globale** | Nuage SHAP, importance par permutation, PDP, ALE, interactions (statistique H) |
| **Explications locales** | 6 clients types expliqués par LIME, SHAP, Anchors et ICE |
| **Rapport XAI** | Fairness, user control & trust, adversarial robustness, avec un curseur de seuil qui recalcule tout en direct |
| **Données externes** | Apport des indicateurs Eurostat 2018 |
| **Les 7 piliers XAI** | Les 7 caractéristiques XAI du cours reliées aux sections du TP |

### Simulateur : pourquoi ce client partirait-il ?

Pour le client affiché (52 ans, 1 produit, inactif, Allemagne), le score du modèle est de **0,82** pour un seuil de **0,62**, soit une **probabilité calibrée de départ de 65 %**.
L'explication SHAP montre que l'**âge** (+2,01) et l'**inactivité** (+0,65) poussent vers le départ, tandis que le **solde** (−1,09) retient le client.

### Données et tests statistiques

![Onglet Données & tests](captures/donnees_tests.jpg)

La cible est **déséquilibrée** (79,6 % restent, 20,4 % partent, ratio 3,9 : 1). Elle est rééquilibrée avec **SMOTENC**, uniquement sur l'apprentissage.
Chaque variable est testée (t de Welch ou χ²) : **7 variables sur 10 passent le seuil α = 0,05**.

### Explications locales : quatre méthodes, un même client

![Onglet Explications locales](captures/explications_locales.jpg)

Les quatre méthodes désignent les mêmes raisons de départ pour ce client : **âge > 48 ans**, **client inactif**, **un seul produit**.
La règle **Anchors** « SI Age > 48 ET IsActiveMember = 0 ET NumOfProducts ≤ 1 ALORS Part » est précise à **99 %**.

---

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `notebooks/Notebook_XAI_Churn_complet.ipynb` | Notebook complet, exécuté, avec le rapport |
| `data/churn_problem.csv` | 10 000 clients, 12 variables, cible `Exited` |
| `data/donnees_externes_eurostat_2018.csv` | Banque en ligne et chômage par pays × tranche d'âge (Eurostat 2018) |
| `index.html` | Interface web autonome (un seul fichier) |
| `captures/` | Captures d'écran de l'interface |
| `requirements.txt` | Bibliothèques Python |

---

## Démarche

1. **Équilibre de la cible** : 79,6 % / 20,4 % → déséquilibrée → **SMOTENC sur l'apprentissage uniquement** (pas de fuite de données).
2. **Découpage** : 70 % apprentissage / 15 % validation / 15 % test, avec `shuffle=True` et `stratify=y`.
3. **Sélection des variables** : test t de Welch, χ² et régression logistique (t-value, p-value), **seuil α = 0,05**.
   - Retenues : Age, NumOfProducts, IsActiveMember, Balance, Gender, CreditScore, Geography.
   - Écartées : Tenure, EstimatedSalary, HasCrCard.
4. **Modèles comparés** : régression logistique, KNN, SVM, Random Forest, Gradient Boosting, **XGBoost (retenu)**.
5. **Explication globale** : SHAP, importance par permutation, PDP, ALE, décomposition fonctionnelle et statistique H.
6. **Explications locales** : LIME, SHAP, Anchors, ICE.
7. **Rapport XAI** : fairness & bias detection, user control & trust, adversarial robustness.
8. **Données externes** : Eurostat 2018, jointure par pays × tranche d'âge.

---

## Résultats clés

| Étape | Résultat |
|---|---|
| Modèle retenu | XGBoost sur 8 variables : PR-AUC validation **0,734**, F1 test **0,66**, ROC-AUC test **0,88** |
| Seuil de décision | **0,62**, choisi sur la validation (maximise le F1) |
| Variables les plus influentes | Age et NumOfProducts, puis IsActiveMember |
| Fairness | Écart de détection (TPR) : 0,11 entre genres, 0,24 entre pays. Sans Gender ni Geography : 0,02 et 0,10, mais PR-AUC 0,73 → 0,70 |
| User control & trust | Seuil réglable, probabilités recalibrées (Platt), SHAP stable, recours actionnable |
| Robustesse | 1,5 % de décisions inversées par un bruit réaliste ; 88 % des clients manipulables sont dans la zone grise (seuil ± 0,10) |
| Données externes | Significatives (p < 0,05) mais sans gain prédictif ; elles peuvent remplacer Geography sans perte |

---

## Lancer le notebook

En local :

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Notebook_XAI_Churn_complet.ipynb
```

Sur Google Colab :
1. Importer le notebook, puis `churn_problem.csv` et `donnees_externes_eurostat_2018.csv` dans les fichiers (📁).
2. Dans les deux cellules de lecture, remplacer `../data/` par rien.
3. **Exécution → Tout exécuter** (environ 1 minute).

---

## Technologies

Python · pandas · scikit-learn · XGBoost · imbalanced-learn (SMOTENC) · statsmodels · SHAP · LIME · Anchors · matplotlib · HTML / JavaScript (interface)
