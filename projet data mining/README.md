# Température en Algérie • 2015–2025

USTHB · Faculté d’informatique · IASD · M2 SII · 2026–2027

## Consulter le travail

- **Rapport_Algerie.pdf** présente les questions, les résultats et leur interprétation en dix-neuf pages.
- **Algerie_ERA5_Land.ipynb** est le carnet exécuté. Il contient les explications, le code, les tests, les tableaux et les vingt-six figures.
- **Algerie_ERA5_Land.html** permet de lire le carnet hors ligne, sans lancer Python.
- **Algerie_ERA5_Land.py** reprend le code et les commentaires du carnet dans le même ordre, avec des séparateurs de cellules pour les éditeurs Python.
- **data/** contient le NetCDF original et le contour national. **results/** contient les résultats calculés et les figures PNG.

## Retrouver les consignes de l’énoncé

| Plan du carnet | Sous-sections | Pages du rapport |
|---|---|---|
| 0. Imports et configuration | Bibliothèques, reproductibilité et chemins relatifs | 2 |
| 1. Step 1 — Data Analysis and Preprocessing | 1.1 Exploratory Data Analysis, 1.2 Data Preprocessing, 1.3 Feature Engineering | 3 à 8 |
| 2. Step 2 — Supervised Machine Learning Algorithms | 2.1 Modèles de base, 2.2 Ensembles, 2.3 Rééquilibrage, optimisation et comparaison | 9 à 13 |
| 3. Step 3 — Unsupervised Machine Learning (Clustering) | 3.1 Méthodes, 3.2 Réglage, 3.3 Application annuelle, 3.4 Comparaison et choix, 3.5 Évolution | 14 à 17 |
| Conclusion et annexes | Limites, références et 19 vérifications automatiques | 18 à 19 |

Dans JupyterLab, ouvrir la table des matières et développer le niveau des sous-sections pour afficher par exemple 1.1.1 et 1.1.2. Le HTML propose le même plan et permet de masquer le code.

## Exécuter de nouveau le carnet

Extraire l’archive avant le lancement. Depuis le répertoire contenant le carnet, sous Windows avec Python 3.13, utiliser PowerShell.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab Algerie_ERA5_Land.ipynb
~~~

Dans JupyterLab, choisir le noyau de cet environnement puis redémarrer le noyau et exécuter toutes les cellules. Pour une exécution sans interface, depuis ce même répertoire, utiliser la commande suivante.

~~~powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute Algerie_ERA5_Land.ipynb --output Verification.ipynb --ExecutePreprocessor.timeout=1800
~~~

Pour reproduire les chiffres du rapport, utiliser les versions indiquées, en particulier scikit-learn 1.8.0. Un changement de version peut modifier les scores malgré des graines identiques. Dans un éditeur, le fichier Python offre un autre accès aux mêmes cellules. Le notebook reste la version exécutée de référence.

Le traitement complet demande plusieurs minutes sur processeur. Les cellules de validation, de test et de comparaison annuelle sont les plus longues. Aucun téléchargement ni jeton n’est requis après installation. Le carnet reconstruit les fichiers de résultats de même nom. Les temps dépendent de la machine. Les calculs ont été vérifiés avec Python 3.13.3 et les versions de requirements.txt. Les valeurs à virgule flottante et les limites de groupes peuvent légèrement varier d’un environnement à l’autre. Les commentaires, le PDF et le HTML correspondent au jeu de données et à l’exécution livrés.

## Repères pour relire les données

| Fichier dans results | Utilisation |
|---|---|
| 01 à 09, dont 01b et 01c | Dictionnaire, identifiants géographiques, contrôle des cumuls, EDA et découpage temporel |
| 10 à 15 | Recherche des paramètres, comparaison de validation, temps et scores de test |
| 16_predictions_test.csv.gz | Toutes les prédictions, une par bloc et par mois cible. Codes 0 pour froide, 1 pour modérée et 2 pour chaude |
| 17 à 21 | Confusions, erreurs par groupe, importance des variables, contrôle de décembre 2025 |
| 22_profils_annuels.csv.gz | 59 642 profils de trente variables, identifiants et compteur de mois de rayonnement estimés |
| 23 à 27 | Moyennes annuelles, ACP, 172 essais de réglage, réglages retenus et 88 partitions |
| 28_etiquettes_brutes.csv.gz | Étiquettes locales à une année pour chaque méthode et représentation. −1 désigne le bruit |
| 29 à 32 | Synthèses des métriques, effet de l’ACP, contrôle de la taille du code de l’autoencodeur |
| 33_suivi_blocs.csv.gz | Groupes 1 et 2 alignés sur 2015 et variante à centres fixes, température et rayonnement |
| 34 à 39 | Profils des groupes, parts annuelles, transitions et contrôles de robustesse |
| 40_verification_enonce.csv | Vérifications calculées à la fin du carnet, avec un renvoi à la section concernée |
| 41 à 42 | Séries avant correction et indicateurs de dispersion des douze mesures |
| 43 à 45 | Rééquilibrage des six méthodes, effectifs par tirage et moyenne ± écart-type |
| 46 à 48 | Essais bayésiens, confirmation des finalistes et scores des gagnants de chaque tirage |
| 49 | Effectifs après rééquilibrage pour l’ajustement final, hors calibration |

Les expériences rapides utilisent cinq échantillons stratifiés indépendants sur les dates d’apprentissage. Les graines sont fixées dans la section 2.3.1. La première cellule d’installation est facultative et commentée pour éviter de modifier un environnement déjà prêt. Les 74 cellules de code ont été exécutées dans l’ordre avec un noyau neuf et un dossier de résultats initialement vide. Les 172 essais de réglage et les 88 partitions annuelles ont été recalculés. Les 19 vérifications de l’annexe A figurent dans le tableau 40. Les scores reflètent une nouvelle validation du protocole sur le même découpage 2024–2025 déjà étudié dans la première version.

Les CSV sont en UTF-8 et séparés par des virgules. Les fichiers .csv.gz se lisent directement avec pandas.read_csv. Pour obtenir les coordonnées d’un bloc, joindre la colonne bloc au fichier 02_grille.csv. Le calendrier de qualité 04 s’applique au mois des mesures. Dans le fichier 16, la date correspond au mois cible, décalé d’un mois.

## Périmètre et sources

La dernière observation est décembre 2025. Un bloc complet agrège quatre points sur une grille 2 × 2. Toutes les classes de température sont calculées depuis la température observée. Les cumuls de septembre 2022 à février 2024 sont remplacés par les médianes du même bloc et du même mois de 2015 à 2020. Cette estimation ne remplace pas une correction officielle. Aucune réanalyse complémentaire n’est incluse. La cellule 1.2.4 peut aussi lire des correctifs officiels au format NetCDF de flux mnth à 00 h, sur la même grille, dans data/correctifs. Les conclusions chiffrées seraient alors à réexaminer.

- [ERA5-Land, Copernicus Climate Change Service](https://doi.org/10.24381/cds.68d2bb30), données mensuelles modifiées dans les résultats, 2015–2025.
- [ECMWF, documentation et problème des cumuls](https://confluence.ecmwf.int/pages/viewpage.action?pageId=462911184).
- [Simplemaps, contour de l’Algérie](https://simplemaps.com/gis/country/dz).

Les valeurs des résultats proviennent des calculs du projet. Leurs interprétations ne représentent pas une position officielle des producteurs de données.

