# Solitreo-HTR

Reconnaissance d'écriture manuscrite pour le **solitreo**, l'écriture cursive hébraïque utilisée pour noter le judéo-espagnol (ladino) jusqu'au milieu du XXe siècle.

Le modèle lit une ligne de manuscrit en solitreo et donne directement le texte en **ladino translittéré**, en alphabet latin.

> **Projet en cours de développement.** Le modèle continue d'être amélioré au fil des nouvelles lignes validées : les résultats, le code et l'organisation du dépôt peuvent encore évoluer.

## Sommaire

1. [Contexte](#contexte)
2. [Pourquoi c'est difficile](#pourquoi-cest-difficile)
3. [Exemples](#exemples)
4. [Fonctionnement](#fonctionnement)
5. [Modèle](#modèle)
6. [Données](#données)
7. [Entraînement](#entraînement)
8. [Modèle de langue](#modèle-de-langue)
9. [Évaluation](#évaluation)
10. [Installation](#installation)
11. [Utilisation](#utilisation)
12. [Organisation du dépôt](#organisation-du-dépôt)
13. [Limites](#limites)
14. [Pistes d'amélioration](#pistes-damélioration)

## Contexte

Le solitreo a été l'écriture manuscrite courante des communautés judéo-espagnoles de l'Empire ottoman et des Balkans. À Salonique (Thessalonique), il servait pour les registres du tribunal rabbinique, les certificats du Grand Rabbinat, la correspondance, les recensements et les écrits personnels.

Aujourd'hui, presque plus personne ne sait le lire, et **aucun logiciel d'OCR ou de reconnaissance d'écriture ne le prend en charge**. Des milliers de pages d'archives restent donc impossibles à rechercher automatiquement, alors qu'elles contiennent des noms, des filiations, des dates et des adresses précieux pour l'histoire des familles.

Ce projet fournit un premier outil de lecture automatique, entraîné à partir de lignes transcrites et vérifiées à la main.

## Pourquoi c'est difficile

- **Presque aucune donnée.** Il n'existe aucun jeu de données public de solitreo. Chaque ligne d'entraînement a dû être transcrite et vérifiée à la main, ou alignée automatiquement puis filtrée.
- **Une écriture cursive de droite à gauche**, avec des lettres liées, beaucoup de lettres qui se ressemblent et des abréviations fréquentes, comme `n'` pour *ben* (« fils de »).
- **Pas d'orthographe fixe.** Le ladino s'écrivait selon la prononciation : un même mot apparaît sous plusieurs formes. Le modèle doit en plus produire une translittération latine, et non les lettres hébraïques.
- **L'état des archives** : encre pâlie, filigranes, tampons, formulaires imprimés remplis à la main, et une grande variété de mains.
- **Les noms propres et les chiffres** sont la partie la plus utile pour la généalogie, mais aussi la moins prévisible d'une ligne.

## Exemples

Toutes les lignes ci-dessous ont été **tenues à l'écart de l'entraînement** : le modèle ne les avait jamais vues. La lecture du modèle, avec le modèle de langue, est comparée à la lecture validée à la main.

| Ligne | Lecture du modèle | Lecture validée |
|---|---|---|
| ![](examples/letter_1936_line10.png) | la dechizyon ke vienesh de tomar no siendo del todo satisfazyente mos vimos en | la dezizyon ke vienesh de tomar no syendo del todo satisfazyente mos vimos en |
| ![](examples/letter_1936_line22.png) | por la komision de los 5 | por la komisyon de los 5 |
| ![](examples/certificate_line08.png) | en sea de kualo el prezente sertifikar le es | en vista de kualo el prezente sertifikato le es |
| ![](examples/akto_1941_line01.png) | Rikula ija de Avraam alto i de | Rikula ija de Avraam Eliaou Levi i de |
| ![](examples/letter_1936_date.png) | Saloniko el 30 marso 36 | Saloniko el 20 Marso 1936 |
| ![](examples/letter_1936_line15.png) | rev dikasionos ke son los siguentos | reivindikasyones ke son las sigyentes |

Les tournures courantes sont bien lues. Les erreurs restantes portent surtout sur les noms propres, les mots rares et les chiffres.

## Fonctionnement

```mermaid
flowchart LR
    A[Image d'une ligne<br/>96 px de haut] --> B[Réseau PP-OCRv6 small<br/>convolutions + bloc SVTR]
    B --> C[Probabilités par colonne<br/>69 caractères + blanc CTC]
    C --> D[Recherche en faisceau<br/>guidée par un modèle de langue d'ordre 6]
    D --> E[Reclassement<br/>modèle de langue d'ordre 8]
    E --> F[Texte ladino<br/>en alphabet latin]
```

1. L'image de la ligne est convertie en niveaux de gris et ramenée à une hauteur de 96 pixels.
2. Le réseau découpe la ligne en fines colonnes et donne, pour chacune, la probabilité de chaque caractère latin ou du « blanc » CTC (aucun caractère).
3. Une recherche en faisceau construit les lectures les plus probables, en tenant compte à la fois de l'image et d'un modèle de langue ladino.
4. Les meilleures lectures sont reclassées avec un second modèle de langue, qui regarde un contexte plus long, et la meilleure est retenue.
5. Les abréviations courantes sont développées : `n'` devient `Ben`.

Le réseau produit directement des lettres latines : il n'y a pas d'étape intermédiaire en lettres hébraïques. Le sens de lecture de droite à gauche est géré en stockant les étiquettes à l'envers, selon la convention de Kraken, puis en retournant le texte obtenu.

## Modèle

| Élément | Détail |
|---|---|
| Cadre | [Kraken](https://kraken.re) 7.1, sur PyTorch |
| Architecture | PP-OCRv6, variante *small* : blocs de convolutions en profondeur reparamétrées avec squeeze-and-excitation, puis un bloc SVTR (convolution locale et couche transformer), puis une couche linéaire de sortie CTC |
| Paramètres | 3,05 millions |
| Entrée | ligne en niveaux de gris, hauteur ramenée à 96 pixels |
| Sortie | 69 classes : lettres latines, chiffres, ponctuation, plus le blanc CTC |
| Fonction de coût | CTC (Connectionist Temporal Classification) |
| Matériel | une carte GTX 1660 (6 Go), sous WSL2 |

La fonction de coût CTC permet d'apprendre à partir de lignes entières, sans avoir à indiquer la position de chaque lettre dans l'image.

## Données

| Ensemble | Lignes | Provenance |
|---|---|---|
| Corpus de base | environ 5 500, après mise en quarantaine | lignes transcrites à la main : actes du tribunal rabbinique de Salonique (1919), actes de mariage, marges d'un recensement, autres documents communautaires |
| Mémoires de Sa'adi Besalel a-Levi | 2 931 gardées sur 4 928 | **alignées automatiquement** : la transcription de chaque page est répartie sur les lignes découpées par un alignement CTC en programmation dynamique, puis filtrée (écart de longueur, lignes trop courtes, notes, passages en hébreu) |
| Certificats du Grand Rabbinat (« Akto », 1941) | 124 | validées à la main, orthographe harmonisée à l'aide d'un dictionnaire ladino de 56 000 mots |
| Chiffres et dates | lot dédié | âges, jours et années, peu présents dans le corpus de base |

Chaque nouvelle ligne est découpée deux fois (coupe serrée et coupe large), et chaque coupe est complétée par trois copies augmentées.

Jeux de test, jamais utilisés pour l'entraînement ni pour le modèle de langue :
- 436 lignes d'actes historiques ;
- 11 lignes des archives JCT ;
- des lignes de recensement ;
- des folios des mémoires de Sa'adi mis de côté ;
- 11 lignes tirées de deux certificats Akto complets, jamais vus.

Les images d'archives ayant servi à l'entraînement ne sont pas publiées dans ce dépôt.

## Entraînement

Le modèle est affiné par étapes successives. Chaque étape part du meilleur modèle précédent :

- taux d'apprentissage de 2e-5, 2 époques, lots de 4 lignes ;
- normalisation par lots (BatchNorm) figée, pour ne pas dérégler le réseau avec de si petits lots ;
- **rejeu de tous les ensembles précédents** à chaque étape (1 500 lignes du corpus de base, 1 500 lignes de Sa'adi, le lot de chiffres et les actes déjà appris), pour éviter que le modèle oublie ce qu'il savait ;
- un nouveau modèle ne remplace l'ancien que s'il progresse sur les jeux de test sans régresser sur les autres.

## Modèle de langue

Le modèle de langue aide à choisir entre des lectures proches. Il est fait de deux modèles de caractères (n-grammes) : l'un d'ordre 6 pour la recherche, l'autre d'ordre 8 pour le choix final. Leurs probabilités sont lissées par repli sur les contextes plus courts.

Ils sont appris sur `data/language_corpus.txt`, qui contient :
- toutes les transcriptions validées, sauf les lignes de test ;
- le texte de Sa'adi, compté 3 fois, et les lignes Akto, comptées 6 fois ;
- 4 542 phrases types construites avec des prénoms, des noms de famille, des métiers et des rues de Salonique, pour que les noms soient écrits de façon plausible.

Réglages du décodage :
- faisceau de 40 hypothèses, avec les 10 caractères les plus probables par colonne ;
- pendant la recherche : score = image + 0,60 × langue + 0,20 × longueur ;
- pour le choix final : score = image + 0,65 × langue + 0,50 × longueur.

## Évaluation

La mesure utilisée est la **précision par caractère**, égale à 1 − CER : le nombre de corrections nécessaires (distance d'édition), divisé par la longueur de la lecture validée, donne le taux d'erreur. Elle est calculée uniquement sur des lignes tenues à l'écart. Les scores sur les lignes d'entraînement ne sont jamais donnés, car ils ne disent rien de la capacité à lire de nouveaux documents.

| Jeu de test | Précision |
|---|---|
| Nouveaux certificats du Grand Rabbinat (jamais vus), réseau seul | 80,9 % |
| Mêmes certificats, avec le modèle de langue | **86,7 %** |
| Actes historiques du tribunal rabbinique | 88,4 % |
| Lignes des archives JCT | 85,8 % |
| Lignes de recensement | 83,8 % |
| Mémoires de Sa'adi Besalel a-Levi (folios mis de côté) | 91,5 % |

Sur les certificats jamais vus, la précision est passée de 75,6 % à 80,9 % grâce à l'affinage, puis à 86,7 % une fois les lignes validées ajoutées au modèle de langue.

### Audit des données

Un audit de la méthode d'entraînement a changé la façon de mesurer les résultats :
- le jeu de validation avait été tiré **du jeu d'entraînement**, son score ne voulait donc rien dire. Il a été remplacé par des documents jamais vus ;
- **65 paires erronées** (mauvaise coupe ou mauvais texte) ont été mises en quarantaine ;
- un jeu d'évaluation faisait aussi partie des données de rejeu : il a été écarté des mesures ;
- le taux d'apprentissage d'origine (5e-6) était trop faible : les poids ne bougeaient presque pas.

### Ce qui n'a pas marché

| Essai | Résultat |
|---|---|
| Affinage sans rejouer *tous* les ensembles précédents | Sa'adi −2,2 points, acte jamais vu −2,6 points : le modèle oublie |
| Ajout de 1 073 cases de recensement | aucun gain, acte jamais vu −3 points, JCT −1 point |
| Moyenne pondérée des anciens et des nouveaux poids (15 à 50 %) | jamais meilleure que l'affinage complet |
| Une seule époque sur deux nouveaux actes, avec peu de rejeu | gain seulement sur des lignes proches de l'entraînement |

Leçon principale : avec si peu de données, **ajouter les lignes validées au modèle de langue rapporte autant que réentraîner le réseau**, sans aucun coût d'entraînement.

## Installation

Sous Linux ou WSL2, avec Python 3.11 :

```bash
git clone https://github.com/benadond/Solitreo-HTR.git
cd Solitreo-HTR
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Une carte graphique CUDA est utilisée automatiquement si elle est disponible. Le modèle fonctionne aussi sur processeur, plus lentement.

## Utilisation

Les images doivent contenir **une seule ligne**, découpée et à peu près horizontale. Le découpage d'une page en lignes n'est pas inclus.

En ligne de commande :

```bash
python read.py ligne.png                 # avec le modèle de langue (recommandé)
python read.py lignes/*.png              # plusieurs lignes, une par ligne de sortie
python read.py ligne.png --no-lm         # sans modèle de langue
python read.py ligne.png --raw           # garde les abréviations (n' au lieu de Ben)
python read.py ligne.png --cpu           # force le processeur
```

Pour essayer sur les exemples fournis :

```bash
python read.py examples/*.png
```

En Python :

```python
from solitreo import SolitreoReader

lecteur = SolitreoReader()
print(lecteur.read("ligne.png"))
```

Le modèle n'est chargé qu'une fois : on peut ensuite appeler `read()` sur autant de lignes que nécessaire.

## Organisation du dépôt

```text
read.py                       commande de lecture
solitreo/reader.py            chargement du modèle et lecture d'une ligne
solitreo/decoder.py           recherche en faisceau CTC et alignement des caractères
solitreo/language_model.py    modèles de langue et décodage guidé
models/solitreo.safetensors   poids du modèle (Kraken)
data/language_corpus.txt      texte ladino du modèle de langue (stocké à l'envers, convention Kraken)
examples/                     lignes d'exemple
```

## Limites

- Les lignes doivent être découpées à l'avance. Pour des pages entières, le découpeur `blla` de Kraken peut servir.
- La précision baisse sur les scans très pâlis et les écritures très irrégulières.
- Les noms propres, les mots rares et les chiffres concentrent la plupart des erreurs. Le résultat est une aide à la lecture : il faut toujours vérifier les noms, les dates et les nombres sur l'image.

## Pistes d'amélioration

- Ajouter un découpage automatique des pages en lignes, adapté aux registres de Salonique.
- Agrandir le jeu de lignes validées, en priorité avec de nouvelles mains et des documents de types variés.
- Lire chaque ligne avec plusieurs découpes et combiner les résultats par vote.
- Contraindre la lecture des noms propres avec des listes de prénoms et de patronymes attestés à Salonique.

## Licence

Code sous licence MIT (voir `LICENSE`).

## Auteur

David Benadon
