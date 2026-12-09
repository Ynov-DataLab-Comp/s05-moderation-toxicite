# Cahier des charges · S05 Modération de messages toxiques

- **Groupe** :
- **Membres** :
- **Validé par le directeur de labo le** :

## Contexte
Une communauté en ligne veut aider ses modérateurs en signalant automatiquement les messages problématiques.

## Objectif
Fine-tuner un modèle qui détecte les messages toxiques en français.

## Périmètre
| Dans le périmètre | Hors périmètre |
|---|---|
| Classification toxique / non toxique, analyse des biais, démo Gradio | Sanction automatique, intégration en bot |

## Données
Dataset `textdetox/multilingual_toxicity_dataset` (Hub, licence openrail++), split `fr` : 5 000 messages, colonnes `text` et `toxic` (0/1). Un seul split à découper.

## Solution technique
| | |
|---|---|
| Modèle de base | `almanach/camembert-base` |
| Techniques | Trainer |
| Métrique | F1 macro, analyse des biais |
| Démo | Space Gradio |

## Critères de réussite
- [ ] F1 macro ≥ 0,80
- [ ] Section biais avec au moins 3 cas testés (argot, régionalismes, mots neutres mal classés)

## Découpage
| Demi-journée | Contenu |
|---|---|
| 1 | Analyse du sujet et validation du cahier des charges, extraction de la partie FR, nettoyage, premier fine-tuning |
| 2 | Évaluation, tests de biais, model card détaillée, publication et Space, REX et mémoire technique |

## Points d'attention
- Contenu sensible : la model card doit être très claire sur les limites et l'usage prévu (aide à la modération, pas remplacement des modérateurs).

## Répartition des rôles
| Membre | Rôle principal | Notebook / fichier |
|---|---|---|
| | | |
| | | |
| | | |
