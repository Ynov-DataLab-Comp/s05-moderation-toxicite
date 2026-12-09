# S05 · Modération de messages toxiques

Datalab Comp. · YLabs Ynov · Projet Hugging Face n°05

Détecter les messages toxiques en français, pour une communauté type Discord. Gros travail sur les biais à documenter.

| Tâche ML | Durée | Difficulté | Modèle de base | Métrique |
|---|---|---|---|---|
| Classification | 8 h (2 demi-journées) | Moyen | `almanach/camembert-base` | F1 macro, analyse des biais |

## Liens du projet (à compléter)
| | Lien |
|---|---|
| Modèle | https://huggingface.co/datalab-comp-ynov/s05-moderation-toxicite-groupeA |
| Dataset | https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset |
| Space | https://huggingface.co/spaces/datalab-comp-ynov/s05-moderation-toxicite-groupeA-demo |

## Démarrer
1. Sur GitHub : **Use this template** > owner `Ynov-DataLab-Comp` > nom `s05-moderation-toxicite-<groupe>`
2. Cloner le repo, puis dans le dossier : `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
3. `code .` > ouvrir un notebook > **Select Kernel** > **Colab** > **New Colab Server** > **GPU T4**
4. Remplir la cellule de config (`HF_ORG`, `GROUPE`) en haut de chaque notebook
5. Dupliquer le "Modèle de projet" dans Notion et y coller le lien de ce repo

## Organisation
```
notebooks/    01_exploration · 02_training · 03_evaluation
app/          Space Gradio (app.py, requirements.txt, README du Space)
docs/         cahier des charges, analyse, REX, mémoire, figures/
```

## Avancement
### Demi-journée 1
- [ ] Cahier des charges validé
- [ ] Extraction FR + nettoyage (01)
- [ ] Premier fine-tuning (02)

### Demi-journée 2
- [ ] Évaluation F1 macro (03)
- [ ] Tests de biais (3 catégories minimum)
- [ ] Model card détaillée (usage prévu, limites)
- [ ] Space publié
- [ ] REX + mémoire

## Règles Git du groupe
- 1 issue par tâche, 1 branche par tâche (`feat/...`), PR relue par un autre membre avant merge
- 1 notebook = 1 personne à la fois (un `.ipynb` modifié à deux = conflit JSON)
- Les sorties des notebooks sont nettoyées au commit (nbstripout, installé par `setup.ps1`)
- Poids des modèles et gros fichiers de données : sur le Hub, jamais sur Git
- Le runtime Colab ne voit pas les fichiers du PC : passer par le Hub ou par GitHub

## Livrables
1. Cahier des charges validé par le directeur de labo (`docs/cahier_des_charges.md`)
2. Analyse du sujet (`docs/analyse.md`)
3. Réalisation : dataset, notebooks reproductibles, modèle publié sur le Hub avec sa model card
4. REX (`docs/rex.md`)
5. Mémoire technique, 5 à 10 pages (`docs/memoire_technique.md`)

Rendu : fin de la 2e demi-journée. Renseigner les liens du dataset, du modèle et du Space dans la fiche projet Notion.
