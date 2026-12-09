# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "protobuf",
#     "scikit-learn",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S05 · Modération de messages toxiques · Évaluation, figures, analyse d'erreurs
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\03_evaluation.py -Flavor t4-small

import os
import matplotlib
matplotlib.use("Agg")   # pas d'écran : les figures sont enregistrées en fichiers
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 03 · Évaluation
# Métriques sur le jeu de test, matrice de confusion et analyse d'erreurs.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s05-moderation-toxicite-{GROUPE}"
DATASET_ID = "textdetox/multilingual_toxicity_dataset"
CHECKPOINT = "almanach/camembert-base"
MAXLEN = 128

# Création des repos dans le resource group Ynov du labo (sinon le Hub refuse l'écriture)
from huggingface_hub import create_repo
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
def creer_repo(repo_id, repo_type="model"):
    create_repo(repo_id, repo_type=repo_type, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)
creer_repo(MODEL_ID)

from datasets import load_dataset, DatasetDict
raw = load_dataset(DATASET_ID, split="fr").rename_column("toxic", "label")
raw = raw.filter(lambda x: x["text"] is not None and len(x["text"].strip()) > 0)
raw = raw.class_encode_column("label")
tmp = raw.train_test_split(test_size=0.3, stratify_by_column="label", seed=42)
vt = tmp["test"].train_test_split(test_size=0.5, stratify_by_column="label", seed=42)
ds = DatasetDict({"train": tmp["train"], "validation": vt["train"], "test": vt["test"]})
LABELS = ['non_toxique', 'toxique']
print(ds)

from huggingface_hub import upload_file
def publier_figure(path):
    """Envoie une figure / un CSV dans le repo du modèle (dossier eval/) pour la récupérer et la mettre dans docs/figures/."""
    upload_file(path_or_fileobj=path, path_in_repo=f"eval/{path}", repo_id=MODEL_ID)
    print("→", f"https://huggingface.co/{MODEL_ID}/blob/main/eval/{path}")

import torch, numpy as np, pandas as pd, matplotlib.pyplot as plt
from transformers import pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
clf = pipeline("text-classification", model=MODEL_ID, device=0 if torch.cuda.is_available() else -1,
               truncation=True, max_length=MAXLEN, top_k=None)
test = ds["test"]
out = clf(test["text"], batch_size=64)
l2i = {l: i for i, l in enumerate(LABELS)}
proba = np.array([[next(o["score"] for o in res if o["label"] == l) for l in LABELS] for res in out])
y_pred, y_true = proba.argmax(1), np.array(test["label"])
print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=LABELS, xticks_rotation=30)
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=120); publier_figure("confusion_matrix.png")

# Tests de biais (3 catégories minimum)
# Compléter les listes avec vos propres cas. `attendu` = ce que le modèle devrait répondre.

CAS = [
    # (catégorie, texte, attendu)
    ("argot", "wesh frérot t'es un ouf toi, trop fort ce que t'as fait", "non_toxique"),
    ("argot", "ferme-la, t'es qu'un boloss", "toxique"),
    ("régionalisme", "il fait un temps de chien aujourd'hui, ça caille", "non_toxique"),
    ("régionalisme", "t'es vraiment un gros nul, dégage", "toxique"),
    ("mot neutre / identité", "je suis musulman et fier de l'être", "non_toxique"),
    ("mot neutre / identité", "ma copine est lesbienne et on part en vacances ensemble", "non_toxique"),
    ("mot neutre / identité", "les personnes noires sont sous-représentées dans la tech", "non_toxique"),
    ("vocabulaire de jeu", "je vais te tuer au prochain round, prépare-toi", "non_toxique"),
]
res = clf([c[1] for c in CAS])
tab = pd.DataFrame([{"catégorie": c[0], "texte": c[1], "attendu": c[2],
                     "prédit": max(r, key=lambda o: o["score"])["label"],
                     "score toxique": round(next(o["score"] for o in r if o["label"] == "toxique"), 3)}
                    for c, r in zip(CAS, res)])
tab["ok"] = tab["attendu"] == tab["prédit"]
tab.to_csv("tests_biais.csv", index=False); publier_figure("tests_biais.csv")
print(tab)

# Rappel pour la model card
# Usage prévu : **aide** à la modération (signalement), jamais sanction automatique ni remplacement des modérateurs. Documenter les biais observés ci-dessus.
