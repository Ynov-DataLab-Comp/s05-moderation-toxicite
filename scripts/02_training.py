# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "numpy",
#     "protobuf",
#     "scikit-learn",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S05 · Modération de messages toxiques · Fine-tuning + publication du modèle
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\02_training.py -Flavor t4-small

import os

# 02 · Fine-tuning
# Fine-tuning de `almanach/camembert-base` avec le Trainer, puis publication sur le Hub.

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

from transformers import AutoTokenizer, DataCollatorWithPadding
tok = AutoTokenizer.from_pretrained(CHECKPOINT)
ds_tok = ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAXLEN), batched=True)

import numpy as np, torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

model = AutoModelForSequenceClassification.from_pretrained(
    CHECKPOINT, num_labels=len(LABELS),
    id2label={i: l for i, l in enumerate(LABELS)}, label2id={l: i for i, l in enumerate(LABELS)})

def metrics(p):
    y_pred, y = np.argmax(p.predictions, 1), p.label_ids
    return {"accuracy": accuracy_score(y, y_pred),
            "f1": f1_score(y, y_pred, average="macro"),
            "precision": precision_score(y, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y, y_pred, average="macro", zero_division=0)}

args = TrainingArguments(
    output_dir="outputs", per_device_train_batch_size=16, per_device_eval_batch_size=64,
    num_train_epochs=3, learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.1,
    fp16=torch.cuda.is_available(), eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="f1",
    push_to_hub=True, hub_model_id=MODEL_ID, report_to="none")

trainer = Trainer(model=model, args=args, train_dataset=ds_tok["train"], eval_dataset=ds_tok["validation"],
                  processing_class=tok, data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)

trainer.train()

print(trainer.evaluate(ds_tok["test"], metric_key_prefix="test"))

# Publication
# Puis compléter la model card sur le Hub : usage prévu, données, résultats, **limites**.

trainer.push_to_hub(finetuned_from=CHECKPOINT, tasks="text-classification", language="fr")
print("https://huggingface.co/" + MODEL_ID)

# Journal des essais
# | Essai | epochs | lr | batch | MAXLEN | f1 val | f1 test | remarque |
# |---|---|---|---|---|---|---|---|
# | 1 | 3 | 2e-5 | 16 | | | | |
