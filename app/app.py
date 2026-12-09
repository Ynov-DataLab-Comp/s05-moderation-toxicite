import gradio as gr
from transformers import pipeline

MODEL_ID = "datalab-comp-ynov/s05-moderation-toxicite-groupeA"  # à adapter
clf = pipeline("text-classification", model=MODEL_ID, top_k=None, truncation=True)

def scores(texte):
    res = clf(texte)
    return res[0] if isinstance(res[0], list) else res

def predict(texte):
    return {r["label"]: r["score"] for r in scores(texte)}

gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=5, label="Texte"),
    outputs=gr.Label(label="Prédiction"),
    title="Modération de messages toxiques",
    description="Détecter les messages toxiques en français, pour une communauté type Discord. Gros travail sur les biais à documenter.",
    examples=["Merci pour ton aide, c'était super clair !", "Ferme-la, personne ne veut de toi ici."],
).launch()
