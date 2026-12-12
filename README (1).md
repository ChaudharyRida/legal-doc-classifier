# Federal Register Document Classifier (NLP semester project)

Dataset: https://huggingface.co/datasets/alea-institute/alea-doc-classify (CC-BY-4.0), subset `kind == "fr_doctype"`
Input column: `text` (cleaned to the passage)  |  Target column: `label` (Rule / Proposed rule / Notice)

## Run it
1. `pip install -r requirements-train.txt`
2. `python train.py`  -> prints dataset info, class distribution, missing/duplicate checks, evaluation for both models, and saves everything into `artifacts/` (model, vectorizer, confusion matrices, comparison table, metrics.json)
3. `streamlit run app.py`

## Deploy (Streamlit Community Cloud)
Push all files (including the `artifacts/` folder) to a public GitHub repo, go to share.streamlit.io, choose the repo, set the main file to `app.py`, open Advanced settings and choose Python 3.12 or 3.13 (scikit-learn 1.10.0 needs Python 3.12 or newer), and deploy. Streamlit Cloud installs `requirements.txt` only.
