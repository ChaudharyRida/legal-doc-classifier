import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text

ART = Path(__file__).parent / "artifacts"

st.set_page_config(page_title="Legal Document Classifier", page_icon="⚖️")


@st.cache_resource
def load_artifacts():
    model = joblib.load(ART / "best_model.joblib")
    vec = joblib.load(ART / "tfidf_vectorizer.joblib")
    meta = json.loads((ART / "metrics.json").read_text())
    return model, vec, meta


model, vec, meta = load_artifacts()

EXAMPLES = {
    "Rule": "SUMMARY: This final rule amends the regulations to revise reporting requirements. "
            "This rule is effective on January 1, 2025.",
    "Proposed rule": "SUMMARY: The agency is proposing to amend its regulations. Comments must be "
                     "received on or before the date listed below.",
    "Notice": "SUMMARY: This notice announces a public meeting of the advisory committee and "
              "invites members of the public to attend.",
}

st.title("⚖️ Federal Register Document Classifier")
st.write("Paste an excerpt from a Federal Register document and the model will predict whether it "
         "is a **Rule**, a **Proposed rule** or a **Notice**.")

with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {meta['best_model']}")
    st.write(f"**Features:** TF-IDF (1-2 word n-grams)")
    st.write(f"**Training data:** {meta['n_samples']} documents (ALEA Document Classification, "
             f"`{meta['task']}`)")
    st.write(f"**Test accuracy:** {meta['best_metrics']['accuracy']:.1%}")
    st.write(f"**Test macro F1:** {meta['best_metrics']['f1_macro']:.1%}")

st.subheader("Try an example")
cols = st.columns(3)
for col, (name, txt) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state["text"] = txt

text = st.text_area("Document excerpt", key="text", height=200,
                    placeholder="Paste a Federal Register excerpt here...")

if st.button("Classify", type="primary"):
    cleaned = clean_text(text)
    if len(cleaned.split()) < 3:
        st.warning("Please enter a longer passage (at least a sentence).")
    else:
        X = vec.transform([cleaned])
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        st.success(f"Predicted category: **{pred}**")
        st.subheader("Confidence scores")
        probs = pd.Series(proba, index=model.classes_).sort_values(ascending=False)
        for label, p in probs.items():
            st.write(f"{label} - {p:.1%}")
            st.progress(float(p))
