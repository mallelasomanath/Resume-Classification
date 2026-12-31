import re
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import fitz
from docx import Document

MODEL_PATH = Path(__file__).parent / "final_resume_classification_model.pkl"

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\\S+|www\\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text)
    return text.strip()

def extract_resume(uploaded_file):
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        with fitz.open(stream=data, filetype="pdf") as pdf:
            return "\\n".join(page.get_text("text") for page in pdf)
    if name.endswith(".docx"):
        import io
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text)
        return "\\n".join(parts)
    raise ValueError("Please upload a PDF or DOCX resume. Legacy .doc files are not supported by this web app.")

st.set_page_config(page_title="Resume Classification", page_icon="📄", layout="centered")
st.title("📄 Resume Classification")
st.write("Upload a resume to predict its closest matching job category.")
st.caption("Model: TF-IDF + numerical text features + tuned Linear Support Vector Machine.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Train it first with train_model.py and add final_resume_classification_model.pkl to this app folder.")
    st.code("python train_model.py --zip path/to/resume_dataset.zip")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
uploaded = st.file_uploader("Upload resume (PDF or DOCX)", type=["pdf", "docx"])
if uploaded:
    try:
        raw_text = extract_resume(uploaded)
        cleaned = clean_text(raw_text)
        if not cleaned:
            st.warning("No readable text was found. If this is a scanned PDF, run OCR before uploading.")
        else:
            row = pd.DataFrame([{
                "cleaned_text": cleaned,
                "cleaned_word_count": len(cleaned.split()),
                "cleaned_character_count": len(cleaned),
                "unique_word_count": len(set(cleaned.split()))
            }])
            if st.button("Classify Resume", type="primary"):
                prediction = model.predict(row)[0]
                st.success(f"Predicted category: **{prediction}**")
                if hasattr(model, "decision_function"):
                    scores = model.decision_function(row)
                    classes = model.classes_
                    if scores.ndim == 1:
                        scores = scores.reshape(1, -1)
                    score_df = pd.DataFrame({"Category": classes, "Decision score": scores[0]})
                    score_df = score_df.sort_values("Decision score", ascending=False)
                    st.subheader("Category decision scores")
                    st.bar_chart(score_df.set_index("Category"))
                with st.expander("View extracted resume text"):
                    st.text(raw_text[:12000])
    except Exception as exc:
        st.error(f"Could not process this file: {exc}")
st.divider()
st.caption("This tool provides a text-based category prediction, not a hiring decision or an assessment of candidate quality.")
