# Resume Classification — Deployment package

## Files
- `app.py`: Streamlit user interface for PDF/DOCX resume classification.
- `train_model.py`: Rebuilds the tuned Linear SVM model from the original dataset ZIP.
- `requirements.txt`: Python dependencies.
- `final_resume_classification_model.pkl`: **Not included** because the uploaded notebook does not contain the binary model artifact. Generate it using the steps below.

## 1. Train the model
Place your original resume dataset ZIP in this folder, then run:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py --zip "your_resume_dataset.zip"
```

This creates `final_resume_classification_model.pkl` and a processed CSV.

For legacy `.doc` resumes, install LibreOffice and ensure `soffice` is on PATH. The Streamlit app accepts PDF and DOCX uploads.

## 2. Run locally
```bash
streamlit run app.py
```

## 3. Deploy to Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, and the generated `final_resume_classification_model.pkl` to a GitHub repository.
2. In Streamlit Community Cloud, choose the repository and `app.py`.
3. Deploy.

Do not commit private resumes or the original dataset to a public repository. Consider using a private repository and review Streamlit's current deployment and file-size limits.

## Important model note
The notebook reports 80 source files, 80 successful extractions, and 77 resumes after cleaning/deduplication. It reports tuned Linear SVM hold-out accuracy, precision, recall and macro F1 of 1.00, with 5-fold CV macro F1 of 1.00. This is a very small dataset and perfect scores should be independently validated on a larger, unseen dataset before real-world use. The training script refits the selected pipeline on all labelled rows for deployment; therefore its training process is not an exact reproduction of the notebook's held-out evaluation artifact.
