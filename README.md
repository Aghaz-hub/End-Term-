# Faculty Marks Capture – Mobile Photo Friendly

Upload phone photos or PDFs of answer-sheet cover pages, extract marks using Gemini Vision OCR, verify them beside the original photo, and export an Excel marksheet with automatic totals.

## Features

- Gemini Vision OCR for handwritten marks
- Tesseract OCR fallback when no Gemini API key is configured
- Supports part marks: Q1(a), Q1(b), etc.
- Supports question-total-only marking
- Supports half marks: 0.5, 1/2, and 1/2
- Captures Total Marks Obtained if written on the sheet
- Side-by-side photo and correction form
- Excel export with Summary, Flat Marks, and Q-wise sheets
- Automatic question and grand-total formulas

## Important

OCR output is a draft. Faculty must verify every extracted mark against the original photo before saving or exporting the Excel file.

The app does not hard-code student names, roll numbers, or marks.

## GitHub upload

Upload these files to the root of a GitHub repository:

```text
app.py
requirements.txt
packages.txt
README.md
.gitignore
.streamlit/secrets.toml.example
```

Do not upload `.streamlit/secrets.toml` or any file containing an API key.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to https://share.streamlit.io
3. Create a new app and select the repository.
4. Set the main file to `app.py`.
5. Open Manage app -> Secrets.
6. Add:

```toml
GEMINI_API_KEY = "your_real_gemini_api_key"
```

7. Deploy the app.

## Local installation

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng poppler-utils
pip install -r requirements.txt
streamlit run app.py
```

Create `.streamlit/secrets.toml` locally:

```toml
GEMINI_API_KEY = "your_real_gemini_api_key"
```

Then run:

```bash
streamlit run app.py
```

## OCR engines

| Engine | Cost | Use |
|---|---|---|
| Gemini Vision | Free tier may be available | Primary OCR for handwritten cover pages |
| Tesseract | Free, local | Offline fallback |
| GPT-4o Vision | Paid API | Optional; no free API tier |
