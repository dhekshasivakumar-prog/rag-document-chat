# Chat With Your Documents — RAG Project

A beginner-friendly Retrieval-Augmented Generation (RAG) application. Upload PDF/TXT files, create text chunks, convert them into embeddings, store vectors in FAISS, retrieve relevant passages, and generate grounded answers with Gemini.

## Features
- Upload multiple PDF and TXT documents
- Extract document text
- Split text into overlapping chunks
- Generate embeddings with `all-MiniLM-L6-v2`
- Store and search vectors using FAISS
- Retrieve relevant chunks for a question
- Generate answers with Gemini
- Display retrieved context for transparency

## Tech stack
- Python
- Streamlit
- Sentence Transformers
- FAISS
- Google Gemini API
- PyPDF

## Requirements
- Python 3.10 or 3.11 recommended
- Internet connection for first-time package/model downloads
- Gemini API key

## Run in VS Code

1. Extract the ZIP file.
2. Open the extracted `rag_document_chat` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment:

   **Windows**
   ```bash
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```

5. Install packages:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Create a Gemini API key from Google AI Studio:
   https://aistudio.google.com/apikey

7. Copy `.env.example` and rename the copy to `.env`. Add your key:
   ```env
   GEMINI_API_KEY=your_actual_key
   ```

   Alternatively, paste the key into the app's sidebar when it runs.

8. Start the app:
   ```bash
   streamlit run app.py
   ```

9. The app opens in your browser. Upload PDF/TXT files, click **Process Documents**, then ask a question.

## Upload to GitHub

1. Sign in at https://github.com
2. Create a new repository, for example `rag-document-chat`.
3. In VS Code, open the project folder.
4. Make sure `.env` is not uploaded. `.gitignore` already excludes it.
5. Open Source Control in VS Code, initialize the repository if prompted, stage the project files, commit, and publish/push to GitHub.

You can also use the terminal:

```bash
git init
git add .
git commit -m "Add RAG document chat project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/rag-document-chat.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## RAG workflow

```text
PDF / TXT Upload
       |
       v
Text Extraction
       |
       v
Text Chunking
       |
       v
Embedding Generation
       |
       v
FAISS Vector Index
       |
       v
Semantic Retrieval
       |
       v
Gemini LLM
       |
       v
Document-grounded Answer
```

## Important notes
- Scanned/image-only PDFs may not contain selectable text. This starter project does not include OCR.
- Do not upload private or confidential documents.
- Never commit your `.env` file or share your API key.
- This is a learning/demo project. Review and test it before presenting or submitting it.
