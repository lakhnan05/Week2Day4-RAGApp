# PDF RAG Chatbot

A Streamlit app that lets you upload PDF documents and ask questions about them. The app extracts PDF text, splits it into chunks, creates embeddings with OpenAI, retrieves relevant context, and generates answers grounded in the uploaded documents. Retrieved source filenames and page numbers are shown with answers.

## Features

- Upload one or more PDF files
- Index PDF text in memory for the current session
- Retrieve relevant passages with MMR search
- Ask questions through a chat interface
- Receive answers based only on the PDF context
- View source filenames and page numbers
- Clear the chat or replace uploaded documents
- Optionally enable LangSmith tracing

## Requirements

- Python 3.10 or newer
- An OpenAI API key
- Dependencies from `requirements.txt`

## Setup

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root:

   ```dotenv
   OPENAI_API_KEY=your-openai-api-key
   ```

## Run the app

From the project root:

```powershell
streamlit run rag_app.py
```

Then open the local URL shown by Streamlit, upload one or more PDFs, and ask a question.

## Optional LangSmith tracing

Tracing can be enabled with variables in `.env`:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=your-project-name
```

Without `LANGSMITH_TRACING=true`, tracing remains disabled.

## How it works

1. PDF pages are loaded and text is extracted.
2. Page text is split into overlapping chunks.
3. `text-embedding-3-small` creates embeddings for those chunks.
4. Chunks are stored in an in-memory vector store.
5. Relevant chunks are retrieved with MMR for each question.
6. `gpt-4o-mini` answers from the retrieved context and reports matching sources.

## Project files

- `rag_app.py` - Streamlit RAG application
- `styles.css` - Application styling
- `requirements.txt` - Python dependencies
- `documents/` - Example or supporting documents
- `practice/` - Additional RAG practice applications
- `my_store/` - Local application/store data

## Notes

- Uploaded PDF data and the vector index are held in Streamlit session memory and are not intended as permanent storage.
- The app requires a readable PDF containing extractable text; scanned image-only PDFs may need OCR before use.
- Keep API keys in `.env` and do not commit secrets to source control.
