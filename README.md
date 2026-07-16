# 📄 RAG PDF Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload a PDF and ask questions about its contents using semantic search and Google Gemini.

## Features

- 📂 Upload PDF documents
- 🔍 Semantic document search using ChromaDB
- 🤖 AI-powered question answering
- 📚 SentenceTransformer embeddings
- ⚡ Fast retrieval with Retrieval-Augmented Generation (RAG)

## Technologies Used

- Python
- Google Gemini API
- ChromaDB
- Sentence Transformers
- PyPDF
- Gradio

## Installation

Clone the repository:

```bash
git clone https://github.com/fazilaanjum/RAG-PDF-Chatbot.git
cd RAG-PDF-Chatbot
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your API key:

```bash
export GEMINI_API_KEY=YOUR_API_KEY
```

Run:

```bash
python app.py
```

## How It Works

1. Upload a PDF.
2. Text is extracted.
3. The document is split into chunks.
4. Chunks are converted into embeddings.
5. ChromaDB stores the embeddings.
6. User questions are matched to relevant chunks.
7. Gemini generates answers using retrieved context.

## Project Structure

```
RAG-PDF-Chatbot/
│── app.py
│── requirements.txt
│── README.md
│── .gitignore
```

## Future Improvements

- Multi-document support
- Persistent vector database
- Page citations
- Streaming responses
- Better chunking strategies

## License

Educational project.
