import os
import uuid

import gradio as gr
import chromadb
import google.generativeai as genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------
# Configure Gemini
# ---------------------------------------
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

llm = genai.GenerativeModel("gemini-2.5-flash")

# ---------------------------------------
# Load embedding model
# ---------------------------------------
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!")

# ---------------------------------------
# ChromaDB
# ---------------------------------------
client = chromadb.Client()
COLLECTION_NAME = "rag_docs"

collection = client.get_or_create_collection(COLLECTION_NAME)


# ---------------------------------------
# PDF Extraction
# ---------------------------------------
def extract_text(pdf):
    reader = PdfReader(pdf.name)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text.strip()


# ---------------------------------------
# Chunking with overlap
# ---------------------------------------
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


# ---------------------------------------
# Upload & Index
# ---------------------------------------
def upload_pdf(pdf):
    global collection

    if pdf is None:
        return "Please upload a PDF first."

    text = extract_text(pdf)

    if not text:
        return "No readable text found in the PDF."

    chunks = chunk_text(text)

    embeddings = embedder.encode(chunks).tolist()

    # Reset collection
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(COLLECTION_NAME)

    collection.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        documents=chunks,
        embeddings=embeddings,
    )

    return f"✅ PDF indexed successfully! ({len(chunks)} chunks)"


# ---------------------------------------
# Ask Question
# ---------------------------------------
def ask(question):
    global collection

    if not question.strip():
        return "Please enter a question."

    if collection.count() == 0:
        return "Please upload and index a PDF first."

    query_embedding = embedder.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
    )

    context = "\n\n".join(results["documents"][0])

    prompt = f"""
You are a PDF question-answering assistant.

Answer ONLY using the context below.

If the answer is not present in the context, reply exactly:

"I couldn't find the answer in the document."

Context:
{context}

Question:
{question}
"""

    try:
        response = llm.generate_content(prompt)
        return response.text

    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------
# UI
# ---------------------------------------
with gr.Blocks(title="RAG PDF Chatbot") as demo:

    gr.Markdown("# 📄 RAG PDF Chatbot")
    gr.Markdown("Upload a PDF and ask questions about it.")

    pdf = gr.File(
        label="Upload PDF",
        file_types=[".pdf"]
    )

    upload_button = gr.Button("📥 Index PDF")

    status = gr.Textbox(
        label="Status",
        interactive=False
    )

    upload_button.click(
        fn=upload_pdf,
        inputs=pdf,
        outputs=status,
    )

    question = gr.Textbox(
        label="Ask a Question",
        placeholder="Type your question..."
    )

    ask_button = gr.Button("💬 Ask")

    answer = gr.Textbox(
        label="Answer",
        lines=10
    )

    ask_button.click(
        fn=ask,
        inputs=question,
        outputs=answer,
    )

demo.launch()
