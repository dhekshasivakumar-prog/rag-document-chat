import os
import streamlit as st
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Chat With Your Documents", page_icon="📚", layout="wide")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)
    if name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")
    raise ValueError("Please upload a PDF or TXT file.")

def split_into_chunks(text, chunk_size=900, overlap=150):
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def build_vector_store(chunks, model):
    vectors = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def retrieve(question, chunks, index, model, top_k=4):
    query_vector = model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
    query_vector = np.asarray(query_vector, dtype="float32")
    scores, ids = index.search(query_vector, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            results.append((chunks[int(idx)], float(score)))
    return results

def generate_answer(question, contexts, api_key):
    client = genai.Client(api_key=api_key)
    context_text = "\n\n".join(
        f"[Source {i+1}]\n{chunk}" for i, (chunk, _) in enumerate(contexts)
    )
    prompt = f"""You are a helpful document question-answering assistant.
Answer the question using only the context below.
If the answer is not present in the context, clearly say:
"I couldn't find that information in the uploaded document."
Do not invent facts. Keep the answer clear and student-friendly.

CONTEXT:
{context_text}

QUESTION:
{question}
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text or "The model did not return a text response."

st.title("📚 Chat With Your Documents")
st.caption("A Retrieval-Augmented Generation (RAG) application using embeddings, FAISS and Gemini.")

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Your key is used only for this app session. You can also add it to a .env file."
    )
    st.markdown("---")
    st.write("**Supported files:** PDF and TXT")
    st.write("**Embedding model:** all-MiniLM-L6-v2")
    st.write("**Vector database:** FAISS")

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    if st.button("Process Documents", type="primary"):
        all_chunks = []
        source_names = []
        with st.spinner("Extracting text and creating embeddings..."):
            for uploaded_file in uploaded_files:
                try:
                    raw_text = extract_text(uploaded_file)
                    chunks = split_into_chunks(raw_text)
                    if chunks:
                        all_chunks.extend(chunks)
                        source_names.extend([uploaded_file.name] * len(chunks))
                    else:
                        st.warning(f"No readable text found in {uploaded_file.name}.")
                except Exception as exc:
                    st.error(f"Could not process {uploaded_file.name}: {exc}")

            if all_chunks:
                embedding_model = load_embedding_model()
                vector_index = build_vector_store(all_chunks, embedding_model)
                st.session_state["chunks"] = all_chunks
                st.session_state["source_names"] = source_names
                st.session_state["vector_index"] = vector_index
                st.session_state["embedding_model"] = embedding_model
                st.success(f"Processed {len(uploaded_files)} file(s) into {len(all_chunks)} text chunks.")
            else:
                st.error("No text chunks were created. Check that your files contain selectable text.")

if "vector_index" in st.session_state:
    st.markdown("---")
    st.subheader("💬 Ask questions about your documents")
    question = st.text_input("Enter your question", placeholder="What are the main points in this document?")
    if st.button("Get Answer"):
        if not question.strip():
            st.warning("Please enter a question.")
        elif not api_key:
            st.error("Add your Gemini API key in the sidebar or in your .env file.")
        else:
            with st.spinner("Searching relevant content and generating an answer..."):
                try:
                    retrieved = retrieve(
                        question,
                        st.session_state["chunks"],
                        st.session_state["vector_index"],
                        st.session_state["embedding_model"]
                    )
                    answer = generate_answer(question, retrieved, api_key)
                    st.markdown("### Answer")
                    st.write(answer)
                    with st.expander("View retrieved context"):
                        for i, (chunk, score) in enumerate(retrieved, start=1):
                            st.markdown(f"**Source {i} — similarity: {score:.3f}**")
                            st.write(chunk)
                            st.caption(f"File: {st.session_state['source_names'][st.session_state['chunks'].index(chunk)]}")
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")
else:
    st.info("Upload one or more PDF/TXT files and click **Process Documents** to get started.")

st.markdown("---")
st.caption("Built as a learning project to demonstrate the RAG pipeline: Document → Chunking → Embeddings → Vector DB → Retrieval → LLM → Answer.")
