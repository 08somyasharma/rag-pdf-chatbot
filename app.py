import streamlit as st
from PyPDF2 import PdfReader
from utils import process_docs, get_answer

# ---------- UI Title ----------
st.set_page_config(page_title="RAG PDF Chat", layout="wide")
st.title("📄 Chat with Your PDF (RAG App)")

# ---------- File Upload ----------
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

# ---------- Helper: Chunking ----------
def chunk_text(text, chunk_size=800):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

# ---------- Main Logic ----------
if uploaded_file is not None:
    
    st.success("✅ PDF uploaded successfully!")

    # Extract text
    pdf = PdfReader(uploaded_file)
    text = ""

    for page in pdf.pages:
        text += page.extract_text() or ""

    # Chunk text (important for performance)
    docs = chunk_text(text)

    # Process only once (avoid recomputation)
    if "index" not in st.session_state:
        with st.spinner("🔄 Processing PDF... please wait"):
            index, embeddings = process_docs(docs)
            st.session_state.index = index
            st.session_state.docs = docs

        st.success("✅ Processing complete! Ask your question 👇")

    # ---------- Question Input ----------
    query = st.text_input("💬 Ask a question from your PDF:")

    if query:
        with st.spinner("🤖 Generating answer..."):
            answer = get_answer(query, st.session_state.docs, st.session_state.index)
        
        st.write("### 📌 Answer:")
        st.write(answer)