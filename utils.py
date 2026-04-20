from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# Load models
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
generator = pipeline("text-generation", model="google/flan-t5-large")

def process_docs(text_chunks):
    embeddings = embed_model.encode(text_chunks)
    
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    
    return index, embeddings

def get_answer(query, docs, index):
    q_embed = embed_model.encode([query])
    
    D, I = index.search(np.array(q_embed), k=3)
    
    context = " ".join([docs[i] for i in I[0]])
    context = context.replace("\n", " ").strip()
    
    prompt = f"""
You are a smart and helpful assistant.

Carefully understand the user's question and the provided context.

If the question asks for:
- a summary → give a clear overall summary
- a specific detail → answer precisely
- an explanation → explain clearly

Always respond in complete, natural sentences.

Context:
{context}

Question:
{query}

Answer:
"""
    
    result = generator(prompt, max_length=60)
    
    return result[0]['generated_text']