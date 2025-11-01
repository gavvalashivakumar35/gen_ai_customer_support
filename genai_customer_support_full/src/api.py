# FastAPI app for RAG answering
from fastapi import FastAPI
from pydantic import BaseModel
import os, pickle, faiss
from sentence_transformers import SentenceTransformer
from src.llm_client import call_llm
app = FastAPI()
INDEX_PATH = 'data/faiss.index'
META_PATH = 'data/faiss_meta.pkl'
MODEL_NAME = 'all-MiniLM-L6-v2'
class Query(BaseModel):
    question: str
    top_k: int = 3
def load_index():
    if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
        raise RuntimeError('Index not found. Run src/indexer.py first.')
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, 'rb') as f:
        texts = pickle.load(f)
    return index, texts
index, texts = None, None
encoder = None
@app.on_event('startup')
def startup_event():
    global index, texts, encoder
    index, texts = load_index()
    encoder = SentenceTransformer(MODEL_NAME)
@app.post('/answer')
async def answer(q: Query):
    global index, texts, encoder
    q_emb = encoder.encode([q.question], convert_to_numpy=True)
    D, I = index.search(q_emb, min(q.top_k, index.ntotal))
    contexts = [texts[i] for i in I[0]]
    prompt = 'You are a helpful assistant. Use the following contexts to answer the question.\n\n' + '\n---\n'.join(contexts) + f"\n\nQuestion: {q.question}\nAnswer:"
    resp = call_llm(prompt)
    return {'answer': resp, 'contexts': contexts}