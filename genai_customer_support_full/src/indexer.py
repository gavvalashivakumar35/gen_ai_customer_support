# indexer.py - builds sentence-transformer embeddings and FAISS index
import argparse, json, os, pickle
from sentence_transformers import SentenceTransformer
import numpy as np, faiss
def load_data(path):
    with open(path,'r',encoding='utf-8') as f:
        return json.load(f)
def build_index(data, model_name='all-MiniLM-L6-v2'):
    model = SentenceTransformer(model_name)
    texts = [f"Q: {d['question']}\nA: {d['answer']}" for d in data]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, texts
def save_index(index, texts, index_path, meta_path):
    os.makedirs(os.path.dirname(index_path) or '.', exist_ok=True)
    faiss.write_index(index, index_path)
    with open(meta_path, 'wb') as f:
        pickle.dump(texts, f)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--index-file', default='data/faiss.index')
    parser.add_argument('--meta-file', default='data/faiss_meta.pkl')
    args = parser.parse_args()
    data = load_data(args.data)
    index, texts = build_index(data)
    save_index(index, texts, args.index_file, args.meta_file)
    print('Index and metadata saved.')