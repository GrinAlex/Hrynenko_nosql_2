# scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from numpy.linalg import norm

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

# Ініціалізація Pinecone та моделі
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)

# Локальний датасет для метаданих
df = pd.read_parquet("data/arxiv_subset.parquet")
embeddings = np.load("embeddings/embeddings.npy")

# --- 1. Функція кодування запиту ---
def encode_query(query: str):
    return model.encode(query, normalize_embeddings=True)

# --- 2. Семантичний пошук у Pinecone ---
def semantic_search(query: str, top_k=TOP_K, filters=None):
    query_vec = encode_query(query).tolist()
    results = index.query(vector=query_vec, top_k=top_k, include_metadata=True, filter=filters)
    print(f"\n🔎 Запит: {query}")
    for match in results["matches"]:
        md = match["metadata"]
        print(f"- {md['title']} ({md['category']}, {md['year']})")
        print(f"  Abstract: {md['abstract'][:200]}...\n")

# --- 3. Локальне порівняння метрик ---
def local_search(query: str, top_k=TOP_K):
    query_vec = encode_query(query)
    
    # Cosine similarity
    cos_scores = cosine_similarity([query_vec], embeddings)[0]
    cos_top = np.argsort(-cos_scores)[:top_k]
    
    # Dot product
    dot_scores = embeddings @ query_vec
    dot_top = np.argsort(-dot_scores)[:top_k]
    
    # L2 distance
    l2_scores = norm(embeddings - query_vec, axis=1)
    l2_top = np.argsort(l2_scores)[:top_k]
    
    print("\n📌 Локальні результати:")
    print("Cosine similarity:")
    for i in cos_top:
        print(f"- {df.iloc[i]['title']} ({df.iloc[i]['year']})")
    print("\nDot product:")
    for i in dot_top:
        print(f"- {df.iloc[i]['title']} ({df.iloc[i]['year']})")
    print("\nL2 distance:")
    for i in l2_top:
        print(f"- {df.iloc[i]['title']} ({df.iloc[i]['year']})")

# --- Виконання прикладів ---
if __name__ == "__main__":
    # Чистий семантичний пошук
    semantic_search("teaching machines to recognize objects in pictures")

    # Фільтрація A: reinforcement learning, останні 5 років, cs.LG
    semantic_search(
        "reinforcement learning",
        filters={"year": {"$gte": 2021}, "category": {"$eq": "cs.LG"}}
    )

    # Фільтрація B: статті до 2015 року
    semantic_search(
        "machine learning",
        filters={"year": {"$lt": 2015}}
    )

    # Локальне порівняння метрик
    local_search("teaching machines to recognize objects in pictures")
