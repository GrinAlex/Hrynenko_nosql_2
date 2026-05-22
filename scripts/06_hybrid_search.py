# scripts/06_hybrid_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


# --- 1. Побудова BM25 індексу ---
corpus = (df["title"] + " " + df["abstract"]).tolist()
tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

# --- 2. Функції пошуку ---
def bm25_search(query, top_k=TOP_K):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_ids = np.argsort(-scores)[:top_k]
    return [(i, scores[i]) for i in top_ids]

def vector_search(query, top_k=TOP_K):
    q_emb = model.encode(query, normalize_embeddings=True).tolist()
    results = index.query(vector=q_emb, top_k=top_k, include_metadata=True)
    return [(int(match["id"].split("_")[-1]), match["score"]) for match in results["matches"]]

# --- 3. Reciprocal Rank Fusion ---
def rrf_fusion(bm25_results, vec_results, k=60, top_k=TOP_K):
    scores = {}
    # BM25
    for rank, (doc_id, _) in enumerate(bm25_results, start=1):
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    # Vector
    for rank, (doc_id, _) in enumerate(vec_results, start=1):
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    # Сортуємо
    fused = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    return fused

# --- 4. Демонстрація ---
def show_results(query):
    print(f"\n🔎 Запит: {query}\n")

    bm25_res = bm25_search(query)
    vec_res = vector_search(query)
    fused_res = rrf_fusion(bm25_res, vec_res)

    print("BM25 топ-5:")
    for i, score in bm25_res[:5]:
        print(f"- {df.iloc[i]['title']} ({df.iloc[i]['year']}) [score={score:.4f}]")

    print("\nVector топ-5:")
    for i, score in vec_res[:5]:
        print(f"- {df.iloc[i]['title']} ({df.iloc[i]['year']}) [score={score:.4f}]")

    print("\nHybrid (RRF) топ-5:")
    for i, score in fused_res[:5]:
        print(f"- {df.iloc[i]['title']} ({df.iloc[i]['year']}) [rrf_score={score:.4f}]")

# --- 5. Тестові запити ---
if __name__ == "__main__":
    show_results("BERT fine-tuning")
    show_results("Yann LeCun convolutional networks")
    show_results("making computers understand human emotions from text")
    