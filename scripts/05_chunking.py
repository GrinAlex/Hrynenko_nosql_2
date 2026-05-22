# scripts/05_chunking.py
import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

# 1. Вибираємо 30 найдовших анотацій
df.loc[:, "abstract_len"] = df["abstract"].apply(lambda x: len(x.split()))
longest = df.nlargest(30, "abstract_len")

BATCH_SIZE = 100

# --- Fixed-size chunking ---
def fixed_chunk(text, size=200, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i+size])
        if chunk:
            chunks.append(chunk)
    return chunks

# --- Semantic chunking ---
def semantic_chunk(text, max_words=200):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks, current = [], []
    count = 0
    for sent in sentences:
        words = sent.split()
        if count + len(words) > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.extend(words)
        count += len(words)
    if current:
        chunks.append(" ".join(current))
    return chunks

# --- Створюємо індекси ---
for idx_name in ["arxiv-chunks-fixed", "arxiv-chunks-semantic"]:
    if idx_name not in [i["name"] for i in pc.list_indexes()]:
        pc.create_index(
            name=idx_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        print(f"Індекс {idx_name} створено.")

index_fixed = pc.Index("arxiv-chunks-fixed")
index_semantic = pc.Index("arxiv-chunks-semantic")

# --- Генеруємо ембеддинги та завантажуємо ---
def process_and_upload(df, chunk_func, index, label):
    vectors = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc=f"{label}"):
        chunks = chunk_func(row["abstract"])
        for j, chunk in enumerate(chunks):
            emb = model.encode(chunk, normalize_embeddings=True).tolist()
            vectors.append({
                "id": f"{row['id']}_chunk{j}",
                "values": emb,
                "metadata": {
                    "arxiv_id": row["id"],
                    "title": row["title"],
                    "chunk_text": chunk[:300],
                    "chunk_num": j,
                    "year": int(row["year"]),
                    "category": row["category"]
                }
            })
            if len(vectors) >= BATCH_SIZE:
                index.upsert(vectors=vectors)
                vectors = []
    if vectors:
        index.upsert(vectors=vectors)

process_and_upload(longest, fixed_chunk, index_fixed, "Fixed")
process_and_upload(longest, semantic_chunk, index_semantic, "Semantic")

print("✅ Чанки завантажено у Pinecone")
