# scripts/03_load_to_pinecone.py
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
if INDEX_NAME not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",  # бо ми нормалізували ембеддинги
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    print(f"Індекс '{INDEX_NAME}' створено.")

# Підключаємося до індексу
index = pc.Index(INDEX_NAME)

# Завантажуємо дані
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

# Перевірка відповідності кількості
assert len(df) == len(embeddings), "Кількість записів і ембеддингів не збігається!"

# Підготовка батчів
def chunks(iterable, size):
    for i in range(0, len(iterable), size):
        yield iterable[i:i+size]

# Формуємо та завантажуємо батчами
for batch_ids in tqdm(list(chunks(range(len(df)), BATCH_SIZE)), desc="Завантаження в Pinecone"):
    vectors = []
    for i in batch_ids:
        paper = df.iloc[i]
        vectors.append({
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": paper["id"],
                "title": paper["title"][:200],     # обмеження довжини
                "abstract": paper["abstract"][:500],
                "authors": paper["authors"][:200],
                "year": int(paper["year"]),
                "category": paper["category"]
            }
        })
    index.upsert(vectors=vectors)

# Після завантаження — перевіряємо кількість векторів
stats = index.describe_index_stats()
print(f"Усього векторів в індексі: {stats['total_vector_count']}")