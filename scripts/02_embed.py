# scripts/02_embed.py
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Шлях до файлу з даними
INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"

# Завантажуємо датасет
df = pd.read_parquet(INPUT_FILE)

# Формуємо тексти у форматі "title [SEP] abstract"
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

# Завантажуємо модель
model = SentenceTransformer("allenai/specter2_base")

# Генеруємо ембеддинги
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True
)

# Виводимо статистику
print(f"Оброблено текстів: {len(embeddings)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.4f}")

# Зберігаємо у файл
os.makedirs("embeddings", exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"Ембеддинги збережено у {OUTPUT_FILE}")
