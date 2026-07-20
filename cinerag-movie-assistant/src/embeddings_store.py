"""
embeddings_store.py
=====================
CineRAG - Adım 3: Embedding Üretimi + ChromaDB

Öğrenme hedefi: Normalde bu adımda sentence-transformers gibi bir nöral
model kullanılır (anlamsal/semantic benzerlik yakalar). Bizim sandbox'ımız
HuggingFace'e erişemediği için TF-IDF + SVD (Latent Semantic Analysis)
kullanıyoruz:

  TF-IDF -> her kelimeye, ne kadar SIK ve ne kadar AYIRT EDİCİ olduğuna
            göre bir ağırlık verir
  SVD     -> TF-IDF'in ürettiği ÇOK SEYREK, ÇOK BOYUTLU vektörü YOĞUN,
            DÜŞÜK BOYUTLU bir uzaya indirger - kelimelerin birlikte
            geçme örüntülerini yakalayarak KISMİ bir "anlam" çıkarımı
            yapar (tam nöral embedding kadar güçlü değil, ama sıfır
            maliyetli ve tamamen yerel).

Bu modül PLUGGABLE (takılabilir) tasarlandı: internet olan bir ortamda
tek satırla sentence-transformers'a geçilebilir (bkz. docstring).
"""

import joblib
import numpy as np
import pandas as pd
import chromadb
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHROMA_PATH = Path(__file__).resolve().parent.parent / "chroma_db"
VECTORIZER_PATH = DATA_DIR / "tfidf_svd_pipeline.joblib"

EMBEDDING_DIM = 300


def fit_embedding_pipeline(texts: list) -> tuple:
    """
    TF-IDF + SVD pipeline'ını eğitir.

    UPGRADE PATH: İnternet erişimin varsa, bu fonksiyonu şununla
    değiştirebilirsin:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        embeddings = model.encode(texts)
    Bu, gerçek anlamsal benzerlik yakalar VE çok dilli çalışır (Türkçe
    sorgu ile İngilizce metni DOĞRUDAN eşleştirebilir).
    """
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english", min_df=2)
    tfidf_matrix = tfidf.fit_transform(texts)

    svd = TruncatedSVD(n_components=EMBEDDING_DIM, random_state=42)
    dense_embeddings = svd.fit_transform(tfidf_matrix)

    explained_var = svd.explained_variance_ratio_.sum()
    print(f"TF-IDF vocab boyutu: {len(tfidf.vocabulary_)}")
    print(f"SVD sonrasi boyut: {EMBEDDING_DIM}, aciklanan varyans: %{explained_var*100:.1f}")

    return tfidf, svd, dense_embeddings


def transform_query(query: str, tfidf: TfidfVectorizer, svd: TruncatedSVD) -> np.ndarray:
    """Yeni bir sorguyu AYNI (fit edilmiş) pipeline ile vektöre çevirir."""
    tfidf_vec = tfidf.transform([query])
    dense_vec = svd.transform(tfidf_vec)
    return dense_vec[0]


def build_vector_store(chunk_df: pd.DataFrame) -> chromadb.Collection:
    """Chunk corpus'u embed eder ve ChromaDB'ye (kalıcı disk) yazar."""
    texts = chunk_df["chunk_text"].tolist()
    tfidf, svd, embeddings = fit_embedding_pipeline(texts)

    joblib.dump({"tfidf": tfidf, "svd": svd}, VECTORIZER_PATH)
    print(f"Embedding pipeline kaydedildi: {VECTORIZER_PATH}")

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    existing = [c.name for c in client.list_collections()]
    if "movie_plots" in existing:
        client.delete_collection("movie_plots")
    collection = client.create_collection("movie_plots", metadata={"hnsw:space": "cosine"})

    # ChromaDB'ye BATCH halinde yaziyoruz (500'luk gruplar) - bellek
    # kullanimini kontrol eder, buyuk veri setlerinde daha guvenilirdir.
    batch_size = 500
    for start in range(0, len(chunk_df), batch_size):
        end = start + batch_size
        batch = chunk_df.iloc[start:end]

        collection.add(
            ids=batch["chunk_id"].tolist(),
            embeddings=embeddings[start:end].tolist(),
            documents=batch["chunk_text"].tolist(),
            metadatas=batch[["movie_id", "title", "release_year", "genre", "director", "origin"]]
                .astype(str).to_dict("records"),
        )

    print(f"ChromaDB'ye {collection.count()} chunk yazildi")
    return collection


if __name__ == "__main__":
    chunk_df = pd.read_csv(DATA_DIR / "chunks.csv")
    collection = build_vector_store(chunk_df)

    print("\n--- Hizli test: dogrudan vektor sorgusu ---")
    pipeline = joblib.load(VECTORIZER_PATH)
    test_query = "a detective investigates a murder in a small town"
    query_vec = transform_query(test_query, pipeline["tfidf"], pipeline["svd"])
    results = collection.query(query_embeddings=[query_vec.tolist()], n_results=3)
    for meta, doc in zip(results["metadatas"][0], results["documents"][0]):
        print(f"- {meta['title']} ({meta['release_year']}): {doc[:100]}...")
