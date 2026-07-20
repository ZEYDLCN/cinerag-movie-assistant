"""
retrieval.py
=============
CineRAG - Adım 4: Hybrid Retrieval (BM25 + Dense) + Reciprocal Rank Fusion

Öğrenme hedefi: TF-IDF+SVD (Adım 3) TEK BAŞINA sınırlı - sadece %18.9
varyans açıklıyor, bazı sorgularda ilgisiz sonuçlar dönebiliyor (test
ettik). Bunu telafi etmenin klasik yolu HYBRID SEARCH: 2 farklı retrieval
yöntemini BİRLEŞTİRMEK.

  BM25   -> KEYWORD tabanlı, klasik bir bilgi erişim algoritması (Google'ın
            ilk versiyonlarında kullanılan TF-IDF ailesinden, ama dokuman
            uzunluğuna göre normalize eder). Tam kelime eşleşmesinde
            (örn. "Godzilla") ÇOK GÜÇLÜ - LSA bunu bazen kaçırabilir.
  Dense  -> Adım 3'teki LSA vektörleri, konu/tema benzerliğini yakalar.

Reciprocal Rank Fusion (RRF) -> iki farklı yöntemin SIRALAMASINI (skorunu
değil, SIRASINI) birleştirir: her yöntemdeki sıraya göre 1/(k+sıra) puanı
verir, ikisini toplar. RRF'nin avantajı: BM25 ve LSA skorları FARKLI
ÖLÇEKLERDE olduğu için ham skorları toplamak yanıltıcı olurdu - sıraya
dayalı birleşme bu ölçek sorununu ortadan kaldırır.
"""

import joblib
import pandas as pd
from pathlib import Path
from rank_bm25 import BM25Okapi
import chromadb

from embeddings_store import transform_query, VECTORIZER_PATH, CHROMA_PATH

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class HybridRetriever:
    """BM25 + Dense (LSA) hibrit arama motoru."""

    def __init__(self):
        self.chunk_df = pd.read_csv(DATA_DIR / "chunks.csv")
        self.pipeline = joblib.load(VECTORIZER_PATH)

        tokenized_corpus = [doc.lower().split() for doc in self.chunk_df["chunk_text"]]
        self.bm25 = BM25Okapi(tokenized_corpus)

        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        self.collection = client.get_collection("movie_plots")

        # chunk_id -> satir sirasi eslemesi, RRF birlestirmede lazim
        self.id_to_idx = {cid: i for i, cid in enumerate(self.chunk_df["chunk_id"])}

    def search_bm25(self, query: str, top_k: int = 20) -> list:
        """BM25 ile en iyi top_k chunk_id listesi (sıralı)."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = scores.argsort()[::-1][:top_k]
        return [self.chunk_df.iloc[i]["chunk_id"] for i in top_indices]

    def search_dense(self, query: str, top_k: int = 20) -> list:
        """LSA vektörü ile ChromaDB'den en iyi top_k chunk_id listesi (sıralı)."""
        query_vec = transform_query(query, self.pipeline["tfidf"], self.pipeline["svd"])
        results = self.collection.query(query_embeddings=[query_vec.tolist()], n_results=top_k)
        return results["ids"][0]

    def hybrid_search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> pd.DataFrame:
        """
        BM25 + Dense sonuçlarını RRF ile birleştirir.

        rrf_k -> RRF formülündeki sabit (genelde 60 kullanılır) - düşük
        sıralardaki (rank=1,2,3) farkları büyütür, alt sıralardaki
        (rank=50,51) farkları küçültür. Sezgisel olarak: "ilk 3'e girmek
        önemli, 40. ile 41. sıra arasındaki fark önemsiz" mantığı.
        """
        bm25_ranked = self.search_bm25(query, top_k=30)
        dense_ranked = self.search_dense(query, top_k=30)

        rrf_scores = {}
        for rank, chunk_id in enumerate(bm25_ranked):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (rrf_k + rank + 1)
        for rank, chunk_id in enumerate(dense_ranked):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (rrf_k + rank + 1)

        top_chunk_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        rows = []
        for chunk_id, score in top_chunk_ids:
            row = self.chunk_df.iloc[self.id_to_idx[chunk_id]].to_dict()
            row["rrf_score"] = score
            rows.append(row)

        return pd.DataFrame(rows)


if __name__ == "__main__":
    retriever = HybridRetriever()

    test_queries = [
        "a detective investigates a murder in a small town",
        "giant monster attacks a city",
        "a love story set during a war",
    ]

    for query in test_queries:
        print(f"\n{'='*70}\nSorgu: {query}\n{'='*70}")
        results = retriever.hybrid_search(query, top_k=3)
        for _, row in results.iterrows():
            print(f"[{row['rrf_score']:.4f}] {row['title']} ({row['release_year']}, {row['genre']})")
            print(f"   {row['chunk_text'][:120]}...")
