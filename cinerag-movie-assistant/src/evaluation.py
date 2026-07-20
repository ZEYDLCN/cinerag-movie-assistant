"""
evaluation.py
===============
CineRAG - Adım 8: Değerlendirme

Öğrenme hedefi: RAG'de 2 farklı şeyi ayrı ayrı değerlendirmek gerekir:
  1. RETRIEVAL kalitesi: "doğru film bulunuyor mu?" (bu sandbox'ta TAM
     olarak test edilebilir - Groq gerektirmez)
  2. GENERATION kalitesi: "LLM doğru/tutarlı bir cevap üretiyor mu?"
     (Groq API gerektirir - RAGAS gibi araçlarla ölçülür, ama bunun için
     de bir LLM "hakem" gerekir - bu kısmı kendi API key'inle test etmen
     gerekiyor)

Bu dosyada Hit Rate@K ve MRR (Mean Reciprocal Rank) kullanıyoruz - bilgi
erişim (information retrieval) alanının 2 klasik metriği:

  Hit Rate@K -> doğru film, ilk K sonuç İÇİNDE bulundu mu? (0 veya 1,
               sonra tüm sorular üzerinden ortalanır)
  MRR        -> doğru film HANGİ SIRADA bulundu? (1. sırada=1.0,
               3. sırada=0.33) - Hit Rate'ten daha hassas, "doğru ama
               3. sırada" ile "doğru ve 1. sırada" arasındaki farkı yakalar
"""

import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from retrieval import HybridRetriever

# Her sorgu icin BEKLENEN (ground truth) film basligi - bu filmlerin
# alt kumede (movies_subset.csv) oldugunu onceden dogruladik.
GROUND_TRUTH = [
    {"query": "a vampire count from Transylvania preys on victims", "expected_title": "Dracula"},
    {"query": "a giant lizard monster destroys Tokyo", "expected_title": "Godzilla vs. Mechagodzilla"},
    {"query": "a scientist creates a monster from dead body parts", "expected_title": "The Son of Frankenstein"},
    {"query": "a ship sinks after hitting an iceberg", "expected_title": "Titanic"},
    {"query": "a detective solves mysteries with logical deduction", "expected_title": "Sherlock Holmes Faces Death"},
]


def evaluate_retrieval(retriever: HybridRetriever, ground_truth: list, top_k: int = 5) -> pd.DataFrame:
    """Her test sorgusu için Hit Rate@K ve rank bilgisini hesaplar."""
    results = []
    for item in ground_truth:
        retrieved = retriever.hybrid_search(item["query"], top_k=top_k)
        titles = retrieved["title"].tolist()

        hit = item["expected_title"] in titles
        rank = titles.index(item["expected_title"]) + 1 if hit else None

        results.append({
            "query": item["query"],
            "expected": item["expected_title"],
            "hit": hit,
            "rank": rank,
            "retrieved_top1": titles[0] if titles else None,
        })
        status = f"BULUNDU (sira {rank})" if hit else "BULUNAMADI"
        print(f"[{status}] '{item['query'][:50]}...' -> beklenen: {item['expected_title']}")

    results_df = pd.DataFrame(results)

    hit_rate = results_df["hit"].mean()
    mrr = results_df["rank"].apply(lambda r: 1 / r if r else 0).mean()

    print(f"\nHit Rate@{top_k}: {hit_rate:.2f}")
    print(f"MRR: {mrr:.3f}")

    return results_df


if __name__ == "__main__":
    print("=" * 60)
    print("RETRIEVAL DEGERLENDIRMESI (Groq gerektirmez)")
    print("=" * 60)
    retriever = HybridRetriever()
    results_df = evaluate_retrieval(retriever, GROUND_TRUTH)

    RESULTS_PATH = Path(__file__).resolve().parent.parent / "results"
    RESULTS_PATH.mkdir(exist_ok=True)
    results_df.to_csv(RESULTS_PATH / "retrieval_evaluation.csv", index=False)
    print(f"\nSonuclar kaydedildi: {RESULTS_PATH / 'retrieval_evaluation.csv'}")

    print("\n" + "=" * 60)
    print("NOT: GENERATION (cevap kalitesi) degerlendirmesi")
    print("=" * 60)
    print("Bu asama Groq API gerektiriyor, sandbox'tan test edilemedi.")
    print("Kendi GROQ_API_KEY'inle su adimlari deneyebilirsin:")
    print("  1. pip install ragas")
    print("  2. rag_pipeline.py ile 10-15 soru-cevap ureti")
    print("  3. RAGAS'in faithfulness ve answer_relevancy metriklerini uygula")
