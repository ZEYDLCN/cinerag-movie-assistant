"""
rag_pipeline.py
=================
CineRAG - Adım 7: Uçtan Uca RAG Pipeline

Öğrenme hedefi: Adım 1-6'da her parçayı (chunking, embedding, hybrid
retrieval, query translation, generation) AYRI AYRI inşa ettik ve test
ettik - bu "tek sorumluluk" ilkesine göre doğruydu. Bu dosya onları TEK
BİR akışta birleştiren "orchestrator" (düzenleyici) - Küme 2'deki
pipeline.py'nin RAG karşılığı.

Akış: Türkçe Soru -> [Çevir] -> [Hybrid Retrieval] -> [Generate] -> Cevap + Kaynaklar
"""

import sys
from pathlib import Path
from dataclasses import dataclass

sys.path.append(str(Path(__file__).resolve().parent))
from retrieval import HybridRetriever
from query_translation import translate_query_to_english, get_groq_client
from generation import generate_answer


@dataclass
class RAGResponse:
    """
    Tek bir sorgunun tüm ara adımlarını ve sonucunu saklayan yapı -
    şeffaflık için önemli (kullanıcı 'bu cevap nereden geldi' diye
    sorabilmeli).
    """
    question_tr: str
    translated_query_en: str
    retrieved_movies: list
    answer: str


class CineRAG:
    """Tüm pipeline'ı tek bir sınıfta toplayan ana arayüz."""

    def __init__(self):
        print("CineRAG baslatiliyor...")
        self.retriever = HybridRetriever()
        self.client = get_groq_client()
        print("Hazir.")

    def ask(self, turkish_question: str, top_k: int = 4) -> RAGResponse:
        """Türkçe bir soruyu uçtan uca işler."""
        english_query = translate_query_to_english(turkish_question, self.client)
        retrieved = self.retriever.hybrid_search(english_query, top_k=top_k)
        answer = generate_answer(turkish_question, retrieved, self.client)

        movies = [
            {"title": row["title"], "year": row["release_year"], "genre": row["genre"]}
            for _, row in retrieved.iterrows()
        ]

        return RAGResponse(
            question_tr=turkish_question,
            translated_query_en=english_query,
            retrieved_movies=movies,
            answer=answer,
        )


if __name__ == "__main__":
    rag = CineRAG()

    questions = [
        "Godzilla gibi dev canavarların şehri yok ettiği filmler var mı?",
        "2. dünya savaşında geçen bir aşk hikayesi öner",
    ]

    for q in questions:
        print(f"\n{'='*70}")
        print(f"SORU: {q}")
        print("=" * 70)

        response = rag.ask(q)
        print(f"Cevrilen sorgu: {response.translated_query_en}")
        print(f"Bulunan filmler: {[m['title'] for m in response.retrieved_movies]}")
        print(f"\nCEVAP:\n{response.answer}")
