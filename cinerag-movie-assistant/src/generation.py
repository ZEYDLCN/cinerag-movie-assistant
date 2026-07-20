"""
generation.py
==============
CineRAG - Adım 6: Cevap Üretimi (Generation)

Öğrenme hedefi: RAG'in "G" (Generation) harfi. Retrieval'dan (Adım 4)
gelen chunk'ları bir PROMPT şablonuna yerleştirip LLM'e veriyoruz ve
"SADECE bu bağlamı kullanarak Türkçe cevap ver" diyoruz. Bu, LLM'in
KENDİ ÖNCEDEN EĞİTİLMİŞ bilgisine (parametrik hafıza) değil, bizim
verdiğimiz GÜNCEL/ÖZEL bağlama (retrieved context) dayanarak cevap
üretmesini sağlıyor - RAG'in temel amacı budur.

⚠️ Bu dosya da Groq API'sine bağlıdır - sandbox'ımdan test edilemedi.
"""

import os
from groq import Groq

MODEL_NAME = "llama-3.1-8b-instant"

PROMPT_TEMPLATE = """Sen bir film bilgi asistanısın. Kullanıcının sorusunu, SADECE aşağıda verilen film özetlerini kullanarak Türkçe olarak cevapla.

KURALLAR:
- SADECE verilen bağlamdaki bilgiyi kullan. Bağlamda olmayan bir şeyi ASLA icat etme (halüsinasyon yapma).
- Bağlamda cevap yoksa, açıkça "Bu bilgi elimdeki film verilerinde yok" de.
- Hangi film(ler)den bahsettiğini MUTLAKA belirt (film adı + yıl).
- Cevabın Türkçe ve doğal olsun, madde işaretleri yerine akıcı bir anlatım kullan.

BAĞLAM (İlgili film özetleri):
{context}

KULLANICI SORUSU: {question}

CEVAP:"""


def get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY ortam degiskeni bulunamadi.")
    return Groq(api_key=api_key)


def format_context(retrieved_chunks) -> str:
    """Retrieval sonuçlarını (DataFrame) LLM'e verilecek düz metin bağlama çevirir."""
    parts = []
    for _, row in retrieved_chunks.iterrows():
        parts.append(f"[{row['title']} ({row['release_year']})]\n{row['chunk_text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, retrieved_chunks, client: Groq = None) -> str:
    """
    Retrieved context + soru ile final Türkçe cevabı üretir.

    temperature=0.3 -> tamamen 0 değil (biraz doğal akıcılık için) ama
    düşük (halüsinasyon riskini azaltmak için) - RAG'de "yaratıcılık"
    istemeyiz, "bağlama sadakat" isteriz.
    """
    if client is None:
        client = get_groq_client()

    context = format_context(retrieved_chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=500,
    )

    return response.choices[0].message.content.strip()


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parent))
    from retrieval import HybridRetriever
    from query_translation import translate_query_to_english

    client = get_groq_client()
    retriever = HybridRetriever()

    turkish_question = "Godzilla gibi dev canavarların şehri yok ettiği filmler var mı?"

    english_query = translate_query_to_english(turkish_question, client)
    print(f"Cevrilen sorgu: {english_query}")

    retrieved = retriever.hybrid_search(english_query, top_k=3)
    print(f"\nBulunan {len(retrieved)} chunk:")
    for _, row in retrieved.iterrows():
        print(f"  - {row['title']} ({row['release_year']})")

    answer = generate_answer(turkish_question, retrieved, client)
    print(f"\nCEVAP:\n{answer}")
