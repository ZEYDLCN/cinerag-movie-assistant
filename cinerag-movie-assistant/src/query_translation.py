"""
query_translation.py
======================
CineRAG - Adım 5: Sorgu Çevirisi (Query Translation)

Öğrenme hedefi: Knowledge base İNGİLİZCE (Wikipedia film özetleri),
kullanıcı sorusu TÜRKÇE. TF-IDF/BM25 KELİME EŞLEŞMESİNE dayalı çalıştığı
için Türkçe bir sorgu ("2. dünya savaşında geçen bir aşk hikayesi") ile
İngilizce metin ARASINDA hiçbir ortak kelime bulunmaz - retrieval SIFIR
sonuç dönerdi!

Çözüm: RAG'de yaygın bir teknik olan "Query Translation/Rewriting" -
kullanıcının sorusunu, retrieval'dan ÖNCE bir LLM ile hedef dile
(İngilizce) çeviriyoruz. Bu, RAG pipeline'ının klasik "tek yönlü"
akışına (soru -> retrieve -> generate) bir ön-işleme adımı ekliyor:
soru -> [ÇEVİR] -> retrieve -> generate.

⚠️ Bu dosya Groq API'sine bağlıdır - sandbox ortamımdan test edemedim
(api.groq.com'a ağ erişimim yok). Kod doğru şekilde yazıldı, kendi
GROQ_API_KEY'inle kendi bilgisayarında çalıştırıp doğrulaman gerekiyor.
"""

import os
from groq import Groq

MODEL_NAME = "llama-3.1-8b-instant"  # Groq'un ucretsiz katmaninda hizli, yeterli kalitede bir model


def get_groq_client() -> Groq:
    """
    GROQ_API_KEY ortam değişkeninden istemciyi oluşturur.

    .env dosyasına GROQ_API_KEY=gsk_... satırını ekle (bkz. .env.example),
    ya da terminalde `export GROQ_API_KEY=gsk_...` çalıştır.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY ortam degiskeni bulunamadi. "
            ".env dosyasi olustur (bkz. .env.example) veya export GROQ_API_KEY=... calistir."
        )
    return Groq(api_key=api_key)


def translate_query_to_english(turkish_query: str, client: Groq = None) -> str:
    """
    Türkçe kullanıcı sorusunu, retrieval için optimize edilmiş bir
    İngilizce arama sorgusuna çevirir.

    NOT: Bu düz bir çeviri DEĞİL, "arama sorgusu üretimi" - LLM'e sadece
    "çevir" demiyoruz, "bu soruyu bir film veritabanında ARAMAK için en
    iyi İngilizce anahtar kelimeleri/cümleyi üret" diyoruz. Bu, gereksiz
    kelimeleri (örn. "bana ... hakkında bilgi verir misin") ayıklamaya
    ve arama için daha yoğun/verimli bir sorgu üretmeye yardımcı olur.
    """
    if client is None:
        client = get_groq_client()

    system_prompt = (
        "You translate Turkish movie-related questions into concise English "
        "search queries optimized for retrieving movie plot summaries. "
        "Output ONLY the English search query, nothing else - no explanation, "
        "no quotes, no preamble."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": turkish_query},
        ],
        temperature=0.0,  # deterministik cikti istiyoruz, yaraticilik degil
        max_tokens=100,
    )

    return response.choices[0].message.content.strip()


if __name__ == "__main__":
    test_questions = [
        "2. dünya savaşında geçen bir aşk hikayesi öner",
        "Godzilla gibi dev canavarların şehri yok ettiği filmler var mı?",
        "Bir dedektifin küçük bir kasabada cinayet çözdüğü film",
    ]

    client = get_groq_client()
    for q in test_questions:
        english_query = translate_query_to_english(q, client)
        print(f"TR: {q}")
        print(f"EN: {english_query}\n")
