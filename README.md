[README.md](https://github.com/user-attachments/files/30196799/README.md)
# CineRAG — Film Bilgi Asistanı (RAG)

Kaggle'daki [Wikipedia Movie Plots](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots)
veri setini (34.886 film) knowledge base olarak kullanan, **Türkçe soru
soran, İngilizce veriden Türkçe cevap üreten** bir RAG (Retrieval-
Augmented Generation) projesi.

## Mimari

```
Türkçe Soru → [Query Translation - Groq LLM] → İngilizce Arama Sorgusu
            → [Hybrid Retrieval: BM25 + TF-IDF/SVD] → İlgili Film Özetleri
            → [Generation - Groq LLM] → Türkçe Cevap + Kaynak Filmler
```

## ⚠️ Önemli: Bu Proje Bir Mimari Kararla Geliştirildi

Geliştirme ortamımın ağ erişimi **HuggingFace'e** (nöral embedding/
reranker modelleri için) ve **Groq API'sine** kapalıydı. Bu yüzden:

- **Embedding:** `sentence-transformers` yerine **TF-IDF + SVD (LSA)**
  kullanıldı — tamamen yerel, indirme gerektirmez, ama nöral embedding
  kadar güçlü "anlamsal" benzerlik yakalayamaz (bkz. Değerlendirme).
- **Reranking:** Cross-encoder yerine **BM25 + Dense hybrid + RRF**
  (Reciprocal Rank Fusion) kullanıldı.
- **Query Translation + Generation:** Groq API kullanıyor ama **hiçbiri
  sandbox'tan test edilemedi** — kod doğru yazıldı, kendi
  `GROQ_API_KEY`'inle kendi bilgisayarında çalıştırıp doğrulaman gerekiyor.

**Yükseltme yolu** (internet kısıtı olmayan bir ortamda): `embeddings_store.py`
içindeki `fit_embedding_pipeline()` fonksiyonunu `sentence-transformers`
ile değiştirmen yeterli (dosya içinde tam kod örneği var) — bu hem daha
güçlü hem ÇOK DİLLİ çalışır (query translation adımına bile ihtiyaç kalmaz).

## Kurulum

```bash
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

`.env.example`'ı `.env` olarak kopyala ve GROQ_API_KEY'ini ekle
(ücretsiz key: [console.groq.com](https://console.groq.com)):
```bash
copy .env.example .env
```

## Çalıştırma Sırası

```bash
cd src
py data_loader.py         # Adım 1: Veri indirme (bkz. not) + alt kume (4000 film)
py chunking.py             # Adım 2: Metin parcalama (12.885 chunk uretilir)
py embeddings_store.py     # Adım 3: TF-IDF+SVD embedding + ChromaDB'ye yazma
py retrieval.py            # Adım 4: Hybrid retrieval testi (Groq gerektirmez)
py evaluation.py           # Adım 8: Retrieval kalite testi (Groq gerektirmez)

# Groq API key gerektiren adimlar (kendi bilgisayarinda test et):
py query_translation.py    # Adım 5: TR->EN sorgu cevirisi testi
py generation.py           # Adım 6: Uctan uca tek soru testi
py rag_pipeline.py         # Adım 7: Uctan uca birden fazla soru testi

cd ..
py app.py                  # Gradio arayuzu (tarayicida acilir)
```

**Not - Ham veri:** `data/wiki_movie_plots_deduped.csv` zip'e dahil değil
(78MB). İndirmek için:
```bash
curl -o data/wiki_movie_plots_deduped.csv https://raw.githubusercontent.com/kiq005/movie-recommendation/master/src/dataset/wiki_movie_plots_deduped.csv
```

## Klasör Yapısı
```
cinerag-movie-assistant/
├── .env.example
├── data/
│   ├── movies_subset.csv        # 4000 filmlik alt kume (dahil)
│   ├── chunks.csv                # 12.885 chunk (dahil)
│   └── wiki_movie_plots_deduped.csv  # ham veri (indirilmeli, yukarida)
├── src/
│   ├── data_loader.py
│   ├── chunking.py
│   ├── embeddings_store.py
│   ├── retrieval.py               # BM25 + TF-IDF/SVD hybrid + RRF
│   ├── query_translation.py       # Groq: TR -> EN
│   ├── generation.py               # Groq: context + soru -> TR cevap
│   ├── rag_pipeline.py             # orchestrator
│   └── evaluation.py               # Hit Rate@K, MRR
├── app.py                          # Gradio arayuzu
└── chroma_db/                      # embeddings_store.py calistirinca olusur
```

## Retrieval Değerlendirme Sonuçları (Groq'suz test edilebilen kısım)

5 test sorgusu (bilinen filmler: Dracula, Godzilla vs. Mechagodzilla,
Son of Frankenstein, Titanic, Sherlock Holmes Faces Death):

| Metrik | Sonuç |
|---|---|
| Hit Rate@5 | 0.60 (5 sorgudan 3'ü ilk 5 sonuçta bulundu) |
| MRR | 0.444 |

Bu sonuç **TF-IDF+SVD'nin sınırlarını dürüst şekilde gösteriyor** —
nöral bir embedding modeliyle (sentence-transformers) bu skorların
belirgin şekilde yükselmesi beklenir. "Godzilla" ve "Dracula" gibi
KENDİNE ÖZGÜ kelimeler içeren sorgularda BM25 sayesinde iyi sonuç
alındı (sıra 2); "detective solves mysteries" gibi daha GENEL/soyut
sorgularda (özel isim yok) LSA'nın sınırlı anlamsal gücü yetersiz kaldı.

## Öğrenilen Kavramlar
- **Chunking:** kelime-bazlı, overlap'li parçalama
- **TF-IDF + SVD (LSA):** nöral embedding'in yerel/ücretsiz alternatifi
- **Hybrid Search:** BM25 (keyword) + Dense (LSA) + Reciprocal Rank Fusion
- **Query Translation:** çok dilli RAG için sorgu ön-işleme deseni
- **Retrieval Evaluation:** Hit Rate@K, MRR
- **Pluggable mimari:** embedding katmanının tek fonksiyon değişikliğiyle upgrade edilebilir tasarımı
