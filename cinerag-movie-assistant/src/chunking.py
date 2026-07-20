"""
chunking.py
============
CineRAG - Adım 2: Metin Parçalama (Chunking)

Öğrenme hedefi: RAG'de chunking, "hangi metin parçası LLM'e context
olarak verilecek" sorusunun cevabıdır. Çok büyük chunk -> LLM'e gereksiz/
ilgisiz bilgi de gider (context'i "sulandırır"), context window'u
şişirir. Çok küçük chunk -> bir olayın/karakterin bağlamı yarım kalır,
retrieval bir cümleyi bulur ama "neden önemli olduğunu" kaçırır.

Bu projede ADAPTİF bir yaklaşım kullanıyoruz: kısa plot'ları (çoğu film)
TEK CHUNK olarak bırakıyoruz (bölmeye gerek yok), UZUN plot'ları ise
overlap'li (üst üste binen) parçalara bölüyoruz - overlap, bir cümlenin
parça sınırında "ikiye bölünüp" bağlamını kaybetmesini önler.
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CHUNK_SIZE_WORDS = 180
OVERLAP_WORDS = 40


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = OVERLAP_WORDS) -> list:
    """
    Kelime bazlı, overlap'li parçalama.

    Neden kelime bazlı (karakter bazlı değil)? Kelime sınırında bölmek,
    bir kelimeyi ortadan ikiye bölme riskini ortadan kaldırır - okunabilir
    ve LLM için daha tutarlı parçalar üretir.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap  # overlap kadar geri kayarak ilerle

    return chunks


def build_chunk_corpus(movies_df: pd.DataFrame) -> pd.DataFrame:
    """
    Her film için 1+ chunk üretir, düz bir "chunk corpus" DataFrame'i
    döner - her satır tek bir chunk + o filme ait metadata.
    """
    records = []
    for _, movie in movies_df.iterrows():
        chunks = chunk_text(movie["plot"])
        for i, chunk in enumerate(chunks):
            records.append({
                "chunk_id": f"{movie['movie_id']}_{i}",
                "movie_id": movie["movie_id"],
                "chunk_index": i,
                "chunk_text": chunk,
                "title": movie["title"],
                "release_year": movie["release_year"],
                "genre": movie["genre"],
                "director": movie["director"],
                "origin": movie["origin_ethnicity"],
            })

    chunk_df = pd.DataFrame(records)

    n_multi = movies_df["movie_id"].isin(
        chunk_df.groupby("movie_id").size()[chunk_df.groupby("movie_id").size() > 1].index
    ).sum()
    print(f"Toplam {len(movies_df)} filmden {len(chunk_df)} chunk uretildi")
    print(f"Birden fazla chunk'a bolunen film sayisi: {n_multi}")
    print(f"Ortalama chunk/film: {len(chunk_df) / len(movies_df):.2f}")

    return chunk_df


if __name__ == "__main__":
    movies_df = pd.read_csv(DATA_DIR / "movies_subset.csv")
    chunk_df = build_chunk_corpus(movies_df)

    chunk_df.to_csv(DATA_DIR / "chunks.csv", index=False)
    print(f"\nChunk corpus kaydedildi: {DATA_DIR / 'chunks.csv'}")

    print("\nOrnek chunk:")
    print(chunk_df.iloc[0][["title", "chunk_text"]])
