"""
data_loader.py
===============
CineRAG - Adım 1: Veri Yükleme & Alt Örnekleme

Öğrenme hedefi: 34.886 filmin TAMAMINI embed etmek üretimde doğru
yaklaşımdır, ama bu bir ÖĞRENME projesi ve CPU'da (GPU'suz) çalışıyoruz -
bu yüzden yönetilebilir bir alt küme (subset) alıyoruz. Bu, gerçek
şirketlerde de sık yapılan bir şey: "MVP'yi küçük bir veri alt kümesiyle
kur, çalıştığını kanıtla, sonra tam veriye ölçekle" yaklaşımı.
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_PATH = DATA_DIR / "wiki_movie_plots_deduped.csv"
SUBSET_PATH = DATA_DIR / "movies_subset.csv"


def load_and_clean(path: Path = RAW_PATH) -> pd.DataFrame:
    """Ham veriyi yükler ve RAG için anlamsız satırları temizler."""
    df = pd.read_csv(path)
    df.columns = [c.strip().replace("/", "_").replace(" ", "_").lower() for c in df.columns]

    before = len(df)
    # Cok kisa plot'lar (< 200 karakter) genelde "bilgi yok" turunde -
    # RAG icin faydali bir baglam saglamiyorlar.
    df = df[df["plot"].str.len() >= 200].copy()
    df["movie_id"] = df.index.astype(str)

    print(f"Temizlik: {before} -> {len(df)} film (kisa plot'lar cikarildi)")
    return df


def create_subset(df: pd.DataFrame, n: int = 4000, random_state: int = 42) -> pd.DataFrame:
    """
    Yönetilebilir bir alt küme oluşturur.

    Rastgele degil, KATMANLI (stratified) örnekliyoruz - yıl aralığına
    göre gruplandırıp her gruptan orantılı örnek alarak, alt kümenin
    ORİJİNAL veri setinin zaman dağılımını YANSITMASINI sağlıyoruz. Yoksa
    saf rastgele örnekleme yanlışlıkla çoğunlukla 2000'ler sonrası
    filmlere ağırlık verebilir (çünkü Wikipedia'da yakın zaman filmleri
    hakkında daha çok makale var).
    """
    df = df.copy()
    df["era"] = (df["release_year"] // 20) * 20  # 20 yillik dilimler

    frac = n / len(df)
    subset = df.groupby("era", group_keys=False).apply(
        lambda g: g.sample(frac=frac, random_state=random_state), include_groups=False
    )
    subset = df.loc[subset.index]  # 'era' dahil orijinal kolonlari geri al

    print(f"Alt kume: {len(subset)} film secildi (n={n} hedefinden)")
    print(f"Yil araligi: {subset['release_year'].min()} - {subset['release_year'].max()}")
    print(f"En cok temsil edilen 5 tur:\n{subset['genre'].value_counts().head(5)}")

    return subset.drop(columns=["era"])


if __name__ == "__main__":
    df = load_and_clean()
    subset = create_subset(df, n=4000)

    DATA_DIR.mkdir(exist_ok=True)
    subset.to_csv(SUBSET_PATH, index=False)
    print(f"\nAlt kume kaydedildi: {SUBSET_PATH}")
