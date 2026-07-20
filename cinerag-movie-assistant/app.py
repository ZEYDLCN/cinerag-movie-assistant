"""
app.py
=======
CineRAG - Gradio Arayüzü

Kullanım: py app.py (proje kök dizininde, .env dosyasında GROQ_API_KEY
tanımlıyken)
"""

import sys
import os
from pathlib import Path
import gradio as gr

sys.path.append(str(Path(__file__).resolve().parent / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def build_interface():
    """
    Gradio arayüzünü oluşturur.

    RAG pipeline'ını (CineRAG) ilk soru sorulduğunda değil, UYGULAMA
    AÇILIRKEN bir kere yüklüyoruz - embedding/vector store yükleme
    maliyetlidir, her soruda tekrar yapmak kullanıcıyı gereksiz bekletir.
    """
    from rag_pipeline import CineRAG

    if not os.environ.get("GROQ_API_KEY"):
        with gr.Blocks(title="CineRAG") as demo:
            gr.Markdown(
                "## ⚠️ GROQ_API_KEY bulunamadı\n\n"
                "Proje kök dizininde bir `.env` dosyası oluştur ve içine şunu ekle:\n\n"
                "```\nGROQ_API_KEY=gsk_...\n```\n\n"
                "API key'ini [console.groq.com](https://console.groq.com) üzerinden ücretsiz alabilirsin."
            )
        return demo

    rag = CineRAG()

    def respond(question, history):
        response = rag.ask(question)
        sources = "\n".join(f"- **{m['title']}** ({m['year']}, {m['genre']})" for m in response.retrieved_movies)
        full_answer = f"{response.answer}\n\n---\n**Kaynak filmler:**\n{sources}"
        return full_answer

    demo = gr.ChatInterface(
        fn=respond,
        title="🎬 CineRAG — Film Bilgi Asistanı",
        description=(
            "34.886 Wikipedia film özetinden (4.000 filmlik alt küme) oluşan bir "
            "bilgi tabanına dayanan RAG asistanı. Türkçe soru sor, İngilizce film "
            "verisinden Türkçe cevap al."
        ),
        examples=[
            "Godzilla gibi dev canavarların şehri yok ettiği filmler var mı?",
            "2. dünya savaşında geçen bir aşk hikayesi öner",
            "Bir dedektifin gizemli bir cinayeti çözdüğü film var mı?",
        ],
    )
    return demo


if __name__ == "__main__":
    demo = build_interface()
    demo.launch()
