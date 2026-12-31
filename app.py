from pathlib import Path

import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

lokasi_csv = Path(__file__).resolve().parent / "dataset_bolacom.csv"

st.title("Pencarian Berita Sepak Bola")
st.write("Cari jadwal, skor, atau berita dari koleksi Bola.com.")


@st.cache_resource
def siapkan_pencarian():
    data = pd.read_csv(lokasi_csv)
    teks_artikel = data["title"].fillna("") + " " + data["content"].fillna("")

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device="cpu",
    )
    vektor_artikel = model.encode(
        teks_artikel.tolist(), normalize_embeddings=True
    )
    return data, model, vektor_artikel


with st.form("form_pencarian"):
    pertanyaan = st.text_input("Masukkan pertanyaan")
    cari = st.form_submit_button("Cari")

if cari:
    pertanyaan = pertanyaan.strip()

    if not pertanyaan:
        st.warning("Isi pertanyaannya dulu.")
    elif not lokasi_csv.is_file():
        st.error("Letakkan dataset_bolacom.csv di folder yang sama dengan app.py.")
    else:
        with st.spinner("Mencari artikel..."):
            data, model, vektor_artikel = siapkan_pencarian()
            vektor_query = model.encode(pertanyaan, normalize_embeddings=True)

            hasil = data.copy()
            hasil["skor"] = vektor_artikel @ vektor_query
            top_5 = hasil.sort_values("skor", ascending=False, kind="stable").head(5)

        st.subheader("5 hasil teratas")
        for nomor, (_, artikel) in enumerate(top_5.iterrows(), start=1):
            st.markdown(f"**{nomor}. {artikel['title']}**")
            st.caption(f"ID {artikel['doc_id']} · Skor {artikel['skor']:.3f}")
            st.write(str(artikel["content"])[:220] + "…")
            st.markdown(f"[Baca artikel]({artikel['url']})")
            st.divider()
