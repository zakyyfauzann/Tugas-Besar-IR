import json
import logging
import os
import re
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from rank_bm25 import BM25Okapi

FOLDER = Path(__file__).resolve().parent
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
METODE = ["BM25", "Semantic Search", "Hybrid Search"]
WARNA = ["#7daaf8", "#aab3c5", "#c4fb45"]
LABEL_SKOR = {"BM25": "Skor BM25", "Semantic Search": "Cosine similarity", "Hybrid Search": "Skor RRF"}

st.set_page_config(page_title="Pencarian Berita Bola", layout="wide")
st.html(FOLDER / "gaya.css")


def tokenisasi(teks):
    return re.findall(r"\w+", teks.lower())


def angka(nilai, desimal=3):
    return f"{nilai:.{desimal}f}".replace(".", ",")


@st.cache_resource
def siapkan_indeks():
    data = pd.read_csv(FOLDER / "dataset_bolacom.csv", keep_default_na=False)
    if not data["doc_id"].is_unique:
        raise ValueError("ID artikel harus unik.")
    teks = (data["title"] + " " + data["content"]).tolist()
    bm25 = BM25Okapi([tokenisasi(t) for t in teks])
    with np.load(FOLDER / "vektor_artikel.npz", allow_pickle=False) as berkas:
        vektor = berkas["vektor"]
        if not np.array_equal(berkas["id"], data["doc_id"].to_numpy(dtype=str)):
            raise ValueError("Urutan artikel pada dataset dan embedding berbeda.")
    if vektor.shape != (len(data), 384):
        raise ValueError("Ukuran embedding artikel tidak sesuai dengan dataset.")
    evaluasi = pd.DataFrame(json.loads((FOLDER / "evaluasi.json").read_text(encoding="utf-8")))
    return data, bm25, vektor, evaluasi


@st.cache_resource
def muat_model():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(2, torch.get_num_threads()))
    return SentenceTransformer(os.getenv("IR_MODEL_PATH", MODEL), device="cpu")


def cari_langsung(pertanyaan, data, bm25, vektor):
    skor = pd.DataFrame({"doc_id": data["doc_id"]})
    skor["BM25"] = bm25.get_scores(tokenisasi(pertanyaan))
    skor["Semantic Search"] = vektor @ muat_model().encode(pertanyaan, normalize_embeddings=True)
    rank_bm25 = skor["BM25"].rank(ascending=False, method="first")
    rank_semantik = skor["Semantic Search"].rank(ascending=False, method="first")
    skor["Hybrid Search"] = 1 / (60 + rank_bm25) + 1 / (60 + rank_semantik)
    hasil = {}
    for metode in METODE:
        teratas = skor.sort_values(metode, ascending=False, kind="stable").head(5)
        hasil[metode] = list(zip(teratas["doc_id"], teratas[metode]))
    return hasil


def hasil_tersimpan(evaluasi, id_query):
    pilihan = evaluasi[evaluasi["id_query"] == id_query].set_index("metode")
    hasil = {
        m: list(zip(pilihan.at[m, "top_5"], pilihan.at[m, "skor_top_5"]))
        for m in METODE
    }
    return pilihan.iloc[0]["query"], hasil


def pilih_contoh(evaluasi, id_query):
    teks, hasil = hasil_tersimpan(evaluasi, id_query)
    st.session_state.update(
        kotak_query=teks, hasil=hasil, query_aktif=teks, sumber_hasil="Contoh tersimpan"
    )
    st.session_state.pop("sorot_id", None)


def buat_tabel(hasil, sorot=None, relevan=()):
    header = "".join(f"<th scope='col'>{m}</th>" for m in METODE)
    baris = []
    for i in range(5):
        sel = []
        for metode in METODE:
            id_artikel = hasil[metode][i][0]
            kelas = "sorot" if id_artikel == sorot else ""
            bintang = "<span class='bintang' aria-label='relevan'>★</span>" if id_artikel in relevan else ""
            sel.append(f"<td class='{kelas}'>{escape(id_artikel)}{bintang}</td>")
        baris.append(f"<tr><th scope='row'>{i + 1:02}</th>{''.join(sel)}</tr>")
    return (
        "<table class='tabel-peringkat' aria-label='Perbandingan lima hasil teratas'>"
        f"<thead><tr><th scope='col'>Rank</th>{header}</tr></thead>"
        f"<tbody>{''.join(baris)}</tbody></table>"
    )


def kartu_artikel(artikel, urutan, skor, metode):
    cuplikan = " ".join(artikel["content"].split())
    cuplikan = cuplikan[:200].rsplit(" ", 1)[0] + "…" if len(cuplikan) > 200 else cuplikan
    kelas = " artikel-utama" if urutan == 1 else ""
    st.html(f"""
        <article class="kartu-artikel{kelas}">
            <div class="meta-artikel">
                <span class="rank-artikel">{urutan:02}</span>
                <span>{escape(artikel.name)}</span>
                <span class="skor-artikel">{LABEL_SKOR[metode]} <b>{angka(skor, 4 if metode == "Hybrid Search" else 3)}</b></span>
            </div>
            <h3>{escape(artikel["title"])}</h3>
            <p>{escape(cuplikan)}</p>
            <a class="baca" href="{escape(artikel["url"], quote=True)}" target="_blank" rel="noopener noreferrer">Baca artikel ↗</a>
        </article>
    """)


def halaman_pencarian(data, bm25, vektor, evaluasi):
    if "hasil" not in st.session_state:
        pilih_contoh(evaluasi, "Q02")

    with st.container(key="hero"):
        st.html(f"""
            <div class="pitch" aria-hidden="true">
                <span class="garis-tengah"></span><span class="lingkaran-tengah"></span>
                <span class="titik-tengah"></span><span class="kotak-penalti"></span>
                <span class="kotak-gawang"></span><span class="busur"></span>
            </div>
            <div class="hero-copy">
                <div class="eyebrow"><span class="lampu"></span> {len(data)} ARTIKEL BOLA.COM</div>
                <h1>Cari berita <span>sepak bola.</span></h1>
                <p>Telusuri jadwal, skor, dan berita. Bandingkan tiga metode dalam satu pencarian.</p>
            </div>
        """)
        with st.form("form_pencarian", border=False):
            kolom_query, kolom_tombol = st.columns([7, 1.15], gap="small")
            pertanyaan = kolom_query.text_input(
                "Pertanyaan pencarian", key="kotak_query", label_visibility="collapsed",
                placeholder="Contoh: berapa skor Persib melawan Dewa United?",
            )
            kirim = kolom_tombol.form_submit_button("Cari", type="primary", width="stretch")
        with st.container(key="tombol_contoh", horizontal=True, gap="small"):
            st.html("<span class='label-contoh'>COBA QUERY</span>")
            st.button("Jadwal Timnas", on_click=pilih_contoh, args=(evaluasi, "Q01"))
            st.button("Skor Persib", on_click=pilih_contoh, args=(evaluasi, "Q02"))

    if kirim:
        if not pertanyaan.strip():
            st.warning("Tulis pertanyaan dulu, atau pilih salah satu contoh.")
        else:
            with st.spinner("Menghitung skor dan membandingkan metode…"):
                try:
                    hasil = cari_langsung(pertanyaan.strip(), data, bm25, vektor)
                except (OSError, RuntimeError, ValueError):
                    logging.exception("Pencarian langsung gagal")
                    st.error("Pencarian langsung gagal dimuat. Coba lagi atau buka hasil contoh yang tersimpan.")
                else:
                    st.session_state.update(
                        hasil=hasil, query_aktif=pertanyaan.strip(), sumber_hasil="Pencarian langsung"
                    )
                    st.session_state.pop("sorot_id", None)

    hasil = st.session_state["hasil"]
    query_aktif = st.session_state["query_aktif"]
    sumber = st.session_state["sumber_hasil"]
    data_id = data.set_index("doc_id")
    st.html(f"<div class='baris-konteks'><span>{escape(sumber)}</span><p>{escape(query_aktif)}</p></div>")

    with st.container(key="kisi_hasil"):
        kiri, kanan = st.columns([1, 1.2], gap="medium")
        with kiri, st.container(key="panel_artikel"):
            st.html("<div class='kepala-panel'><h2>Hasil teratas</h2><span>TOP 5</span></div>")
            metode = st.radio("Urutkan menurut", METODE, index=1, horizontal=True, key="metode_hasil")
            for urutan, (id_artikel, skor) in enumerate(hasil[metode], start=1):
                kartu_artikel(data_id.loc[id_artikel], urutan, skor, metode)

        with kanan, st.container(key="panel_banding"):
            st.html("<div class='kepala-panel'><h2>Bandingkan tiga metode</h2></div>")
            ids = list(dict.fromkeys(id_artikel for m in METODE for id_artikel, _ in hasil[m]))
            if "sorot_id" not in st.session_state:
                st.session_state.sorot_id = hasil["Semantic Search"][0][0]
            pilihan = st.selectbox(
                "Sorot artikel", ids, key="sorot_id",
                format_func=lambda id_artikel: id_artikel + " · " + data_id.at[id_artikel, "title"],
            )
            st.html(buat_tabel(hasil, pilihan))
            posisi = {
                m: next((i for i, (id_artikel, _) in enumerate(hasil[m], 1) if id_artikel == pilihan), None)
                for m in METODE
            }
            label_posisi = "".join(
                f"<div><span>{m}</span><b>{f'#{i:02}' if i else '—'}</b></div>"
                for m, i in posisi.items()
            )
            st.html(f"""
                <section class="lacak-artikel">
                    <div class="eyebrow">POSISI {escape(pilihan)}</div>
                    <p>{escape(data_id.at[pilihan, "title"])}</p>
                    <div class="posisi-artikel">{label_posisi}</div>
                </section>
                <p class="catatan-panel">Warna hijau mengikuti ID yang lo pilih. Tanda — berarti artikel berada di luar lima besar.</p>
            """)
            st.link_button("Buka artikel terpilih ↗", data_id.at[pilihan, "url"])


def halaman_evaluasi(evaluasi):
    jumlah_query = evaluasi["id_query"].nunique()
    st.html(f"""
        <div class="hero-evaluasi">
            <div class="eyebrow"><span class="lampu"></span> {jumlah_query} QUERY UJI · TOP 5</div>
            <h1>Evaluasi <span>pencarian.</span></h1>
            <p>Bandingkan ketepatan hasil dan cakupan dokumen relevan pada koleksi Bola.com.</p>
        </div>
    """)
    rata = evaluasi.groupby("metode")[["precision", "recall"]].mean().reindex(METODE)
    kartu = "".join(
        f"""<div class="kartu-metrik" style="--warna:{warna}">
            <h2>{m}</h2><div class="angka-metrik">
            <div><span>Precision@5</span><strong>{angka(rata.at[m, 'precision'])}</strong></div>
            <div><span>Recall@5</span><strong>{angka(rata.at[m, 'recall'])}</strong></div></div>
        </div>"""
        for m, warna in zip(METODE, WARNA)
    )
    st.html(f"<div class='judul-bagian'>Rata-rata {jumlah_query} query</div><div class='kisi-metrik'>{kartu}</div>")

    with st.container(key="grafik_uji"):
        st.html("<div class='kepala-panel'><h2>Performa per query</h2></div>")
        label = st.radio("Metrik grafik", ["Precision@5", "Recall@5"], horizontal=True)
        metrik = "precision" if label == "Precision@5" else "recall"
        grafik = (
            alt.Chart(evaluasi[["id_query", "metode", metrik]])
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("id_query:N", title=None, sort=sorted(evaluasi["id_query"].unique()), axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("metode:N", sort=METODE),
                y=alt.Y(f"{metrik}:Q", title=label, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".1f")),
                color=alt.Color("metode:N", scale=alt.Scale(domain=METODE, range=WARNA), legend=alt.Legend(title=None, orient="bottom")),
                tooltip=[alt.Tooltip("id_query:N", title="Query"), alt.Tooltip("metode:N", title="Metode"),
                         alt.Tooltip(f"{metrik}:Q", title=label, format=".3f")],
            )
            .properties(height=250, background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor="#c5d1df", titleColor="#c5d1df", domain=False, tickColor="#35475e", gridColor="#26394d")
            .configure_legend(labelColor="#e5eff9")
        )
        st.altair_chart(grafik, theme=None, width="stretch")

    with st.container(key="detail_uji"):
        st.html("<div class='kepala-panel'><h2>Bedah satu query</h2></div>")
        id_query = st.selectbox("Pilih query uji", evaluasi["id_query"].unique(), index=1)
        pilihan = evaluasi[evaluasi["id_query"] == id_query].set_index("metode")
        relevan = pilihan.iloc[0]["dokumen_relevan"]
        query, hasil = hasil_tersimpan(evaluasi, id_query)
        st.html(f"<p class='query-uji'>{escape(query)}</p>" + buat_tabel(hasil, relevan=relevan))
        st.html("<p class='catatan-panel'>★ Artikel relevan menurut acuan. ID acuan: " + escape(", ".join(relevan)) + ".</p>")


try:
    data, bm25, vektor, evaluasi = siapkan_indeks()
except (OSError, ValueError, KeyError):
    logging.exception("Berkas proyek tidak bisa dimuat")
    st.error("Berkas proyek belum lengkap. Pastikan dataset, vektor artikel, dan evaluasi ada di folder app.py.")
    st.stop()

with st.container(key="navigasi"):
    brand, menu = st.columns([1, 1.2], vertical_alignment="center")
    brand.html("""
        <div class="brand"><span class="brand-ikon" aria-hidden="true"></span>
        <div>Pencarian Berita Bola<small>TUGAS BESAR TEMU KEMBALI INFORMASI</small></div></div>
    """)
    halaman = menu.radio("Halaman", ["Pencarian", "Evaluasi"], horizontal=True, label_visibility="collapsed", key="navigasi_halaman")

if halaman == "Pencarian":
    halaman_pencarian(data, bm25, vektor, evaluasi)
else:
    halaman_evaluasi(evaluasi)

st.html("<footer class='footer-proyek'>Tugas Besar Temu Kembali Informasi <span>·</span> Koleksi Bola.com</footer>")
