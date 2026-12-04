import re
import joblib
import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

st.set_page_config(page_title="Deteksi Emosi KHW 400", page_icon="👻", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load('model_emosi_khw.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    stop_factory = StopWordRemoverFactory()
    stopwords = set(stop_factory.get_stop_words())
    stopwords.update(['wawak', 'wak', 'kak', 'nadia', 'omara', 'khw', 'episode', 'part', 'video', 'youtube', 'yg', 'nya', 'dan', 'di', 'ke', 'yang', 'ini', 'itu', 'aja', 'banget'])
    stemmer = StemmerFactory().create_stemmer()
    return model, vectorizer, stopwords, stemmer

model, vectorizer, stopwords, stemmer = load_assets()

def preprocess(teks):
    teks = str(teks).lower()
    teks = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', teks)
    teks = re.sub(r'[^a-z\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    kata = [w for w in teks.split() if w not in stopwords and len(w) > 2]
    return stemmer.stem(' '.join(kata))

with st.sidebar:
    st.header("ℹ️ Info Proyek UAS")
    st.markdown("**Judul:** Deteksi Emosi Penonton dari Teks Komentar YouTube Nadia Omara (KHW: 400) Menggunakan Machine Learning Berbasis Web")
    st.markdown("**Kategori Emosi:**\n- 😱 **Takut**\n- 😢 **Sedih**\n- 😡 **Marah**\n- 👏 **Kagum**")

st.title("👻 Deteksi Emosi Komentar YouTube Nadia Omara")
st.markdown("Studi Kasus: **PULANG - KHW PART 400**")
st.divider()

tab1, tab2, tab3 = st.tabs(["🔍 Prediksi Komentar Satuan", "📂 Analisis Massal (CSV)", "📊 Evaluasi Model & Dataset"])

with tab1:
    st.write("Klik tombol contoh di bawah atau ketik komentar sendiri:")
    c1, c2, c3, c4 = st.columns(4)
    if 'teks_uji' not in st.session_state:
        st.session_state.teks_uji = ""

    if c1.button("😱 Contoh Takut", use_container_width=True):
        st.session_state.teks_uji = "Merinding banget pas diceritain sosok muka merah gelantungan di pintu dapur."
    if c2.button("😢 Contoh Sedih", use_container_width=True):
        st.session_state.teks_uji = "Nangis banget denger nasib Mbak Santi dan dedek Tata, kasihan banget."
    if c3.button("😡 Contoh Marah", use_container_width=True):
        st.session_state.teks_uji = "Bener-bener kejam kelakuan si Edo, tega banget ngejadiin istri tumbal pesugihan!"
    if c4.button("👏 Contoh Kagum", use_container_width=True):
        st.session_state.teks_uji = "Selamat episode 400 Kak Nadia Omara! Pembawaan ceritanya selalu terbaik."

    input_komentar = st.text_area("Masukkan komentar:", value=st.session_state.teks_uji, height=110)

    if st.button("🚀 Analisis Emosi", type="primary"):
        if input_komentar.strip() == "":
            st.warning("⚠️ Komentar tidak boleh kosong!")
        else:
            bersih = preprocess(input_komentar)
            if bersih == "":
                st.warning("⚠️ Teks tidak memiliki kata kunci bermakna setelah dibersihkan.")
            else:
                vektor = vectorizer.transform([bersih])
                prediksi = model.predict(vektor)[0]
                prob = model.predict_proba(vektor)[0]

                col1, col2 = st.columns([1.2, 1])
                with col1:
                    st.success(f"### Hasil Prediksi: {prediksi.upper()}")
                    with st.expander("Lihat Hasil Preprocessing"):
                        st.code(bersih)
                with col2:
                    st.write("**Probabilitas Tiap Emosi (%):**")
                    df_prob = pd.DataFrame({'Emosi': model.classes_, 'Persentase': [round(p*100, 2) for p in prob]}).set_index('Emosi')
                    st.bar_chart(df_prob)

with tab2:
    st.subheader("Prediksi Banyak Komentar Sekaligus")
    file_csv = st.file_uploader("Upload file CSV (wajib ada kolom bernama 'text')", type=["csv"])
    if file_csv is not None:
        df_up = pd.read_csv(file_csv)
        if 'text' not in df_up.columns:
            st.error("Kolom 'text' tidak ditemukan di file CSV.")
        else:
            df_up['clean_text'] = df_up['text'].apply(preprocess)
            df_up['Prediksi_Emosi'] = model.predict(vectorizer.transform(df_up['clean_text']))
            st.success(f"Berhasil memprediksi {len(df_up)} komentar!")
            st.bar_chart(df_up['Prediksi_Emosi'].value_counts())
            st.dataframe(df_up[['text', 'Prediksi_Emosi']].head(15), use_container_width=True)
            st.download_button("📥 Download Hasil CSV", df_up.to_csv(index=False).encode('utf-8-sig'), "hasil_prediksi.csv", "text/csv")

with tab3:
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Perbandingan Akurasi Model:**")
        st.dataframe(pd.read_csv('4_perbandingan_model.csv'), use_container_width=True, hide_index=True)
    with col_b:
        st.write("**Distribusi Data Latih KHW 400:**")
        df_d = pd.read_csv('3_dataset_clean_khw400.csv')
        st.bar_chart(df_d['emosi'].value_counts())