import joblib
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Prediksi Risiko Kardiovaskular", page_icon="🫀", layout="centered")

FITUR = ['gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'age_years']

@st.cache_resource
def load_model():
    return joblib.load('adaboost_cardio_model.pkl')

model = load_model()

# --- HEADER ---
st.title("🫀 Prediksi Risiko Penyakit Kardiovaskular")
st.info("Sistem berbasis **AdaBoost (Decision Stump)** — Proyek UAS Sains Data.")

# --- FORMULIR INPUT PASIEN ---
st.subheader("Masukkan Data Pasien")
col1, col2, col3 = st.columns(3)
opsi_level = {1: "1 - Normal", 2: "2 - Di atas normal", 3: "3 - Jauh di atas normal"}

with col1:
    st.markdown("**👤 Informasi Fisik**")
    age_years = st.number_input("Usia (Tahun)", 20, 100, 50)
    gender = st.selectbox("Jenis Kelamin", [1, 2], format_func=lambda x: "Wanita" if x == 1 else "Pria")
    height = st.number_input("Tinggi Badan (cm)", 100, 220, 165)
    weight = st.number_input("Berat Badan (kg)", 30, 200, 65)
    st.caption(f"BMI Otomatis: **{weight / ((height / 100) ** 2):.1f}**")

with col2:
    st.markdown("**🩺 Tanda Vital & Medis**")
    ap_hi = st.number_input("Tensi Sistolik (ap_hi)", 60, 240, 120)
    ap_lo = st.number_input("Tensi Diastolik (ap_lo)", 40, 180, 80)
    cholesterol = st.selectbox("Tingkat Kolesterol", [1, 2, 3], format_func=opsi_level.get)
    gluc = st.selectbox("Tingkat Glukosa", [1, 2, 3], format_func=opsi_level.get)

with col3:
    st.markdown("**🏃 Gaya Hidup**")
    smoke = st.radio("Merokok?", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
    alco = st.radio("Konsumsi Alkohol?", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
    active = st.radio("Olahraga Rutin?", [0, 1], format_func=lambda x: "Ya (Rutin)" if x == 1 else "Tidak")

# --- LOGIKA PREDIKSI ---
if st.button("🔍 Analisis Risiko", type="primary", use_container_width=True):
    if ap_hi <= ap_lo:
        st.warning("⚠️ Input tidak valid: Tensi Sistolik (atas) harus lebih tinggi daripada Diastolik (bawah)!")
        st.stop()

    data_pasien = pd.DataFrame(
        [[gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active, age_years]],
        columns=FITUR
    )
    hasil = model.predict(data_pasien)[0]
    proba = model.predict_proba(data_pasien)[0]
    keyakinan = max(proba) * 100

    st.subheader("Hasil Analisis")
    if hasil == 1:
        st.error("🚨 **Risiko Tinggi!** Disarankan memantau tekanan darah dan berkonsultasi dengan dokter.")
    else:
        st.success("✅ **Risiko Rendah!** Pertahankan pola makan sehat dan olahraga rutin.")

    c1, c2 = st.columns(2)
    c1.metric("Peluang Risiko Rendah (0)", f"{proba[0] * 100:.1f}%")
    c2.metric("Peluang Risiko Tinggi (1)", f"{proba[1] * 100:.1f}%")
    st.progress(int(keyakinan) / 100, text=f"Tingkat Keyakinan Utama Model: {keyakinan:.1f}%")

    # ==========================================================================
    # PROSES PENGAMBILAN KEPUTUSAN ADABOOST (VERSI SEDERHANA)
    # ==========================================================================
    st.divider()
    st.subheader("⚙️ Proses Pengambilan Keputusan AdaBoost")
    st.caption(
        "AdaBoost menggabungkan banyak pohon keputusan 1-tingkat (**Decision Stump**) secara berurutan. "
        "Setiap pohon mengecek **1 fitur medis**, memberi tebakan (**0** atau **1**), lalu dikalikan **bobot kepercayaannya (α)**."
    )

    # 1. Ambil alat Scaler dan model AdaBoost dari dalam Pipeline
    scaler = None
    adaboost = model.named_steps['adaboost']
    for nama_langkah, alat in model.steps:
        if isinstance(alat, StandardScaler):
            scaler = alat

    # 2. Ubah angka input pasien ke skala standar (jika model memakai StandardScaler)
    if scaler is not None:
        data_scaled = scaler.transform(data_pasien)
    else:
        data_scaled = data_pasien.values

    # 3. Cek keputusan dan bobot dari setiap Decision Stump satu per satu
    daftar_proses = []
    skor_kumulatif = 0.0
    total_bobot_sehat = 0.0
    total_bobot_berisiko = 0.0

    nomor_stump = 1
    for pohon, bobot in zip(adaboost.estimators_, adaboost.estimator_weights_):
        bobot_angka = float(bobot)
        indeks_fitur = pohon.tree_.feature[0]
        batas_scaled = pohon.tree_.threshold[0]

        # Terjemahkan aturan pohon ke satuan asli pasien agar mudah dibaca
        if indeks_fitur >= 0:
            nama_fitur = FITUR[indeks_fitur]
            nilai_pasien = data_pasien.iloc[0, indeks_fitur]

            if scaler is not None:
                # Rumus kebalikan StandardScaler: rata-rata + (batas_scaled * standar_deviasi)
                batas_asli = scaler.mean_[indeks_fitur] + (batas_scaled * scaler.scale_[indeks_fitur])
            else:
                batas_asli = batas_scaled

            if nilai_pasien <= batas_asli:
                aturan = f"{nama_fitur} ({nilai_pasien}) <= {batas_asli:.2f}"
            else:
                aturan = f"{nama_fitur} ({nilai_pasien}) > {batas_asli:.2f}"
        else:
            nama_fitur = "Konstan"
            aturan = "Tanpa aturan fitur"

        # Tebakan dari 1 pohon ini (0 = Sehat, 1 = Berisiko)
        tebakan = int(pohon.predict(data_scaled)[0])

        # Jika menebak 1 (Berisiko), skor ditambah (+bobot). Jika 0 (Sehat), skor dikurangi (-bobot).
        if tebakan == 1:
            kontribusi = bobot_angka
            total_bobot_berisiko = total_bobot_berisiko + bobot_angka
            label_tebakan = "1 (Berisiko)"
        else:
            kontribusi = -bobot_angka
            total_bobot_sehat = total_bobot_sehat + bobot_angka
            label_tebakan = "0 (Sehat)"

        skor_kumulatif = skor_kumulatif + kontribusi

        daftar_proses.append({
            "Stump": nomor_stump,
            "Fitur": nama_fitur,
            "Evaluasi Aturan Pasien": aturan,
            "Tebakan Stump": label_tebakan,
            "Bobot (α)": round(bobot_angka, 4),
            "Kontribusi Skor": round(kontribusi, 4),
            "Skor Kumulatif": round(skor_kumulatif, 4)
        })
        nomor_stump = nomor_stump + 1

    df_proses = pd.DataFrame(daftar_proses)

    # 4. Tampilkan ringkasan angka voting
    m1, m2, m3 = st.columns(3)
    m1.metric("Jumlah Decision Stump", f"{len(df_proses)} Stump")
    m2.metric("Total Bobot Sehat (0)", f"{total_bobot_sehat:.3f}")
    m3.metric("Total Bobot Berisiko (1)", f"{total_bobot_berisiko:.3f}")

    # 5. Tampilkan grafik perbandingan bobot dan pergerakan skor
    g1, g2 = st.columns([1, 1.4])
    with g1:
        st.markdown("**1. Perbandingan Total Bobot Suara:**")
        grafik_suara = pd.Series({
            "Sehat (0)": round(total_bobot_sehat, 3),
            "Berisiko (1)": round(total_bobot_berisiko, 3)
        })
        st.bar_chart(grafik_suara)
        st.caption("Total bobot suara lebih besar menentukan hasil akhir.")

    with g2:
        st.markdown("**2. Pergerakan Skor dari Stump 1 s/d Akhir:**")
        st.line_chart(df_proses.set_index("Stump")["Skor Kumulatif"])
        st.caption("Nilai > 0 mengarah ke **Risiko Tinggi (1)**, nilai < 0 ke **Risiko Rendah (0)**.")

    # 6. Tampilkan tabel rincian setiap stump
    with st.expander("📋 Lihat Rincian Aturan Setiap Decision Stump", expanded=True):
        st.dataframe(df_proses, use_container_width=True, hide_index=True)