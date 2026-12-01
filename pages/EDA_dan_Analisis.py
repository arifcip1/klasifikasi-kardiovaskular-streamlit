import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE

st.set_page_config(page_title="EDA & Analisis Model", page_icon="📊", layout="wide")

FITUR = ['gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'age_years']

# Kamus label agar nama kolom mudah dibaca manusia di dropdown
LABEL_NUMERIK = {
    'age_years': 'Usia (age_years)',
    'height': 'Tinggi Badan (height)',
    'weight': 'Berat Badan (weight)',
    'ap_hi': 'Tensi Sistolik (ap_hi)',
    'ap_lo': 'Tensi Diastolik (ap_lo)',
    'bmi': 'Indeks Massa Tubuh (BMI)'
}

# Fungsi sederhana (if-elif-else) untuk mengelompokkan kategori tekanan darah
def kelompokkan_tensi(baris):
    if baris['ap_hi'] < 120 and baris['ap_lo'] < 80:
        return '1. Normal (<120/80)'
    elif baris['ap_hi'] < 140 and baris['ap_lo'] < 90:
        return '2. Pra-Hipertensi'
    else:
        return '3. Hipertensi (>=140/90)'

@st.cache_resource
def load_model():
    return joblib.load('adaboost_cardio_model.pkl')

# Tanda garis bawah (_) pada _model memberi tahu Streamlit agar tidak meng-hash objek model
@st.cache_data
def siapkan_data_analisis(_model):
    # 1. Baca data mentah
    df_mentah = pd.read_csv('cardio_train.csv', sep=';')
    
    # 2. Ubah usia dari hari ke tahun
    df_clean = df_mentah.copy()
    df_clean['age_years'] = (df_clean['age'] / 365.25).round(1)
    
    # 3. Hitung berapa banyak data tidak logis (outlier) sebelum dihapus
    audit_outlier = {
        "Tensi Sistolik (< 60 atau > 240)": int(((df_clean['ap_hi'] < 60) | (df_clean['ap_hi'] > 240)).sum()),
        "Tensi Diastolik (< 40 atau > 180)": int(((df_clean['ap_lo'] < 40) | (df_clean['ap_lo'] > 180)).sum()),
        "Tensi Terbalik (ap_hi <= ap_lo)": int((df_clean['ap_hi'] <= df_clean['ap_lo']).sum()),
        "Tinggi Badan (< 100 atau > 220 cm)": int(((df_clean['height'] < 100) | (df_clean['height'] > 220)).sum()),
        "Berat Badan (< 30 kg)": int((df_clean['weight'] < 30).sum()),
    }
    
    # 4. Saring hanya data yang valid secara medis
    df_clean = df_clean.query(
        "60 <= ap_hi <= 240 and 40 <= ap_lo <= 180 and ap_hi > ap_lo and 100 <= height <= 220 and weight >= 30"
    ).copy()
    
    # 5. Tambah kolom bantuan khusus untuk grafik EDA (BMI, kelompok usia, kategori tensi)
    df_eda = df_clean.copy()
    df_eda['bmi'] = (df_eda['weight'] / ((df_eda['height'] / 100) ** 2)).round(1)
    df_eda['kelompok_usia'] = pd.cut(
        df_eda['age_years'],
        bins=[0, 39, 49, 59, 120],
        labels=['< 40 Thn', '40-49 Thn', '50-59 Thn', '60+ Thn']
    )
    df_eda['kategori_tensi'] = df_eda.apply(kelompokkan_tensi, axis=1)
    
    # 6. Simulasi pembagian data 80:20, StandardScaler, dan SMOTE
    X = df_clean[FITUR]
    y = df_clean['cardio']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FITUR)
    
    smote = SMOTE(random_state=42)
    _, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
    
    # 7. Hitung nilai evaluasi model pada 20% data uji
    y_pred = _model.predict(X_test)
    evaluasi = {
        "accuracy": accuracy_score(y_test, y_pred) * 100,
        "precision": precision_score(y_test, y_pred) * 100,
        "recall": recall_score(y_test, y_pred) * 100,
        "f1": f1_score(y_test, y_pred) * 100,
        "cm": confusion_matrix(y_test, y_pred)
    }
    
    info_prep = {
        "audit_outlier": audit_outlier,
        "missing_values": int(df_mentah.isnull().sum().sum()),
        "duplikat": int(df_mentah.duplicated().sum()),
        "sebelum_smote": y_train.value_counts().to_dict(),
        "sesudah_smote": y_train_smote.value_counts().to_dict(),
        "sample_scaled": X_train_scaled.head(5).round(3)
    }
    
    return df_mentah, df_clean, df_eda, info_prep, evaluasi

# Jalankan pemuatan model dan data
model = load_model()
df_mentah, df_clean, df_eda, info_prep, evaluasi = siapkan_data_analisis(model)

st.title("📊 EDA, Data Preprocessing & Evaluasi Model")

# ==============================================================================
# BAGIAN A: DATA PREPROCESSING
# ==============================================================================
st.header("A. Tahapan Data Preprocessing")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Data Mentah Awal", f"{len(df_mentah):,} baris")
m2.metric("Data Bersih Akhir", f"{len(df_clean):,} baris", delta=f"-{len(df_mentah) - len(df_clean):,} outlier")
m3.metric("Missing Values (Null)", f"{info_prep['missing_values']} sel")
m4.metric("Data Duplikat", f"{info_prep['duplikat']} baris")

col_audit1, col_audit2 = st.columns([1.2, 1])
with col_audit1:
    st.markdown("**1. Audit Pembersihan Outlier (Ambang Batas Klinis):**")
    df_audit = pd.DataFrame(
        list(info_prep["audit_outlier"].items()),
        columns=["Aturan Pembersihan Klinis", "Jumlah Baris Dibuang"]
    )
    st.dataframe(df_audit, use_container_width=True, hide_index=True)

with col_audit2:
    st.markdown("**2. Ringkasan 6 Langkah Preprocessing:**")
    st.markdown("""
    1. **Feature Transformation:** Konversi `age` (hari) $\\rightarrow$ `age_years` (`/ 365.25`).
    2. **Outlier Filtering:** Hapus data tensi & fisik di luar batas wajar medis.
    3. **Feature Selection:** Buang kolom `id` & `age` mentah (tersisa 11 fitur).
    4. **Train-Test Split:** Bagi 80% Latih (54.910) : 20% Uji (13.728) *stratified*.
    5. **StandardScaler:** Menyamakan skala fitur (Mean = 0, Std = 1).
    6. **SMOTE:** Menyeimbangkan proporsi kelas pada data latih.
    """)

mode_tabel = st.radio(
    "Pilih sampel tabel yang ingin dilihat:",
    ["Data Mentah (10 Baris Pertama)", "Data Bersih & Fitur Baru (10 Baris Pertama)", "Hasil StandardScaler (5 Baris Data Latih)"],
    horizontal=True
)
if mode_tabel == "Data Mentah (10 Baris Pertama)":
    st.dataframe(df_mentah.head(10), use_container_width=True)
elif mode_tabel == "Data Bersih & Fitur Baru (10 Baris Pertama)":
    st.dataframe(df_clean[FITUR + ['cardio']].head(10), use_container_width=True)
else:
    st.dataframe(info_prep["sample_scaled"], use_container_width=True)

st.markdown("**3. Dampak Penyeimbangan Kelas SMOTE (Pada 80% Data Latih):**")
sm1, sm2 = st.columns(2)
with sm1:
    s_before = pd.Series({"Sehat (0)": info_prep["sebelum_smote"][0], "Berisiko (1)": info_prep["sebelum_smote"][1]})
    st.bar_chart(s_before)
    st.caption(f"Sebelum SMOTE — Sehat: {s_before['Sehat (0)']:,} | Berisiko: {s_before['Berisiko (1)']:,}")
with sm2:
    s_after = pd.Series({"Sehat (0)": info_prep["sesudah_smote"][0], "Berisiko (1)": info_prep["sesudah_smote"][1]})
    st.bar_chart(s_after)
    st.caption(f"Sesudah SMOTE — Sehat: {s_after['Sehat (0)']:,} | Berisiko: {s_after['Berisiko (1)']:,} (Seimbang 50:50)")

st.divider()

# ==============================================================================
# BAGIAN B: EDA UNIVARIAT & DISTRIBUSI
# ==============================================================================
st.header("B. Exploratory Data Analysis (Univariat & Distribusi)")
st.markdown("**1. Statistik Deskriptif Fitur Numerik:**")

# Memecah pembuatan tabel statistik agar mudah dibaca langkah demi langkah
fitur_numerik = ['age_years', 'height', 'weight', 'ap_hi', 'ap_lo', 'bmi']
tabel_stat = df_eda[fitur_numerik].describe().T
tabel_stat = tabel_stat[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
tabel_stat = tabel_stat.rename(columns={'50%': 'median'})
tabel_stat['IQR'] = tabel_stat['75%'] - tabel_stat['25%']
st.dataframe(tabel_stat.round(2), use_container_width=True)

col_dist1, col_dist2 = st.columns([1.3, 1])
with col_dist1:
    st.markdown("**2. Sebaran Distribusi Fitur Numerik (Histogram):**")
    pilih_num = st.selectbox("Pilih fitur numerik:", fitur_numerik, format_func=LABEL_NUMERIK.get)
    
    # Membagi rentang angka menjadi 15 kelompok (bin) untuk histogram
    kelompok_angka = pd.cut(df_eda[pilih_num], bins=15)
    jumlah_per_kelompok = kelompok_angka.value_counts().sort_index()
    jumlah_per_kelompok.index = [f"{int(i.left)}-{int(i.right)}" for i in jumlah_per_kelompok.index]
    
    st.bar_chart(jumlah_per_kelompok)
    st.caption(f"Mean: **{df_eda[pilih_num].mean():.2f}** | Median: **{df_eda[pilih_num].median():.2f}** | Std Dev: **{df_eda[pilih_num].std():.2f}**")

with col_dist2:
    st.markdown("**3. Distribusi Fitur Kategorikal:**")
    pilih_kat = st.selectbox("Pilih fitur kategorikal:", ['cardio', 'cholesterol', 'gluc', 'gender', 'smoke', 'alco', 'active'])
    
    kat_counts = df_eda[pilih_kat].value_counts().sort_index()
    kat_counts.index = [f"Kategori {i}" for i in kat_counts.index]
    st.bar_chart(kat_counts)
    st.caption(f"Jumlah total sampel per kategori pada variabel **{pilih_kat}**.")

st.divider()

# ==============================================================================
# BAGIAN C: HUBUNGAN ANTAR FITUR (BIVARIAT & MULTIVARIAT)
# ==============================================================================
st.header("C. Hubungan Antar Fitur (Bivariat & Multivariat)")
corr_matrix = df_clean[FITUR + ['cardio']].corr().round(2)

col_corr1, col_corr2 = st.columns([1.45, 1])
with col_corr1:
    st.markdown("**1. Heatmap Korelasi Pearson (Multivariat):**")
    # Mengubah tabel matriks menjadi format panjang (Fitur 1, Fitur 2, Korelasi) untuk Altair
    corr_panjang = corr_matrix.reset_index().melt(id_vars='index')
    corr_panjang.columns = ['Fitur 1', 'Fitur 2', 'Korelasi']

    # Lapisan 1: Kotak warna heatmap
    kotak_corr = alt.Chart(corr_panjang).mark_rect().encode(
        x=alt.X('Fitur 1:N', title=None, sort=FITUR + ['cardio']),
        y=alt.Y('Fitur 2:N', title=None, sort=FITUR + ['cardio']),
        color=alt.Color('Korelasi:Q', scale=alt.Scale(scheme='redblue', domain=[-1, 1], reverse=True)),
        tooltip=['Fitur 1', 'Fitur 2', 'Korelasi']
    )
    # Lapisan 2: Angka korelasi di tengah kotak
    teks_corr = alt.Chart(corr_panjang).mark_text(fontSize=10).encode(
        x=alt.X('Fitur 1:N', sort=FITUR + ['cardio']),
        y=alt.Y('Fitur 2:N', sort=FITUR + ['cardio']),
        text=alt.Text('Korelasi:Q', format='.2f')
    )
    st.altair_chart((kotak_corr + teks_corr).properties(height=460), use_container_width=True)

with col_corr2:
    st.markdown("**2. Peringkat Korelasi terhadap Target (`cardio`):**")
    corr_target = corr_matrix['cardio'].drop('cardio').sort_values(ascending=False)
    st.bar_chart(corr_target)
    st.caption("Korelasi positif tertinggi menunjukkan pemicu utama risiko penyakit kardiovaskular.")

biv1, biv2 = st.columns(2)
with biv1:
    st.markdown("**3. Persentase Risiko Sakit (%) per Kelompok Usia:**")
    risiko_usia = df_eda.groupby('kelompok_usia', observed=False)['cardio'].mean() * 100
    st.bar_chart(risiko_usia)

with biv2:
    st.markdown("**4. Persentase Risiko Sakit (%) per Kategori Tensi:**")
    risiko_tensi = df_eda.groupby('kategori_tensi')['cardio'].mean() * 100
    st.bar_chart(risiko_tensi)

st.markdown("**5. Perbandingan Rata-Rata Fitur Klinis: Sehat (0) vs Berisiko (1):**")
mean_by_target = df_eda.groupby('cardio')[['age_years', 'ap_hi', 'ap_lo', 'weight', 'bmi']].mean().round(2)
mean_by_target.index = ['Sehat (0)', 'Berisiko (1)']
st.dataframe(mean_by_target, use_container_width=True)

c_tab1, c_tab2 = st.columns(2)
with c_tab1:
    st.markdown("**6. Analisis Silang Fitur Kategorikal vs Target:**")
    fitur_biv = st.selectbox("Pilih fitur kategorikal:", ['cholesterol', 'gluc', 'gender', 'smoke', 'alco', 'active'], key="biv_select")
    tabel_jumlah = pd.crosstab(df_eda[fitur_biv], df_eda['cardio'])
    tabel_jumlah.columns = ['Sehat (0)', 'Berisiko (1)']
    st.bar_chart(tabel_jumlah)

with c_tab2:
    st.markdown(f"**Tabel Tabulasi Silang & Persentase Risiko (`{fitur_biv}`):**")
    tabel_persen = pd.crosstab(df_eda[fitur_biv], df_eda['cardio'], normalize='index') * 100
    tabel_persen.columns = ['% Sehat (0)', '% Berisiko (1)']
    gabungan_tabel = pd.concat([tabel_jumlah, tabel_persen.round(1)], axis=1)
    st.dataframe(gabungan_tabel, use_container_width=True)

st.markdown("**7. Scatter Plot Hubungan 2 Fitur Numerik:**")
sc1, sc2 = st.columns(2)
x_axis = sc1.selectbox("Sumbu X:", ['ap_hi', 'age_years', 'height', 'weight', 'bmi'], index=0)
y_axis = sc2.selectbox("Sumbu Y:", ['ap_lo', 'ap_hi', 'weight', 'bmi', 'age_years'], index=0)

df_sampel = df_eda.sample(1500, random_state=42).copy()
df_sampel['Status'] = df_sampel['cardio'].map({0: 'Sehat (0)', 1: 'Berisiko (1)'})
if x_axis == y_axis:
    st.warning("Pilih dua fitur yang berbeda untuk Sumbu X dan Sumbu Y.")
else:
    st.scatter_chart(df_sampel, x=x_axis, y=y_axis, color='Status')

st.divider()

# ==============================================================================
# BAGIAN D: PERFORMA & INTERPRETASI MODEL
# ==============================================================================
st.header("D. Evaluasi & Feature Importance Model AdaBoost")

ev1, ev2, ev3, ev4 = st.columns(4)
ev1.metric("Accuracy (Data Uji 20%)", f"{evaluasi['accuracy']:.2f}%")
ev2.metric("Precision", f"{evaluasi['precision']:.2f}%")
ev3.metric("Recall", f"{evaluasi['recall']:.2f}%")
ev4.metric("F1-Score", f"{evaluasi['f1']:.2f}%")

col_ev1, col_ev2 = st.columns([1, 1.4])
with col_ev1:
    st.markdown("**Heatmap Confusion Matrix (13.728 Data Uji):**")
    cm = evaluasi["cm"]
    cm_df = pd.DataFrame([
        {"Aktual": "Sehat (0)", "Prediksi": "Sehat (0)", "Jumlah": int(cm[0, 0]), "Label": f"TN: {cm[0, 0]:,}"},
        {"Aktual": "Sehat (0)", "Prediksi": "Berisiko (1)", "Jumlah": int(cm[0, 1]), "Label": f"FP: {cm[0, 1]:,}"},
        {"Aktual": "Berisiko (1)", "Prediksi": "Sehat (0)", "Jumlah": int(cm[1, 0]), "Label": f"FN: {cm[1, 0]:,}"},
        {"Aktual": "Berisiko (1)", "Prediksi": "Berisiko (1)", "Jumlah": int(cm[1, 1]), "Label": f"TP: {cm[1, 1]:,}"},
    ])
    kotak_cm = alt.Chart(cm_df).mark_rect().encode(
        x=alt.X('Prediksi:N', title='Hasil Prediksi Model'),
        y=alt.Y('Aktual:N', title='Kondisi Aktual Pasien'),
        color=alt.Color('Jumlah:Q', scale=alt.Scale(scheme='blues'), legend=None),
        tooltip=['Aktual', 'Prediksi', 'Jumlah']
    )
    teks_cm = alt.Chart(cm_df).mark_text(fontSize=14, fontWeight='bold').encode(
        x='Prediksi:N',
        y='Aktual:N',
        text='Label:N'
    )
    st.altair_chart((kotak_cm + teks_cm).properties(height=300), use_container_width=True)

with col_ev2:
    st.markdown("**Bobot Pengaruh Fitur (Feature Importance AdaBoost):**")
    pengaruh = pd.Series(model.named_steps['adaboost'].feature_importances_ * 100, index=FITUR).sort_values(ascending=False)
    st.bar_chart(pengaruh)