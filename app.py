
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Prediksi Modus Operandi Pencurian",
    page_icon="🚔",
    layout="centered"
)

# =====================================
# 1. LOAD MODEL DAN PREPROCESSING
# =====================================

@st.cache_resource
def load_files():
    model = joblib.load("model_curas_xgboost.pkl")
    prep = joblib.load("preprocessing_curas.pkl")
    return model, prep


try:
    model, prep = load_files()

    encoder = prep["encoder_fitur"]

    nominal_encoder = encoder.named_transformers_["nominal"]
    ordinal_encoder = encoder.named_transformers_["pemetaan"]

    kategori_nominal = dict(zip(
        prep["nominal_cols"],
        nominal_encoder.categories_
    ))

    kategori_ordinal = dict(zip(
        prep["ordinal_cols"],
        ordinal_encoder.categories_
    ))

    semua_kategori = {
        **kategori_nominal,
        **kategori_ordinal
    }

    # Validasi kolom input
    kolom_input = [
        "JENIS KELAMIN KORBAN",
        "USIA KORBAN",
        "PEKERJAAN KORBAN",
        "DAERAH TINGGAL KORBAN",
        "TEMPAT KEJADIAN PENCURIAN",
        "DAERAH PERISTIWA",
        "WAKTU KEJADIAN",
        "HARI KEJADIAN",
        "PELAKU MENGGUNAKAN ALAT",
        "SASARAN KEJAHATAN",
        "JUMLAH KERUGIAN"
    ]

    for kolom in kolom_input:
        if kolom not in semua_kategori:
            raise ValueError(
                f"Kategori kolom '{kolom}' tidak ditemukan."
            )

        if kolom not in prep["feature_columns"]:
            raise ValueError(
                f"Kolom '{kolom}' tidak ditemukan dalam feature_columns."
            )

except Exception as e:
    st.error(f"Gagal memuat model atau preprocessing: {e}")
    st.stop()


# =====================================
# 2. JUDUL APLIKASI
# =====================================

st.title("🚔 Prediksi Modus Operandi Pencurian")

st.write(
    "Prediksi modus operandi berdasarkan karakteristik "
    "korban dan peristiwa pencurian."
)

st.info("Model: XGBoost | Training: setelah SMOTEN")


# =====================================
# 3. INPUT DATA
# =====================================

kolom_korban = [
    "JENIS KELAMIN KORBAN",
    "USIA KORBAN",
    "PEKERJAAN KORBAN",
    "DAERAH TINGGAL KORBAN"
]

kolom_kejadian = [
    "TEMPAT KEJADIAN PENCURIAN",
    "DAERAH PERISTIWA",
    "WAKTU KEJADIAN",
    "HARI KEJADIAN",
    "PELAKU MENGGUNAKAN ALAT",
    "SASARAN KEJAHATAN",
    "JUMLAH KERUGIAN"
]

input_data = {}

with st.form("form_prediksi"):

    st.subheader("1. Informasi Korban")

    for kolom in kolom_korban:

        options = [
            x for x in semua_kategori[kolom]
            if pd.notna(x)
        ]

        input_data[kolom] = st.selectbox(
            kolom.title(),
            options=options
        )

    st.subheader("2. Informasi Kejadian")

    for kolom in kolom_kejadian:

        options = [
            x for x in semua_kategori[kolom]
            if pd.notna(x)
        ]

        input_data[kolom] = st.selectbox(
            kolom.title(),
            options=options
        )

    tombol_prediksi = st.form_submit_button(
        "🔍 Prediksi Modus Operandi",
        use_container_width=True
    )


# =====================================
# 4. PROSES PREDIKSI
# =====================================

if tombol_prediksi:

    try:

        # Membuat DataFrame sesuai urutan training
        data_baru = pd.DataFrame(
            [input_data],
            columns=prep["feature_columns"]
        )

        # Tidak melakukan upper() atau normalisasi
        # karena kategori harus sama dengan saat training

        # Transformasi menggunakan encoder yang sudah fit
        hasil_encoding = encoder.transform(data_baru)

        # Membuat DataFrame hasil encoding
        X_encoded = pd.DataFrame(
            hasil_encoding,
            columns=prep["encoded_feature_columns"]
        )

        # Validasi jumlah fitur
        if hasattr(model, "n_features_in_"):
            if X_encoded.shape[1] != model.n_features_in_:
                raise ValueError(
                    f"Jumlah fitur tidak sesuai. "
                    f"Model membutuhkan {model.n_features_in_}, "
                    f"tetapi preprocessing menghasilkan "
                    f"{X_encoded.shape[1]} fitur."
                )

        # Prediksi probabilitas
        prob_awal = model.predict_proba(X_encoded)[0]

        # =====================================
        # 5. PEMETAAN KELAS TARGET
        # =====================================

        kelas_target = prep["encoder_target"].classes_

        probabilitas = np.zeros(
            len(kelas_target),
            dtype=float
        )

        for kelas, prob in zip(model.classes_, prob_awal):

            indeks = int(kelas)

            if indeks < 0 or indeks >= len(kelas_target):
                raise ValueError(
                    f"Indeks kelas {indeks} tidak valid."
                )

            probabilitas[indeks] = prob

        # =====================================
        # 6. HASIL PREDIKSI
        # =====================================

        kode_prediksi = int(np.argmax(probabilitas))

        hasil_prediksi = kelas_target[kode_prediksi]

        st.divider()

        st.subheader("3. Hasil Prediksi")

        st.success(
            f"Prediksi Modus Operandi: {hasil_prediksi}"
        )

        st.metric(
            "Probabilitas Prediksi",
            f"{probabilitas[kode_prediksi] * 100:.2f}%"
        )

        # Tabel probabilitas
        hasil = pd.DataFrame({
            "Modus Operandi": kelas_target,
            "Probabilitas (%)": probabilitas * 100
        }).sort_values(
            "Probabilitas (%)",
            ascending=False
        )

        st.subheader("Probabilitas Setiap Kelas MO")

        st.dataframe(
            hasil,
            use_container_width=True,
            hide_index=True
        )

        # Visualisasi
        st.bar_chart(
            hasil.set_index("Modus Operandi")[
                "Probabilitas (%)"
            ]
        )

        st.caption(
            "Hasil merupakan prediksi berdasarkan data pelatihan, "
            "bukan kepastian kejadian."
        )

    except Exception as e:

        st.error(f"Prediksi gagal: {e}")
