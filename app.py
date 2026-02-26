import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import os
import time

# Konfigurasi halaman
st.set_page_config(
    page_title="Cauliflower Disease Detector",
    page_icon="🥦",
    layout="centered",
    initial_sidebar_state="expanded"
)

# CSS Custom
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .block-container { padding-top: 2rem; }

    .title-box {
        background: linear-gradient(135deg, #1a472a 0%, #2d6a4f 50%, #40916c 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(64, 145, 108, 0.3);
    }
    .title-box h1 { color: #d8f3dc; font-size: 2rem; margin: 0; }
    .title-box p  { color: #b7e4c7; margin: 0.5rem 0 0 0; font-size: 1rem; }

    .result-card {
        background: #1c1c2e;
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 1rem;
        border: 1px solid #40916c;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    }
    .result-healthy   { border-color: #52b788; }
    .result-black-rot { border-color: #e63946; }
    .result-insect    { border-color: #f4a261; }

    .label-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 50px;
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    .badge-healthy   { background: #1b4332; color: #52b788; }
    .badge-black-rot { background: #3d0c11; color: #e63946; }
    .badge-insect    { background: #3d2300; color: #f4a261; }

    .conf-bar-wrap {
        background: #2a2a3e;
        border-radius: 50px;
        height: 10px;
        margin: 4px 0 12px 0;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        border-radius: 50px;
        transition: width 0.6s ease;
    }
    .info-box {
        background: #1e2235;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-top: 0.5rem;
        font-size: 0.9rem;
        color: #a0a8c0;
    }
</style>
""", unsafe_allow_html=True)

# Konstanta
CLASS_NAMES  = ['Black Rot', 'Healthy', 'Insect Hole']
CLASS_INFO   = {
    'Healthy': {
        'desc': 'Daun kembang kol dalam kondisi sehat, tidak terinfeksi penyakit.',
        'action': '✅ Tidak ada tindakan khusus yang diperlukan. Pertahankan perawatan rutin.',
        'color': '#52b788',
        'badge': 'badge-healthy',
        'card': 'result-healthy',
        'emoji': '🌿'
    },
    'Black Rot': {
        'desc': 'Daun terinfeksi Black Rot (Xanthomonas campestris) — infeksi bakteri yang menyebabkan urat daun menghitam dan area nekrotik kekuningan.',
        'action': '⚠️ Segera pisahkan tanaman yang terinfeksi. Gunakan bakterisida berbasis tembaga dan pastikan drainase lahan baik.',
        'color': '#e63946',
        'badge': 'badge-black-rot',
        'card': 'result-black-rot',
        'emoji': '🦠'
    },
    'Insect Hole': {
        'desc': 'Daun menunjukkan kerusakan akibat serangan serangga — terdapat lubang-lubang yang disebabkan oleh hama pemakan daun.',
        'action': '⚠️ Lakukan inspeksi langsung pada tanaman. Gunakan pestisida organik atau insektisida sesuai anjuran dan pasang perangkap serangga.',
        'color': '#f4a261',
        'badge': 'badge-insect',
        'card': 'result-insect',
        'emoji': '🐛'
    }
}

# Load Model
@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    return tf.keras.models.load_model(model_path)

# Prediction
def predict(model, image: Image.Image, img_size: tuple, rescale: bool) -> tuple:
    img = image.convert('RGB').resize(img_size, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    if rescale:
        arr /= 255.0
    arr = np.expand_dims(arr, axis=0)
    probs = model.predict(arr, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    return CLASS_NAMES[pred_idx], float(np.max(probs)), probs

# Header
st.markdown("""
<div class="title-box">
    <h1>🥦 Cauliflower Disease Detector</h1>
    <p>Deteksi penyakit daun kembang kol menggunakan deep learning</p>
</div>
""", unsafe_allow_html=True)

# Sidebar — Konfigurasi
with st.sidebar:
    st.header("⚙️ Konfigurasi Model")

    # Pilih model file
    model_files = [f for f in os.listdir('.') if f.endswith('.keras') or f.endswith('.h5')]
    if not model_files:
        st.error("Tidak ada file model (.keras / .h5) ditemukan di folder ini.")
        st.stop()

    selected_model = st.selectbox("🤖 Pilih Model", model_files)

    # Image size
    img_size_option = st.selectbox("📐 Image Size", ["384×384", "224×224", "150×150"])
    size_map = {"224×224": (224,224), "150×150": (150,150), "384×384": (384,384)}
    IMG_SIZE = size_map[img_size_option]

    # Rescale toggle
    use_rescale = st.toggle(
        "Rescale 1./255",
        value=False,
        help="Aktifkan jika model menggunakan MobileNetV2/Pure CNN. Matikan jika EfficientNetV2S dengan include_preprocessing=True."
    )

    st.divider()
    st.markdown("**📋 Kelas yang dideteksi:**")
    for cls, info in CLASS_INFO.items():
        st.markdown(f"{info['emoji']} **{cls}**")

    st.divider()
    st.caption("Cauliflower Leaf Diseases Dataset\nHealthy • Black Rot • Insect Hole")

# Load model dengan spinner
with st.spinner(f"Memuat model `{selected_model}`..."):
    model = load_model(selected_model)
st.success(f"✅ Model `{selected_model}` berhasil dimuat!", icon="🤖")

# Upload Gambar
st.markdown("### 📤 Upload Gambar Daun")
uploaded_files = st.file_uploader(
    "Pilih satu atau beberapa gambar daun kembang kol",
    type=['jpg', 'jpeg', 'png', 'bmp'],
    accept_multiple_files=True,
    help="Format yang didukung: JPG, JPEG, PNG, BMP"
)

if not uploaded_files:
    st.markdown("""
    <div class="info-box">
        📌 <b>Cara penggunaan:</b><br>
        1. Pilih model di sidebar kiri<br>
        2. Pastikan Image Size sesuai dengan yang dipakai saat training<br>
        3. Upload satu atau lebih gambar daun kembang kol<br>
        4. Hasil prediksi akan muncul secara otomatis
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Prediksi & Tampilkan Hasil
st.markdown(f"### 🔍 Hasil Prediksi ({len(uploaded_files)} gambar)")

for uploaded_file in uploaded_files:
    image = Image.open(uploaded_file)

    col_img, col_result = st.columns([1, 1.4], gap="medium")

    with col_img:
        st.image(image, caption=uploaded_file.name, use_container_width=True)
        st.caption(f"Ukuran asli: {image.size[0]}×{image.size[1]} px")

    with col_result:
        with st.spinner("Menganalisis..."):
            t0 = time.time()
            pred_class, confidence, probs = predict(model, image, IMG_SIZE, use_rescale)
            elapsed = time.time() - t0

        info = CLASS_INFO[pred_class]

        # Badge label
        st.markdown(f"""
        <div class="result-card {info['card']}">
            <span class="label-badge {info['badge']}">{info['emoji']} {pred_class}</span>
            <p style="color:#c8d0e7; margin:0 0 1rem 0; font-size:0.9rem;">{info['desc']}</p>
        """, unsafe_allow_html=True)

        # Confidence bars
        bar_colors = {
            'Black Rot': '#e63946',
            'Healthy':   '#52b788',
            'Insect Hole': '#f4a261'
        }
        for i, cls in enumerate(CLASS_NAMES):
            pct = float(probs[i]) * 100
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; color:#a0a8c0; font-size:0.85rem;">
                <span>{cls}</span><span>{pct:.1f}%</span>
            </div>
            <div class="conf-bar-wrap">
                <div class="conf-bar-fill" style="width:{pct}%; background:{bar_colors[cls]};"></div>
            </div>
            """, unsafe_allow_html=True)

        # Rekomendasi & waktu inferensi
        st.markdown(f"""
            <p style="color:#a0a8c0; font-size:0.85rem; margin-top:0.8rem;">{info['action']}</p>
            <p style="color:#5a6080; font-size:0.75rem; margin:0;">⏱️ Waktu inferensi: {elapsed*1000:.1f} ms</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
