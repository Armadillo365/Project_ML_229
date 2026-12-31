"""
Streamlit Web App:
Sentiment Analysis and Complaint Classification of Public Transportation
Passenger Reviews Using BERT and RoBERTa

UMM Machine Learning Final Exam (Version 2.0)
"""

import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TransitPulse AI — BERT vs RoBERTa",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# CUSTOM MODERN CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }
    .hero-box h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-box p {
        margin: 0;
        font-size: 0.98rem;
        color: #dbeafe;
    }

    .model-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .model-card h3 {
        margin: 0 0 0.6rem 0;
        font-size: 1.15rem;
        color: #0f172a;
    }

    .badge {
        display: inline-block;
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
        letter-spacing: 0.01em;
    }
    .badge-positive {
        background-color: #dcfce7;
        color: #166534;
    }
    .badge-neutral {
        background-color: #fef3c7;
        color: #92400e;
    }
    .badge-negative {
        background-color: #fee2e2;
        color: #991b1b;
    }
    .badge-complaint {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 8px;
        background-color: #eff6ff;
        color: #1d4ed8;
        font-size: 0.84rem;
        font-weight: 600;
        margin-top: 0.45rem;
    }

    .kpi-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        text-align: center;
    }
    .kpi-card .kpi-val {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
    }
    .kpi-card .kpi-lbl {
        font-size: 0.82rem;
        color: #64748b;
        margin-top: 0.2rem;
    }

    .small-note {
        font-size: 0.84rem;
        color: #475569;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# CONSTANTS & PATHS
# -----------------------------------------------------------------------------
LABEL_NAMES = ["Negative", "Neutral", "Positive"]
LABEL_COLORS = {"Negative": "#ef4444", "Neutral": "#f59e0b", "Positive": "#22c55e"}
BADGE_CLASS = {
    "Negative": "badge-negative",
    "Neutral": "badge-neutral",
    "Positive": "badge-positive",
}

BERT_MODEL_DIR = Path("models/bert_sentiment")
ROBERTA_MODEL_DIR = Path("models/roberta_sentiment")
METRICS_JSON_PATH = Path("metrics/results.json")

SAMPLE_REVIEWS = [
    "Great app and very friendly driver! Arrived quickly and the fare was reasonable.",
    "The app keeps crashing and showing an error whenever I try to book a ride.",
    "Rates are too high today and I was charged twice for a canceled trip.",
    "Fix your GPS please, it is glitching a little, otherwise the trip was okay.",
    "Worst experience ever, the driver was rude and arrived 25 minutes late.",
]

COMPLAINT_KEYWORDS = {
    "App & Technical Issue": [
        "app", "bug", "error", "crash", "glitch", "freeze", "hang", "login",
        "update", "gps", "map", "location", "loading", "slow", "screen", "otp",
    ],
    "Pricing & Billing": [
        "price", "fare", "cost", "rate", "charge", "charged", "double", "refund",
        "expensive", "money", "payment", "card", "fee", "overpriced", "bill", "surge",
    ],
    "Driver & Service": [
        "driver", "rude", "late", "delay", "delayed", "cancel", "canceled",
        "cancelled", "wait", "waiting", "customer care", "support", "service",
        "behavior", "attitude", "pickup",
    ],
    "Safety & Security": [
        "safe", "safety", "unsafe", "scam", "fraud", "danger", "dangerous",
        "harass", "threat", "police", "emergency", "stolen", "security",
    ],
}

# -----------------------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9'\s.,!?]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def classify_complaint(text: str, sentiment: str) -> str:
    """Rule-based complaint categorization for Negative/Neutral reviews."""
    if sentiment == "Positive":
        return "Tidak ada keluhan (Ulasan Positif)"

    cleaned = clean_text(text)
    scores = {}
    for category, keywords in COMPLAINT_KEYWORDS.items():
        hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", cleaned))
        scores[category] = hits

    best_cat, best_hits = max(scores.items(), key=lambda x: x[1])
    if best_hits == 0:
        return "Keluhan Umum / Lainnya"
    return best_cat


@st.cache_resource(show_spinner=False)
def load_transformer_pipeline(model_dir: str):
    """Loads fine-tuned Hugging Face sequence classification model if available."""
    path = Path(model_dir)
    if not (path.exists() and (path / "config.json").exists()):
        return None, None
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path))
        model.eval()
        return tokenizer, model
    except Exception:
        return None, None


def predict_with_model(text: str, tokenizer, model):
    import torch

    cleaned = clean_text(text)
    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    pred_idx = int(np.argmax(probs))
    return LABEL_NAMES[pred_idx], {
        LABEL_NAMES[i]: float(probs[i]) for i in range(len(LABEL_NAMES))
    }


def predict_demo_fallback(text: str, model_variant: str):
    """
    Lightweight keyword-based fallback used ONLY when trained model weights
    in ./models/ are not present yet (clearly labeled as Preview Mode).
    """
    t = clean_text(text)
    neg_words = {
        "bad", "worst", "terrible", "horrible", "awful", "rude", "late", "crash",
        "crashing", "error", "bug", "twice", "expensive", "high", "cancel",
        "canceled", "cancelled", "never", "glitch", "glitching", "delay", "poor",
        "scam", "unsafe", "hang", "problem", "issue", "not", "don't", "can't",
    }
    pos_words = {
        "good", "great", "excellent", "awesome", "amazing", "nice", "fast",
        "friendly", "helpful", "safe", "easy", "convenient", "best", "love",
        "smooth", "reasonable", "quick", "clean", "happy", "polite",
    }
    neu_words = {"okay", "ok", "average", "fine", "normal", "decent", "sometimes", "fix"}

    tokens = set(re.findall(r"[a-z']+", t))
    n_neg = len(tokens & neg_words)
    n_pos = len(tokens & pos_words)
    n_neu = len(tokens & neu_words)

    # Slight deterministic difference between BERT and RoBERTa preview scores
    bias = np.array([0.08, 0.05, 0.08]) if model_variant == "BERT" else np.array([0.12, 0.04, 0.14])
    raw = np.array([n_neg + 0.15, n_neu + 0.15, n_pos + 0.15], dtype=float) + bias
    exp = np.exp(raw - np.max(raw))
    probs = exp / exp.sum()

    # Make dominant polarity clearer when strong cues exist
    if n_neg > n_pos and n_neu == 0:
        probs = np.array([0.82, 0.11, 0.07]) if model_variant == "BERT" else np.array([0.89, 0.07, 0.04])
    elif n_pos > n_neg and n_neu == 0:
        probs = np.array([0.06, 0.10, 0.84]) if model_variant == "BERT" else np.array([0.04, 0.07, 0.89])
    elif n_neg > 0 and (n_pos > 0 or n_neu > 0):
        probs = np.array([0.28, 0.56, 0.16]) if model_variant == "BERT" else np.array([0.24, 0.62, 0.14])

    pred_idx = int(np.argmax(probs))
    return LABEL_NAMES[pred_idx], {
        LABEL_NAMES[i]: float(probs[i]) for i in range(len(LABEL_NAMES))
    }


def run_prediction(text: str, model_name: str, tokenizer, model):
    if tokenizer is not None and model is not None:
        return predict_with_model(text, tokenizer, model), False
    return predict_demo_fallback(text, model_name), True


def load_metrics():
    """Loads metrics/results.json exported from training notebook if present."""
    if METRICS_JSON_PATH.exists():
        try:
            with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f), True
        except Exception:
            pass
    return None, False


def render_model_card(model_title: str, subtitle: str, label: str, probs: dict, complaint: str, is_demo: bool):
    badge_cls = BADGE_CLASS[label]
    mode_tag = "Mode Preview (belum ada bobot model)" if is_demo else "Fine-Tuned Model Aktif"
    st.markdown(
        f"""
        <div class="model-card">
            <h3>{model_title}</h3>
            <p class="small-note" style="margin-top:-0.35rem;margin-bottom:0.8rem;">{subtitle} • <em>{mode_tag}</em></p>
            <span class="badge {badge_cls}">Sentimen: {label} ({probs[label]*100:.1f}%)</span><br>
            <span class="badge-complaint">Kategori Keluhan: {complaint}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    prob_df = pd.DataFrame(
        {"Kelas": LABEL_NAMES, "Probabilitas (%)": [probs[c] * 100 for c in LABEL_NAMES]}
    )
    st.dataframe(
        prob_df.style.format({"Probabilitas (%)": "{:.1f}%"}).background_gradient(
            subset=["Probabilitas (%)"], cmap="Blues"
        ),
        use_container_width=True,
        hide_index=True,
    )


def plot_confusion_matrix(cm_data, title: str, cmap="Blues"):
    cm = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    tick_marks = np.arange(len(LABEL_NAMES))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(LABEL_NAMES, fontsize=9)
    ax.set_yticklabels(LABEL_NAMES, fontsize=9)
    ax.set_xlabel("Prediksi Model", fontsize=9)
    ax.set_ylabel("Label Aktual", fontsize=9)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontweight="bold", fontsize=9.5,
            )
    plt.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# LOAD MODELS & METRICS
# -----------------------------------------------------------------------------
bert_tok, bert_model = load_transformer_pipeline(str(BERT_MODEL_DIR))
rob_tok, rob_model = load_transformer_pipeline(str(ROBERTA_MODEL_DIR))
models_ready = (bert_model is not None) or (rob_model is not None)
saved_metrics, has_real_metrics = load_metrics()

# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🚌 TransitPulse AI")
    st.caption("UMM ML Final Exam • BERT vs RoBERTa")
    page = st.radio(
        "Navigasi",
        [
            "🔍 Prediksi & Komparasi",
            "📂 Analisis Batch (CSV)",
            "📊 Analisis Metrik & Model",
            "ℹ️ Tentang Projek",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Status Model**")
    st.write(f"• BERT (`models/bert_sentiment`): {'✅ Aktif' if bert_model else '🟡 Preview Mode'}")
    st.write(f"• RoBERTa (`models/roberta_sentiment`): {'✅ Aktif' if rob_model else '🟡 Preview Mode'}")
    st.write(f"• Metrik (`metrics/results.json`): {'✅ Terbaca' if has_real_metrics else '🟡 Template'}")

# -----------------------------------------------------------------------------
# HERO HEADER
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>Sentiment Analysis & Complaint Classification</h1>
        <p>Analisis ulasan penumpang transportasi umum berbahasa Inggris menggunakan dua arsitektur Transformer: <strong>BERT</strong> dan <strong>RoBERTa</strong>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# PAGE 1: PREDIKSI & KOMPARASI
# -----------------------------------------------------------------------------
if page == "🔍 Prediksi & Komparasi":
    if not models_ready:
        st.info(
            "Bobot model terlatih di folder `models/bert_sentiment` dan `models/roberta_sentiment` belum ditemukan, "
            "sehingga aplikasi berjalan dalam **Preview Mode** agar seluruh fitur antarmuka tetap dapat diuji tanpa error. "
            "Setelah selesai training di notebook, letakkan folder model tersebut agar prediksi menggunakan bobot Transformer asli."
        )

    st.subheader("Uji Ulasan Penumpang Secara Real-Time")
    st.caption("Pilih contoh cepat atau ketik ulasan transportasi dalam bahasa Inggris.")

    sample_cols = st.columns(len(SAMPLE_REVIEWS))
    if "review_input" not in st.session_state:
        st.session_state.review_input = SAMPLE_REVIEWS[1]

    for idx, col in enumerate(sample_cols):
        if col.button(f"Contoh {idx + 1}", use_container_width=True, key=f"sample_btn_{idx}"):
            st.session_state.review_input = SAMPLE_REVIEWS[idx]

    user_text = st.text_area(
        "Masukkan teks ulasan (Bahasa Inggris):",
        key="review_input",
        height=110,
        placeholder="Example: The driver was very polite and arrived on time, but the app froze during payment.",
    )

    analyze_btn = st.button("🚀 Analisis dengan BERT & RoBERTa", type="primary")

    if analyze_btn or user_text.strip():
        if not user_text.strip():
            st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
        else:
            (bert_pred, bert_probs), bert_demo = run_prediction(user_text, "BERT", bert_tok, bert_model)
            (rob_pred, rob_probs), rob_demo = run_prediction(user_text, "RoBERTa", rob_tok, rob_model)

            bert_complaint = classify_complaint(user_text, bert_pred)
            rob_complaint = classify_complaint(user_text, rob_pred)

            col1, col2 = st.columns(2, gap="large")
            with col1:
                render_model_card(
                    "Model 1: BERT (bert-base-uncased)",
                    "Baseline Transformer Bidirectional",
                    bert_pred, bert_probs, bert_complaint, bert_demo
                )
            with col2:
                render_model_card(
                    "Model 2: RoBERTa (roberta-base)",
                    "Dynamic Masking & Robust Pretraining",
                    rob_pred, rob_probs, rob_complaint, rob_demo
                )

            # Side-by-side probability chart
            st.markdown("#### Perbandingan Probabilitas Prediksi (BERT vs RoBERTa)")
            chart_df = pd.DataFrame({
                "BERT": [bert_probs[c] * 100 for c in LABEL_NAMES],
                "RoBERTa": [rob_probs[c] * 100 for c in LABEL_NAMES],
            }, index=LABEL_NAMES)
            st.bar_chart(chart_df, height=260)

            if bert_pred == rob_pred:
                st.success(f"Kedua model **sepakat** memprediksi sentimen **{bert_pred}**.")
            else:
                st.warning(
                    f"Kedua model memiliki prediksi berbeda: BERT memprediksi **{bert_pred}**, "
                    f"sedangkan RoBERTa memprediksi **{rob_pred}**."
                )

# -----------------------------------------------------------------------------
# PAGE 2: BATCH ANALISIS (CSV)
# -----------------------------------------------------------------------------
elif page == "📂 Analisis Batch (CSV)":
    st.subheader("Analisis Massal Ulasan dari File CSV")
    st.write("Unggah file CSV yang memiliki kolom teks ulasan (misalnya `content` atau `clean_text`) untuk memprediksi sentimen dan kategori keluhan sekaligus.")

    selected_model = st.selectbox("Pilih model untuk prediksi batch:", ["RoBERTa", "BERT"])
    uploaded_file = st.file_uploader("Unggah file CSV", type=["csv"])

    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        st.write(f"Jumlah baris terdeteksi: **{len(df_batch):,}**")
        text_col = st.selectbox("Pilih kolom yang berisi teks ulasan:", df_batch.columns.tolist())
        max_rows = st.slider("Maksimal baris yang dianalisis:", 10, min(500, len(df_batch)), min(100, len(df_batch)))

        if st.button("▶️ Jalankan Analisis Batch", type="primary"):
            tok = rob_tok if selected_model == "RoBERTa" else bert_tok
            mdl = rob_model if selected_model == "RoBERTa" else bert_model

            subset = df_batch.head(max_rows).copy()
            preds, confs, complaints = [], [], []
            progress = st.progress(0)

            for i, txt in enumerate(subset[text_col].astype(str)):
                (lbl, probs), _ = run_prediction(txt, selected_model, tok, mdl)
                preds.append(lbl)
                confs.append(round(probs[lbl] * 100, 1))
                complaints.append(classify_complaint(txt, lbl))
                progress.progress((i + 1) / max_rows)

            subset["predicted_sentiment"] = preds
            subset["confidence_pct"] = confs
            subset["complaint_category"] = complaints

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Distribusi Sentimen Hasil Prediksi**")
                st.bar_chart(subset["predicted_sentiment"].value_counts())
            with c2:
                st.markdown("**Distribusi Kategori Keluhan**")
                comp_only = subset[subset["predicted_sentiment"] != "Positive"]["complaint_category"].value_counts()
                if not comp_only.empty:
                    st.bar_chart(comp_only)
                else:
                    st.info("Tidak ada ulasan negatif/netral pada sampel ini.")

            st.dataframe(subset[[text_col, "predicted_sentiment", "confidence_pct", "complaint_category"]], use_container_width=True)
            csv_bytes = subset.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Unduh Hasil Prediksi (CSV)",
                data=csv_bytes,
                file_name=f"hasil_prediksi_{selected_model.lower()}.csv",
                mime="text/csv",
            )

# -----------------------------------------------------------------------------
# PAGE 3: ANALISIS METRIK & MODEL
# -----------------------------------------------------------------------------
elif page == "📊 Analisis Metrik & Model":
    st.subheader("Perbandingan Performa Model & Ringkasan Dataset")

    # Verified dataset audit KPIs (from uber_preprocessing_augmentation.ipynb)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown('<div class="kpi-card"><div class="kpi-val">20,303</div><div class="kpi-lbl">Total Data (Train+Val+Test)</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="kpi-card"><div class="kpi-val">18,000</div><div class="kpi-lbl">Train Set (Augmented)</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="kpi-card"><div class="kpi-val">1,151 / 1,152</div><div class="kpi-lbl">Val / Test Set (Asli)</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown('<div class="kpi-card"><div class="kpi-val">0</div><div class="kpi-lbl">Overlap / Data Leakage</div></div>', unsafe_allow_html=True)

    st.markdown("")
    st.markdown("#### Distribusi Kelas Data Sebelum vs Sesudah Augmentasi")
    dist_df = pd.DataFrame({
        "Data Asli Unik (Total 7,674)": [2823, 292, 4559],
        "Train Asli (Total 5,371)": [1976, 204, 3191],
        "Train Augmented (Total 18,000)": [6000, 6000, 6000],
    }, index=LABEL_NAMES)
    st.bar_chart(dist_df, height=280)

    st.markdown("#### Tabel & Grafik Evaluasi (BERT vs RoBERTa)")
    if has_real_metrics and saved_metrics:
        comp_df = pd.DataFrame(saved_metrics["comparison"])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        metric_cols = [c for c in comp_df.columns if c.lower() != "model"]
        chart_metrics = comp_df.set_index("Model")[metric_cols]
        st.bar_chart(chart_metrics, height=280)

        if "confusion_matrices" in saved_metrics:
            cm1, cm2 = st.columns(2)
            with cm1:
                if "BERT" in saved_metrics["confusion_matrices"]:
                    st.pyplot(plot_confusion_matrix(saved_metrics["confusion_matrices"]["BERT"], "Confusion Matrix — BERT", "Blues"))
            with cm2:
                if "RoBERTa" in saved_metrics["confusion_matrices"]:
                    st.pyplot(plot_confusion_matrix(saved_metrics["confusion_matrices"]["RoBERTa"], "Confusion Matrix — RoBERTa", "Greens"))
    else:
        st.warning(
            "File `metrics/results.json` belum ditemukan. Agar angka evaluasi dan **Confusion Matrix** "
            "asli dari hasil training notebook tampil otomatis di sini (bukan angka dummy), simpan output "
            "evaluasi training dengan format JSON berikut:"
        )
        st.code(
            json.dumps(
                {
                    "comparison": [
                        {"Model": "BERT", "Accuracy": 0.0, "Precision": 0.0, "Recall": 0.0, "Macro F1-Score": 0.0},
                        {"Model": "RoBERTa", "Accuracy": 0.0, "Precision": 0.0, "Recall": 0.0, "Macro F1-Score": 0.0},
                    ],
                    "confusion_matrices": {
                        "BERT": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                        "RoBERTa": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                    },
                },
                indent=2,
            ),
            language="json",
        )
        st.caption(
            "Simpan file tersebut di `metrics/results.json` lalu muat ulang halaman. "
            "Ini memastikan seluruh angka yang dipresentasikan ke asisten adalah 100% hasil eksperimen asli."
        )

# -----------------------------------------------------------------------------
# PAGE 4: TENTANG PROJEK
# -----------------------------------------------------------------------------
elif page == "ℹ️ Tentang Projek":
    st.subheader("Dokumentasi Projek — UMM Machine Learning Final Exam")
    st.markdown(
        """
        **Judul:** *Sentiment Analysis and Complaint Classification of Public Transportation Passenger Reviews Using BERT and RoBERTa*

        **Tujuan:**
        - Mengklasifikasikan sentimen ulasan penumpang layanan transportasi (Uber Customer Reviews) ke dalam 3 kelas: **Negative (skor 1–2)**, **Neutral (skor 3)**, dan **Positive (skor 4–5)**.
        - Mengidentifikasi kategori keluhan utama pada ulasan negatif/netral (*App & Technical Issue*, *Pricing & Billing*, *Driver & Service*, *Safety & Security*).
        - Membandingkan performa dua arsitektur *deep learning* berbasis *Transformer*: **BERT (`bert-base-uncased`)** vs **RoBERTa (`roberta-base`)**.

        **Alur Bebas *Data Leakage*:**
        1. Pembersihan teks (`uber_reviews_without_reviewid (1).csv`, 12.000 baris awal) dengan mempertahankan kata negasi.
        2. Penghapusan teks kosong/terlalu pendek & deduplikasi teks identik → **7.674 ulasan unik**.
        3. *Stratified split* **70/15/15**: Train (**5.371**), Val (**1.151**), Test (**1.152**).
        4. Augmentasi EDA domain transportasi **hanya pada Train Set** menjadi **6.000/kelas** (**18.000** *train*), sehingga total keseluruhan mencapai **20.303 baris**.
        5. Evaluasi model wajib menggunakan `val_clean.csv` dan `test_clean.csv` yang 100% berisi data asli.

        **Struktur Folder untuk Deployment Streamlit Community Cloud:**
        ```text
        project-root/
        ├── app.py
        ├── requirements.txt
        ├── metrics/
        │   └── results.json          # Output evaluasi training asli
        └── models/
            ├── bert_sentiment/       # config.json, model.safetensors/pytorch_model.bin, tokenizer
            └── roberta_sentiment/