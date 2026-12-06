import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# ==============================================================================
# 1. KONFIGURASI HALAMAN & DESIGN SYSTEM (MINIMALIST COBALT & SLATE)
# ==============================================================================
st.set_page_config(
    page_title="NSL-KDD IDS — by Kelompok 6",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_html(html: str):
    """Render HTML bersih tanpa indentasi agar tidak terbaca sebagai code block."""
    clean = "\n".join(line.strip() for line in html.strip().splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 3.5rem;
        max-width: 1180px;
    }

    /* ================= MODERN COMPACT SIDEBAR ================= */
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
        width: 265px !important;
    }
    div[data-testid="stSidebarHeader"] {
        padding: 0.75rem 1rem 0 1rem;
        height: auto;
    }
    div[data-testid="stSidebarUserContent"] {
        padding: 0.5rem 1rem 1.5rem 1rem;
    }

    .sb-brand {
        padding-bottom: 0.9rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .sb-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.25;
    }
    .sb-sub {
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 0.12rem;
    }
    .sb-badge {
        display: inline-block;
        margin-top: 0.5rem;
        padding: 0.16rem 0.55rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.69rem;
        font-weight: 600;
        color: #1D4ED8;
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
    }

    .sb-nav-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #94A3B8;
        margin: 0.2rem 0 0.35rem 0.35rem;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.2rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        width: 100%;
        padding: 0.48rem 0.7rem;
        margin: 0 !important;
        border-radius: 8px;
        border: 1px solid transparent;
        background-color: transparent;
        cursor: pointer;
        transition: all 0.15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        color: #475569 !important;
        margin: 0 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: #F1F5F9;
        border-color: #E2E8F0;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover p {
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background-color: #EFF6FF !important;
        border-color: #BFDBFE !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #1D4ED8 !important;
        font-weight: 600 !important;
    }

    .sb-status-card {
        margin-top: 1.1rem;
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.8rem 0.9rem;
    }
    .sb-status-head {
        display: flex;
        align-items: center;
        gap: 0.42rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.67rem;
        font-weight: 600;
        color: #1D4ED8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.4rem;
    }
    .sb-dot {
        width: 7px;
        height: 7px;
        background-color: #2563EB;
        border-radius: 50%;
        display: inline-block;
    }
    .sb-stat-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.77rem;
        color: #475569;
        padding: 0.16rem 0;
    }
    .sb-stat-row span:last-child {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        color: #0F172A;
    }

    /* ================= MAIN CONTENT ================= */
    .page-header {
        padding-bottom: 1.15rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .page-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #2563EB;
        margin-bottom: 0.28rem;
    }
    .page-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        line-height: 1.25;
        margin: 0 0 0.28rem 0;
    }
    .page-desc {
        font-size: 0.93rem;
        color: #475569;
        margin: 0;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        background-color: #FFFFFF;
        margin-bottom: 1.6rem;
        overflow: hidden;
    }
    .metric-cell {
        padding: 1rem 1.15rem;
        border-right: 1px solid #E2E8F0;
    }
    .metric-cell:last-child {
        border-right: none;
    }
    .metric-label {
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .metric-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.4rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    .metric-val.accent {
        color: #2563EB;
    }
    .metric-note {
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 0.2rem;
    }

    .sec-title {
        font-size: 1.06rem;
        font-weight: 600;
        color: #0F172A;
        letter-spacing: -0.015em;
        margin: 1.35rem 0 0.55rem 0;
    }

    .clean-note {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        font-size: 0.86rem;
        color: #334155;
        line-height: 1.55;
        margin-top: 0.6rem;
    }
    .clean-note strong {
        color: #0F172A;
    }

    .step-row {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 0.75rem;
        margin: 0.75rem 0 1.5rem 0;
    }
    .step-item {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.88rem 0.95rem;
        background: #FFFFFF;
    }
    .step-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
        color: #2563EB;
        margin-bottom: 0.22rem;
    }
    .step-name {
        font-size: 0.87rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .step-detail {
        font-size: 0.77rem;
        color: #64748B;
        line-height: 1.4;
    }

    /* Prediction Verdict Banner */
    .verdict-card {
        border-radius: 10px;
        padding: 1.15rem 1.35rem;
        margin: 0.75rem 0 1.25rem 0;
        border: 1px solid #E2E8F0;
        background-color: #F8FAFC;
    }
    .verdict-card.safe {
        background-color: #F0FDF4;
        border-color: #BBF7D0;
    }
    .verdict-card.danger {
        background-color: #FEF2F2;
        border-color: #FECACA;
    }
    .verdict-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .verdict-card.safe .verdict-tag { color: #15803D; }
    .verdict-card.danger .verdict-tag { color: #B91C1C; }
    .verdict-main {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    .verdict-sub {
        font-size: 0.85rem;
        color: #475569;
        margin-top: 0.2rem;
    }

    button[data-baseweb="tab"] {
        font-size: 0.87rem;
        font-weight: 500;
    }
    </style>
    """
)

# ==============================================================================
# 2. CUSTOM CLASS & KONFIGURASI ARTEFAK
# ==============================================================================
URUTAN_KELAS = ["Normal", "DoS", "Probe", "R2L", "U2R"]
ATTACK_CLASSES = ["DoS", "Probe", "R2L", "U2R"]
MAX_UPLOAD_ROWS = 5000

RAW_41_FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

NON_FEATURE_COLS = ["jenis_serangan", "kategori", "target_biner", "sumber", "difficulty"]

ATTACK_DESC_MAP = {
    "Normal": "Lalu lintas jaringan sah dan tidak terindikasi aktivitas intrusi.",
    "DoS": "Denial of Service — membanjiri layanan atau sumber daya jaringan hingga lumpuh.",
    "Probe": "Surveillance / Probing — pemindaian port dan kerentanan sistem jaringan.",
    "R2L": "Remote to Local — upaya akses ilegal dari mesin luar ke akun lokal.",
    "U2R": "User to Root — eskalasi hak akses pengguna biasa menjadi administrator/root.",
}


class StringXGBClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        self.le_ = LabelEncoder()
        self.le_.fit(URUTAN_KELAS)
        y_enc = self.le_.transform(y)
        self.classes_ = self.le_.classes_
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            eval_metric="mlogloss",
            n_jobs=-1,
        )
        self.model_.fit(X, y_enc)
        return self

    def predict(self, X):
        preds = self.model_.predict(X)
        return self.le_.inverse_transform(preds)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
EDA_DIR = RESULTS_DIR / "eda"

MODEL_REGISTRY = {
    "XGBoost": "xgboost",
    "Extra Trees": "extra_trees",
    "SVM (RBF)": "svm_rbf",
    "MLP (Neural Network)": "mlp",
    "Decision Tree": "decision_tree",
}


# ==============================================================================
# 3. HELPER FUNCTIONS & CACHE
# ==============================================================================
@st.cache_data
def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv(path: Path):
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


@st.cache_resource
def load_model(model_key: str):
    return joblib.load(MODELS_DIR / f"{model_key}.joblib")


@st.cache_data
def get_selected_features() -> list:
    cfg_path = DATA_DIR / "processed" / "split_config.json"
    if cfg_path.exists():
        cfg = load_json(cfg_path)
        if "selected_features" in cfg:
            return cfg["selected_features"]
    pipe = load_model("xgboost")
    if hasattr(pipe, "feature_names_in_"):
        return list(pipe.feature_names_in_)
    return RAW_41_FEATURES


@st.cache_data
def get_demo_samples() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mengambil 1 contoh koneksi Normal dan 1 contoh Serangan (41 fitur mentah tanpa label)."""
    clean_p = DATA_DIR / "clean" / "data_clean.csv"
    test_p = DATA_DIR / "processed" / "test_split_80_20.csv"
    raw_xlsx = DATA_DIR / "raw" / "NSL-KDD_sample_25000.xlsx"

    df_src = None
    if clean_p.exists():
        df_src = load_csv(clean_p)
    elif test_p.exists():
        df_src = load_csv(test_p)
    elif raw_xlsx.exists():
        df_src = pd.read_excel(raw_xlsx, sheet_name="Data")

    if df_src is not None and "kategori" in df_src.columns:
        feat_cols = [c for c in RAW_41_FEATURES if c in df_src.columns]
        if len(feat_cols) < 27:
            feat_cols = [c for c in get_selected_features() if c in df_src.columns]

        df_norm = df_src[df_src["kategori"] == "Normal"][feat_cols].head(1).reset_index(drop=True)
        # Ambil contoh serangan DoS yang jelas terklasifikasi
        df_att_pool = df_src[df_src["kategori"] == "DoS"]
        if df_att_pool.empty:
            df_att_pool = df_src[df_src["kategori"] != "Normal"]
        df_att = df_att_pool[feat_cols].head(1).reset_index(drop=True)
        return df_norm, df_att

    # Fallback hardcoded jika file data tidak tersedia
    normal_row = {
        "duration": 0, "protocol_type": "udp", "service": "domain_u", "flag": "SF",
        "src_bytes": 44, "dst_bytes": 76, "land": 0, "wrong_fragment": 0, "urgent": 0,
        "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
        "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
        "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0, "is_host_login": 0,
        "is_guest_login": 0, "count": 174, "srv_count": 174, "serror_rate": 0.0,
        "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
        "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
        "dst_host_count": 255, "dst_host_srv_count": 250, "dst_host_same_srv_rate": 0.98,
        "dst_host_diff_srv_rate": 0.01, "dst_host_same_src_port_rate": 0.01,
        "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    }
    attack_row = {
        "duration": 0, "protocol_type": "tcp", "service": "private", "flag": "S0",
        "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
        "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
        "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
        "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0, "is_host_login": 0,
        "is_guest_login": 0, "count": 240, "srv_count": 12, "serror_rate": 1.0,
        "srv_serror_rate": 1.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
        "same_srv_rate": 0.05, "diff_srv_rate": 0.07, "srv_diff_host_rate": 0.0,
        "dst_host_count": 255, "dst_host_srv_count": 12, "dst_host_same_srv_rate": 0.05,
        "dst_host_diff_srv_rate": 0.07, "dst_host_same_src_port_rate": 0.0,
        "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 1.0,
        "dst_host_srv_serror_rate": 1.0, "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    }
    return pd.DataFrame([normal_row]), pd.DataFrame([attack_row])


def render_header(eyebrow: str, title: str, desc: str):
    render_html(
        f"""
        <div class="page-header">
            <div class="page-eyebrow">{eyebrow} · BY KELOMPOK 6</div>
            <h1 class="page-title">{title}</h1>
            <p class="page-desc">{desc}</p>
        </div>
        """
    )


def render_metrics(items: list):
    cells = []
    for item in items:
        accent_cls = " accent" if item.get("accent") else ""
        cells.append(
            f'<div class="metric-cell">'
            f'<div class="metric-label">{item["label"]}</div>'
            f'<div class="metric-val{accent_cls}">{item["value"]}</div>'
            f'<div class="metric-note">{item.get("note", "")}</div>'
            f'</div>'
        )
    render_html(f'<div class="metric-grid">{"".join(cells)}</div>')


def format_report_df(report_dict: dict) -> pd.DataFrame:
    rows = []
    for k in ["Normal", "DoS", "Probe", "R2L", "U2R", "macro avg", "weighted avg"]:
        if isinstance(report_dict, dict) and k in report_dict and isinstance(report_dict[k], dict):
            d = report_dict[k]
            rows.append(
                {
                    "Kelas": k,
                    "Precision": round(float(d.get("precision", 0)), 4),
                    "Recall": round(float(d.get("recall", 0)), 4),
                    "F1-Score": round(float(d.get("f1-score", 0)), 4),
                    "Support": int(d.get("support", 0)),
                }
            )
    return pd.DataFrame(rows)


def plot_clean_cm(cm_list: list, classes: list, title: str):
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=classes,
        yticklabels=classes,
        linewidths=0.8,
        linecolor="#F1F5F9",
        annot_kws={"size": 10, "weight": "semibold"},
        ax=ax,
    )
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=12, loc="left")
    ax.set_xlabel("Prediksi Model", fontsize=9, color="#475569", labelpad=8)
    ax.set_ylabel("Kelas Aktual", fontsize=9, color="#475569", labelpad=8)
    ax.tick_params(colors="#334155", labelsize=9)
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig


# ==============================================================================
# 4. MODERN SIDEBAR NAVIGATION
# ==============================================================================
NAV_MAP = {
    "01  Overview": "Overview",
    "02  Data Understanding": "Data Understanding",
    "03  EDA & Seleksi Fitur": "EDA & Seleksi Fitur",
    "04  Evaluasi Model": "Evaluasi Model",
    "05  Komparasi & Ranking": "Komparasi & Ranking",
    "06  Demo Prediksi": "Demo Prediksi",
    "07  Tentang": "Tentang",
}

with st.sidebar:
    render_html(
        """
        <div class="sb-brand">
            <div class="sb-title">NSL-KDD IDS</div>
            <div class="sb-sub">Network Intrusion Classifier</div>
            <span class="sb-badge">by Kelompok 6</span>
        </div>
        <div class="sb-nav-label">NAVIGASI</div>
        """
    )

    selected_nav = st.radio(
        "Navigasi",
        list(NAV_MAP.keys()),
        label_visibility="collapsed",
    )

    render_html(
        """
        <div class="sb-status-card">
            <div class="sb-status-head"><span class="sb-dot"></span> Best Model · XGBoost</div>
            <div class="sb-stat-row"><span>Test Macro-F1</span><span>0.9646</span></div>
            <div class="sb-stat-row"><span>Recall U2R</span><span>83.33%</span></div>
            <div class="sb-stat-row"><span>Fitur Aktif</span><span>27 / 41</span></div>
        </div>
        """
    )

menu = NAV_MAP[selected_nav]

# ==============================================================================
# HALAMAN 1: OVERVIEW
# ==============================================================================
if menu == "Overview":
    render_header(
        "Intrusion Detection System",
        "Klasifikasi Lalu Lintas Jaringan Multi-Kelas",
        "Pemodelan supervised machine learning untuk mendeteksi Normal, DoS, Probe, R2L, dan U2R pada dataset NSL-KDD.",
    )

    render_metrics(
        [
            {"label": "Sampel Bersih", "value": "24.990", "note": "Dari 25.000 baris awal"},
            {"label": "Fitur Terpilih", "value": "27 Fitur", "note": "14 fitur redundan dibuang"},
            {"label": "Kandidat Model", "value": "5 Model", "note": "5 keluarga algoritma"},
            {"label": "Model Terbaik", "value": "XGBoost", "note": "Skor berbobot 0,9319", "accent": True},
        ]
    )

    col_left, col_right = st.columns([1.15, 1], gap="large")
    with col_left:
        render_html('<div class="sec-title">Konteks Masalah & Prioritas Metrik</div>')
        st.write(
            """
            Setiap detik jaringan komputer menerima ribuan koneksi dengan karakteristik protokol,
            durasi, jumlah byte, dan rasio error yang berbeda. Pemeriksaan manual tidak mungkin mengimbangi
            laju serangan otomatis.

            Dalam keamanan siber, serangan yang lolos tanpa terdeteksi (**False Negative**) jauh lebih
            berbahaya daripada alarm palsu (**False Positive**). Karena proporsi kelas sangat timpang—kelas
            **U2R** hanya **0,48%** dari populasi—peringkat model ditentukan menggunakan **Macro-F1** dan
            **Recall kelas serangan**, bukan akurasi semata.
            """
        )

    with col_right:
        render_html('<div class="sec-title">Taksonomi 5 Kelas Target</div>')
        df_classes = pd.DataFrame(
            [
                {"Kategori": "Normal", "Karakteristik": "Lalu lintas koneksi sah", "Contoh": "-"},
                {"Kategori": "DoS", "Karakteristik": "Membanjiri resource hingga lumpuh", "Contoh": "neptune, smurf, back"},
                {"Kategori": "Probe", "Karakteristik": "Pemindaian port dan celah jaringan", "Contoh": "nmap, portsweep, satan"},
                {"Kategori": "R2L", "Karakteristik": "Akses ilegal dari luar ke lokal", "Contoh": "guess_passwd, warezclient"},
                {"Kategori": "U2R", "Karakteristik": "Eskalasi hak akses user ke root", "Contoh": "buffer_overflow, rootkit"},
            ]
        )
        st.dataframe(df_classes, use_container_width=True, hide_index=True)

    render_html('<div class="sec-title">Alur Kerja Pipeline</div>')
    render_html(
        """
        <div class="step-row">
            <div class="step-item">
                <div class="step-num">01 · A1</div>
                <div class="step-name">Cleansing</div>
                <div class="step-detail">Audit 25.000 baris, perbaikan su_attempted, hapus 10 konflik label.</div>
            </div>
            <div class="step-item">
                <div class="step-num">02 · A2</div>
                <div class="step-name">EDA & Seleksi</div>
                <div class="step-detail">8 analisis visual & penyaringan 41 menjadi 27 fitur aktif.</div>
            </div>
            <div class="step-item">
                <div class="step-num">03 · A2</div>
                <div class="step-name">Preprocessing</div>
                <div class="step-detail">Split beku 80:20 berstrata, One-Hot, log1p, & StandardScaler.</div>
            </div>
            <div class="step-item">
                <div class="step-num">04 · A2 & A3</div>
                <div class="step-name">Modeling & CV</div>
                <div class="step-detail">Tuning 5 model dengan 5-Fold Stratified Cross-Validation.</div>
            </div>
            <div class="step-item">
                <div class="step-num">05 · A4</div>
                <div class="step-name">Web & Prediksi</div>
                <div class="step-detail">Penyajian analitik & simulasi klasifikasi real-time.</div>
            </div>
        </div>
        """
    )

# ==============================================================================
# HALAMAN 2: DATA UNDERSTANDING
# ==============================================================================
elif menu == "Data Understanding":
    render_header(
        "Dataset Audit",
        "Data Understanding & Cleaning Log",
        "Komposisi sampel berstrata NSL-KDD (24.990 baris bersih) dan catatan transformasi awal.",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Distribusi Kelas", "Cleaning Log", "Statistik Numerik", "Proporsi Nilai Nol"]
    )

    with tab1:
        c1, c2 = st.columns([1, 1.15], gap="large")
        with c1:
            render_html('<div class="sec-title">Distribusi 5 Kategori Target</div>')
            p_dist = RESULTS_DIR / "tabel_distribusi_kategori.csv"
            if p_dist.exists():
                st.dataframe(load_csv(p_dist), use_container_width=True, hide_index=True)
        with c2:
            render_html('<div class="sec-title">Rincian 39 Jenis Serangan + Normal</div>')
            p_jenis = RESULTS_DIR / "tabel_jenis_serangan.csv"
            if p_jenis.exists():
                st.dataframe(load_csv(p_jenis), use_container_width=True, hide_index=True, height=340)

        render_html(
            """
            <div class="clean-note">
                <strong>Strategi Sampling Berstrata:</strong> Dataset diambil dari gabungan unik <code>KDDTrain+</code> dan
                <code>KDDTest+</code> (147.907 baris) menjadi 25.000 sampel (<code>random_state=42</code>). Seluruh kasus
                <strong>U2R (119 baris)</strong> dan <strong>R2L (3.880 baris)</strong> dipertahankan 100% agar model tetap
                memiliki sampel cukup untuk mengenali serangan langka.
            </div>
            """
        )

    with tab2:
        render_html('<div class="sec-title">Rekam Jejak Pembersihan Data</div>')
        p_clean = RESULTS_DIR / "cleaning_log.csv"
        if p_clean.exists():
            st.dataframe(load_csv(p_clean), use_container_width=True, hide_index=True)
        render_html(
            """
            <div class="clean-note">
                • <strong>Normalisasi Biner:</strong> Nilai <code>2</code> pada kolom <code>su_attempted</code> diubah menjadi <code>1</code>.<br>
                • <strong>Penghapusan Konflik Label:</strong> 10 baris dengan 41 fitur identik namun label kategori berbeda dihapus (sisa <strong>24.990 baris</strong>).<br>
                • <strong>Anti-Leakage:</strong> Kolom <code>jenis_serangan</code>, <code>target_biner</code>, <code>sumber</code>, dan <code>difficulty</code> dikecualikan dari fitur latih.
            </div>
            """
        )

    with tab3:
        render_html('<div class="sec-title">Statistik Deskriptif Fitur Numerik</div>')
        p_stat = RESULTS_DIR / "tabel_statistik_deskriptif.csv"
        if p_stat.exists():
            st.dataframe(load_csv(p_stat), use_container_width=True, hide_index=True)

    with tab4:
        render_html('<div class="sec-title">Top 15 Fitur dengan Dominasi Nilai Nol</div>')
        p_zero = RESULTS_DIR / "tabel_proporsi_nol_top15.csv"
        if p_zero.exists():
            st.dataframe(load_csv(p_zero), use_container_width=True, hide_index=True)

# ==============================================================================
# HALAMAN 3: EDA & SELEKSI FITUR
# ==============================================================================
elif menu == "EDA & Seleksi Fitur":
    render_header(
        "Exploratory Analysis",
        "EDA & Seleksi Fitur",
        "Pola distribusi lalu lintas jaringan dan alasan penyaringan 41 fitur menjadi 27 fitur aktif.",
    )

    eda_items = [
        (
            "01_distribusi_kategori.png",
            "Distribusi Kategori Target",
            "Normal (36,0%) dan DoS (30,0%) mendominasi populasi, sedangkan U2R hanya 0,48%, menuntut evaluasi berbasis Macro-F1.",
        ),
        (
            "02_protokol_per_kategori.png",
            "Distribusi Protokol per Kategori",
            "Protokol TCP mendominasi DoS, R2L, dan U2R, sedangkan ICMP terkonsentrasi pada aktivitas pemindaian Probe.",
        ),
        (
            "03_top10_service_per_kategori.png",
            "Top 10 Layanan (Service) per Kategori",
            "Layanan http mendominasi koneksi Normal, private mendominasi DoS/Probe, sementara ftp_data & telnet khas pada R2L/U2R.",
        ),
        (
            "04_histogram_log_src_dst_bytes.png",
            "Distribusi src_bytes & dst_bytes (Log)",
            "Sebaran byte sangat menceng ke kanan (right-skewed), sehingga transformasi log1p diperlukan untuk menstabilkan skala.",
        ),
        (
            "05_boxplot_duration.png",
            "Sebaran Durasi Koneksi",
            "Serangan DoS umumnya berdurasi 0 detik dengan frekuensi tinggi, berbeda dengan sesi interaktif R2L dan U2R yang lebih panjang.",
        ),
        (
            "06_proporsi_nol_per_kolom.png",
            "Proporsi Nilai Nol per Kolom",
            "Fitur num_outbound_cmds konstan (100% nol) dan 8 fitur lain memiliki nol >99,5% sehingga minim daya diskriminasi.",
        ),
        (
            "07_heatmap_korelasi_numerik.png",
            "Heatmap Korelasi Fitur Numerik",
            "Terdeteksi multikolinearitas tinggi (>0,95) pada pasangan serror_rate–srv_serror_rate dan rerror_rate–srv_rerror_rate.",
        ),
        (
            "08_rata_rata_fitur_kunci_per_kategori.png",
            "Rata-Rata Fitur Kunci per Kategori",
            "DoS ditandai lonjakan count & serror_rate, sedangkan U2R menonjol pada indikator sesi internal seperti root_shell.",
        ),
    ]

    t_eda, t_fs = st.tabs(["Visualisasi EDA (8 Grafik)", "Variabel Dibuang (14 Fitur)"])

    with t_eda:
        for i in range(0, len(eda_items), 2):
            cols = st.columns(2, gap="large")
            for j in range(2):
                if i + j < len(eda_items):
                    fname, title, insight = eda_items[i + j]
                    with cols[j]:
                        render_html(f'<div class="sec-title">{title}</div>')
                        img_p = EDA_DIR / fname
                        if img_p.exists():
                            st.image(str(img_p), use_container_width=True)
                        render_html(f'<div class="clean-note">{insight}</div>')

    with t_fs:
        render_html('<div class="sec-title">Daftar 14 Fitur yang Dieliminasi</div>')
        st.write(
            "Pengurangan dimensi dari **41 menjadi 27 fitur** menjaga performa deteksi U2R dan R2L tetap optimal sekaligus memangkas waktu komputasi."
        )
        p_drop = RESULTS_DIR / "tabel_variabel_dibuang.csv"
        if p_drop.exists():
            st.dataframe(load_csv(p_drop), use_container_width=True, hide_index=True)

# ==============================================================================
# HALAMAN 4: EVALUASI MODEL
# ==============================================================================
elif menu == "Evaluasi Model":
    render_header(
        "Model Diagnostics",
        "Evaluasi Detail per Algoritma",
        "Metrik performa, Confusion Matrix, dan Classification Report pada data latih (19.992) dan uji (4.998).",
    )

    col_sel, col_opt = st.columns([1.2, 1])
    with col_sel:
        selected_label = st.selectbox("Pilih Algoritma", list(MODEL_REGISTRY.keys()))
    with col_opt:
        st.write("")
        st.write("")
        use_raw_png = st.checkbox("Tampilkan gambar PNG asli dari notebook", value=False)

    model_key = MODEL_REGISTRY[selected_label]
    m_data = load_json(RESULTS_DIR / f"metrics_{model_key}.json")
    test_m = m_data.get("test", {})
    train_m = m_data.get("train", {})

    rank_lookup = {}
    rank_p = RESULTS_DIR / "ranking.json"
    if rank_p.exists():
        for row in load_json(rank_p).get("ranking", []):
            if row.get("model_key") == model_key:
                rank_lookup = row
                break

    test_acc = float(test_m.get("accuracy", rank_lookup.get("test_accuracy", 0)))
    train_acc = float(train_m.get("accuracy", 0))
    test_f1 = float(test_m.get("macro_f1", rank_lookup.get("test_macro_f1", 0)))
    train_f1 = float(train_m.get("macro_f1", 0))
    cv_f1 = m_data.get("cv_macro_f1", rank_lookup.get("cv_macro_f1_mean"))
    roc_auc = test_m.get("roc_auc_ovr", rank_lookup.get("test_roc_auc"))

    rep_test = test_m.get("classification_report", {})
    if "attack_recall_macro" in test_m and test_m["attack_recall_macro"] is not None:
        att_rec = float(test_m["attack_recall_macro"])
    elif "attack_recall_macro" in rank_lookup:
        att_rec = float(rank_lookup["attack_recall_macro"])
    elif isinstance(rep_test, dict) and all(c in rep_test for c in ATTACK_CLASSES):
        att_rec = float(np.mean([rep_test[c]["recall"] for c in ATTACK_CLASSES]))
    else:
        att_rec = 0.0

    overfit_gap = m_data.get(
        "overfit_gap_macro_f1",
        rank_lookup.get("overfit_gap_f1", round(train_f1 - test_f1, 4)),
    )
    train_time = m_data.get("train_time_s", rank_lookup.get("train_time_s"))

    render_metrics(
        [
            {
                "label": "Test Accuracy",
                "value": f"{test_acc*100:.2f}%",
                "note": f"Train: {train_acc*100:.2f}%" if train_acc else "Data uji (4.998)",
            },
            {
                "label": "Test Macro-F1",
                "value": f"{test_f1:.4f}",
                "note": f"CV 5-Fold: {float(cv_f1):.4f}" if cv_f1 is not None else "Rata-rata 5 kelas",
                "accent": True,
            },
            {
                "label": "ROC-AUC (OvR)",
                "value": f"{float(roc_auc):.4f}" if roc_auc is not None else "-",
                "note": "Multi-class macro",
            },
            {
                "label": "Attack Recall",
                "value": f"{att_rec*100:.2f}%",
                "note": "Rata-rata 4 kelas serangan",
            },
            {
                "label": "Overfit Gap F1",
                "value": f"{float(overfit_gap):.4f}" if overfit_gap is not None else "-",
                "note": f"Train time: {float(train_time):.2f}s" if train_time is not None else "",
            },
        ]
    )

    best_params = m_data.get("best_params")
    if isinstance(best_params, dict) and len(best_params) > 0:
        with st.expander("Konfigurasi Hyperparameter Terbaik (5-Fold Stratified CV)"):
            df_params = pd.DataFrame(
                [{"Parameter": str(k), "Nilai": str(v)} for k, v in best_params.items()]
            )
            st.dataframe(df_params, use_container_width=True, hide_index=True)

    render_html(f'<div class="sec-title">Confusion Matrix — {selected_label}</div>')
    raw_cm_path = RESULTS_DIR / f"cm_{model_key}_train_test.png"
    if use_raw_png and raw_cm_path.exists():
        st.image(str(raw_cm_path), use_container_width=True)
    elif "confusion_matrix" in train_m and "confusion_matrix" in test_m:
        c_cm1, c_cm2 = st.columns(2, gap="large")
        with c_cm1:
            fig_tr = plot_clean_cm(train_m["confusion_matrix"], URUTAN_KELAS, "Training Set (n = 19.992)")
            st.pyplot(fig_tr)
            plt.close(fig_tr)
        with c_cm2:
            fig_te = plot_clean_cm(test_m["confusion_matrix"], URUTAN_KELAS, "Testing Set (n = 4.998)")
            st.pyplot(fig_te)
            plt.close(fig_te)
    elif raw_cm_path.exists():
        st.image(str(raw_cm_path), use_container_width=True)

    render_html(f'<div class="sec-title">Classification Report — {selected_label}</div>')
    c_rep1, c_rep2 = st.columns(2, gap="large")
    with c_rep1:
        st.caption("Tahap Training")
        df_rep_tr = format_report_df(train_m.get("classification_report", {}))
        if not df_rep_tr.empty:
            st.dataframe(df_rep_tr, use_container_width=True, hide_index=True)
    with c_rep2:
        st.caption("Tahap Testing")
        df_rep_te = format_report_df(rep_test)
        if not df_rep_te.empty:
            st.dataframe(df_rep_te, use_container_width=True, hide_index=True)

# ==============================================================================
# HALAMAN 5: KOMPARASI & RANKING
# ==============================================================================
elif menu == "Komparasi & Ranking":
    render_header(
        "Benchmark & Decision",
        "Perbandingan & Ranking Kelima Model",
        "Evaluasi multi-kriteria berbobot, analisis kekeliruan kelas langka, dan fitur paling berpengaruh.",
    )

    rank_json = load_json(RESULTS_DIR / "ranking.json")
    df_rank = pd.DataFrame(rank_json["ranking"])

    render_html(
        """
        <div class="clean-note">
            <strong>Skema Pembobotan Ranking:</strong>
            <code>40%</code> CV Macro-F1 Mean + <code>30%</code> Attack Recall Macro +
            <code>15%</code> Stabilitas Generalisasi (Anti-Overfitting) + <code>15%</code> Efisiensi Waktu Latih.
        </div>
        """
    )
    st.write("")

    cols_show = [
        "ranking",
        "model_name",
        "keluarga",
        "test_accuracy",
        "test_macro_f1",
        "cv_macro_f1_mean",
        "cv_macro_f1_std",
        "attack_recall_macro",
        "recall_r2l_test",
        "recall_u2r_test",
        "overfit_gap_f1",
        "train_time_s",
        "skor_total",
    ]
    st.dataframe(
        df_rank[cols_show].rename(
            columns={
                "ranking": "Rank",
                "model_name": "Model",
                "keluarga": "Keluarga",
                "test_accuracy": "Test Acc",
                "test_macro_f1": "Test F1",
                "cv_macro_f1_mean": "CV F1 Mean",
                "cv_macro_f1_std": "CV Std",
                "attack_recall_macro": "Attack Recall",
                "recall_r2l_test": "Recall R2L",
                "recall_u2r_test": "Recall U2R",
                "overfit_gap_f1": "Overfit Gap",
                "train_time_s": "Waktu (s)",
                "skor_total": "Skor Akhir",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    g1, g2 = st.columns(2, gap="large")
    with g1:
        render_html('<div class="sec-title">Skor Berbobot Total</div>')
        fig1, ax1 = plt.subplots(figsize=(6, 3.8))
        fig1.patch.set_facecolor("#FFFFFF")
        ax1.set_facecolor("#FFFFFF")
        bar_colors = ["#2563EB" if r == 1 else "#CBD5E1" for r in df_rank["ranking"]]
        bars = ax1.barh(df_rank["model_name"][::-1], df_rank["skor_total"][::-1], color=bar_colors[::-1], height=0.58)
        ax1.set_xlim(0, 1.08)
        ax1.grid(axis="x", linestyle="--", color="#E2E8F0", alpha=0.8)
        ax1.set_axisbelow(True)
        sns.despine(top=True, right=True, left=True)
        ax1.tick_params(axis="y", length=0, labelsize=9.5, colors="#0F172A")
        ax1.tick_params(axis="x", labelsize=8.5, colors="#64748B")
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + 0.018, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.5, color="#0F172A", fontweight="semibold")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with g2:
        render_html('<div class="sec-title">Test Macro-F1 vs Recall U2R</div>')
        fig2, ax2 = plt.subplots(figsize=(6, 3.8))
        fig2.patch.set_facecolor("#FFFFFF")
        ax2.set_facecolor("#FFFFFF")
        x = np.arange(len(df_rank))
        w = 0.34
        ax2.bar(x - w / 2, df_rank["test_macro_f1"], w, label="Test Macro-F1", color="#1E293B")
        ax2.bar(x + w / 2, df_rank["recall_u2r_test"], w, label="Recall U2R", color="#2563EB")
        ax2.set_xticks(x)
        ax2.set_xticklabels(df_rank["model_name"], rotation=15, ha="right", fontsize=9, color="#0F172A")
        ax2.set_ylim(0, 1.12)
        ax2.grid(axis="y", linestyle="--", color="#E2E8F0", alpha=0.8)
        ax2.set_axisbelow(True)
        sns.despine(top=True, right=True, left=True)
        ax2.tick_params(axis="y", length=0, labelsize=8.5, colors="#64748B")
        ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    render_html('<div class="sec-title">Analisis Keputusan & Kendala Kelas Langka</div>')
    st.write(
        """
        * **Keunggulan XGBoost (Peringkat #1 — Skor 0,9319):** Mencapai keseimbangan terbaik antara konsistensi validasi silang (**CV Macro-F1 0,9645 ± 0,0043**), **Test Macro-F1 (0,9646)**, dan deteksi serangan langka **U2R (Recall 83,33% / 20 dari 24 kasus)**.
        * **Karakteristik Kesalahan R2L & U2R:** Serangan R2L dan U2R menyerupai perilaku sesi sah (login HTTP/FTP/Telnet) tanpa lonjakan lalu lintas seperti DoS/Probe. Karena sampel uji U2R hanya 24 baris, selisih 1 kasus mengubah skor Recall sebesar 4,17%.
        """
    )

    p_fi = RESULTS_DIR / "feature_importance.csv"
    if p_fi.exists():
        render_html('<div class="sec-title">Top 10 Fitur Paling Berpengaruh</div>')
        df_fi = load_csv(p_fi)
        c_fi1, c_fi2 = st.columns(2, gap="large")
        for idx, m_lbl in enumerate(["XGBoost", "Extra Trees"]):
            sub = df_fi[df_fi["model"] == m_lbl].sort_values("importance", ascending=True)
            with [c_fi1, c_fi2][idx]:
                st.caption(m_lbl)
                fig_f, ax_f = plt.subplots(figsize=(5.8, 3.8))
                fig_f.patch.set_facecolor("#FFFFFF")
                ax_f.set_facecolor("#FFFFFF")
                ax_f.barh(sub["feature"], sub["importance"], color="#2563EB", height=0.6)
                ax_f.grid(axis="x", linestyle="--", color="#E2E8F0", alpha=0.8)
                ax_f.set_axisbelow(True)
                sns.despine(top=True, right=True, left=True)
                ax_f.tick_params(axis="y", length=0, labelsize=8.5, colors="#0F172A")
                ax_f.tick_params(axis="x", labelsize=8, colors="#64748B")
                plt.tight_layout()
                st.pyplot(fig_f)
                plt.close(fig_f)

# ==============================================================================
# HALAMAN 6: DEMO PREDIKSI (REAL-TIME INFERENCE & VALIDASI)
# ==============================================================================
elif menu == "Demo Prediksi":
    render_header(
        "Real-Time Inference",
        "Demo Prediksi Intrusi Jaringan",
        "Uji klasifikasi koneksi jaringan menggunakan Pipeline model tersimpan (mendukung 41 fitur mentah tanpa label).",
    )

    if "demo_df" not in st.session_state:
        st.session_state.demo_df = None
        st.session_state.demo_source = ""

    df_sample_norm, df_sample_att = get_demo_samples()
    selected_features = get_selected_features()

    # Baris Kontrol Atas: Pilihan Model & Template Unduhan
    c_top1, c_top2 = st.columns([1.4, 1], gap="large")
    with c_top1:
        pred_model_label = st.selectbox(
            "1. Pilih Model Klasifikasi",
            list(MODEL_REGISTRY.keys()),
            index=0,
            help="XGBoost merupakan model peringkat #1 dengan skor berbobot 0,9319.",
        )
    with c_top2:
        st.write("")
        st.write("")
        template_csv = pd.concat([df_sample_norm, df_sample_att], ignore_index=True).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Template CSV (2 Contoh Baris · 41 Fitur)",
            data=template_csv,
            file_name="template_input_nslkdd_41fitur.csv",
            mime="text/csv",
            use_container_width=True,
        )

    render_html('<div class="sec-title">2. Sumber Data Koneksi</div>')
    b1, b2, b3 = st.columns([1, 1, 0.8])
    with b1:
        if st.button("Ambil Contoh Data Normal (1 Baris)", use_container_width=True):
            st.session_state.demo_df = df_sample_norm.copy()
            st.session_state.demo_source = "Contoh Data Bawaan · Koneksi Normal (41 Fitur Mentah)"
    with b2:
        if st.button("Ambil Contoh Data Serangan (1 Baris)", use_container_width=True):
            st.session_state.demo_df = df_sample_att.copy()
            st.session_state.demo_source = "Contoh Data Bawaan · Koneksi Serangan (41 Fitur Mentah)"
    with b3:
        if st.button("Reset Input", use_container_width=True):
            st.session_state.demo_df = None
            st.session_state.demo_source = ""

    uploaded_file = st.file_uploader(
        "Atau unggah file CSV berisi 41 fitur mentah NSL-KDD tanpa label (maksimal 5.000 baris):",
        type=["csv"],
    )

    input_df = None
    source_label = ""
    validation_error = None
    validation_notes = []

    if uploaded_file is not None:
        try:
            raw_up = pd.read_csv(uploaded_file)
            if raw_up.empty:
                validation_error = "File CSV kosong (0 baris). Unggah file yang memiliki minimal 1 baris data koneksi."
            elif len(raw_up) > MAX_UPLOAD_ROWS:
                validation_error = (
                    f"Jumlah baris melebihi batas ({len(raw_up):,} baris). "
                    f"Maksimal upload per sesi dibatasi {MAX_UPLOAD_ROWS:,} baris agar inferensi tetap responsif."
                )
            else:
                # Bersihkan kolom label/metadata jika pengguna tidak sengaja ikut mengunggahnya
                found_labels = [c for c in NON_FEATURE_COLS if c in raw_up.columns]
                if found_labels:
                    raw_up = raw_up.drop(columns=found_labels)
                    validation_notes.append(
                        f"Kolom non-fitur ({', '.join(found_labels)}) terdeteksi dan otomatis dihapus sebelum prediksi."
                    )

                # Validasi kelengkapan fitur
                missing_27 = [c for c in selected_features if c not in raw_up.columns]
                missing_41 = [c for c in RAW_41_FEATURES if c not in raw_up.columns]

                if missing_27:
                    preview_missing = ", ".join(missing_41[:8]) if missing_41 else ", ".join(missing_27[:8])
                    extra_cnt = max(len(missing_41), len(missing_27)) - 8
                    suffix = f" (+{extra_cnt} kolom lainnya)" if extra_cnt > 0 else ""
                    validation_error = (
                        f"Format kolom CSV tidak sesuai standar NSL-KDD. Ditemukan {len(raw_up.columns)} kolom, "
                        f"kekurangan fitur wajib: {preview_missing}{suffix}."
                    )
                else:
                    if len(missing_41) == 0:
                        validation_notes.append(
                            f"Validasi lolos: {len(raw_up.columns)} fitur mentah terbaca, otomatis menyaring 27 fitur aktif untuk Pipeline."
                        )
                    else:
                        validation_notes.append(
                            f"Validasi lolos: {len(selected_features)} fitur aktif terdeteksi."
                        )
                    input_df = raw_up.copy()
                    source_label = f"File Unggahan · {uploaded_file.name} ({len(input_df):,} baris)"
        except Exception as exc:
            validation_error = f"Gagal membaca berkas CSV: {exc}"
    elif st.session_state.demo_df is not None:
        input_df = st.session_state.demo_df.copy()
        source_label = st.session_state.demo_source
        validation_notes.append(
            f"Validasi lolos: {input_df.shape[1]} fitur mentah siap diproses oleh Pipeline (otomatis memfilter 27 fitur aktif)."
        )

    # Tampilkan Error Validasi jika format CSV salah
    if validation_error:
        st.error(f"Validasi Gagal — {validation_error}")
    elif input_df is not None:
        for note in validation_notes:
            st.success(note)

        with st.expander(f"Pratinjau Data Input ({source_label})", expanded=False):
            st.dataframe(input_df.head(10), use_container_width=True)

        # Jalankan Inferensi menggunakan Pipeline Tersimpan
        pred_key = MODEL_REGISTRY[pred_model_label]
        pipe = load_model(pred_key)
        X_infer = input_df[selected_features].copy()

        try:
            t0 = time.time()
            preds = pipe.predict(X_infer)
            probs = pipe.predict_proba(X_infer)
            infer_ms = (time.time() - t0) * 1000

            model_classes = list(pipe.classes_)
            prob_df = pd.DataFrame(probs, columns=[f"Prob_{c}" for c in model_classes])
            # Urutkan kolom probabilitas sesuai URUTAN_KELAS
            ordered_prob_cols = [f"Prob_{c}" for c in URUTAN_KELAS if f"Prob_{c}" in prob_df.columns]
            prob_df = prob_df[ordered_prob_cols].round(4)

            max_conf = prob_df.max(axis=1)
            status_risiko = ["Aman" if p == "Normal" else "Berbahaya" for p in preds]

            res_summary_df = pd.DataFrame(
                {
                    "Baris": range(1, len(preds) + 1),
                    "Prediksi_Kategori": preds,
                    "Status": status_risiko,
                    "Keyakinan": (max_conf * 100).round(2).astype(str) + "%",
                }
            )
            full_export_df = pd.concat([res_summary_df, prob_df, input_df.reset_index(drop=True)], axis=1)

            render_html('<div class="sec-title">3. Hasil Klasifikasi & Probabilitas</div>')

            # Tampilan khusus jika 1 baris (contoh tunggal)
            if len(preds) == 1:
                pred_cls = str(preds[0])
                conf_pct = float(max_conf.iloc[0]) * 100
                is_normal = pred_cls == "Normal"
                card_cls = "safe" if is_normal else "danger"
                tag_txt = "STATUS: KONEKSI AMAN" if is_normal else f"PERINGATAN: TERDETEKSI INTRUSI ({pred_cls.upper()})"

                render_html(
                    f"""
                    <div class="verdict-card {card_cls}">
                        <div class="verdict-tag">{tag_txt} · MODEL {pred_model_label.upper()}</div>
                        <div class="verdict-main">Kategori Prediksi: {pred_cls} (Keyakinan {conf_pct:.2f}%)</div>
                        <div class="verdict-sub">{ATTACK_DESC_MAP.get(pred_cls, '')} · Waktu inferensi: {infer_ms:.1f} ms</div>
                    </div>
                    """
                )

                c_p1, c_p2 = st.columns([1.15, 1], gap="large")
                with c_p1:
                    st.caption("Distribusi Probabilitas 5 Kelas")
                    fig_p, ax_p = plt.subplots(figsize=(5.8, 3.2))
                    fig_p.patch.set_facecolor("#FFFFFF")
                    ax_p.set_facecolor("#FFFFFF")
                    p_vals = [float(prob_df[f"Prob_{c}"].iloc[0]) for c in URUTAN_KELAS]
                    p_cols = [
                        "#16A34A" if (c == pred_cls and c == "Normal")
                        else "#DC2626" if c == pred_cls
                        else "#CBD5E1"
                        for c in URUTAN_KELAS
                    ]
                    bars = ax_p.barh(URUTAN_KELAS[::-1], p_vals[::-1], color=p_cols[::-1], height=0.55)
                    ax_p.set_xlim(0, 1.12)
                    ax_p.grid(axis="x", linestyle="--", color="#E2E8F0", alpha=0.8)
                    ax_p.set_axisbelow(True)
                    sns.despine(top=True, right=True, left=True)
                    ax_p.tick_params(axis="y", length=0, labelsize=9.5, colors="#0F172A")
                    ax_p.tick_params(axis="x", labelsize=8.5, colors="#64748B")
                    for bar in bars:
                        w = bar.get_width()
                        ax_p.text(
                            w + 0.018,
                            bar.get_y() + bar.get_height() / 2,
                            f"{w*100:.2f}%",
                            va="center",
                            fontsize=8.5,
                            color="#0F172A",
                            fontweight="semibold",
                        )
                    plt.tight_layout()
                    st.pyplot(fig_p)
                    plt.close(fig_p)

                with c_p2:
                    st.caption("Rincian Skor Probabilitas")
                    tbl_single = pd.DataFrame(
                        {
                            "Kategori": URUTAN_KELAS,
                            "Probabilitas": [round(float(prob_df[f"Prob_{c}"].iloc[0]), 4) for c in URUTAN_KELAS],
                            "Persentase": [f"{float(prob_df[f'Prob_{c}'].iloc[0])*100:.2f}%" for c in URUTAN_KELAS],
                        }
                    )
                    st.dataframe(tbl_single, use_container_width=True, hide_index=True)

            # Tampilan batch jika > 1 baris
            else:
                n_total = len(preds)
                n_norm = int(np.sum(preds == "Normal"))
                n_att = n_total - n_norm

                render_metrics(
                    [
                        {"label": "Total Diprediksi", "value": f"{n_total:,}", "note": f"Model: {pred_model_label}"},
                        {"label": "Koneksi Normal", "value": f"{n_norm:,}", "note": f"{(n_norm/n_total)*100:.1f}% dari total"},
                        {"label": "Terdeteksi Serangan", "value": f"{n_att:,}", "note": f"{(n_att/n_total)*100:.1f}% dari total", "accent": True},
                        {"label": "Waktu Inferensi", "value": f"{infer_ms:.1f} ms", "note": "Tanpa retraining"},
                    ]
                )

                st.caption("Ringkasan Hasil per Kategori")
                dist_pred = (
                    pd.Series(preds)
                    .value_counts()
                    .reindex(URUTAN_KELAS, fill_value=0)
                    .reset_index()
                )
                dist_pred.columns = ["Kategori", "Jumlah Baris"]
                dist_pred["Persentase"] = (dist_pred["Jumlah Baris"] / n_total * 100).round(2).astype(str) + "%"
                st.dataframe(dist_pred, use_container_width=True, hide_index=True)

            st.caption("Tabel Hasil Prediksi & Probabilitas Kelas")
            st.dataframe(pd.concat([res_summary_df, prob_df], axis=1), use_container_width=True, hide_index=True)

            csv_out = full_export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Unduh Hasil Prediksi ({pred_model_label}) · CSV",
                data=csv_out,
                file_name=f"hasil_prediksi_ids_{pred_key}.csv",
                mime="text/csv",
                type="primary",
            )

        except Exception as err:
            st.error(
                f"Terjadi kesalahan saat memproses nilai fitur pada model {pred_model_label}: {err}. "
                "Pastikan tipe data kolom numerik tidak berisi teks."
            )

# ==============================================================================
# HALAMAN 7: TENTANG
# ==============================================================================
elif menu == "Tentang":
    render_header(
        "Project Credits & Scope",
        "Tentang Proyek — by Kelompok 6",
        "Pembagian tugas tim, referensi dataset NSL-KDD, dan batasan metodologi penelitian.",
    )

    render_html('<div class="sec-title">Tim Pengembang — Kelompok 6</div>')
    df_team = pd.DataFrame(
        [
            {"Peran": "A1 · Data Understanding & Koordinator", "Tanggung Jawab": "Audit 25.000 baris data, cleaning log, kamus data, Bab 1–2, serta kompilasi laporan akhir"},
            {"Peran": "A2 · EDA, Preprocessing & Model Non-Pohon", "Tanggung Jawab": "8 grafik EDA, seleksi 27 fitur, split beku 80/20, SVM (RBF) & MLP, Bab 3–4"},
            {"Peran": "A3 · Modeling Pohon & Evaluasi Ranking", "Tanggung Jawab": "XGBoost, Extra Trees, Decision Tree, 5-Fold CV, ranking berbobot, Bab 4–5"},
            {"Peran": "A4 · Web Streamlit & Presentasi", "Tanggung Jawab": "Antarmuka web analitik, modul demo prediksi, deployment cloud, Bab 6 & slide sidang"},
        ]
    )
    st.dataframe(df_team, use_container_width=True, hide_index=True)

    render_html('<div class="sec-title">Sitasi Dataset</div>')
    st.write(
        "Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). "
        "*A Detailed Analysis of the KDD CUP 99 Data Set*. IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA)."
    )

    render_html('<div class="sec-title">Keterbatasan Penelitian</div>')
    render_html(
        """
        <div class="clean-note">
            1. <strong>Penggabungan Train & Test:</strong> File <code>KDDTrain+</code> dan <code>KDDTest+</code> digabung lalu disampel berstrata sehingga variasi serangan pada set uji ikut terpelajari saat pelatihan.<br>
            2. <strong>Modifikasi Proporsi Kelas:</strong> Kelas minoritas (U2R dan R2L) dipertahankan utuh sedangkan kelas besar (DoS dan Probe) dibatasi.<br>
            3. <strong>Ukuran Sampel U2R Kecil:</strong> Total U2R hanya 119 baris (24 baris pada data uji), sehingga perubahan 1 kasus berdampak ~4,17% pada skor Recall.<br>
            4. <strong>Karakteristik Lalu Lintas 1999:</strong> Dataset berasal dari simulasi jaringan tahun 1999 sehingga belum merepresentasikan trafik terenkripsi modern.
        </div>
        """
    )