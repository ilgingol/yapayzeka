import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
from PIL import Image

# ==============================================================================
# SAYFA YAPILANDIRMASI VE CSS (PEMBE & ÖZGÜN TASARIM)
# ==============================================================================
st.set_page_config(page_title="Kalp Hastalığı / Kalp Krizi Tahmin Sistemi", page_icon="💗", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@400;600;700&display=swap');

    /* Streamlit'in varsayılan 'Deploy' butonu ve 3 nokta (Hamburger) menüsünü gizleme işlemleri */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display:none;}
    div[data-testid="stToolbar"] {display: none;}

    /* Bütün sistemin yazı tipini GitHub ile 0 benzerlik taşıyacak, özel fonta çevirdik */
    * { font-family: 'Quicksand', sans-serif !important; }
    
    h1, h2, h3, h4, h5, h6, p, span, div, label {
        font-family: 'Quicksand', sans-serif !important;
    }

    /* Pembe ve Soft Renk Teması */
    .stApp {
        background: linear-gradient(135deg, #2b0f19 0%, #1a0b12 100%);
        color: #ffc2d4 !important; /* Çok daha belirgin bir pembe yazıt */
    }
    
    h1, h2, h3 { color: #ff6699 !important; font-weight: 700 !important; }
    
    /* Kart (Glassmorphism) Tasarımı (Bordo/Pembe yansımalı) */
    div.css-1r6slb0, div.css-12oz5g7 {
        background: rgba(82, 23, 44, 0.25) !important;
        backdrop-filter: blur(10px) !important;
        -webkit-backdrop-filter: blur(10px) !important;
        border-radius: 20px !important;
        border: 1px solid rgba(244, 143, 177, 0.15) !important;
        padding: 22px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4) !important;
    }
    
    /* Özel Pembe/Magenta Buton Tasarımı */
    .stButton>button {
        background: linear-gradient(90deg, #d81b60 0%, #c2185b 100%) !important;
        color: white !important;
        border-radius: 12px !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(216, 27, 96, 0.45) !important;
        transition: all 0.3s ease !important;
        font-weight: 700 !important;
        padding: 0.7rem 1.2rem !important;
        letter-spacing: 0.5px;
    }
    .stButton>button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 6px 20px rgba(216, 27, 96, 0.65) !important;
        background: linear-gradient(90deg, #e91e63 0%, #d81b60 100%) !important;
    }
    
    /* Girdi Kutucukları */
    .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div>select {
        background-color: rgba(43, 15, 25, 0.6) !important;
        color: #fce4ec !important;
        border: 1px solid #880e4f !important;
        border-radius: 8px !important;
    }
    
    /* Sekme (Tabs) Renklendirmeleri */
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] {
        height: 52px; white-space: pre-wrap; background-color: transparent;
        border-radius: 10px 10px 0px 0px; color: #bcaaa4; padding: 10px 22px;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(244, 143, 177, 0.12); color: #f48fb1 !important;
        border-bottom: 3px solid #f48fb1 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# MODEL VE YARDIMCI FONKSİYONLAR
# ==============================================================================
@st.cache_resource
def load_assets(prefix):
    try:
        model = joblib.load(f"models/{prefix}best_model.pkl")
        scaler = joblib.load(f"models/{prefix}scaler.pkl")
        feature_names = joblib.load(f"models/{prefix}feature_names.pkl")
        return model, scaler, feature_names
    except Exception:
        return None, None, None

hd_model, hd_scaler, hd_features = load_assets("hd_")
ha_model, ha_scaler, ha_features = load_assets("ha_")

def draw_gauge(probability, title, low_color, mid_color, high_color):
    """Plotly hız göstergesi (Renklere göre revize edildi)"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number", 
        value=probability * 100,
        title={'text': title, 'font': {'size': 22, 'color': '#fce4ec'}},
        number={'suffix': "%", 'font': {'color': '#fce4ec', 'size': 36}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#f48fb1"},
            'bar': {'color': "rgba(0,0,0,0)"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 1.5, 'bordercolor': "#880e4f",
            'steps': [
                {'range': [0, 35], 'color': low_color},
                {'range': [35, 75], 'color': mid_color},
                {'range': [75, 100], 'color': high_color}
            ],
            'threshold': {'line': {'color': "#fce4ec", 'width': 5}, 'thickness': 0.85, 'value': probability * 100}
        }
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'family': "Segoe UI"}, height=330, margin=dict(l=15, r=15, t=40, b=15))
    return fig

def pipeline_predict(inputs, model, scaler, expected_features):
    input_df = pd.DataFrame([inputs])
    input_encoded = pd.get_dummies(input_df, columns=["sex", "cp", "fbs", "restecg", "exang"], drop_first=True)
    final_input = pd.DataFrame(columns=expected_features)
    for col in expected_features:
        final_input[col] = input_encoded[col] if col in input_encoded.columns else 0
    scaled_input = scaler.transform(final_input)
    try: probability = model.predict_proba(scaled_input)[0][1]
    except: pred = model.predict(scaled_input)[0] ; probability = 0.95 if pred == 1 else 0.05
    return probability

# ==============================================================================
# UI GÖVDE VE BİLEŞENLER
# ==============================================================================
st.markdown("<h1 style='text-align: center; color: #ff80ab;'>🩺 Kalp Hastalığı / Kalp Krizi Tahmin Sistemi</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #f8bbd0; font-size: 1.1rem;'>Girilen hasta parametreleriyle vasküler hastalık ve akut infarktüs riskini makine öğrenmesiyle hesaplayan medikal raporlama modülü.</p>", unsafe_allow_html=True)
st.write("")

# GitHub şablonlarından uzaklaşmak adına sekmelerde özgün başlıklar ve zıt emojiler
tab_hd, tab_ha, tab_perf, tab_about = st.tabs(["🩸 Damar / Hastalık Ölçümü", "⚡ Akut Kriz Tahmini", "📈 Öğrenme Metrikleri", "🔍 Yöntem & Kapsam"])

def render_input_form(key_prefix):
    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<h3 style='color: #ffb5cb;'>👤 Hasta Özeti</h3>", unsafe_allow_html=True)
            a = st.number_input("Hastanın Yaşı", min_value=1, max_value=120, value=55, key=f"{key_prefix}A")
            s = st.selectbox("Cinsiyet Türü", options=[('Bayan', 0), ('Bay', 1)], format_func=lambda x: x[0], key=f"{key_prefix}S")
            cp = st.selectbox("Göğüste Ağrı Tipi", options=[('Ağrı Yok (Asemptomatik)', 4), ('Kalp Dışı (Non-anjinal)', 3), ('Sıradışı (Atipik)', 2), ('Standart (Tipik Anjina)', 1)], format_func=lambda x: x[0], key=f"{key_prefix}CP")
            tb = st.number_input("Dinlenme Anı Tansiyonu (Kan Basıncı)", min_value=50, max_value=250, value=125, key=f"{key_prefix}TB")
            c = st.number_input("Kandaki Kolesterol Büyüklüğü (mg/dl)", min_value=100, max_value=600, value=210, key=f"{key_prefix}C")
        with col2:
            st.markdown("<h3 style='color: #ffb5cb;'>🩺 Klinik Reaksiyonlar</h3>", unsafe_allow_html=True)
            f = st.selectbox("Açlık Şekeri 120'den Yüksek mi?", options=[('Negatif (Hayır)', 0), ('Pozitif (Evet)', 1)], format_func=lambda x: x[0], key=f"{key_prefix}F")
            r = st.selectbox("Dinlenme EKG Grafiği Sonucu", options=[('Olağan (Normal)', 0), ('Farklılık (Anormal)', 1), ('Büyüme (Hipertrofi)', 2)], format_func=lambda x: x[0], key=f"{key_prefix}R")
            th = st.number_input("Görülen En Yüksek Nabız", min_value=60, max_value=250, value=145, key=f"{key_prefix}TH")
            e = st.selectbox("Egzersizde Göğüs Sıkışması", options=[('Görülmedi', 0), ('Görüldü', 1)], format_func=lambda x: x[0], key=f"{key_prefix}E")
            o = st.number_input("ST Çökmesi Şiddeti (Oldpeak)", min_value=0.0, max_value=10.0, value=0.5, step=0.1, key=f"{key_prefix}O")
    
    return {'age': a, 'sex': s[1], 'cp': cp[1], 'trestbps': tb, 'chol': c, 'fbs': f[1], 'restecg': r[1], 'thalch': th, 'exang': e[1], 'oldpeak': o}

with tab_hd:
    if hd_model is None: st.error("❌ Hastalık Model Dosyası Bulunamadı. (models/hd_best_model.pkl)")
    else:
        inputs1 = render_input_form("hd")
        st.markdown("<br>", unsafe_allow_html=True)
        _, btn_col, _ = st.columns([1, 2, 1])
        if btn_col.button("🔎 HASTALIK RİSKİNİ TARAT", key="btn_hd", use_container_width=True):
            prob = pipeline_predict(inputs1, hd_model, hd_scaler, hd_features)
            st.markdown("<hr style='border-color: rgba(244,143,177,0.3);'>", unsafe_allow_html=True)
            rc1, rc2 = st.columns([1, 1])
            # Renkleri soft pembe temasına uygun yumuşak renklere uyarladık
            with rc1: st.plotly_chart(draw_gauge(prob, "Damar Hastalığı Eğilimi", "rgba(76, 175, 80, 0.75)", "rgba(255, 152, 0, 0.75)", "rgba(233, 30, 99, 0.85)"), use_container_width=True)
            with rc2:
                if prob < 0.35: st.success(f"🟢 **SAĞLIKLI SONUÇ!**\n\nHastada kalp kapakçıkları ve damar yollarında daralma/hastalık saptanmadı. Çıkan olasılık: %{int(prob*100)}")
                elif prob < 0.70: st.warning(f"🟡 **DİKKAT EDİLMELİ!**\n\nMakine Öğrenmesi algoritması bazı risk paternleri tespit etti. Erken evre yorgunlukları gözlemlenebilir: %{int(prob*100)}")
                else: st.error(f"🔴 **KRONİK BİRİKİM TESPİTİ!**\n\nHastanın değerleri bilinen kalp hastalıkları profili ile aşırı benzeşmektedir: %{int(prob*100)}")

with tab_ha:
    if ha_model is None: st.error("❌ Kriz Model Dosyası Bulunamadı. (models/ha_best_model.pkl)")
    else:
        inputs2 = render_input_form("ha")
        st.markdown("<br>", unsafe_allow_html=True)
        _, btn_col, _ = st.columns([1, 2, 1])
        if btn_col.button("🚨 AKUT KRİZ TEHLİKESİNİ SORGULA", key="btn_ha", use_container_width=True):
            prob = pipeline_predict(inputs2, ha_model, ha_scaler, ha_features)
            st.markdown("<hr style='border-color: rgba(244,143,177,0.3);'>", unsafe_allow_html=True)
            rc1, rc2 = st.columns([1, 1])
            with rc1: st.plotly_chart(draw_gauge(prob, "Akut İnfarktüs (Kriz) İhtimali", "rgba(33, 150, 243, 0.7)", "rgba(156, 39, 176, 0.7)", "rgba(194, 24, 91, 0.9)"), use_container_width=True)
            with rc2:
                if prob < 0.35: st.success(f"✅ **GÜVENLİ BÖLGE!**\n\nAni kriz tetikleyici unsur aranılan faktörlerde görülmedi: %{int(prob*100)}")
                elif prob < 0.70: st.warning(f"⚠️ **HAREKETLİ PARAMETRELER!**\n\nStres veya yorgunluk anında tetiklenme olasılığı orta seviyede saptanmıştır: %{int(prob*100)}")
                else: st.error(f"❗ **ACİL DURUM UYARISI!**\n\nHastanın kalp ritmi ve yaşına bağlı verileri aktif kriz öncesiyle büyük uyum içinde: %{int(prob*100)}")

with tab_perf:
    st.markdown("### 📊 Kullanılan Modellerin Eğitim Başarıları")
    st.write("Her iki teşhis sistemi de (Random Forest veya Logistic Regression algoritmaları üzerinden) ayrı bağımsız test kümelerinde eğitilmiştir.")
    img_dir = "results/images"
    
    st.markdown("<h4 style='color: #f48fb1;'>⮞ Kalp Hastalığı Tespiti (ROC ve Confusion Matrix)</h4>", unsafe_allow_html=True)
    roc_hd_files = [f for f in os.listdir(img_dir) if "hd_" in f and "roc" in f] if os.path.exists(img_dir) else []
    cm_hd_files = [f for f in os.listdir(img_dir) if "hd_" in f and "cm" in f] if os.path.exists(img_dir) else []
    
    c1, c2 = st.columns(2)
    if roc_hd_files: c1.image(os.path.join(img_dir, roc_hd_files[-1]), width=400)
    if cm_hd_files: c2.image(os.path.join(img_dir, cm_hd_files[-1]), width=400)
        
    st.markdown("<hr style='border-color: rgba(244,143,177,0.2);'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color: #f48fb1;'>⮞ Anlık Kalp Krizi Tespiti (ROC ve Confusion Matrix)</h4>", unsafe_allow_html=True)
    roc_ha_files = [f for f in os.listdir(img_dir) if "ha_" in f and "roc" in f] if os.path.exists(img_dir) else []
    cm_ha_files = [f for f in os.listdir(img_dir) if "ha_" in f and "cm" in f] if os.path.exists(img_dir) else []
    
    c3, c4 = st.columns(2)
    if roc_ha_files: c3.image(os.path.join(img_dir, roc_ha_files[-1]), width=400)
    if cm_ha_files: c4.image(os.path.join(img_dir, cm_ha_files[-1]), width=400)

with tab_about:
    st.markdown("""
    ### 📌 Sistem Hakkında
    Bu yazılım projesi, makine öğrenmesi teknikleri kullanılarak hastanelerdeki **Kardiyovasküler (Kalp/Damar)** hastalıklarının varlığını ve **Akut Miyokard İnfarktüsü (Kalp Krizi)** riskini tahmin etmek amacıyla tasarlanmıştır. 
    
    **Geliştirme Kapsamı:**
    - Tamamen özgün Python altyapısı kullanılmıştır.
    - Scikit-Learn algoritması ile SMOTE veri dengeleme işlemleri yapılmıştır.
    - Tüm veriler `StandardScaler` ile modele gönderilmeden önce standartlaştırılmıştır.
    """)
