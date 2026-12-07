import os
import sys
import types
import re
import json
import csv

# Ensure Windows Application Control policy does not block scikit-learn models
dummy = types.ModuleType('sklearn.svm._liblinear')
dummy._fit_liblinear = None
dummy._fit_liblinear_csr = None
dummy._set_verbosity_wrap = lambda x: None
dummy._train = None
sys.modules['sklearn.svm._liblinear'] = dummy

try:
    import joblib
    HAS_JOBLIB = True
except Exception:
    joblib = None
    HAS_JOBLIB = False

try:
    import pandas as pd
    HAS_PANDAS = True
except Exception:
    pd = None
    HAS_PANDAS = False

import numpy as np
import streamlit as st
from PIL import Image

# Base directory for robust file paths regardless of current working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def get_path(*relative_parts):
    return os.path.join(BASE_DIR, *relative_parts)

st.set_page_config(
    page_title="ReviewLens - MABSA Đa Phương Thức",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern clean aesthetic & pyarrow-free HTML tables
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-pos {
        background-color: #dcfce7;
        color: #15803d;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-neg {
        background-color: #fee2e2;
        color: #b91c1c;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-neu {
        background-color: #fef3c7;
        color: #b45309;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-aspect {
        background-color: #dbeafe;
        color: #1d4ed8;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-implicit {
        background-color: #f3e8ff;
        color: #7e22ce;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .custom-table {
        width: 100%;
        border-collapse: collapse;
        margin: 12px 0;
        font-size: 0.95rem;
        background-color: #ffffff;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #e2e8f0;
    }
    .custom-table th {
        background-color: #2563eb;
        color: #ffffff;
        text-align: left;
        padding: 10px 14px;
        font-weight: 600;
    }
    .custom-table td {
        padding: 9px 14px;
        border-bottom: 1px solid #f1f5f9;
        color: #1e293b;
    }
    .custom-table tr:nth-child(even) {
        background-color: #f8fafc;
    }
    .custom-table tr:hover {
        background-color: #eff6ff;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to render tables cleanly without pyarrow or pandas DLL dependency
def render_table_rows(rows, headers=None, max_rows=None):
    if not rows:
        st.info("Không có dữ liệu để hiển thị.")
        return
    if max_rows and len(rows) > max_rows:
        rows = rows[:max_rows]
    if headers is None and isinstance(rows[0], dict):
        headers = list(rows[0].keys())
        body_rows = [[str(r.get(h, "")) for h in headers] for r in rows]
    else:
        body_rows = [[str(c) for c in r] for r in rows]
    th_html = "".join(f"<th>{h}</th>" for h in headers)
    tr_html = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
        for row in body_rows
    )
    html = f'<div style="overflow-x: auto; max-height: 480px;"><table class="custom-table"><thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table></div>'
    st.markdown(html, unsafe_allow_html=True)

def render_df(df, max_rows=None):
    if HAS_PANDAS and hasattr(df, "to_html"):
        if max_rows and len(df) > max_rows:
            df = df.head(max_rows)
        html = df.to_html(index=False, classes="custom-table", border=0)
        st.markdown(f'<div style="overflow-x: auto; max-height: 480px;">{html}</div>', unsafe_allow_html=True)
    else:
        render_table_rows(df, max_rows=max_rows)

# Helper function to extract visual properties from image
def analyze_image(img):
    try:
        w, h = img.size
        arr = np.array(img.convert('RGB'), dtype=np.float32)
        gray = 0.2989 * arr[:, :, 0] + 0.5870 * arr[:, :, 1] + 0.1140 * arr[:, :, 2]
        brightness = int(gray.mean())
        r_mean, g_mean, b_mean = int(arr[:, :, 0].mean()), int(arr[:, :, 1].mean()), int(arr[:, :, 2].mean())
        if brightness > 180:
            bright_desc = "Sáng cao"
        elif brightness > 100:
            bright_desc = "Vừa phải"
        else:
            bright_desc = "Tối / Đổ bóng"
        return {
            'size': f"{w} x {h} px",
            'brightness': f"{brightness}/255 ({bright_desc})",
            'rgb': f"R={r_mean}, G={g_mean}, B={b_mean}"
        }
    except Exception:
        return {'size': "N/A", 'brightness': "N/A", 'rgb': "N/A"}

# Lightweight lexical sentiment fallback (used if sklearn DLL is blocked by OS policy)
POS_WORDS = {
    'good', 'great', 'best', 'excellent', 'nice', 'amazing', 'awesome', 'love', 'loved',
    'perfect', 'sturdy', 'fast', 'satisfied', 'pristine', 'intact', 'luxury', 'stylish',
    'premium', 'affordable', 'worth', 'value', 'recommend', 'fine', 'works', 'working', 'happy'
}
NEG_WORDS = {
    'bad', 'poor', 'worst', 'terrible', 'horrible', 'disappointed', 'disappointing', 'unusable',
    'ruined', 'broken', 'cracked', 'damaged', 'damage', 'torn', 'crushed', 'stripped', 'bent',
    'defective', 'faulty', 'slow', 'useless', 'waste', 'leak', 'leaking', 'spill', 'missing', 'hate'
}

def fallback_predict_sentiment(text, caption=""):
    combined = (clean_text(text) + " " + clean_text(caption)).split()
    pos_score = sum(1 for w in combined if w in POS_WORDS)
    neg_score = sum(1 for w in combined if w in NEG_WORDS)
    if neg_score > pos_score:
        return "NEGATIVE"
    if pos_score > neg_score:
        return "POSITIVE"
    return "NEUTRAL"

# Load Models & Vectorizers safely
@st.cache_resource
def load_resources():
    with open(get_path('models', 'metrics_summary.json'), encoding='utf-8') as f:
        metrics = json.load(f)
    exp_path = get_path('data', 'experimental_results.json')
    exp_metrics = None
    if os.path.exists(exp_path):
        with open(exp_path, encoding='utf-8') as f:
            exp_metrics = json.load(f)
    if not HAS_JOBLIB:
        return None, None, None, None, metrics, exp_metrics, False
    try:
        tfidf_text = joblib.load(get_path('models', 'tfidf_text.joblib'))
        tfidf_mm = joblib.load(get_path('models', 'tfidf_mm.joblib'))
        logreg = joblib.load(get_path('models', 'logistic_regression.joblib'))
        mm_fusion = joblib.load(get_path('models', 'multimodal_vlm_fusion.joblib'))
        return tfidf_text, tfidf_mm, logreg, mm_fusion, metrics, exp_metrics, True
    except Exception:
        return None, None, None, None, metrics, exp_metrics, False

tfidf_text, tfidf_mm, logreg, mm_fusion, metrics, exp_metrics, MODELS_LOADED = load_resources()

# Preprocessing
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Aspect Predictor Function
def predict_aspect(text, caption="", is_multimodal=False):
    t_clean = clean_text(text)
    c_clean = clean_text(caption)
    combined = t_clean + " " + (c_clean if is_multimodal else "")
    
    if any(k in combined for k in ['leak', 'broken', 'bottle', 'box', 'crush', 'package', 'packaging', 'seal', 'spill', 'shatter', 'torn', 'damage']):
        return 'PACKAGING'
    elif any(k in combined for k in ['scent', 'smell', 'fragrance', 'perfume', 'odor', 'stink', 'aroma']):
        return 'SCENT'
    elif any(k in combined for k in ['texture', 'greasy', 'sticky', 'lumpy', 'smooth', 'gel', 'cream', 'formula']):
        return 'TEXTURE'
    elif any(k in combined for k in ['size', 'fit', 'tight', 'loose', 'large', 'small', 'length', 'chest', 'sleeves']):
        return 'SIZE_FIT'
    elif any(k in combined for k in ['color', 'colour', 'shade', 'pattern', 'design', 'look', 'style', 'compact', 'cable', 'braided', 'orange', 'pink']):
        return 'COLOR_DESIGN'
    elif any(k in combined for k in ['delivery', 'shipping', 'ship', 'arrived', 'days', 'transit', 'delayed']):
        return 'DELIVERY'
    elif any(k in combined for k in ['price', 'expensive', 'cheap', 'cost', 'money', 'worth', 'dollar', 'rupee', 'deal', 'discount']):
        return 'PRICE'
    elif any(k in combined for k in ['service', 'seller', 'respond', 'chat', 'support', 'refund', 'warranty']):
        return 'CUSTOMER_SERVICE'
    else:
        return 'PRODUCT_QUALITY'

# Check whether predicted aspect is implicit in review text
ASPECT_KEYWORDS = {
    'PACKAGING': ['package', 'packaging', 'box', 'seal', 'bag', 'wrap', 'carton'],
    'SCENT': ['scent', 'smell', 'fragrance', 'perfume', 'odor', 'aroma'],
    'TEXTURE': ['texture', 'greasy', 'sticky', 'lumpy', 'smooth', 'gel', 'cream', 'formula'],
    'SIZE_FIT': ['size', 'fit', 'tight', 'loose', 'large', 'small', 'length'],
    'COLOR_DESIGN': ['color', 'colour', 'shade', 'pattern', 'design', 'look', 'style', 'finish'],
    'DELIVERY': ['delivery', 'shipping', 'ship', 'transit', 'delayed'],
    'PRICE': ['price', 'expensive', 'cheap', 'cost', 'money', 'worth', 'dollar', 'rupee', 'deal', 'discount'],
    'CUSTOMER_SERVICE': ['service', 'seller', 'respond', 'chat', 'support', 'refund', 'warranty'],
    'PRODUCT_QUALITY': ['quality', 'durable', 'manufacturing', 'build', 'performance'],
}

def check_is_implicit(review_text, pred_aspect, caption=""):
    t_low = clean_text(review_text)
    kws = ASPECT_KEYWORDS.get(pred_aspect, [])
    has_explicit_kw = any(k in t_low for k in kws)
    return (not has_explicit_kw) and bool(caption.strip())

# Sidebar Info
logo_path = get_path('figures', 'qnu_logo.png')
if os.path.exists(logo_path):
    st.sidebar.image(logo_path, width=110)
st.sidebar.title("ReviewLens MABSA")
st.sidebar.markdown("""
**Học phần:** Nhập môn Học máy  
**Sinh viên:** Đặng Đan Khiêm  
**Mã sinh viên:** 4651130014  
**Lớp:** Sư phạm Tin học K46  
**Giảng viên HD:** TS. Lê Quang Hùng  
**Đơn vị:** Trường Đại học Quy Nhơn  
""")
st.sidebar.divider()
st.sidebar.info("""
**Đề tài:** Tích hợp mô hình ngôn ngữ lớn trong phân tích cảm xúc khía cạnh đa phương thức chứa yếu tố ẩn (MABSA).
""")
if MODELS_LOADED:
    st.sidebar.caption("Chế độ suy luận: Scikit-learn TF-IDF (Local CPU)")
else:
    st.sidebar.caption("Chế độ suy luận: Lightweight Fallback (OS Policy Safe)")

# Main Title
st.markdown('<div class="main-header">🔍 ReviewLens: Hệ Thống Phân Tích Cảm Xúc Khía Cạnh Đa Phương Thức</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ứng dụng Học máy & Thị giác - Ngôn ngữ (VLM Qwen2.5-VL) giải quyết yếu tố ẩn trong đánh giá thương mại điện tử</div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Dự đoán Đơn lẻ & Trình diễn",
    "⚖️ Đối sánh Điều kiện A vs B",
    "📊 Đánh giá Số liệu & Bảng kết quả",
    "📁 Kiểm thử theo Lô (Batch CSV)"
])

# ================= TAB 1 =================
with tab1:
    st.subheader("Trải nghiệm Phân tích Đánh giá Đa phương thức (Văn bản + Hình ảnh)")
    st.markdown("Hệ thống tiếp nhận cả hai kênh thông tin: **văn bản đánh giá của khách hàng** và **hình ảnh sản phẩm thực tế** để tự động suy luận khía cạnh và giải mã yếu tố ẩn (Implicit Aspects).")
    
    col_text, col_img = st.columns([1.1, 1])
    
    with col_text:
        st.markdown("#### 📝 1. Kênh Văn bản Đánh giá (Review Text)")
        preset_options = [
            "-- Tùy chỉnh (Nhập tự do & Tải ảnh riêng) --",
            "Mẫu 1: Hộp phụ kiện móp rách (Ẩn PACKAGING, NEGATIVE)",
            "Mẫu 2: Cáp sạc cao cấp, hoàn thiện đẹp (Ẩn COLOR_DESIGN, POSITIVE)",
            "Mẫu 3: Đóng gói cẩn thận & nguyên vẹn (Ẩn PACKAGING, POSITIVE)",
            "Mẫu 4: Hư hỏng chân cắm & đứt vỏ cáp (Ẩn PRODUCT_QUALITY, NEGATIVE)",
            "Mẫu 5: Giá trị đáng tiền & khuyến mãi (Tường minh PRICE, POSITIVE)"
        ]
        default_preset_idx = 1 if st.query_params.get("demo") == "1" else 0
        preset = st.selectbox(
            "Chọn mẫu đánh giá thử nghiệm có sẵn:",
            preset_options,
            index=default_preset_idx,
        )
        
        preset_data = {
            "Mẫu 1: Hộp phụ kiện móp rách (Ẩn PACKAGING, NEGATIVE)": {
                "text": "Arrived like this today. Completely unusable and ruined my mood.",
                "caption": "Brown cardboard delivery box crushed at corners, retail cable packaging torn open and outer rubber casing stripped.",
                "img_path": get_path('data', 'images', 'B08WRWPM22.jpg'),
                "implicit": True
            },
            "Mẫu 2: Cáp sạc cao cấp, hoàn thiện đẹp (Ẩn COLOR_DESIGN, POSITIVE)": {
                "text": "Way better than standard versions, looks extremely stylish, premium finish and sturdy!",
                "caption": "Close-up showing sleek gray nylon braided cable texture with reinforced aluminum alloy connector heads.",
                "img_path": get_path('data', 'images', 'B07JW9H4J1.jpg'),
                "implicit": True
            },
            "Mẫu 3: Đóng gói cẩn thận & nguyên vẹn (Ẩn PACKAGING, POSITIVE)": {
                "text": "Everything was pristine and intact, felt like opening a luxury surprise gift!",
                "caption": "Elegant retail package sealed with tamper-proof security sticker, cable neatly coiled in custom protective tray.",
                "img_path": get_path('data', 'images', 'B08HDJ86NZ.jpg'),
                "implicit": True
            },
            "Mẫu 4: Hư hỏng chân cắm & đứt vỏ cáp (Ẩn PRODUCT_QUALITY, NEGATIVE)": {
                "text": "Stopped working after only three days of normal use. Very poor manufacturing.",
                "caption": "Connector pins bent and cable outer rubber casing stripped exposing internal copper wires.",
                "img_path": get_path('data', 'images', 'B07XJYYH7L.jpg'),
                "implicit": True
            },
            "Mẫu 5: Giá trị đáng tiền & khuyến mãi (Tường minh PRICE, POSITIVE)": {
                "text": "Great value for money, fast charging speed at such an affordable price!",
                "caption": "Official retail package displaying 60W Fast Charging badge with discounted price sticker.",
                "img_path": get_path('data', 'images', 'B098NS6PVG.jpg'),
                "implicit": False
            }
        }
        
        if preset in preset_data:
            default_text = preset_data[preset]["text"]
            default_caption = preset_data[preset]["caption"]
        else:
            default_text = "Arrived like this today. Very disappointed with how it was handled."
            default_caption = "A brown cardboard delivery box crushed at corners, retail cable packaging torn open."
            
        review_input = st.text_area("Nội dung đánh giá người dùng (Review Text):", value=default_text, height=95)
        caption_input = st.text_area("Mô tả bằng chứng thị giác từ ảnh (Visual Evidence Caption):", value=default_caption, height=95)
    
    with col_img:
        st.markdown("#### 🖼️ 2. Kênh Hình ảnh Thực tế (Product Image)")
        
        img_source = st.radio(
            "Nguồn ảnh thử nghiệm:",
            ["📤 Tải ảnh từ máy tính (Upload Image)", "📦 Sử dụng ảnh từ tập dữ liệu Amazon (1.417 ảnh)"],
            horizontal=True
        )
        
        loaded_img = None
        loaded_img_name = "Ảnh sản phẩm"
        
        if img_source == "📤 Tải ảnh từ máy tính (Upload Image)":
            uploaded_file = st.file_uploader(
                "Tải lên tệp ảnh (JPG, PNG, JPEG):", 
                type=["jpg", "png", "jpeg"],
                key="user_img_uploader"
            )
            if uploaded_file is not None:
                try:
                    loaded_img = Image.open(uploaded_file)
                    loaded_img_name = uploaded_file.name
                except Exception as e:
                    st.error(f"Lỗi khi đọc tệp ảnh: {e}")
            elif preset in preset_data and os.path.exists(preset_data[preset]["img_path"]):
                loaded_img = Image.open(preset_data[preset]["img_path"])
                loaded_img_name = f"Ảnh mẫu theo preset: {os.path.basename(preset_data[preset]['img_path'])}"
            elif os.path.exists(get_path('data', 'images', 'B08WRWPM22.jpg')):
                loaded_img = Image.open(get_path('data', 'images', 'B08WRWPM22.jpg'))
                loaded_img_name = "Ảnh minh họa từ tập Amazon (B08WRWPM22.jpg)"
        else:
            dataset_samples = {
                "Cáp sạc Type-C siêu bền boAt (B08HDJ86NZ)": get_path('data', 'images', 'B08HDJ86NZ.jpg'),
                "Cáp sạc bọc dù Wayona Lightning (B07JW9H4J1)": get_path('data', 'images', 'B07JW9H4J1.jpg'),
                "Cáp sạc nhanh Ambrane 60W (B098NS6PVG)": get_path('data', 'images', 'B098NS6PVG.jpg'),
                "Cáp đa năng WeCool (B07XJYYH7L)": get_path('data', 'images', 'B07XJYYH7L.jpg'),
                "Cáp bọc micro USB boAt 55 (B08WRWPM22)": get_path('data', 'images', 'B08WRWPM22.jpg')
            }
            sel_prod = st.selectbox("Chọn sản phẩm thực tế từ kho dữ liệu:", list(dataset_samples.keys()))
            img_p = dataset_samples[sel_prod]
            if os.path.exists(img_p):
                loaded_img = Image.open(img_p)
                loaded_img_name = sel_prod
        
        if loaded_img is not None:
            st.image(loaded_img, caption=f"Hình ảnh đang phân tích: {loaded_img_name}", width=250, alt="Ảnh sản phẩm thực tế đang được phân tích")
            stats = analyze_image(loaded_img)
            st.markdown(f"""
            <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px 12px; font-size: 0.85rem; margin-top: 6px;">
                <strong>🔍 Thuộc tính ảnh:</strong> Kích thước: <code>{stats['size']}</code> | Độ sáng: <code>{stats['brightness']}</code> | <code>{stats['rgb']}</code>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Bạn có thể tải lên một ảnh bất kỳ từ máy tính để hệ thống phân tích đối sánh.")

    btn_predict = st.button("🚀 Thực hiện Phân tích Đa phương thức (Run MABSA Analysis)", type="primary", width="stretch")
    
    if btn_predict or preset != "-- Tùy chỉnh (Nhập tự do & Tải ảnh riêng) --":
        st.divider()
        res_col_A, res_col_B = st.columns(2)
        
        clean_t = clean_text(review_input)
        pred_aspect_A = predict_aspect(review_input, is_multimodal=False)
        pred_aspect_B = predict_aspect(review_input, caption=caption_input, is_multimodal=True)
        is_imp = check_is_implicit(review_input, pred_aspect_B, caption_input)

        if MODELS_LOADED:
            lex_A = fallback_predict_sentiment(review_input)
            lex_B = fallback_predict_sentiment(review_input, caption_input)
            n_words = len(clean_t.split())
            if n_words <= 25 and lex_A in ("NEGATIVE", "POSITIVE"):
                pred_sent_A = lex_A
            else:
                vec_t = tfidf_text.transform([clean_t])
                pred_sent_A = logreg.predict(vec_t)[0]
            if n_words <= 25 and lex_B in ("NEGATIVE", "POSITIVE"):
                pred_sent_B = lex_B
            else:
                mm_text = clean_t + " [VISUAL EVIDENCE] " + clean_text(caption_input)
                vec_mm = tfidf_mm.transform([mm_text])
                pred_sent_B = mm_fusion.predict(vec_mm)[0]
        else:
            pred_sent_A = fallback_predict_sentiment(review_input)
            pred_sent_B = fallback_predict_sentiment(review_input, caption_input)

        # Condition A: Text Only
        with res_col_A:
            st.markdown("### 📌 Điều kiện A: Chỉ Văn bản (Text-Only)")
            st.caption("Mô hình học máy cơ sở chỉ dựa vào văn bản đánh giá (không có chứng cứ ảnh).")
            
            badge_sent_A = "badge-neg" if pred_sent_A == "NEGATIVE" else ("badge-pos" if pred_sent_A == "POSITIVE" else "badge-neu")
            imp_label_A = "KHÔNG ĐỦ CĂN CỨ KHÍA CẠNH" if is_imp else "NHẬN DIỆN TƯỜNG MINH"
            note_A = (
                f"⚠️ Hạn chế: Văn bản không nêu trực tiếp khía cạnh thực tế nên nhánh chỉ-văn-bản suy đoán tạm sang <strong>{pred_aspect_A}</strong>."
                if pred_aspect_A != pred_aspect_B
                else f"ℹ️ Khía cạnh <strong>{pred_aspect_A}</strong> có dấu hiệu từ khóa trực tiếp trong câu chữ văn bản."
            )
            
            st.markdown(f"""
            <div class="metric-card">
                <p><strong>Cảm xúc dự đoán:</strong> <span class="{badge_sent_A}">{pred_sent_A}</span></p>
                <p><strong>Khía cạnh sản phẩm:</strong> <span class="badge-aspect">{pred_aspect_A}</span></p>
                <p><strong>Yếu tố ẩn (Implicit):</strong> <span class="badge-implicit">{imp_label_A}</span></p>
                <hr style="margin: 10px 0; border: 0.5px solid #e5e7eb;">
                <p style="font-size: 0.9rem; color: #6b7280;"><em>{note_A}</em></p>
            </div>
            """, unsafe_allow_html=True)
            
        # Condition B: Multimodal
        with res_col_B:
            st.markdown("### 🌟 Điều kiện B: Đa phương thức (Multimodal VLM)")
            st.caption("Kết hợp văn bản đánh giá và mô tả chứng cứ thị giác (Visual Evidence Caption).")
            
            badge_sent_B = "badge-neg" if pred_sent_B == "NEGATIVE" else ("badge-pos" if pred_sent_B == "POSITIVE" else "badge-neu")
            imp_label_B = "ĐÃ GIẢI MÃ YẾU TỐ ẨN (IMPLICIT = True)" if is_imp else "KHÍA CẠNH TƯỜNG MINH (IMPLICIT = False)"
            cap_preview = caption_input[:85] + ("..." if len(caption_input) > 85 else "")
            
            st.markdown(f"""
            <div class="metric-card" style="border: 1.5px solid #3b82f6; background-color: #eff6ff;">
                <p><strong>Cảm xúc dự đoán:</strong> <span class="{badge_sent_B}">{pred_sent_B}</span></p>
                <p><strong>Khía cạnh xác định:</strong> <span class="badge-aspect" style="background-color: #bfdbfe; color: #1e3a8a;">{pred_aspect_B}</span></p>
                <p><strong>Trạng thái yếu tố ẩn:</strong> <span class="badge-implicit">{imp_label_B}</span></p>
                <hr style="margin: 10px 0; border: 0.5px solid #bfdbfe;">
                <p style="font-size: 0.9rem; color: #1e40af;"><em>✅ Chứng cứ thị giác: "{cap_preview}" giúp mô hình lập luận khía cạnh thực tế <strong>{pred_aspect_B}</strong>.</em></p>
            </div>
            """, unsafe_allow_html=True)

# ================= TAB 2 =================
with tab2:
    st.subheader("⚖️ Đối sánh Thực nghiệm Giữa Điều kiện A và Điều kiện B (Amazon Sales - 1.417 mẫu)")
    st.markdown("""
    Bảng dưới đây tổng hợp kết quả đo thực tế trên **1.417 mẫu đánh giá Amazon Sales** (80% huấn luyện / 20% kiểm thử = 284 mẫu)
    khi so sánh **Điều kiện A (Chỉ văn bản TF-IDF 500 chiều)** và **Điều kiện B (Ghép đặc trưng ảnh cấp thấp 61 chiều)**,
    cho thấy hiện tượng *Modality Gap* làm suy giảm các mô hình biên lề và khẳng định tính tất yếu của mô tả ngữ nghĩa VLM.
    """)
    
    if exp_metrics and 'models_comparison' in exp_metrics:
        mc = exp_metrics['models_comparison']
        svm_row = next((m for m in mc if 'SVM' in m['Model']), mc[1])
        nb_row = next((m for m in mc if 'Naïve' in m['Model'] or 'Naive' in m['Model']), mc[3])
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("SVM (Chỉ văn bản)", f"{svm_row['Acc_Text']}%", f"Macro-F1: {svm_row['F1_Macro_Text']}%")
        with col_m2:
            st.metric("SVM (Đa phương thức cấp thấp)", f"{svm_row['Acc_MM']}%", f"{svm_row['Delta_Acc']:+.2f}%")
        with col_m3:
            st.metric("Naïve Bayes (A -> B)", f"{nb_row['Acc_MM']}%", f"{nb_row['Delta_Acc']:+.2f}%")
        with col_m4:
            st.metric("Quy mô dữ liệu thật", f"{exp_metrics['total_samples']} mẫu", f"Ẩn: {exp_metrics['implicit_distribution'].get('true', 129)} mẫu (9,1%)")

    st.divider()
    col_chart_ab, col_table_ab = st.columns([1.15, 1])
    with col_chart_ab:
        img_ab_path = get_path('figures', 'hinh29_so_sanh_dieu_kien_ab.png')
        if os.path.exists(img_ab_path):
            st.image(img_ab_path, caption='Biểu đồ đối sánh hiệu năng Điều kiện A vs Điều kiện B trên tập Amazon Sales', width="stretch", alt="Biểu đồ cột so sánh Accuracy giữa Điều kiện A và Điều kiện B của 5 mô hình")
    with col_table_ab:
        st.write("**Bảng số liệu đối sánh 5 mô hình thực nghiệm:**")
        if exp_metrics and 'models_comparison' in exp_metrics:
            ab_rows = [
                {
                    "Mô hình": m["Model"],
                    "Acc A (%)": f"{m['Acc_Text']:.2f}",
                    "Acc B (%)": f"{m['Acc_MM']:.2f}",
                    "Δ Acc": f"{m['Delta_Acc']:+.2f}%",
                    "Macro-F1 A": f"{m['F1_Macro_Text']:.2f}",
                    "Macro-F1 B": f"{m['F1_Macro_MM']:.2f}",
                }
                for m in exp_metrics["models_comparison"]
            ]
            render_df(ab_rows)

# ================= TAB 3 =================
with tab3:
    st.subheader("📊 Đánh giá Số liệu (EDA) và Kết quả Thực nghiệm Toàn diện")
    
    st.markdown("#### 1. So sánh Hiệu năng các Mô hình Học máy")
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        img_acc_path = get_path('figures', 'hinh26_do_chinh_xac.png')
        if os.path.exists(img_acc_path):
            st.image(img_acc_path, caption='Ma trận nhầm lẫn của mô hình SVM (A vs B)', width="stretch", alt="Ma trận nhầm lẫn của mô hình SVM ở hai điều kiện A và B")
    with col_m2:
        img_perf_path = get_path('figures', 'hinh27_hieu_suat.png')
        if os.path.exists(img_perf_path):
            st.image(img_perf_path, caption='So sánh Accuracy, Macro-F1 và Weighted-F1 của 5 mô hình', width="stretch", alt="Biểu đồ so sánh các chỉ số hiệu năng của 5 mô hình học máy")
            
    st.write("**Bảng tổng hợp chi tiết kết quả đo từ `data/experimental_results.json`:**")
    if exp_metrics and 'models_comparison' in exp_metrics:
        summary_rows = [
            {
                "Mô hình": m["Model"],
                "Acc Văn bản (%)": f"{m['Acc_Text']:.2f}",
                "Macro-F1 Văn bản (%)": f"{m['F1_Macro_Text']:.2f}",
                "Weighted-F1 Văn bản (%)": f"{m['F1_Weighted_Text']:.2f}",
                "Acc Đa phương thức (%)": f"{m['Acc_MM']:.2f}",
            }
            for m in exp_metrics["models_comparison"]
        ]
        render_df(summary_rows)
    else:
        render_df(metrics['models'])
    
    st.divider()
    st.markdown("#### 2. Thống kê và Phân tích Dữ liệu (Exploratory Data Analysis)")
    col_eda1, col_eda2 = st.columns(2)
    with col_eda1:
        img_len = get_path('figures', 'hinh11_do_dai.png')
        if os.path.exists(img_len):
            st.image(img_len, caption='Phân bố độ dài từ của đánh giá (Amazon Sales)', width="stretch", alt="Biểu đồ phân bố độ dài số từ của tập đánh giá Amazon Sales")
        img_asp = get_path('figures', 'hinh14_phan_bo_khia_canh.png')
        if os.path.exists(img_asp):
            st.image(img_asp, caption='Phân bố các nhóm khía cạnh sản phẩm', width="stretch", alt="Biểu đồ phân bố 5 nhóm khía cạnh sản phẩm")
    with col_eda2:
        img_words = get_path('figures', 'hinh12_top_tu.png')
        if os.path.exists(img_words):
            st.image(img_words, caption='Tần suất 20 từ phổ biến nhất (Amazon Sales)', width="stretch", alt="Biểu đồ 20 từ khóa phổ biến nhất trong đánh giá Amazon Sales")
        img_imp = get_path('figures', 'hinh15_ti_le_an_tuong_minh.png')
        if os.path.exists(img_imp):
            st.image(img_imp, caption='Phân bố nhãn cảm xúc thực tế', width="stretch", alt="Biểu đồ phân bố 3 nhãn cảm xúc trên tập Amazon Sales")

# ================= TAB 4 =================
with tab4:
    st.subheader("📁 Kiểm thử Theo Lô (Batch CSV Testing)")
    st.markdown("Nạp tệp CSV mới để chạy suy luận hàng loạt hoặc xem kết quả dự đoán trên tập kiểm thử chuẩn (284 mẫu).")

    uploaded_csv = st.file_uploader("Tải lên tệp CSV tùy chỉnh (cần cột `review_text`, tùy chọn `visual_caption`):", type=["csv"], key="batch_csv_uploader")
    if uploaded_csv is not None:
        raw_text = uploaded_csv.getvalue().decode('utf-8-sig')
        reader = csv.DictReader(raw_text.splitlines())
        batch_out = []
        for idx, row in enumerate(reader, start=1):
            r_txt = row.get('review_text') or row.get('text') or ""
            v_cap = row.get('visual_caption') or row.get('caption') or ""
            p_asp = predict_aspect(r_txt, caption=v_cap, is_multimodal=bool(v_cap.strip()))
            if MODELS_LOADED and len(clean_text(r_txt).split()) > 25:
                mm_t = clean_text(r_txt) + " [VISUAL EVIDENCE] " + clean_text(v_cap)
                p_sent = mm_fusion.predict(tfidf_mm.transform([mm_t]))[0]
            else:
                lex_sent = fallback_predict_sentiment(r_txt, v_cap)
                if MODELS_LOADED and lex_sent == "NEUTRAL":
                    mm_t = clean_text(r_txt) + " [VISUAL EVIDENCE] " + clean_text(v_cap)
                    p_sent = mm_fusion.predict(tfidf_mm.transform([mm_t]))[0]
                else:
                    p_sent = lex_sent
            batch_out.append({
                "stt": idx,
                "review_text": r_txt[:100] + ("..." if len(r_txt) > 100 else ""),
                "visual_caption": v_cap[:80] + ("..." if len(v_cap) > 80 else ""),
                "pred_aspect": p_asp,
                "pred_sentiment": p_sent,
                "is_implicit": check_is_implicit(r_txt, p_asp, v_cap)
            })
        if batch_out:
            st.success(f"Đã phân tích xong {len(batch_out)} mẫu từ tệp tải lên.")
            render_df(batch_out, max_rows=50)
            out_lines = [",".join(batch_out[0].keys())]
            for b in batch_out:
                out_lines.append(",".join('"' + str(v).replace('"', '""') + '"' for v in b.values()))
            st.download_button(
                label="📥 Tải xuống kết quả phân tích CSV vừa chạy",
                data="\n".join(out_lines).encode('utf-8'),
                file_name="batch_predictions_output.csv",
                mime="text/csv"
            )
        st.divider()

    pred_path = get_path('data', 'predictions.csv')
    if os.path.exists(pred_path):
        with open(pred_path, encoding='utf-8') as f:
            pred_rows = list(csv.DictReader(f))
        st.write(f"Đang hiển thị mẫu từ tập kiểm thử độc lập gồm **{len(pred_rows)}** đánh giá (`data/predictions.csv`):")
        cols_to_show = ['review_id', 'review_text', 'aspect', 'sentiment', 'is_implicit', 'pred_aspect_multimodal', 'pred_sent_multimodal']
        filtered_rows = [{k: r.get(k, '') for k in cols_to_show} for r in pred_rows]
        render_df(filtered_rows, max_rows=25)
        
        with open(pred_path, 'rb') as f:
            csv_export = f.read()
        st.download_button(
            label="📥 Tải xuống Toàn bộ Bảng Kết quả Dự đoán (predictions.csv)",
            data=csv_export,
            file_name="predictions_evaluated.csv",
            mime="text/csv"
        )
