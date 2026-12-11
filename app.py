import io
import re
import fitz
import easyocr
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

FAVICON_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#0F52BA"/><stop offset="100%" stop-color="#2B7DE9"/></linearGradient></defs><rect width="64" height="64" rx="16" fill="url(#g)"/><path d="M14 34 H22 L26 23 L32 43 L37 29 L40 34 H50" fill="none" stroke="#FFFFFF" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'

st.set_page_config(
    page_title="CHECK ON | 스마트 건강검진 분석",
    page_icon=FAVICON_SVG,
    layout="centered"
)

NAV_LOGO_SVG = '<svg width="36" height="36" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="checkon_grad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#0B46A3"/><stop offset="100%" stop-color="#2B7DE9"/></linearGradient></defs><rect width="64" height="64" rx="16" fill="url(#checkon_grad)"/><path d="M18 33L27 42L46 21" stroke="white" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/><circle cx="48" cy="46" r="5" fill="#7CC4FA"/></svg>'

HERO_LOGO_SVG = '<svg width="52" height="52" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg"><rect width="64" height="64" rx="18" fill="rgba(255, 255, 255, 0.18)"/><rect x="2" y="2" width="60" height="60" rx="16" stroke="rgba(255, 255, 255, 0.35)" stroke-width="2"/><path d="M14 34H22L26.5 22L32.5 43L37.5 28L41 34H50" stroke="white" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'

CSS_STYLE = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

html, body, [class*="css"] {
    font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, Roboto, sans-serif;
}

/* ================= 1. 기본 라이트 모드 스타일 ================= */
.stApp, [data-testid="stAppViewContainer"], header[data-testid="stHeader"] {
    background-color: #F0F5FA !important;
    color: #102A43 !important;
}
.stMarkdown p, .stMarkdown li, [data-testid="stText"] {
    color: #1E3A5F !important;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stCaption, small {
    color: #486581 !important;
}
label, label p, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {
    color: #102A43 !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"] p {
    color: #486581 !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #0F52BA !important;
    font-weight: 800 !important;
}
section[data-testid="stFileUploaderDropzone"], section[data-testid="stCameraInput"] {
    background-color: #F7FAFD !important;
    border: 1.5px dashed #7FB0EC !important;
    border-radius: 12px;
    padding: 1rem;
}
section[data-testid="stFileUploaderDropzone"] span,
section[data-testid="stFileUploaderDropzone"] small,
section[data-testid="stFileUploaderDropzone"] div {
    color: #334E68 !important;
}
section[data-testid="stFileUploaderDropzone"] button,
section[data-testid="stCameraInput"] button {
    background-color: #FFFFFF !important;
    color: #0F52BA !important;
    border: 1px solid #B8D4F8 !important;
    font-weight: 700 !important;
}
div[data-baseweb="input"] {
    background-color: #F8FBFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}
div[data-baseweb="input"] input {
    color: #102A43 !important;
    -webkit-text-fill-color: #102A43 !important;
    background-color: transparent !important;
}
div[data-baseweb="input"] input::placeholder {
    color: #829AB1 !important;
    -webkit-text-fill-color: #829AB1 !important;
}
div[data-baseweb="input"] button {
    background-color: #EBF3FE !important;
    color: #0F52BA !important;
}

.top-nav { display: flex; justify-content: space-between; align-items: center; background-color: #FFFFFF !important; padding: 0.85rem 1.2rem; border-radius: 14px; border: 1px solid #E1EBF5 !important; margin-bottom: 1rem; box-shadow: 0 2px 8px rgba(15, 82, 186, 0.04); }
.brand-wrap { display: flex; align-items: center; gap: 0.65rem; }
.nav-logo-text { font-size: 1.25rem; font-weight: 900; color: #0F52BA !important; letter-spacing: -0.5px; line-height: 1.1; }
.nav-logo-text span { color: #2575FC !important; }
.nav-logo-sub { font-size: 0.74rem; color: #627D98 !important; font-weight: 600; margin-top: 2px; }
.nav-badge { background-color: #EBF3FE !important; color: #1D63DC !important; font-size: 0.75rem; font-weight: 700; padding: 0.3rem 0.7rem; border-radius: 20px; white-space: nowrap; }

.hero-banner { background: linear-gradient(125deg, #0B46A3 0%, #1E6CEB 60%, #4A90E2 100%) !important; padding: 1.7rem 1.6rem; border-radius: 18px; color: #FFFFFF !important; margin-bottom: 1.1rem; box-shadow: 0 10px 25px rgba(15, 82, 186, 0.18); }
.hero-top { display: flex; align-items: center; gap: 0.9rem; margin-bottom: 0.8rem; }
.hero-tag { display: inline-block; background: rgba(255, 255, 255, 0.18) !important; color: #FFFFFF !important; padding: 0.22rem 0.65rem; border-radius: 6px; font-size: 0.76rem; font-weight: 600; margin-bottom: 0.35rem; }
.hero-banner h1 { color: #FFFFFF !important; font-size: 1.45rem; font-weight: 800; margin: 0; letter-spacing: -0.6px; line-height: 1.3; }
.hero-banner p { color: #FFFFFF !important; font-size: 0.92rem; margin: 0; line-height: 1.55; opacity: 0.95; }

.stepper-wrap { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.4rem; margin-bottom: 1.1rem; }
.step-pill { background-color: #FFFFFF !important; border: 1px solid #DCE7F3 !important; border-radius: 10px; padding: 0.5rem 0.25rem; text-align: center; font-size: 0.75rem; font-weight: 700; color: #1E3A5F !important; }
.step-pill span { display: block; font-size: 0.68rem; color: #1D63DC !important; margin-bottom: 0.1rem; }

.disclaimer-box { background-color: #FFFFFF !important; border: 1px solid #D6E4F5 !important; border-left: 4px solid #1D63DC !important; padding: 0.85rem 1rem; border-radius: 10px; color: #334E68 !important; font-size: 0.84rem; line-height: 1.5; margin-bottom: 1.2rem; }

div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stVerticalBlock"] > div[style*="border"] {
    background-color: #FFFFFF !important;
    border-radius: 16px !important;
    border: 1px solid #DCE7F3 !important;
    padding: 0.8rem !important;
    box-shadow: 0 4px 14px rgba(15, 82, 186, 0.04);
}
.card-header { display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.25rem; }
.step-badge { background-color: #0F52BA !important; color: #FFFFFF !important; font-size: 0.74rem; font-weight: 800; padding: 0.22rem 0.6rem; border-radius: 6px; white-space: nowrap; flex-shrink: 0; }
.card-title { color: #102A43 !important; font-size: 1.1rem; font-weight: 800; letter-spacing: -0.3px; line-height: 1.3; }

.metric-row-card { display: flex; justify-content: space-between; align-items: center; background-color: #F8FBFF !important; border: 1px solid #E3EDF8 !important; border-radius: 12px; padding: 0.85rem 1rem; margin-bottom: 0.55rem; }
.metric-name { font-weight: 700; color: #102A43 !important; font-size: 0.94rem; }
.metric-ref { font-size: 0.78rem; color: #627D98 !important; margin-top: 0.15rem; }
.metric-right { display: flex; align-items: center; gap: 0.6rem; }
.metric-val { font-weight: 800; font-size: 1rem; color: #0F52BA !important; }
.badge-normal { background-color: #E0F2FE !important; color: #0369A1 !important; font-weight: 700; font-size: 0.78rem; padding: 0.26rem 0.6rem; border-radius: 20px; white-space: nowrap; }
.badge-caution { background-color: #FEF3C7 !important; color: #B45309 !important; font-weight: 700; font-size: 0.78rem; padding: 0.26rem 0.6rem; border-radius: 20px; white-space: nowrap; }

[data-testid="stMetricLabel"] p { color: #486581 !important; }
[data-testid="stMetricValue"] div { color: #0F52BA !important; }

div.stButton > button[kind="primary"] { background: linear-gradient(90deg, #0F52BA 0%, #2575FC 100%) !important; color: #FFFFFF !important; border: none !important; border-radius: 12px; font-weight: 700; font-size: 1.05rem; padding: 0.75rem 1rem; box-shadow: 0 4px 12px rgba(15, 82, 186, 0.22); }
div.stButton > button[kind="primary"] p { color: #FFFFFF !important; }

.ai-result-card { background: linear-gradient(180deg, #F4F9FF 0%, #FFFFFF 100%) !important; border: 1.5px solid #B8D4F8 !important; border-radius: 14px; padding: 1.2rem 1.3rem; margin-top: 0.8rem; }
.ai-score-label { font-size: 0.86rem; font-weight: 700; color: #486581 !important; }
.ai-score-value { font-size: 2.1rem; font-weight: 800; color: #0F52BA !important; margin: 0.2rem 0 0.5rem 0; }
.footer-text { text-align: center; color: #829AB1 !important; font-size: 0.78rem; margin-top: 2rem; padding-bottom: 1rem; }

/* ================= 2. 다크 모드 전체 레이아웃 & 흰색 글자 통일 ================= */
@media (prefers-color-scheme: dark) {
    .stApp, [data-testid="stAppViewContainer"], header[data-testid="stHeader"] {
        background-color: #0B1120 !important;
        color: #FFFFFF !important;
    }

    /* 모든 일반 글자, 설명, 라벨을 선명한 흰색으로 고정 */
    .stMarkdown p, .stMarkdown li, .stMarkdown strong, [data-testid="stText"],
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stCaption, small,
    label, label p, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {
        color: #FFFFFF !important;
    }

    /* 모든 단계별 카드 레이아웃(STEP 01 ~ 04) 어두운 네이비 배경 적용 */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stVerticalBlock"] > div[style*="border"] {
        background-color: #131C31 !important;
        border: 1px solid #263554 !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35) !important;
    }

    /* 상단 네비게이션 & 진행 바 & 안내 박스 */
    .top-nav {
        background-color: #131C31 !important;
        border: 1px solid #263554 !important;
    }
    .nav-logo-text, .nav-logo-text span, .nav-logo-sub {
        color: #FFFFFF !important;
    }
    .nav-badge {
        background-color: #1E3A8A !important;
        color: #FFFFFF !important;
    }
    .step-pill {
        background-color: #131C31 !important;
        border: 1px solid #263554 !important;
        color: #FFFFFF !important;
    }
    .step-pill span {
        color: #60A5FA !important;
    }
    .disclaimer-box {
        background-color: #131C31 !important;
        border: 1px solid #263554 !important;
        border-left: 4px solid #3B82F6 !important;
        color: #FFFFFF !important;
    }
    .disclaimer-box strong {
        color: #FFFFFF !important;
    }
    .card-title {
        color: #FFFFFF !important;
    }

    /* 탭(파일 업로드 / 카메라) */
    button[data-baseweb="tab"] p {
        color: #CBD5E1 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #FFFFFF !important;
    }

    /* 파일 업로드 & 카메라 촬영 영역 */
    section[data-testid="stFileUploaderDropzone"], section[data-testid="stCameraInput"] {
        background-color: #0F172A !important;
        border: 1.5px dashed #3B82F6 !important;
    }
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] div,
    section[data-testid="stCameraInput"] div,
    section[data-testid="stCameraInput"] span {
        color: #FFFFFF !important;
    }
    section[data-testid="stFileUploaderDropzone"] button,
    section[data-testid="stCameraInput"] button {
        background-color: #1E293B !important;
        color: #FFFFFF !important;
        border: 1px solid #475569 !important;
    }

    /* 숫자 입력 박스 및 +/- 버튼 */
    div[data-baseweb="input"] {
        background-color: #0F172A !important;
        border: 1px solid #334155 !important;
    }
    div[data-baseweb="input"] input {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    div[data-baseweb="input"] input::placeholder {
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
    }
    div[data-baseweb="input"] button {
        background-color: #1E293B !important;
        color: #FFFFFF !important;
    }
    div[data-baseweb="input"] button svg {
        fill: #FFFFFF !important;
    }

    /* Streamlit 알림 박스(st.info, st.warning, st.success, st.error) & Expander */
    div[data-testid="stAlert"] {
        background-color: #17223B !important;
        border: 1px solid #2E426B !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stAlert"] p, div[data-testid="stAlert"] div {
        color: #FFFFFF !important;
    }
    details, [data-testid="stExpander"] {
        background-color: #0F172A !important;
        border: 1px solid #263554 !important;
        border-radius: 10px !important;
    }
    details summary, details summary p, [data-testid="stExpander"] p {
        color: #FFFFFF !important;
    }

    /* 검진 결과 개별 항목 카드 & 요약 메트릭 */
    .metric-row-card {
        background-color: #0F172A !important;
        border: 1px solid #263554 !important;
    }
    .metric-name, .metric-ref, .metric-val {
        color: #FFFFFF !important;
    }
    .badge-normal {
        background-color: #0284C7 !important;
        color: #FFFFFF !important;
    }
    .badge-caution {
        background-color: #D97706 !important;
        color: #FFFFFF !important;
    }
    [data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] div {
        color: #FFFFFF !important;
    }

    /* AI 분석 결과 카드 & 푸터 */
    .ai-result-card {
        background: linear-gradient(180deg, #172542 0%, #131C31 100%) !important;
        border: 1.5px solid #3B82F6 !important;
    }
    .ai-score-label, .ai-score-value, .footer-text {
        color: #FFFFFF !important;
    }
}
</style>
"""
st.markdown(CSS_STYLE, unsafe_allow_html=True)

@st.cache_resource
def load_ai_assets():
    model = tf.keras.models.load_model("checkon_model.keras")
    scaler = joblib.load("checkon_scaler.pkl")
    return model, scaler

@st.cache_resource
def load_ocr_reader():
    return easyocr.Reader(["ko", "en"])

model, scaler = load_ai_assets()
reader = load_ocr_reader()

def extract_text_from_source(source_file):
    file_bytes = source_file.getvalue()
    extracted_texts = []

    if source_file.type == "application/pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page_num in range(min(len(doc), 3)):
            page = doc[page_num]
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            results = reader.readtext(np.array(img), detail=0)
            extracted_texts.extend(results)
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        results = reader.readtext(np.array(img), detail=0)
        extracted_texts.extend(results)

    return " ".join(extracted_texts)

def find_number(text, patterns, is_int=False):
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                val = float(match.group(1))
                return int(val) if is_int else val
            except ValueError:
                continue
    return None

def parse_model_values(text):
    return {
        "임신횟수": find_number(text, [r"임신\s*횟수[^\d]{0,10}(\d+)", r"임신[^\d]{0,10}(\d+)"], is_int=True),
        "혈당": find_number(text, [r"공복\s*혈당[^\d]{0,15}(\d+(?:\.\d+)?)", r"혈당[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "혈압": find_number(text, [
            r"이완기[^\d]{0,15}(\d+(?:\.\d+)?)",
            r"최저\s*혈압[^\d]{0,15}(\d+(?:\.\d+)?)",
            r"혈압[^\d]{0,15}\d+\s*/\s*(\d+)",
            r"혈압[^\d]{0,15}(\d+(?:\.\d+)?)"
        ]),
        "피부두께": find_number(text, [r"피부\s*두께[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "인슐린": find_number(text, [r"인슐린[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "BMI": find_number(text, [r"체질량\s*지수[^\d]{0,15}(\d+(?:\.\d+)?)", r"BMI[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "가족력지수": find_number(text, [r"가족력\s*지수[^\d]{0,15}(\d+(?:\.\d+)?)", r"가족력[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "나이": find_number(text, [r"나이[^\d]{0,10}(\d+)", r"연령[^\d]{0,10}(\d+)", r"만\s*(\d+)\s*세"], is_int=True),
    }

def parse_general_values(text):
    return {
        "수축기 혈압": find_number(text, [r"수축기[^\d]{0,15}(\d+(?:\.\d+)?)", r"최고\s*혈압[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "총콜레스테롤": find_number(text, [r"총\s*콜레스테롤[^\d]{0,15}(\d+(?:\.\d+)?)", r"콜레스테롤[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "중성지방": find_number(text, [r"중성\s*지방[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "AST (GOT)": find_number(text, [r"AST[^\d]{0,15}(\d+(?:\.\d+)?)", r"GOT[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "ALT (GPT)": find_number(text, [r"ALT[^\d]{0,15}(\d+(?:\.\d+)?)", r"GPT[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "혈색소": find_number(text, [r"혈색소[^\d]{0,15}(\d+(?:\.\d+)?)", r"헤모글로빈[^\d]{0,15}(\d+(?:\.\d+)?)"]),
    }

def evaluate_health_items(glucose, blood_pressure, bmi, general_vals):
    check_list = [
        ("공복혈당", glucose, "mg/dL", "100 미만", lambda v: v < 100),
        ("수축기 혈압", general_vals.get("수축기 혈압"), "mmHg", "120 미만", lambda v: v < 120),
        ("이완기 혈압", blood_pressure, "mmHg", "80 미만", lambda v: v < 80),
        ("BMI (체질량지수)", bmi, "kg/m²", "18.5 ~ 24.9", lambda v: 18.5 <= v <= 24.9),
        ("총콜레스테롤", general_vals.get("총콜레스테롤"), "mg/dL", "200 미만", lambda v: v < 200),
        ("중성지방", general_vals.get("중성지방"), "mg/dL", "150 미만", lambda v: v < 150),
        ("AST (GOT)", general_vals.get("AST (GOT)"), "U/L", "40 이하", lambda v: v <= 40),
        ("ALT (GPT)", general_vals.get("ALT (GPT)"), "U/L", "40 이하", lambda v: v <= 40),
        ("혈색소", general_vals.get("혈색소"), "g/dL", "12.0 ~ 16.5", lambda v: 12.0 <= v <= 16.5),
    ]

    items_data = []
    caution_items = []
    normal_count = 0

    for name, val, unit, ref_range, is_normal_fn in check_list:
        if val is not None:
            is_normal = is_normal_fn(val)
            if is_normal:
                normal_count += 1
            else:
                caution_items.append(f"{name} ({val} {unit})")

            items_data.append({
                "name": name,
                "value_str": f"{val} {unit}",
                "ref_str": f"{ref_range} {unit}",
                "is_normal": is_normal
            })

    return items_data, normal_count, caution_items

if "ocr_values" not in st.session_state:
    st.session_state.ocr_values = {
        "임신횟수": None, "혈당": None, "혈압": None, "피부두께": None,
        "인슐린": None, "BMI": None, "가족력지수": None, "나이": None
    }
if "general_values" not in st.session_state:
    st.session_state.general_values = {}
if "last_processed_key" not in st.session_state:
    st.session_state.last_processed_key = None
if "raw_ocr_text" not in st.session_state:
    st.session_state.raw_ocr_text = ""

HEADER_HTML = f"""
<div class="top-nav">
<div class="brand-wrap">
{NAV_LOGO_SVG}
<div>
<div class="nav-logo-text">CHECK <span>ON</span></div>
<div class="nav-logo-sub">체크온 건강검진 리포트</div>
</div>
</div>
<div class="nav-badge">AI Health Analyzer</div>
</div>
<div class="hero-banner">
<div class="hero-top">
{HERO_LOGO_SVG}
<div>
<div class="hero-tag">스마트 건강검진 분석 서비스</div>
<h1>내 건강검진 결과, 한눈에 쉽게 확인하세요</h1>
</div>
</div>
<p>검진 결과표를 업로드하거나 촬영하면 주요 수치를 자동으로 정리하고, 정상 범위 비교와 AI 참고 분석 결과를 제공합니다.</p>
</div>
<div class="stepper-wrap">
<div class="step-pill"><span>STEP 01</span>결과표 입력</div>
<div class="step-pill"><span>STEP 02</span>수치 확인·수정</div>
<div class="step-pill"><span>STEP 03</span>정상 범위 비교</div>
<div class="step-pill"><span>STEP 04</span>AI 참고 분석</div>
</div>
<div class="disclaimer-box">
ℹ️ <strong>의료 안내:</strong> 본 서비스의 AI 분석 결과는 학습용 데이터셋(Pima Indians Diabetes Dataset)에 기반한 <strong>교육용 참고 정보</strong>이며, 실제 당뇨 발병 확률이나 의학적 진단을 대신하지 않습니다.
</div>
"""
st.markdown(HEADER_HTML, unsafe_allow_html=True)

with st.container(border=True):
    st.markdown('<div class="card-header"><span class="step-badge">STEP 01</span><span class="card-title">건강검진 결과표 입력 (파일 업로드 · 카메라)</span></div>', unsafe_allow_html=True)
    st.caption("사진(JPG, PNG)이나 PDF 문서를 올리거나, 카메라로 종이 결과표를 촬영하면 수치를 자동으로 추출합니다.")

    tab_file, tab_cam = st.tabs(["📁 파일 업로드 (사진 · PDF)", "📷 카메라로 직접 촬영"])

    with tab_file:
        uploaded_file = st.file_uploader(
            "검진 결과표 이미지(JPG, PNG) 또는 PDF 파일을 선택하세요 (최대 3페이지 인식)",
            type=["png", "jpg", "jpeg", "pdf"]
        )

    with tab_cam:
        camera_photo = st.camera_input("종이 건강검진 결과표가 선명하게 보이도록 촬영해 주세요")

    active_source = None
    source_key = None

    if uploaded_file is not None:
        active_source = uploaded_file
        source_key = f"file_{uploaded_file.name}_{uploaded_file.size}"
    elif camera_photo is not None:
        active_source = camera_photo
        source_key = f"cam_{camera_photo.size}"

    if active_source is not None:
        if st.session_state.last_processed_key != source_key:
            with st.spinner("건강검진 결과표에서 글자와 수치를 읽어오는 중입니다... (약 5~15초 소요)"):
                raw_text = extract_text_from_source(active_source)
                st.session_state.raw_ocr_text = raw_text
                st.session_state.ocr_values = parse_model_values(raw_text)
                st.session_state.general_values = parse_general_values(raw_text)
                st.session_state.last_processed_key = source_key

        found_model_items = [k for k, v in st.session_state.ocr_values.items() if v is not None]
        missing_model_items = [k for k, v in st.session_state.ocr_values.items() if v is None]

        if found_model_items:
            st.success(f"✅ 자동 인식된 AI 모델 항목 ({len(found_model_items)}개): {', '.join(found_model_items)}")
        if missing_model_items:
            st.warning(f"⚠️ 결과표에서 찾지 못한 항목 ({len(missing_model_items)}개): {', '.join(missing_model_items)} → 아래 STEP 02 칸에 직접 입력해 주세요.")

        with st.expander("🔍 OCR이 읽어온 전체 텍스트 확인하기"):
            st.text(st.session_state.raw_ocr_text if st.session_state.raw_ocr_text else "인식된 텍스트가 없습니다.")

st.write("")

with st.container(border=True):
    st.markdown('<div class="card-header"><span class="step-badge">STEP 02</span><span class="card-title">AI 분석용 수치 확인 및 수정</span></div>', unsafe_allow_html=True)
    st.caption("자동 입력된 값이 잘못 인식되었다면 직접 수정할 수 있습니다. (8개 항목이 모두 입력되어야 AI 참고 분석이 실행됩니다.)")

    vals = st.session_state.ocr_values
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("임신 횟수 (회)", min_value=0, max_value=30, value=vals["임신횟수"], step=1, placeholder="예: 0")
        glucose = st.number_input("공복 혈당 (mg/dL)", min_value=0.0, max_value=500.0, value=vals["혈당"], step=1.0, placeholder="예: 100.0")
        blood_pressure = st.number_input("이완기 혈압 (mmHg)", min_value=0.0, max_value=300.0, value=vals["혈압"], step=1.0, placeholder="예: 70.0")
        skin_thickness = st.number_input("피부두께 (mm)", min_value=0.0, max_value=150.0, value=vals["피부두께"], step=1.0, placeholder="예: 20.0")

    with col2:
        insulin = st.number_input("인슐린 (mu U/ml)", min_value=0.0, max_value=1000.0, value=vals["인슐린"], step=1.0, placeholder="예: 80.0")
        bmi = st.number_input("BMI (체질량지수)", min_value=0.0, max_value=100.0, value=vals["BMI"], step=0.1, placeholder="예: 23.5")
        diabetes_pedigree = st.number_input("가족력 지수", min_value=0.0, max_value=5.0, value=vals["가족력지수"], step=0.01, placeholder="예: 0.35")
        age = st.number_input("나이 (세)", min_value=1, max_value=120, value=vals["나이"], step=1, placeholder="예: 35")

st.write("")

with st.container(border=True):
    st.markdown('<div class="card-header"><span class="step-badge">STEP 03</span><span class="card-title">건강검진 결과 한눈에 보기</span></div>', unsafe_allow_html=True)

    items_data, normal_count, caution_items = evaluate_health_items(
        glucose, blood_pressure, bmi, st.session_state.general_values
    )

    if items_data:
        m1, m2, m3 = st.columns(3)
        m1.metric("확인된 항목", f"{len(items_data)}개")
        m2.metric("정상 범위", f"{normal_count}개")
        m3.metric("주의 필요", f"{len(caution_items)}개")

        if caution_items:
            st.warning(f"🟠 **주의가 필요한 항목:** {', '.join(caution_items)}")
        else:
            st.success("🟢 확인된 모든 검사항목이 정상 참고치 범위 내에 있습니다.")

        for item in items_data:
            badge_html = '<span class="badge-normal">정상</span>' if item["is_normal"] else '<span class="badge-caution">주의 필요</span>'
            row_html = f'<div class="metric-row-card"><div><div class="metric-name">{item["name"]}</div><div class="metric-ref">정상 참고치: {item["ref_str"]}</div></div><div class="metric-right"><div class="metric-val">{item["value_str"]}</div>{badge_html}</div></div>'
            st.markdown(row_html, unsafe_allow_html=True)

        st.caption("※ 위 결과는 일반 건강검진 참고치를 기준으로 단순 비교한 내용이며, 정확한 의학적 판정은 검진기관 소견서를 확인하세요.")
    else:
        st.info("STEP 01에서 건강검진 결과표를 올리거나 STEP 02에 수치를 입력하면 항목별 정상 범위 리포트가 자동으로 나타납니다.")

st.write("")

with st.container(border=True):
    st.markdown('<div class="card-header"><span class="step-badge">STEP 04</span><span class="card-title">AI 당뇨 참고 분석</span></div>', unsafe_allow_html=True)
    st.caption("STEP 02에 입력된 8가지 항목을 바탕으로 학습된 딥러닝 모델의 참고 지수를 확인합니다.")

    if st.button("AI 분석 결과 확인하기", type="primary", use_container_width=True):
        inputs = {
            "임신횟수": pregnancies,
            "혈당": glucose,
            "혈압": blood_pressure,
            "피부두께": skin_thickness,
            "인슐린": insulin,
            "BMI": bmi,
            "가족력지수": diabetes_pedigree,
            "나이": age,
        }

        empty_fields = [name for name, value in inputs.items() if value is None]

        if empty_fields:
            st.error(f"❌ 다음 항목이 비어 있어 AI 분석을 진행할 수 없습니다: **{', '.join(empty_fields)}**\n\nSTEP 02의 빈 칸에 숫자를 입력한 뒤 다시 눌러주세요.")
        else:
            columns = ["임신횟수", "혈당", "혈압", "피부두께", "인슐린", "BMI", "가족력지수", "나이"]
            input_df = pd.DataFrame([[
                pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, diabetes_pedigree, age
            ]], columns=columns)

            input_scaled = scaler.transform(input_df)
            probability = float(model.predict(input_scaled, verbose=0)[0][0])
            percent = probability * 100

            result_html = f'<div class="ai-result-card"><div class="ai-score-label">📊 딥러닝 학습 모델 기준 참고 지수</div><div class="ai-score-value">{percent:.1f}%</div></div>'
            st.markdown(result_html, unsafe_allow_html=True)
            st.progress(min(max(probability, 0.0), 1.0))

            if probability >= 0.5:
                st.warning("입력된 수치는 학습 데이터 기준으로 **주의가 필요한 구간**에 가깝습니다. 정확한 건강 상태는 반드시 의료기관 전문의와 상담하세요.")
            else:
                st.success("입력된 수치는 학습 데이터 기준으로 **일반적인 구간**에 가깝습니다. 정기적인 건강검진으로 꾸준히 관리하세요.")

            st.caption("※ 본 결과는 딥러닝 학습용 데이터셋을 기반으로 산출된 교육용 참고 수치이며, 의학적 진단이 아닙니다.")

FOOTER_HTML = '<div class="footer-text">CHECK ON (체크온) · 스마트 건강검진 결과 분석 서비스<br>본 서비스는 교육 및 건강 정보 확인 목적의 참고용 도구입니다.</div>'
st.markdown(FOOTER_HTML, unsafe_allow_html=True)
