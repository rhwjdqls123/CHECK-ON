import io
import re
import fitz  # PyMuPDF
import easyocr
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# 페이지 기본 설정
st.set_page_config(page_title="CHECK ON - 건강검진 분석", page_icon="💙", layout="centered")

# 커스텀 CSS (파란색 & 흰색 중심의 현대적인 의료 서비스 테마)
st.markdown("""
<style>
    /* 전체 배경색 */
    .stApp {
        background-color: #F4F8FB;
    }
    /* 상단 의료 서비스 헤더 배너 */
    .main-banner {
        background: linear-gradient(135deg, #0F52BA 0%, #2B7DE9 100%);
        padding: 2rem 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 18px rgba(15, 82, 186, 0.15);
    }
    .main-banner h1 {
        color: white !important;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.5px;
    }
    .main-banner p {
        color: #E6F0FA;
        font-size: 1.02rem;
        margin: 0;
        line-height: 1.5;
    }
    /* 섹션 제목 스타일 */
    .section-title {
        color: #0F52BA;
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    /* 카드 컨테이너 배경 흰색 지정 */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 14px;
        border: 1px solid #DCE7F3;
        padding: 0.5rem;
        box-shadow: 0 2px 10px rgba(15, 82, 186, 0.04);
    }
    /* 주요 버튼 파란색 강조 */
    div.stButton > button[kind="primary"] {
        background-color: #0F52BA;
        border-color: #0F52BA;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.65rem 1rem;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #0A3D8F;
        border-color: #0A3D8F;
    }
    /* 의학적 안내 배지 박스 */
    .disclaimer-box {
        background-color: #EAF3FC;
        border-left: 4px solid #0F52BA;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        color: #1E3A5F;
        font-size: 0.9rem;
        line-height: 1.5;
        margin-bottom: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# 1. 저장된 AI 모델과 스케일러 불러오기
@st.cache_resource
def load_ai_assets():
    model = tf.keras.models.load_model("checkon_model.keras")
    scaler = joblib.load("checkon_scaler.pkl")
    return model, scaler

# 2. EasyOCR 리더 불러오기
@st.cache_resource
def load_ocr_reader():
    return easyocr.Reader(["ko", "en"])

model, scaler = load_ai_assets()
reader = load_ocr_reader()

# 3. 업로드된 이미지 또는 PDF에서 텍스트 추출
def extract_text_from_file(uploaded_file):
    file_bytes = uploaded_file.read()
    extracted_texts = []

    if uploaded_file.type == "application/pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page_num in range(min(len(doc), 2)):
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

# 키워드 근처의 숫자를 찾는 공통 도우미 함수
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

# 4-1. AI 당뇨 예측 모델용 8개 항목 추출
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

# 4-2. 일반 건강검진 정상 범위 비교용 항목 추출
def parse_general_values(text):
    return {
        "수축기 혈압": find_number(text, [r"수축기[^\d]{0,15}(\d+(?:\.\d+)?)", r"최고\s*혈압[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "총콜레스테롤": find_number(text, [r"총\s*콜레스테롤[^\d]{0,15}(\d+(?:\.\d+)?)", r"콜레스테롤[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "중성지방": find_number(text, [r"중성\s*지방[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "AST (GOT)": find_number(text, [r"AST[^\d]{0,15}(\d+(?:\.\d+)?)", r"GOT[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "ALT (GPT)": find_number(text, [r"ALT[^\d]{0,15}(\d+(?:\.\d+)?)", r"GPT[^\d]{0,15}(\d+(?:\.\d+)?)"]),
        "혈색소": find_number(text, [r"혈색소[^\d]{0,15}(\d+(?:\.\d+)?)", r"헤모글로빈[^\d]{0,15}(\d+(?:\.\d+)?)"]),
    }

# 5. 건강검진 정상 범위 판정 함수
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

    rows = []
    caution_items = []
    normal_count = 0

    for name, val, unit, ref_range, is_normal_fn in check_list:
        if val is not None:
            if is_normal_fn(val):
                status = "🟢 정상"
                normal_count += 1
            else:
                status = "🟠 주의 필요"
                caution_items.append(f"{name} ({val} {unit})")

            rows.append({
                "검사항목": name,
                "내 수치": f"{val} {unit}",
                "정상 참고치": f"{ref_range} {unit}",
                "상태 판정": status
            })

    return pd.DataFrame(rows), normal_count, caution_items

# 세션 상태 초기화
if "ocr_values" not in st.session_state:
    st.session_state.ocr_values = {
        "임신횟수": None, "혈당": None, "혈압": None, "피부두께": None,
        "인슐린": None, "BMI": None, "가족력지수": None, "나이": None
    }
if "general_values" not in st.session_state:
    st.session_state.general_values = {}
if "last_uploaded_name" not in st.session_state:
    st.session_state.last_uploaded_name = None
if "raw_ocr_text" not in st.session_state:
    st.session_state.raw_ocr_text = ""

# --- 화면 UI 시작 ---
st.markdown("""
<div class="main-banner">
    <h1>💙 CHECK ON (체크온)</h1>
    <p>복잡한 건강검진 결과표를 한눈에 정리하고, AI 참고 분석 결과를 확인해 보세요.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer-box">
    ℹ️ <strong>의료 안내:</strong> 본 서비스의 AI 분석 결과는 학습용 데이터셋(Pima Indians Diabetes Dataset)에 기반한 <strong>교육용 참고 정보</strong>이며, 실제 당뇨 발병 확률이나 의학적 진단을 대신하지 않습니다.
</div>
""", unsafe_allow_html=True)

# [카드 1] 건강검진 결과표 OCR 업로드
with st.container(border=True):
    st.markdown('<div class="section-title">STEP 1. 건강검진 결과표 업로드 (OCR 자동 인식)</div>', unsafe_allow_html=True)
    st.caption("검진 결과표 사진(JPG, PNG)이나 PDF 파일을 올리면 검사 수치를 자동으로 읽어옵니다.")

    uploaded_file = st.file_uploader(
        "파일 선택하기",
        type=["png", "jpg", "jpeg", "pdf"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        if st.session_state.last_uploaded_name != uploaded_file.name:
            with st.spinner("건강검진 결과표에서 글자와 수치를 읽어오는 중입니다... (약 5~15초 소요)"):
                raw_text = extract_text_from_file(uploaded_file)
                st.session_state.raw_ocr_text = raw_text
                st.session_state.ocr_values = parse_model_values(raw_text)
                st.session_state.general_values = parse_general_values(raw_text)
                st.session_state.last_uploaded_name = uploaded_file.name

        found_model_items = [k for k, v in st.session_state.ocr_values.items() if v is not None]
        missing_model_items = [k for k, v in st.session_state.ocr_values.items() if v is None]

        if found_model_items:
            st.success(f"✅ 자동 인식된 AI 모델 항목 ({len(found_model_items)}개): {', '.join(found_model_items)}")
        if missing_model_items:
            st.warning(f"⚠️ 결과표에서 찾지 못한 항목 ({len(missing_model_items)}개): {', '.join(missing_model_items)} → 아래 STEP 2 칸에 직접 입력해 주세요.")

        with st.expander("🔍 OCR이 읽어온 전체 텍스트 확인하기"):
            st.text(st.session_state.raw_ocr_text if st.session_state.raw_ocr_text else "인식된 텍스트가 없습니다.")

st.write("")

# [카드 2] AI 분석용 수치 확인 및 수정 / 직접 입력
with st.container(border=True):
    st.markdown('<div class="section-title">STEP 2. AI 분석용 수치 확인 및 수정</div>', unsafe_allow_html=True)
    st.caption("자동 입력된 수치가 잘못 읽혔다면 직접 수정할 수 있습니다. (8개 항목이 모두 입력되어야 AI 참고 분석이 실행됩니다.)")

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

# [카드 3] 건강검진 결과 한눈에 보기 (정상 범위 비교)
with st.container(border=True):
    st.markdown('<div class="section-title">STEP 3. 건강검진 결과 한눈에 보기</div>', unsafe_allow_html=True)
    result_df, normal_count, caution_items = evaluate_health_items(
        glucose, blood_pressure, bmi, st.session_state.general_values
    )

    if not result_df.empty:
        m1, m2, m3 = st.columns(3)
        m1.metric("확인된 항목", f"{len(result_df)}개")
        m2.metric("🟢 정상 범위", f"{normal_count}개")
        m3.metric("🟠 주의 필요", f"{len(caution_items)}개")

        if caution_items:
            st.warning(f"🟠 **주의가 필요한 항목:** {', '.join(caution_items)}")
        else:
            st.success("🟢 확인된 모든 검사항목이 정상 참고치 범위 내에 있습니다.")

        st.dataframe(result_df, use_container_width=True, hide_index=True)
        st.caption("※ 위 표는 일반 건강검진 참고치를 기준으로 단순 비교한 결과이며, 정확한 의학적 판정은 검진기관 소견서를 확인하세요.")
    else:
        st.info("STEP 1에서 건강검진 결과표를 업로드하거나 STEP 2에 수치를 입력하면 정상 범위 비교표가 자동으로 나타납니다.")

st.write("")

# [카드 4] AI 당뇨 참고 분석 실행
with st.container(border=True):
    st.markdown('<div class="section-title">STEP 4. AI 당뇨 참고 분석</div>', unsafe_allow_html=True)
    st.caption("STEP 2에 입력된 8가지 항목을 바탕으로 학습된 딥러닝 모델의 참고 지수를 확인합니다.")

    if st.button("💙 AI 분석하기", type="primary", use_container_width=True):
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
            st.error(f"❌ 다음 항목이 비어 있어 AI 분석을 진행할 수 없습니다: **{', '.join(empty_fields)}**\n\nSTEP 2의 빈 칸에 숫자를 입력한 뒤 다시 눌러주세요.")
        else:
            columns = ["임신횟수", "혈당", "혈압", "피부두께", "인슐린", "BMI", "가족력지수", "나이"]
            input_df = pd.DataFrame([[
                pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, diabetes_pedigree, age
            ]], columns=columns)

            input_scaled = scaler.transform(input_df)
            probability = float(model.predict(input_scaled, verbose=0)[0][0])
            percent = probability * 100

            st.divider()
            st.subheader("📊 AI 참고 분석 결과")
            st.metric(label="학습 모델 기준 참고 지수", value=f"{percent:.1f}%")
            st.progress(min(max(probability, 0.0), 1.0))

            if probability >= 0.5:
                st.warning("입력된 수치는 학습 데이터 기준으로 **주의가 필요한 구간**에 가깝습니다. 정확한 건강 상태는 반드시 의료기관 전문의와 상담하세요.")
            else:
                st.success("입력된 수치는 학습 데이터 기준으로 **일반적인 구간**에 가깝습니다. 정기적인 건강검진으로 꾸준히 관리하세요.")

            st.caption("※ 본 결과는 딥러닝 학습용 데이터셋을 기반으로 산출된 교육용 참고 수치이며, 의학적 진단이 아닙니다.")
