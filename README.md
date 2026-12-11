# 💙 CHECK ON (체크온) - AI 건강검진 결과 분석 서비스

복잡한 건강검진 결과표(사진·PDF·카메라 촬영)에서 주요 검사 수치를 자동으로 추출해 정상 참고치와 비교하고, 딥러닝 모델을 통해 당뇨 참고 지수를 안내하는 웹 서비스입니다.

## 주요 기능
1. **건강검진 결과표 자동 인식 (OCR):** 이미지(JPG, PNG), PDF(최대 3페이지) 업로드 및 모바일 카메라 직접 촬영 지원 (`EasyOCR`, `PyMuPDF`)
2. **수치 확인 및 수정:** 인식된 8개 주요 항목(`임신횟수`, `공복혈당`, `이완기혈압`, `피부두께`, `인슐린`, `BMI`, `가족력지수`, `나이`) 자동 입력 및 사용자 직접 수정
3. **일반 건강검진 정상 범위 리포트:** 공복혈당, 수축기/이완기 혈압, BMI, 총콜레스테롤, 중성지방, 간수치(AST/ALT), 혈색소 정상 여부 자동 판정
4. **AI 당뇨 참고 분석 및 3단계 안전장치:**
   - 낮은 위험(`35% 미만`) / 애매한 경계 구간(`35%~65%`, **재검사 권장**) / 높은 위험(`65% 초과`) 안내
   - 의료 참고용 안내 문구 상시 표기 및 누락·비정상 0값 입력 차단

## 기술 스택
- **Frontend & Deploy:** Python, Streamlit, Streamlit Community Cloud
- **AI / ML:** TensorFlow / Keras, Scikit-learn (`StandardScaler`), Pandas, NumPy
- **OCR:** EasyOCR, PyMuPDF (`fitz`), Pillow

## 파일 구성
- `app.py`: Streamlit 웹 애플리케이션 및 UI·OCR·AI 추론 메인 코드
- `checkon_model.keras`: Pima Indians Diabetes Dataset으로 학습된 딥러닝 분류 모델
- `checkon_scaler.pkl`: 입력 데이터 정규화를 위한 학습된 StandardScaler 객체
- `requirements.txt`: 배포 서버 환경 구성을 위한 Python 패키지 목록
