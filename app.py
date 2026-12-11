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

# 브라우저 탭용 커스텀 SVG 아이콘
FAVICON_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#0F52BA"/><stop offset="100%" stop-color="#2B7DE9"/></linearGradient></defs><rect width="64" height="64" rx="16" fill="url(#g)"/><path d="M14 34 H22 L26 23 L32 43 L37 29 L40 34 H50" fill="none" stroke="#FFFFFF" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'

# 페이지 기본 설정
st.set_page_config(
    page_title="CHECK ON | 스마트 건강검진 분석",
    page_icon=FAVICON_SVG,
    layout="centered"
)

# 상단 네비게이션용 메인 로고 SVG (한 줄 처리)
NAV_LOGO_SVG = '<svg width="36" height="36" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="checkon_grad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#0B46A3"/><stop offset="100%" stop-color="#2B7DE9"/></linearGradient></defs><rect width="64" height="64" rx="16" fill="url(#checkon_grad)"/><path d="M18 33L27 42L46 21" stroke="white" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/><circle cx="48" cy="46" r="5" fill="#7CC4FA"/></svg>'

# 히어로 배너용 화이트 엠블럼 로고 SVG (한 줄 처리)
HERO_LOGO_SVG = '<svg width="52" height="52" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg"><rect width="64" height="64" rx="18" fill="rgba(255, 255, 255, 0.18)"/><rect x="2" y="2" width="60" height="60" rx="16" stroke="rgba(255, 255, 255, 0.35)" stroke-width="2"/><path d="M14 34H22L26.5 22L32.5 43L37.5 28L41 34H50" stroke="white" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'

# 최신 파란색 & 흰색 헬스케어 UI 스타일
st.markdown("""
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

html, body, [class*="css"] {
    font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, Roboto, sans-serif;
}

.stApp {
    background-color: #F0F5FA;
}

.top-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background-color: #FFFFFF;
    padding: 0.85rem 1.35rem;
    border-radius: 14px;
    border: 1px solid #E1EBF5;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(15, 82, 186, 0.04);
}
.brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
.nav-logo-text {
    font-size: 1.3rem;
    font-weight: 900;
    color: #0F52BA;
    letter-spacing: -0.5px;
    line-height: 1.1;
}
.nav-logo-text span {
    color: #2575FC;
}
.nav-logo-sub {
    font-size: 0.74rem;
    color: #627D98;
    font-weight: 600;
    margin-top: 2px;
}
.nav-badge {
    background-color: #EBF3FE;
    color: #1D63DC;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.32rem 0.8rem;
    border-radius: 20px;
}

.hero-
