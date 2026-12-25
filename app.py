"""Forest Fire Risk AI V8 — Dashboard UI V3 dengan model klasifikasi V7.

Mempertahankan desain dashboard, API Open-Meteo, dan indeks kerawanan
heuristik dari aplikasi sebelumnya. Indeks bukan prakiraan kebakaran resmi.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from zoneinfo import ZoneInfo
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from fitur_perbarui_lokasi_gps import render_perbarui_lokasi_gps
from fitur_pilih_lokasi import render_pemilih_lokasi
from PIL import Image, ImageOps, UnidentifiedImageError
from photo_context import parse_photo_metadata, exif_local_datetime, sanitized_jpeg
from weather_history import fetch_weather_for_photo
from smart_camera import (
    capture_package, read_capture_package, verify_photo_manifest, parse_utc,
    STAMPED_FILE, ALLOWED_ZONES,
)
import report_database as report_db
from petugas_dashboard import account_page, staff_page


# 1 — Konfigurasi proyek: path relatif terhadap app.py
ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models_V7" / "mobilenetv3_v7_finetuned_best.keras"
CLASS_FILE = ROOT / "models_V7" / "class_names.json"
BANNER_FILE = ROOT / "assets" / "forest_banner.png"
DEFAULT_LAT = -7.3009469   # Koordinat DEMO, bukan lokasi resmi kampus
DEFAULT_LON = 112.6719028
MAX_IMAGE_MB = 10

st.set_page_config(
    page_title="Forest Fire Risk AI | Dashboard",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)


# 2 — Perhitungan yang dipertahankan dari app.py lama

def clamp(x: float) -> float:
    return float(max(0.0, min(100.0, x)))


@st.cache_resource(show_spinner="Memuat model MobileNetV3...")
def load_ai_model():
    import tensorflow as tf

    if not MODEL_FILE.is_file() or not CLASS_FILE.is_file():
        raise FileNotFoundError(
            "Model tidak ditemukan. Pastikan file .keras dan "
            "class_names.json berada dalam folder models_V7."
        )
    labels = json.loads(CLASS_FILE.read_text(encoding="utf-8-sig"))
    # Urutan output model V7 bersifat tetap; kelas tidak boleh diurut ulang.
    expected_labels = ["banyak", "minim", "sedang"]
    if labels != expected_labels:
        raise ValueError(
            "Urutan label model V7 tidak cocok. "
            'Isi class_names.json harus: ["banyak", "minim", "sedang"].'
        )

    network = tf.keras.models.load_model(str(MODEL_FILE), compile=False)
    if int(network.output_shape[-1]) != 3:
        raise ValueError("Output model V7 tidak terdiri dari tiga kelas.")
    if tuple(network.input_shape[1:]) != (224, 224, 3):
        raise ValueError(
            f"Ukuran input model V7 tidak sesuai: {network.input_shape}"
        )
    return network, labels


@st.cache_data(max_entries=32, show_spinner=False)
def classify_bytes(content: bytes):
    """Prediksi dengan preprocessing SAMA PERSIS seperti cek_prediksi_v7.py (uji A)."""
    import tensorflow as tf

    with Image.open(io.BytesIO(content)) as source:
        # Koreksi orientasi EXIF sebelum resize, seperti pada program pemeriksaan.
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        image_array = np.array(rgb, dtype=np.uint8)

    # Penting: tf.image.resize BILINEAR ≠ PIL.Image.resize BILINEAR.
    # Pipeline validasi/pemeriksaan V7 menggunakan TensorFlow, bukan PIL.
    resized = tf.image.resize(image_array, [224, 224], method="bilinear")
    model_input = tf.expand_dims(tf.cast(resized, tf.float32), axis=0).numpy()

    # MobileNetV3Small V7 memakai include_preprocessing=True.
    # Biarkan piksel dalam rentang 0–255; jangan dibagi 255.
    network, labels = load_ai_model()
    raw = np.asarray(network.predict(model_input, verbose=0)[0])
    if (
        not np.all(np.isfinite(raw))
        or np.min(raw) < 0
        or not np.isclose(np.sum(raw), 1.0, atol=1e-3)
    ):
        raise ValueError("Output probabilitas model V7 tidak valid.")
    probs = {label: float(raw[idx]) for idx, label in enumerate(labels)}
    return max(probs, key=probs.get), probs


@st.cache_data(ttl=600, show_spinner=False)
def get_weather(latitude: float, longitude: float):
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
            "hourly": "precipitation",
            "past_days": 1,
            "forecast_days": 1,
            "timezone": "auto",
        },
        timeout=25,
    )
    response.raise_for_status()
    result = response.json()
    weather = result.get("current") or {}
    for key in ("time", "temperature_2m", "relative_humidity_2m", "wind_speed_10m"):
        if weather.get(key) is None:
            raise ValueError(f"Data cuaca tidak lengkap: {key} tidak tersedia.")

    hourly = result.get("hourly") or {}
    times = hourly.get("time") or []
    rainfall = hourly.get("precipitation") or []
    if len(times) != len(rainfall) or len(times) == 0:
        raise ValueError("Data hujan per jam dari API tidak tersedia.")

    current_time = datetime.fromisoformat(weather["time"])
    previous = current_time - timedelta(hours=24)
    values = [
        max(0.0, float(mm))
        for timestamp, mm in zip(times, rainfall)
        if mm is not None and previous < datetime.fromisoformat(timestamp) <= current_time
    ]
    if len(values) < 24:
        raise ValueError("Data hujan 24 jam belum lengkap.")
    return weather, float(sum(values))


@st.cache_data(ttl=600, max_entries=150, show_spinner=False)
def get_weather_at_photo(latitude: float, longitude: float, photo_time: datetime, tz_name: str):
    return fetch_weather_for_photo(latitude, longitude, photo_time, photo_timezone=tz_name)


def apply_exif_location(lat_exif: float, lon_exif: float):
    # Streamlit callbacks run before widgets are created on the following rerun.
    st.session_state['a_lat'] = lat_exif
    st.session_state['a_lon'] = lon_exif
    st.session_state['a_lat_field'] = lat_exif
    st.session_state['a_lon_field'] = lon_exif
    st.session_state['forest_fire_location_source'] = 'GPS EXIF foto (dikonfirmasi pengguna)'


def calculate_index(probabilities: dict, weather: dict, rain24: float):
    """Persis formula heuristik prototipe sebelumnya."""
    s = sum(probabilities[k] * value for k, value in {
        "minim": 15, "sedang": 55, "banyak": 90
    }.items())
    t = clamp((float(weather["temperature_2m"]) - 24) / 16 * 100)
    h = clamp((90 - float(weather["relative_humidity_2m"])) / 65 * 100)
    w = clamp(float(weather["wind_speed_10m"]) / 35 * 100)
    p = clamp(100 - float(rain24) / 15 * 100)
    contributions = [
        ("Serasah (S)", s, 0.25),
        ("Suhu (T)", t, 0.25),
        ("Udara kering (H)", h, 0.30),
        ("Kecepatan angin (W)", w, 0.10),
        ("Minim hujan (P)", p, 0.10),
    ]
    score = sum(value * weight for _, value, weight in contributions)
    if score < 35:
        return score, "HIJAU", "RENDAH", "#23835C", contributions
    if score < 65:
        return score, "KUNING", "SEDANG", "#D69A21", contributions
    return score, "MERAH", "TINGGI", "#CC554C", contributions


# 3 — Concept A / Environmental Command Center
# Gaya visual: forest green sidebar, clean ivory canvas, cinematic hero,
# compact live-weather KPIs, AI photo analysis, risk gauge, factor breakdown, and map.

from html import escape as html_escape


def set_dashboard_theme():
    fallback = "linear-gradient(106deg, #103e30, #1c5944 58%, #3b795b)"
    if BANNER_FILE.exists():
        picture = base64.b64encode(BANNER_FILE.read_bytes()).decode("ascii")
        hero = (
            "linear-gradient(92deg,rgba(8,39,30,.94) 0%,rgba(12,58,43,.79) 55%,"
            "rgba(9,51,39,.34) 100%),url('data:image/png;base64,"+picture+"')"
        )
    else:
        hero = fallback
    css = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
:root { --forest:#104735; --deep:#103b2e; --green:#237954; --lime:#c5dfad;
--ink:#19372b; --secondary:#708277; --outline:#e4ebe5; --surface:#ffffff; --bg:#f4f7f2; }
html, body, [data-testid="stAppViewContainer"] { font-family:'DM Sans','Segoe UI',sans-serif!important; }
[data-testid="stAppViewContainer"] { background:var(--bg); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stMainBlockContainer"] { max-width:1620px; padding:1.10rem 1.65rem 3.2rem; }
[data-testid="stMainBlockContainer"] > div { gap:0.7rem; }
[data-testid="stVerticalBlockBorderWrapper"] > div {
  background:#fff; border:1px solid #e0e9df!important; border-radius:15px!important;
  box-shadow:0 5px 22px rgba(14,53,36,.04);
}
[data-testid="stVerticalBlockBorderWrapper"] { border-radius:15px!important; }
[data-testid="stHorizontalBlock"] { align-items:stretch; }
[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,[data-testid="stMarkdownContainer"] h4 {
  font-family:'Plus Jakarta Sans','Segoe UI',sans-serif; color:#143d2d; letter-spacing:-.025em; }
[data-testid="stMarkdownContainer"] h3 {font-size:1.03rem!important;margin:.10rem 0 .60rem!important;}
[data-testid="stCaptionContainer"] {color:#728177!important;}
.stButton button {border-radius:9px!important; font-weight:700; }
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button,
.stDownloadButton button[kind="primary"] {background:#237956!important;border-color:#237956!important;color:#fff!important;}
.stButton button:hover,.stDownloadButton button:hover { border-color:#237956!important; color:#237956; }
.stButton button[kind="primary"]:hover {background:#195e42!important;color:#fff!important;}
[data-testid="stFileUploader"] section {background:#f9fbf9;border:1px dashed #cadacd;border-radius:10px;padding:.50rem;}
[data-testid="stFileUploader"] {font-size:.86rem;}
[data-testid="stNumberInput"] input {border-color:#d8e5da; background:#fbfdfb;}
/* Dark evergreen navigation inspired by environmental command centers */
section[data-testid="stSidebar"] {background:linear-gradient(175deg,#0d3e30 0%,#153e30 72%,#15392c 100%);
 border-right:0!important; min-width:240px!important; max-width:240px!important;}
section[data-testid="stSidebar"] > div {padding:1rem .86rem 1.2rem;}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] label {color:#c1d8c9!important;}
section[data-testid="stSidebar"] hr {border-color:#3c6851!important;}
section[data-testid="stSidebar"] .stButton button {
 width:100%; justify-content:flex-start; background:transparent; border-color:transparent;
 color:#d8e9df!important;font-size:.85rem;min-height:41px;padding:0 14px!important;
 border-radius:10px!important;}
section[data-testid="stSidebar"] .stButton button:hover {background:#225944!important;color:#fff!important;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {background:#2d8760!important; color:#fff!important;}
.sidebrand {margin:6px 4px 22px;padding:7px 5px 17px;border-bottom:1px solid rgba(255,255,255,.14);}
.sidebrand .logo {width:43px;height:43px;border:1px solid rgba(255,255,255,.25);border-radius:13px;
 display:flex;align-items:center;justify-content:center;background:rgba(215,245,203,.10);font-size:25px;margin-bottom:13px;}
.sidebrand strong {display:block;color:#fff;font-family:'Plus Jakarta Sans',sans-serif;font-weight:800;
 font-size:1.04rem;line-height:1.35;letter-spacing:-.02em;}
.sidebrand small {display:block;color:#a9c8b4;font-size:.69rem;line-height:1.55;margin-top:8px;}
.sidecaption {color:#89b19d;font-size:.61rem;text-transform:uppercase;letter-spacing:.12em;font-weight:800;
 margin:10px 7px 9px;}
.sidemeta {border-top:1px solid rgba(255,255,255,.14);padding:15px 7px 6px;
 color:#b9d4c4;font-size:.72rem;line-height:1.9;}
.sidemeta b {color:#e4f4e9;}
/* Hero with the user's forest banner */
.hero-a {background:__HERO__; background-size:cover; background-position:center 48%;
 border-radius:16px;min-height:165px; padding:25px 30px 24px;color:#fff;
 box-shadow:0 10px 26px rgba(7,50,32,.10);margin-bottom:6px;}
.hero-a .kicker {font-size:.66rem;font-weight:800;color:#bfe9c1;letter-spacing:.15em;text-transform:uppercase;margin-bottom:10px;}
.hero-a h1 {font-family:'Plus Jakarta Sans',sans-serif!important;color:#fff!important;font-size:2.03rem!important;
 margin:0 0 8px!important;line-height:1.18;font-weight:800;letter-spacing:-.045em;}
.hero-a h1 span {color:#efc76d;}
.hero-a p {font-size:.84rem;color:#e1efe6;max-width:720px;line-height:1.5;margin:0 0 14px;}
.hero-tags-a {display:flex;gap:8px;flex-wrap:wrap;}
.hero-tags-a em {font-style:normal;font-size:.69rem;color:#eef7f0;padding:5px 10px;
 border:1px solid rgba(232,245,231,.23);background:rgba(8,45,32,.48);border-radius:20px;font-weight:700;}
.sectionline {display:flex;align-items:center;justify-content:space-between; gap:10px; padding:12px 0 8px;}
.sectionline .sectionname {font-family:'Plus Jakarta Sans',sans-serif;color:#244c38;font-size:.95rem;font-weight:800;}
.sectionline .sectionhint {color:#86998a;font-size:.71rem;font-weight:600;}
.panelheading {font-size:.92rem;color:#244e3b;font-weight:800;font-family:'Plus Jakarta Sans',sans-serif;
 padding:1px 0 8px;letter-spacing:-.015em;}
.kpi-layout {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:4px 0 10px;}
.kpi {background:#fff;border:1px solid #e1e8df;border-radius:13px;padding:15px 16px;
 box-shadow:0 5px 18px rgba(12,50,33,.025);min-height:106px;position:relative;overflow:hidden;}
.kpi:before {content:'';position:absolute;left:0;top:0;width:3px;height:100%;background:var(--tint);}
.kpi .top {display:flex;align-items:center;justify-content:space-between;color:#65776b;
 font-size:.71rem;font-weight:750;}
.kpi .ico {display:flex;align-items:center;justify-content:center;width:32px;height:32px;
 border-radius:9px;background:var(--soft);font-size:18px;}
.kpi .value {font-family:'Plus Jakarta Sans',sans-serif;font-size:1.62rem;font-weight:800;
 color:#183c2c;letter-spacing:-.045em;line-height:1.18;margin-top:9px;}
.kpi .detail {font-size:.65rem;color:#8a9b8e;margin-top:5px;}
.location-hint {font-size:.74rem;color:#7a8c7e; margin-bottom:.3rem;}
.placeholder-a {border:1px dashed #cfded2;background:#f8fbf8;display:flex; flex-direction:column;
 align-items:center;justify-content:center;min-height:192px;border-radius:12px;color:#7a9682;gap:6px;}
.placeholder-a .pic {font-size:2rem;}
.placeholder-a .sub {color:#9cac9e;font-size:.69rem;}
.class-card {background:linear-gradient(130deg,#eaf5e9,#f4faf2);border:1px solid #d5e7d7;
 padding:18px 17px;border-radius:12px;margin:6px 0 12px;}
.class-card .tiny {color:#5f826c;font-weight:800;font-size:.67rem;letter-spacing:.08em;}
.class-card .major {font-family:'Plus Jakarta Sans',sans-serif;color:#1b6b4b;
 font-size:1.83rem;font-weight:800;margin:3px 0;letter-spacing:-.04em;}
.class-card .confidence {color:#53735d;font-size:.77rem;}
.probitem {display:grid;grid-template-columns:66px 1fr 53px;align-items:center;
 gap:8px;margin:14px 0;font-size:.76rem;color:#526657;}
.probitem strong {color:#324b39;}
.track {height:9px;background:#eff2ef;border-radius:20px;overflow:hidden;}
.track i {display:block;height:100%;border-radius:20px;}
.probitem .num {text-align:right;color:#365040;font-weight:800;}
.risk-gauge {width:230px;height:144px;position:relative;overflow:hidden;margin:7px auto 0;}
.risk-arc {width:230px;height:230px;border-radius:50%;position:absolute;top:0;left:0;}
.risk-hole {width:174px;height:174px;border-radius:50%;position:absolute;top:28px;left:28px;background:#fff;}
.risk-number {position:absolute;top:73px;left:0;right:0;text-align:center;color:#193d2b;
 font-family:'Plus Jakarta Sans',sans-serif;font-size:2.58rem;font-weight:800;letter-spacing:-.055em;}
.risk-number small {font-family:'DM Sans',sans-serif;font-size:.84rem;color:#859587;letter-spacing:0;}
.risk-label {display:table;margin:2px auto 7px;background:var(--sbg);color:var(--scolor);
 font-weight:800;font-size:.82rem;border-radius:10px;padding:8px 16px;}
.risk-note {text-align:center;font-size:.72rem;line-height:1.55;color:#8a9b8c;margin-bottom:7px;}
.statusstrip {display:flex;gap:9px;flex-wrap:wrap;margin:11px 0 0;color:#748578;font-size:.72rem;}
.statusstrip span {padding:5px 8px;background:#f2f7f1;border-radius:7px;}
.factor-row {display:grid;grid-template-columns:minmax(115px,1.15fr) minmax(52px,1fr) minmax(74px,.75fr);align-items:center;gap:9px;
 margin:13px 0;color:#586c5d;font-size:.74rem;}
.factor-row strong {font-weight:700;color:#304936;}
.factor-row small {display:block;font-weight:500;color:#7b9080;font-size:.67rem;line-height:1.35;margin-top:3px;}
.factorbar {background:#eef2ed;height:8px;border-radius:15px;overflow:hidden;}
.factorbar b {display:block;background:var(--barcolor);height:100%;border-radius:15px;}
.factor-row .amount {font-weight:800;color:#4a5d4c;text-align:right;font-size:.72rem;}
.factor-total {margin-top:15px;border-top:1px solid #edf1ed;padding:12px 0 2px;display:flex;
 justify-content:space-between;color:#385744;font-size:.8rem;}
.factor-total strong {font-family:'Plus Jakarta Sans',sans-serif;font-size:1.18rem;}
.card-subtitle {font-size:.72rem;color:#829285;line-height:1.5;margin:0 0 10px;}
.info-strip {padding:11px 14px;background:#eff6ee;border:1px solid #e0ebdd;border-radius:10px;
 color:#617966;font-size:.72rem;line-height:1.6;margin-top:9px;}
.reco-box {background:#fff8ed;border:1px solid #f4e8d1;border-radius:12px;
 padding:13px 15px;color:#6b593d;font-size:.80rem;line-height:1.55;}
.reco-box b {font-weight:800;color:#675026;}
.result-title {font-family:'Plus Jakarta Sans',sans-serif;color:#193f2b;font-weight:800;font-size:1.58rem;}
.footer-a {text-align:center;color:#8b9b90;font-size:.67rem;padding:21px 0 5px;}
/* Tablet & smaller laptops */
@media(max-width:1120px) {
 section[data-testid="stSidebar"] {min-width:210px!important;max-width:210px!important;}
 .kpi-layout {grid-template-columns:repeat(2,minmax(0,1fr));}
 .hero-a h1 {font-size:1.70rem!important;}
 [data-testid="stMainBlockContainer"] {padding:1rem 1rem 2rem;}
}
@media(max-width:680px) {
 .kpi-layout {grid-template-columns:1fr;}
 .hero-a {padding:24px 18px;min-height:150px;}
 .hero-a h1 {font-size:1.48rem!important;}
 .sectionline .sectionhint {display:none;}
 .factor-row {grid-template-columns:minmax(90px,1.35fr) minmax(30px,.65fr) minmax(70px,.75fr);gap:5px;}
}
</style>
"""
    st.markdown(css.replace('__HERO__', hero), unsafe_allow_html=True)


def section(name: str, info: str = ""):
    st.markdown(
        f'<div class="sectionline"><div class="sectionname">{html_escape(name)}</div>'
        f'<div class="sectionhint">{html_escape(info)}</div></div>',
        unsafe_allow_html=True,
    )


def panel(name: str):
    st.markdown(f'<div class="panelheading">{html_escape(name)}</div>', unsafe_allow_html=True)


def weather_kpis(weather: dict | None, rain24: float | None):
    if weather is None:
        data = [
            ('🌡️', 'Suhu udara', '—', 'Data belum tersedia', '#e9ac6b', '#fff4e9'),
            ('💧', 'Kelembapan', '—', 'Data belum tersedia', '#74a8d6', '#edf6fe'),
            ('🍃', 'Kecepatan angin', '—', 'Data belum tersedia', '#6eae88', '#edf8ef'),
            ('🌧️', 'Hujan 24 jam', '—', 'Data belum tersedia', '#a7a0d9', '#f3f1ff'),
        ]
    else:
        data = [
            ('🌡️', 'Suhu udara', f'{float(weather["temperature_2m"]):.1f} °C', 'Estimasi Open-Meteo', '#e9ac6b', '#fff4e9'),
            ('💧', 'Kelembapan', f'{float(weather["relative_humidity_2m"]):.0f} %', 'Kelembapan relatif', '#74a8d6', '#edf6fe'),
            ('🍃', 'Kecepatan angin', f'{float(weather["wind_speed_10m"]):.1f} km/jam', 'Ketinggian 10 meter', '#6eae88', '#edf8ef'),
            ('🌧️', 'Hujan 24 jam', f'{float(rain24):.1f} mm', 'Akumulasi 24 jam', '#a7a0d9', '#f3f1ff'),
        ]
    html = '<div class="kpi-layout">'
    for icon, label, value, note, tint, soft in data:
        html += (f'<div class="kpi" style="--tint:{tint};--soft:{soft}">'
                 f'<div class="top"><span>{label}</span><span class="ico">{icon}</span></div>'
                 f'<div class="value">{html_escape(value)}</div>'
                 f'<div class="detail">{html_escape(note)}</div></div>')
    st.markdown(html + '</div>', unsafe_allow_html=True)


def probabilities_view(probs: dict):
    colors = {'minim':'#2f9c74','sedang':'#dfa940','banyak':'#d66358'}
    html=''
    for name in ('minim','sedang','banyak'):
        percent=clamp(float(probs[name])*100)
        html += (f'<div class="probitem"><strong>{name.title()}</strong>'
                 f'<div class="track"><i style="width:{percent:.2f}%;background:{colors[name]}"></i></div>'
                 f'<span class="num">{percent:.1f}%</span></div>')
    st.markdown(html, unsafe_allow_html=True)


def risk_gauge(score: float | None, level: str | None, hex_color: str):
    value = '—' if score is None else f'{score:.1f}'
    degrees = 0 if score is None else clamp(score)*1.8
    bg = '#edf2ee' if score is None else hex_color + '20'
    accent = '#a6b5ab' if score is None else hex_color
    text = 'MENUNGGU ANALISIS' if score is None else level
    html = (
        '<div class="risk-gauge"><div class="risk-arc" style="background:'
        f'conic-gradient(from 270deg,{accent} 0deg {degrees:.2f}deg,'
        f'#e7ece8 {degrees:.2f}deg 180deg,transparent 180deg 360deg)"></div>'
        '<div class="risk-hole"></div><div class="risk-number">'
        f'{value}<small> / 100</small></div></div>'
        f'<div class="risk-label" style="--sbg:{bg};--scolor:{accent}">{html_escape(text)}</div>'
        '<div class="risk-note">Indeks relatif eksperimental; bukan probabilitas atau prakiraan kebakaran.</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def factor_bars(contributions, score, weather=None, rain24=None):
    if contributions is None:
        st.info('Unggah foto serasah dan pastikan data cuaca tersedia untuk melihat kontribusi setiap faktor.')
        return
    colors=('#4b906d','#e59f5a','#72aac9','#b29be5','#7da99a')
    desc=[
        f'Skor CNN: {contributions[0][1]:.1f}/100',
        f'Suhu: {float(weather["temperature_2m"]):.1f} °C' if weather else 'Suhu: — °C',
        f'RH: {float(weather["relative_humidity_2m"]):.0f} %' if weather else 'RH: — %',
        f'Angin: {float(weather["wind_speed_10m"]):.1f} km/jam' if weather else 'Angin: — km/jam',
        f'Curah hujan 24 jam: {rain24:.1f} mm' if rain24 is not None else 'Hujan: — mm',
    ]
    rows=''
    for i,(name, value, weight) in enumerate(contributions):
        part=float(value)*float(weight)
        width=clamp(part/30*100)
        rows += (f'<div class="factor-row"><div><strong>{html_escape(name)}</strong>'
                 f'<small>{html_escape(desc[i])} · bobot {weight*100:.0f}%</small></div>'
                 f'<div class="factorbar"><b style="width:{width:.2f}%;--barcolor:{colors[i]}"></b></div>'
                 f'<div class="amount">{part:.2f} poin</div></div>')
    rows += (f'<div class="factor-total"><span>Total indeks kerawanan</span><strong>{score:.2f} / 100</strong></div>')
    st.markdown(rows,unsafe_allow_html=True)



def interpretation(level: str | None):
    if level is None:
        st.info('Unggah foto dan periksa cuaca untuk menampilkan interpretasi dan tindakan yang disarankan.')
        return
    content = {
        'RENDAH': ('Kategori rendah', 'Skor relatif rendah menurut formula eksperimental; tidak berarti lokasi bebas dari bahaya.'),
        'SEDANG': ('Kategori sedang', 'Skor relatif menengah; periksa akumulasi serasah dan pantau kondisi cuaca.'),
        'TINGGI': ('Kategori tinggi', 'Skor relatif tinggi; prioritaskan observasi lapangan oleh pihak yang berwenang.'),
    }
    title, desc=content[level]
    st.markdown(f'<div class="reco-box"><b>{title}</b><div style="margin-top:5px">{desc}</div></div>',unsafe_allow_html=True)
    st.markdown('**Tindak lanjut yang disarankan**')
    st.markdown('- Periksa kondisi serasah secara langsung.\n- Hindari aktivitas dengan potensi sumber api.\n- Pantau perubahan cuaca dan ulangi analisis.\n- Jangan gunakan indeks sebagai peringatan kebakaran resmi.')


# 4 — State and side navigation
state_defaults = {
    'a_page':'Dashboard', 'a_image_version':0, 'a_history':[],
    'a_lat':DEFAULT_LAT, 'a_lon':DEFAULT_LON,
    'a_lat_field':DEFAULT_LAT, 'a_lon_field':DEFAULT_LON,
    'last_report_signature':None,
    'a_preloaded_photo':None,
}
for state_key, default in state_defaults.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default

# Apply imported capture location before location form widgets are instantiated.
pending_loc=st.session_state.pop('a_pending_capture_location',None)
if pending_loc:
    st.session_state['a_lat']=pending_loc['latitude']
    st.session_state['a_lon']=pending_loc['longitude']
    st.session_state['a_lat_field']=pending_loc['latitude']
    st.session_state['a_lon_field']=pending_loc['longitude']
    st.session_state['forest_fire_location_source']=pending_loc['source']


def change_page(name):
    st.session_state['a_page']=name
    if name == 'Analisis Baru':
        st.session_state['a_preloaded_photo']=None
        st.session_state['a_image_version'] += 1
        st.session_state.pop('meta_image_digest',None)




def _use_saved_capture(original_jpeg, manifest):
    """Prepare one verified, time/coordinate-bound photo for the unchanged CNN pipeline."""
    verify_photo_manifest(original_jpeg, manifest)
    st.session_state['a_preloaded_photo']={'jpeg':original_jpeg,'manifest':manifest}
    # Widgets a_lat_field/a_lon_field may already exist on this rerun.
    # Apply these values BEFORE widgets are created on the following rerun.
    st.session_state['a_pending_capture_location']={
        'latitude':float(manifest['latitude']),'longitude':float(manifest['longitude']),
        'source':str(manifest.get('location_source') or 'Paket Smart Camera (dikonfirmasi)')}
    st.session_state['a_image_version']+=1
    st.session_state.pop('meta_image_digest',None)
    st.session_state['a_page']='Dashboard'
    st.rerun()


def smart_camera_page():
    """Capture once, freeze photo/coordinate/time, download a portable package or save a private draft."""
    import zipfile
    st.markdown('<div class="result-title">📷 Smart Camera & Draft Pengamatan</div>',unsafe_allow_html=True)
    st.caption('Foto dapat diambil sekarang dan dilaporkan belakangan. Waktu adalah saat foto pertama kali diterima server Streamlit, bukan bukti forensik waktu rana kamera.')
    take_tab, upload_tab, draft_tab = st.tabs(('📸 Ambil Foto', '📦 Buka Paket ZIP', '☁️ Draft Tersimpan'))
    with take_tab:
        with st.container(border=True):
            st.markdown('### 1. Tentukan titik pengambilan')
            st.info('Gunakan GPS perangkat sebelum memotret; jika tidak tersedia, pilih titik peta atau isi koordinat manual. Koordinat demo **tidak** boleh diperlakukan sebagai GPS asli.')
            render_perbarui_lokasi_gps()
            render_pemilih_lokasi()
            with st.form('smart_manual_location'):
                a,b=st.columns(2)
                with a:
                    mlat=st.number_input('Latitude pengambilan',min_value=-90.0,max_value=90.0,format='%.7f',key='a_lat_field')
                with b:
                    mlon=st.number_input('Longitude pengambilan',min_value=-180.0,max_value=180.0,format='%.7f',key='a_lon_field')
                if st.form_submit_button('Gunakan lokasi ini'):
                    st.session_state['a_lat']=float(mlat)
                    st.session_state['a_lon']=float(mlon)
                    st.session_state['forest_fire_location_source']='Koordinat dipilih/dikonfirmasi manual'
                    st.rerun()
            loc_source=st.session_state.get('forest_fire_location_source','')
            st.caption(f"Titik aktif: {st.session_state['a_lat']:.7f}, {st.session_state['a_lon']:.7f} | Sumber: {loc_source or 'Masih titik demo'}")
            tz=st.selectbox('Zona waktu pemotretan',ALLOWED_ZONES,key='smart_capture_tz')
            st.markdown('### 2. Ambil gambar langsung dari web')
            camera=st.camera_input('Foto serasah daun (JPG)',
                    key=f"smart_camera_photo_{st.session_state.get('smart_camera_ver',0)}")
            if st.button('↺ Ambil ulang / hapus foto Smart Camera',key='clear_smart_camera'):
                st.session_state['smart_camera_ver']=st.session_state.get('smart_camera_ver',0)+1
                st.session_state.pop('smart_photo_digest',None)
                st.session_state.pop('smart_frozen_capture',None)
                st.rerun()
            if camera is not None:
                data=camera.getvalue()
                sig=hashlib.sha256(data).hexdigest()
                if st.session_state.get('smart_photo_digest')!=sig:
                    st.session_state['smart_photo_digest']=sig
                    st.session_state['smart_frozen_capture']={
                        'photo':data,'at':datetime.now(timezone.utc).isoformat(),
                        'latitude':float(st.session_state['a_lat']),
                        'longitude':float(st.session_state['a_lon']),
                        'timezone':tz,'location_source':loc_source,
                        'accuracy':(st.session_state.get('forest_fire_last_processed_gps') or (None,None,None))[2]
                        if loc_source=='GPS perangkat' else None,
                        'weather_checked':False,'weather':None,'rain24':None,
                        'weather_source':None,'weather_time':None,
                        'cloud_draft_id':None,
                    }
                saved=st.session_state['smart_frozen_capture']
                if not saved['location_source']:
                    st.error('Lokasi masih titik demo. Tentukan lokasi sebenarnya sebelum menyimpan paket. Ambil ulang foto setelah lokasi ditetapkan.')
                else:
                    taken_utc=parse_utc(saved['at'])
                    local_dt=taken_utc.astimezone(ZoneInfo(saved['timezone']))
                    st.success(f"Waktu tercatat: {local_dt:%d-%m-%Y %H:%M:%S} ({saved['timezone']})")
                    st.caption(f"Koordinat pada saat foto: {saved['latitude']:.7f}, {saved['longitude']:.7f} · sumber: {saved['location_source']}")
                    if (abs(saved['latitude']-st.session_state['a_lat'])>1e-6 or
                        abs(saved['longitude']-st.session_state['a_lon'])>1e-6):
                        st.warning('Lokasi aktif telah berubah setelah foto. Metadata paket tetap menggunakan koordinat pada saat foto direkam.')
                    if not saved['weather_checked']:
                        try:
                            wx,rain,wx_source,_=get_weather_at_photo(
                                round(saved['latitude'],5),round(saved['longitude'],5),
                                local_dt.replace(tzinfo=None),saved['timezone'])
                            saved['weather']=wx; saved['rain24']=rain
                            saved['weather_source']=wx_source; saved['weather_time']=wx.get('time')
                        except (requests.RequestException,ValueError,TypeError,KeyError) as exc:
                            saved['weather_error']=str(exc)
                        saved['weather_checked']=True
                    if saved['weather'] is None:
                        st.warning('Snapshot cuaca belum tersedia: '+str(saved.get('weather_error','Gagal memuat API'))+'. Paket tetap bisa disimpan; cuaca historis akan diminta saat analisis.')
                        if st.button('Coba lagi mengambil snapshot cuaca'):
                            saved['weather_checked']=False
                            st.rerun()
                    else:
                        st.info(f"Snapshot estimasi cuaca: {saved['weather']['temperature_2m']:.1f} °C, "
                                f"RH {saved['weather']['relative_humidity_2m']:.0f}%, "
                                f"angin {saved['weather']['wind_speed_10m']:.1f} km/jam, "
                                f"hujan 24 jam {saved['rain24']:.1f} mm. Sumber: Open-Meteo.")
                    try:
                        zip_blob,manifest,original=capture_package(
                            saved['photo'],latitude=saved['latitude'],longitude=saved['longitude'],
                            captured_at_utc=saved['at'],photo_timezone=saved['timezone'],
                            location_source=saved['location_source'],gps_accuracy_m=saved['accuracy'],
                            weather=saved['weather'],rain24_mm=saved['rain24'],
                            weather_source=saved['weather_source'],weather_time=saved['weather_time'])
                        with zipfile.ZipFile(io.BytesIO(zip_blob)) as zf:
                            stamped=zf.read(STAMPED_FILE)
                        st.image(stamped,caption='Foto bertimestamp untuk dokumentasi; foto asli tanpa tulisan dipakai oleh CNN.',use_container_width=True)
                        st.warning('Paket mengandung koordinat GPS dan waktu. Simpan secara pribadi. Data GPS/jam dari perangkat dapat keliru dan masih perlu diverifikasi.')
                        st.download_button('⬇️ Simpan Paket Smart Camera (ZIP)',data=zip_blob,
                            file_name=f"ForestFire_Pengamatan_{local_dt:%Y%m%d_%H%M%S}.zip",mime='application/zip',use_container_width=True)
                        st.download_button('⬇️ Simpan Foto JPEG (EXIF tanggal dan GPS)',data=original,
                            file_name=f"Serasah_{local_dt:%Y%m%d_%H%M%S}.jpg",mime='image/jpeg',use_container_width=True)
                        if report_db.authenticated():
                            if saved.get('cloud_draft_id'):
                                st.success('Draft sudah tersimpan di Supabase: '+str(saved['cloud_draft_id'])[:8])
                            elif st.button('☁️ Simpan sebagai Draft Pribadi di Supabase',use_container_width=True):
                                try:
                                    row=report_db.save_capture_draft(manifest,original)
                                    saved['cloud_draft_id']=row['id']
                                    st.success('Draft tersimpan. ID: '+str(row['id'])[:8]+'. Buka tab Draft Tersimpan untuk analisis kapan saja.')
                                except report_db.DatabaseUnavailable as exc:
                                    st.error('Draft gagal disimpan: '+str(exc)+' Pastikan migrasi supabase_smart_camera_v81.sql sudah dijalankan.')
                        else:
                            st.caption('Login melalui Akun & Login agar dapat menyimpan draft permanen di Supabase.')
                        if st.button('🧠 Gunakan foto ini untuk Analisis AI',type='primary',use_container_width=True):
                            _use_saved_capture(original,manifest)
                    except (UnidentifiedImageError,OSError,ValueError,KeyError) as exc:
                        st.error('Tidak dapat membuat paket foto: '+str(exc))
            else:
                st.caption('Aktifkan izin kamera pada browser. Setelah mengambil foto, aplikasi merekam waktu saat file pertama kali diterima oleh server.')
    with upload_tab:
        st.markdown('### Unggah paket yang disimpan sebelumnya')
        pack=st.file_uploader('Pilih ZIP Smart Camera dari perangkat',type=['zip'],key='smart_zip_upload')
        if pack is not None:
            try:
                if pack.size > 18*1024*1024:
                    raise ValueError('Paket ZIP lebih besar dari 18 MB.')
                img,meta=read_capture_package(pack.getvalue())
                local_dt=parse_utc(meta['captured_at_utc']).astimezone(ZoneInfo(meta['photo_timezone']))
                st.image(img,caption='Foto asli untuk analisis CNN',use_container_width=True)
                st.info(f"Foto diambil/dicatat: {local_dt:%d-%m-%Y %H:%M:%S} ({meta['photo_timezone']}); "
                        f"koordinat {meta['latitude']:.7f}, {meta['longitude']:.7f}.")
                st.warning('Metadata ini berasal dari paket pengguna, bukan bukti keaslian waktu/lokasi. Konfirmasi sebelum melaporkan.')
                if st.button('✅ Muat paket untuk Analisis AI',type='primary',use_container_width=True):
                    _use_saved_capture(img,meta)
            except (ValueError,UnidentifiedImageError,OSError) as exc:
                st.error('Paket tidak valid: '+str(exc))
    with draft_tab:
        if not report_db.authenticated():
            st.info('Login pada menu Akun & Login untuk melihat draft pribadi.')
        else:
            try:
                drafts=report_db.capture_drafts()
                if not drafts:
                    st.info('Belum ada draft foto tersimpan.')
                else:
                    labels=[]
                    for item in drafts:
                        capture_data=item.get('capture_data') or {}
                        labels.append((item['id'],f"{item.get('photo_taken_at','')} · {str(item['id'])[:8]}"))
                    selected_id=st.selectbox('Pilih draft pengamatan',options=[x[0] for x in labels],
                        format_func=lambda v:dict(labels)[v],key='selected_capture_draft')
                    if st.button('📂 Buka draft untuk Analisis AI',type='primary'):
                        original,manifest=report_db.load_capture_draft(selected_id)
                        _use_saved_capture(original,manifest)
                    if st.button('🗑️ Hapus draft ini',type='secondary'):
                        report_db.delete_capture_draft(selected_id)
                        st.toast('Draft berhasil dihapus.')
                        st.rerun()
            except (report_db.DatabaseUnavailable,ValueError) as exc:
                st.warning('Draft belum bisa dibaca: '+str(exc)+' Periksa migrasi SQL V8.1 dan koneksi Supabase.')


set_dashboard_theme()
with st.sidebar:
    st.markdown(
        '<div class="sidebrand"><div class="logo">🌲</div>'
        '<strong>Forest Fire<br>Risk AI</strong>'
        '<small>Environmental Intelligence<br>Command Center</small></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidecaption">NAVIGASI SISTEM</div>', unsafe_allow_html=True)
    for title, symbol in (
        ('Dashboard','◈'),('Analisis Baru','📷'),
        ('Riwayat Analisis','◷'),('Smart Camera & Draft','📸'),('Tentang Sistem','ⓘ'),
        ('Akun & Login','🔐'),('Monitoring Petugas','🛡️'),
    ):
        st.button(f'{symbol}   {title}', key='nav_a_'+title,
                  on_click=change_page,args=(title,),use_container_width=True,
                  type='primary' if st.session_state['a_page']==title else 'secondary')
    st.markdown('<div class="sidemeta"><b>MODEL AI</b><br>MobileNetV3Small · V7'
                '<br><b>SUMBER CUACA</b><br>Open-Meteo API'
                '<br><b>STATUS</b><br>Prototipe akademik</div>', unsafe_allow_html=True)

# Antisipasi state tersimpan dari versi sebelumnya.
if st.session_state['a_page'] not in ('Dashboard', 'Analisis Baru', 'Riwayat Analisis', 'Smart Camera & Draft', 'Tentang Sistem', 'Akun & Login', 'Monitoring Petugas'):
    st.session_state['a_page'] = 'Dashboard'
page = st.session_state['a_page']

if page == 'Smart Camera & Draft':
    smart_camera_page()
    st.stop()

if page == 'Akun & Login':
    account_page()
    st.stop()

if page == 'Monitoring Petugas':
    staff_page()
    st.stop()

if page == 'Riwayat Analisis':
    st.markdown('<div class="result-title">Riwayat Analisis</div>',unsafe_allow_html=True)
    st.caption('Riwayat hanya tersimpan selama sesi browser aktif. Ekspor CSV untuk dokumentasi.')
    with st.container(border=True):
        if st.session_state['a_history']:
            df_history = pd.DataFrame(st.session_state['a_history'])
            st.dataframe(df_history,hide_index=True,use_container_width=True)
            st.download_button('↓ Unduh riwayat CSV',data=df_history.to_csv(index=False).encode('utf-8-sig'),
                               file_name='forest_fire_ai_riwayat.csv',mime='text/csv',use_container_width=True)
            if st.button('Hapus riwayat dalam sesi ini'):
                st.session_state['a_history']=[]
                st.rerun()
        else:
            st.info('Belum ada riwayat. Pilih Dashboard atau Analisis Baru untuk memulai.')
    if report_db.configured() and report_db.authenticated():
        with st.expander('Laporan saya yang sudah dikirim ke database', expanded=False):
            try:
                cloud_rows = report_db.report_rows(limit=100)
                # RLS ensures reporters only see their own; staff view all and can use monitoring page.
                if not report_db.is_staff():
                    st.dataframe(pd.DataFrame(cloud_rows), hide_index=True, use_container_width=True) if cloud_rows else st.info('Belum ada laporan permanen.')
                else:
                    st.info('Sebagai petugas, buka halaman Monitoring Petugas untuk laporan bersama.')
            except report_db.DatabaseUnavailable as exc:
                st.warning(str(exc))
    st.stop()

if page == 'Tentang Sistem':
    st.markdown('<div class="result-title">Tentang Forest Fire Risk AI</div>',unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('### Konsep dan metodologi')
        st.write('Forest Fire Risk AI adalah **prototipe akademik** yang menggunakan MobileNetV3Small V7 untuk '
                 'mengklasifikasikan **tutupan serasah daun** menjadi Minim, Sedang, dan Banyak. '
                 'Cuaca berasal dari estimasi API Open-Meteo.')
        st.write('Indeks kerawanan dihitung menggunakan formula **heuristik berbobot** dan tidak '
                 'melatih model prediksi kejadian kebakaran.')
        st.latex(r'I = 0.25 S + 0.25 T + 0.30 H + 0.10 W + 0.10 P')
        st.caption('Bobot dan ambang belum dikalibrasi untuk penggunaan keselamatan operasional.')
    with st.container(border=True):
        st.markdown('### Informasi model aktif')
        st.write('**Model:** MobileNetV3Small V7 · **Input:** RGB 224×224 px, rentang piksel 0–255.')
        st.write('**Klasifikasi:** Minim, Sedang, dan Banyak berdasarkan citra tutupan serasah.')
        st.warning('Model belum tervalidasi dengan foto lapangan independen. Indeks bukan sistem peringatan kebakaran resmi.')
    st.stop()

# 5 — Main command center page
st.markdown("""<div class="hero-a">
<div class="kicker">ENVIRONMENTAL INTELLIGENCE · FOREST MONITORING</div>
<h1>Forest Fire <span>Risk AI</span></h1>
<p>Dashboard analisis tutupan serasah, kondisi cuaca, dan indeks kerawanan lingkungan berbasis model AI.</p>
<div class="hero-tags-a"><em>◉ MobileNetV3Small · V7</em><em>☁ Open-Meteo Weather API</em><em>▣ Command Center</em></div>
</div>""",unsafe_allow_html=True)

section('📍 Lokasi Pengamatan','Koordinat aktif untuk estimasi cuaca dan peta')
with st.container(border=True):
    st.markdown('<div class="location-hint">Masukkan titik pengambilan foto; koordinat awal hanya lokasi contoh, bukan deteksi GPS otomatis.</div>',unsafe_allow_html=True)
    render_perbarui_lokasi_gps()
    render_pemilih_lokasi()
    with st.form('location_command_a'):
        lat_col,lon_col,btn_col=st.columns([1.15,1.15,.83],gap='medium')
        with lat_col:
            form_lat=st.number_input('Latitude',min_value=-90.0,max_value=90.0,
                                     format='%.7f',step=.0001,key='a_lat_field')
        with lon_col:
            form_lon=st.number_input('Longitude',min_value=-180.0,max_value=180.0,
                                     format='%.7f',step=.0001,key='a_lon_field')
        with btn_col:
            st.write('')
            save_location=st.form_submit_button('↻  Perbarui Lokasi',type='primary',use_container_width=True)
    if save_location:
        st.session_state['a_lat']=float(form_lat)
        st.session_state['a_lon']=float(form_lon)
        st.session_state['forest_fire_location_source']='Koordinat dipilih/dikonfirmasi manual'
        st.toast('Koordinat pengamatan diperbarui.')
    lat,lon=st.session_state['a_lat'],st.session_state['a_lon']
    st.caption(f'Titik pengamatan: {lat:.7f}, {lon:.7f} · Gunakan koordinat dari Google Maps jika diperlukan.')

section('🌤️ Kondisi Cuaca di Lokasi','Open-Meteo · waktu mengikuti foto jika tersedia')
weather_placeholder = st.empty()
weather=None
rain24=None
weather_error=None
weather_source='Open-Meteo Forecast API (cuaca saat analisis)'
weather_timezone='Asia/Jakarta'


section('🍂 Analisis AI & Indeks Kerawanan','Unggah foto → klasifikasi → interpretasi')
photo_bytes=None
photo_meta=None
photo_time=None
photo_timezone='Asia/Jakarta'
photo_time_source='Belum ada foto'
photo_verified=False
photo_is_historical=False
predicted=None
probs=None
score=None
color='#abbcb0'
index_level=None
index_cat=None
parts=None

photo_col, ai_col, risk_col=st.columns([1.09,1.0,.93],gap='medium')
with photo_col:
    with st.container(border=True):
        panel('📷  Analisis Foto Serasah')
        preloaded=st.session_state.get('a_preloaded_photo')
        if preloaded:
            uploaded=None
            photo_bytes=preloaded['jpeg']
            st.info('Foto berasal dari paket Smart Camera / draft Supabase. Waktu dan koordinat pengambilan akan dimuat otomatis; tetap perlu konfirmasi.')
            if st.button('↺ Ganti dengan foto unggahan biasa',key='clear_preloaded'):
                st.session_state['a_preloaded_photo']=None
                st.session_state['a_image_version']+=1
                st.session_state.pop('meta_image_digest',None)
                st.rerun()
        else:
            input_mode=st.radio('Sumber foto',('Unggah foto','Ambil foto'),horizontal=True,
                                key=f'a_photo_mode_{st.session_state["a_image_version"]}')
            if input_mode=='Unggah foto':
                uploaded=st.file_uploader('Pilih gambar JPG / JPEG / PNG',type=['jpg','jpeg','png'],
                                         key=f'a_uploaded_{st.session_state["a_image_version"]}')
            else:
                st.caption('Untuk menyimpan foto dengan timestamp, GPS EXIF, dan paket ZIP yang bisa digunakan minggu depan, pilih menu Smart Camera & Draft.')
                uploaded=st.camera_input('Ambil foto permukaan tanah',
                                         key=f'a_camera_{st.session_state["a_image_version"]}')
            if uploaded is not None:
                if uploaded.size > MAX_IMAGE_MB*1024*1024:
                    st.error(f'Ukuran gambar maksimal {MAX_IMAGE_MB} MB.')
                else:
                    photo_bytes=uploaded.getvalue()
        if photo_bytes is not None:
            try:
                with Image.open(io.BytesIO(photo_bytes)) as img:
                    photo=ImageOps.exif_transpose(img).convert('RGB')
                st.image(ImageOps.fit(photo,(760,475)),use_container_width=True)
                st.caption(f'Foto input: {photo.width} × {photo.height} px · preview dipotong, input model di-resize 224×224 px.')
            except (UnidentifiedImageError,OSError,ValueError) as exc:
                st.error('Gambar gagal dibaca: '+str(exc))
                photo_bytes=None
        else:
            st.markdown('<div class="placeholder-a"><div class="pic">▧</div>'
                        '<b>Pratinjau foto pengamatan</b><div class="sub">Belum ada foto dipilih</div></div>',
                        unsafe_allow_html=True)
        if photo_bytes is not None:
            # Read source metadata only when image changes, so manual corrections persist.
            digest=hashlib.sha256(photo_bytes).hexdigest()
            try:
                photo_meta=parse_photo_metadata(photo_bytes)
                if st.session_state.get('meta_image_digest') != digest:
                    st.session_state['meta_image_digest']=digest
                    capture_info = preloaded['manifest'] if preloaded else None
                    initial_tz = capture_info['photo_timezone'] if capture_info else 'Asia/Jakarta'
                    st.session_state['meta_timezone']=initial_tz
                    initial=(parse_utc(capture_info['captured_at_utc']).astimezone(ZoneInfo(initial_tz)).replace(tzinfo=None)
                        if capture_info else
                        (exif_local_datetime(photo_meta,initial_tz) or datetime.now(ZoneInfo(initial_tz)).replace(tzinfo=None)))
                    st.session_state['meta_taken_date']=initial.date()
                    st.session_state['meta_taken_time']=initial.time().replace(microsecond=0)
                    st.session_state['meta_confirm']=False
                    st.session_state['last_report_signature']=None
                with st.expander('🕒 Metadata foto & waktu pengamatan',expanded=True):
                    if photo_meta.taken_at:
                        st.success(f'EXIF waktu ditemukan: {photo_meta.taken_at:%d-%m-%Y %H:%M:%S} · sumber {photo_meta.date_field}')
                        st.caption('Waktu kamera bisa salah; periksa sebelum mengirim laporan.')
                    else:
                        st.warning('Foto tidak memiliki waktu EXIF. Isi atau pastikan tanggal dan jam foto secara manual.')
                    photo_timezone=st.selectbox('Zona waktu foto',
                        ('Asia/Jakarta','Asia/Makassar','Asia/Jayapura','UTC'),key='meta_timezone')
                    time_a,time_b=st.columns(2)
                    with time_a:
                        date_chosen=st.date_input('Tanggal foto diambil',key='meta_taken_date',min_value=datetime(1940,1,3).date())
                    with time_b:
                        time_chosen=st.time_input('Jam foto diambil',key='meta_taken_time',step=60)
                    photo_time=datetime.combine(date_chosen,time_chosen)
                    default_time = (parse_utc(preloaded['manifest']['captured_at_utc']).astimezone(ZoneInfo(photo_timezone)).replace(tzinfo=None)
                        if preloaded else exif_local_datetime(photo_meta,photo_timezone))
                    if default_time and photo_time.replace(second=0)==default_time.replace(second=0):
                        photo_time_source = 'Smart Camera (timestamp penerimaan di server)' if preloaded else photo_meta.date_field
                    else:
                        photo_time_source = 'Dikonfirmasi / diubah manual'
                    now_here=datetime.now(ZoneInfo(photo_timezone)).replace(tzinfo=None)
                    photo_is_historical=(now_here-photo_time)>timedelta(hours=2)
                    st.caption('Waktu yang diisikan mengikuti zona waktu pilihan; koordinat lokasi harus sesuai dengan tempat foto diambil.')
                    if photo_meta.gps:
                        ex_lat,ex_lon=photo_meta.gps
                        st.caption(f'GPS EXIF foto: {ex_lat:.7f}, {ex_lon:.7f} (belum otomatis mengganti koordinat)')
                        st.button('📍 Gunakan koordinat GPS dari foto',
                                  on_click=apply_exif_location,args=(ex_lat,ex_lon),
                                  key='use_exif_gps', use_container_width=True)
                    else:
                        st.caption('GPS EXIF tidak ditemukan. Gunakan peta, GPS perangkat, atau input koordinat di atas.')
                    photo_verified=st.checkbox('Saya sudah memeriksa waktu dan lokasi foto.',key='meta_confirm')
                    if photo_is_historical:
                        st.info('Mode foto historis: cuaca akan mengikuti tanggal/jam foto. Kondisi saat ini mungkin sudah berubah.')
                    if photo_time>now_here+timedelta(minutes=5):
                        st.error('Waktu foto berada di masa depan. Koreksi agar analisis valid.')
            except (UnidentifiedImageError,OSError,ValueError) as exc:
                st.error('Metadata foto gagal dibaca: '+str(exc))
                photo_bytes=None
        if st.button('↺  Hapus foto / analisis baru',use_container_width=True):
            st.session_state['a_image_version']+=1
            st.session_state.pop('meta_image_digest',None)
            st.session_state['a_preloaded_photo']=None
            st.rerun()

# Weather fetch is performed after reading the photo timestamp, then rendered into
# a placeholder located above the analysis panels to preserve the main UI layout.
try:
    if photo_bytes is not None and photo_time is not None:
        snap_manifest=preloaded['manifest'] if preloaded else None
        snap=(snap_manifest or {}).get('weather_snapshot')
        same_time = bool(snap_manifest and abs((
            photo_time.replace(tzinfo=ZoneInfo(photo_timezone)).astimezone(timezone.utc) -
            parse_utc(snap_manifest['captured_at_utc'])).total_seconds()) < 60)
        same_location=bool(snap_manifest and abs(lat-snap_manifest['latitude'])<1e-5 and abs(lon-snap_manifest['longitude'])<1e-5)
        if snap and same_time and same_location:
            weather={'time':snap.get('weather_time',''),
                     'temperature_2m':float(snap['temperature_2m']),
                     'relative_humidity_2m':float(snap['relative_humidity_2m']),
                     'wind_speed_10m':float(snap['wind_speed_10m'])}
            rain24=float(snap['rain_24h_mm'])
            weather_source=str(snap.get('weather_source') or 'Open-Meteo')+' (snapshot dalam paket Smart Camera)'
            weather_timezone=photo_timezone
        else:
            with st.spinner('Memuat cuaca sesuai waktu pengambilan foto...'):
                weather,rain24,weather_source,weather_timezone=get_weather_at_photo(
                    round(lat,5),round(lon,5),photo_time,photo_timezone)
    else:
        with st.spinner('Memuat cuaca saat analisis...'):
            weather,rain24=get_weather(lat,lon)
except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
    weather_error=str(exc)
with weather_placeholder.container():
    weather_kpis(weather,rain24)
    if weather_error:
        st.warning('Cuaca pada waktu foto tidak tersedia: '+weather_error+'. Indeks tidak dihitung. Sistem tidak mengganti cuaca historis dengan cuaca saat ini.')
    elif weather:
        st.caption(f'Sumber: {weather_source} · Jam data: {weather["time"]} ({weather_timezone}) · Estimasi model cuaca, bukan hasil sensor lapangan.')

with ai_col:
    with st.container(border=True):
        panel('🧠  Hasil Klasifikasi Model AI')
        if photo_bytes is None:
            st.info('Hasil klasifikasi tersedia setelah foto dimasukkan.')
        else:
            try:
                with st.spinner('Menganalisis serasah dengan MobileNetV3Small V7...'):
                    predicted,probs=classify_bytes(photo_bytes)
                conf=100*float(probs[predicted])
                st.markdown('<div class="class-card"><div class="tiny">HASIL IDENTIFIKASI SERASAH</div>'
                            f'<div class="major">{html_escape(predicted.upper())}</div>'
                            f'<div class="confidence">Confidence model: <b>{conf:.1f}%</b></div></div>',
                            unsafe_allow_html=True)
                st.markdown('**Distribusi probabilitas kelas**')
                probabilities_view(probs)
                if conf < 60:
                    # Prediksi tetap ditampilkan secara transparan tanpa mengganti label AI.
                    # Confidence rendah bukan bukti tutupan serasah pada foto.
                    top_two = sorted((float(p) for p in probs.values()), reverse=True)[:2]
                    gap = 100.0 * (top_two[0] - top_two[1])
                    st.warning(
                        f'Prediksi sementara: {predicted.upper()} (confidence {conf:.1f}%). '
                        f'Selisih dua kelas teratas hanya {gap:.1f} poin persentase. '
                        'Periksa foto serta kondisi lapangan sebelum menggunakan hasil.'
                    )
                st.caption('Confidence menunjukkan keyakinan keluaran model untuk kelas prediksi, bukan probabilitas kebakaran.')
            except Exception as exc:
                st.error('Model V7 tidak berhasil dijalankan.')
                with st.expander('Detail kesalahan'):
                    st.code(str(exc))

if probs is not None and weather is not None and rain24 is not None:
    score,index_cat,index_level,color,parts=calculate_index(probs,weather,rain24)

with risk_col:
    with st.container(border=True):
        panel('🔥  Indeks Kerawanan Lingkungan')
        risk_gauge(score,None if score is None else f'{index_cat} / {index_level}',color)
        if score is None:
            st.markdown('<div class="statusstrip"><span>Memerlukan foto + data cuaca</span></div>',unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="statusstrip"><span>Skor saat ini: {score:.2f}/100</span>'
                        f'<span>Observasi: {lat:.4f}, {lon:.4f}</span></div>',unsafe_allow_html=True)

section('📊 Rincian Analisis & Lokasi','Kontribusi indeks, peta, dan rekomendasi')
factor_col,map_col,action_col=st.columns([1.0,1.1,.98],gap='medium')
with factor_col:
    with st.container(border=True):
        panel('▥  Kontribusi Faktor Kerawanan')
        st.markdown('<div class="card-subtitle">Satuan aktual (°C, % RH, km/jam, mm) ditampilkan terpisah dari poin kontribusi indeks. Semua skor normalisasi 0–100 tanpa satuan.</div>',unsafe_allow_html=True)
        factor_bars(parts,score,weather,rain24)
        with st.expander('Rumus dan normalisasi indeks'):
            st.latex(r'I = 0.25S + 0.25T + 0.30H + 0.10W + 0.10P')
            st.code("""S = P(minim)×15 + P(sedang)×55 + P(banyak)×90
T = clamp((suhu °C - 24) / 16 × 100)
H = clamp((90 - kelembapan RH %) / 65 × 100)
W = clamp(kecepatan angin km/jam / 35 × 100)
P = clamp(100 - (curah hujan 24 jam dalam mm) / 15 × 100)
Kategori: rendah <35; sedang 35–<65; tinggi ≥65""")
            st.caption('Nilai pada grafik adalah POIN indeks, bukan mm, °C, %RH, atau km/jam. Bobot dan ambang merupakan asumsi eksperimental.')

with map_col:
    with st.container(border=True):
        panel('📍  Peta Titik Pengamatan')
        st.map(pd.DataFrame({'lat':[lat],'lon':[lon]}),zoom=12,use_container_width=True)
        st.caption(f'Lokasi koordinat {lat:.7f}, {lon:.7f} · Satu titik pengamatan; bukan peta prediksi sebaran kebakaran.')

with action_col:
    with st.container(border=True):
        panel('✓  Interpretasi & Rekomendasi')
        interpretation(index_level)
        if score is not None and predicted is not None and weather is not None:
            if st.button('＋  Simpan ke Riwayat Sesi',type='primary',use_container_width=True):
                st.session_state['a_history'].append({
                    'Waktu simpan (WIB)':datetime.now(timezone(timedelta(hours=7))).strftime('%Y-%m-%d %H:%M:%S'),
                    'Latitude':round(lat,7),'Longitude':round(lon,7),
                    'Kelas':predicted,'Confidence (%)':round(100*probs[predicted],2),
                    'Indeks':round(score,2),'Kategori':index_level,
                    'Suhu (°C)':float(weather['temperature_2m']),
                    'RH (%)':float(weather['relative_humidity_2m']),
                    'Angin (km/jam)':float(weather['wind_speed_10m']),
                    'Hujan 24 jam (mm)':round(rain24,2),'Waktu cuaca':weather['time'],
                    'Waktu pengambilan foto':photo_time.isoformat() if photo_time else '',
                    'Zona waktu foto':photo_timezone, 'Sumber waktu':photo_time_source,
                    'Sumber cuaca':weather_source,
                })
                st.success('Hasil berhasil disimpan pada riwayat sesi.')
            st.divider()
            st.markdown('**📨 Laporan ke Tim Kebersihan**')
            if not report_db.configured():
                st.caption('Database Supabase belum diaktifkan. Riwayat sesi tetap berfungsi; lihat PANDUAN_V8.md untuk mengaktifkan laporan bersama.')
            elif not report_db.authenticated():
                st.info('Untuk mengirim laporan permanen, daftar/login lebih dulu di halaman Akun & Login.')
                if st.button('🔐 Buka Akun & Login',key='go_login_from_dashboard'):
                    change_page('Akun & Login')
                    st.rerun()
            elif photo_time is None or not photo_verified:
                st.warning('Periksa metadata waktu dan lokasi foto, lalu centang konfirmasi sebelum mengirim laporan.')
            else:
                report_note=st.text_area('Catatan lokasi / pengamatan (opsional)',max_chars=1200,key='reporter_note')
                if photo_is_historical:
                    st.warning('Ini laporan berdasarkan foto lama. Petugas harus memverifikasi kondisi aktual terlebih dahulu.')
                if st.button('📤 Kirim Laporan Permanen',type='primary',use_container_width=True):
                    signature=hashlib.sha256((hashlib.sha256(photo_bytes).hexdigest()+
                        photo_time.isoformat()+photo_timezone+str(lat)+str(lon)).encode()).hexdigest()
                    if st.session_state.get('last_report_signature')==signature:
                        st.warning('Foto, waktu, dan lokasi ini sudah dikirim selama sesi ini. Ubah analisis untuk laporan baru.')
                    else:
                        try:
                            from zoneinfo import ZoneInfo
                            timestamp=photo_time.replace(tzinfo=ZoneInfo(photo_timezone)).isoformat()
                            payload={
                                'photo_taken_at':timestamp,
                                'photo_time_source':photo_time_source,
                                'photo_timezone':photo_timezone,
                                'latitude':round(lat,7),'longitude':round(lon,7),
                                'location_source':st.session_state.get('forest_fire_location_source','Peta / input manual'),
                                'weather_source':weather_source,'weather_time':weather['time'],
                                'temperature_c':float(weather['temperature_2m']),
                                'humidity_pct':float(weather['relative_humidity_2m']),
                                'wind_kmh':float(weather['wind_speed_10m']),
                                'rain_24h_mm':round(float(rain24),2),
                                'class_label':predicted,'confidence_pct':round(100*probs[predicted],2),
                                'prob_banyak':round(float(probs['banyak']),6),
                                'prob_minim':round(float(probs['minim']),6),
                                'prob_sedang':round(float(probs['sedang']),6),
                                'index_value':round(score,2),'index_level':index_level,
                                'model_version':'MobileNetV3Small V7',
                                'index_method':'Weighted Scoring Heuristik V1',
                                'reporter_note':report_note,'is_historical':bool(photo_is_historical),
                            }
                            saved=report_db.submit_report(payload,sanitized_jpeg(photo_bytes))
                            st.session_state['last_report_signature']=signature
                            st.success('Laporan terkirim ke database. ID: '+str(saved.get('id',''))[:8])
                        except (report_db.DatabaseUnavailable,ValueError,TypeError) as exc:
                            st.error('Laporan gagal dikirim: '+str(exc))

st.markdown('<div class="footer-a">FOREST FIRE RISK AI · ENVIRONMENTAL COMMAND CENTER · MOBILENETV3SMALL / V7 · PROTOTIPE AKADEMIK</div>',
            unsafe_allow_html=True)
