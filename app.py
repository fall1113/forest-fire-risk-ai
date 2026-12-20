"""Forest Fire Risk AI — Dashboard UI V3 dengan model klasifikasi V7.

Mempertahankan desain dashboard, API Open-Meteo, dan indeks kerawanan
heuristik dari aplikasi sebelumnya. Indeks bukan prakiraan kebakaran resmi.
"""
from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from fitur_perbarui_lokasi_gps import render_perbarui_lokasi_gps
from fitur_pilih_lokasi import render_pemilih_lokasi
from PIL import Image, ImageOps, UnidentifiedImageError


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
.factor-row {display:grid;grid-template-columns:112px 1fr 47px;align-items:center;gap:9px;
 margin:13px 0;color:#586c5d;font-size:.74rem;}
.factor-row strong {font-weight:700;color:#304936;}
.factorbar {background:#eef2ed;height:8px;border-radius:15px;overflow:hidden;}
.factorbar b {display:block;background:var(--barcolor);height:100%;border-radius:15px;}
.factor-row .amount {font-weight:800;color:#4a5d4c;text-align:right;}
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
.metric-pair {display:grid;grid-template-columns:1fr 1fr;gap:10px;}
.metric-pair>div {padding:13px;background:#f4f8f3;border-radius:12px;}
.metric-pair small {color:#789081;font-weight:700;display:block;font-size:.72rem;}
.metric-pair b {color:#235943;font-family:'Plus Jakarta Sans',sans-serif;font-size:1.58rem;}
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
 .factor-row {grid-template-columns:90px 1fr 35px;}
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


def factor_bars(contributions, score):
    if contributions is None:
        st.info('Unggah foto serasah dan pastikan data cuaca tersedia untuk melihat kontribusi setiap faktor.')
        return
    # Preserve calculation and visualize contributions, not imaginary statistics.
    colors=('#4b906d','#e59f5a','#72aac9','#b29be5','#7da99a')
    rows=''
    for i,(name, value, weight) in enumerate(contributions):
        part=float(value)*float(weight)
        width=clamp(part/30*100)
        rows += (f'<div class="factor-row"><strong>{html_escape(name)}</strong>'
                 f'<div class="factorbar"><b style="width:{width:.2f}%;--barcolor:{colors[i]}"></b></div>'
                 f'<div class="amount">{part:.1f}</div></div>')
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
}
for state_key, default in state_defaults.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default


def change_page(name):
    st.session_state['a_page']=name
    if name == 'Analisis Baru':
        st.session_state['a_image_version'] += 1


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
        ('Riwayat Analisis','◷'),('Evaluasi Model','▥'),('Tentang Sistem','ⓘ'),
    ):
        st.button(f'{symbol}   {title}', key='nav_a_'+title,
                  on_click=change_page,args=(title,),use_container_width=True,
                  type='primary' if st.session_state['a_page']==title else 'secondary')
    st.markdown('<div class="sidemeta"><b>MODEL AI</b><br>MobileNetV3Small · V7'
                '<br><b>SUMBER CUACA</b><br>Open-Meteo API'
                '<br><b>STATUS</b><br>Prototipe akademik</div>', unsafe_allow_html=True)

page = st.session_state['a_page']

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
    st.stop()

if page == 'Evaluasi Model':
    st.markdown('<div class="result-title">Evaluasi Model Machine Learning V7</div>',unsafe_allow_html=True)
    st.caption('Performa internal model klasifikasi serasah; bukan akurasi risiko kebakaran.')
    with st.container(border=True):
        st.markdown('<div class="metric-pair"><div><small>Validation accuracy</small><b>77,69%</b></div>'
                    '<div><small>Testing accuracy internal</small><b>77,50%</b></div></div>',unsafe_allow_html=True)
        st.markdown('**Indikator evaluasi tambahan**')
        st.write('Validation macro F1 **76,77%** · Testing internal macro F1 **76,27%**.')
        st.write('Dataset final **850 gambar** setelah audit; '
                 'Eksperimen menggunakan **609 training**, **121 validation**, dan **120 testing internal**.')
        st.info('Target pengembangan akurasi ≥80% pada testing belum tercapai. Testing internal bukan uji lapangan independen.')
    with st.container(border=True):
        st.markdown('#### Confusion matrix — Testing internal V7')
        cm=pd.DataFrame(
            [[42,3,6],[0,29,4],[5,9,22]],
            index=['Aktual Banyak','Aktual Minim','Aktual Sedang'],
            columns=['Prediksi Banyak','Prediksi Minim','Prediksi Sedang']
        )
        st.dataframe(cm,use_container_width=True)
        st.caption('Benar: 42 Banyak, 29 Minim, 22 Sedang (total 93 dari 120 gambar).')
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
        st.write('**Urutan output:** Banyak, Minim, Sedang. **Dataset sumber:** 850 gambar.')
        st.write('**Validation accuracy:** 77,69%. **Testing accuracy internal:** 77,50%.')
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
        st.toast('Koordinat pengamatan diperbarui.')
    lat,lon=st.session_state['a_lat'],st.session_state['a_lon']
    st.caption(f'Titik pengamatan: {lat:.7f}, {lon:.7f} · Gunakan koordinat dari Google Maps jika diperlukan.')

section('🌤️ Kondisi Cuaca di Lokasi','Estimasi cuaca dari Open-Meteo · cache 10 menit')
weather=None
rain24=None
weather_error=None
try:
    with st.spinner('Mengambil kondisi cuaca di lokasi...'):
        weather,rain24=get_weather(lat,lon)
except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
    weather_error=str(exc)
weather_kpis(weather,rain24)
if weather_error:
    st.warning('Data cuaca belum tersedia: '+weather_error+'. Indeks tidak dapat dihitung sampai cuaca lengkap.')
elif weather:
    st.caption(f'Sumber: Open-Meteo · Waktu data: {weather["time"]} (waktu setempat) · Estimasi model cuaca, bukan sensor lapangan.')

section('🍂 Analisis AI & Indeks Kerawanan','Unggah foto → klasifikasi → interpretasi')
photo_bytes=None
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
        input_mode=st.radio('Sumber foto',('Unggah foto','Ambil foto'),horizontal=True,
                            key=f'a_photo_mode_{st.session_state["a_image_version"]}')
        if input_mode=='Unggah foto':
            uploaded=st.file_uploader('Pilih gambar JPG / JPEG / PNG',type=['jpg','jpeg','png'],
                                     key=f'a_uploaded_{st.session_state["a_image_version"]}')
        else:
            uploaded=st.camera_input('Ambil foto permukaan tanah',
                                     key=f'a_camera_{st.session_state["a_image_version"]}')
        if uploaded is not None:
            if uploaded.size > MAX_IMAGE_MB*1024*1024:
                st.error(f'Ukuran gambar maksimal {MAX_IMAGE_MB} MB.')
            else:
                try:
                    photo_bytes=uploaded.getvalue()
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
        if st.button('↺  Hapus foto / analisis baru',use_container_width=True):
            st.session_state['a_image_version']+=1
            st.rerun()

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
                st.caption('Confidence adalah skor keluaran model, bukan akurasi model atau probabilitas kebakaran.')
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
        st.markdown('<div class="card-subtitle">Setiap nilai merupakan kontribusi pada skor total 0–100.</div>',unsafe_allow_html=True)
        factor_bars(parts,score)
        with st.expander('Rumus dan normalisasi indeks'):
            st.latex(r'I = 0.25S + 0.25T + 0.30H + 0.10W + 0.10P')
            st.code("""S = P(minim)×15 + P(sedang)×55 + P(banyak)×90
T = clamp((suhu °C - 24) / 16 × 100)
H = clamp((90 - kelembapan RH %) / 65 × 100)
W = clamp(kecepatan angin km/jam / 35 × 100)
P = clamp(100 - hujan_24_jam / 15 × 100)
Kategori: rendah <35; sedang 35–<65; tinggi ≥65""")
            st.caption('Bobot dan ambang merupakan asumsi eksperimental yang belum dikalibrasi.')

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
                })
                st.success('Hasil berhasil disimpan pada riwayat sesi.')

st.markdown('<div class="info-strip"><b>Catatan akademik.</b> Model V7: accuracy validasi '
            '<b>77,69%</b>; accuracy testing internal <b>77,50%</b>. '
            'Indeks bersifat heuristik, bukan prediksi atau peringatan resmi kebakaran. '
            'Hasil memerlukan verifikasi lapangan sebelum digunakan untuk keputusan.</div>',
            unsafe_allow_html=True)
st.markdown('<div class="footer-a">FOREST FIRE RISK AI · ENVIRONMENTAL COMMAND CENTER · MOBILENETV3SMALL / V7 · PROTOTIPE AKADEMIK</div>',
            unsafe_allow_html=True)
