"""GPS satu klik untuk Forest Fire Risk AI (Streamlit).

Baca lokasi dari perangkat PENGUNJUNG via browser dengan izin; bukan IP/server.
Diletakkan sebelum widget koordinat dibuat. Tidak mengubah model, Open-Meteo,
rumus, desain, maupun struktur history.
"""
from __future__ import annotations

import math
from typing import Any

import streamlit as st


def _angka(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _baca_lokasi(data: Any) -> tuple[float, float, float | None] | None:
    """Validasi payload browser sebelum menggunakannya sebagai koordinat."""
    if not isinstance(data, dict):
        return None
    latitude = _angka(data.get('latitude'))
    longitude = _angka(data.get('longitude'))
    accuracy = _angka(data.get('accuracy'))
    if latitude is None or longitude is None:
        return None
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return None
    if accuracy is not None and accuracy < 0:
        accuracy = None
    return round(latitude, 7), round(longitude, 7), accuracy


def render_perbarui_lokasi_gps() -> None:
    """Pengunjung tekan ikon GPS -> koordinat aktif & field diperbarui."""
    st.markdown('**📍 Gunakan / Perbarui Lokasi Saya (GPS)**')
    st.caption(
        'Tekan tombol lokasi di bawah setiap kali berpindah tempat. '
        'Pilih **Izinkan** saat browser meminta akses lokasi. '
        'Koordinat aktif akan diperbarui otomatis tanpa input manual.'
    )

    try:
        from streamlit_geolocation import streamlit_geolocation
    except ImportError:
        st.error(
            'Komponen lokasi belum terpasang. Jalankan di terminal: '
            '`python -m pip install streamlit-geolocation`'
        )
        return

    # Komponen ini membuat tombol crosshair sendiri dan meminta lokasi dari BROWSER.
    # Jangan dibungkus st.button lain: akan perlu dua kali klik.
    raw = streamlit_geolocation()
    point = _baca_lokasi(raw)

    if point is None:
        st.caption('Belum ada lokasi GPS yang dipilih. Peta dan input manual tetap dapat digunakan.')
        return

    lat, lon, acc = point
    # Component akan mempertahankan payload pada rerun. Hindari menimpa
    # pilihan manual atau titik peta dengan fix GPS LAMA pada setiap rerun.
    fingerprint = (lat, lon, round(acc, 1) if acc is not None else None)
    if st.session_state.get('forest_fire_last_processed_gps') != fingerprint:
        st.session_state['forest_fire_last_processed_gps'] = fingerprint
        st.session_state['a_lat'] = lat
        st.session_state['a_lon'] = lon
        # Harus diubah SEBELUM st.number_input(key=...) di-render.
        st.session_state['a_lat_field'] = lat
        st.session_state['a_lon_field'] = lon
        st.session_state['forest_fire_location_source'] = 'GPS perangkat'
        st.toast('✅ Lokasi perangkat diperbarui. Cuaca mengikuti titik baru.')
        st.rerun()

    # Dapat berbeda dari lokasi aktif apabila pengguna memilih lokasi lain di peta.
    active = (_angka(st.session_state.get('a_lat')), _angka(st.session_state.get('a_lon')))
    gps_active = active == (lat, lon)
    msg = f'Posisi GPS terakhir: **{lat:.7f}, {lon:.7f}**'
    if acc is not None:
        msg += f' · Perkiraan ketelitian ±{acc:.0f} m'
    if not gps_active:
        msg += ' · **Saat ini lokasi aktif berasal dari pilihan lain.**'
    st.caption(msg)
    if acc is not None and acc > 500:
        st.warning('Lokasi perangkat masih kurang presisi. Coba aktifkan layanan lokasi/GPS pada ponsel.')
