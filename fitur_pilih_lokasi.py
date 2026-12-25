"""Pemilih titik pengamatan interaktif untuk Forest Fire Risk AI.

Peta interaktif: OpenStreetMap via Folium (tanpa Google Maps API key).
Tautan Google Maps: membuka koordinat aktif di maps.google.com.
Tidak mengubah perhitungan indeks, model ML, atau pengambilan cuaca.
"""
from __future__ import annotations

from urllib.parse import urlencode

import folium
import streamlit as st
from streamlit_folium import st_folium


def render_pemilih_lokasi() -> None:
    """Klik peta sekali -> koordinat & isian form terbarui otomatis."""
    active_lat = float(st.session_state['a_lat'])
    active_lon = float(st.session_state['a_lon'])

    with st.expander('🗺️ Pilih lokasi langsung di peta (cukup klik satu titik)', expanded=False):
        st.caption(
            'Klik satu titik pada peta untuk mengisi koordinat secara otomatis. '
            'Data cuaca dan indeks akan mengikuti titik pengamatan yang dipilih. '
            'Peta menggunakan OpenStreetMap; tombol di bawah membuka lokasi di Google Maps.'
        )

        location_map = folium.Map(
            location=[active_lat, active_lon],
            zoom_start=15,
            tiles='OpenStreetMap',
            control_scale=True,
            prefer_canvas=True,
        )
        folium.Marker(
            [active_lat, active_lon],
            tooltip='Lokasi pengamatan aktif',
            popup=f'{active_lat:.7f}, {active_lon:.7f}',
            icon=folium.Icon(color='green', icon='info-sign'),
        ).add_to(location_map)

        map_result = st_folium(
            location_map,
            key='forest_fire_ai_location_picker',
            height=340,
            use_container_width=True,
            returned_objects=['last_clicked'],
        )

        clicked = map_result.get('last_clicked') if isinstance(map_result, dict) else None
        if isinstance(clicked, dict) and 'lat' in clicked and 'lng' in clicked:
            try:
                selected_lat = round(float(clicked['lat']), 7)
                selected_lon = round(float(clicked['lng']), 7)
            except (TypeError, ValueError):
                st.warning('Koordinat peta tidak valid. Silakan pilih titik lain.')
            else:
                if -90 <= selected_lat <= 90 and -180 <= selected_lon <= 180:
                    selected_point = (selected_lat, selected_lon)
                    if selected_point != st.session_state.get('forest_fire_last_map_point'):
                        st.session_state['forest_fire_last_map_point'] = selected_point
                        st.session_state['a_lat'] = selected_lat
                        st.session_state['a_lon'] = selected_lon
                        # Form input ada setelah pemilih peta: update sebelum widget dibuat.
                        st.session_state['a_lat_field'] = selected_lat
                        st.session_state['a_lon_field'] = selected_lon
                        st.session_state['forest_fire_location_source'] = 'Titik dipilih di peta OpenStreetMap'
                        st.toast('✅ Lokasi dari peta berhasil dipilih. Cuaca otomatis diperbarui.')
                        st.rerun()
                else:
                    st.warning('Koordinat di luar batas latitude/longitude.')

        st.markdown(f'**Titik aktif:** `{active_lat:.7f}, {active_lon:.7f}`')
        link = 'https://www.google.com/maps/search/?' + urlencode(
            {'api': '1', 'query': f'{active_lat:.7f},{active_lon:.7f}'}
        )
        st.link_button('↗ Buka titik aktif di Google Maps', link)
