"""Past-time Open-Meteo weather context for leaf-litter imagery.

All values are model-derived weather estimates, not onsite measurements.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import requests

HOURLY = 'temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation'
FORECAST = 'https://api.open-meteo.com/v1/forecast'
HISTORICAL_FORECAST = 'https://historical-forecast-api.open-meteo.com/v1/forecast'
HISTORICAL_REANALYSIS = 'https://archive-api.open-meteo.com/v1/archive'


def _validate_hourly(result, target: datetime):
    arr = result.get('hourly') or {}
    times = arr.get('time') or []
    variables = ('temperature_2m', 'relative_humidity_2m', 'wind_speed_10m', 'precipitation')
    if not times or any(len(arr.get(v) or []) != len(times) for v in variables):
        raise ValueError('Deret data cuaca per jam tidak lengkap.')
    # Choose exact model hour closest to but not later than requested photo time.
    chosen = None
    for i, raw_time in enumerate(times):
        dt = datetime.fromisoformat(raw_time)
        if dt <= target.replace(tzinfo=None):
            chosen = i
        else:
            break
    if chosen is None:
        raise ValueError('Tidak ada data cuaca sebelum waktu foto.')
    if chosen < 23:
        raise ValueError('Data hujan 24 jam sebelum foto tidak lengkap.')
    if any(arr[v][chosen] is None for v in variables[:3]):
        raise ValueError('Parameter cuaca pada jam foto tidak lengkap.')
    rain = arr['precipitation'][chosen - 23: chosen + 1]
    if any(v is None for v in rain):
        raise ValueError('Data curah hujan selama 24 jam tidak lengkap.')
    weather = {'time': times[chosen],
               'temperature_2m': float(arr['temperature_2m'][chosen]),
               'relative_humidity_2m': float(arr['relative_humidity_2m'][chosen]),
               'wind_speed_10m': float(arr['wind_speed_10m'][chosen])}
    return weather, float(sum(max(0.0, float(mm)) for mm in rain))


def fetch_weather_for_photo(lat: float, lon: float, local_time: datetime, photo_timezone: str = "Asia/Jakarta", now_local: datetime | None = None):
    """Return (weather, rain24, source_label, timezone).

    A photo younger than 7 days uses Forecast API with past_days; older
    photos use historical forecast (since 2022) or historical reanalysis.
    No silent replacement with current conditions.
    """
    now_local = now_local or datetime.now(ZoneInfo(photo_timezone)).replace(tzinfo=None)
    local_time = local_time.replace(tzinfo=None)
    if local_time > now_local + timedelta(minutes=5):
        raise ValueError('Waktu foto tidak boleh berada di masa depan.')
    if local_time < datetime(1940, 1, 3):
        raise ValueError('Waktu pengamatan terlalu lama untuk dukungan API.')
    age = now_local - local_time
    common = {'latitude': round(lat, 6), 'longitude': round(lon, 6),
              'hourly': HOURLY, 'timezone': photo_timezone,
              'temperature_unit': 'celsius', 'wind_speed_unit': 'kmh',
              'precipitation_unit': 'mm'}
    if age < timedelta(days=6):
        url = FORECAST
        params = {**common, 'past_days': 7, 'forecast_days': 1}
        label = 'Prakiraan / arsip model terbaru (Open-Meteo Forecast API)'
    else:
        url = HISTORICAL_FORECAST if local_time.year >= 2022 else HISTORICAL_REANALYSIS
        params = {**common,
                  'start_date': (local_time.date() - timedelta(days=2)).isoformat(),
                  'end_date': local_time.date().isoformat()}
        label = ('Arsip model cuaca (Open-Meteo Historical Forecast API)'
                 if url == HISTORICAL_FORECAST else 'Reanalisis cuaca (Open-Meteo Historical Weather API)')
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    result = response.json()
    if result.get('error'):
        raise ValueError(str(result.get('reason', 'Open-Meteo menolak permintaan.')))
    weather, rain24 = _validate_hourly(result, local_time)
    return weather, rain24, label, str(result.get('timezone') or 'zona waktu lokasi')
