"""Smart Camera: portable capture package with timestamp, EXIF GPS, and manifest.

The timestamp is recorded by the Streamlit server when the camera image is
first received, not a cryptographically verified camera shutter timestamp.
Captured GPS is the last location consented to in the browser, or an explicitly
selected map/manual point. Location and timestamps remain user-verifiable.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw, ImageFont, ImageOps, TiffImagePlugin

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_ZIP_BYTES = 18 * 1024 * 1024
MAX_IMAGE_PIXELS = 36_000_000
SCHEMA_VERSION = 1
PHOTO_FILE = 'foto_asli_exif.jpg'
STAMPED_FILE = 'foto_timestamp.jpg'
MANIFEST_FILE = 'manifest.json'
ALLOWED_ZONES = ('Asia/Jakarta','Asia/Makassar','Asia/Jayapura','UTC')


def _validate_geo(lat, lon):
    try:
        lat, lon = float(lat), float(lon)
    except (ValueError, TypeError) as exc:
        raise ValueError('Koordinat tidak valid.') from exc
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('Koordinat berada di luar batas latitude/longitude.')
    return round(lat, 7), round(lon, 7)


def parse_utc(raw):
    try:
        dt = datetime.fromisoformat(str(raw).replace('Z','+00:00'))
    except (TypeError,ValueError) as exc:
        raise ValueError('Timestamp pengambilan dalam paket tidak valid.') from exc
    if dt.tzinfo is None:
        raise ValueError('Timestamp paket harus menggunakan offset UTC.')
    dt = dt.astimezone(timezone.utc)
    if dt > datetime.now(timezone.utc) + timedelta(minutes=5):
        raise ValueError('Timestamp paket berada di masa depan.')
    if dt.year < 1940:
        raise ValueError('Tanggal foto tidak didukung sistem.')
    return dt


def _dms(value):
    v = abs(float(value))
    deg = int(v)
    minute_float = (v - deg) * 60
    minutes = int(minute_float)
    seconds_10000 = round((minute_float - minutes)*60*10000)
    if seconds_10000 >= 600000:
        seconds_10000 -= 600000; minutes += 1
    if minutes >= 60:
        minutes -= 60; deg += 1
    return (TiffImagePlugin.IFDRational(deg,1),
            TiffImagePlugin.IFDRational(minutes,1),
            TiffImagePlugin.IFDRational(seconds_10000,10000))


def _exif(captured_utc, photo_timezone, latitude, longitude):
    local = captured_utc.astimezone(ZoneInfo(photo_timezone))
    exif = Image.Exif()
    exif[306] = local.strftime('%Y:%m:%d %H:%M:%S')
    exif[36867] = local.strftime('%Y:%m:%d %H:%M:%S')
    exif[36881] = local.strftime('%z')[:3]+':'+local.strftime('%z')[3:]
    exif[305] = 'Forest Fire Risk AI Smart Camera - timestamp server receipt'
    exif[34853] = {
        1: 'N' if latitude >= 0 else 'S', 2: _dms(latitude),
        3: 'E' if longitude >= 0 else 'W', 4: _dms(longitude),
        7: (TiffImagePlugin.IFDRational(captured_utc.hour,1),
            TiffImagePlugin.IFDRational(captured_utc.minute,1),
            TiffImagePlugin.IFDRational(captured_utc.second,1)),
        29: captured_utc.strftime('%Y:%m:%d')
    }
    return exif


def _load_picture(image_bytes):
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError('Ukuran gambar maksimal 10 MB.')
    with Image.open(io.BytesIO(image_bytes)) as photo:
        if photo.width * photo.height > MAX_IMAGE_PIXELS:
            raise ValueError('Resolusi gambar terlalu besar.')
        return ImageOps.exif_transpose(photo).convert('RGB')


def _jpeg_with_exif(image, exif):
    out=io.BytesIO()
    image.save(out, format='JPEG', quality=91, optimize=True, exif=exif)
    result=out.getvalue()
    if len(result)>MAX_IMAGE_BYTES:
        raise ValueError('JPEG hasil pengambilan melebihi 10 MB.')
    return result


def _load_font(size):
    for path in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                 'C:/Windows/Fonts/arial.ttf', 'C:/Windows/Fonts/segoeui.ttf'):
        if Path(path).exists():
            try: return ImageFont.truetype(path, size)
            except OSError: pass
    return ImageFont.load_default()


def _draw_overlay(photo, manifest):
    img = photo.copy()
    if img.width < 900:
        factor = 900 / max(img.width,1)
        img = img.resize((900,round(img.height * factor)))
    scale = max(1, min(img.width, img.height) // 580)
    font = _load_font(15 * scale)
    pad = 12 * scale
    dt = parse_utc(manifest['captured_at_utc']).astimezone(ZoneInfo(manifest['photo_timezone']))
    labels = [
        f"Forest Fire Risk AI | {dt.strftime('%d-%m-%Y %H:%M:%S')} ({manifest['photo_timezone']})",
        f"GPS/lokasi: {manifest['latitude']:.7f}, {manifest['longitude']:.7f}",
        'Waktu: diterima server | Lokasi: dikonfirmasi pengguna'
    ]
    probe=ImageDraw.Draw(img)
    line_h = max(probe.textbbox((0,0),'Ag',font=font)[3]+5*scale,18*scale)
    height = 3*line_h + pad*2
    img_rgba=img.convert('RGBA')
    overlay=Image.new('RGBA',img.size,(0,0,0,0))
    paint=ImageDraw.Draw(overlay)
    paint.rectangle((0,img.height-height,img.width,img.height),fill=(0,0,0,184))
    for i,line in enumerate(labels):
        paint.text((pad,img.height-height+pad+i*line_h),line,font=font,fill='white')
    return Image.alpha_composite(img_rgba,overlay).convert('RGB')


def capture_package(image_bytes, *, latitude, longitude, captured_at_utc=None,
                    photo_timezone='Asia/Jakarta', location_source='', gps_accuracy_m=None,
                    weather=None, rain24_mm=None, weather_source=None, weather_time=None):
    """Return (ZIP bytes, manifest, JPEG original with EXIF).

    All data is user-controlled context, not proof of a fire event or location.
    """
    if photo_timezone not in ALLOWED_ZONES:
        raise ValueError('Zona waktu tidak didukung.')
    lat,lon=_validate_geo(latitude,longitude)
    captured = parse_utc(captured_at_utc) if captured_at_utc else datetime.now(timezone.utc)
    photo=_load_picture(image_bytes)
    # EXIF is added to the unannotated image; model classification must use this one.
    exif = _exif(captured,photo_timezone,lat,lon)
    original=_jpeg_with_exif(photo,exif)
    weather_dict=None
    if weather is not None and rain24_mm is not None:
        weather_dict={
            'temperature_2m': float(weather['temperature_2m']),
            'relative_humidity_2m': float(weather['relative_humidity_2m']),
            'wind_speed_10m': float(weather['wind_speed_10m']),
            'rain_24h_mm': float(rain24_mm),
            'weather_time': str(weather_time or weather.get('time','')),
            'weather_source': str(weather_source or 'Open-Meteo'),
        }
    accuracy = None if gps_accuracy_m is None else float(gps_accuracy_m)
    if accuracy is not None and (not math.isfinite(accuracy) or accuracy<0):
        accuracy = None
    manifest={
        'schema_version': SCHEMA_VERSION,
        'capture_type': 'streamlit_camera_server_receipt',
        'captured_at_utc': captured.isoformat().replace('+00:00','Z'),
        'photo_timezone':photo_timezone,
        'latitude':lat,'longitude':lon,
        'location_source':str(location_source)[:180],
        'gps_accuracy_m':accuracy,
        'weather_snapshot':weather_dict,
        'photo_sha256':hashlib.sha256(original).hexdigest(),
        'photo_file':PHOTO_FILE,
        'disclaimer':'Timestamp tercatat saat server menerima foto, bukan jaminan waktu rana kamera. Lokasi bergantung izin/perangkat/pilihan pengguna; metadata dapat diedit.'
    }
    stamped=_jpeg_with_exif(_draw_overlay(photo,manifest),exif)
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as zf:
        zf.writestr(PHOTO_FILE,original)
        zf.writestr(STAMPED_FILE,stamped)
        zf.writestr(MANIFEST_FILE,json.dumps(manifest,ensure_ascii=False,indent=2))
        zf.writestr('PETUNJUK.txt',
            'Unggah seluruh ZIP ke menu Smart Camera > Paket Foto untuk memuat waktu, GPS, dan cuaca.\n'
            'Gunakan foto_asli_exif.jpg untuk CNN; foto_timestamp.jpg hanya untuk dokumentasi.\n'
            'Paket memuat koordinat pribadi. Foto dan metadata dapat diedit, perlu verifikasi petugas.\n')
    return output.getvalue(),manifest,original


def verify_photo_manifest(original,manifest):
    if not isinstance(manifest,dict) or manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Versi metadata Smart Camera tidak didukung.')
    if manifest.get('photo_file') != PHOTO_FILE or hashlib.sha256(original).hexdigest()!=manifest.get('photo_sha256'):
        raise ValueError('Checksum foto tidak cocok dengan metadata.')
    parse_utc(manifest.get('captured_at_utc'))
    if manifest.get('photo_timezone') not in ALLOWED_ZONES:
        raise ValueError('Zona waktu paket tidak didukung.')
    lat,lon=_validate_geo(manifest.get('latitude'),manifest.get('longitude'))
    manifest['latitude'],manifest['longitude']=lat,lon
    _load_picture(original)
    snap=manifest.get('weather_snapshot')
    if snap is not None:
        if not isinstance(snap,dict): raise ValueError('Snapshot cuaca tidak valid.')
        for key in ('temperature_2m','relative_humidity_2m','wind_speed_10m','rain_24h_mm'):
            try: v=float(snap[key])
            except (KeyError,TypeError,ValueError) as exc: raise ValueError('Snapshot cuaca tidak lengkap.') from exc
            if not math.isfinite(v): raise ValueError('Snapshot cuaca tidak valid.')
            lo,hi={'temperature_2m':(-110,85),'relative_humidity_2m':(0,100),
                   'wind_speed_10m':(0,500),'rain_24h_mm':(0,2000)}[key]
            if not lo<=v<=hi: raise ValueError('Rentang parameter snapshot cuaca tidak valid.')
            snap[key]=v
    return True


def read_capture_package(data):
    """Validate ZIP and return (original_image_jpeg, manifest), without extracting files."""
    if not isinstance(data,bytes) or len(data)>MAX_ZIP_BYTES:
        raise ValueError('Ukuran paket ZIP tidak valid (maksimal 18 MB).')
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = {i.filename:i for i in zf.infolist()}
            if MANIFEST_FILE not in infos or PHOTO_FILE not in infos:
                raise ValueError('Paket tidak memiliki manifest dan foto asli Smart Camera.')
            if infos[MANIFEST_FILE].file_size>100_000 or infos[PHOTO_FILE].file_size>MAX_IMAGE_BYTES:
                raise ValueError('Isi paket melampaui batas ukuran.')
            if len(infos)>10:
                raise ValueError('Terlalu banyak berkas dalam paket.')
            manifest=json.loads(zf.read(MANIFEST_FILE).decode('utf-8'))
            original=zf.read(PHOTO_FILE)
    except (zipfile.BadZipFile,UnicodeDecodeError,json.JSONDecodeError,KeyError) as exc:
        raise ValueError('Paket Smart Camera tidak valid.') from exc
    verify_photo_manifest(original,manifest)
    return original,manifest
