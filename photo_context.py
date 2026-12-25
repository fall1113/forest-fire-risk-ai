"""EXIF parsing and privacy-safe image export for Forest Fire Risk AI V8.

EXIF metadata is advisory: users must verify camera clocks, GPS and place.
"""
from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from PIL import Image, ImageOps

_EXIF_DATE = re.compile(r'^(\d{4}):(\d{2}):(\d{2}) (\d{2}):(\d{2}):(\d{2})$')
_OFFSET = re.compile(r'^([+-])(\d{2}):(\d{2})$')


@dataclass(frozen=True)
class PhotoMetadata:
    taken_at: datetime | None = None
    offset: str | None = None
    gps: tuple[float, float] | None = None
    date_field: str = 'Tidak tersedia'
    gps_field: str = 'Tidak tersedia'


def _as_float(v):
    try:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return float(v[0]) / float(v[1])
        return float(v)
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def _coordinate(value, ref, lat: bool):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    parts = [_as_float(x) for x in value]
    if any(x is None for x in parts):
        return None
    deg, minutes, seconds = parts
    result = deg + minutes / 60 + seconds / 3600
    ref_value = ref.decode('ascii', errors='ignore') if isinstance(ref, bytes) else str(ref)
    if ref_value.upper() in ('S', 'W'):
        result *= -1
    if (lat and -90 <= result <= 90) or (not lat and -180 <= result <= 180):
        return round(result, 7)
    return None


def parse_photo_metadata(content: bytes) -> PhotoMetadata:
    with Image.open(io.BytesIO(content)) as photo:
        exif = photo.getexif()
        try:
            camera_exif = exif.get_ifd(34665)
        except (AttributeError, KeyError, ValueError, TypeError):
            camera_exif = {}
        timestamp = None
        offset = None
        date_field = 'Tidak tersedia'
        for field, name in ((36867, 'DateTimeOriginal'), (36868, 'DateTimeDigitized'), (306, 'DateTime')):
            raw = camera_exif.get(field) or exif.get(field)
            if raw is None:
                continue
            match = _EXIF_DATE.match(str(raw).strip())
            if match:
                try:
                    timestamp = datetime(*map(int, match.groups()))
                    date_field = name
                    break
                except ValueError:
                    pass
        if timestamp:
            raw_offset = (camera_exif.get(36881) or camera_exif.get(36882)
                          or exif.get(36881) or exif.get(36882) or exif.get(36880))
            if raw_offset and _OFFSET.match(str(raw_offset).strip()):
                offset = str(raw_offset).strip()

        try:
            gps = exif.get_ifd(34853)
        except (AttributeError, KeyError, ValueError, TypeError):
            gps = {}
        coords = None
        gps_field = 'Tidak tersedia'
        if gps:
            latitude = _coordinate(gps.get(2), gps.get(1, 'N'), lat=True)
            longitude = _coordinate(gps.get(4), gps.get(3, 'E'), lat=False)
            if latitude is not None and longitude is not None:
                coords = (latitude, longitude)
                gps_field = 'EXIF GPS'
    return PhotoMetadata(timestamp, offset, coords, date_field, gps_field)


def sanitized_jpeg(content: bytes, max_dimension: int = 1600) -> bytes:
    """Remove all EXIF/GPS before cloud upload; keep upright RGB image only."""
    with Image.open(io.BytesIO(content)) as raw:
        img = ImageOps.exif_transpose(raw).convert('RGB')
        img.thumbnail((max_dimension, max_dimension))
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', optimize=True, quality=85)
        return buffer.getvalue()


def exif_local_datetime(meta: PhotoMetadata, local_tz_name: str) -> datetime | None:
    """Convert offset-aware EXIF to observation timezone if an offset is present."""
    if meta.taken_at is None:
        return None
    if meta.offset:
        m = _OFFSET.match(meta.offset)
        if m:
            sign = 1 if m.group(1) == '+' else -1
            offset = timedelta(hours=int(m.group(2)), minutes=int(m.group(3))) * sign
            try:
                from zoneinfo import ZoneInfo
                return meta.taken_at.replace(tzinfo=timezone(offset)).astimezone(ZoneInfo(local_tz_name)).replace(tzinfo=None)
            except (ValueError, KeyError):
                pass
    return meta.taken_at
