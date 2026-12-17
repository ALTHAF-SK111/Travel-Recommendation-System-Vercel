"""EXIF GPS extraction and Haversine geospatial distance utilities."""

from __future__ import annotations

import math
from typing import Iterable

from PIL import ExifTags, Image

GPS_IFD_TAG = 0x8825


def _rational_to_float(value) -> float:
    """Convert EXIF rational or numeric values to float."""
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        return float(value.numerator) / float(value.denominator)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        num, den = value
        return float(num) / float(den)
    return float(value)


def _dms_to_decimal(dms: Iterable, ref: str) -> float | None:
    """Convert GPS Degrees-Minutes-Seconds tuple and hemisphere ref to signed decimal."""
    parts = list(dms)
    if len(parts) != 3:
        return None
    deg = _rational_to_float(parts[0])
    minutes = _rational_to_float(parts[1])
    seconds = _rational_to_float(parts[2])
    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    if not (0 <= minutes < 60 and 0 <= seconds < 60 and deg >= 0):
        return None
    if ref and ref.upper() in {"S", "W"}:
        decimal = -decimal
    return round(decimal, 6)


def extract_exif_gps_from_image(img: Image.Image) -> tuple[float | None, float | None]:
    """Extract decimal (latitude, longitude) from an open PIL Image if EXIF GPS exists."""
    try:
        exif = img.getexif()
        if not exif:
            return None, None
        gps_ifd = exif.get_ifd(GPS_IFD_TAG)
        if not gps_ifd:
            return None, None

        decoded = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat_vals = decoded.get("GPSLatitude")
        lat_ref = decoded.get("GPSLatitudeRef")
        lon_vals = decoded.get("GPSLongitude")
        lon_ref = decoded.get("GPSLongitudeRef")

        if not (lat_vals and lat_ref and lon_vals and lon_ref):
            return None, None

        if str(lat_ref).upper() not in {"N", "S"} or str(lon_ref).upper() not in {
            "E",
            "W",
        }:
            return None
        lat = _dms_to_decimal(lat_vals, str(lat_ref))
        lon = _dms_to_decimal(lon_vals, str(lon_ref))
        if lat is None or lon is None:
            return None, None
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return None, None
        return lat, lon
    except Exception:
        return None, None


def extract_exif_gps(image_path: str) -> tuple[float | None, float | None]:
    """Open an image file and extract EXIF GPS coordinates when present."""
    with Image.open(image_path) as img:
        return extract_exif_gps_from_image(img)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two coordinates in kilometers."""
    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    )
    a = min(1.0, max(0.0, a))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(r * c, 2)