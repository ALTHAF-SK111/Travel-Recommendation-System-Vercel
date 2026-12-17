"""Image validation, OpenCV preprocessing, and SSRF-safe URL image ingestion."""

from __future__ import annotations

import ipaddress
import socket
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.datastructures import FileStorage

from config import Config
from modules.geolocation import extract_exif_gps_from_image


@dataclass
class ProcessedImageResult:
    """Metadata produced after validating and normalizing an input photo."""

    saved_path: Path
    relative_url: str
    width: int
    height: int
    exif_lat: float | None
    exif_lon: float | None
    quality_note: str


def _is_public_ip(ip_str: str) -> bool:
    """Return True only if IP is globally routable (blocks SSRF private/loopback targets)."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_image_url(url: str) -> tuple[bool, str | None]:
    """Validate URL scheme and verify resolved DNS addresses are public."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, "Only valid http or https image URLs are allowed."

    hostname = parsed.hostname
    if not hostname:
        return False, "Image URL is missing a hostname."

    if hostname.lower() in {"localhost", "127.0.0.1", "::1"}:
        return False, "Local or private network URLs are blocked for security."

    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        return False, "Could not resolve the image URL hostname."

    ips = {entry[4][0] for entry in addr_info if entry[4]}
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        return False, "Requests to private or internal IP addresses are blocked."

    return True, None


def _finalize_image_bytes(
    raw_bytes: bytes,
    upload_folder: Path,
    extension_hint: str = ".jpg",
) -> tuple[ProcessedImageResult | None, str | None]:
    """Verify image structure via Pillow & OpenCV, extract EXIF GPS, and save safely."""
    if not raw_bytes:
        return None, "Uploaded file is empty."
    if len(raw_bytes) > Config.MAX_CONTENT_LENGTH:
        return None, "Image exceeds the 10 MB file size limit."

    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(BytesIO(raw_bytes)) as img:
            exif_lat, exif_lon = extract_exif_gps_from_image(img)
            normalized = ImageOps.exif_transpose(img).convert("RGB")
            width, height = normalized.size
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "File is not a valid supported image."

    if width < 32 or height < 32:
        return None, "Image dimensions are too small for landmark analysis."

    np_buf = np.array(normalized, dtype=np.uint8)
    bgr = cv2.cvtColor(np_buf, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())

    max_dim = 1280
    if max(width, height) > max_dim:
        scale = max_dim / max(width, height)
        new_w, new_h = int(width * scale), int(height * scale)
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        width, height = new_w, new_h

    upload_folder.mkdir(parents=True, exist_ok=True)
    safe_ext = extension_hint.lower() if extension_hint.lower() in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"
    filename = f"{uuid.uuid4().hex}{safe_ext}"
    dest_path = upload_folder / filename

    if not cv2.imwrite(str(dest_path), bgr):
        return None, "Failed to write processed image to disk."

    notes = []
    if blur_score < 25.0:
        notes.append("slightly soft focus")
    if mean_brightness < 45.0:
        notes.append("low-light photo")
    quality_note = ", ".join(notes) if notes else "good visual clarity"

    return (
        ProcessedImageResult(
            saved_path=dest_path,
            relative_url=f"/static/uploads/{filename}",
            width=width,
            height=height,
            exif_lat=exif_lat,
            exif_lon=exif_lon,
            quality_note=quality_note,
        ),
        None,
    )


def validate_and_save_upload(
    file_storage: FileStorage | None,
    upload_folder: Path | None = None,
) -> tuple[ProcessedImageResult | None, str | None]:
    """Validate an uploaded FileStorage object and save a normalized copy."""
    if not file_storage or not file_storage.filename:
        return None, "Please select an image file to upload."

    ext = Path(file_storage.filename).suffix.lower().lstrip(".")
    if ext not in Config.ALLOWED_EXTENSIONS:
        return None, f"Unsupported format '.{ext}'. Allowed: JPG, PNG, WEBP."

    raw_bytes = file_storage.read(Config.MAX_CONTENT_LENGTH + 1)
    if len(raw_bytes) > Config.MAX_CONTENT_LENGTH:
        return None, "Image exceeds the 10 MB file size limit."

    return _finalize_image_bytes(raw_bytes, upload_folder or Config.UPLOAD_FOLDER, f".{ext}")


def validate_and_fetch_image_url(
    image_url: str,
    upload_folder: Path | None = None,
) -> tuple[ProcessedImageResult | None, str | None]:
    """Safely download a public image URL (blocking SSRF) and preprocess it."""
    ok, err = validate_public_image_url(image_url)
    if not ok:
        return None, err

    try:
        resp = requests.get(
            image_url.strip(),
            timeout=8,
            stream=True,
            allow_redirects=False,
            headers={"User-Agent": "TravelCompanionBot/1.0"},
        )
    except requests.RequestException:
        return None, "Unable to fetch the image from the provided URL."

    if 300 <= resp.status_code < 400:
        return None, "Redirecting image URLs are not permitted for security reasons."
    if resp.status_code != 200:
        return None, f"Image URL returned HTTP {resp.status_code}."

    content_type = resp.headers.get("Content-Type", "").lower()
    if content_type and not content_type.startswith("image/"):
        return None, "Provided URL does not point to an image resource."

    chunks = []
    total = 0
    for chunk in resp.iter_content(chunk_size=65536):
        if chunk:
            total += len(chunk)
            if total > Config.MAX_CONTENT_LENGTH:
                return None, "Remote image exceeds the 10 MB limit."
            chunks.append(chunk)

    ext = Path(urlparse(image_url).path).suffix or ".jpg"
    return _finalize_image_bytes(b"".join(chunks), upload_folder or Config.UPLOAD_FOLDER, ext)