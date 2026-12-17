"""Hybrid Worldwide Gemini Vision AI Recognition, Verified Online Lookup, and India DB Matching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from config import Config
from database.models import Destination, NearbySpot
from modules.geolocation import haversine_km
from modules.place_enrichment import enrich_location_bundle

logger = logging.getLogger("bharatlens.ai_recognition")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

HTTP_HEADERS = {"User-Agent": "BharatLensTravelResearch/3.0 (verified-location-lookup)"}

_STATE_LOCK = threading.Lock()
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_HTTP_CACHE: dict[str, tuple[float, Any]] = {}
_CACHE_TTL_SECONDS = 900.0

_MIME_BY_SUFFIX = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

_STOP_WORDS = {
    "the", "of", "in", "at", "and", "temple", "fort", "palace", "lake",
    "beach", "falls", "waterfall", "waterfalls", "hill", "hills", "valley",
    "park", "national", "wildlife", "sanctuary", "museum", "cave", "caves",
    "island", "india", "sri", "shri", "raja", "mahal",
}

_STATE_ALIASES = {
    "nct of delhi": "delhi",
    "new delhi": "delhi",
    "jammu and kashmir": "jammu & kashmir",
    "orissa": "odisha",
    "pondicherry": "puducherry",
    "uttaranchal": "uttarakhand",
}

_NON_TOURISM_RE = re.compile(
    r"\b(university|college|school|vidyalaya|vishwavidyalaya|mahavidyalaya|polytechnic|"
    r"institute of technology|engineering college|medical college|academy|iit|nit|iiit|iim|"
    r"cheruvu|kunta|pukur|bandh|tekdi|bigha|anicut|check\s*dam|bund|talao|housing board|"
    r"gram panchayat|ward no|sub-district|tehsil|taluka|mandal)\b",
    re.IGNORECASE,
)

_GEMINI_SYSTEM_INSTRUCTION = """
You are an evidence-based geographical image recognition model.

Identify the actual real-world location depicted in the uploaded image.

Analyze distinctive landmarks, architectural characteristics (such as Dravidian stepped vimana towers vs. Rajput chhatris vs. Mughal domes), geographical features, readable text/signboards, and available metadata.

Consider geographical locations worldwide. Do not restrict recognition to destinations available in the application's database.

Database availability is not evidence of geographical identity.

Never substitute a visually unrelated location for an unavailable destination.

Never fabricate landmark names, geographical information, GPS coordinates or verification results.

If the image depicts the Statue of Liberty, identify it as the Statue of Liberty in New York, USA, regardless of whether the application's database contains that destination.

Do not predict exact locations from ordinary buildings, generic streets, unmarked landscapes, people, food, indoor scenes, or blank/solid-color images without sufficient geographical evidence; in such cases return uncertain=true and confidence <= 0.15.

If you are not sure between regional monuments, return uncertain=true or lower confidence (< 0.65) and include up to 3 plausible candidates in "candidates" rather than guessing one with false certainty.

If sufficient evidence is unavailable, return an unidentified or uncertain result using the supported response format.

Prioritize correct identification over generating a destination.

Return ONLY valid JSON matching the application's required schema.
""".strip()


@dataclass
class RecognitionCandidate:
    """A candidate Indian destination matched after worldwide Gemini recognition."""

    destination: Destination
    visual_score: float
    geo_score: float
    combined_confidence: float
    distance_km: float | None


@dataclass
class RecognitionResult:
    """Full output from the hybrid recognition pipeline (backward compatible + structured metadata)."""

    candidates: list[RecognitionCandidate]
    best_destination: Destination | None
    confidence_score: float
    model_used: str
    needs_clarification: bool
    notes: str
    # Structured recognition & dynamic verification fields
    recognition_status: str = "UNIDENTIFIED"
    landmark_name: str | None = None
    city: str | None = None
    district: str | None = None
    state: str | None = None
    country: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    visual_confidence: float = 0.0
    db_match_confidence: float | None = None
    verification_status: str = "UNVERIFIED"
    info_source: str = ""
    description: str = ""
    official_url: str = ""
    place_image_url: str = ""
    plausible_destination_ids: list[int] = field(default_factory=list)
    dynamic_nearby_spots: list[dict[str, Any]] = field(default_factory=list)
    dynamic_hotels: list[dict[str, Any]] = field(default_factory=list)
    dynamic_transit: list[dict[str, Any]] = field(default_factory=list)
    dynamic_transport: dict[str, Any] = field(default_factory=dict)


def _keyword_hint_boost(dest: Destination, scene_hint: str) -> float:
    """Compute lexical match score when user provides an optional place/scene hint."""
    hint = scene_hint.strip().lower()
    if not hint:
        return 0.0
    tokens = {t for t in hint.replace(",", " ").split() if len(t) >= 2}
    if not tokens:
        return 0.0
    haystack = f"{dest.name} {dest.state} {dest.region} {dest.category} {dest.description}".lower()
    matches = sum(1 for tok in tokens if tok in haystack)
    return min(1.0, matches / max(1, len(tokens)))


def _cache_get(key: str) -> tuple[bool, Any]:
    now = time.monotonic()
    with _STATE_LOCK:
        item = _HTTP_CACHE.get(key)
        if item and item[0] > now:
            return True, item[1]
    return False, None


def _cache_set(key: str, value: Any) -> None:
    with _STATE_LOCK:
        if len(_HTTP_CACHE) > 300:
            _HTTP_CACHE.clear()
        _HTTP_CACHE[key] = (time.monotonic() + _CACHE_TTL_SECONDS, value)


def _get_gemini_api_key() -> str:
    return (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or getattr(Config, "GEMINI_API_KEY", "")
        or ""
    ).strip()


def _get_gemini_models() -> list[str]:
    primary = (
        os.environ.get("GEMINI_VISION_MODEL")
        or os.environ.get("GEMINI_MODEL")
        or getattr(Config, "GEMINI_MODEL", "gemini-3-flash-preview")
    ).strip()
    candidates = [primary, "gemini-3-flash-preview", "gemini-3.5-flash-lite"]
    now = time.monotonic()
    with _STATE_LOCK:
        active = [m for m in candidates if m and _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now]
        ordered = active if active else list(candidates)
    seen: list[str] = []
    for m in ordered:
        if m and m not in seen:
            seen.append(m)
    return seen


def _mark_model_cooldown(model_name: str, err_text: str) -> None:
    low = (err_text or "").lower()
    if "429" in low or "resource_exhausted" in low or "quota" in low:
        ttl = 180.0
    elif "503" in low or "unavailable" in low:
        ttl = 60.0
    elif "404" in low or "not_found" in low or "no longer available" in low:
        ttl = 3600.0
    else:
        return
    with _STATE_LOCK:
        _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + ttl


def _extract_json_payload(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    else:
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last > first:
            text = text[first : last + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _normalize_text(val: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (val or "").lower()).strip()


def _normalize_state(val: str | None) -> str:
    norm = _normalize_text(val)
    return _STATE_ALIASES.get(norm, norm)


def _is_indian_country(country: str | None, is_india_flag: Any) -> bool:
    norm = _normalize_text(country)
    if norm:
        return norm in {"india", "in", "republic of india", "bharat"}
    if isinstance(is_india_flag, bool):
        return is_india_flag
    return False


def _meaningful_tokens(val: str | None) -> set[str]:
    return {
        t
        for t in _normalize_text(val).split()
        if len(t) >= 3 and t not in _STOP_WORDS
    }


# ---------------------------------------------------------------------------
# Recovered Dynamic Geographical & Tourism Lookup Helpers (Nominatim, Photon, Wikipedia, Wikidata, Wikivoyage)
# ---------------------------------------------------------------------------

def _geocode_nominatim(query: str, timeout_s: float = 3.5) -> dict[str, Any] | None:
    """Forward geocode via OpenStreetMap Nominatim returning verified address, state, country & coords."""
    clean = re.sub(r"\s*\([^)]*\)", "", (query or "")).strip()
    if not clean:
        return None
    cache_key = f"nom_fwd:{clean.lower()}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    out: dict[str, Any] | None = None
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": clean, "format": "json", "addressdetails": 1, "limit": 1},
            headers=HTTP_HEADERS,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            rows = resp.json()
            if rows:
                row = rows[0]
                addr = row.get("address") or {}
                osm_id = row.get("osm_id", "")
                osm_type = str(row.get("osm_type", "node"))
                out = {
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "display_name": str(row.get("display_name") or ""),
                    "city": addr.get("city") or addr.get("town") or addr.get("village") or addr.get("suburb"),
                    "district": addr.get("state_district") or addr.get("county"),
                    "state": addr.get("state"),
                    "country": addr.get("country"),
                    "osm_url": f"https://www.openstreetmap.org/{osm_type}/{osm_id}" if osm_id else "",
                }
    except Exception:
        out = None
    _cache_set(cache_key, out)
    return out


def _reverse_geocode_nominatim(lat: float, lon: float, timeout_s: float = 3.5) -> dict[str, Any] | None:
    """Reverse geocode coordinates via OpenStreetMap Nominatim."""
    cache_key = f"nom_rev:{lat:.4f},{lon:.4f}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    out: dict[str, Any] | None = None
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lon, "format": "json", "addressdetails": 1},
            headers=HTTP_HEADERS,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            data = resp.json()
            addr = data.get("address") or {}
            out = {
                "display_name": data.get("display_name"),
                "city": addr.get("city") or addr.get("town") or addr.get("village") or addr.get("suburb"),
                "district": addr.get("state_district") or addr.get("county"),
                "state": addr.get("state"),
                "country": addr.get("country"),
            }
    except Exception:
        out = None
    _cache_set(cache_key, out)
    return out


def _fetch_wikipedia_page_info(query: str, timeout_s: float = 3.5) -> tuple[str, str, str]:
    clean = re.sub(r"\s*\([^)]*\)", "", (query or "")).strip()
    if not clean:
        return "", "", ""
    cache_key = f"wiki_info:{clean.lower()}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    res = ("", "", "")
    try:
        search_resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": clean, "srlimit": 1, "format": "json"},
            headers=HTTP_HEADERS,
            timeout=timeout_s,
        )
        if search_resp.status_code == 200:
            hits = search_resp.json().get("query", {}).get("search", [])
            if hits:
                title = str(hits[0]["title"])
                slug = requests.utils.quote(title.replace(" ", "_"))
                article_url = f"https://en.wikipedia.org/wiki/{slug}"
                extract = ""
                summary_resp = requests.get(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
                    headers=HTTP_HEADERS,
                    timeout=timeout_s,
                )
                if summary_resp.status_code == 200:
                    extract = str(summary_resp.json().get("extract") or "").strip()
                res = (title, article_url, extract)
    except requests.RequestException:
        res = ("", "", "")
    _cache_set(cache_key, res)
    return res


def _fetch_wikidata_entity(query: str, timeout_s: float = 3.5) -> tuple[str, str, str]:
    clean = re.sub(r"\s*\([^)]*\)", "", (query or "")).strip()
    if not clean:
        return "", "", ""
    cache_key = f"wikidata:{clean.lower()}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    res = ("", "", "")
    try:
        resp = requests.get(
            "https://www.wikidata.org/w/api.php",
            params={"action": "wbsearchentities", "search": clean, "language": "en", "format": "json", "limit": 1},
            headers=HTTP_HEADERS,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            items = resp.json().get("search", [])
            if items:
                qid = str(items[0].get("id") or "")
                desc = str(items[0].get("description") or "").strip()
                if qid:
                    res = (qid, f"https://www.wikidata.org/wiki/{qid}", desc)
    except requests.RequestException:
        res = ("", "", "")
    _cache_set(cache_key, res)
    return res


def _fetch_wikivoyage_guide(city_or_place: str, timeout_s: float = 3.0) -> tuple[str, str]:
    clean = (city_or_place or "").strip()
    if not clean:
        return "", ""
    cache_key = f"wikivoyage:{clean.lower()}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    res = ("", "")
    try:
        resp = requests.get(
            "https://en.wikivoyage.org/w/api.php",
            params={"action": "opensearch", "search": clean, "limit": 1, "namespace": 0, "format": "json"},
            headers=HTTP_HEADERS,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and len(data) >= 4 and data[1]:
                res = (f"Wikivoyage: {data[1][0]}", str(data[3][0]))
    except requests.RequestException:
        res = ("", "")
    _cache_set(cache_key, res)
    return res


def _fetch_wikimedia_thumbnail(query: str, timeout_s: float = 3.0) -> str:
    clean = re.sub(r"\s*\([^)]*\)", "", (query or "")).strip()
    if not clean:
        return ""
    cache_key = f"wikithumb:{clean.lower()}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    src_out = ""
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": clean,
                "gsrlimit": 2,
                "prop": "pageimages",
                "piprop": "thumbnail",
                "pithumbsize": 720,
                "format": "json",
            },
            headers=HTTP_HEADERS,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            pages = resp.json().get("query", {}).get("pages", {})
            for page in sorted(pages.values(), key=lambda p: p.get("index", 99)):
                src = page.get("thumbnail", {}).get("source", "")
                low = src.lower().split("?")[0]
                if src and low.endswith((".jpg", ".jpeg", ".png", ".webp")) and "logo" not in low and "map" not in low:
                    src_out = src
                    break
    except requests.RequestException:
        src_out = ""
    _cache_set(cache_key, src_out)
    return src_out


def _fetch_wikipedia_geosearch(lat: float, lon: float, timeout_s: float = 3.5) -> list[dict[str, Any]]:
    cache_key = f"wikigeo:{lat:.3f},{lon:.3f}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    items: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "geosearch", "gscoord": f"{lat}|{lon}", "gsradius": 10000, "gslimit": 12, "format": "json"},
            headers=HTTP_HEADERS,
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            for x in resp.json().get("query", {}).get("geosearch", []):
                title = str(x.get("title") or "").strip()
                if title:
                    items.append(
                        {
                            "title": title,
                            "lat": float(x["lat"]),
                            "lon": float(x["lon"]),
                            "dist_km": round(float(x.get("dist", 0.0)) / 1000.0, 1),
                        }
                    )
    except requests.RequestException:
        items = []
    _cache_set(cache_key, items)
    return items


def _verify_place_online(name: str, location_hint: str = "", timeout_s: float = 3.5) -> dict[str, Any]:
    """Verify a recognized location via OpenStreetMap Nominatim, Wikipedia, Wikidata, and Wikivoyage."""
    clean_name = re.sub(r"\s*\([^)]*\)", "", (name or "")).strip()
    if not clean_name:
        return {"verified": False, "geo": None, "wiki_title": "", "wiki_url": "", "wiki_extract": "", "wikidata_url": "", "wikivoyage_url": "", "thumb": ""}

    query = f"{clean_name}, {location_hint}".strip(", ")
    with ThreadPoolExecutor(max_workers=5) as pool:
        geo_fut = pool.submit(_geocode_nominatim, query, timeout_s)
        wiki_fut = pool.submit(_fetch_wikipedia_page_info, query, timeout_s)
        wd_fut = pool.submit(_fetch_wikidata_entity, clean_name, timeout_s)
        wv_fut = pool.submit(_fetch_wikivoyage_guide, location_hint.split(",")[0].strip() or clean_name, timeout_s)
        thumb_fut = pool.submit(_fetch_wikimedia_thumbnail, clean_name, timeout_s)

        geo = geo_fut.result()
        wiki_title, wiki_url, wiki_extract = wiki_fut.result()
        _wd_id, wd_url, wd_desc = wd_fut.result()
        _wv_title, wv_url = wv_fut.result()
        thumb = thumb_fut.result()

    if geo is None and location_hint:
        geo = _geocode_nominatim(clean_name, timeout_s)
    if not wiki_title:
        wiki_title, wiki_url, wiki_extract = _fetch_wikipedia_page_info(clean_name, timeout_s)

    if wiki_title:
        cand_tokens = {t for t in re.findall(r"[a-z0-9]+", clean_name.lower()) if len(t) >= 3}
        wiki_tokens = set(re.findall(r"[a-z0-9]+", wiki_title.lower()))
        if cand_tokens and not (cand_tokens & wiki_tokens):
            wiki_title, wiki_url, wiki_extract = "", "", ""

    return {
        "verified": bool(geo or wiki_url or wd_url),
        "geo": geo,
        "wiki_title": wiki_title,
        "wiki_url": wiki_url,
        "wiki_extract": wiki_extract or wd_desc,
        "wikidata_url": wd_url,
        "wikivoyage_url": wv_url,
        "thumb": thumb,
    }


def _fetch_dynamic_nearby_pois(place_name: str, city: str, lat: float, lon: float) -> dict[str, list[dict[str, Any]]]:
    """Fetch verified nearby attractions (Wikipedia Geosearch) and hotels/transit (OSM Photon)."""
    out: dict[str, list[dict[str, Any]]] = {"attractions": [], "hotels": [], "transit": []}
    if abs(lat) < 1e-5 and abs(lon) < 1e-5:
        return out

    area = (city or place_name).strip()
    clean_self = _normalize_text(place_name)

    def _photon_search(query: str, osm_tag: str, max_km: float) -> list[dict[str, Any]]:
        cache_key = f"photon:{osm_tag}:{lat:.3f},{lon:.3f}"
        hit, cached = _cache_get(cache_key)
        if hit:
            return cached
        items: list[dict[str, Any]] = []
        try:
            r = requests.get(
                "https://photon.komoot.io/api/",
                params={"q": query, "lat": lat, "lon": lon, "osm_tag": osm_tag, "limit": 8},
                headers=HTTP_HEADERS,
                timeout=3.0,
            )
            if r.status_code == 200:
                seen: set[str] = set()
                for feat in r.json().get("features", []):
                    props = feat.get("properties") or {}
                    coords = (feat.get("geometry") or {}).get("coordinates") or []
                    if len(coords) < 2:
                        continue
                    p_name = str(props.get("name") or "").strip()
                    if not p_name or p_name.lower() in seen or _NON_TOURISM_RE.search(p_name):
                        continue
                    p_lon, p_lat = float(coords[0]), float(coords[1])
                    dist = haversine_km(lat, lon, p_lat, p_lon)
                    if dist <= max_km:
                        seen.add(p_name.lower())
                        addr_parts = [props.get("street"), props.get("district"), props.get("city") or area]
                        items.append(
                            {
                                "name": p_name,
                                "lat": p_lat,
                                "lon": p_lon,
                                "distance_km": round(dist, 1),
                                "address": ", ".join(str(x) for x in addr_parts if x),
                            }
                        )
        except Exception:
            items = []
        items = items[:5]
        _cache_set(cache_key, items)
        return items

    with ThreadPoolExecutor(max_workers=4) as pool:
        wiki_fut = pool.submit(_fetch_wikipedia_geosearch, lat, lon, 3.5)
        hotel_fut = pool.submit(_photon_search, area, "tourism:hotel", 25.0)
        rail_fut = pool.submit(_photon_search, area, "railway:station", 30.0)
        bus_fut = pool.submit(_photon_search, area, "amenity:bus_station", 30.0)

        seen_attr: set[str] = set()
        for w in wiki_fut.result():
            t_norm = _normalize_text(w["title"])
            if not t_norm or t_norm in seen_attr or (clean_self and (clean_self in t_norm or t_norm in clean_self)):
                continue
            if _NON_TOURISM_RE.search(w["title"]):
                continue
            if any(bad in t_norm for bad in ("list of", "election", "constituency", "district", "demographics")):
                continue
            seen_attr.add(t_norm)
            out["attractions"].append(
                {
                    "name": w["title"],
                    "category": "attraction",
                    "description": f"Notable nearby place ~{w['dist_km']} km from {place_name}.",
                    "distance_km": w["dist_km"],
                    "latitude": w["lat"],
                    "longitude": w["lon"],
                }
            )
            if len(out["attractions"]) >= 6:
                break

        out["hotels"] = hotel_fut.result()
        out["transit"] = (rail_fut.result() + bus_fut.result())[:6]

    return out


# ---------------------------------------------------------------------------
# Worldwide Gemini Vision Analysis
# ---------------------------------------------------------------------------

def _recognize_worldwide_with_gemini(
    query_image_path: Path,
    exif_lat: float | None = None,
    exif_lon: float | None = None,
    browser_lat: float | None = None,
    browser_lon: float | None = None,
    scene_hint: str = "",
) -> tuple[dict[str, Any] | None, str, str | None]:
    """Run worldwide visual identification on the uploaded image using Gemini Vision."""
    api_key = _get_gemini_api_key()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None, "Gemini (unconfigured)", "GEMINI_API_KEY is not configured."

    if not query_image_path.exists():
        return None, "Gemini", "Uploaded image file not found."

    image_bytes = query_image_path.read_bytes()
    if not image_bytes:
        return None, "Gemini", "Uploaded image file is empty."

    mime_type = _MIME_BY_SUFFIX.get(query_image_path.suffix.lower(), "image/jpeg")
    logger.info(
        "Image validated for Gemini: bytes=%d mime=%s exif_gps=%s",
        len(image_bytes),
        mime_type,
        f"({exif_lat:.4f},{exif_lon:.4f})" if (exif_lat is not None and exif_lon is not None) else "none",
    )

    meta_lines = []
    if exif_lat is not None and exif_lon is not None:
        meta_lines.append(f"Photo EXIF GPS coordinates: ({exif_lat:.5f}, {exif_lon:.5f})")
    else:
        meta_lines.append("Photo EXIF GPS coordinates: Not available")
    if browser_lat is not None and browser_lon is not None:
        meta_lines.append(
            f"User device GPS (only where user is browsing from; do NOT confuse with the photo subject): "
            f"({browser_lat:.5f}, {browser_lon:.5f})"
        )
    if scene_hint.strip():
        meta_lines.append(f"User-provided scene hint: {scene_hint.strip()}")

    prompt = (
        "Analyze the entire uploaded photograph independently for real-world geographical identity.\n"
        "Examine distinctive landmarks, architectural styles (roof towers, arches, domes, inscriptions), monuments, readable signboards/text, landscapes, and metadata.\n"
        "Compare plausible real-world candidates worldwide and check for contradictions with metadata.\n\n"
        "AVAILABLE METADATA:\n"
        + "\n".join(meta_lines)
        + "\n\nReturn ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "identified": true,\n'
        '  "uncertain": false,\n'
        '  "landmark_name": "Exact landmark or place name, or null if unidentified",\n'
        '  "alternative_names": ["Optional alternate or local names"],\n'
        '  "city": "City, town, or village, or null",\n'
        '  "district": "District or county, or null",\n'
        '  "state": "State or province, or null",\n'
        '  "country": "Country name, or null",\n'
        '  "is_india": false,\n'
        '  "is_educational_institution": false,\n'
        '  "category": "landmark | monument | temple | heritage | nature | waterfall | beach | mountain | museum | institution | unknown",\n'
        '  "confidence": 0.95,\n'
        '  "visual_evidence": "Concise visual clues and readable text observed in the image",\n'
        '  "gps_consistency": "consistent | missing | conflicting",\n'
        '  "contradiction_reason": null,\n'
        '  "uncertainty_reason": null,\n'
        '  "candidates": [\n'
        '    {"landmark_name": "...", "city": "...", "state": "...", "country": "...", "confidence": 0.95}\n'
        "  ]\n"
        "}"
    )

    timeout_ms = int(max(5.0, getattr(Config, "GEMINI_TIMEOUT_SECONDS", 25.0)) * 1000)
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    contents: list[Any] = [
        prompt,
        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
    ]

    last_err = "Gemini request failed"
    for model_name in _get_gemini_models():
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=_GEMINI_SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw_text = getattr(resp, "text", "") or ""
            parsed = _extract_json_payload(raw_text)
            if parsed is not None:
                logger.info(
                    "Gemini raw prediction model=%s identified=%s uncertain=%s landmark=%r city=%r state=%r country=%r conf=%r",
                    model_name,
                    parsed.get("identified"),
                    parsed.get("uncertain"),
                    parsed.get("landmark_name"),
                    parsed.get("city"),
                    parsed.get("state"),
                    parsed.get("country"),
                    parsed.get("confidence"),
                )
                return parsed, f"Gemini ({model_name})", None
            last_err = f"{model_name} returned invalid JSON"
            logger.warning("Gemini invalid JSON from model=%s", model_name)
        except Exception as exc:
            err_msg = str(exc)
            _mark_model_cooldown(model_name, err_msg)
            last_err = f"{model_name}: {err_msg}"
            logger.warning("Gemini error model=%s err=%s", model_name, err_msg[:180])

    return None, f"Gemini ({_get_gemini_models()[0]})", f"Gemini API error ({last_err})."


# ---------------------------------------------------------------------------
# Local India DB Matching & Hybrid Pipeline
# ---------------------------------------------------------------------------

def _match_database_destination(
    db: Session,
    destinations: list[Destination],
    parsed: dict[str, Any],
    raw_conf: float,
    exif_lat: float | None,
    exif_lon: float | None,
    anchor_lat: float | None,
    anchor_lon: float | None,
    verified_geo: dict[str, Any] | None = None,
) -> tuple[list[RecognitionCandidate], list[str]]:
    """Match a verified Indian prediction against DB Destinations & NearbySpots with geo consistency."""
    landmark = str(parsed.get("landmark_name") or "").strip()
    alt_names = [str(x).strip() for x in (parsed.get("alternative_names") or []) if x]
    cand_names = [
        str(c.get("landmark_name") or "").strip()
        for c in (parsed.get("candidates") or [])
        if isinstance(c, dict) and c.get("landmark_name")
    ]
    pred_city = str((verified_geo.get("city") if verified_geo else None) or parsed.get("city") or "").strip()
    pred_state = str((verified_geo.get("state") if verified_geo else None) or parsed.get("state") or "").strip()
    pred_state_norm = _normalize_state(pred_state)

    # Split compound landmark names like "Raja Mahal, Chandragiri Fort" into individual variants too
    name_variants: list[str] = []
    for raw_n in [landmark, *alt_names, *cand_names[:2]]:
        if raw_n and raw_n not in name_variants:
            name_variants.append(raw_n)
        for seg in re.split(r"[,/|()]+", raw_n):
            s = seg.strip()
            if len(s) >= 4 and s not in name_variants:
                name_variants.append(s)

    variant_norms = [_normalize_text(v) for v in name_variants if _normalize_text(v)]
    variant_tokens = set()
    for v in name_variants:
        variant_tokens |= _meaningful_tokens(v)
    city_tokens = _meaningful_tokens(pred_city)

    spot_matches_by_dest: dict[int, float] = {}
    all_spots = list(db.scalars(select(NearbySpot)).all())
    for sp in all_spots:
        sp_norm = _normalize_text(sp.name)
        sp_tokens = _meaningful_tokens(sp.name)
        if not sp_norm:
            continue
        score = 0.0
        for vn in variant_norms:
            if vn == sp_norm:
                score = max(score, 0.96)
            elif len(vn) >= 6 and (vn in sp_norm or sp_norm in vn):
                score = max(score, 0.88)
        if variant_tokens and sp_tokens:
            overlap = len(variant_tokens & sp_tokens) / len(variant_tokens | sp_tokens)
            if overlap >= 0.5:
                score = max(score, 0.78 * overlap + 0.15)
        if score > 0:
            spot_matches_by_dest[sp.destination_id] = max(spot_matches_by_dest.get(sp.destination_id, 0.0), score)

    matched: list[RecognitionCandidate] = []
    rejected_reasons: list[str] = []

    for dest in destinations:
        dest_norm = _normalize_text(dest.name)
        dest_tokens = _meaningful_tokens(dest.name)
        dest_state_norm = _normalize_state(dest.state)

        name_score = 0.0
        for vn in variant_norms:
            if vn == dest_norm:
                name_score = max(name_score, 1.0)
            elif len(vn) >= 5 and (vn in dest_norm or dest_norm in vn):
                name_score = max(name_score, 0.90)
        if variant_tokens and dest_tokens:
            shared = variant_tokens & dest_tokens
            jaccard = len(shared) / len(variant_tokens | dest_tokens)
            shared_ratio = len(shared) / min(len(variant_tokens), len(dest_tokens))
            if shared_ratio >= 0.6 and jaccard >= 0.4:
                name_score = max(name_score, 0.72 + 0.25 * jaccard)
            elif (
                shared
                and any(len(t) >= 5 for t in shared)
                and city_tokens
                and any(ct in _normalize_text(dest.description) for ct in city_tokens)
            ):
                name_score = max(name_score, 0.85)
        if dest.id in spot_matches_by_dest:
            name_score = max(name_score, spot_matches_by_dest[dest.id])

        if name_score == 0.0 and city_tokens and dest_tokens and (city_tokens <= dest_tokens):
            name_score = 0.68

        if name_score < 0.60:
            continue

        if pred_state_norm and dest_state_norm and pred_state_norm != dest_state_norm:
            if pred_state_norm not in dest_state_norm and dest_state_norm not in pred_state_norm:
                rejected_reasons.append(f"{dest.name} rejected (state mismatch: predicted {pred_state!r} vs DB {dest.state!r})")
                continue

        # Coordinate agreement check against verified geocoder coordinates when available
        if verified_geo and verified_geo.get("lat") is not None and verified_geo.get("lon") is not None:
            geo_dist = haversine_km(float(verified_geo["lat"]), float(verified_geo["lon"]), dest.latitude, dest.longitude)
            if geo_dist > 100.0 and dest.id not in spot_matches_by_dest:
                rejected_reasons.append(f"{dest.name} rejected (geocoded coords are {geo_dist:.1f} km away)")
                continue

        distance_km: float | None = None
        geo_score = 0.0
        if anchor_lat is not None and anchor_lon is not None:
            distance_km = haversine_km(anchor_lat, anchor_lon, dest.latitude, dest.longitude)
            geo_score = round(math.exp(-distance_km / 40.0), 4)

        if exif_lat is not None and exif_lon is not None:
            exif_dist = haversine_km(exif_lat, exif_lon, dest.latitude, dest.longitude)
            if exif_dist > 100.0:
                rejected_reasons.append(f"{dest.name} rejected (EXIF GPS is {exif_dist:.1f} km away > 100 km)")
                continue

        visual_score = round(min(1.0, raw_conf * name_score), 4)
        if exif_lat is not None and exif_lon is not None:
            combined = 0.45 * visual_score + 0.55 * geo_score
        elif anchor_lat is not None and anchor_lon is not None:
            combined = 0.75 * visual_score + 0.25 * geo_score
        else:
            combined = visual_score

        matched.append(
            RecognitionCandidate(
                destination=dest,
                visual_score=visual_score,
                geo_score=round(geo_score, 4),
                combined_confidence=round(min(1.0, combined), 4),
                distance_km=distance_km,
            )
        )

    matched.sort(key=lambda c: c.combined_confidence, reverse=True)
    return matched[:6], rejected_reasons


def _format_place_label(landmark: str | None, city: str | None, state: str | None, country: str | None) -> str:
    parts = [landmark or "", city or "", state or "", country or ""]
    deduped: list[str] = []
    for p in parts:
        clean = p.strip()
        if clean and clean.lower() not in {x.lower() for x in deduped}:
            deduped.append(clean)
    return ", ".join(deduped)


def identify_destination(
    db: Session,
    image_path: Path,
    exif_lat: float | None = None,
    exif_lon: float | None = None,
    browser_lat: float | None = None,
    browser_lon: float | None = None,
    scene_hint: str = "",
) -> RecognitionResult:
    """Hybrid pipeline: Gemini Vision worldwide recognition -> online verification -> DB match or dynamic lookup."""
    destinations = list(db.scalars(select(Destination)).all())
    if not destinations:
        return RecognitionResult(
            candidates=[],
            best_destination=None,
            confidence_score=0.0,
            model_used="none",
            needs_clarification=True,
            notes="India Top-50 destination catalog is empty.",
            recognition_status="TECHNICAL_FAILURE",
        )

    anchor_lat = exif_lat if exif_lat is not None else browser_lat
    anchor_lon = exif_lon if exif_lon is not None else browser_lon
    has_exif = exif_lat is not None and exif_lon is not None

    parsed, model_used, api_err = _recognize_worldwide_with_gemini(
        image_path,
        exif_lat=exif_lat,
        exif_lon=exif_lon,
        browser_lat=browser_lat,
        browser_lon=browser_lon,
        scene_hint=scene_hint,
    )

    # State 7: TECHNICAL_FAILURE
    if parsed is None:
        logger.warning("Fallback triggered: API/JSON failure (%s)", api_err)
        return RecognitionResult(
            candidates=[],
            best_destination=None,
            confidence_score=0.0,
            model_used=model_used,
            needs_clarification=True,
            notes=api_err or "AI location recognition is currently unavailable. Please select the destination manually.",
            recognition_status="TECHNICAL_FAILURE",
            verification_status="UNVERIFIED",
        )

    try:
        raw_conf = round(max(0.0, min(1.0, float(parsed.get("confidence", 0.0) or 0.0))), 4)
    except (TypeError, ValueError):
        raw_conf = 0.0

    uncertain = bool(parsed.get("uncertain", False)) or not bool(parsed.get("identified", True))
    landmark_name = str(parsed.get("landmark_name") or "").strip()
    pred_city = str(parsed.get("city") or "").strip() or None
    pred_district = str(parsed.get("district") or "").strip() or None
    pred_state = str(parsed.get("state") or "").strip() or None
    pred_country = str(parsed.get("country") or "").strip() or None
    is_india = _is_indian_country(pred_country, parsed.get("is_india"))
    is_edu = bool(parsed.get("is_educational_institution", False))
    gps_consistency = str(parsed.get("gps_consistency") or "").strip().lower()
    place_label = _format_place_label(landmark_name, pred_city, pred_state, pred_country)

    # Educational institution policy
    if is_edu:
        logger.info("Rejected tourism match: educational institution (%s)", place_label)
        return RecognitionResult(
            candidates=[],
            best_destination=None,
            confidence_score=0.0,
            model_used=model_used,
            needs_clarification=True,
            notes=(
                f"Identified as an educational institution ({place_label or 'campus'}). "
                "BharatLens provides recommendations for tourism places only."
            ),
            recognition_status="UNIDENTIFIED",
            landmark_name=landmark_name or None,
            city=pred_city,
            district=pred_district,
            state=pred_state,
            country=pred_country,
            visual_confidence=raw_conf,
            db_match_confidence=None,
            verification_status="UNVERIFIED",
        )

    # State 5: UNIDENTIFIED / AMBIGUOUS_LOCATION (check explicit scene_hint first for user-assisted lookup)
    if uncertain or not landmark_name or raw_conf < Config.CONFIDENCE_THRESHOLD:
        if scene_hint.strip():
            hint_candidates: list[RecognitionCandidate] = []
            for dest in destinations:
                hint_score = _keyword_hint_boost(dest, scene_hint)
                if hint_score < 0.5:
                    continue
                visual_score = round(min(1.0, 0.05 * 0.45 + hint_score * 0.55), 4)
                distance_km: float | None = None
                geo_score = 0.0
                if anchor_lat is not None and anchor_lon is not None:
                    distance_km = haversine_km(anchor_lat, anchor_lon, dest.latitude, dest.longitude)
                    geo_score = round(math.exp(-distance_km / 40.0), 4)
                if has_exif:
                    combined = 0.45 * visual_score + 0.55 * geo_score
                elif anchor_lat is not None:
                    combined = 0.55 * visual_score + 0.45 * geo_score
                else:
                    combined = visual_score
                hint_candidates.append(
                    RecognitionCandidate(
                        destination=dest,
                        visual_score=visual_score,
                        geo_score=geo_score,
                        combined_confidence=round(min(1.0, combined), 4),
                        distance_km=distance_km,
                    )
                )
            hint_candidates.sort(key=lambda c: c.combined_confidence, reverse=True)
            if hint_candidates and hint_candidates[0].combined_confidence >= Config.CONFIDENCE_THRESHOLD:
                best_hint = hint_candidates[0]
                return RecognitionResult(
                    candidates=hint_candidates[:6],
                    best_destination=best_hint.destination,
                    confidence_score=best_hint.combined_confidence,
                    model_used=model_used,
                    needs_clarification=False,
                    notes="Matched using Gemini Vision AI + scene hint"
                    + (" and device GPS." if anchor_lat is not None else "."),
                    recognition_status="DB_MATCHED",
                    landmark_name=best_hint.destination.name,
                    state=best_hint.destination.state,
                    country="India",
                    latitude=best_hint.destination.latitude,
                    longitude=best_hint.destination.longitude,
                    visual_confidence=raw_conf,
                    db_match_confidence=best_hint.combined_confidence,
                    verification_status="VERIFIED",
                    info_source="Local India DB + User Hint",
                    plausible_destination_ids=[c.destination.id for c in hint_candidates[:6]],
                )

        # Check if Gemini listed multiple plausible DB candidates while uncertain
        plausible_ids: list[int] = []
        if parsed.get("candidates"):
            amb_cands, _ = _match_database_destination(
                db=db,
                destinations=destinations,
                parsed=parsed,
                raw_conf=max(raw_conf, 0.5),
                exif_lat=exif_lat,
                exif_lon=exif_lon,
                anchor_lat=anchor_lat,
                anchor_lon=anchor_lon,
            )
            plausible_ids = [c.destination.id for c in amb_cands]

        reason = str(parsed.get("uncertainty_reason") or parsed.get("visual_evidence") or "").strip()
        rec_status = "AMBIGUOUS_LOCATION" if plausible_ids else "UNIDENTIFIED"
        return RecognitionResult(
            candidates=[],
            best_destination=None,
            confidence_score=0.0,
            model_used=model_used,
            needs_clarification=True,
            notes=(
                f"Could not reliably confirm a single location ({reason}). Please choose a destination manually."
                if reason
                else "Could not reliably identify a destination from this photo. Please select the destination manually."
            ),
            recognition_status=rec_status,
            landmark_name=landmark_name or None,
            city=pred_city,
            district=pred_district,
            state=pred_state,
            country=pred_country,
            visual_confidence=raw_conf,
            db_match_confidence=None,
            verification_status="UNVERIFIED",
            plausible_destination_ids=plausible_ids,
        )

    # State 6: CONTRADICTORY_EVIDENCE (visual vs EXIF GPS)
    if has_exif and gps_consistency == "conflicting":
        contra = str(parsed.get("contradiction_reason") or "Photo EXIF GPS conflicts with visual evidence.").strip()
        return RecognitionResult(
            candidates=[],
            best_destination=None,
            confidence_score=0.0,
            model_used=model_used,
            needs_clarification=True,
            notes=f"Visual clues suggest {place_label}, but {contra} Please confirm the location manually.",
            recognition_status="CONTRADICTORY_EVIDENCE",
            landmark_name=landmark_name,
            city=pred_city,
            district=pred_district,
            state=pred_state,
            country=pred_country,
            visual_confidence=raw_conf,
            db_match_confidence=None,
            verification_status="CONTRADICTORY",
        )

    # Online Verification (Nominatim + Wikipedia + Wikidata + Wikivoyage)
    loc_hint = ", ".join(x for x in [pred_city, pred_state, pred_country] if x)
    verified_online = _verify_place_online(landmark_name, loc_hint, timeout_s=3.5)
    geo = verified_online.get("geo")
    v_lat = float(geo["lat"]) if (geo and geo.get("lat") is not None) else None
    v_lon = float(geo["lon"]) if (geo and geo.get("lon") is not None) else None
    v_city = (geo.get("city") if geo else None) or pred_city
    v_district = (geo.get("district") if geo else None) or pred_district
    v_state = (geo.get("state") if geo else None) or pred_state
    v_country = (geo.get("country") if geo else None) or pred_country
    v_is_india = _is_indian_country(v_country, is_india)

    # Cross-check EXIF GPS against verified geocoded coordinates (>100 km contradiction)
    if has_exif and v_lat is not None and v_lon is not None:
        exif_dist_km = haversine_km(exif_lat, exif_lon, v_lat, v_lon)
        if exif_dist_km > 100.0:
            return RecognitionResult(
                candidates=[],
                best_destination=None,
                confidence_score=0.0,
                model_used=model_used,
                needs_clarification=True,
                notes=(
                    f"Visual evidence suggests {place_label}, which is {exif_dist_km:.0f} km from the photo's EXIF GPS "
                    f"({exif_lat:.4f}, {exif_lon:.4f}). Please confirm the location manually."
                ),
                recognition_status="CONTRADICTORY_EVIDENCE",
                landmark_name=landmark_name,
                city=v_city,
                district=v_district,
                state=v_state,
                country=v_country,
                visual_confidence=raw_conf,
                db_match_confidence=None,
                verification_status="CONTRADICTORY",
            )

    # State 3: INTERNATIONAL_LOCATION -> preserve identity, verify coords, fetch dynamic nearby POIs, NEVER force India DB
    if v_country and not v_is_india:
        wiki_extract = verified_online.get("wiki_extract") or ""
        enriched_bundle = (
            enrich_location_bundle(landmark_name, v_city or "", v_lat, v_lon, description=wiki_extract)
            if (v_lat is not None and v_lon is not None)
            else {"attractions": [], "hotels": [], "transport": {"is_island": False, "categories": []}}
        )
        t_bundle = enriched_bundle.get("transport") or {}
        flat_transit = [
            item
            for cat in (t_bundle.get("categories") or [])
            for item in (cat.get("items") or [])
        ][:10]
        ver_status = "VERIFIED" if verified_online.get("verified") else "UNVERIFIED"
        info_src = ", ".join(
            src for src, flag in [
                ("OpenStreetMap Nominatim", bool(geo)),
                ("Wikipedia / Wikimedia", bool(verified_online.get("wiki_url") or enriched_bundle["attractions"])),
                ("OpenStreetMap & Wikidata", bool(enriched_bundle["hotels"] or flat_transit)),
            ] if flag
        ) or "Gemini Visual Recognition"
        full_label = _format_place_label(landmark_name, v_city, v_state, v_country)
        return RecognitionResult(
            candidates=[],
            best_destination=None,
            confidence_score=0.0,
            model_used=model_used,
            needs_clarification=True,
            notes=(
                f"Identified: {full_label} (visual confidence {round(raw_conf * 100)}%). "
                "Outside India Top-50 database coverage — displaying verified live location data."
            ),
            recognition_status="INTERNATIONAL_LOCATION",
            landmark_name=landmark_name,
            city=v_city,
            district=v_district,
            state=v_state,
            country=v_country,
            latitude=v_lat,
            longitude=v_lon,
            visual_confidence=raw_conf,
            db_match_confidence=None,
            verification_status=ver_status,
            info_source=info_src,
            description=wiki_extract or str(parsed.get("visual_evidence") or ""),
            official_url=verified_online.get("wiki_url") or (geo.get("osm_url") if geo else "") or "",
            place_image_url=verified_online.get("thumb") or "",
            dynamic_nearby_spots=enriched_bundle["attractions"],
            dynamic_hotels=enriched_bundle["hotels"],
            dynamic_transit=flat_transit,
            dynamic_transport=t_bundle,
        )

    # State 1: Check local India 50-destination DB first
    matched_candidates, rejected_reasons = _match_database_destination(
        db=db,
        destinations=destinations,
        parsed=parsed,
        raw_conf=raw_conf,
        exif_lat=exif_lat,
        exif_lon=exif_lon,
        anchor_lat=anchor_lat,
        anchor_lon=anchor_lon,
        verified_geo=geo,
    )
    if rejected_reasons:
        logger.info("Rejected DB candidates: %s", "; ".join(rejected_reasons))

    if matched_candidates and matched_candidates[0].combined_confidence >= Config.CONFIDENCE_THRESHOLD:
        best = matched_candidates[0]
        logger.info("Final DB match: dest=%s (id=%d) score=%.4f", best.destination.name, best.destination.id, best.combined_confidence)
        if has_exif:
            notes = f"Matched {best.destination.name} using EXIF GPS metadata and Gemini Vision AI."
        elif anchor_lat is not None:
            notes = f"EXIF GPS not found; matched {best.destination.name} using Gemini Vision AI + current device GPS."
        elif scene_hint.strip():
            notes = f"EXIF GPS not found; matched {best.destination.name} using Gemini Vision AI + scene hint."
        else:
            notes = f"Matched {best.destination.name} using Gemini Vision AI."

        return RecognitionResult(
            candidates=matched_candidates,
            best_destination=best.destination,
            confidence_score=best.combined_confidence,
            model_used=model_used,
            needs_clarification=False,
            notes=notes,
            recognition_status="DB_MATCHED",
            landmark_name=best.destination.name,
            city=v_city,
            district=v_district,
            state=best.destination.state,
            country="India",
            latitude=best.destination.latitude,
            longitude=best.destination.longitude,
            visual_confidence=raw_conf,
            db_match_confidence=best.combined_confidence,
            verification_status="VERIFIED",
            info_source="Local India DB + Gemini Vision",
            description=best.destination.description,
            official_url=verified_online.get("wiki_url") or "",
            plausible_destination_ids=[c.destination.id for c in matched_candidates],
        )

    # State 2: RECOGNIZED_OUTSIDE_DB (Indian location absent from 50-row DB -> dynamic lookup + nearby DB hubs)
    wiki_extract = verified_online.get("wiki_extract") or ""
    enriched_bundle = (
        enrich_location_bundle(landmark_name, v_city or "", v_lat, v_lon, description=wiki_extract)
        if (v_lat is not None and v_lon is not None)
        else {"attractions": [], "hotels": [], "transport": {"is_island": False, "categories": []}}
    )
    t_bundle = enriched_bundle.get("transport") or {}
    flat_transit = [
        item
        for cat in (t_bundle.get("categories") or [])
        for item in (cat.get("items") or [])
    ][:10]
    nearby_db_hub_ids: list[int] = []
    if v_lat is not None and v_lon is not None:
        hubs_with_dist = [
            (haversine_km(v_lat, v_lon, d.latitude, d.longitude), d.id)
            for d in destinations
            if d.is_top_500
        ]
        hubs_with_dist.sort(key=lambda x: x[0])
        nearby_db_hub_ids = [did for dist, did in hubs_with_dist[:5] if dist <= 150.0]

    ver_status = "VERIFIED" if verified_online.get("verified") else "UNVERIFIED"
    info_src = ", ".join(
        src for src, flag in [
            ("OpenStreetMap Nominatim", bool(geo)),
            ("Wikipedia / Wikimedia", bool(verified_online.get("wiki_url") or enriched_bundle["attractions"])),
            ("OSM Photon", bool(enriched_bundle["hotels"] or flat_transit)),
        ] if flag
    ) or "Gemini Visual Recognition"
    full_label = _format_place_label(landmark_name, v_city, v_state, v_country or "India")

    return RecognitionResult(
        candidates=[],
        best_destination=None,
        confidence_score=0.0,
        model_used=model_used,
        needs_clarification=True,
        notes=(
            f"Identified: {full_label} (visual confidence {round(raw_conf * 100)}%). "
            "Not in the 50-destination India catalog — displaying verified dynamic location details."
        ),
        recognition_status="RECOGNIZED_OUTSIDE_DB",
        landmark_name=landmark_name,
        city=v_city,
        district=v_district,
        state=v_state,
        country=v_country or "India",
        latitude=v_lat,
        longitude=v_lon,
        visual_confidence=raw_conf,
        db_match_confidence=None,
        verification_status=ver_status,
        info_source=info_src,
        description=wiki_extract or str(parsed.get("visual_evidence") or ""),
        official_url=verified_online.get("wiki_url") or (geo.get("osm_url") if geo else "") or "",
        place_image_url=verified_online.get("thumb") or "",
        plausible_destination_ids=nearby_db_hub_ids,
        dynamic_nearby_spots=enriched_bundle["attractions"],
        dynamic_hotels=enriched_bundle["hotels"],
        dynamic_transit=flat_transit,
        dynamic_transport=t_bundle,
    )