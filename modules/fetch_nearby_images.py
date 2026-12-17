"""Fetch verified real photos from Wikipedia / Wikimedia Commons for all NearbySpot rows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
import re

import requests
from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session

from config import BASE_DIR
from database.db_connection import get_db_session, init_db
from database.models import Destination, NearbySpot
from database.seed_data import seed_database

HEADERS = {
    "User-Agent": "BharatLensTravelProject/1.0 (https://github.com/local/bharatlens; educational CSE project)"
}

# Explicit Wikipedia article overrides for clean, high-accuracy spot thumbnails
WIKI_TITLE_OVERRIDES: dict[str, str] = {
    "Mehtab Bagh (Moonlight Garden)": "Mehtab Bagh",
    "Itimad-ud-Daulah (Baby Taj)": "Tomb of I'timād-ud-Daulah",
    "Akbar's Tomb Sikandra": "Akbar's tomb",
    "Kashi Vishwanath Temple": "Kashi Vishwanath Temple",
    "Dhamek Stupa (Sarnath)": "Dhamek Stupa",
    "Chamundeshwari Temple (Chamundi Hills)": "Chamundeshwari Temple",
    "Brindavan Gardens & KRS Dam": "Brindavan Gardens",
    "Sri Chamarajendra Zoological Gardens": "Mysore Zoo",
    "Vittala Temple & Stone Chariot": "Vittala Temple, Hampi",
    "Anjanadri Hill (Hanuman Temple)": "Anjanadri Hill",
    "Namdroling Monastery (Golden Temple)": "Namdroling Monastery",
    "Chaurasi Kutia (Beatles Ashram)": "Chaurasi Kutia",
    "Wagah-Attari Border Ceremony": "Attari–Wagah border ceremony",
    "Chhatrapati Shivaji Maharaj Vastu Sangrahalaya": "Chhatrapati Shivaji Maharaj Vastu Sangrahalaya",
    "Sardar Patel Zoological Park": "Statue of Unity",
    "Valley of Flowers (Ekta Nagar)": "Statue of Unity",
    "Kapila Theertham Waterfall": "Kapila Theertham",
    "Govindaraja Swamy Temple": "Govindaraja Temple, Tirupati",
    "Silathoranam Natural Rock Arch": "Silathoranam (Tirumala)",
    "Pazhamudircholai Murugan Temple": "Pazhamudircholai",
    "Padmapuram Botanical Gardens": "Araku Valley",
    "Hussain Sagar Lake & Tank Bund": "Hussain Sagar",
    "Thousand Pillar Temple (Hanamkonda)": "Thousand Pillar Temple",
    "Raja, Rani & Rocket Viewpoints": "Jog Falls",
    "Shree Jagannath Temple (Puri)": "Jagannath Temple, Puri",
}


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:64]


def _is_photo(url: str) -> bool:
    low = url.lower().split("?")[0]
    if any(bad in low for bad in [".svg", ".pdf", ".tif", "locator", "map", "flag", "logo", "emblem", "icon"]):
        return False
    return low.endswith((".jpg", ".jpeg", ".png", ".webp"))


def _fetch_wiki_image_url(spot_name: str, state: str) -> str | None:
    title = WIKI_TITLE_OVERRIDES.get(spot_name, spot_name.split("(")[0].strip())
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": title,
                "prop": "pageimages",
                "piprop": "thumbnail",
                "pithumbsize": 640,
                "redirects": 1,
                "format": "json",
            },
            headers=HEADERS,
            timeout=10,
        )
        if r.status_code == 200:
            for page in r.json().get("query", {}).get("pages", {}).values():
                src = page.get("thumbnail", {}).get("source")
                if src and _is_photo(src):
                    return src
    except requests.RequestException:
        pass

    # Fallback: Wikipedia search by name + state
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{spot_name.split('(')[0].strip()} {state}",
                "gsrlimit": 3,
                "prop": "pageimages",
                "piprop": "thumbnail",
                "pithumbsize": 640,
                "format": "json",
            },
            headers=HEADERS,
            timeout=10,
        )
        if r.status_code == 200:
            pages = sorted(r.json().get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
            for page in pages:
                src = page.get("thumbnail", {}).get("source")
                if src and _is_photo(src):
                    return src
    except requests.RequestException:
        pass
    return None


def _save_jpg(url: str, target_path: Path) -> bool:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        if resp.status_code != 200 or len(resp.content) < 2500:
            return False
        with Image.open(BytesIO(resp.content)) as img:
            rgb = img.convert("RGB")
            if rgb.width < 200 or rgb.height < 120:
                return False
            if rgb.width > 640:
                new_h = int(rgb.height * (640 / rgb.width))
                rgb = rgb.resize((640, new_h), Image.Resampling.LANCZOS)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(target_path, format="JPEG", quality=85, optimize=True)
        return True
    except (requests.RequestException, UnidentifiedImageError, OSError):
        return False


def populate_nearby_photos(db: Session) -> tuple[int, int]:
    """Download real photos for unique NearbySpot entries and update NearbySpot.image_url."""
    nearby_dir = BASE_DIR / "static" / "images" / "nearby"
    spots = list(db.scalars(select(NearbySpot)).all())
    dest_states = {d.id: d.state for d in db.scalars(select(Destination)).all()}

    unique_tasks: dict[str, tuple[str, str]] = {}
    for sp in spots:
        slug = _slugify(sp.name)
        if slug not in unique_tasks:
            unique_tasks[slug] = (sp.name, dest_states.get(sp.destination_id, "India"))

    resolved: dict[str, str] = {}

    def _process(slug: str, name: str, state: str) -> tuple[str, str | None]:
        target = nearby_dir / f"{slug}.jpg"
        if target.exists() and target.stat().st_size > 2500:
            return slug, f"/static/images/nearby/{slug}.jpg"
        url = _fetch_wiki_image_url(name, state)
        if url and _save_jpg(url, target):
            return slug, f"/static/images/nearby/{slug}.jpg"
        return slug, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_process, slug, name, state) for slug, (name, state) in unique_tasks.items()]
        for fut in as_completed(futures):
            slug, rel = fut.result()
            if rel:
                resolved[slug] = rel

    updated_rows = 0
    for sp in spots:
        slug = _slugify(sp.name)
        if slug in resolved:
            sp.image_url = resolved[slug]
            updated_rows += 1

    db.commit()
    return len(resolved), updated_rows


if __name__ == "__main__":
    init_db()
    with get_db_session() as session:
        seed_database(session)
        unique_ok, rows_ok = populate_nearby_photos(session)
        print(f"Fetched {unique_ok} unique nearby spot photos; updated {rows_ok} NearbySpot rows.", flush=True)