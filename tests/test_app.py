"""End-to-end tests for Travel Recommendation System (YatraLens)."""

from __future__ import annotations

import sys
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app  # noqa: E402
from modules.geolocation import extract_exif_gps_from_image, haversine_km  # noqa: E402
from modules.image_processing import validate_public_image_url  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_travel.db"
    upload_dir = tmp_path / "uploads"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": f"sqlite:///{db_file.as_posix()}",
            "UPLOAD_FOLDER": upload_dir,
            "SECRET_KEY": "test-secret-key",
        }
    )
    with app.test_client() as test_client:
        yield test_client


def _make_sample_png_bytes(color=(180, 95, 45)) -> BytesIO:
    buf = BytesIO()
    img = Image.new("RGB", (320, 240), color)
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _make_jpeg_with_tirupati_exif() -> Image.Image:
    img = Image.new("RGB", (320, 240), (200, 120, 60))
    exif = Image.Exif()
    gps_ifd = {
        1: "N",
        2: (Fraction(13, 1), Fraction(41, 1), Fraction(0, 1)),  # 13.683333 N
        3: "E",
        4: (Fraction(79, 1), Fraction(20, 1), Fraction(50, 1)),  # 79.347222 E
    }
    exif[0x8825] = gps_ifd
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    return Image.open(buf)


def test_landing_and_auth_flow(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Destinex AI" in res.data
    assert b"Tirumala Sri Venkateswara Temple" in res.data
    assert b"Golden Temple Sri Harmandir Sahib" in res.data

    # Protected route redirects to login when unauthenticated
    dash_unauth = client.get("/dashboard", follow_redirects=False)
    assert dash_unauth.status_code == 302
    assert "/login" in dash_unauth.headers["Location"]

    # Register new user
    reg = client.post(
        "/register",
        data={
            "username": "kiran_dev",
            "email": "kiran@example.com",
            "password": "password123",
            "full_name": "Kiran Kumar",
            "home_city": "Tirupati",
            "interests": ["temple", "waterfall"],
        },
        follow_redirects=True,
    )
    assert reg.status_code == 200
    assert b"kiran_dev" in reg.data

    # Profile page loads cleanly with detached user + profile
    prof = client.get("/profile")
    assert prof.status_code == 200
    assert b"Kiran Kumar" in prof.data


def test_ssrf_url_validation_blocks_internal_targets():
    for blocked in [
        "http://127.0.0.1/admin.png",
        "http://localhost:5000/test.jpg",
        "http://192.168.1.10/photo.jpg",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
    ]:
        ok, err = validate_public_image_url(blocked)
        assert not ok
        assert err


def test_exif_gps_and_haversine():
    with _make_jpeg_with_tirupati_exif() as img:
        lat, lon = extract_exif_gps_from_image(img)
    assert lat is not None and lon is not None
    assert abs(lat - 13.683333) < 0.01
    assert abs(lon - 79.347222) < 0.01
    dist = haversine_km(13.6833, 79.3472, 13.7024, 79.3548)
    assert 1.5 <= dist <= 3.5


def test_photo_upload_no_exif_surfaces_tirupati_cluster(client):
    # Sign in as seeded user Asha (friend with Rahul)
    login = client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )
    assert login.status_code == 200

    # Upload a stripped-EXIF PNG with browser coordinates near Tirupati & scene hint
    upload_res = client.post(
        "/upload",
        data={
            "photo": (_make_sample_png_bytes(), "tirupati_trip.png"),
            "browser_lat": "13.6800",
            "browser_lon": "79.3500",
            "scene_hint": "Tirupati temple",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert upload_res.status_code == 200
    assert b"Gemini" in upload_res.data
    assert b"Tirumala Sri Venkateswara Temple" in upload_res.data
    assert b"Japali Teertham" in upload_res.data
    assert b"Papavinasam Teertham" in upload_res.data


def test_destination_tabs_reviews_and_friends(client):
    client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )

    # Destination detail page includes sub-places, hotels/food, transit routes, and reviews
    detail = client.get("/destination/1")
    assert detail.status_code == 200
    assert b"Japali Teertham" in detail.data
    assert b"Marasa Sarovar Premiere" in detail.data
    assert b"APSRTC Sapthagiri" in detail.data
    assert b"Tirupati Railway Station (TPTY)" in detail.data

    # Submit a new review
    rev = client.post(
        "/destination/1/review",
        data={
            "rating": "5",
            "title": "Clean uphill shuttle and peaceful darshan",
            "comment": "Very well organized queue and scenic hill road.",
        },
        follow_redirects=True,
    )
    assert rev.status_code == 200
    assert b"Clean uphill shuttle and peaceful darshan" in rev.data

    # Friends page loads seeded connection (rahul)
    friends = client.get("/friends")
    assert friends.status_code == 200
    assert b"rahul" in friends.data


def test_all_50_locations_have_clusters_veg_nonveg_transit_and_reviews(client):
    from database.models import Destination, Review
    from modules.recommendation import get_destination_details
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker

    client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )

    # Check Taj Mahal (/destination/18) displays nearby spots, Veg/Non-Veg counts, bus/rail hubs & reviews
    taj_res = client.get("/destination/18")
    assert taj_res.status_code == 200
    assert b"Mehtab Bagh" in taj_res.data
    assert b"Pure Veg:" in taj_res.data
    assert b"Non-Veg / Multi:" in taj_res.data
    assert b"Agra ISBT &amp; Idgah Bus Terminal" in taj_res.data or b"Agra ISBT" in taj_res.data
    assert b"Best visited during" in taj_res.data

    # Check every single one of all 50 destinations has real (non-generic) amenities, transit, nearby spots with images & reviews
    db_url = client.application.config["DATABASE_URL"]
    eng = create_engine(db_url)
    SessionLocal = sessionmaker(bind=eng)
    with SessionLocal() as db:
        all_dests = list(db.scalars(select(Destination).order_by(Destination.id)).all())
        assert len(all_dests) == 50
        for d in all_dests:
            bundle = get_destination_details(db, d.id, radius_km=120.0)
            assert bundle["total_nearby_count"] >= 3, f"{d.name} low nearby count"
            assert all(sp.image_url for sp in bundle["nearby_spots"]), f"{d.name} missing nearby spot image_url"
            assert len(bundle["transit_routes"]) >= 2, f"{d.name} missing transit"
            assert not any("Nearest Bus Stop" in t.boarding_point for t in bundle["transit_routes"]), f"{d.name} generic transit"
            assert len(bundle["hotels"]) >= 2, f"{d.name} missing hotels"
            assert len(bundle["food_spots"]) >= 3, f"{d.name} missing dining"
            assert not any("Annapoorna Pure Veg Bhavan" in f.name for f in bundle["food_spots"]), f"{d.name} generic dining"
            assert bundle["pure_veg_count"] >= 2, f"{d.name} missing veg spots"
            rev_count = db.query(Review).filter(Review.destination_id == d.id).count()
            assert rev_count >= 2, f"{d.name} missing reviews"


def test_clarification_confirm_and_friend_request_flow(client):
    # Register a new user and send a friend request to asha
    client.post(
        "/register",
        data={
            "username": "meera",
            "email": "meera@example.com",
            "password": "password123",
        },
        follow_redirects=True,
    )
    req_res = client.post(
        "/friends",
        data={"action": "send", "identifier": "asha"},
        follow_redirects=True,
    )
    assert req_res.status_code == 200
    assert b"Friend request sent to asha" in req_res.data

    # Upload an ambiguous flat image with no hint/GPS, then confirm Tirupati manually
    up = client.post(
        "/upload",
        data={"photo": (_make_sample_png_bytes((120, 120, 120)), "mystery.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert up.status_code == 302
    rec_url = up.headers["Location"]
    analysis_id = int(rec_url.rstrip("/").split("/")[-1])

    conf = client.post(
        f"/recommendations/{analysis_id}/confirm",
        data={"destination_id": "1"},
        follow_redirects=True,
    )
    assert conf.status_code == 200
    assert b"Tirumala Sri Venkateswara Temple" in conf.data
    assert b"Japali Teertham" in conf.data

