"""Security, unified role-based login, rate-limiting, and authorization tests for Destinex AI."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app  # noqa: E402
from database.db_connection import build_engine  # noqa: E402
from database.models import User  # noqa: E402
from modules.authentication import clear_admin_failures  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402


@pytest.fixture()
def admin_client(tmp_path):
    db_file = tmp_path / "test_unified_auth.db"
    upload_dir = tmp_path / "uploads"
    db_url = f"sqlite:///{db_file.as_posix()}"
    clear_admin_failures("127.0.0.1:admin@destinex.test")
    clear_admin_failures("127.0.0.1:destinex_admin")
    clear_admin_failures("127.0.0.1:asha@travel.local")
    clear_admin_failures("127.0.0.1:attacker@example.com")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "UPLOAD_FOLDER": upload_dir,
            "SECRET_KEY": "test-unified-secret",
            "ADMIN_USERNAME": "destinex_admin",
            "ADMIN_EMAIL": "admin@destinex.test",
            "ADMIN_PASSWORD": "StrongAdminPass!2026",
            "ADMIN_SESSION_TIMEOUT_MINUTES": 15,
        }
    )
    with app.test_client() as test_client:
        yield test_client


def _extract_csrf(html: str) -> str:
    m = re.search(r'name="_csrf_token"\s+value="([^"]+)"', html)
    assert m, "Missing CSRF token input"
    return m.group(1)


def test_unauthenticated_admin_and_legacy_route_redirect_to_unified_login(admin_client):
    res = admin_client.get("/admin", follow_redirects=False)
    assert res.status_code == 302
    assert "/login" in res.headers["Location"]

    legacy = admin_client.get("/admin/login", follow_redirects=False)
    assert legacy.status_code == 302
    assert "/login" in legacy.headers["Location"]


def test_regular_user_unified_login_redirects_dashboard_and_blocks_admin(admin_client):
    login_page = admin_client.get("/login")
    assert login_page.status_code == 200
    # Must NOT expose separate admin login tabs, buttons, or role dropdowns
    html = login_page.get_data(as_text=True)
    assert 'name="role"' not in html
    assert "Admin Login" not in html

    # Register with injected role=admin must still produce a standard user
    admin_client.post(
        "/register",
        data={
            "username": "attacker",
            "email": "attacker@example.com",
            "password": "password123",
            "role": "admin",
        },
        follow_redirects=False,
    )
    # Log out then test unified /login redirects regular user to /dashboard and blocks /admin (403)
    admin_client.get("/logout")
    user_login = admin_client.post(
        "/login",
        data={"identifier": "attacker@example.com", "password": "password123"},
        follow_redirects=False,
    )
    assert user_login.status_code == 302
    assert "/dashboard" in user_login.headers["Location"]

    blocked = admin_client.get("/admin", follow_redirects=False)
    assert blocked.status_code == 403


def test_unified_login_rate_limiting_and_unsupported_role_rejected(admin_client):
    # 5 failed logins trigger 429 rate limit
    for _ in range(5):
        fail = admin_client.post(
            "/login",
            data={"identifier": "admin@destinex.test", "password": "WrongPassword999"},
        )
        assert fail.status_code == 401

    blocked = admin_client.post(
        "/login",
        data={"identifier": "admin@destinex.test", "password": "StrongAdminPass!2026"},
    )
    assert blocked.status_code == 429
    assert b"Too many failed" in blocked.data

    # Unsupported role rejected with 403
    db_url = admin_client.application.config["DATABASE_URL"]
    eng = build_engine(db_url)
    SessionLocal = sessionmaker(bind=eng)
    with SessionLocal() as db:
        u = db.scalar(select(User).where(User.email == "asha@travel.local"))
        u.role = "unsupported_role"
        db.commit()
    eng.dispose()

    bad_role = admin_client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=False,
    )
    assert bad_role.status_code == 403
    assert b"unsupported" in bad_role.data


def test_admin_unified_login_auto_redirects_to_admin_dashboard_and_logout(admin_client):
    ok = admin_client.post(
        "/login",
        data={"identifier": "admin@destinex.test", "password": "StrongAdminPass!2026"},
        follow_redirects=False,
    )
    assert ok.status_code == 302
    assert "/admin" in ok.headers["Location"]

    dash = admin_client.get("/admin")
    assert dash.status_code == 200
    assert b"Destinex AI System Overview" in dash.data
    assert b"destinex_admin" in dash.data
    assert b"StrongAdminPass!2026" not in dash.data
    assert b"test-unified-secret" not in dash.data

    # Expired session redirects cleanly back to unified /login
    with admin_client.session_transaction() as sess:
        sess["admin_expires_at"] = time.time() - 5
    expired = admin_client.get("/admin", follow_redirects=False)
    assert expired.status_code == 302
    assert "/login" in expired.headers["Location"]

    # Re-login via username through unified /login and test POST /admin/logout
    ok2 = admin_client.post(
        "/login",
        data={"identifier": "destinex_admin", "password": "StrongAdminPass!2026"},
        follow_redirects=True,
    )
    assert ok2.status_code == 200
    dash_csrf = _extract_csrf(ok2.get_data(as_text=True))
    out = admin_client.post("/admin/logout", data={"_csrf_token": dash_csrf}, follow_redirects=False)
    assert out.status_code == 302
    assert "/login" in out.headers["Location"]
    assert admin_client.get("/admin", follow_redirects=False).status_code == 302
