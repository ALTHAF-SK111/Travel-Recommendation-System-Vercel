"""User registration, authentication, profile preferences, and secure admin session guards."""

from __future__ import annotations

from functools import wraps
import hmac
import secrets
import threading
import time
from typing import Callable

from flask import abort, flash, g, redirect, request, session, url_for
from sqlalchemy import or_, select
from sqlalchemy.orm import Session
from werkzeug.security import check_password_hash, generate_password_hash

from database.models import User, UserProfile

_ADMIN_ATTEMPT_LOCK = threading.Lock()
_ADMIN_FAILURES: dict[str, list[float]] = {}


def register_user(
    db: Session,
    username: str,
    email: str,
    password: str,
    full_name: str = "",
    preferred_categories: str = "temple,nature,heritage",
    home_city: str = "",
) -> tuple[User | None, str | None]:
    """Create a new regular user account with hashed password and profile (never grants admin role)."""
    clean_username = username.strip()
    clean_email = email.strip().lower()

    if len(clean_username) < 3:
        return None, "Username must be at least 3 characters."
    if "@" not in clean_email or "." not in clean_email:
        return None, "Please enter a valid email address."
    if len(password) < 6:
        return None, "Password must be at least 6 characters."

    existing = db.scalar(
        select(User).where(or_(User.username == clean_username, User.email == clean_email))
    )
    if existing:
        return None, "An account with that username or email already exists."

    user = User(
        username=clean_username,
        email=clean_email,
        password_hash=generate_password_hash(password),
        role="user",
    )
    db.add(user)
    db.flush()

    profile = UserProfile(
        user_id=user.id,
        full_name=full_name.strip() or clean_username,
        preferred_categories=preferred_categories.strip() or "temple,nature,heritage",
        home_city=home_city.strip(),
        privacy_level="friends",
    )
    db.add(profile)
    db.flush()
    return user, None


def authenticate_user(db: Session, identifier: str, password: str) -> User | None:
    """Verify user credentials by email or username."""
    clean = identifier.strip()
    if not clean or not password:
        return None
    user = db.scalar(
        select(User).where(or_(User.email == clean.lower(), User.username == clean))
    )
    if user and check_password_hash(user.password_hash, password):
        return user
    return None


def authenticate_admin(db: Session, identifier: str, password: str) -> User | None:
    """Verify administrator credentials; rejects regular user accounts even with valid passwords."""
    user = authenticate_user(db, identifier, password)
    if user and user.role == "admin":
        return user
    return None


def ensure_env_admin(
    db: Session,
    username: str = "",
    email: str = "",
    password: str = "",
    password_hash: str = "",
) -> User | None:
    """Provision or sync an initial admin account strictly from environment variables (no hardcoded defaults)."""
    clean_user = (username or "").strip()
    clean_email = (email or "").strip().lower()
    if not clean_user and not clean_email:
        return None
    if not password and not password_hash:
        return None

    final_hash = password_hash.strip() if password_hash else generate_password_hash(password)
    final_user = clean_user or clean_email.split("@")[0]
    final_email = clean_email or f"{final_user}@admin.local"

    existing = db.scalar(
        select(User).where(or_(User.email == final_email, User.username == final_user))
    )
    if existing:
        existing.role = "admin"
        existing.password_hash = final_hash
        db.flush()
        return existing

    admin = User(
        username=final_user,
        email=final_email,
        password_hash=final_hash,
        role="admin",
    )
    db.add(admin)
    db.flush()
    db.add(
        UserProfile(
            user_id=admin.id,
            full_name=f"{final_user} (Admin)",
            preferred_categories="heritage,nature",
            home_city="",
            privacy_level="private",
        )
    )
    db.flush()
    return admin


def is_admin_rate_limited(client_key: str, window_s: int = 300, max_attempts: int = 5) -> int:
    """Return seconds to wait if admin login attempts exceeded max_attempts within window_s, else 0."""
    now = time.monotonic()
    with _ADMIN_ATTEMPT_LOCK:
        recent = [ts for ts in _ADMIN_FAILURES.get(client_key, []) if now - ts < window_s]
        if recent:
            _ADMIN_FAILURES[client_key] = recent
        else:
            _ADMIN_FAILURES.pop(client_key, None)
        if len(recent) >= max_attempts:
            return max(1, int(window_s - (now - recent[0])))
        return 0


def record_admin_failure(client_key: str, window_s: int = 300) -> None:
    now = time.monotonic()
    with _ADMIN_ATTEMPT_LOCK:
        recent = [ts for ts in _ADMIN_FAILURES.get(client_key, []) if now - ts < window_s]
        recent.append(now)
        _ADMIN_FAILURES[client_key] = recent


def clear_admin_failures(client_key: str) -> None:
    with _ADMIN_ATTEMPT_LOCK:
        _ADMIN_FAILURES.pop(client_key, None)


def get_admin_csrf_token() -> str:
    token = session.get("_admin_csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_admin_csrf"] = token
    return str(token)


def validate_admin_csrf(submitted: str | None) -> bool:
    expected = session.get("_admin_csrf")
    if not expected or not submitted:
        return False
    return hmac.compare_digest(str(expected), str(submitted))


def update_user_preferences(
    db: Session,
    user_id: int,
    full_name: str,
    preferred_categories: list[str],
    home_city: str,
    privacy_level: str = "friends",
) -> None:
    """Update a user's profile interests and privacy settings."""
    profile = db.scalar(select(UserProfile).where(UserProfile.user_id == user_id))
    cats = ",".join(sorted({c.strip().lower() for c in preferred_categories if c.strip()}))
    if not profile:
        profile = UserProfile(
            user_id=user_id,
            full_name=full_name.strip(),
            preferred_categories=cats or "temple,nature,heritage",
            home_city=home_city.strip(),
            privacy_level=privacy_level if privacy_level in {"public", "friends", "private"} else "friends",
        )
        db.add(profile)
    else:
        profile.full_name = full_name.strip() or profile.full_name
        if cats:
            profile.preferred_categories = cats
        profile.home_city = home_city.strip()
        if privacy_level in {"public", "friends", "private"}:
            profile.privacy_level = privacy_level
    db.flush()


def login_required(view_func: Callable) -> Callable:
    """Protect routes requiring an authenticated user session."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please sign in to continue.", "info")
            return redirect(url_for("login", next=request.full_path.rstrip("?")))
        return view_func(*args, **kwargs)

    return wrapped


def clear_admin_session() -> None:
    session.pop("admin_user_id", None)
    session.pop("admin_expires_at", None)


def mask_email(email: str) -> str:
    """Mask user email address for minimal-exposure admin tables."""
    if "@" not in (email or ""):
        return "***"
    local, domain = email.split("@", 1)
    prefix = local[:2] if len(local) >= 2 else local[:1]
    return f"{prefix}***@{domain}"


def admin_session_guard(db: Session) -> tuple[User | None, str | None]:
    """Validate active admin session ID, expiration timestamp, and live DB role."""
    admin_uid = session.get("admin_user_id")
    expires_at = session.get("admin_expires_at")
    if not admin_uid or not expires_at:
        if session.get("user_id"):
            reg_user = db.get(User, int(session["user_id"]))
            if not reg_user or reg_user.role != "admin":
                return None, "forbidden"
        return None, "missing"
    if float(expires_at) <= time.time():
        session.clear()
        return None, "expired"
    admin_user = db.get(User, int(admin_uid))
    if not admin_user or admin_user.role != "admin":
        clear_admin_session()
        return None, "forbidden"
    g.admin_user = admin_user
    return admin_user, None


if __name__ == "__main__":
    import getpass
    from database.db_connection import get_db_session, init_db

    init_db()
    print("=== Destinex AI Administrator Provisioning ===")
    uname = input("Admin username: ").strip()
    uemail = input("Admin email: ").strip().lower()
    upw = getpass.getpass("Admin password (min 10 chars): ")
    if len(upw) < 10:
        raise SystemExit("Aborted: administrator password must be at least 10 characters.")
    with get_db_session() as db:
        adm = ensure_env_admin(db, username=uname, email=uemail, password=upw)
    print(f"Provisioned admin account '{adm.username}' (id={adm.id}) with hashed password.")