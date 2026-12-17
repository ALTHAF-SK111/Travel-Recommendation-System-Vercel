"""Main Flask application factory and routes for the AI Travel Companion."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any

from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sqlalchemy import func, select

from config import Config
from database.db_connection import SessionFactory, build_engine, get_db_session, init_db
from database.models import (
    Destination,
    ImageAnalysis,
    LocalAmenity,
    NearbySpot,
    Recommendation,
    TransitRoute,
    UploadedImage,
    User,
    UserActivity,
)
from database.seed_data import seed_database
from modules.ai_recognition import identify_destination
from modules.authentication import (
    admin_session_guard,
    authenticate_admin,
    authenticate_user,
    clear_admin_failures,
    clear_admin_session,
    ensure_env_admin,
    get_admin_csrf_token,
    is_admin_rate_limited,
    login_required,
    mask_email,
    record_admin_failure,
    register_user,
    update_user_preferences,
    validate_admin_csrf,
)
from modules.image_processing import validate_and_fetch_image_url, validate_and_save_upload
from modules.place_enrichment import fetch_enriched_transportation
from modules.recommendation import compute_recommendations, get_destination_details
from modules.social_graph import (
    get_destination_reviews_summary,
    get_friends_overview,
    respond_friend_request,
    send_friend_request,
    submit_review,
)
from modules.sarvam_chatbot import (
    RATE_LIMITER as CHATBOT_RATE_LIMITER,
    SESSION_STORE as CHATBOT_SESSION_STORE,
    SUPPORTED_LANGUAGES as CHATBOT_LANGUAGES,
    TTS_RATE_LIMITER as CHATBOT_TTS_RATE_LIMITER,
    get_chatbot_csrf_token,
    get_or_create_chatbot_sid,
    get_public_route_registry,
    process_chatbot_turn,
    synthesize_speech_with_sarvam,
    transcribe_audio_with_sarvam,
    validate_chatbot_csrf,
)


def _parse_optional_float(raw: str | None) -> float | None:
    if not raw or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


_META_LOCK = threading.Lock()
_META_CACHE: dict[int, dict[str, Any]] = {}


def _meta_file_path(upload_folder: Path, analysis_id: int) -> Path:
    return upload_folder / f".analysis_meta_{analysis_id}.json"


def _save_analysis_metadata(upload_folder: Path, analysis_id: int, rec_result: Any) -> None:
    """Persist structured recognition & dynamic lookup metadata in an isolated cache without altering DB schema."""
    payload = {
        "recognition_status": getattr(rec_result, "recognition_status", "UNIDENTIFIED"),
        "landmark_name": getattr(rec_result, "landmark_name", None),
        "city": getattr(rec_result, "city", None),
        "district": getattr(rec_result, "district", None),
        "state": getattr(rec_result, "state", None),
        "country": getattr(rec_result, "country", None),
        "latitude": getattr(rec_result, "latitude", None),
        "longitude": getattr(rec_result, "longitude", None),
        "visual_confidence": getattr(rec_result, "visual_confidence", 0.0),
        "db_match_confidence": getattr(rec_result, "db_match_confidence", None),
        "verification_status": getattr(rec_result, "verification_status", "UNVERIFIED"),
        "info_source": getattr(rec_result, "info_source", ""),
        "description": getattr(rec_result, "description", ""),
        "official_url": getattr(rec_result, "official_url", ""),
        "place_image_url": getattr(rec_result, "place_image_url", ""),
        "plausible_destination_ids": list(getattr(rec_result, "plausible_destination_ids", []) or []),
        "dynamic_nearby_spots": list(getattr(rec_result, "dynamic_nearby_spots", []) or []),
        "dynamic_hotels": list(getattr(rec_result, "dynamic_hotels", []) or []),
        "dynamic_transit": list(getattr(rec_result, "dynamic_transit", []) or []),
        "dynamic_transport": dict(getattr(rec_result, "dynamic_transport", {}) or {}),
    }
    with _META_LOCK:
        _META_CACHE[analysis_id] = payload
    try:
        _meta_file_path(upload_folder, analysis_id).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        pass


def _load_analysis_metadata(upload_folder: Path, analysis_id: int) -> dict[str, Any] | None:
    with _META_LOCK:
        if analysis_id in _META_CACHE:
            return _META_CACHE[analysis_id]
    meta_path = _meta_file_path(upload_folder, analysis_id)
    if meta_path.exists():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                with _META_LOCK:
                    _META_CACHE[analysis_id] = data
                return data
        except (OSError, json.JSONDecodeError):
            return None
    return None


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    upload_folder = Path(app.config["UPLOAD_FOLDER"])
    upload_folder.mkdir(parents=True, exist_ok=True)

    db_url = app.config.get("DATABASE_URL", Config.DATABASE_URL)
    if db_url != Config.DATABASE_URL:
        from sqlalchemy.orm import scoped_session, sessionmaker

        custom_engine = build_engine(db_url)
        init_db(custom_engine)
        app_session_factory = scoped_session(
            sessionmaker(bind=custom_engine, autoflush=False, expire_on_commit=False)
        )
    else:
        init_db()
        app_session_factory = SessionFactory

    with get_db_session(app_session_factory) as db:
        seed_database(db)
        ensure_env_admin(
            db,
            username=app.config.get("ADMIN_USERNAME", ""),
            email=app.config.get("ADMIN_EMAIL", ""),
            password=app.config.get("ADMIN_PASSWORD", ""),
            password_hash=app.config.get("ADMIN_PASSWORD_HASH", ""),
        )

    @app.before_request
    def load_logged_in_user() -> None:
        user_id = session.get("user_id")
        g.current_user = None
        if user_id:
            with get_db_session(app_session_factory) as db:
                user = db.get(User, user_id)
                if user:
                    _ = user.profile
                    db.expunge_all()
                    g.current_user = user
                else:
                    session.clear()

    @app.teardown_appcontext
    def remove_session(_exc=None) -> None:
        app_session_factory.remove()

    @app.route("/")
    def index():
        with get_db_session(app_session_factory) as db:
            featured = list(
                db.scalars(
                    select(Destination)
                    .order_by(Destination.is_top_500.desc(), Destination.avg_rating.desc(), Destination.id)
                ).all()
            )
            for item in featured:
                db.expunge(item)
        return render_template("index.html", featured=featured, total_places=len(featured))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if session.get("user_id"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            full_name = request.form.get("full_name", "")
            home_city = request.form.get("home_city", "")
            interests = request.form.getlist("interests")
            cats = ",".join(interests) if interests else "temple,nature,heritage"

            with get_db_session(app_session_factory) as db:
                user, err = register_user(
                    db,
                    username=username,
                    email=email,
                    password=password,
                    full_name=full_name,
                    preferred_categories=cats,
                    home_city=home_city,
                )
                if err:
                    flash(err, "error")
                    return render_template("register.html"), 400
                session["user_id"] = user.id
                flash(f"Welcome, {user.username}! Start by uploading a travel photo.", "success")
                next_url = request.args.get("next") or request.form.get("next")
                return redirect(next_url or url_for("dashboard"))

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            if session.get("admin_user_id"):
                with get_db_session(app_session_factory) as db:
                    adm, _ = admin_session_guard(db)
                    if adm:
                        db.expunge_all()
                        return redirect(url_for("admin_dashboard"))
            if session.get("user_id"):
                return redirect(url_for("dashboard"))

        if request.method == "POST":
            identifier = request.form.get("identifier", "").strip()
            password = request.form.get("password", "")
            client_key = f"{request.remote_addr or 'local'}:{identifier.lower()}"

            wait_secs = is_admin_rate_limited(client_key)
            if wait_secs > 0:
                flash(f"Too many failed sign-in attempts. Please wait {wait_secs}s and try again.", "error")
                return render_template("login.html"), 429

            with get_db_session(app_session_factory) as db:
                user = authenticate_user(db, identifier, password)
                if not user:
                    record_admin_failure(client_key)
                    flash("Invalid username/email or password.", "error")
                    return render_template("login.html"), 401

                if user.role not in {"admin", "user"}:
                    session.clear()
                    flash("Account role is unsupported or unauthorized.", "error")
                    return render_template("login.html"), 403

                clear_admin_failures(client_key)
                session["user_id"] = user.id

                if user.role == "admin":
                    timeout_mins = max(5, int(app.config.get("ADMIN_SESSION_TIMEOUT_MINUTES", 30)))
                    session["admin_user_id"] = user.id
                    session["admin_expires_at"] = time.time() + (timeout_mins * 60)
                    flash(f"Signed in as administrator {user.username}.", "success")
                    return redirect(url_for("admin_dashboard"))

                clear_admin_session()
                flash(f"Signed in as {user.username}.", "success")
                next_url = (request.args.get("next") or request.form.get("next") or "").strip()
                # Reject open redirects or admin paths for standard users
                if not next_url.startswith("/") or next_url.startswith("//") or next_url.startswith("/admin"):
                    next_url = ""
                return redirect(next_url or url_for("dashboard"))

        return render_template("login.html")

    @app.route("/logout", methods=["POST", "GET"])
    def logout():
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("index"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        user_id = session["user_id"]
        with get_db_session(app_session_factory) as db:
            recent_uploads = list(
                db.scalars(
                    select(UploadedImage)
                    .where(UploadedImage.user_id == user_id)
                    .order_by(UploadedImage.uploaded_at.desc())
                    .limit(4)
                ).all()
            )
            recent_items = []
            for up in recent_uploads:
                analysis = db.scalar(
                    select(ImageAnalysis).where(ImageAnalysis.uploaded_image_id == up.id)
                )
                dest = None
                if analysis:
                    target_id = analysis.confirmed_destination_id or analysis.predicted_destination_id
                    if target_id:
                        dest = db.get(Destination, target_id)
                recent_items.append({"upload": up, "analysis": analysis, "destination": dest})

            popular_hubs = list(
                db.scalars(
                    select(Destination)
                    .order_by(Destination.is_top_500.desc(), Destination.avg_rating.desc(), Destination.id)
                ).all()
            )
            social_overview = get_friends_overview(db, user_id)

            # Detach before template rendering
            db.expunge_all()

        return render_template(
            "dashboard.html",
            recent_items=recent_items,
            popular_hubs=popular_hubs,
            friend_activities=social_overview["friend_activities"],
        )

    @app.route("/upload", methods=["GET", "POST"])
    @login_required
    def upload():
        user_id = session["user_id"]
        if request.method == "GET":
            with get_db_session(app_session_factory) as db:
                hubs = list(
                    db.scalars(
                        select(Destination)
                        .where(Destination.is_top_500.is_(True))
                        .order_by(Destination.name)
                    ).all()
                )
                db.expunge_all()
            return render_template("upload.html", hubs=hubs)

        image_url = request.form.get("image_url", "").strip()
        scene_hint = request.form.get("scene_hint", "").strip()
        browser_lat = _parse_optional_float(request.form.get("browser_lat"))
        browser_lon = _parse_optional_float(request.form.get("browser_lon"))
        photo_file = request.files.get("photo")

        if photo_file and photo_file.filename:
            processed, err = validate_and_save_upload(photo_file, upload_folder)
            source_url = None
        elif image_url:
            processed, err = validate_and_fetch_image_url(image_url, upload_folder)
            source_url = image_url
        else:
            flash("Please upload a photo or provide a valid public image URL.", "error")
            return redirect(url_for("upload"))

        if err or processed is None:
            flash(err or "Could not process image.", "error")
            return redirect(url_for("upload"))

        with get_db_session(app_session_factory) as db:
            up_row = UploadedImage(
                user_id=user_id,
                file_path=processed.relative_url,
                source_url=source_url,
                exif_lat=processed.exif_lat,
                exif_lon=processed.exif_lon,
                width=processed.width,
                height=processed.height,
            )
            db.add(up_row)
            db.flush()

            rec_result = identify_destination(
                db,
                image_path=processed.saved_path,
                exif_lat=processed.exif_lat,
                exif_lon=processed.exif_lon,
                browser_lat=browser_lat,
                browser_lon=browser_lon,
                scene_hint=scene_hint,
            )

            best_dest = rec_result.best_destination
            analysis = ImageAnalysis(
                uploaded_image_id=up_row.id,
                predicted_destination_id=best_dest.id if best_dest else None,
                confidence_score=rec_result.confidence_score,
                model_used=rec_result.model_used,
                needs_clarification=rec_result.needs_clarification,
                analysis_notes=f"{rec_result.notes} ({processed.quality_note}).",
            )
            db.add(analysis)
            db.flush()

            if best_dest:
                visual_map = {c.destination.id: c.visual_score for c in rec_result.candidates}
                compute_recommendations(
                    db,
                    user_id=user_id,
                    anchor_destination=best_dest,
                    uploaded_image_id=up_row.id,
                    user_lat=processed.exif_lat or browser_lat,
                    user_lon=processed.exif_lon or browser_lon,
                    visual_scores=visual_map,
                )
                db.add(
                    UserActivity(
                        user_id=user_id,
                        activity_type="upload",
                        destination_id=best_dest.id,
                        details=f"Analyzed photo ({round(rec_result.confidence_score * 100)}% match)",
                    )
                )
                db.flush()

            analysis_id = analysis.id

        _save_analysis_metadata(upload_folder, analysis_id, rec_result)
        return redirect(url_for("recommendations", analysis_id=analysis_id))

    @app.route("/recommendations/<int:analysis_id>")
    @login_required
    def recommendations(analysis_id: int):
        user_id = session["user_id"]
        with get_db_session(app_session_factory) as db:
            analysis = db.get(ImageAnalysis, analysis_id)
            if not analysis:
                flash("Analysis record not found.", "error")
                return redirect(url_for("dashboard"))

            upload_row = db.get(UploadedImage, analysis.uploaded_image_id)
            if not upload_row or upload_row.user_id != user_id:
                flash("You do not have permission to view this upload.", "error")
                return redirect(url_for("dashboard"))

            active_dest_id = analysis.confirmed_destination_id or analysis.predicted_destination_id
            active_dest = db.get(Destination, active_dest_id) if active_dest_id else None

            rec_rows = list(
                db.scalars(
                    select(Recommendation)
                    .where(
                        Recommendation.uploaded_image_id == upload_row.id,
                        Recommendation.user_id == user_id,
                    )
                    .order_by(Recommendation.final_score.desc())
                ).all()
            )
            enriched_recs = []
            seen_ids = set()
            for r in rec_rows:
                if r.destination_id in seen_ids:
                    continue
                dest = db.get(Destination, r.destination_id)
                if dest:
                    seen_ids.add(dest.id)
                    enriched_recs.append({"rec": r, "destination": dest})

            all_hubs = list(
                db.scalars(
                    select(Destination)
                    .where(Destination.is_top_500.is_(True))
                    .order_by(Destination.name)
                ).all()
            )
            map_points = [
                {
                    "id": item["destination"].id,
                    "name": item["destination"].name,
                    "lat": item["destination"].latitude,
                    "lon": item["destination"].longitude,
                    "category": item["destination"].category,
                    "score": round(item["rec"].final_score * 100),
                    "url": url_for("destination_detail", dest_id=item["destination"].id),
                }
                for item in enriched_recs
            ]

            dest_bundle = get_destination_details(db, active_dest.id) if active_dest else {}
            for sp in dest_bundle.get("nearby_spots", [])[:6]:
                map_points.append(
                    {
                        "id": f"spot-{sp.id}",
                        "name": sp.name,
                        "lat": sp.latitude,
                        "lon": sp.longitude,
                        "distance_km": sp.distance_km,
                    }
                )

            db.expunge_all()

        dynamic_place = _load_analysis_metadata(upload_folder, analysis_id)
        confirm_hubs = all_hubs
        show_confirm_dropdown = bool(analysis.needs_clarification)
        if dynamic_place and not active_dest:
            rec_status = dynamic_place.get("recognition_status")
            if rec_status == "INTERNATIONAL_LOCATION":
                show_confirm_dropdown = False
            plausible_ids = [int(x) for x in (dynamic_place.get("plausible_destination_ids") or []) if x]
            if plausible_ids and rec_status in {"AMBIGUOUS_LOCATION", "RECOGNIZED_OUTSIDE_DB"}:
                plausible_set = set(plausible_ids)
                confirm_hubs = [h for h in all_hubs if h.id in plausible_set] or all_hubs

            d_lat = dynamic_place.get("latitude")
            d_lon = dynamic_place.get("longitude")
            if d_lat is not None and d_lon is not None:
                map_points.append(
                    {
                        "id": "dynamic-primary",
                        "name": dynamic_place.get("landmark_name") or "Recognized Location",
                        "lat": float(d_lat),
                        "lon": float(d_lon),
                        "url": dynamic_place.get("official_url") or "",
                    }
                )
                for idx, sp in enumerate((dynamic_place.get("dynamic_nearby_spots") or [])[:6], start=1):
                    if sp.get("latitude") is not None and sp.get("longitude") is not None:
                        map_points.append(
                            {
                                "id": f"dyn-spot-{idx}",
                                "name": sp.get("name") or "Nearby attraction",
                                "lat": float(sp["latitude"]),
                                "lon": float(sp["longitude"]),
                                "distance_km": sp.get("distance_km"),
                            }
                        )

        live_transport: dict[str, Any] = {}
        if active_dest and not app.config.get("TESTING"):
            try:
                live_transport = fetch_enriched_transportation(
                    active_dest.name,
                    "",
                    active_dest.latitude,
                    active_dest.longitude,
                    description=active_dest.description or "",
                )
            except Exception:
                live_transport = {}

        return render_template(
            "recommendations.html",
            analysis=analysis,
            upload=upload_row,
            active_dest=active_dest,
            recommendations=enriched_recs,
            dest_bundle=dest_bundle,
            all_hubs=confirm_hubs,
            show_confirm_dropdown=show_confirm_dropdown,
            dynamic_place=dynamic_place,
            live_transport=live_transport,
            map_points=map_points,
        )

    @app.route("/recommendations/<int:analysis_id>/confirm", methods=["POST"])
    @login_required
    def confirm_destination(analysis_id: int):
        user_id = session["user_id"]
        chosen_id = request.form.get("destination_id", type=int)
        if not chosen_id or chosen_id <= 0:
            flash("Please pick a valid destination from the list to confirm.", "error")
            return redirect(url_for("recommendations", analysis_id=analysis_id))

        with get_db_session(app_session_factory) as db:
            analysis = db.get(ImageAnalysis, analysis_id)
            upload_row = db.get(UploadedImage, analysis.uploaded_image_id) if analysis else None
            chosen_dest = db.get(Destination, chosen_id)

            if not analysis or not upload_row or upload_row.user_id != user_id or not chosen_dest:
                flash("Could not confirm destination.", "error")
                return redirect(url_for("dashboard"))

            analysis.confirmed_destination_id = chosen_dest.id
            analysis.needs_clarification = False

            # Clear old recommendation rows for this upload before recomputing around confirmed hub
            old_recs = db.scalars(
                select(Recommendation).where(
                    Recommendation.uploaded_image_id == upload_row.id,
                    Recommendation.user_id == user_id,
                )
            ).all()
            for old in old_recs:
                db.delete(old)
            db.flush()

            compute_recommendations(
                db,
                user_id=user_id,
                anchor_destination=chosen_dest,
                uploaded_image_id=upload_row.id,
                user_lat=upload_row.exif_lat,
                user_lon=upload_row.exif_lon,
            )
            flash(f"Confirmed location as {chosen_dest.name}. Updated nearby cluster!", "success")

        return redirect(url_for("recommendations", analysis_id=analysis_id))

    @app.route("/destination/<int:dest_id>")
    @login_required
    def destination_detail(dest_id: int):
        user_id = session["user_id"]
        radius_km = request.args.get("radius", default=120.0, type=float)
        radius_km = max(5.0, min(500.0, radius_km))

        with get_db_session(app_session_factory) as db:
            bundle = get_destination_details(db, dest_id, radius_km=radius_km)
            if not bundle:
                flash("Destination not found.", "error")
                return redirect(url_for("dashboard"))

            reviews_summary = get_destination_reviews_summary(db, dest_id, user_id)
            dest = bundle["destination"]
            map_points = [
                {
                    "id": dest.id,
                    "name": dest.name,
                    "lat": dest.latitude,
                    "lon": dest.longitude,
                    "is_primary": True,
                }
            ]
            for item in bundle["nearby_places"][:10]:
                d = item["destination"]
                map_points.append(
                    {
                        "id": d.id,
                        "name": d.name,
                        "lat": d.latitude,
                        "lon": d.longitude,
                        "distance_km": item["distance_km"],
                        "is_primary": False,
                        "url": url_for("destination_detail", dest_id=d.id),
                    }
                )
            for sp in bundle.get("nearby_spots", [])[:8]:
                map_points.append(
                    {
                        "id": f"spot-{sp.id}",
                        "name": sp.name,
                        "lat": sp.latitude,
                        "lon": sp.longitude,
                        "distance_km": sp.distance_km,
                        "is_primary": False,
                    }
                )

            db.expunge_all()

        return render_template(
            "destination.html",
            bundle=bundle,
            reviews_summary=reviews_summary,
            radius_km=int(radius_km),
            map_points=map_points,
        )

    @app.route("/destination/<int:dest_id>/review", methods=["POST"])
    @login_required
    def post_review(dest_id: int):
        user_id = session["user_id"]
        rating_value = request.form.get("rating", default=5, type=int)
        title = request.form.get("title", "")
        comment = request.form.get("comment", "")
        visit_date = request.form.get("visit_date") or datetime.now(timezone.utc).strftime("%Y-%m")

        with get_db_session(app_session_factory) as db:
            _, err = submit_review(
                db,
                user_id=user_id,
                destination_id=dest_id,
                rating_value=rating_value,
                title=title,
                comment=comment,
                visit_date=visit_date,
            )
            if err:
                flash(err, "error")
            else:
                flash("Thank you! Your review has been added and compared with community ratings.", "success")
        return redirect(url_for("destination_detail", dest_id=dest_id) + "#reviews")

    @app.route("/friends", methods=["GET", "POST"])
    @login_required
    def friends():
        user_id = session["user_id"]
        if request.method == "POST":
            action = request.form.get("action", "send")
            with get_db_session(app_session_factory) as db:
                if action == "send":
                    target = request.form.get("identifier", "")
                    ok, msg = send_friend_request(db, user_id, target)
                else:
                    conn_id = request.form.get("connection_id", type=int)
                    ok, msg = respond_friend_request(db, conn_id or 0, user_id, action)
                flash(msg, "success" if ok else "error")
            return redirect(url_for("friends"))

        with get_db_session(app_session_factory) as db:
            overview = get_friends_overview(db, user_id)
            db.expunge_all()
        return render_template("friends.html", overview=overview)

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        user_id = session["user_id"]
        if request.method == "POST":
            full_name = request.form.get("full_name", "")
            home_city = request.form.get("home_city", "")
            privacy_level = request.form.get("privacy_level", "friends")
            interests = request.form.getlist("interests")
            with get_db_session(app_session_factory) as db:
                update_user_preferences(db, user_id, full_name, interests, home_city, privacy_level)
            flash("Preferences updated.", "success")
            return redirect(url_for("profile"))

        return render_template("profile.html")

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        """Legacy admin-login route preserved as a clean redirect to the unified /login page."""
        return redirect(url_for("login"))

    @app.route("/admin")
    def admin_dashboard():
        with get_db_session(app_session_factory) as db:
            admin_user, reason = admin_session_guard(db)
            if not admin_user:
                if reason == "forbidden":
                    abort(403)
                if reason == "expired":
                    flash("Administrator session expired. Please sign in again.", "info")
                else:
                    flash("Please sign in with an administrator account to continue.", "info")
                return redirect(url_for("login"))

            stats = {
                "destinations": db.scalar(select(func.count(Destination.id))) or 0,
                "nearby_spots": db.scalar(select(func.count(NearbySpot.id))) or 0,
                "amenities": db.scalar(select(func.count(LocalAmenity.id))) or 0,
                "transit_routes": db.scalar(select(func.count(TransitRoute.id))) or 0,
                "users": db.scalar(select(func.count(User.id))) or 0,
                "uploads": db.scalar(select(func.count(UploadedImage.id))) or 0,
                "analyses": db.scalar(select(func.count(ImageAnalysis.id))) or 0,
            }
            recent_analyses = list(
                db.scalars(select(ImageAnalysis).order_by(ImageAnalysis.id.desc()).limit(10)).all()
            )
            users_list = list(
                db.scalars(select(User).order_by(User.id.asc()).limit(25)).all()
            )
            account_rows = [
                {
                    "id": u.id,
                    "username": u.username,
                    "masked_email": mask_email(u.email),
                    "role": u.role,
                    "created_at": u.created_at.strftime("%Y-%m-%d") if u.created_at else "—",
                }
                for u in users_list
            ]
            db_dialect = db.bind.dialect.name.upper() if db.bind else "SQL"
            db.expunge_all()

        sys_info = {
            "gemini_model": app.config.get("GEMINI_MODEL", Config.GEMINI_MODEL),
            "threshold": app.config.get("CONFIDENCE_THRESHOLD", Config.CONFIDENCE_THRESHOLD),
            "db_dialect": db_dialect,
            "gemini_configured": bool(app.config.get("GEMINI_API_KEY", Config.GEMINI_API_KEY)),
        }
        return render_template(
            "admin_dashboard.html",
            admin_user=admin_user,
            stats=stats,
            recent_analyses=recent_analyses,
            account_rows=account_rows,
            sys_info=sys_info,
            csrf_token=get_admin_csrf_token(),
            session_minutes=max(5, int(app.config.get("ADMIN_SESSION_TIMEOUT_MINUTES", 30))),
        )

    @app.route("/admin/logout", methods=["POST"])
    def admin_logout():
        if not validate_admin_csrf(request.form.get("_csrf_token")):
            abort(403)
        session.clear()
        flash("Signed out securely.", "info")
        return redirect(url_for("login"))

    @app.route("/api/chatbot/history", methods=["GET"])
    def chatbot_history():
        sid = get_or_create_chatbot_sid()
        csrf_token = get_chatbot_csrf_token()
        history = CHATBOT_SESSION_STORE.get_history(sid)
        api_key = (app.config.get("SARVAM_API_KEY") or "").strip()
        return jsonify(
            {
                "ok": True,
                "configured": bool(api_key),
                "model": app.config.get("SARVAM_MODEL", Config.SARVAM_MODEL),
                "stt_model": app.config.get("SARVAM_STT_MODEL", Config.SARVAM_STT_MODEL),
                "tts_model": app.config.get("SARVAM_TTS_MODEL", Config.SARVAM_TTS_MODEL),
                "tts_speaker": app.config.get("SARVAM_TTS_SPEAKER", Config.SARVAM_TTS_SPEAKER),
                "csrf_token": csrf_token,
                "max_input_chars": int(
                    app.config.get("CHATBOT_MAX_INPUT_CHARS", Config.CHATBOT_MAX_INPUT_CHARS)
                ),
                "languages": list(CHATBOT_LANGUAGES),
                "routes": get_public_route_registry(),
                "history": history,
            }
        )

    @app.route("/api/chatbot/message", methods=["POST"])
    def chatbot_message():
        if not validate_chatbot_csrf(request.headers.get("X-CSRF-Token")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "csrf_invalid",
                        "error": "Chat session expired. Please refresh and try again.",
                    }
                ),
                403,
            )

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "invalid_json",
                        "error": "Invalid request payload.",
                    }
                ),
                400,
            )

        sid = get_or_create_chatbot_sid()
        rate_limit = int(
            app.config.get("CHATBOT_RATE_LIMIT_PER_MIN", Config.CHATBOT_RATE_LIMIT_PER_MIN)
        )
        client_key = f"{request.remote_addr or 'local'}:{sid}"
        retry_after = CHATBOT_RATE_LIMITER.check_and_record(client_key, rate_limit)
        if retry_after > 0:
            resp = jsonify(
                {
                    "ok": False,
                    "code": "rate_limited",
                    "error": f"You are sending messages too quickly. Please wait {retry_after}s.",
                    "retry_after": retry_after,
                }
            )
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp

        is_authenticated = bool(g.current_user)
        is_admin = False
        if is_authenticated and session.get("admin_user_id"):
            with get_db_session(app_session_factory) as db:
                adm_user, _ = admin_session_guard(db)
                is_admin = bool(adm_user)
                db.expunge_all()

        result = process_chatbot_turn(
            sid=sid,
            raw_message=payload.get("message"),
            language_hint=str(payload.get("language_hint") or "auto").strip().lower(),
            page_context=payload.get("page_context"),
            api_key=(app.config.get("SARVAM_API_KEY") or "").strip(),
            api_url=str(app.config.get("SARVAM_API_URL", Config.SARVAM_API_URL)).strip(),
            model=str(app.config.get("SARVAM_MODEL", Config.SARVAM_MODEL)).strip(),
            timeout_seconds=float(
                app.config.get("SARVAM_TIMEOUT_SECONDS", Config.SARVAM_TIMEOUT_SECONDS)
            ),
            temperature=float(app.config.get("SARVAM_TEMPERATURE", Config.SARVAM_TEMPERATURE)),
            max_tokens=int(app.config.get("SARVAM_MAX_TOKENS", Config.SARVAM_MAX_TOKENS)),
            max_history_turns=int(
                app.config.get("CHATBOT_MAX_HISTORY_TURNS", Config.CHATBOT_MAX_HISTORY_TURNS)
            ),
            max_input_chars=int(
                app.config.get("CHATBOT_MAX_INPUT_CHARS", Config.CHATBOT_MAX_INPUT_CHARS)
            ),
            is_authenticated=is_authenticated,
            is_admin=is_admin,
        )

        if not result.ok:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": result.error_code,
                        "error": result.error_message,
                    }
                ),
                result.http_status,
            )

        return jsonify(
            {
                "ok": True,
                "model": result.model,
                "reply": result.assistant_message,
                "navigation": result.navigation,
                "history_count": result.history_count,
            }
        )

    @app.route("/api/chatbot/transcribe", methods=["POST"])
    def chatbot_transcribe():
        if not validate_chatbot_csrf(request.headers.get("X-CSRF-Token")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "csrf_invalid",
                        "error": "Chat session expired. Please refresh and try again.",
                    }
                ),
                403,
            )

        sid = get_or_create_chatbot_sid()
        rate_limit = int(
            app.config.get("CHATBOT_RATE_LIMIT_PER_MIN", Config.CHATBOT_RATE_LIMIT_PER_MIN)
        )
        client_key = f"{request.remote_addr or 'local'}:{sid}"
        retry_after = CHATBOT_RATE_LIMITER.check_and_record(client_key, rate_limit)
        if retry_after > 0:
            resp = jsonify(
                {
                    "ok": False,
                    "code": "rate_limited",
                    "error": f"Voice requests are limited. Please wait {retry_after}s.",
                    "retry_after": retry_after,
                }
            )
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp

        audio_file = request.files.get("audio")
        if not audio_file:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "missing_audio",
                        "error": "No audio recording was provided.",
                    }
                ),
                400,
            )

        max_bytes = int(app.config.get("SARVAM_STT_MAX_BYTES", Config.SARVAM_STT_MAX_BYTES))
        audio_bytes = audio_file.read(max_bytes + 1)
        if len(audio_bytes) > max_bytes:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "audio_too_large",
                        "error": "Recording exceeded the maximum allowed audio size (5 MB / 30 seconds).",
                    }
                ),
                413,
            )

        result = transcribe_audio_with_sarvam(
            audio_bytes=audio_bytes,
            content_type=audio_file.mimetype or "",
            language_hint=str(request.form.get("language_hint") or "auto").strip().lower(),
            api_key=(app.config.get("SARVAM_API_KEY") or "").strip(),
            stt_url=str(app.config.get("SARVAM_STT_URL", Config.SARVAM_STT_URL)).strip(),
            stt_model=str(app.config.get("SARVAM_STT_MODEL", Config.SARVAM_STT_MODEL)).strip(),
            stt_mode=str(app.config.get("SARVAM_STT_MODE", Config.SARVAM_STT_MODE)).strip(),
            timeout_seconds=float(
                app.config.get("SARVAM_STT_TIMEOUT_SECONDS", Config.SARVAM_STT_TIMEOUT_SECONDS)
            ),
            max_bytes=max_bytes,
        )

        if not result.ok:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": result.error_code,
                        "error": result.error_message,
                    }
                ),
                result.http_status,
            )

        return jsonify(
            {
                "ok": True,
                "transcript": result.transcript,
                "detected_language": result.detected_language,
                "model": result.model,
            }
        )

    @app.route("/api/chatbot/tts", methods=["POST"])
    def chatbot_tts():
        if not validate_chatbot_csrf(request.headers.get("X-CSRF-Token")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "csrf_invalid",
                        "error": "Chat session expired. Please refresh and try again.",
                    }
                ),
                403,
            )

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "invalid_json",
                        "error": "Invalid TTS request payload.",
                    }
                ),
                400,
            )

        sid = get_or_create_chatbot_sid()
        base_limit = int(
            app.config.get("CHATBOT_RATE_LIMIT_PER_MIN", Config.CHATBOT_RATE_LIMIT_PER_MIN)
        )
        tts_limit = int(app.config.get("CHATBOT_TTS_RATE_LIMIT_PER_MIN", max(35, base_limit * 2)))
        client_key = f"{request.remote_addr or 'local'}:{sid}"
        retry_after = CHATBOT_TTS_RATE_LIMITER.check_and_record(client_key, tts_limit)
        if retry_after > 0:
            resp = jsonify(
                {
                    "ok": False,
                    "code": "rate_limited",
                    "error": f"Voice synthesis limit reached. Please wait {retry_after}s.",
                    "retry_after": retry_after,
                }
            )
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp

        result = synthesize_speech_with_sarvam(
            raw_text=payload.get("text"),
            language_hint=str(payload.get("language_hint") or "auto").strip().lower(),
            api_key=(app.config.get("SARVAM_API_KEY") or "").strip(),
            tts_url=str(app.config.get("SARVAM_TTS_URL", Config.SARVAM_TTS_URL)).strip(),
            tts_model=str(app.config.get("SARVAM_TTS_MODEL", Config.SARVAM_TTS_MODEL)).strip(),
            tts_speaker=str(app.config.get("SARVAM_TTS_SPEAKER", Config.SARVAM_TTS_SPEAKER)).strip(),
            pace=float(app.config.get("SARVAM_TTS_PACE", Config.SARVAM_TTS_PACE)),
            temperature=float(
                app.config.get("SARVAM_TTS_TEMPERATURE", Config.SARVAM_TTS_TEMPERATURE)
            ),
            codec=str(app.config.get("SARVAM_TTS_CODEC", Config.SARVAM_TTS_CODEC)).strip().lower(),
            sample_rate=int(
                app.config.get("SARVAM_TTS_SAMPLE_RATE", Config.SARVAM_TTS_SAMPLE_RATE)
            ),
            timeout_seconds=float(
                app.config.get("SARVAM_TTS_TIMEOUT_SECONDS", Config.SARVAM_TTS_TIMEOUT_SECONDS)
            ),
            max_chars=int(app.config.get("SARVAM_TTS_MAX_CHARS", Config.SARVAM_TTS_MAX_CHARS)),
        )

        if not result.ok:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": result.error_code,
                        "error": result.error_message,
                    }
                ),
                result.http_status,
            )

        return jsonify(
            {
                "ok": True,
                "audio_base64": result.audio_base64,
                "content_type": result.content_type,
                "language_code": result.language_code,
                "model": result.model,
                "speaker": result.speaker,
                "cached": result.cached,
            }
        )

    @app.route("/api/chatbot/clear", methods=["POST"])
    def chatbot_clear():
        if not validate_chatbot_csrf(request.headers.get("X-CSRF-Token")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "csrf_invalid",
                        "error": "Chat session expired. Please refresh and try again.",
                    }
                ),
                403,
            )
        sid = get_or_create_chatbot_sid()
        CHATBOT_SESSION_STORE.clear(sid)
        return jsonify({"ok": True, "history": []})

    return app


def _find_exclusive_free_port(candidates: list[int]) -> int:
    """Bind with SO_EXCLUSIVEADDRUSE on Windows so no existing process can shadow our port."""
    import socket

    for port in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", port))
            return port
        except OSError:
            continue
        finally:
            sock.close()
    raise RuntimeError("No free exclusive local port found.")


if __name__ == "__main__":
    chosen_port = _find_exclusive_free_port([5891, 5892, 5893, 5894, 5895, 8765, 8766])
    application = create_app()
    print(f"Starting Destinex AI exclusively on http://127.0.0.1:{chosen_port}", flush=True)
    application.run(debug=False, use_reloader=False, host="127.0.0.1", port=chosen_port)