"""Tests for isolated Sarvam AI Travel Assistant Chatbot endpoints, context, security, and UI."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app  # noqa: E402
from modules.sarvam_chatbot import (  # noqa: E402
    CHATBOT_CORE_SYSTEM_PROMPT,
    RATE_LIMITER,
    SESSION_STORE,
    TTS_CACHE,
    TTS_RATE_LIMITER,
    detect_tts_language_code,
    optimize_text_for_speech,
)


@pytest.fixture()
def chat_client(tmp_path):
    RATE_LIMITER.reset()
    db_file = tmp_path / "test_chatbot.db"
    upload_dir = tmp_path / "uploads"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": f"sqlite:///{db_file.as_posix()}",
            "UPLOAD_FOLDER": upload_dir,
            "SECRET_KEY": "test-chatbot-secret",
            "SARVAM_API_KEY": "test-sarvam-secret-value-do-not-leak",
            "SARVAM_MODEL": "sarvam-105b-conversations",
            "CHATBOT_MAX_HISTORY_TURNS": 2,
            "CHATBOT_MAX_INPUT_CHARS": 120,
            "CHATBOT_RATE_LIMIT_PER_MIN": 4,
        }
    )
    with app.test_client() as client:
        yield app, client


def _get_csrf(client) -> tuple[str, dict]:
    res = client.get("/api/chatbot/history")
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert "test-sarvam-secret-value-do-not-leak" not in res.get_data(as_text=True)
    return data["csrf_token"], data


def test_widget_markup_rendered_and_never_leaks_api_key(chat_client):
    _app, client = chat_client
    for path in ("/", "/login"):
        res = client.get(path)
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "destinexChatbotRoot" in html
        assert "dxChatLauncher" in html
        assert "Destinex AI Travel Assistant" in html
        assert "/static/css/chatbot.css" in html
        assert "/static/js/chatbot.js" in html
        assert "test-sarvam-secret-value-do-not-leak" not in html


def test_csrf_and_input_validation(chat_client):
    _app, client = chat_client
    csrf, _ = _get_csrf(client)

    # Missing CSRF token rejected
    no_csrf = client.post("/api/chatbot/message", json={"message": "Hi"})
    assert no_csrf.status_code == 403

    # Clear without CSRF rejected
    clear_no_csrf = client.post("/api/chatbot/clear", json={})
    assert clear_no_csrf.status_code == 403

    # Empty message rejected
    empty_res = client.post(
        "/api/chatbot/message",
        json={"message": "   "},
        headers={"X-CSRF-Token": csrf},
    )
    assert empty_res.status_code == 400
    assert empty_res.get_json()["code"] == "invalid_input"

    # Over-length message rejected
    long_res = client.post(
        "/api/chatbot/message",
        json={"message": "a" * 121},
        headers={"X-CSRF-Token": csrf},
    )
    assert long_res.status_code == 400
    assert long_res.get_json()["code"] == "invalid_input"


def test_unconfigured_api_key_handled_gracefully(tmp_path):
    RATE_LIMITER.reset()
    db_file = tmp_path / "test_unconfigured.db"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": f"sqlite:///{db_file.as_posix()}",
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "SECRET_KEY": "test-unconf-secret",
            "SARVAM_API_KEY": "",
        }
    )
    with app.test_client() as client:
        csrf, meta = _get_csrf(client)
        assert meta["configured"] is False
        res = client.post(
            "/api/chatbot/message",
            json={"message": "Best places in Goa?"},
            headers={"X-CSRF-Token": csrf},
        )
        assert res.status_code == 503
        body = res.get_json()
        assert body["ok"] is False
        assert body["code"] == "not_configured"


def test_sarvam_conversation_context_multilingual_and_clear(chat_client):
    _app, client = chat_client
    csrf, _ = _get_csrf(client)

    captured_payloads = []

    def fake_post(url, headers=None, json=None, timeout=None):
        captured_payloads.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        if len(captured_payloads) == 1:
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "Tirupati and Coorg are wonderful choices!"}}]
            }
        else:
            mock_resp.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "content": "తప్పకుండా! కూర్గ్‌కు 3 రోజుల బడ్జెట్ ట్రిప్‌లో అబ్బే ఫాల్స్ మరియు రాజాస్ సీట్ చూడవచ్చు."
                        }
                    }
                ]
            }
        return mock_resp

    with patch("modules.sarvam_chatbot.requests.post", side_effect=fake_post):
        r1 = client.post(
            "/api/chatbot/message",
            json={
                "message": "Suggest weekend places in South India",
                "language_hint": "auto",
                "page_context": {"path": "/dashboard", "title": "Explore — Destinex AI"},
            },
            headers={"X-CSRF-Token": csrf},
        )
        assert r1.status_code == 200
        d1 = r1.get_json()
        assert d1["ok"] is True
        assert "Tirupati" in d1["reply"]["content"]

        # Verify Sarvam V2 URL, auth header, model, and verbatim system prompt
        assert captured_payloads[0]["url"] == "https://api.sarvam.ai/v2/chat/completions"
        assert captured_payloads[0]["headers"]["api-subscription-key"] == "test-sarvam-secret-value-do-not-leak"
        assert captured_payloads[0]["json"]["model"] == "sarvam-105b-conversations"
        assert CHATBOT_CORE_SYSTEM_PROMPT in captured_payloads[0]["json"]["messages"][0]["content"]

        # Follow-up multilingual Telugu turn retains context
        r2 = client.post(
            "/api/chatbot/message",
            json={"message": "కూర్గ్ గురించి తెలుగులో చెప్పండి", "language_hint": "te"},
            headers={"X-CSRF-Token": csrf},
        )
        assert r2.status_code == 200
        d2 = r2.get_json()
        assert "కూర్గ్" in d2["reply"]["content"]

        msgs_turn2 = captured_payloads[1]["json"]["messages"]
        assert any("Suggest weekend places in South India" in m["content"] for m in msgs_turn2)
        assert any("Tirupati and Coorg" in m["content"] for m in msgs_turn2)

    # History endpoint returns persisted temporary turns
    hist = client.get("/api/chatbot/history").get_json()["history"]
    assert len(hist) == 4

    # Clear resets temporary session history cleanly
    cleared = client.post("/api/chatbot/clear", json={}, headers={"X-CSRF-Token": csrf})
    assert cleared.status_code == 200
    assert client.get("/api/chatbot/history").get_json()["history"] == []


def test_sarvam_error_handling_and_rate_limiting(chat_client):
    _app, client = chat_client
    csrf, _ = _get_csrf(client)

    with patch("modules.sarvam_chatbot.requests.post", side_effect=requests.Timeout("timed out")):
        res_timeout = client.post(
            "/api/chatbot/message",
            json={"message": "Plan Jaipur"},
            headers={"X-CSRF-Token": csrf},
        )
        assert res_timeout.status_code == 504
        assert res_timeout.get_json()["code"] == "timeout"
        assert "test-sarvam-secret-value-do-not-leak" not in res_timeout.get_data(as_text=True)

    mock_500 = MagicMock(status_code=500)
    with patch("modules.sarvam_chatbot.requests.post", return_value=mock_500):
        for _ in range(3):
            res_ok_limit = client.post(
                "/api/chatbot/message",
                json={"message": "Plan Jaipur"},
                headers={"X-CSRF-Token": csrf},
            )
            assert res_ok_limit.status_code == 502

    # 5th request in window triggers local per-session rate limiter (CHATBOT_RATE_LIMIT_PER_MIN=4)
    limited = client.post(
        "/api/chatbot/message",
        json={"message": "Plan Jaipur"},
        headers={"X-CSRF-Token": csrf},
    )
    assert limited.status_code == 429
    assert limited.get_json()["code"] == "rate_limited"
    assert "Retry-After" in limited.headers


def test_speech_to_text_validation_and_sarvam_transcription(tmp_path):
    RATE_LIMITER.reset()
    upload_dir = tmp_path / "uploads"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": f"sqlite:///{(tmp_path / 'test_stt.db').as_posix()}",
            "UPLOAD_FOLDER": upload_dir,
            "SECRET_KEY": "test-stt-secret",
            "SARVAM_API_KEY": "test-sarvam-stt-secret",
            "SARVAM_STT_MODEL": "saaras:v4",
            "CHATBOT_RATE_LIMIT_PER_MIN": 10,
        }
    )
    with app.test_client() as client:
        csrf = client.get("/api/chatbot/history").get_json()["csrf_token"]

        # Reject missing CSRF
        assert (
            client.post(
                "/api/chatbot/transcribe",
                data={"audio": (io.BytesIO(b"\x00" * 512), "clip.webm", "audio/webm")},
                content_type="multipart/form-data",
            ).status_code
            == 403
        )

        # Reject unsupported MIME type
        bad_mime = client.post(
            "/api/chatbot/transcribe",
            data={"audio": (io.BytesIO(b"MZ" * 200), "bad.exe", "application/x-msdownload")},
            content_type="multipart/form-data",
            headers={"X-CSRF-Token": csrf},
        )
        assert bad_mime.status_code == 400
        assert bad_mime.get_json()["code"] == "unsupported_audio"

        # Reject too-small empty audio
        tiny = client.post(
            "/api/chatbot/transcribe",
            data={"audio": (io.BytesIO(b"1234"), "empty.webm", "audio/webm")},
            content_type="multipart/form-data",
            headers={"X-CSRF-Token": csrf},
        )
        assert tiny.status_code == 400
        assert tiny.get_json()["code"] == "empty_audio"

        captured = []

        def fake_stt(url, headers=None, data=None, files=None, timeout=None):
            captured.append({"url": url, "headers": headers, "data": data, "files": files})
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "transcript": "హోమ్ పేజ్ ఓపెన్ చేయి",
                "language_code": "te-IN",
            }
            return resp

        audio_bytes = b"OggS" + (b"\x11" * 512)
        with patch("modules.sarvam_chatbot.requests.post", side_effect=fake_stt):
            ok_res = client.post(
                "/api/chatbot/transcribe",
                data={
                    "audio": (io.BytesIO(audio_bytes), "voice.webm", "audio/webm;codecs=opus"),
                    "language_hint": "auto",
                },
                content_type="multipart/form-data",
                headers={"X-CSRF-Token": csrf},
            )
        assert ok_res.status_code == 200
        body = ok_res.get_json()
        assert body["ok"] is True
        assert body["transcript"] == "హోమ్ పేజ్ ఓపెన్ చేయి"
        assert body["detected_language"] == "te-IN"
        assert captured[0]["url"] == "https://api.sarvam.ai/speech-to-text"
        assert captured[0]["data"]["model"] == "saaras:v4"
        assert captured[0]["data"]["language_code"] == "unknown"
        assert captured[0]["data"]["mode"] == "codemix"
        assert captured[0]["headers"]["api-subscription-key"] == "test-sarvam-stt-secret"
        # Audio is never stored on disk
        assert list(upload_dir.glob("*")) == []


def test_navigation_intent_and_role_authorization(tmp_path):
    RATE_LIMITER.reset()
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": f"sqlite:///{(tmp_path / 'test_nav.db').as_posix()}",
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "SECRET_KEY": "test-nav-secret",
            "SARVAM_API_KEY": "test-sarvam-nav-secret",
            "ADMIN_USERNAME": "nav_admin",
            "ADMIN_EMAIL": "navadmin@destinex.test",
            "ADMIN_PASSWORD": "StrongAdminPass!2026",
            "CHATBOT_RATE_LIMIT_PER_MIN": 30,
        }
    )

    def _mock_nav_reply(intent: str, action: str | None, target: str | None, msg: str):
        m = MagicMock()
        m.status_code = 200
        m.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": intent,
                                "action": action,
                                "target": target,
                                "message": msg,
                            }
                        )
                    }
                }
            ]
        }
        return m

    with app.test_client() as client:
        csrf = client.get("/api/chatbot/history").get_json()["csrf_token"]

        # 1. Guest navigates to public login page
        with patch(
            "modules.sarvam_chatbot.requests.post",
            return_value=_mock_nav_reply("navigation", "navigate", "login", "Opening the login page."),
        ):
            r_login = client.post(
                "/api/chatbot/message",
                json={"message": "Go to login"},
                headers={"X-CSRF-Token": csrf},
            ).get_json()
            assert r_login["ok"] is True
            assert r_login["navigation"]["url"] == "/login"

        # 2. Informational question about login page MUST NOT trigger navigation
        with patch(
            "modules.sarvam_chatbot.requests.post",
            return_value=_mock_nav_reply(
                "navigation", "navigate", "login", "The login page lets you sign in securely."
            ),
        ):
            r_q = client.post(
                "/api/chatbot/message",
                json={"message": "What is the purpose of the login page?"},
                headers={"X-CSRF-Token": csrf},
            ).get_json()
            assert r_q["navigation"] is None

        # 3. Unauthenticated request for protected dashboard redirects to login workflow
        with patch(
            "modules.sarvam_chatbot.requests.post",
            return_value=_mock_nav_reply("navigation", "navigate", "dashboard", "Opening dashboard."),
        ):
            r_dash_guest = client.post(
                "/api/chatbot/message",
                json={"message": "Open my dashboard"},
                headers={"X-CSRF-Token": csrf},
            ).get_json()
            assert r_dash_guest["navigation"]["url"] == "/login?next=/dashboard"

        # 4. Arbitrary/external target generated by model is blocked cleanly
        with patch(
            "modules.sarvam_chatbot.requests.post",
            return_value=_mock_nav_reply("navigation", "navigate", "https://evil.example", "Redirecting."),
        ):
            r_evil = client.post(
                "/api/chatbot/message",
                json={"message": "Open evil site"},
                headers={"X-CSRF-Token": csrf},
            ).get_json()
            assert r_evil["navigation"] is None

        # 5. Sign in as regular user (asha@travel.local)
        client.post("/login", data={"identifier": "asha@travel.local", "password": "travel123"})
        csrf_user = client.get("/api/chatbot/history").get_json()["csrf_token"]

        # Regular user can navigate to /profile via "Open settings" & deterministic Telugu fallback
        with patch(
            "modules.sarvam_chatbot.requests.post",
            return_value=_mock_nav_reply("navigation", "navigate", "settings", "Opening profile & settings."),
        ):
            r_settings = client.post(
                "/api/chatbot/message",
                json={"message": "Open settings"},
                headers={"X-CSRF-Token": csrf_user},
            ).get_json()
            assert r_settings["navigation"]["url"] == "/profile"

        # Deterministic Telugu command fallback even if model responds with plain conversation text
        plain_mock = MagicMock(status_code=200)
        plain_mock.json.return_value = {"choices": [{"message": {"content": "హోమ్ పేజ్ తెరుస్తున్నాను."}}]}
        with patch("modules.sarvam_chatbot.requests.post", return_value=plain_mock):
            r_te_nav = client.post(
                "/api/chatbot/message",
                json={"message": "హోమ్ పేజ్ ఓపెన్ చేయి"},
                headers={"X-CSRF-Token": csrf_user},
            ).get_json()
            assert r_te_nav["navigation"]["url"] == "/"

        # Regular user MUST be denied admin dashboard navigation
        with patch(
            "modules.sarvam_chatbot.requests.post",
            return_value=_mock_nav_reply("navigation", "navigate", "admin", "Opening admin."),
        ):
            r_admin_denied = client.post(
                "/api/chatbot/message",
                json={"message": "Open admin dashboard"},
                headers={"X-CSRF-Token": csrf_user},
            ).get_json()
            assert r_admin_denied["navigation"] is None
            assert "access denied" in r_admin_denied["reply"]["content"].lower()

        # 6. Sign in as verified Admin -> allowed to navigate to /admin
        client.get("/logout")
        client.post("/login", data={"identifier": "navadmin@destinex.test", "password": "StrongAdminPass!2026"})
        csrf_admin = client.get("/api/chatbot/history").get_json()["csrf_token"]
        with patch(
            "modules.sarvam_chatbot.requests.post",
            return_value=_mock_nav_reply("navigation", "navigate", "admin", "Opening Admin Console."),
        ):
            r_admin_ok = client.post(
                "/api/chatbot/message",
                json={"message": "Open admin dashboard"},
                headers={"X-CSRF-Token": csrf_admin},
            ).get_json()
            assert r_admin_ok["navigation"]["url"] == "/admin"


def test_travel_color_palette_tokens_configured():
    css_text = (ROOT_DIR / "static" / "css" / "style.css").read_text(encoding="utf-8")
    for expected in [
        "--bg: #f8faf7",
        "--bg-low: #e8f3ef",
        "--surface: #ffffff",
        "--ink: #102a43",
        "--accent: #0f766e",
        "--accent-hover: #115e59",
        "--gold: #f59e0b",
        "--text: #172b36",
        "--ink-muted: #64748b",
        "--border: #dce7e3",
        "--veg: #16a34a",
        "--nonveg: #dc2626",
    ]:
        assert expected in css_text


def test_speech_content_optimization_and_language_detection():
    raw = (
        "### Top Spots in **Kerala** 🌴\n"
        "- Visit [Alleppey](https://example.com/alleppey) (~₹1,500 budget, 12.5 km away, 95% scenic)\n"
        "- See `https://example.com/raw-url` and $50 boat rides\n"
        "```python\nprint('secret')\n```"
    )
    cleaned = optimize_text_for_speech(raw)
    assert "###" not in cleaned
    assert "**" not in cleaned
    assert "https://" not in cleaned
    assert "🌴" not in cleaned
    assert "1500 rupees" in cleaned
    assert "12.5 kilometers" in cleaned
    assert "95 percent" in cleaned
    assert "50 dollars" in cleaned
    assert "Alleppey" in cleaned

    assert detect_tts_language_code("Visit Munnar in Kerala", "auto") == "en-IN"
    assert detect_tts_language_code("విశాఖపట్నంలో అరకు లోయ అందంగా ఉంటుంది.", "auto") == "te-IN"
    assert detect_tts_language_code("गोवा घूमने का सबसे अच्छा समय नवंबर से फरवरी है।", "auto") == "hi-IN"
    assert detect_tts_language_code("சென்னை மெரினா கடற்கரை", "auto") == "ta-IN"
    assert detect_tts_language_code("ಬೆಂಗಳೂರು ಲಾಲ್‌ಬಾಗ்", "auto") == "kn-IN"
    assert detect_tts_language_code("മൂന്നാർ തേയിലത്തോട്ടങ്ങൾ", "auto") == "ml-IN"


def test_tts_endpoint_caching_csrf_and_errors(tmp_path):
    RATE_LIMITER.reset()
    TTS_RATE_LIMITER.reset()
    TTS_CACHE.clear()
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": f"sqlite:///{(tmp_path / 'test_tts.db').as_posix()}",
            "UPLOAD_FOLDER": tmp_path / "uploads",
            "SECRET_KEY": "test-tts-secret",
            "SARVAM_API_KEY": "test-sarvam-tts-secret",
            "SARVAM_TTS_MODEL": "bulbul:v3",
            "SARVAM_TTS_SPEAKER": "priya",
            "CHATBOT_TTS_RATE_LIMIT_PER_MIN": 4,
        }
    )
    with app.test_client() as client:
        hist = client.get("/api/chatbot/history").get_json()
        csrf = hist["csrf_token"]
        assert hist["tts_model"] == "bulbul:v3"
        assert hist["tts_speaker"] == "priya"

        # CSRF enforced
        assert client.post("/api/chatbot/tts", json={"text": "Hello"}).status_code == 403

        # Empty input rejected
        assert (
            client.post("/api/chatbot/tts", json={"text": "  "}, headers={"X-CSRF-Token": csrf}).status_code
            == 400
        )

        tts_calls = []

        def fake_tts(url, headers=None, json=None, timeout=None):
            tts_calls.append({"url": url, "headers": headers, "json": json})
            m = MagicMock()
            m.status_code = 200
            m.json.return_value = {"request_id": "req_1", "audios": ["SUQzBAAAAAA="]}
            return m

        with patch("modules.sarvam_chatbot.requests.post", side_effect=fake_tts):
            # 1st call hits Sarvam TTS
            r1 = client.post(
                "/api/chatbot/tts",
                json={"text": "**గోవా** ట్రిప్ — ₹2,000 బడ్జెట్!", "language_hint": "auto"},
                headers={"X-CSRF-Token": csrf},
            )
            assert r1.status_code == 200
            d1 = r1.get_json()
            assert d1["ok"] is True
            assert d1["cached"] is False
            assert d1["language_code"] == "te-IN"
            assert d1["content_type"] == "audio/mpeg"
            assert d1["audio_base64"] == "SUQzBAAAAAA="
            assert len(tts_calls) == 1
            assert tts_calls[0]["url"] == "https://api.sarvam.ai/text-to-speech"
            assert tts_calls[0]["headers"]["api-subscription-key"] == "test-sarvam-tts-secret"
            assert tts_calls[0]["json"]["model"] == "bulbul:v3"
            assert tts_calls[0]["json"]["speaker"] == "priya"
            assert tts_calls[0]["json"]["target_language_code"] == "te-IN"
            assert "**" not in tts_calls[0]["json"]["text"]

            # 2nd identical replay hits in-memory TTS_CACHE (zero extra Sarvam API calls!)
            r2 = client.post(
                "/api/chatbot/tts",
                json={"text": "**గోవా** ట్రిప్ — ₹2,000 బడ్జెట్!", "language_hint": "auto"},
                headers={"X-CSRF-Token": csrf},
            )
            assert r2.status_code == 200
            assert r2.get_json()["cached"] is True
            assert len(tts_calls) == 1

        # Upstream error handled cleanly
        with patch("modules.sarvam_chatbot.requests.post", side_effect=requests.Timeout("slow")):
            r_err = client.post(
                "/api/chatbot/tts",
                json={"text": "Unique uncached timeout test"},
                headers={"X-CSRF-Token": csrf},
            )
            assert r_err.status_code == 504
            assert "test-sarvam-tts-secret" not in r_err.get_data(as_text=True)

        # 5th call triggers rate limit (CHATBOT_TTS_RATE_LIMIT_PER_MIN=4)
        for idx in range(2):
            r_lim = client.post(
                "/api/chatbot/tts",
                json={"text": f"Uncached rate check {idx}"},
                headers={"X-CSRF-Token": csrf},
            )
        assert r_lim.status_code == 429
        assert r_lim.get_json()["code"] == "rate_limited"
