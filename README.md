# AI-Enhanced Photo-Based Travel Recommendation System (`YatraLens`)

A modular Flask web application that identifies landmarks from uploaded photos or image URLs (with or without EXIF GPS metadata), discovers nearby destination clusters across India, blends friend ratings and preferences, and displays stays, food spots, bus routes, and interactive maps.

## Directory Structure

```text
Travel_Recommendation_System/
├── app.py                   # Flask app factory & HTTP routes
├── config.py                # SQLite/MySQL config, upload limits & scoring weights
├── requirements.txt
├── database/
│   ├── db_connection.py     # SQLAlchemy engine & session scope
│   ├── models.py            # 13 ORM models matching schema.sql
│   ├── schema.sql           # MySQL 8.0 DDL schema
│   └── seed_data.py         # Tirupati cluster + Indian Top-500 pilot seed
├── modules/
│   ├── authentication.py    # Registration, hashed password auth & route guard
│   ├── image_processing.py  # Pillow/OpenCV validation & SSRF-protected URL fetch
│   ├── geolocation.py       # EXIF GPS DMS parsing & Haversine distance
│   ├── ai_recognition.py    # Hybrid CLIP (optional GPU) + OpenCV visual matcher
│   ├── recommendation.py    # S = w1*I + w2*G + w3*P + w4*C cluster scoring
│   └── social_graph.py      # Friend requests, reviews & comparative sentiment
├── static/
│   ├── css/style.css        # Clean minimalist editorial design system
│   ├── js/script.js         # Upload dropzone, GPS opt-in, Leaflet maps & QR entry
│   ├── images/destinations/ # Reference destination illustrations
│   └── uploads/             # Validated user uploads
├── templates/               # 9 responsive Jinja2 templates
└── tests/
    └── test_app.py          # Automated verification suite
```

## Quick Start (Local Development)

1. Install dependencies (already present in Python 3.13 environment or run `pip install -r requirements.txt`).
2. Start the server:
   ```powershell
   cd Travel_Recommendation_System
   python app.py
   ```
3. Open the printed local URL (default `http://127.0.0.1:5891`) in your browser.
   - Demo explorer login: `asha@travel.local` / `travel123` (or click **Use demo account** on `/login`).

## Optional GPU CLIP Mode & MySQL 8.0

- Enable local GPU/CPU CLIP recognition (`openai/clip-vit-base-patch32`):
  ```powershell
  $env:ENABLE_CLIP="1"
  python app.py
  ```
- Switch from SQLite to MySQL 8.0:
  1. Run `database/schema.sql` on your MySQL 8.0 Server.
  2. Install `PyMySQL` (`pip install pymysql`) and set:
     ```powershell
     $env:DATABASE_URL="mysql+pymysql://user:password@localhost:3306/travel_recommendation_db"
     ```

## Run Tests

```powershell
cd Travel_Recommendation_System
pytest -v
```