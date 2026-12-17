"""Seed Top 50 Indian Destinations, Tirupati Cluster, stays, food, bus routes, and demo users."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from config import BASE_DIR
from database.models import (
    Destination,
    DestinationImage,
    LocalAmenity,
    Rating,
    Review,
    TransitRoute,
    UserActivity,
    UserConnection,
)
from modules.authentication import register_user
from modules.train_india_model import INDEX_FILE, build_india_top50_index
from database.india_cluster_data import enrich_all_50_destinations


CATEGORY_THEMES = {
    "temple": ((253, 238, 215), (217, 119, 6), (124, 45, 18)),
    "waterfall": ((220, 245, 245), (13, 148, 136), (17, 94, 89)),
    "heritage": ((245, 233, 220), (180, 83, 9), (75, 46, 30)),
    "nature": ((225, 244, 229), (22, 163, 74), (20, 83, 45)),
    "beach": ((224, 242, 254), (2, 132, 199), (234, 88, 12)),
}


def _generate_destination_artwork(filepath: Path, category: str, seed_idx: int) -> None:
    """Render clean, atmospheric minimalist travel card artwork locally."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    bg, accent, dark = CATEGORY_THEMES.get(category, ((236, 239, 244), (51, 65, 85), (15, 23, 42)))

    w, h = 640, 400
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    for band in range(10):
        shift = band * 3
        color = tuple(max(0, min(255, c - shift + (seed_idx % 7))) for c in bg)
        draw.rectangle([0, band * 26, w, (band + 1) * 26], fill=color)

    sun_x = 90 + (seed_idx * 53) % 420
    draw.ellipse([sun_x, 42, sun_x + 76, 118], fill=(255, 247, 214))

    if category == "temple":
        for tier in range(5):
            inset = 185 + tier * 24
            top = 258 - tier * 36
            draw.rectangle([inset, top, w - inset, top + 34], fill=accent if tier % 2 == 0 else dark)
        draw.rectangle([0, 294, w, h], fill=dark)
    elif category == "waterfall":
        draw.polygon([(0, 145), (225, 178), (205, h), (0, h)], fill=dark)
        draw.polygon([(w, 145), (415, 178), (435, h), (w, h)], fill=dark)
        for col in range(4):
            x0 = 252 + col * 34
            draw.rectangle([x0, 172, x0 + 18, h], fill=(236, 254, 255))
    elif category == "heritage":
        draw.pieslice([215, 96, 425, 292], 180, 360, fill=accent)
        draw.rectangle([168, 194, 472, 318], fill=dark)
        draw.pieslice([275, 224, 365, 338], 180, 360, fill=bg)
        draw.rectangle([0, 318, w, h], fill=accent)
    elif category == "beach":
        draw.rectangle([0, 218, w, 302], fill=accent)
        draw.polygon([(0, 302), (w, 266), (w, h), (0, h)], fill=dark)
    else:
        draw.polygon([(0, 290), (190, 152), (400, 282), (w, 188), (w, h), (0, h)], fill=accent)
        draw.polygon([(0, 332), (280, 228), (w, 304), (w, h), (0, h)], fill=dark)

    img.save(filepath, format="PNG")


def seed_database(db: Session) -> None:
    """Seed 50 curated Indian destinations, local amenities, bus routes, and train CLIP index."""
    existing_count = db.scalar(select(func.count(Destination.id))) or 0
    if existing_count >= 50:
        enrich_all_50_destinations(db)
        return

    dest_dir = BASE_DIR / "static" / "images" / "destinations"

    # Curated Top 50 Indian Locations (41 Hubs + 9 Sub-Places = 50 total, 100% India)
    hubs_spec = [
        ("tirupati", "Tirumala Sri Venkateswara Temple", "Andhra Pradesh", "South", "temple",
         "Sacred Vaishnavite hilltop temple atop Tirumala seven hills; anchor hub for Chittoor and Vellore trails.",
         13.6833, 79.3472, "September to March", 4.9),
        ("araku", "Araku Valley", "Andhra Pradesh", "South", "nature",
         "Lush Eastern Ghats coffee plantations, tribal museum, and misty valley viewpoints near Visakhapatnam.",
         18.3273, 82.8775, "October to March", 4.7),
        ("charminar", "Charminar", "Telangana", "South", "heritage",
         "Iconic 16th-century four-minaret monument and bustling Laad Bazaar heart of Hyderabad.",
         17.3616, 78.4747, "October to February", 4.7),
        ("ramappa", "Ramappa Temple", "Telangana", "South", "temple",
         "UNESCO World Heritage Kakatiya sandstone temple celebrated for floating bricks and intricate carvings.",
         18.2593, 79.9434, "October to March", 4.8),
        ("madurai", "Meenakshi Amman Temple", "Tamil Nadu", "South", "temple",
         "Historic Dravidian temple complex in Madurai renowned for towering sculpted colorful gopurams.",
         9.9195, 78.1193, "October to March", 4.9),
        ("mahabalipuram", "Shore Temple Mahabalipuram", "Tamil Nadu", "South", "heritage",
         "7th-century Pallava granite seafront shrines overlooking the Bay of Bengal.",
         12.6165, 80.1993, "November to February", 4.7),
        ("thanjavur", "Brihadeeswarar Temple", "Tamil Nadu", "South", "temple",
         "Grand 11th-century Chola granite temple in Thanjavur famed for its towering vimana.",
         10.7828, 79.1318, "October to March", 4.9),
        ("kanyakumari", "Vivekananda Rock Memorial", "Tamil Nadu", "South", "heritage",
         "Seafront island memorial where the Arabian Sea, Indian Ocean, and Bay of Bengal converge.",
         8.0781, 77.5554, "October to March", 4.7),
        ("ooty", "Ooty Nilgiri Hills", "Tamil Nadu", "South", "nature",
         "Cool Nilgiri mountain retreat with botanical gardens, toy train, and emerald lake views.",
         11.4102, 76.6950, "March to June", 4.6),
        ("mysore_palace", "Mysore Palace", "Karnataka", "South", "heritage",
         "Opulent Indo-Saracenic royal palace illuminated by thousands of warm golden lights.",
         12.3052, 76.6552, "October to March", 4.8),
        ("hampi", "Hampi Virupaksha Temple", "Karnataka", "South", "heritage",
         "UNESCO Vijayanagara stone temple ruins amidst giant granite boulder landscapes.",
         15.3350, 76.4600, "October to February", 4.9),
        ("coorg", "Abbey Falls Coorg", "Karnataka", "South", "waterfall",
         "Roaring cascade surrounded by misty coffee and spice estates near Madikeri.",
         12.4567, 75.7164, "July to December", 4.5),
        ("jog_falls", "Jog Falls", "Karnataka", "South", "waterfall",
         "India's iconic four-stream plunge waterfall along the Sharavathi river in Shimoga.",
         14.2294, 74.8124, "July to November", 4.7),
        ("gokarna", "Gokarna Om Beach", "Karnataka", "South", "beach",
         "Tranquil crescent-shaped Arabian Sea coastline popular for coastal cliff treks.",
         14.5193, 74.3228, "October to March", 4.7),
        ("munnar", "Munnar Tea Gardens", "Kerala", "South", "nature",
         "Rolling emerald tea hills and Eravikulam viewpoints high in Kerala's Western Ghats.",
         10.0889, 77.0595, "September to May", 4.8),
        ("alleppey", "Alleppey Backwaters", "Kerala", "South", "nature",
         "Palm-fringed serene lagoons, canals, and traditional wooden houseboat cruises.",
         9.4981, 76.3388, "November to February", 4.8),
        ("athirappilly", "Athirappilly Waterfalls", "Kerala", "South", "waterfall",
         "Majestic 80-foot rainforest waterfall along the Chalakudy river in Thrissur.",
         10.2851, 76.5698, "June to January", 4.7),
        ("taj_mahal", "Taj Mahal", "Uttar Pradesh", "North", "heritage",
         "Iconic white marble Mughal mausoleum on the banks of the Yamuna river in Agra.",
         27.1751, 78.0421, "October to March", 4.9),
        ("agra_fort", "Agra Fort", "Uttar Pradesh", "North", "heritage",
         "Massive red sandstone imperial Mughal citadel overlooking the Yamuna near Taj Mahal.",
         27.1795, 78.0211, "October to March", 4.7),
        ("varanasi", "Dashashwamedh Ghat Varanasi", "Uttar Pradesh", "North", "temple",
         "Sacred Ganga riverfront steps famed for evening fire lamps and Ganga Aarti.",
         25.3069, 83.0104, "October to March", 4.8),
        ("ayodhya", "Ayodhya Ram Mandir", "Uttar Pradesh", "North", "temple",
         "Grand Nagara-style sandstone temple complex along the Sarayu river in Ayodhya.",
         26.7956, 82.1943, "October to March", 4.9),
        ("india_gate", "India Gate New Delhi", "Delhi", "North", "heritage",
         "Monumental sandstone war memorial arch along Kartavya Path in the heart of New Delhi.",
         28.6129, 77.2295, "October to March", 4.7),
        ("qutub_minar", "Qutub Minar", "Delhi", "North", "heritage",
         "73-meter fluted red sandstone and marble victory tower in Mehrauli, Delhi.",
         28.5245, 77.1855, "October to March", 4.7),
        ("red_fort", "Red Fort Lal Qila", "Delhi", "North", "heritage",
         "Historic 17th-century red sandstone Mughal fortress in Old Delhi.",
         28.6562, 77.2410, "October to March", 4.6),
        ("hawa_mahal", "Hawa Mahal Jaipur", "Rajasthan", "North", "heritage",
         "Pink sandstone Palace of Winds with 953 intricate jharokha lattice windows.",
         26.9239, 75.8267, "November to February", 4.7),
        ("amber_fort", "Amber Fort Amer", "Rajasthan", "North", "heritage",
         "Hilltop Rajput fortress-palace overlooking Maota Lake outside Jaipur.",
         26.9855, 75.8513, "October to March", 4.8),
        ("udaipur", "Udaipur City Palace & Lake Pichola", "Rajasthan", "North", "heritage",
         "Royal lakeside marble and granite palace overlooking serene Aravalli hills.",
         24.5764, 73.6835, "October to March", 4.8),
        ("golden_temple_amritsar", "Golden Temple Sri Harmandir Sahib", "Punjab", "North", "temple",
         "Luminous gold-plated Sikh gurdwara shimmering across the sacred Amrit Sarovar pool.",
         31.6200, 74.8765, "October to March", 4.9),
        ("kedarnath", "Kedarnath Temple", "Uttarakhand", "North", "temple",
         "Ancient Himalayan stone Shiva shrine framed by snow-capped Garhwal peaks.",
         30.7352, 79.0669, "May to October", 4.9),
        ("rishikesh", "Rishikesh Laxman Jhula", "Uttarakhand", "North", "nature",
         "Himalayan suspension bridge over emerald Ganga waters in the yoga capital.",
         30.1264, 78.3292, "September to April", 4.7),
        ("dal_lake", "Dal Lake Srinagar", "Jammu & Kashmir", "North", "nature",
         "Mirror-still Kashmir alpine lake dotted with carved wooden shikaras and houseboats.",
         34.1106, 74.8683, "April to October", 4.8),
        ("pangong", "Pangong Tso Lake", "Ladakh", "North", "nature",
         "High-altitude turquoise Himalayan lake stretching across stark Ladakh mountain ridges.",
         33.7595, 78.6674, "May to September", 4.9),
        ("manali", "Solang Valley Manali", "Himachal Pradesh", "North", "nature",
         "Snow-lined Himalayan valley famed for mountain vistas, skiing, and pine trails.",
         32.3160, 77.1573, "December to June", 4.7),
        ("gateway", "Gateway of India Mumbai", "Maharashtra", "West", "heritage",
         "Basalt arch monument on Mumbai's waterfront overlooking the Arabian Sea.",
         18.9220, 72.8347, "November to February", 4.6),
        ("ellora", "Ellora Kailasa Temple Caves", "Maharashtra", "West", "heritage",
         "Monolithic rock-cut UNESCO temple carved vertically out of a single basalt cliff.",
         20.0268, 75.1771, "October to March", 4.9),
        ("baga_beach", "Baga Beach Goa", "Goa", "West", "beach",
         "Golden sunset coastline in North Goa known for coastal breezes and seaside cafes.",
         15.5553, 73.7517, "November to February", 4.5),
        ("dudhsagar", "Dudhsagar Falls", "Goa", "West", "waterfall",
         "Spectacular four-tiered milky waterfall framed by Bhagwan Mahaveer forest railway bridge.",
         15.3144, 74.3143, "October to January", 4.8),
        ("statue_of_unity", "Statue of Unity", "Gujarat", "West", "heritage",
         "World's tallest monumental statue standing beside the Narmada river and Sardar Sarovar Dam.",
         21.8380, 73.7191, "October to March", 4.8),
        ("victoria_memorial", "Victoria Memorial Kolkata", "West Bengal", "East", "heritage",
         "Grand white Makrana marble dome museum surrounded by lush Kolkata gardens.",
         22.5448, 88.3426, "October to March", 4.7),
        ("konark", "Konark Sun Temple", "Odisha", "East", "temple",
         "13th-century UNESCO chariot-shaped stone temple carved with 24 monumental wheels.",
         19.8876, 86.0945, "October to February", 4.8),
        ("kaziranga", "Kaziranga National Park", "Assam", "East", "nature",
         "Brahmaputra floodplain grasslands home to India's iconic one-horned rhinoceros.",
         26.5775, 93.1711, "November to April", 4.8),
    ]

    hub_map: dict[str, Destination] = {}
    for idx, (key, name, state, region, category, desc, lat, lon, season, rating) in enumerate(hubs_spec, start=1):
        jpg_path = dest_dir / f"{key}.jpg"
        if jpg_path.exists():
            img_rel = f"/static/images/destinations/{key}.jpg"
        else:
            img_rel = f"/static/images/destinations/{key}.png"
            _generate_destination_artwork(dest_dir / f"{key}.png", category, idx)
        dest = Destination(
            name=name, state=state, region=region, country="India",
            category=category, description=desc, latitude=lat, longitude=lon,
            is_top_500=True, best_season=season, image_url=img_rel, avg_rating=rating,
        )
        db.add(dest)
        db.flush()
        db.add(DestinationImage(destination_id=dest.id, image_path=img_rel, caption=name, is_primary=True))
        hub_map[key] = dest

    subplaces_spec = [
        ("tirupati", "japali", "Japali Teertham", "Andhra Pradesh", "South", "temple",
         "Serene forest Hanuman shrine tucked inside Tirumala woods ~5 km from the main temple.",
         13.7024, 79.3548, "Year-round", 4.7),
        ("tirupati", "papavinasam", "Papavinasam Teertham", "Andhra Pradesh", "South", "waterfall",
         "Sacred natural waterfall and peaceful reservoir in the Tirumala hills.",
         13.7131, 79.3389, "August to February", 4.6),
        ("tirupati", "akasaganga", "Akasaganga Teertham", "Andhra Pradesh", "South", "waterfall",
         "Scenic hillside spring and cascade ~3 km from Tirumala Venkateswara temple.",
         13.7039, 79.3439, "August to February", 4.6),
        ("tirupati", "alivelu_mangapuram", "Alivelu Mangapuram Padmavathi Temple", "Andhra Pradesh", "South", "temple",
         "Renowned Tiruchanur shrine in Tirupati town dedicated to Goddess Padmavathi Devi.",
         13.6096, 79.4508, "September to March", 4.8),
        ("tirupati", "talakona", "Talakona Waterfall", "Andhra Pradesh", "South", "waterfall",
         "Highest waterfall in Andhra Pradesh (~270 ft) inside Sri Venkateswara National Park.",
         13.8126, 79.1982, "September to January", 4.7),
        ("tirupati", "chandragiri_fort", "Chandragiri Fort", "Andhra Pradesh", "South", "heritage",
         "11th-century Vijayanagara hill fortress and Raja Mahal palace ~15 km from Tirupati.",
         13.5844, 79.3177, "October to February", 4.5),
        ("tirupati", "srikalahasti", "Srikalahasti Temple", "Andhra Pradesh", "South", "temple",
         "Famous Vayu Linga Shiva temple along the Swarnamukhi river ~38 km from Tirupati.",
         13.7498, 79.6984, "October to March", 4.8),
        ("tirupati", "vellore_golden_temple", "Vellore Golden Temple Sripuram", "Tamil Nadu", "South", "temple",
         "Luminous gold-foiled spiritual sanctuary in Thirumalaikodi ~105 km south of Tirupati.",
         12.8726, 79.0888, "October to March", 4.9),
        ("charminar", "golconda_fort", "Golconda Fort", "Telangana", "South", "heritage",
         "Historic acoustic hilltop citadel in Hyderabad ~11 km west of Charminar.",
         17.3833, 78.4011, "October to February", 4.7),
    ]

    for idx, (hub_key, key, name, state, region, category, desc, lat, lon, season, rating) in enumerate(subplaces_spec, start=42):
        jpg_path = dest_dir / f"{key}.jpg"
        if jpg_path.exists():
            img_rel = f"/static/images/destinations/{key}.jpg"
        else:
            img_rel = f"/static/images/destinations/{key}.png"
            _generate_destination_artwork(dest_dir / f"{key}.png", category, idx)
        parent = hub_map[hub_key]
        dest = Destination(
            parent_hub_id=parent.id, name=name, state=state, region=region, country="India",
            category=category, description=desc, latitude=lat, longitude=lon,
            is_top_500=False, best_season=season, image_url=img_rel, avg_rating=rating,
        )
        db.add(dest)
        db.flush()
        db.add(DestinationImage(destination_id=dest.id, image_path=img_rel, caption=name, is_primary=True))

    tirupati_hub = hub_map["tirupati"]

    asha, _ = register_user(
        db, username="asha", email="asha@travel.local", password="travel123",
        full_name="Asha Reddy", preferred_categories="temple,waterfall,nature", home_city="Tirupati",
    )
    rahul, _ = register_user(
        db, username="rahul", email="rahul@travel.local", password="travel123",
        full_name="Rahul Verma", preferred_categories="heritage,nature,beach", home_city="Hyderabad",
    )
    if asha and rahul:
        db.add(UserConnection(requester_id=asha.id, addressee_id=rahul.id, status="accepted"))
        db.add(Rating(user_id=asha.id, destination_id=tirupati_hub.id, score=5))
        db.add(Rating(user_id=rahul.id, destination_id=tirupati_hub.id, score=5))
        db.add(
            Review(
                user_id=asha.id, destination_id=tirupati_hub.id, rating_value=5,
                title="Early morning darshan + Japali forest walk",
                comment="Early morning is peaceful and clean. Take an uphill shuttle to Japali and Papavinasam.",
                visit_date="2026-10", sentiment_label="positive",
            )
        )
        db.add(
            Review(
                user_id=rahul.id, destination_id=hub_map["charminar"].id, rating_value=5,
                title="Sunset lights & Irani Chai",
                comment="Beautiful monument in the evening; visit early to avoid heavy market traffic.",
                visit_date="2026-11", sentiment_label="positive",
            )
        )
        db.add(
            UserActivity(
                user_id=asha.id, activity_type="visit", destination_id=tirupati_hub.id,
                details="Explored Tirumala & Japali Teertham",
            )
        )

    db.commit()
    enrich_all_50_destinations(db)
    if not INDEX_FILE.exists():
        build_india_top50_index(db)