"""Populate verified nearby famous places, real hotels, Veg/Non-Veg dining, transport hubs & reviews for all 50 places."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.india_amenities_catalog import REAL_AMENITIES_BY_KEY, REAL_TRANSIT_BY_KEY
from database.models import (
    Destination,
    LocalAmenity,
    NearbySpot,
    Rating,
    Review,
    TransitRoute,
    User,
)
from modules.authentication import register_user


# Keyed by destination stem -> (name, category, description, distance_km, travel_time, lat, lon)
NEARBY_BY_KEY: dict[str, list[tuple[str, str, str, float, str, float, float]]] = {
    "tirupati": [
        ("Silathoranam Natural Rock Arch", "heritage", "Rare prehistoric natural stone arch 1 km north of Tirumala shrine.", 1.5, "10 min drive", 13.6914, 79.3490),
        ("Kapila Theertham Waterfall", "waterfall", "Sacred Shiva temple and monsoon cascade at the foot of Tirumala hills.", 11.2, "25 min drive", 13.6458, 79.4191),
        ("Srivari Padalu Viewpoint", "temple", "Highest ridge viewpoint atop Narayanagiri hills overlooking Tirumala.", 3.8, "15 min shuttle", 13.6889, 79.3583),
        ("Chakra Theertham", "waterfall", "Sacred tranquil forest stream nestled inside Tirumala gorge.", 4.2, "15 min drive", 13.6935, 79.3368),
        ("Govindaraja Swamy Temple", "temple", "Historic 12th-century Vijayanagara gopuram shrine in heart of Tirupati town.", 15.8, "35 min drive", 13.6288, 79.4192),
    ],
    "japali": [
        ("Silathoranam Natural Rock Arch", "heritage", "Prehistoric natural rock arch along the northern Tirumala ridge.", 2.4, "8 min drive", 13.6914, 79.3490),
        ("Chakra Theertham", "waterfall", "Sacred canyon spring inside lush Seshachalam forest.", 3.5, "12 min drive", 13.6935, 79.3368),
        ("Srivari Padalu Viewpoint", "temple", "Highest scenic viewpoint on Narayanagiri hill.", 2.9, "10 min drive", 13.6889, 79.3583),
    ],
    "papavinasam": [
        ("Silathoranam Natural Rock Arch", "heritage", "Rare geological arch near Tirumala main complex.", 3.2, "10 min drive", 13.6914, 79.3490),
        ("Deer Park Tirumala", "nature", "Peaceful forested deer sanctuary along Papavinasam road.", 2.1, "6 min drive", 13.6995, 79.3452),
        ("Kapila Theertham Waterfall", "waterfall", "Foothill Shiva temple waterfall beside Alipiri road.", 14.5, "30 min drive", 13.6458, 79.4191),
    ],
    "akasaganga": [
        ("Deer Park Tirumala", "nature", "Peaceful forest wildlife park on Tirumala plateau.", 1.5, "5 min drive", 13.6995, 79.3452),
        ("Silathoranam Natural Rock Arch", "heritage", "Ancient geological stone arch 2 km south of Akasaganga.", 2.2, "8 min drive", 13.6914, 79.3490),
        ("Chakra Theertham", "waterfall", "Quiet forested canyon waterfall near Tirumala.", 2.8, "10 min drive", 13.6935, 79.3368),
    ],
    "alivelu_mangapuram": [
        ("Govindaraja Swamy Temple", "temple", "Grand historic Vishnu temple in central Tirupati town.", 4.6, "15 min drive", 13.6288, 79.4192),
        ("ISKCON Tirupati Temple", "temple", "Lotus-crowned Krishna temple along Hare Krishna Road.", 6.8, "20 min drive", 13.6468, 79.4162),
        ("Kapila Theertham Waterfall", "waterfall", "Sacred foothill waterfall and Shiva temple.", 6.2, "18 min drive", 13.6458, 79.4191),
    ],
    "talakona": [
        ("Kailasakona Waterfalls", "waterfall", "Perennial mineral-spring cascade tucked inside Nagari valley hills.", 64.0, "1.5 hr drive", 13.3865, 79.6442),
        ("Sri Venkateswara National Park", "nature", "Lush Eastern Ghats forest biosphere with giant trees & wildlife.", 4.5, "15 min trek", 13.8020, 79.2100),
        ("Siddheshwara Swamy Temple Talakona", "temple", "Ancient stone Shiva shrine located near Talakona waterfall trail.", 0.8, "5 min walk", 13.8112, 79.1992),
    ],
    "chandragiri_fort": [
        ("Sri Venkateswara Zoological Park", "nature", "Expansive wildlife sanctuary along Tirupati-Chandragiri road.", 7.5, "18 min drive", 13.6198, 79.3652),
        ("Raja Mahal & Rani Mahal Museum", "heritage", "Indo-Saracenic Vijayanagara palace museum inside Chandragiri Fort.", 0.2, "2 min walk", 13.5844, 79.3177),
        ("Kapila Theertham Waterfall", "waterfall", "Foothill Shiva temple & cascade in Tirupati.", 14.0, "28 min drive", 13.6458, 79.4191),
    ],
    "srikalahasti": [
        ("Bharadwaja Tirtham", "temple", "Peaceful lakeside Shiva shrine 3 km outside Srikalahasti town.", 3.2, "10 min drive", 13.7385, 79.7185),
        ("Sahasra Linga Temple", "temple", "Hilltop shrine featuring a thousand carved Shiva lingas.", 2.5, "10 min drive", 13.7568, 79.6924),
        ("Veyilingala Kona Waterfall", "waterfall", "Scenic hillside cascade surrounded by wooded valleys.", 9.5, "22 min drive", 13.7920, 79.6695),
    ],
    "vellore_golden_temple": [
        ("Vellore Fort & Jalakandeswarar Temple", "heritage", "16th-century granite moat fort housing carved Vijayanagara shrine.", 8.5, "20 min drive", 12.9209, 79.1294),
        ("Vainu Bappu Observatory (Kavalur)", "nature", "Famous Indian astrophysics observatory nestled in Javadi Hills.", 62.0, "1.5 hr drive", 12.5766, 78.8266),
        ("Yelagiri Hills", "nature", "Cool Eastern Ghats hill station famous for rose gardens and lakes.", 88.0, "2 hr drive", 12.5855, 78.6345),
    ],
    "araku": [
        ("Borra Caves", "nature", "Million-year-old karst limestone caves illuminated inside Ananthagiri hills.", 36.0, "1 hr drive", 18.2804, 83.0389),
        ("Katiki Waterfalls", "waterfall", "Crystal clear cascade accessible via scenic jeep trail near Borra Caves.", 33.5, "1 hr drive", 18.2768, 83.0211),
        ("Padmapuram Botanical Gardens", "nature", "Historic orchard and hanging treehouse cottages in Araku Valley.", 2.4, "8 min drive", 18.3340, 82.8665),
        ("Araku Coffee Museum", "heritage", "Artisanal coffee tasting center showcasing Eastern Ghats tribal roasts.", 1.2, "5 min drive", 18.3270, 82.8740),
        ("Chaparai Water Cascade", "waterfall", "Broad smooth rock-sloped stream popular for valley picnics.", 14.5, "30 min drive", 18.2572, 82.8285),
    ],
    "charminar": [
        ("Mecca Masjid", "heritage", "17th-century grand granite mosque 100 meters southwest of Charminar.", 0.2, "3 min walk", 17.3604, 78.4736),
        ("Chowmahalla Palace", "heritage", "Restored Nizam royal palace complex with crystal chandeliers and courtyards.", 0.7, "8 min walk", 17.3578, 78.4717),
        ("Laad Bazaar", "heritage", "Centuries-old heritage market famous for lac bangles and Hyderabadi pearls.", 0.3, "4 min walk", 17.3619, 78.4730),
        ("Salar Jung Museum", "heritage", "Renowned national art museum housing global sculptures and royal manuscripts.", 1.9, "10 min drive", 17.3714, 78.4803),
        ("Hussain Sagar Lake & Tank Bund", "nature", "Heart-shaped urban lake featuring the towering monolithic Buddha statue.", 6.8, "22 min drive", 17.4239, 78.4738),
    ],
    "golconda_fort": [
        ("Qutb Shahi Tombs", "heritage", "Symmetrical granite domed royal mausoleums set in landscaped gardens.", 2.1, "8 min drive", 17.3949, 78.3965),
        ("Durgam Cheruvu Cable Bridge", "nature", "Illuminated modern suspension bridge overlooking Secret Lake.", 5.8, "16 min drive", 17.4310, 78.3895),
        ("Birla Mandir Hyderabad", "temple", "White marble hilltop temple glowing over Hussain Sagar lake.", 8.5, "25 min drive", 17.4062, 78.4691),
        ("Shilparamam Arts & Crafts Village", "heritage", "Traditional Indian craft amphitheater & cultural bazaar in Madhapur.", 7.4, "22 min drive", 17.4526, 78.3782),
    ],
    "ramappa": [
        ("Ramappa Lake", "nature", "Peaceful Kakatiya-era irrigation reservoir bordered by lush hills.", 1.6, "6 min drive", 18.2672, 79.9362),
        ("Thousand Pillar Temple (Hanamkonda)", "temple", "12th-century star-shaped Kakatiya Shiva temple with intricate pillars.", 65.0, "1.5 hr drive", 18.0037, 79.5747),
        ("Warangal Fort", "heritage", "Iconic Kakatiya Kala Thoranam stone arches and ruins.", 68.0, "1.5 hr drive", 17.9565, 79.6152),
        ("Laknavaram Lake", "nature", "Scenic island-dotted forest lake crossed by a suspension bridge.", 28.0, "45 min drive", 18.1494, 80.0680),
        ("Bhadrakali Temple Warangal", "temple", "Ancient lakeside Devi shrine atop rock hills in Warangal.", 66.0, "1.5 hr drive", 17.9896, 79.5891),
    ],
    "madurai": [
        ("Thirumalai Nayakkar Mahal", "heritage", "17th-century Indo-Saracenic palace famed for towering stucco pillars.", 1.5, "8 min drive", 9.9151, 78.1238),
        ("Gandhi Memorial Museum", "heritage", "Historic Rani Mangammal palace housing India's freedom heritage.", 3.4, "14 min drive", 9.9301, 78.1385),
        ("Alagar Kovil", "temple", "Ancient hilltop Vishnu temple tucked inside lush Alagar reserve forest.", 21.0, "40 min drive", 10.0746, 78.2140),
        ("Pazhamudircholai Murugan Temple", "temple", "One of the six sacred Arupadaiveedu abodes overlooking forested slopes.", 23.0, "45 min drive", 10.0885, 78.2219),
        ("Vaigai Dam & Samanar Hills", "nature", "Ancient Jain rock-cut caves overlooking verdant Madurai valley.", 10.5, "25 min drive", 9.9082, 78.0575),
    ],
    "mahabalipuram": [
        ("Pancha Rathas", "heritage", "Five monolithic granite chariot shrines sculpted from single boulders.", 1.3, "5 min drive", 12.6091, 80.1897),
        ("Arjuna's Penance Relief", "heritage", "Giant open-air rock bas-relief depicting classical Indian epics.", 0.8, "6 min walk", 12.6177, 80.1932),
        ("Krishna's Butterball", "nature", "Famous balanced granite boulder resting effortlessly on a sloped hill.", 0.9, "8 min walk", 12.6191, 80.1923),
        ("Mahabalipuram Lighthouse", "heritage", "Panoramic coastal viewpoint overlooking Shore Temple and Bay of Bengal.", 1.0, "10 min walk", 12.6173, 80.1909),
        ("Tiger Cave Mahabalipuram", "heritage", "Seafront rock-cut Pallava mandapa fringed with casuarina trees.", 4.8, "10 min drive", 12.6584, 80.2145),
    ],
    "thanjavur": [
        ("Thanjavur Maratha Palace", "heritage", "Royal complex housing Durbar Hall, bronze gallery, and bell tower.", 1.4, "7 min drive", 10.7916, 79.1369),
        ("Saraswathi Mahal Library", "heritage", "One of Asia's oldest medieval palm-leaf manuscript libraries.", 1.5, "8 min drive", 10.7912, 79.1364),
        ("Airavatesvara Temple Darasuram", "temple", "UNESCO Chola architectural jewel featuring musical stone steps.", 36.0, "50 min drive", 10.9484, 79.3566),
        ("Gangaikonda Cholapuram", "temple", "11th-century Chola imperial Shiva temple renowned for sculptural finesse.", 72.0, "1.5 hr drive", 11.2063, 79.4488),
        ("Punnainallur Mariamman Temple", "temple", "Celebrated Chola-era heritage shrine east of Thanjavur.", 6.8, "15 min drive", 10.7852, 79.1886),
    ],
    "kanyakumari": [
        ("Thiruvalluvar Statue", "heritage", "133-foot stone monument celebrating Tamil poet-philosopher Thiruvalluvar.", 0.4, "5 min ferry", 8.0778, 77.5539),
        ("Bhagavathy Amman Temple", "temple", "3,000-year-old coastal Devi shrine facing the confluence of three seas.", 0.7, "5 min walk", 8.0785, 77.5515),
        ("Kanyakumari Sunset Viewpoint", "nature", "Southernmost coastline promenade ideal for sunrise and sunset views.", 1.6, "8 min drive", 8.0817, 77.5393),
        ("Padmanabhapuram Palace", "heritage", "Asia's largest traditional wooden palace complex in nearby Thuckalay.", 34.0, "55 min drive", 8.2508, 77.3266),
        ("Vattakottai Fort", "heritage", "18th-century coastal granite fort overlooking Bay of Bengal waves.", 6.5, "15 min drive", 8.1264, 77.5653),
    ],
    "ooty": [
        ("Government Botanical Garden", "nature", "55-acre terraced botanical park displaying rare orchids and fossilized trees.", 2.1, "10 min drive", 11.4189, 76.7114),
        ("Doddabetta Peak", "nature", "Highest peak in the Nilgiris (2,637 m) with telescope house panorama.", 9.5, "25 min drive", 11.4006, 76.7366),
        ("Ooty Lake & Boathouse", "nature", "Eucalyptus-bordered mountain lake offering pedal and row boats.", 1.8, "8 min drive", 11.4036, 76.6887),
        ("Pykara Waterfalls & Lake", "waterfall", "Sparkling Nilgiri river cascades and pine-lined boating lake.", 21.0, "40 min drive", 11.4648, 76.5973),
        ("Sim's Park Coonoor", "nature", "Lush 12-hectare valley botanical garden beside Nilgiri toy rail.", 19.0, "40 min drive", 11.3568, 76.7982),
    ],
    "mysore_palace": [
        ("Chamundeshwari Temple (Chamundi Hills)", "temple", "Iconic hilltop Devi shrine offering sweeping views over Mysuru city.", 12.5, "25 min drive", 12.2725, 76.6708),
        ("Brindavan Gardens & KRS Dam", "nature", "Terraced musical fountain gardens downstream of Krishnaraja Sagara Dam.", 20.0, "38 min drive", 12.4216, 76.5728),
        ("St. Philomena's Cathedral", "heritage", "Neo-Gothic twin-spired cathedral inspired by Cologne architecture.", 2.8, "10 min drive", 12.3210, 76.6581),
        ("Sri Chamarajendra Zoological Gardens", "nature", "Historic lush wildlife conservation park near Karanji Lake.", 2.5, "9 min drive", 12.3022, 76.6641),
        ("Ranganathittu Bird Sanctuary", "nature", "Scenic Cauvery river islets famous for painted storks and boat rides.", 18.0, "35 min drive", 12.4242, 76.6562),
    ],
    "hampi": [
        ("Vittala Temple & Stone Chariot", "heritage", "Masterpiece Vijayanagara complex famed for musical pillars and stone chariot.", 3.2, "12 min drive", 15.3422, 76.4754),
        ("Matanga Hill Sunrise Point", "nature", "Elevated granite summit offering 360-degree sunrise views over Hampi ruins.", 1.1, "15 min walk", 15.3324, 76.4647),
        ("Lotus Mahal & Zenana Enclosure", "heritage", "Graceful Indo-Islamic royal pavilion carved in layered lotus arches.", 2.4, "10 min drive", 15.3183, 76.4683),
        ("Queen's Bath & Elephant Stables", "heritage", "Monumental royal courtyard stables with eleven domed chambers.", 2.6, "11 min drive", 15.3168, 76.4712),
        ("Anjanadri Hill (Hanuman Temple)", "temple", "Scenic 575-step boulder hill across Tungabhadra river.", 6.5, "20 min drive", 15.3588, 76.4534),
    ],
    "coorg": [
        ("Raja's Seat Viewpoint", "nature", "Cliffside garden overlooking misty Western Ghats valleys at sunset.", 6.5, "18 min drive", 12.4148, 75.7368),
        ("Madikeri Fort", "heritage", "17th-century hilltop stone fort housing a historic palace and museum.", 5.8, "16 min drive", 12.4212, 75.7393),
        ("Dubare Elephant Camp", "nature", "Cauvery riverside eco-reserve offering elephant interactions and rafting.", 32.0, "55 min drive", 12.3712, 75.9012),
        ("Namdroling Monastery (Golden Temple)", "temple", "Vibrant Tibetan Buddhist monastery in Bylakuppe with giant golden statues.", 39.0, "1 hr drive", 12.4307, 75.9675),
        ("Talakaveri (Origin of Cauvery)", "temple", "Sacred Brahmagiri mountain spring overlooking misty hills.", 46.0, "1.2 hr drive", 12.3849, 75.4908),
    ],
    "jog_falls": [
        ("Raja, Rani & Rocket Viewpoints", "waterfall", "Panoramic cliffside balconies directly facing the 830-ft Sharavathi drop.", 0.6, "5 min walk", 14.2286, 74.8128),
        ("Linganamakki Dam", "nature", "Vast scenic reservoir feeding the Sharavathi river hydroelectric basin.", 9.0, "20 min drive", 14.1753, 74.8473),
        ("Honnemaradu Backwaters", "nature", "Serene island lake spot popular for sunrise kayaking and birdlife.", 31.0, "45 min drive", 14.1809, 74.8834),
        ("Keladi Rameshwara Temple", "temple", "16th-century Hoysala-Dravidian stone temple near Sagara.", 28.0, "42 min drive", 14.2217, 75.0169),
        ("Ikkeri Aghoreshwara Temple", "temple", "Granite Nayaka-dynasty temple carved in serene Malnad countryside.", 33.0, "50 min drive", 14.1292, 75.0112),
    ],
    "gokarna": [
        ("Mahabaleshwar Temple Gokarna", "temple", "Ancient coastal Atmalinga Shiva shrine beside Karwar Bay.", 4.2, "12 min drive", 14.5446, 74.3163),
        ("Kudle Beach", "beach", "Golden sunset bay tucked just a short cliff hike north of Om Beach.", 1.8, "15 min walk", 14.5313, 74.3156),
        ("Half Moon & Paradise Beach", "beach", "Secluded cove beaches reachable via coastal trail or fishing boat.", 2.6, "25 min trail", 14.5101, 74.3315),
        ("Mirjan Fort", "heritage", "16th-century laterite stone fort draped in moss along Aghanashini river.", 22.0, "35 min drive", 14.4871, 74.4211),
        ("Yana Rocks", "nature", "Dramatic towering black crystalline karst spires inside Sahyadri forest.", 52.0, "1.3 hr drive", 14.5872, 74.5656),
    ],
    "munnar": [
        ("Eravikulam National Park", "nature", "Highland shola-grassland sanctuary home to endangered Nilgiri Tahr.", 12.0, "30 min drive", 10.1977, 77.0616),
        ("Mattupetty Dam & Lake", "nature", "Picturesque mountain reservoir surrounded by rolling tea slopes.", 13.0, "30 min drive", 10.1064, 77.1235),
        ("Top Station Viewpoint", "nature", "Dramatic 1,700 m border cliff overlooking Tamil Nadu's Theni valley.", 34.0, "1 hr drive", 10.1238, 77.2454),
        ("Attukad Waterfalls", "waterfall", "Misty cascade tucked between tea hills and narrow forest bridges.", 8.5, "25 min drive", 10.0445, 77.0493),
        ("Kundala Lake", "nature", "Quiet mountain reservoir framed by cherry blossoms and eucalyptus woods.", 23.0, "45 min drive", 10.1436, 77.1994),
    ],
    "alleppey": [
        ("Alappuzha Beach & Lighthouse", "beach", "Historic 19th-century coastal pier and red-and-white lighthouse.", 3.5, "12 min drive", 9.4926, 76.3177),
        ("Marari Beach", "beach", "Quiet palm-lined sandy shoreline ideal for peaceful sunsets.", 14.5, "25 min drive", 9.6012, 76.2981),
        ("Kumarakom Bird Sanctuary", "nature", "Lush Vembanad lakeside wetland hosting migratory Siberian herons.", 33.0, "55 min drive", 9.6272, 76.4288),
        ("Punnamada Lake Finishing Point", "nature", "Famous Nehru Trophy snake boat race waters and houseboat hub.", 2.2, "8 min drive", 9.5078, 76.3489),
        ("Pathiramanal Island", "nature", "Emerald backwater island sanctuary accessible by wooden shikara boat.", 14.0, "40 min boat", 9.6186, 76.3849),
    ],
    "athirappilly": [
        ("Vazhachal Waterfalls", "waterfall", "Wide forested rapids 5 km upstream along Sholayar mountain road.", 5.2, "12 min drive", 10.2981, 76.5975),
        ("Charpa Falls", "waterfall", "Roadside monsoon cascade splashing right onto the forest highway.", 2.8, "7 min drive", 10.2921, 76.5829),
        ("Thumboormuzhy Dam & Butterfly Garden", "nature", "Hanging river bridge and vibrant butterfly park across Chalakudy river.", 14.0, "25 min drive", 10.2896, 76.4648),
        ("Malakkappara Tea Estates", "nature", "High-altitude rainforest corridor and scenic tea plantation drive.", 48.0, "1.5 hr drive", 10.2977, 76.8548),
    ],
    "taj_mahal": [
        ("Mehtab Bagh (Moonlight Garden)", "nature", "Charbagh riverside garden directly across Yamuna offering sunset Taj views.", 6.8, "18 min drive", 27.1801, 78.0422),
        ("Itimad-ud-Daulah (Baby Taj)", "heritage", "Intricate pietra dura marble tomb preceding the Taj Mahal.", 7.5, "20 min drive", 27.1929, 78.0310),
        ("Fatehpur Sikri", "heritage", "UNESCO red sandstone Mughal ghost capital with towering Buland Darwaza.", 39.0, "1 hr drive", 27.0945, 77.6679),
        ("Akbar's Tomb Sikandra", "heritage", "Grand sandstone-and-marble mausoleum set inside deer-filled gardens.", 13.5, "30 min drive", 27.2206, 77.9506),
        ("Jama Masjid Agra", "heritage", "Grand 17th-century Mughal red sandstone mosque facing Agra Fort.", 3.6, "12 min drive", 27.1819, 78.0155),
    ],
    "agra_fort": [
        ("Jama Masjid Agra", "heritage", "17th-century red sandstone mosque built facing Agra Fort's Delhi Gate.", 0.9, "5 min drive", 27.1819, 78.0155),
        ("Mehtab Bagh", "nature", "Riverside Mughal garden aligned symmetrically with Taj Mahal.", 6.2, "18 min drive", 27.1801, 78.0422),
        ("Itimad-ud-Daulah Tomb", "heritage", "Delicate marble jewel box mausoleum across Yamuna bridge.", 5.8, "16 min drive", 27.1929, 78.0310),
        ("Fatehpur Sikri", "heritage", "UNESCO Mughal capital complex with Buland Darwaza.", 38.0, "1 hr drive", 27.0945, 77.6679),
        ("Akbar's Tomb Sikandra", "heritage", "Grand Mughal garden tomb on Mathura highway.", 11.5, "25 min drive", 27.2206, 77.9506),
    ],
    "varanasi": [
        ("Kashi Vishwanath Temple", "temple", "Ancient Jyotirlinga Shiva shrine connected directly to Ganga ghats.", 0.6, "6 min walk", 25.3109, 83.0107),
        ("Assi Ghat", "temple", "Southernmost Varanasi river ghat famous for dawn Subah-e-Banaras aarti.", 2.4, "12 min drive", 25.2889, 83.0067),
        ("Dhamek Stupa (Sarnath)", "heritage", "Sacred Buddhist site where Buddha delivered his first sermon.", 10.5, "30 min drive", 25.3811, 83.0245),
        ("Manikarnika Ghat", "temple", "Historic sacred riverfront steps woven into millennia of Varanasi tradition.", 0.8, "9 min walk", 25.3108, 83.0143),
        ("Ramnagar Fort", "heritage", "18th-century riverside sandstone fort & vintage royal museum across Ganga.", 6.5, "25 min drive", 25.2698, 83.0248),
    ],
    "ayodhya": [
        ("Hanuman Garhi", "temple", "10th-century hilltop fortress shrine climbed via 76 ceremonial steps.", 0.9, "6 min walk", 26.7941, 82.2013),
        ("Kanak Bhawan", "temple", "Palatial golden-crowned temple courtyard gifted to Sita and Rama.", 0.7, "5 min walk", 26.7968, 82.2007),
        ("Ram Ki Paidi (Saryu Ghat)", "temple", "Illuminated riverfront ghats hosting serene evening Saryu Aarti.", 2.2, "10 min drive", 26.8091, 82.2016),
        ("Nageshwarnath Temple", "temple", "Historic Shiva shrine overlooking Ram Ki Paidi steps.", 2.3, "10 min drive", 26.8084, 82.2011),
        ("Guptar Ghat", "temple", "Serene riverside steps along the Sarayu river in Ayodhya Cantt.", 8.5, "22 min drive", 26.7950, 82.1190),
    ],
    "india_gate": [
        ("National War Memorial", "heritage", "Concentric granite memorial complex directly east of India Gate.", 0.3, "4 min walk", 28.6127, 77.2323),
        ("Rashtrapati Bhavan", "heritage", "Ceremonial avenue leading up to Raisina Hill presidential palace.", 2.6, "8 min drive", 28.6143, 77.1994),
        ("Humayun's Tomb", "heritage", "UNESCO garden-tomb masterpiece that inspired Taj Mahal's charbagh.", 4.1, "12 min drive", 28.5933, 77.2507),
        ("Connaught Place", "heritage", "Circular colonnaded commercial & dining heart of New Delhi.", 2.9, "10 min drive", 28.6315, 77.2167),
        ("Lodhi Gardens", "nature", "15th-century tomb gardens beloved for morning walks.", 3.5, "10 min drive", 28.5931, 77.2197),
    ],
    "qutub_minar": [
        ("Mehrauli Archaeological Park", "heritage", "100-acre historic park dotted with stepwells and Sultanate tombs.", 0.5, "5 min walk", 28.5213, 77.1869),
        ("Lotus Temple", "heritage", "Sculptural white marble lotus-petal sanctuary open to all faiths.", 8.9, "22 min drive", 28.5535, 77.2588),
        ("Hauz Khas Complex", "heritage", "Medieval lakeside madrasa ruins paired with art cafes and deer park.", 4.2, "14 min drive", 28.5540, 77.1930),
        ("Chhatarpur Temple", "temple", "Expansive white-marble South-and-North Indian temple complex.", 4.8, "15 min drive", 28.5032, 77.1802),
    ],
    "red_fort": [
        ("Jama Masjid, Delhi", "heritage", "India's grandest 17th-century Mughal courtyard mosque across Netaji Marg.", 1.1, "8 min walk", 28.6507, 77.2334),
        ("Chandni Chowk", "heritage", "Bustling heritage bazaar famed for street food, silver, and spices.", 0.9, "6 min walk", 28.6506, 77.2303),
        ("Raj Ghat", "heritage", "Peaceful black marble riverside memorial dedicated to Mahatma Gandhi.", 2.6, "10 min drive", 28.6406, 77.2495),
        ("Akshardham (Delhi)", "temple", "Monumental carved pink-sandstone cultural temple complex along Yamuna.", 7.8, "22 min drive", 28.6127, 77.2773),
    ],
    "hawa_mahal": [
        ("City Palace, Jaipur", "heritage", "Royal Pink City palace courtyards with peacock gates and museum.", 0.5, "5 min walk", 26.9258, 75.8237),
        ("Jantar Mantar, Jaipur", "heritage", "UNESCO 18th-century astronomical instruments featuring Samrat Yantra.", 0.4, "4 min walk", 26.9248, 75.8246),
        ("Albert Hall Museum", "heritage", "Indo-Saracenic sandstone museum lit softly at dusk in Ram Niwas Garden.", 1.9, "8 min drive", 26.9116, 75.8195),
        ("Nahargarh Fort", "heritage", "Aravalli ridge fort offering panoramic views over Jaipur Pink City.", 14.5, "30 min drive", 26.9373, 75.8155),
        ("Jal Mahal", "heritage", "Symmetrical Rajput palace mirrored on Man Sagar Lake.", 5.2, "14 min drive", 26.9530, 75.8461),
    ],
    "amber_fort": [
        ("Jal Mahal", "heritage", "Symmetrical Rajput palace floating serenely inside Man Sagar Lake.", 4.8, "10 min drive", 26.9530, 75.8461),
        ("Jaigarh Fort", "heritage", "Fortress of Victory housing the world's largest wheeled cannon Jaivana.", 3.6, "12 min drive", 26.9851, 75.8456),
        ("Panna Meena Ka Kund", "heritage", "Geometric 16th-century criss-cross stepwell right behind Amber Fort.", 0.8, "5 min drive", 26.9885, 75.8511),
        ("Nahargarh Fort", "heritage", "Hilltop defense fort overlooking Jaipur's walled city.", 11.0, "25 min drive", 26.9373, 75.8155),
    ],
    "udaipur": [
        ("Jag Mandir", "heritage", "17th-century marble island palace reachable by Lake Pichola boat.", 1.5, "15 min boat", 24.5675, 73.6778),
        ("Saheliyon-ki-Bari", "nature", "Historic Courtyard of the Maidens filled with marble fountains and lotus pools.", 3.6, "12 min drive", 24.6029, 73.6855),
        ("Monsoon Palace", "heritage", "Hilltop marble palace glowing over Fateh Sagar Lake at sunset.", 8.5, "25 min drive", 24.5936, 73.6388),
        ("Bagore Ki Haveli", "heritage", "18th-century waterfront mansion hosting nightly Rajasthani folk dance.", 0.4, "5 min walk", 24.5798, 73.6815),
        ("Fateh Sagar Lake", "nature", "Scenic artificial lake framed by Aravalli peaks & solar observatory island.", 3.2, "10 min drive", 24.6012, 73.6736),
    ],
    "golden_temple_amritsar": [
        ("Jallianwala Bagh", "heritage", "Historic walled national memorial garden 400 meters from Golden Temple.", 0.5, "5 min walk", 31.6206, 74.8801),
        ("Partition Museum", "heritage", "Moving heritage museum chronicling 1947 stories and artifacts.", 0.9, "8 min walk", 31.6238, 74.8781),
        ("Gobindgarh Fort", "heritage", "18th-century Sikh military fortress featuring light-and-sound shows.", 2.6, "10 min drive", 31.6263, 74.8594),
        ("Wagah-Attari Border Ceremony", "heritage", "Iconic daily Beating Retreat border flag-lowering ceremony.", 31.0, "45 min drive", 31.6047, 74.5743),
        ("Durgiana Temple", "temple", "Silver-doored lake temple inspired by Golden Temple architecture.", 2.1, "10 min drive", 31.6295, 74.8732),
    ],
    "kedarnath": [
        ("Bhairavnath Temple", "temple", "Guardian mountain shrine perched high above Kedarnath valley.", 0.8, "25 min trek", 30.7376, 79.0706),
        ("Gaurikund", "temple", "Sacred thermal spring and base trek trailhead along Mandakini river.", 16.0, "Trek trail", 30.6526, 79.0258),
        ("Triyuginarayan Temple", "temple", "Ancient stone shrine famous for its eternal sacred flame.", 28.0, "Trek + drive", 30.6373, 78.9765),
        ("Vasuki Tal", "nature", "High-altitude alpine lake reflecting Chaukhamba snow peaks.", 8.0, "4 hr trek", 30.7429, 79.0221),
    ],
    "rishikesh": [
        ("Triveni Ghat", "temple", "Sacred bathing ghat hosting peaceful evening lamp ceremonies.", 4.6, "15 min drive", 30.1046, 78.2974),
        ("Parmarth Niketan", "temple", "Serene riverside spiritual campus at Swarg Ashram.", 2.1, "10 min walk", 30.1194, 78.3113),
        ("Neer Garh Waterfall", "waterfall", "Multi-tiered turquoise forest waterfall above Laxman Jhula road.", 3.5, "15 min drive", 30.1407, 78.3422),
        ("Chaurasi Kutia (Beatles Ashram)", "heritage", "Graffiti-lined forest meditation domes inside Rajaji Tiger Reserve.", 3.4, "14 min walk", 30.1128, 78.3119),
        ("Ram Jhula", "heritage", "Iconic iron suspension bridge linking Shivananda Nagar and Swarg Ashram.", 2.4, "10 min walk", 30.1235, 78.3145),
    ],
    "dal_lake": [
        ("Nishat Bagh", "nature", "12-tiered lakeside Persian terrace garden against Zabarwan hills.", 4.8, "12 min drive", 34.1249, 74.8806),
        ("Shalimar Bagh, Srinagar", "nature", "Emperor Jahangir's royal chinar-shaded Mughal garden.", 7.5, "18 min drive", 34.1494, 74.8726),
        ("Shankaracharya Temple", "temple", "Ancient stone hilltop Shiva temple overlooking all of Srinagar and Dal Lake.", 8.2, "22 min drive", 34.0789, 74.8434),
        ("Hazratbal Shrine", "heritage", "Spotless white marble mosque mirrored on Dal Lake's northern shore.", 1.8, "6 min drive", 34.1297, 74.8414),
        ("Indira Gandhi Memorial Tulip Garden", "nature", "Asia's largest terraced spring tulip garden below Zabarwan range.", 5.6, "15 min drive", 34.0953, 74.8837),
    ],
    "pangong": [
        ("Lukung Lake Entry Point", "nature", "Iconic lakeside photo point and prayer-flag shore at Pangong Tso entrance.", 14.0, "25 min drive", 33.9722, 78.4192),
        ("Merak Village Shore", "nature", "Quiet high-altitude Ladakhi lakeside village along Pangong shore.", 18.0, "35 min drive", 33.8012, 78.6095),
        ("Chang La Pass", "nature", "Dramatic snow-covered high Himalayan pass en route from Leh.", 68.0, "2.5 hr drive", 34.0469, 77.9306),
        ("Spangmik Lake Shore Trail", "nature", "Iconic turquoise pebble shore campsite along Pangong Tso.", 6.0, "15 min drive", 33.9082, 78.4452),
    ],
    "manali": [
        ("Atal Tunnel", "nature", "9-km Himalayan highway tunnel opening directly into Lahaul snow valley.", 15.0, "25 min drive", 32.4050, 77.1753),
        ("Hidimba Devi Temple", "temple", "Ancient cedar-forest pagoda wood shrine built in 1553.", 12.5, "25 min drive", 32.2484, 77.1807),
        ("Vashisht Temple & Hot Springs", "nature", "Natural sulfur thermal bath springs overlooking Beas valley.", 11.0, "22 min drive", 32.2654, 77.1877),
        ("Jogini Falls", "waterfall", "Scenic mountain trail cascade rising behind Vashisht village.", 12.2, "30 min drive", 32.2756, 77.1945),
        ("Rohtang Pass", "nature", "High Himalayan snow pass connecting Kullu and Lahaul valleys.", 38.0, "1.5 hr drive", 32.3716, 77.2466),
    ],
    "gateway": [
        ("Marine Drive, Mumbai", "nature", "Iconic curved 'Queen's Necklace' seafront boulevard.", 2.6, "10 min drive", 18.9432, 72.8236),
        ("Elephanta Caves", "heritage", "UNESCO rock-cut Shiva island caves 1 hour across Mumbai harbour.", 10.5, "1 hr ferry", 18.9633, 72.9315),
        ("Chhatrapati Shivaji Maharaj Vastu Sangrahalaya", "heritage", "Grand Indo-Saracenic dome museum showcasing Indian art & history.", 0.8, "6 min walk", 18.9269, 72.8326),
        ("Chhatrapati Shivaji Terminus", "heritage", "UNESCO Victorian Gothic railway station icon in South Mumbai.", 2.3, "10 min drive", 18.9401, 72.8354),
        ("Colaba Causeway", "heritage", "Lively heritage street market lined with colonial cafes and boutiques.", 0.4, "4 min walk", 18.9206, 72.8318),
    ],
    "ellora": [
        ("Grishneshwar Temple", "temple", "12th Jyotirlinga red-basalt temple located 1 km from Ellora Caves.", 1.1, "4 min drive", 20.0251, 75.1699),
        ("Daulatabad Fort", "heritage", "Formidable 12th-century conical hill citadel with defense tunnels.", 13.5, "22 min drive", 19.9428, 75.2130),
        ("Bibi Ka Maqbara", "heritage", "17th-century Mughal mausoleum built in homage to Taj Mahal.", 28.0, "45 min drive", 19.9015, 75.3202),
        ("Ajanta Caves", "heritage", "UNESCO 2nd-century BCE horseshoe cliff Buddhist painted caves.", 102.0, "2.5 hr drive", 20.5519, 75.7033),
    ],
    "baga_beach": [
        ("Calangute Beach", "beach", "Wide golden North Goa shoreline connecting directly south of Baga.", 1.8, "6 min drive", 15.5439, 73.7553),
        ("Anjuna Beach", "beach", "Red-laterite rocky cove known for coastal sunsets and artisan markets.", 4.5, "14 min drive", 15.5735, 73.7410),
        ("Chapora Fort", "heritage", "Cliffside Portuguese laterite fort commanding views over Vagator Bay.", 6.8, "18 min drive", 15.6054, 73.7365),
        ("Fort Aguada", "heritage", "17th-century coastal sea fort overlooking Mandovi river estuary.", 8.5, "22 min drive", 15.4920, 73.7736),
        ("Basilica of Bom Jesus", "heritage", "UNESCO 16th-century Baroque heritage church in Old Goa.", 24.0, "45 min drive", 15.5009, 73.9116),
    ],
    "dudhsagar": [
        ("Tambdi Surla Mahadev Temple", "temple", "12th-century Kadamba basalt Shiva shrine deep inside Mollem jungle.", 22.0, "45 min drive", 15.4390, 74.2528),
        ("Bhagwan Mahaveer Sanctuary", "nature", "Protected Western Ghats evergreen forest surrounding Dudhsagar.", 11.0, "25 min drive", 15.3770, 74.2294),
        ("Sahakari Spice Farm", "nature", "Fragrant tropical spice plantation offering traditional Goan lunches.", 34.0, "55 min drive", 15.4145, 74.0273),
        ("Shantadurga Temple (Kavlem)", "temple", "Graceful Goan courtyard temple nestled in Ponda hills.", 37.0, "1 hr drive", 15.4024, 73.9875),
    ],
    "statue_of_unity": [
        ("Valley of Flowers (Ekta Nagar)", "nature", "24-acre Narmada riverside flower garden blooming with 300+ species.", 2.1, "7 min shuttle", 21.8422, 73.7244),
        ("Sardar Sarovar Dam", "nature", "Panoramic overlook across India's colossal concrete gravity dam.", 4.5, "12 min shuttle", 21.8305, 73.7483),
        ("Sardar Patel Zoological Park", "nature", "Open-range wildlife park featuring lions, tigers, and geodesic aviary.", 3.8, "10 min shuttle", 21.8528, 73.7294),
        ("Zarwani Waterfall", "waterfall", "Forest waterfall inside Shoolpaneshwar Wildlife Sanctuary.", 18.0, "35 min drive", 21.7510, 73.8115),
    ],
    "victoria_memorial": [
        ("St. Paul's Cathedral, Kolkata", "heritage", "19th-century Gothic Revival cathedral right across Maidan grounds.", 0.5, "5 min walk", 22.5444, 88.3468),
        ("Indian Museum, Kolkata", "heritage", "India's oldest multidisciplinary museum on Chowringhee Road.", 1.9, "8 min drive", 22.5579, 88.3511),
        ("Prinsep Ghat", "heritage", "Greek-pillared Hooghly riverfront promenade glowing below Vidyasagar Setu.", 3.1, "12 min drive", 22.5561, 88.3316),
        ("Howrah Bridge", "heritage", "Iconic cantilevered steel bridge spanning Hooghly river.", 5.8, "20 min drive", 22.5851, 88.3468),
        ("Dakshineswar Kali Temple", "temple", "Historic riverside navaratna temple along Hooghly river.", 16.5, "40 min drive", 22.6550, 88.3575),
    ],
    "konark": [
        ("Chandrabhaga Beach", "beach", "Clean tranquil Bay of Bengal shore famed for golden sunrises.", 3.2, "8 min drive", 19.8669, 86.1157),
        ("Ramachandi Temple", "temple", "Scenic estuary shrine where Kusabhadra river meets the sea.", 7.5, "14 min drive", 19.8492, 86.0598),
        ("Jagannath Temple, Puri", "temple", "One of India's sacred Char Dham pilgrimage shrines on Puri coast.", 35.0, "50 min drive", 19.8049, 85.8179),
        ("Puri Beach", "beach", "Blue-Flag certified golden coastline popular for evening walks.", 34.0, "50 min drive", 19.7983, 85.8249),
        ("Raghurajpur Heritage Crafts Village", "heritage", "UNESCO heritage artisan village famed for Pattachitra paintings.", 42.0, "1 hr drive", 19.8828, 85.8286),
    ],
    "kaziranga": [
        ("Kohora Central Safari Range", "nature", "Prime rhino, swamp deer, and wild buffalo elephant/jeep safari zone.", 2.5, "8 min drive", 26.5880, 93.4090),
        ("Bagori Western Range", "nature", "Wetland-rich safari trail known for high rhino and waterfowl sightings.", 12.0, "22 min drive", 26.5992, 93.2712),
        ("Kaziranga National Orchid Park", "nature", "India's largest orchid conservatory showcasing 600+ Northeast orchids.", 4.5, "10 min drive", 26.5833, 93.4125),
        ("Kakochang Waterfalls", "waterfall", "Lush rubber and tea garden waterfall trail in nearby Bokakhat.", 26.0, "45 min drive", 26.5642, 93.5621),
    ],
}


def enrich_all_50_destinations(db: Session) -> None:
    """Populate real nearby attractions, real hotels/Veg & Non-Veg food, real transit & reviews for all 50 places."""
    destinations = list(db.scalars(select(Destination).order_by(Destination.id)).all())
    if not destinations:
        return

    reviewers: list[User] = []
    for uname, mail, fname, city in [
        ("asha", "asha@travel.local", "Asha Reddy", "Tirupati"),
        ("rahul", "rahul@travel.local", "Rahul Verma", "Hyderabad"),
        ("priya_travels", "priya@travel.local", "Priya Sharma", "Jaipur"),
        ("vikram_nomad", "vikram@travel.local", "Vikram Nair", "Bengaluru"),
    ]:
        existing = db.query(User).filter(User.username == uname).first()
        if not existing:
            existing, _ = register_user(
                db, username=uname, email=mail, password="travel123",
                full_name=fname, preferred_categories="temple,heritage,nature,waterfall", home_city=city,
            )
        if existing:
            reviewers.append(existing)

    for idx, dest in enumerate(destinations):
        key = dest.image_url.rsplit("/", 1)[-1].split(".")[0]

        # 1. Refresh NearbySpots if missing or lacks curated spots / image_url
        spot_specs = NEARBY_BY_KEY.get(key, [])
        existing_spots = list(db.scalars(select(NearbySpot).where(NearbySpot.destination_id == dest.id)).all())
        needs_spot_refresh = (
            len(existing_spots) == 0
            or (spot_specs and len(existing_spots) < len(spot_specs))
            or any(not sp.image_url for sp in existing_spots)
        )
        if needs_spot_refresh and spot_specs:
            existing_imgs = {sp.name: sp.image_url for sp in existing_spots if sp.image_url}
            if existing_spots:
                db.query(NearbySpot).filter(NearbySpot.destination_id == dest.id).delete()
                db.flush()
            for s_name, s_cat, s_desc, s_dist, s_time, s_lat, s_lon in spot_specs:
                db.add(
                    NearbySpot(
                        destination_id=dest.id,
                        name=s_name,
                        category=s_cat,
                        description=s_desc,
                        distance_km=s_dist,
                        travel_time=s_time,
                        image_url=existing_imgs.get(s_name, dest.image_url),
                        latitude=s_lat,
                        longitude=s_lon,
                    )
                )

        # 2. Replace any generic, stale, or incomplete TransitRoutes with verified real hubs
        t_specs = REAL_TRANSIT_BY_KEY.get(key, [])
        existing_transit = list(
            db.scalars(select(TransitRoute).where(TransitRoute.origin_destination_id == dest.id)).all()
        )
        expected_t_points = [t[0] for t in t_specs]
        actual_t_points = [tr.boarding_point for tr in existing_transit]
        if t_specs and actual_t_points != expected_t_points:
            if existing_transit:
                db.query(TransitRoute).filter(TransitRoute.origin_destination_id == dest.id).delete()
                db.flush()
            for b_pt, t_town, mode, op, freq, fare, burl in t_specs:
                db.add(
                    TransitRoute(
                        origin_destination_id=dest.id,
                        boarding_point=b_pt,
                        target_town=t_town,
                        transport_mode=mode,
                        operator_name=op,
                        frequency_notes=freq,
                        estimated_fare=fare,
                        booking_url=burl,
                    )
                )

        # 3. Replace any generic or mislocated LocalAmenities with verified real hotels & Veg/Non-Veg dining
        a_specs = REAL_AMENITIES_BY_KEY.get(key, [])
        existing_amenities = list(
            db.scalars(select(LocalAmenity).where(LocalAmenity.destination_id == dest.id)).all()
        )
        expected_a_names = sorted(a[2] for a in a_specs)
        actual_a_names = sorted(a.name for a in existing_amenities)
        has_bad_coords = any(abs(a.latitude - (dest.latitude + 0.004)) < 1e-6 for a in existing_amenities)
        if a_specs and (actual_a_names != expected_a_names or has_bad_coords):
            if existing_amenities:
                db.query(LocalAmenity).filter(LocalAmenity.destination_id == dest.id).delete()
                db.flush()
            for a_type, diet, a_name, spec, tier, rat, a_lat, a_lon, addr in a_specs:
                db.add(
                    LocalAmenity(
                        destination_id=dest.id,
                        amenity_type=a_type,
                        diet_type=diet,
                        name=a_name,
                        specialty=spec,
                        price_tier=tier,
                        latitude=a_lat,
                        longitude=a_lon,
                        rating=rat,
                        address=addr,
                    )
                )

        # 4. Ensure >= 2 reviews per destination
        existing_revs = db.query(Review).filter(Review.destination_id == dest.id).count()
        if existing_revs < 2 and reviewers:
            r1 = reviewers[idx % len(reviewers)]
            r2 = reviewers[(idx + 1) % len(reviewers)]
            for author, score, r_title, r_comment, v_date in [
                (
                    r1,
                    5 if dest.avg_rating >= 4.7 else 4,
                    f"Best visited during {dest.best_season}",
                    f"{dest.name} is well worth the trip. Go early morning for peaceful photos and cleaner crowds; nearby spots and local food stalls are easy to reach.",
                    "2026-10",
                ),
                (
                    r2,
                    4,
                    f"Smooth bus access & great nearby sights",
                    f"Transport connectivity to {dest.name} in {dest.state} is convenient. Combine it with at least 2 nearby attractions on the map for a full day itinerary.",
                    "2026-11",
                ),
            ]:
                already_rated = (
                    db.query(Rating)
                    .filter(Rating.user_id == author.id, Rating.destination_id == dest.id)
                    .first()
                )
                if not already_rated:
                    db.add(Rating(user_id=author.id, destination_id=dest.id, score=score))
                db.add(
                    Review(
                        user_id=author.id,
                        destination_id=dest.id,
                        rating_value=score,
                        title=r_title,
                        comment=r_comment,
                        visit_date=v_date,
                        sentiment_label="positive",
                    )
                )

    db.commit()