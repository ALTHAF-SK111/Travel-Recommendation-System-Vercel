"""Weighted travel recommendation engine and hub-cluster discovery."""

from __future__ import annotations

import math
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from config import Config
from database.models import (
    Destination,
    LocalAmenity,
    NearbySpot,
    Recommendation,
    TransitRoute,
    UserProfile,
)
from modules.geolocation import haversine_km
from modules.social_graph import get_accepted_friend_ids, get_destination_social_score


@dataclass
class RankedDestination:
    """Destination enriched with component scores S = w1*I + w2*G + w3*P + w4*C."""

    destination: Destination
    distance_km: float
    is_cluster_subplace: bool
    score_image: float
    score_geo: float
    score_pref: float
    score_social: float
    final_score: float


def _preference_score(dest: Destination, preferred_categories: set[str]) -> float:
    """Compute user interest match score in [0, 1]."""
    if not preferred_categories:
        return 0.5
    dest_cat = dest.category.strip().lower()
    if dest_cat in preferred_categories:
        return 1.0
    desc = dest.description.lower()
    if any(cat in desc for cat in preferred_categories):
        return 0.7
    return 0.25


def compute_recommendations(
    db: Session,
    user_id: int,
    anchor_destination: Destination,
    uploaded_image_id: int | None = None,
    user_lat: float | None = None,
    user_lon: float | None = None,
    radius_km: float = Config.DEFAULT_CLUSTER_RADIUS_KM,
    visual_scores: dict[int, float] | None = None,
) -> list[RankedDestination]:
    """Rank hub sub-places and nearby destinations using S = w1*I + w2*G + w3*P + w4*C."""
    profile = db.scalar(select(UserProfile).where(UserProfile.user_id == user_id))
    preferred = {
        c.strip().lower()
        for c in (profile.preferred_categories if profile else "").split(",")
        if c.strip()
    }
    friend_ids = get_accepted_friend_ids(db, user_id)

    origin_lat = user_lat if user_lat is not None else anchor_destination.latitude
    origin_lon = user_lon if user_lon is not None else anchor_destination.longitude
    hub_id = anchor_destination.parent_hub_id or anchor_destination.id

    all_destinations = list(db.scalars(select(Destination)).all())
    weights = Config.REC_WEIGHTS
    ranked: list[RankedDestination] = []

    for dest in all_destinations:
        dist_from_anchor = haversine_km(
            anchor_destination.latitude, anchor_destination.longitude, dest.latitude, dest.longitude
        )
        is_subplace = dest.parent_hub_id == hub_id or dest.id == hub_id

        if not is_subplace and dist_from_anchor > radius_km:
            continue

        dist_from_user = haversine_km(origin_lat, origin_lon, dest.latitude, dest.longitude)
        score_i = (
            visual_scores.get(dest.id, 0.72 if is_subplace else 0.40)
            if visual_scores
            else (1.0 if dest.id == anchor_destination.id else (0.78 if is_subplace else 0.45))
        )
        score_g = round(math.exp(-dist_from_anchor / max(20.0, radius_km * 0.45)), 4)
        score_p = _preference_score(dest, preferred)
        score_c = get_destination_social_score(db, dest, friend_ids)

        final_score = round(
            weights["image"] * score_i
            + weights["geo"] * score_g
            + weights["preference"] * score_p
            + weights["social"] * score_c,
            4,
        )

        ranked.append(
            RankedDestination(
                destination=dest,
                distance_km=dist_from_user,
                is_cluster_subplace=is_subplace and dest.id != anchor_destination.id,
                score_image=round(score_i, 4),
                score_geo=round(score_g, 4),
                score_pref=round(score_p, 4),
                score_social=round(score_c, 4),
                final_score=final_score,
            )
        )

    ranked.sort(key=lambda item: (item.destination.id == anchor_destination.id, item.final_score), reverse=True)

    for item in ranked[:12]:
        db.add(
            Recommendation(
                user_id=user_id,
                uploaded_image_id=uploaded_image_id,
                destination_id=item.destination.id,
                score_image=item.score_image,
                score_geo=item.score_geo,
                score_pref=item.score_pref,
                score_social=item.score_social,
                final_score=item.final_score,
                distance_km=item.distance_km,
            )
        )
    db.flush()
    return ranked


def get_destination_details(
    db: Session,
    destination_id: int,
    radius_km: float = Config.DEFAULT_CLUSTER_RADIUS_KM,
) -> dict:
    """Fetch destination hub, nearby sub-places & local sights, stays/Veg/Non-Veg food, and transit."""
    dest = db.get(Destination, destination_id)
    if not dest:
        return {}

    hub_id = dest.parent_hub_id or dest.id
    parent_hub = db.get(Destination, hub_id) if dest.parent_hub_id else None

    # 1. Sibling or regional Destination hubs within radius
    all_dests = list(db.scalars(select(Destination)).all())
    nearby_places = []
    seen_names: set[str] = {dest.name.lower()}
    for candidate in all_dests:
        if candidate.id == dest.id:
            continue
        dist = haversine_km(dest.latitude, dest.longitude, candidate.latitude, candidate.longitude)
        if candidate.parent_hub_id == hub_id or dist <= radius_km:
            nearby_places.append({"destination": candidate, "distance_km": dist})
            seen_names.add(candidate.name.lower())
    nearby_places.sort(key=lambda item: item["distance_km"])

    # 2. Dedicated popular sightseeing spots right around this destination
    local_spots = list(
        db.scalars(
            select(NearbySpot)
            .where(NearbySpot.destination_id == dest.id, NearbySpot.distance_km <= max(radius_km, 25.0))
            .order_by(NearbySpot.distance_km)
        ).all()
    )
    filtered_spots = [sp for sp in local_spots if sp.name.lower() not in seen_names]

    # 3. Hotels & Veg/Non-Veg dining (each destination has its own verified local amenities)
    amenities = list(
        db.scalars(
            select(LocalAmenity)
            .where(LocalAmenity.destination_id == dest.id)
            .order_by(LocalAmenity.rating.desc())
        ).all()
    )

    hotels = [a for a in amenities if a.amenity_type == "hotel"]
    food_spots = [a for a in amenities if a.amenity_type in {"restaurant", "food"}]
    pure_veg_count = sum(1 for f in food_spots if f.diet_type == "Pure Veg")
    non_veg_count = sum(1 for f in food_spots if f.diet_type in {"Non-Veg", "Veg & Non-Veg"})

    # 4. Transit hubs & bus stops for this specific destination
    transit_routes = list(
        db.scalars(
            select(TransitRoute).where(TransitRoute.origin_destination_id == dest.id)
        ).all()
    )

    return {
        "destination": dest,
        "parent_hub": parent_hub,
        "nearby_places": nearby_places,
        "nearby_spots": filtered_spots,
        "total_nearby_count": len(nearby_places) + len(filtered_spots),
        "hotels": hotels,
        "food_spots": food_spots,
        "pure_veg_count": pure_veg_count,
        "non_veg_count": non_veg_count,
        "transit_routes": transit_routes,
    }