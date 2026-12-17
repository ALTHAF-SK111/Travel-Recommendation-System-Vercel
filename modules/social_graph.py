"""Social graph, friend connections, ratings, reviews, and review intelligence."""

from __future__ import annotations

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from database.models import (
    Destination,
    Rating,
    Review,
    User,
    UserActivity,
    UserConnection,
)

POSITIVE_TERMS = {
    "amazing",
    "peaceful",
    "clean",
    "beautiful",
    "divine",
    "organized",
    "great",
    "best",
    "scenic",
    "helpful",
    "recommend",
}
NEGATIVE_TERMS = {
    "crowded",
    "dirty",
    "expensive",
    "bad",
    "delay",
    "slow",
    "confusing",
    "poor",
    "traffic",
}


def classify_review_sentiment(rating_value: int, comment: str) -> str:
    """Compute lightweight deterministic sentiment label from score and keywords."""
    words = set(comment.lower().replace(",", " ").replace(".", " ").split())
    pos = len(words & POSITIVE_TERMS)
    neg = len(words & NEGATIVE_TERMS)
    if rating_value >= 4 and pos >= neg:
        return "positive"
    if rating_value <= 2 or neg > pos + 1:
        return "constructive"
    return "balanced"


def get_accepted_friend_ids(db: Session, user_id: int) -> set[int]:
    """Return user IDs of accepted friends for social-graph weighting."""
    rows = db.scalars(
        select(UserConnection).where(
            UserConnection.status == "accepted",
            or_(UserConnection.requester_id == user_id, UserConnection.addressee_id == user_id),
        )
    ).all()
    friends: set[int] = set()
    for row in rows:
        friends.add(row.addressee_id if row.requester_id == user_id else row.requester_id)
    return friends


def get_friends_overview(db: Session, user_id: int) -> dict:
    """Return accepted friends, incoming pending requests, and suggested explorers."""
    all_conns = db.scalars(
        select(UserConnection).where(
            or_(UserConnection.requester_id == user_id, UserConnection.addressee_id == user_id)
        )
    ).all()

    accepted_ids: set[int] = set()
    incoming_requests = []
    outgoing_ids: set[int] = set()

    for conn in all_conns:
        if conn.status == "accepted":
            accepted_ids.add(conn.addressee_id if conn.requester_id == user_id else conn.requester_id)
        elif conn.status == "pending":
            if conn.addressee_id == user_id:
                requester = db.get(User, conn.requester_id)
                if requester:
                    incoming_requests.append({"connection": conn, "user": requester})
            else:
                outgoing_ids.add(conn.addressee_id)

    friends = (
        list(db.scalars(select(User).where(User.id.in_(accepted_ids))).all())
        if accepted_ids
        else []
    )

    excluded = accepted_ids | outgoing_ids | {user_id} | {req["user"].id for req in incoming_requests}
    suggestions = list(db.scalars(select(User).where(~User.id.in_(excluded)).limit(6)).all())

    recent_friend_activities = []
    if accepted_ids:
        rows = db.scalars(
            select(UserActivity)
            .where(UserActivity.user_id.in_(accepted_ids))
            .order_by(UserActivity.created_at.desc())
            .limit(8)
        ).all()
        for act in rows:
            actor = db.get(User, act.user_id)
            dest = db.get(Destination, act.destination_id) if act.destination_id else None
            recent_friend_activities.append({"activity": act, "user": actor, "destination": dest})

    return {
        "friends": friends,
        "incoming_requests": incoming_requests,
        "suggestions": suggestions,
        "friend_activities": recent_friend_activities,
    }


def send_friend_request(db: Session, requester_id: int, identifier: str) -> tuple[bool, str]:
    """Create a pending friend connection to another user by username or email."""
    clean = identifier.strip()
    target = db.scalar(select(User).where(or_(User.username == clean, User.email == clean.lower())))
    if not target:
        return False, "No user found with that username or email."
    if target.id == requester_id:
        return False, "You cannot send a friend request to yourself."

    existing = db.scalar(
        select(UserConnection).where(
            or_(
                and_(
                    UserConnection.requester_id == requester_id,
                    UserConnection.addressee_id == target.id,
                ),
                and_(
                    UserConnection.requester_id == target.id,
                    UserConnection.addressee_id == requester_id,
                ),
            )
        )
    )
    if existing:
        if existing.status == "accepted":
            return False, f"You are already connected with {target.username}."
        return False, f"A connection request with {target.username} is already {existing.status}."

    db.add(UserConnection(requester_id=requester_id, addressee_id=target.id, status="pending"))
    db.flush()
    return True, f"Friend request sent to {target.username}."


def respond_friend_request(db: Session, connection_id: int, user_id: int, action: str) -> tuple[bool, str]:
    """Accept or decline a pending incoming friend request."""
    conn = db.get(UserConnection, connection_id)
    if not conn or conn.addressee_id != user_id or conn.status != "pending":
        return False, "Pending friend request not found."

    if action == "accept":
        conn.status = "accepted"
        db.flush()
        return True, "Friend request accepted."
    conn.status = "declined"
    db.flush()
    return True, "Friend request declined."


def submit_review(
    db: Session,
    user_id: int,
    destination_id: int,
    rating_value: int,
    title: str,
    comment: str,
    visit_date: str = "",
) -> tuple[Review | None, str | None]:
    """Store rating + review, update destination average, and log user activity."""
    dest = db.get(Destination, destination_id)
    if not dest:
        return None, "Destination not found."
    if not (1 <= rating_value <= 5):
        return None, "Rating must be between 1 and 5."
    if len(comment.strip()) < 5:
        return None, "Please write a brief review (at least 5 characters)."

    existing_rating = db.scalar(
        select(Rating).where(Rating.user_id == user_id, Rating.destination_id == destination_id)
    )
    if existing_rating:
        existing_rating.score = rating_value
    else:
        db.add(Rating(user_id=user_id, destination_id=destination_id, score=rating_value))

    sentiment = classify_review_sentiment(rating_value, comment)
    review = Review(
        user_id=user_id,
        destination_id=destination_id,
        rating_value=rating_value,
        title=title.strip() or f"Visit to {dest.name}",
        comment=comment.strip(),
        visit_date=visit_date.strip(),
        sentiment_label=sentiment,
    )
    db.add(review)
    db.add(
        UserActivity(
            user_id=user_id,
            activity_type="review",
            destination_id=destination_id,
            details=f"Rated {dest.name} {rating_value}/5",
        )
    )
    db.flush()

    all_scores = list(db.scalars(select(Rating.score).where(Rating.destination_id == destination_id)).all())
    if all_scores:
        dest.avg_rating = round(sum(all_scores) / len(all_scores), 2)
    db.flush()
    return review, None


def get_destination_social_score(db: Session, dest: Destination, friend_ids: set[int]) -> float:
    """Compute normalized social score C in [0, 1] blending overall and friend ratings."""
    base_score = max(0.0, min(1.0, dest.avg_rating / 5.0))
    if not friend_ids:
        return round(base_score, 4)

    friend_scores = list(
        db.scalars(
            select(Rating.score).where(
                Rating.destination_id == dest.id,
                Rating.user_id.in_(friend_ids),
            )
        ).all()
    )
    if not friend_scores:
        return round(base_score, 4)

    friend_avg = (sum(friend_scores) / len(friend_scores)) / 5.0
    return round(0.55 * friend_avg + 0.45 * base_score, 4)


def get_destination_reviews_summary(db: Session, destination_id: int, current_user_id: int) -> dict:
    """Retrieve all reviews plus comparative metrics between community and accepted friends."""
    friend_ids = get_accepted_friend_ids(db, current_user_id)
    rows = db.scalars(
        select(Review)
        .where(Review.destination_id == destination_id)
        .order_by(Review.created_at.desc())
    ).all()

    enriched = []
    friend_ratings = []
    all_ratings = []
    sentiment_counts = {"positive": 0, "balanced": 0, "constructive": 0}

    for rev in rows:
        author = db.get(User, rev.user_id)
        is_friend = rev.user_id in friend_ids
        all_ratings.append(rev.rating_value)
        if is_friend:
            friend_ratings.append(rev.rating_value)
        sentiment_counts[rev.sentiment_label] = sentiment_counts.get(rev.sentiment_label, 0) + 1
        enriched.append({"review": rev, "author": author, "is_friend": is_friend})

    return {
        "reviews": enriched,
        "total_count": len(enriched),
        "community_avg": round(sum(all_ratings) / len(all_ratings), 2) if all_ratings else None,
        "friend_avg": round(sum(friend_ratings) / len(friend_ratings), 2) if friend_ratings else None,
        "sentiment_counts": sentiment_counts,
    }