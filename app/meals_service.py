from datetime import date, datetime, timedelta, timezone
import re
from typing import Any

from bson import ObjectId
from pymongo import DESCENDING

from app.cloudinary_service import delete_food_image
from app.database import daily_logs_collection, food_cards_collection
from app.ai_service import CalorIQError, generate_coach_summary
from app.schemas import MealSavePayload, MealUpdatePayload

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
VALID_CATEGORIES = {"breakfast", "lunch", "dinner", "snack"}


def today_utc_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def validate_date_str(date_str: str | None) -> str:
    if not date_str:
        return today_utc_date()
    if not DATE_RE.match(date_str):
        raise CalorIQError("Invalid date format. Expected YYYY-MM-DD.", 400)
    return date_str


def infer_meal_category(logged_at_str: str | None = None) -> str:
    hour = datetime.now(timezone.utc).hour
    if logged_at_str:
        try:
            dt = datetime.fromisoformat(logged_at_str.replace("Z", "+00:00"))
            hour = dt.hour
        except ValueError:
            pass
    if 5 <= hour < 11:
        return "breakfast"
    if 11 <= hour < 16:
        return "lunch"
    if 16 <= hour < 19:
        return "snack"
    return "dinner"


def _macro_goals_from_user(user: dict) -> dict:
    return {
        "protein": int(user.get("daily_protein_goal") or 120),
        "carbs": int(user.get("daily_carbs_goal") or 220),
        "fat": int(user.get("daily_fat_goal") or 65),
        "fiber": int(user.get("daily_fiber_goal") or 30),
    }


def _r1(value: float) -> float:
    return round(float(value), 1)


def scale_meal_fields(
    base_portion: dict,
    base_nutrition: dict,
    base_items: list[dict],
    factor: float,
) -> tuple[dict, dict, list[dict]]:
    scaled_portion = {
        "estimated_weight_grams": round(float(base_portion.get("estimated_weight_grams", 0)) * factor),
        "portion_size": base_portion.get("portion_size", "1 serving"),
        "visual_reasoning": base_portion.get("visual_reasoning", ""),
    }
    scaled_nutrition = {
        "calories": round(float(base_nutrition.get("calories", 0)) * factor),
        "carbs": _r1(float(base_nutrition.get("carbs", 0)) * factor),
        "protein": _r1(float(base_nutrition.get("protein", 0)) * factor),
        "fat": _r1(float(base_nutrition.get("fat", 0)) * factor),
        "fiber": _r1(float(base_nutrition.get("fiber", 0)) * factor),
    }
    scaled_items = [
        {
            "name": item.get("name", ""),
            "grams": round(float(item.get("grams", 0)) * factor),
            "calories": round(float(item.get("calories", 0)) * factor),
        }
        for item in base_items
    ]
    return scaled_portion, scaled_nutrition, scaled_items


def serialize_food_card(doc: dict) -> dict:
    logged_at = doc.get("logged_at")
    if isinstance(logged_at, datetime):
        logged_at_str = logged_at.isoformat()
    else:
        logged_at_str = str(logged_at or "")

    category = doc.get("meal_category")
    if category not in VALID_CATEGORIES:
        category = infer_meal_category(logged_at_str)

    return {
        "id": str(doc["_id"]),
        "user_id": doc["user_id"],
        "date": doc["date"],
        "logged_at": logged_at_str,
        "meal_category": category,
        "image": doc.get("image") or {"url": "", "public_id": "", "width": None, "height": None},
        "is_favorite": bool(doc.get("is_favorite", False)),
        "label": doc.get("label", "Meal"),
        "cuisine": doc.get("cuisine", ""),
        "confidence": int(doc.get("confidence", 0)),
        "description": doc.get("description", ""),
        "alternatives": doc.get("alternatives") or [],
        "tags": doc.get("tags") or [],
        "hint": doc.get("hint", ""),
        "portion_factor": float(doc.get("portion_factor", 1.0)),
        "base_portion_estimation": doc.get("base_portion_estimation") or doc.get("portion_estimation") or {},
        "base_nutrition": doc.get("base_nutrition") or doc.get("nutrition") or {},
        "base_items": doc.get("base_items") or doc.get("items") or [],
        "portion_estimation": doc.get("portion_estimation") or {},
        "nutrition": doc.get("nutrition") or {},
        "items": doc.get("items") or [],
        "health_score": doc.get("health_score"),
        "health_notes": doc.get("health_notes", ""),
        "palette": doc.get("palette") or [],
    }


def compute_totals_from_meals(meals: list[dict]) -> dict:
    totals = {
        "calories": 0.0,
        "carbs": 0.0,
        "protein": 0.0,
        "fat": 0.0,
        "fiber": 0.0,
        "weight_grams": 0.0,
        "meal_count": len(meals),
    }
    for m in meals:
        n = m.get("nutrition") or {}
        p = m.get("portion_estimation") or {}
        totals["calories"] += float(n.get("calories", 0))
        totals["carbs"] += float(n.get("carbs", 0))
        totals["protein"] += float(n.get("protein", 0))
        totals["fat"] += float(n.get("fat", 0))
        totals["fiber"] += float(n.get("fiber", 0))
        totals["weight_grams"] += float(p.get("estimated_weight_grams", 0))

    return {
        "calories": round(totals["calories"]),
        "carbs": _r1(totals["carbs"]),
        "protein": _r1(totals["protein"]),
        "fat": _r1(totals["fat"]),
        "fiber": _r1(totals["fiber"]),
        "weight_grams": round(totals["weight_grams"]),
        "meal_count": totals["meal_count"],
    }


def sync_daily_log(user_id: str, date_str: str, daily_calorie_goal: int) -> dict:
    cards = list(
        food_cards_collection()
        .find({"user_id": user_id, "date": date_str})
        .sort("logged_at", DESCENDING)
    )
    totals = compute_totals_from_meals(cards)
    existing = daily_logs_collection().find_one({"user_id": user_id, "date": date_str})
    water_ml = int((existing or {}).get("water_ml") or 0)

    if not cards and water_ml <= 0:
        daily_logs_collection().delete_one({"user_id": user_id, "date": date_str})
        return totals

    preview_images = [
        c["image"]["url"]
        for c in cards
        if (c.get("image") or {}).get("url")
    ][:4]
    meal_labels = [c.get("label", "Meal") for c in cards]

    daily_logs_collection().update_one(
        {"user_id": user_id, "date": date_str},
        {
            "$set": {
                "user_id": user_id,
                "date": date_str,
                "daily_calorie_goal": int(daily_calorie_goal or 2000),
                "totals": totals,
                "preview_images": preview_images,
                "meal_labels": meal_labels,
                "updated_at": datetime.now(timezone.utc),
            },
            "$setOnInsert": {"water_ml": 0},
        },
        upsert=True,
    )
    return totals


def _delete_image_if_unreferenced(public_id: str) -> None:
    if not public_id:
        return
    remaining = food_cards_collection().count_documents({"image.public_id": public_id})
    if remaining == 0:
        delete_food_image(public_id)


def create_food_card(
    user: dict,
    payload: MealSavePayload,
    image_meta: dict,
) -> dict:
    user_id = str(user["_id"])
    date_str = validate_date_str(payload.date)
    now = datetime.now(timezone.utc)
    logged_at = payload.logged_at or now.isoformat()
    category = payload.meal_category or infer_meal_category(logged_at)

    base_portion = payload.portion_estimation.model_dump()
    base_nutrition = payload.nutrition.model_dump()
    base_items = [item.model_dump() for item in payload.items]
    factor = float(payload.portion_factor)

    scaled_portion, scaled_nutrition, scaled_items = scale_meal_fields(
        base_portion, base_nutrition, base_items, factor
    )

    doc: dict[str, Any] = {
        "user_id": user_id,
        "date": date_str,
        "logged_at": logged_at,
        "meal_category": category,
        "image": image_meta,
        "is_favorite": bool(payload.is_favorite),
        "label": payload.label.strip(),
        "cuisine": payload.cuisine.strip(),
        "confidence": int(payload.confidence),
        "description": payload.description.strip(),
        "alternatives": [a.strip() for a in payload.alternatives if a.strip()][:3],
        "tags": [t.strip().lower() for t in payload.tags if t.strip()][:5],
        "hint": payload.hint.strip()[:300],
        "portion_factor": factor,
        "base_portion_estimation": base_portion,
        "base_nutrition": base_nutrition,
        "base_items": base_items,
        "portion_estimation": scaled_portion,
        "nutrition": scaled_nutrition,
        "items": scaled_items,
        "health_score": payload.health_score,
        "health_notes": payload.health_notes.strip(),
        "palette": [c for c in payload.palette if isinstance(c, str)][:8],
        "created_at": now,
        "updated_at": now,
    }

    inserted = food_cards_collection().insert_one(doc)
    doc["_id"] = inserted.inserted_id
    sync_daily_log(user_id, date_str, int(user.get("daily_calorie_goal") or 2000))
    return serialize_food_card(doc)


def get_day_detail(user: dict, date_str: str) -> dict:
    user_id = str(user["_id"])
    valid_date = validate_date_str(date_str)
    docs = list(
        food_cards_collection()
        .find({"user_id": user_id, "date": valid_date})
        .sort("logged_at", DESCENDING)
    )
    meals = [serialize_food_card(d) for d in docs]
    totals = compute_totals_from_meals(docs)
    daily_doc = daily_logs_collection().find_one({"user_id": user_id, "date": valid_date})
    water_ml = int((daily_doc or {}).get("water_ml") or 0)
    return {
        "date": valid_date,
        "daily_calorie_goal": int(user.get("daily_calorie_goal") or 2000),
        "daily_water_goal_ml": int(user.get("daily_water_goal_ml") or 2500),
        "water_ml": water_ml,
        "macro_goals": _macro_goals_from_user(user),
        "totals": totals,
        "meals": meals,
    }


def update_daily_water(
    user: dict,
    date_str: str | None,
    delta_ml: int | None = None,
    water_ml: int | None = None,
) -> dict:
    user_id = str(user["_id"])
    valid_date = validate_date_str(date_str)
    water_goal = int(user.get("daily_water_goal_ml") or 2500)
    calorie_goal = int(user.get("daily_calorie_goal") or 2000)

    existing = daily_logs_collection().find_one({"user_id": user_id, "date": valid_date})
    current_water = int((existing or {}).get("water_ml") or 0)

    if water_ml is not None:
        next_water = max(0, min(20000, int(water_ml)))
    elif delta_ml is not None:
        next_water = max(0, min(20000, current_water + int(delta_ml)))
    else:
        raise CalorIQError("Provide delta_ml or water_ml.", 400)

    cards = list(
        food_cards_collection()
        .find({"user_id": user_id, "date": valid_date})
        .sort("logged_at", DESCENDING)
    )
    totals = compute_totals_from_meals(cards)

    if not cards and next_water <= 0:
        daily_logs_collection().delete_one({"user_id": user_id, "date": valid_date})
    else:
        preview_images = [
            c["image"]["url"]
            for c in cards
            if (c.get("image") or {}).get("url")
        ][:4]
        meal_labels = [c.get("label", "Meal") for c in cards]
        daily_logs_collection().update_one(
            {"user_id": user_id, "date": valid_date},
            {
                "$set": {
                    "user_id": user_id,
                    "date": valid_date,
                    "daily_calorie_goal": calorie_goal,
                    "totals": totals,
                    "preview_images": preview_images,
                    "meal_labels": meal_labels,
                    "water_ml": next_water,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
            upsert=True,
        )

    return {
        "date": valid_date,
        "water_ml": next_water,
        "daily_water_goal_ml": water_goal,
    }


def get_favorite_meals(user: dict) -> list[dict]:
    user_id = str(user["_id"])
    docs = list(
        food_cards_collection()
        .find({"user_id": user_id, "is_favorite": True})
        .sort("logged_at", DESCENDING)
    )
    seen_labels: set[str] = set()
    unique: list[dict] = []
    for doc in docs:
        key = (doc.get("label") or "").strip().lower()
        if key and key not in seen_labels:
            seen_labels.add(key)
            unique.append(serialize_food_card(doc))
        if len(unique) >= 12:
            break
    return unique


def get_owned_meal(user_id: str, meal_id: str) -> dict:
    if not ObjectId.is_valid(meal_id):
        raise CalorIQError("Invalid meal ID.", 404)
    doc = food_cards_collection().find_one({"_id": ObjectId(meal_id)})
    if not doc:
        raise CalorIQError("Food card not found.", 404)
    if doc.get("user_id") != user_id:
        raise CalorIQError("You do not have permission to access this meal.", 403)
    return doc


def update_meal_card(user: dict, meal_id: str, body: MealUpdatePayload) -> dict:
    user_id = str(user["_id"])
    doc = get_owned_meal(user_id, meal_id)

    updates: dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}

    if body.label is not None:
        cleaned = body.label.strip()
        if not cleaned:
            raise CalorIQError("Dish name cannot be empty.", 400)
        updates["label"] = cleaned

    if body.meal_category is not None:
        updates["meal_category"] = body.meal_category

    if body.is_favorite is not None:
        updates["is_favorite"] = bool(body.is_favorite)

    has_edited_details = (
        body.items is not None
        or body.nutrition is not None
        or body.portion_estimation is not None
    )

    if has_edited_details:
        current_items = [item.model_dump() for item in body.items] if body.items is not None else (doc.get("items") or [])
        current_nutrition = body.nutrition.model_dump() if body.nutrition is not None else (doc.get("nutrition") or {})
        current_portion = body.portion_estimation.model_dump() if body.portion_estimation is not None else (doc.get("portion_estimation") or {})

        factor = float(body.portion_factor if body.portion_factor is not None else 1.0)
        updates["portion_factor"] = factor
        updates["base_items"] = current_items
        updates["base_nutrition"] = current_nutrition
        updates["base_portion_estimation"] = current_portion

        scaled_portion, scaled_nutrition, scaled_items = scale_meal_fields(
            current_portion, current_nutrition, current_items, factor
        )
        updates["items"] = scaled_items
        updates["nutrition"] = scaled_nutrition
        updates["portion_estimation"] = scaled_portion
    elif body.portion_factor is not None:
        base_portion = doc.get("base_portion_estimation") or doc.get("portion_estimation") or {}
        base_nutrition = doc.get("base_nutrition") or doc.get("nutrition") or {}
        base_items = doc.get("base_items") or doc.get("items") or []
        scaled_portion, scaled_nutrition, scaled_items = scale_meal_fields(
            base_portion, base_nutrition, base_items, body.portion_factor
        )
        updates["portion_factor"] = float(body.portion_factor)
        updates["portion_estimation"] = scaled_portion
        updates["nutrition"] = scaled_nutrition
        updates["items"] = scaled_items

    food_cards_collection().update_one({"_id": doc["_id"]}, {"$set": updates})
    updated = food_cards_collection().find_one({"_id": doc["_id"]})
    sync_daily_log(user_id, doc["date"], int(user.get("daily_calorie_goal") or 2000))
    return serialize_food_card(updated)


def relog_meal_card(
    user: dict,
    meal_id: str,
    target_date: str | None,
    logged_at: str | None,
    meal_category: str | None = None,
) -> dict:
    user_id = str(user["_id"])
    source = get_owned_meal(user_id, meal_id)
    date_str = validate_date_str(target_date)
    now = datetime.now(timezone.utc)
    final_logged_at = logged_at or now.isoformat()
    category = meal_category or infer_meal_category(final_logged_at)

    clone: dict[str, Any] = {
        "user_id": user_id,
        "date": date_str,
        "logged_at": final_logged_at,
        "meal_category": category,
        "image": dict(source.get("image") or {"url": "", "public_id": "", "width": None, "height": None}),
        "is_favorite": bool(source.get("is_favorite", False)),
        "label": source.get("label", "Meal"),
        "cuisine": source.get("cuisine", ""),
        "confidence": int(source.get("confidence", 0)),
        "description": source.get("description", ""),
        "alternatives": list(source.get("alternatives") or []),
        "tags": list(source.get("tags") or []),
        "hint": source.get("hint", ""),
        "portion_factor": float(source.get("portion_factor", 1.0)),
        "base_portion_estimation": dict(source.get("base_portion_estimation") or source.get("portion_estimation") or {}),
        "base_nutrition": dict(source.get("base_nutrition") or source.get("nutrition") or {}),
        "base_items": list(source.get("base_items") or source.get("items") or []),
        "portion_estimation": dict(source.get("portion_estimation") or {}),
        "nutrition": dict(source.get("nutrition") or {}),
        "items": list(source.get("items") or []),
        "health_score": source.get("health_score"),
        "health_notes": source.get("health_notes", ""),
        "palette": list(source.get("palette") or []),
        "relogged_from_id": str(source["_id"]),
        "created_at": now,
        "updated_at": now,
    }
    inserted = food_cards_collection().insert_one(clone)
    clone["_id"] = inserted.inserted_id
    sync_daily_log(user_id, date_str, int(user.get("daily_calorie_goal") or 2000))
    return serialize_food_card(clone)


def delete_meal_card(user: dict, meal_id: str) -> dict:
    user_id = str(user["_id"])
    doc = get_owned_meal(user_id, meal_id)

    public_id = (doc.get("image") or {}).get("public_id", "")
    food_cards_collection().delete_one({"_id": doc["_id"]})
    _delete_image_if_unreferenced(public_id)

    sync_daily_log(user_id, doc["date"], int(user.get("daily_calorie_goal") or 2000))
    return {"deleted": True, "id": meal_id, "date": doc["date"]}


def get_history_days(user: dict) -> list[dict]:
    user_id = str(user["_id"])
    goal = int(user.get("daily_calorie_goal") or 2000)
    water_goal = int(user.get("daily_water_goal_ml") or 2500)

    pipeline = [
        {"$match": {"user_id": user_id}},
        {"$sort": {"logged_at": -1}},
        {
            "$group": {
                "_id": "$date",
                "calories": {"$sum": "$nutrition.calories"},
                "carbs": {"$sum": "$nutrition.carbs"},
                "protein": {"$sum": "$nutrition.protein"},
                "fat": {"$sum": "$nutrition.fat"},
                "fiber": {"$sum": "$nutrition.fiber"},
                "weight_grams": {"$sum": "$portion_estimation.estimated_weight_grams"},
                "meal_count": {"$sum": 1},
                "preview_images": {"$push": "$image.url"},
                "meal_labels": {"$push": "$label"},
            }
        },
        {"$sort": {"_id": -1}},
    ]
    rows = {row["_id"]: row for row in food_cards_collection().aggregate(pipeline)}
    daily_docs = {
        d["date"]: d
        for d in daily_logs_collection().find({"user_id": user_id})
        if d.get("date")
    }
    all_dates = sorted(set(rows.keys()) | {d for d, doc in daily_docs.items() if int(doc.get("water_ml") or 0) > 0}, reverse=True)

    days = []
    for d in all_dates:
        row = rows.get(d)
        water_ml = int((daily_docs.get(d) or {}).get("water_ml") or 0)
        if row:
            images = [u for u in (row.get("preview_images") or []) if u][:4]
            labels = [l for l in (row.get("meal_labels") or []) if l]
            totals = {
                "calories": round(float(row.get("calories") or 0)),
                "carbs": _r1(float(row.get("carbs") or 0)),
                "protein": _r1(float(row.get("protein") or 0)),
                "fat": _r1(float(row.get("fat") or 0)),
                "fiber": _r1(float(row.get("fiber") or 0)),
                "weight_grams": round(float(row.get("weight_grams") or 0)),
                "meal_count": int(row.get("meal_count") or 0),
            }
        else:
            images = []
            labels = []
            totals = {
                "calories": 0,
                "carbs": 0.0,
                "protein": 0.0,
                "fat": 0.0,
                "fiber": 0.0,
                "weight_grams": 0,
                "meal_count": 0,
            }
        days.append(
            {
                "date": d,
                "daily_calorie_goal": goal,
                "daily_water_goal_ml": water_goal,
                "water_ml": water_ml,
                "totals": totals,
                "preview_images": images,
                "meal_labels": labels,
            }
        )
    return days


def delete_history_day(user: dict, date_str: str) -> dict:
    user_id = str(user["_id"])
    valid_date = validate_date_str(date_str)
    docs = list(food_cards_collection().find({"user_id": user_id, "date": valid_date}))
    public_ids = [
        (doc.get("image") or {}).get("public_id", "")
        for doc in docs
        if (doc.get("image") or {}).get("public_id", "")
    ]
    result = food_cards_collection().delete_many({"user_id": user_id, "date": valid_date})
    for pid in set(public_ids):
        _delete_image_if_unreferenced(pid)
    daily_logs_collection().delete_one({"user_id": user_id, "date": valid_date})
    return {"deleted_count": result.deleted_count, "date": valid_date}


def get_analytics_summary(user: dict, days_window: int, today_str: str | None) -> dict:
    user_id = str(user["_id"])
    goal = int(user.get("daily_calorie_goal") or 2000)
    anchor_str = validate_date_str(today_str)
    anchor_date = date.fromisoformat(anchor_str)
    start_date = anchor_date - timedelta(days=days_window - 1)
    start_str = start_date.isoformat()

    cards = list(
        food_cards_collection().find({"user_id": user_id})
    )

    by_date: dict[str, dict[str, float]] = {}
    top_map: dict[str, dict[str, float]] = {}
    for c in cards:
        d = c.get("date", "")
        if not d:
            continue
        n = c.get("nutrition") or {}
        bucket = by_date.setdefault(
            d,
            {"calories": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0, "fiber": 0.0, "meal_count": 0},
        )
        cal = float(n.get("calories", 0))
        bucket["calories"] += cal
        bucket["protein"] += float(n.get("protein", 0))
        bucket["carbs"] += float(n.get("carbs", 0))
        bucket["fat"] += float(n.get("fat", 0))
        bucket["fiber"] += float(n.get("fiber", 0))
        bucket["meal_count"] += 1

        if start_str <= d <= anchor_str:
            lbl = (c.get("label") or "Meal").strip()
            entry = top_map.setdefault(lbl, {"count": 0, "total_cal": 0.0})
            entry["count"] += 1
            entry["total_cal"] += cal

    series = []
    sum_cal = sum_p = sum_c = sum_f = sum_fib = 0.0
    active_days = 0

    for offset in range(days_window):
        cur = (start_date + timedelta(days=offset)).isoformat()
        b = by_date.get(cur)
        if b and b["meal_count"] > 0:
            cals = round(b["calories"])
            prot = _r1(b["protein"])
            carbs = _r1(b["carbs"])
            fat = _r1(b["fat"])
            fib = _r1(b["fiber"])
            count = int(b["meal_count"])
            met = 0 < cals <= goal
            active_days += 1
            sum_cal += cals
            sum_p += prot
            sum_c += carbs
            sum_f += fat
            sum_fib += fib
        else:
            cals = 0
            prot = carbs = fat = fib = 0.0
            count = 0
            met = False

        series.append(
            {
                "date": cur,
                "calories": cals,
                "protein": prot,
                "carbs": carbs,
                "fat": fat,
                "fiber": fib,
                "meal_count": count,
                "met_goal": met,
            }
        )

    def _compute_streak(predicate) -> int:
        streak = 0
        cursor = anchor_date
        if not predicate(by_date.get(cursor.isoformat())):
            cursor = anchor_date - timedelta(days=1)
        while predicate(by_date.get(cursor.isoformat())):
            streak += 1
            cursor -= timedelta(days=1)
        return streak

    logging_streak = _compute_streak(lambda b: bool(b and b["meal_count"] > 0))
    goal_streak = _compute_streak(lambda b: bool(b and b["meal_count"] > 0 and b["calories"] <= goal))

    div = active_days or 1
    averages = {
        "calories": round(sum_cal / div) if active_days else 0,
        "protein": _r1(sum_p / div) if active_days else 0.0,
        "carbs": _r1(sum_c / div) if active_days else 0.0,
        "fat": _r1(sum_f / div) if active_days else 0.0,
        "fiber": _r1(sum_fib / div) if active_days else 0.0,
    }

    top_foods = [
        {
            "label": lbl,
            "count": int(info["count"]),
            "avg_calories": round(info["total_cal"] / info["count"]),
        }
        for lbl, info in sorted(top_map.items(), key=lambda item: (-item[1]["count"], item[0]))[:4]
    ]

    return {
        "days_window": days_window,
        "daily_calorie_goal": goal,
        "active_days": active_days,
        "logging_streak": logging_streak,
        "goal_streak": goal_streak,
        "averages": averages,
        "series": series,
        "top_foods": top_foods,
    }


def _user_body_context(user: dict) -> dict:
    ctx = {}
    for key in ("age", "weight_kg", "height_cm", "gender", "activity_level"):
        val = user.get(key)
        if val is not None:
            ctx[key] = val
    return ctx


def get_coach_summary(user: dict, target_date: str | None, days: int) -> dict:
    user_id = str(user["_id"])
    goal = int(user.get("daily_calorie_goal") or 2000)
    macro_goals = _macro_goals_from_user(user)
    body_profile = _user_body_context(user)
    anchor_str = validate_date_str(target_date)

    if days <= 1:
        docs = list(
            food_cards_collection()
            .find({"user_id": user_id, "date": anchor_str})
            .sort("logged_at", DESCENDING)
        )
        if not docs:
            raise CalorIQError("Log at least one meal for this day to get an AI Coach summary.", 400)
        totals = compute_totals_from_meals(docs)
        meals_brief = [
            {
                "label": d.get("label"),
                "category": d.get("meal_category"),
                "weight_g": (d.get("portion_estimation") or {}).get("estimated_weight_grams", 0),
                "nutrition": d.get("nutrition") or {},
            }
            for d in docs
        ]
        context = {
            "period": f"Single day ({anchor_str})",
            "daily_calorie_goal": goal,
            "macro_goals": macro_goals,
            **({"user_profile": body_profile} if body_profile else {}),
            "totals": totals,
            "meals": meals_brief,
        }
        return generate_coach_summary(context)

    anchor_date = date.fromisoformat(anchor_str)
    start_str = (anchor_date - timedelta(days=days - 1)).isoformat()
    docs = [
        d
        for d in food_cards_collection().find({"user_id": user_id})
        if start_str <= d.get("date", "") <= anchor_str
    ]
    if not docs:
        raise CalorIQError("Log at least one meal in this period to get an AI Coach summary.", 400)

    analytics = get_analytics_summary(user, days, anchor_str)
    context = {
        "period": f"Last {days} days ({start_str} to {anchor_str})",
        "daily_calorie_goal": goal,
        "macro_goals": macro_goals,
        **({"user_profile": body_profile} if body_profile else {}),
        "active_days": analytics["active_days"],
        "averages": analytics["averages"],
        "logging_streak": analytics["logging_streak"],
        "top_foods": analytics["top_foods"],
    }
    return generate_coach_summary(context)
