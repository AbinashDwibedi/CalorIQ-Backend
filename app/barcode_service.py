import logging
import re
import requests

from app.ai_service import CalorIQError

logger = logging.getLogger("caloriq.barcode")

OPEN_FOOD_FACTS_URL = "https://world.openfoodfacts.org/api/v2/product/{code}.json"
BARCODE_RE = re.compile(r"^\d{6,18}$")


def _num(val, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = re.search(r"-?\d+(?:\.\d+)?", val.replace(",", ""))
        if m:
            return float(m.group())
    return default


def _r1(val: float) -> float:
    return round(float(val), 1)


def lookup_barcode(code: str) -> dict:
    clean = (code or "").strip()
    if not BARCODE_RE.match(clean):
        raise CalorIQError("Invalid barcode format. Scan or enter a 6-18 digit product barcode.", 400)

    try:
        resp = requests.get(
            OPEN_FOOD_FACTS_URL.format(code=clean),
            headers={"User-Agent": "CalorIQ/2.1 (nutrition-tracker)"},
            timeout=10,
        )
    except requests.RequestException as exc:
        logger.warning("Open Food Facts lookup failed for %s: %s", clean, exc)
        raise CalorIQError("Could not reach Open Food Facts right now. Please try again.", 502)

    if resp.status_code == 404:
        raise CalorIQError(f"No packaged product found for barcode {clean}.", 404)
    if not resp.ok:
        raise CalorIQError(f"Open Food Facts returned status {resp.status_code}.", 502)

    data = resp.json()
    if data.get("status") != 1 or not data.get("product"):
        raise CalorIQError(f"Product {clean} was not found in Open Food Facts.", 404)

    p = data["product"]
    nutr = p.get("nutriments") or {}

    name = (p.get("product_name") or p.get("product_name_en") or "Packaged Food").strip()
    brand = (p.get("brands") or "").split(",")[0].strip()
    label = f"{brand} {name}".strip() if brand and brand.lower() not in name.lower() else name

    serving_qty = _num(p.get("serving_quantity"), 0.0)
    serving_size_str = str(p.get("serving_size") or "").strip()
    if serving_qty <= 0 and serving_size_str:
        serving_qty = _num(serving_size_str, 0.0)
    if serving_qty <= 0:
        serving_qty = 100.0
    if not serving_size_str:
        serving_size_str = f"{round(serving_qty)} g serving"

    has_serving = nutr.get("energy-kcal_serving") is not None or nutr.get("energy_serving") is not None
    scale = 1.0 if has_serving else (serving_qty / 100.0)

    def _pick(key: str) -> float:
        if has_serving and nutr.get(f"{key}_serving") is not None:
            return _num(nutr.get(f"{key}_serving"))
        return _num(nutr.get(f"{key}_100g")) * scale

    cal = _pick("energy-kcal")
    if cal <= 0:
        kj = _pick("energy-kj") or _pick("energy")
        if kj > 0:
            cal = kj / 4.184

    carbs = _pick("carbohydrates")
    protein = _pick("proteins")
    fat = _pick("fat")
    fiber = _pick("fiber")

    if cal <= 0:
        cal = carbs * 4 + protein * 4 + fat * 9

    nutriscore = str(p.get("nutriscore_grade") or "").strip().lower()
    score_map = {"a": 9, "b": 8, "c": 6, "d": 4, "e": 2}
    health_score = score_map.get(nutriscore)

    tags = ["packaged", f"barcode:{clean}"]
    if nutriscore in {"a", "b", "c", "d", "e"}:
        tags.append(f"nutriscore-{nutriscore}")

    image_url = (
        p.get("image_front_url")
        or p.get("image_url")
        or p.get("image_front_small_url")
        or ""
    )

    return {
        "barcode": clean,
        "product_image_url": image_url,
        "label": label[:180],
        "cuisine": brand or "Packaged",
        "confidence": 98,
        "description": f"Packaged product scanned via barcode {clean} (Open Food Facts).",
        "alternatives": [],
        "tags": tags[:5],
        "items": [
            {
                "name": label[:120],
                "grams": round(serving_qty),
                "calories": round(cal),
            }
        ],
        "portion_estimation": {
            "estimated_weight_grams": round(serving_qty),
            "portion_size": serving_size_str,
            "visual_reasoning": f"Nutrition from Open Food Facts label for {serving_size_str}.",
        },
        "nutrition": {
            "calories": round(cal),
            "carbs": _r1(carbs),
            "protein": _r1(protein),
            "fat": _r1(fat),
            "fiber": _r1(fiber),
        },
        "health_score": health_score,
        "health_notes": (
            f"Nutri-Score {nutriscore.upper()} packaged item. Adjust portion multiplier if you ate more or less than {serving_size_str}."
            if nutriscore
            else f"Packaged item nutrition scaled for {serving_size_str}."
        ),
    }
