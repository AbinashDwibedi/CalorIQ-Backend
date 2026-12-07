from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging

from bson import ObjectId
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from pymongo.errors import DuplicateKeyError, PyMongoError

from app import ai_service
from app.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    serialize_user,
    verify_password,
)
from app.barcode_service import lookup_barcode
from app.cloudinary_service import delete_food_image, upload_food_image, upload_profile_avatar
from app.config import cloudinary_configured, mongodb_configured
from app.database import ensure_indexes, users_collection
from app.meals_service import (
    create_food_card,
    delete_history_day,
    delete_meal_card,
    get_analytics_summary,
    get_coach_summary,
    get_day_detail,
    get_favorite_meals,
    get_history_days,
    get_owned_meal,
    relog_meal_card,
    serialize_food_card,
    update_daily_water,
    update_meal_card,
    validate_date_str,
)
from app.ai_service import (
    CalorIQError,
    analyze_food_image,
    analyze_food_text,
    api_key_configured,
    prepare_image,
)
from app.schemas import (
    AnalyticsResponse,
    CoachSummaryRequest,
    CoachSummaryResponse,
    DayDetailOut,
    FoodCardOut,
    HistoryResponse,
    LoginRequest,
    MealRelogRequest,
    MealSavePayload,
    MealUpdatePayload,
    RegisterRequest,
    TextAnalyzeRequest,
    TokenResponse,
    UserOut,
    UserProfileUpdate,
    WaterStatusResponse,
    WaterUpdateRequest,
)

logging.basicConfig(level=logging.INFO)

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"}
MAX_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await run_in_threadpool(ensure_indexes)
    yield


app = FastAPI(title="CalorIQ API", version="2.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://my-caloriq.web.app/"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_upload(file: UploadFile, image_bytes: bytes) -> None:
    if (file.content_type or "").lower() not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a JPG, PNG, WEBP or GIF image.",
        )
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(image_bytes) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large. Maximum size is 10 MB.")


@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "CalorIQ API",
        "message": "Backend is running.",
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": ai_service._active_model or ai_service.MODEL_NAME,
        "api_key_configured": api_key_configured(),
        "mongodb_configured": mongodb_configured(),
        "cloudinary_configured": cloudinary_configured(),
    }


def _register_user(body: RegisterRequest) -> dict:
    users = users_collection()
    email = body.email.lower().strip()
    if users.find_one({"email": email}):
        raise CalorIQError("An account with this email already exists.", 409)

    now = datetime.now(timezone.utc)
    doc = {
        "name": body.name,
        "email": email,
        "password_hash": hash_password(body.password),
        "daily_calorie_goal": body.daily_calorie_goal,
        "daily_protein_goal": body.daily_protein_goal,
        "daily_carbs_goal": body.daily_carbs_goal,
        "daily_fat_goal": body.daily_fat_goal,
        "daily_fiber_goal": body.daily_fiber_goal,
        "daily_water_goal_ml": body.daily_water_goal_ml,
        "age": body.age,
        "weight_kg": body.weight_kg,
        "height_cm": body.height_cm,
        "gender": body.gender,
        "activity_level": body.activity_level,
        "created_at": now,
        "updated_at": now,
    }
    try:
        res = users.insert_one(doc)
    except DuplicateKeyError:
        raise CalorIQError("An account with this email already exists.", 409)

    doc["_id"] = res.inserted_id
    token = create_access_token(str(doc["_id"]), email)
    return {"access_token": token, "token_type": "bearer", "user": serialize_user(doc)}


def _login_user(body: LoginRequest) -> dict:
    users = users_collection()
    email = body.email.lower().strip()
    doc = users.find_one({"email": email})
    if not doc or not verify_password(body.password, doc.get("password_hash", "")):
        raise CalorIQError("Invalid email or password.", 401)

    token = create_access_token(str(doc["_id"]), email)
    return {"access_token": token, "token_type": "bearer", "user": serialize_user(doc)}


def _update_profile(user: dict, body: UserProfileUpdate) -> dict:
    updates: dict = {}
    if body.name is not None:
        cleaned = body.name.strip()
        if not cleaned:
            raise CalorIQError("Name cannot be empty.", 400)
        updates["name"] = cleaned
    for field in (
        "daily_calorie_goal",
        "daily_protein_goal",
        "daily_carbs_goal",
        "daily_fat_goal",
        "daily_fiber_goal",
        "daily_water_goal_ml",
    ):
        val = getattr(body, field)
        if val is not None:
            updates[field] = val

    for field in ("age", "weight_kg", "height_cm", "gender", "activity_level"):
        if field in body.model_fields_set:
            updates[field] = getattr(body, field)

    if updates:
        updates["updated_at"] = datetime.now(timezone.utc)
        users_collection().update_one({"_id": ObjectId(user["_id"])}, {"$set": updates})
        updated = users_collection().find_one({"_id": ObjectId(user["_id"])})
        return serialize_user(updated)
    return serialize_user(user)


@app.post("/api/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(body: RegisterRequest):
    try:
        return await run_in_threadpool(_register_user, body)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in /api/auth/register")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.post("/api/auth/login", response_model=TokenResponse)
async def login(body: LoginRequest):
    try:
        return await run_in_threadpool(_login_user, body)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in /api/auth/login")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.get("/api/auth/me", response_model=UserOut)
async def me(current_user: dict = Depends(get_current_user)):
    return serialize_user(current_user)


@app.patch("/api/auth/me", response_model=UserOut)
async def update_me(body: UserProfileUpdate, current_user: dict = Depends(get_current_user)):
    try:
        return await run_in_threadpool(_update_profile, current_user, body)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in PATCH /api/auth/me")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


def _set_avatar_sync(user: dict, image_bytes: bytes) -> dict:
    jpeg_bytes = prepare_image(image_bytes)
    new_avatar = upload_profile_avatar(jpeg_bytes, str(user["_id"]))
    old_public_id = (user.get("avatar") or {}).get("public_id", "")
    users_collection().update_one(
        {"_id": ObjectId(user["_id"])},
        {"$set": {"avatar": new_avatar, "updated_at": datetime.now(timezone.utc)}},
    )
    if old_public_id and old_public_id != new_avatar.get("public_id"):
        delete_food_image(old_public_id)
    updated = users_collection().find_one({"_id": ObjectId(user["_id"])})
    return serialize_user(updated)


def _clear_avatar_sync(user: dict) -> dict:
    old_public_id = (user.get("avatar") or {}).get("public_id", "")
    empty_avatar = {"url": "", "public_id": "", "width": None, "height": None}
    users_collection().update_one(
        {"_id": ObjectId(user["_id"])},
        {"$set": {"avatar": empty_avatar, "updated_at": datetime.now(timezone.utc)}},
    )
    if old_public_id:
        delete_food_image(old_public_id)
    updated = users_collection().find_one({"_id": ObjectId(user["_id"])})
    return serialize_user(updated)


@app.post("/api/auth/me/avatar", response_model=UserOut)
async def upload_avatar(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    image_bytes = await file.read()
    _validate_upload(file, image_bytes)
    try:
        return await run_in_threadpool(_set_avatar_sync, current_user, image_bytes)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in POST /api/auth/me/avatar")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.delete("/api/auth/me/avatar", response_model=UserOut)
async def delete_avatar(current_user: dict = Depends(get_current_user)):
    try:
        return await run_in_threadpool(_clear_avatar_sync, current_user)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in DELETE /api/auth/me/avatar")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    hint: str = Form(""),
    current_user: dict = Depends(get_current_user),
):
    image_bytes = await file.read()
    _validate_upload(file, image_bytes)

    try:
        return await run_in_threadpool(analyze_food_image, image_bytes, hint)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except Exception:
        logging.exception("Unhandled error in /api/analyze")
        raise HTTPException(status_code=500, detail="Something went wrong while analysing the image.")


@app.post("/api/analyze/text")
async def analyze_text(
    body: TextAnalyzeRequest,
    current_user: dict = Depends(get_current_user),
):
    try:
        return await run_in_threadpool(analyze_food_text, body.text, body.hint)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except Exception:
        logging.exception("Unhandled error in /api/analyze/text")
        raise HTTPException(status_code=500, detail="Something went wrong while analysing the meal text.")


@app.get("/api/barcode/{code}")
async def barcode_lookup(
    code: str,
    current_user: dict = Depends(get_current_user),
):
    try:
        return await run_in_threadpool(lookup_barcode, code)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except Exception:
        logging.exception("Unhandled error in /api/barcode/{code}")
        raise HTTPException(status_code=500, detail="Something went wrong while looking up the barcode.")


def _save_meal_sync(user: dict, image_bytes: bytes | None, payload: MealSavePayload) -> dict:
    if image_bytes:
        jpeg_bytes = prepare_image(image_bytes)
        date_str = validate_date_str(payload.date)
        image_meta = upload_food_image(jpeg_bytes, str(user["_id"]), date_str)
    elif payload.image_url:
        image_meta = {"url": payload.image_url, "public_id": "", "width": None, "height": None}
    else:
        image_meta = {"url": "", "public_id": "", "width": None, "height": None}
    return create_food_card(user, payload, image_meta)


@app.post("/api/meals", response_model=FoodCardOut, status_code=status.HTTP_201_CREATED)
async def create_meal(
    payload: str = Form(...),
    file: UploadFile | None = File(default=None),
    current_user: dict = Depends(get_current_user),
):
    image_bytes: bytes | None = None
    if file is not None:
        image_bytes = await file.read()
        _validate_upload(file, image_bytes)

    try:
        parsed_json = json.loads(payload)
        meal_payload = MealSavePayload(**parsed_json)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid meal payload: {exc}")

    try:
        return await run_in_threadpool(_save_meal_sync, current_user, image_bytes, meal_payload)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in POST /api/meals")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.get("/api/meals", response_model=DayDetailOut)
async def list_meals_for_date(
    date: str | None = Query(default=None, description="YYYY-MM-DD local date"),
    current_user: dict = Depends(get_current_user),
):
    try:
        return await run_in_threadpool(get_day_detail, current_user, date)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in GET /api/meals")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.get("/api/meals/favorites", response_model=list[FoodCardOut])
async def list_favorite_meals(current_user: dict = Depends(get_current_user)):
    try:
        return await run_in_threadpool(get_favorite_meals, current_user)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in GET /api/meals/favorites")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.get("/api/meals/{meal_id}", response_model=FoodCardOut)
async def get_meal(meal_id: str, current_user: dict = Depends(get_current_user)):
    try:
        doc = await run_in_threadpool(get_owned_meal, str(current_user["_id"]), meal_id)
        return serialize_food_card(doc)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in GET /api/meals/{meal_id}")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.patch("/api/meals/{meal_id}", response_model=FoodCardOut)
async def patch_meal(
    meal_id: str,
    body: MealUpdatePayload,
    current_user: dict = Depends(get_current_user),
):
    try:
        return await run_in_threadpool(update_meal_card, current_user, meal_id, body)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in PATCH /api/meals/{meal_id}")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.post("/api/meals/{meal_id}/relog", response_model=FoodCardOut, status_code=status.HTTP_201_CREATED)
async def relog_meal(
    meal_id: str,
    body: MealRelogRequest | None = None,
    current_user: dict = Depends(get_current_user),
):
    req = body or MealRelogRequest()
    try:
        return await run_in_threadpool(
            relog_meal_card, current_user, meal_id, req.date, req.logged_at, req.meal_category
        )
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in POST /api/meals/{meal_id}/relog")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.delete("/api/meals/{meal_id}")
async def remove_meal(meal_id: str, current_user: dict = Depends(get_current_user)):
    try:
        return await run_in_threadpool(delete_meal_card, current_user, meal_id)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in DELETE /api/meals/{meal_id}")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.patch("/api/water", response_model=WaterStatusResponse)
async def patch_water(
    body: WaterUpdateRequest,
    current_user: dict = Depends(get_current_user),
):
    try:
        return await run_in_threadpool(
            update_daily_water, current_user, body.date, body.delta_ml, body.water_ml
        )
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in PATCH /api/water")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.get("/api/history", response_model=HistoryResponse)
async def history_overview(current_user: dict = Depends(get_current_user)):
    try:
        days = await run_in_threadpool(get_history_days, current_user)
        return {"days": days}
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in GET /api/history")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.get("/api/history/{date}", response_model=DayDetailOut)
async def history_day(date: str, current_user: dict = Depends(get_current_user)):
    try:
        return await run_in_threadpool(get_day_detail, current_user, date)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in GET /api/history/{date}")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.delete("/api/history/{date}")
async def clear_history_day(date: str, current_user: dict = Depends(get_current_user)):
    try:
        return await run_in_threadpool(delete_history_day, current_user, date)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in DELETE /api/history/{date}")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.get("/api/analytics", response_model=AnalyticsResponse)
async def analytics_summary(
    days: int = Query(default=7, ge=7, le=30),
    today: str | None = Query(default=None),
    current_user: dict = Depends(get_current_user),
):
    try:
        return await run_in_threadpool(get_analytics_summary, current_user, days, today)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in GET /api/analytics")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")


@app.post("/api/coach/summary", response_model=CoachSummaryResponse)
async def coach_summary(
    body: CoachSummaryRequest,
    current_user: dict = Depends(get_current_user),
):
    try:
        return await run_in_threadpool(get_coach_summary, current_user, body.date, body.days)
    except CalorIQError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except PyMongoError:
        logging.exception("Database error in POST /api/coach/summary")
        raise HTTPException(status_code=503, detail="Database temporarily unavailable.")
