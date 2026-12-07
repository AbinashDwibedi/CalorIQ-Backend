import logging
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import PyMongoError

from app.config import MONGODB_DB_NAME, MONGODB_URI, mongodb_configured
from app.ai_service import CalorIQError

logger = logging.getLogger("caloriq.db")

_client: MongoClient | None = None


def get_mongo_client() -> MongoClient:
    global _client
    if not mongodb_configured():
        raise CalorIQError(
            "MongoDB is not configured. Add MONGODB_URI to backend/.env and restart the server.",
            503,
        )
    if _client is None:
        _client = MongoClient(
            MONGODB_URI,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
        )
    return _client


def get_db():
    return get_mongo_client()[MONGODB_DB_NAME]


def users_collection():
    return get_db()["users"]


def food_cards_collection():
    return get_db()["food_cards"]


def daily_logs_collection():
    return get_db()["daily_logs"]


def ensure_indexes() -> None:
    if not mongodb_configured():
        logger.warning("MONGODB_URI is not set; skipping MongoDB index initialization.")
        return
    try:
        db = get_db()
        db["users"].create_index([("email", ASCENDING)], unique=True)
        db["food_cards"].create_index([("user_id", ASCENDING), ("date", DESCENDING), ("logged_at", DESCENDING)])
        db["daily_logs"].create_index([("user_id", ASCENDING), ("date", DESCENDING)], unique=True)
        logger.info("MongoDB indexes ensured on database '%s'.", MONGODB_DB_NAME)
    except PyMongoError as exc:
        logger.warning("Failed to initialize MongoDB indexes: %s", exc)
