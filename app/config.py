import os
from pathlib import Path
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)


def _clean(name: str, default: str = "") -> str:
    val = (os.getenv(name) or default).strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1].strip()
    return val


def _is_configured(val: str) -> bool:
    return bool(val) and not val.startswith("your_")


GEMINI_API_KEY = _clean("GEMINI_API_KEY")
GEMINI_MODEL = _clean("GEMINI_MODEL", "gemini-3.8-flash") or "gemini-3.8-flash"

MONGODB_URI = _clean("MONGODB_URI")
MONGODB_DB_NAME = _clean("MONGODB_DB_NAME", "caloriq") or "caloriq"

JWT_SECRET_KEY = _clean("JWT_SECRET_KEY", "caloriq_dev_jwt_secret_change_in_production")
JWT_ALGORITHM = _clean("JWT_ALGORITHM", "HS256") or "HS256"
JWT_ACCESS_TOKEN_EXPIRE_MINUTES = int(_clean("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "10080") or "10080")

CLOUDINARY_CLOUD_NAME = _clean("CLOUDINARY_CLOUD_NAME")
CLOUDINARY_API_KEY = _clean("CLOUDINARY_API_KEY")
CLOUDINARY_API_SECRET = _clean("CLOUDINARY_API_SECRET")


def gemini_configured() -> bool:
    return _is_configured(_clean("GEMINI_API_KEY"))


def mongodb_configured() -> bool:
    uri = _clean("MONGODB_URI")
    return _is_configured(uri) and (uri.startswith("mongodb://") or uri.startswith("mongodb+srv://"))


def cloudinary_configured() -> bool:
    return (
        _is_configured(_clean("CLOUDINARY_CLOUD_NAME"))
        and _is_configured(_clean("CLOUDINARY_API_KEY"))
        and _is_configured(_clean("CLOUDINARY_API_SECRET"))
    )
