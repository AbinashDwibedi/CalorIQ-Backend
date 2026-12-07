import logging

import cloudinary
import cloudinary.uploader

from app.config import (
    CLOUDINARY_API_KEY,
    CLOUDINARY_API_SECRET,
    CLOUDINARY_CLOUD_NAME,
    cloudinary_configured,
)
from app.ai_service import CalorIQError

logger = logging.getLogger("caloriq.cloudinary")


def _configure() -> None:
    if not cloudinary_configured():
        raise CalorIQError(
            "Cloudinary is not configured. Add CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET to backend/.env.",
            503,
        )
    cloudinary.config(
        cloud_name=CLOUDINARY_CLOUD_NAME,
        api_key=CLOUDINARY_API_KEY,
        api_secret=CLOUDINARY_API_SECRET,
        secure=True,
    )


def upload_food_image(image_bytes: bytes, user_id: str, date_str: str) -> dict:
    _configure()
    folder = f"caloriq/{user_id}/{date_str}"
    try:
        res = cloudinary.uploader.upload(
            image_bytes,
            folder=folder,
            resource_type="image",
            format="jpg",
            transformation=[{"quality": "auto:good", "fetch_format": "auto"}],
        )
    except Exception as exc:
        logger.exception("Cloudinary upload failed")
        raise CalorIQError(f"Failed to store image in Cloudinary: {exc}", 502)

    return {
        "url": res.get("secure_url") or res.get("url") or "",
        "public_id": res.get("public_id") or "",
        "width": res.get("width"),
        "height": res.get("height"),
    }


def upload_profile_avatar(image_bytes: bytes, user_id: str) -> dict:
    _configure()
    folder = f"caloriq/{user_id}/profile"
    try:
        res = cloudinary.uploader.upload(
            image_bytes,
            folder=folder,
            resource_type="image",
            format="jpg",
            transformation=[
                {"width": 400, "height": 400, "crop": "fill", "gravity": "face"},
                {"quality": "auto:good", "fetch_format": "auto"},
            ],
        )
    except Exception as exc:
        logger.exception("Cloudinary avatar upload failed")
        raise CalorIQError(f"Failed to store profile photo in Cloudinary: {exc}", 502)

    return {
        "url": res.get("secure_url") or res.get("url") or "",
        "public_id": res.get("public_id") or "",
        "width": res.get("width"),
        "height": res.get("height"),
    }


def delete_food_image(public_id: str) -> None:
    if not public_id or not cloudinary_configured():
        return
    try:
        _configure()
        cloudinary.uploader.destroy(public_id, resource_type="image")
    except Exception as exc:
        logger.warning("Failed to delete Cloudinary image '%s': %s", public_id, exc)
