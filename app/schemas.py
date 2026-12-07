import re
from typing import List, Literal, Optional
from pydantic import BaseModel, EmailStr, Field, field_validator

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MealCategory = Literal["breakfast", "lunch", "dinner", "snack"]
GenderType = Literal["male", "female", "other"]
ActivityLevelType = Literal["sedentary", "light", "moderate", "active", "very_active"]


class MacroGoalsSchema(BaseModel):
    protein: int = Field(default=120, ge=10, le=500)
    carbs: int = Field(default=220, ge=10, le=1000)
    fat: int = Field(default=65, ge=10, le=300)
    fiber: int = Field(default=30, ge=5, le=150)


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)
    daily_calorie_goal: int = Field(default=2000, ge=500, le=10000)
    daily_protein_goal: int = Field(default=120, ge=10, le=500)
    daily_carbs_goal: int = Field(default=220, ge=10, le=1000)
    daily_fat_goal: int = Field(default=65, ge=10, le=300)
    daily_fiber_goal: int = Field(default=30, ge=5, le=150)
    daily_water_goal_ml: int = Field(default=2500, ge=500, le=10000)
    age: Optional[int] = Field(default=None, ge=10, le=120)
    weight_kg: Optional[float] = Field(default=None, ge=20, le=350)
    height_cm: Optional[float] = Field(default=None, ge=80, le=260)
    gender: Optional[GenderType] = None
    activity_level: Optional[ActivityLevelType] = None

    @field_validator("name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Name cannot be empty.")
        return cleaned


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserProfileUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    daily_calorie_goal: Optional[int] = Field(default=None, ge=500, le=10000)
    daily_protein_goal: Optional[int] = Field(default=None, ge=10, le=500)
    daily_carbs_goal: Optional[int] = Field(default=None, ge=10, le=1000)
    daily_fat_goal: Optional[int] = Field(default=None, ge=10, le=300)
    daily_fiber_goal: Optional[int] = Field(default=None, ge=5, le=150)
    daily_water_goal_ml: Optional[int] = Field(default=None, ge=500, le=10000)
    age: Optional[int] = Field(default=None, ge=10, le=120)
    weight_kg: Optional[float] = Field(default=None, ge=20, le=350)
    height_cm: Optional[float] = Field(default=None, ge=80, le=260)
    gender: Optional[GenderType] = None
    activity_level: Optional[ActivityLevelType] = None


class ImageMetaSchema(BaseModel):
    url: str = ""
    public_id: str = ""
    width: Optional[int] = None
    height: Optional[int] = None


class UserOut(BaseModel):
    id: str
    name: str
    email: EmailStr
    daily_calorie_goal: int
    daily_protein_goal: int = 120
    daily_carbs_goal: int = 220
    daily_fat_goal: int = 65
    daily_fiber_goal: int = 30
    daily_water_goal_ml: int = 2500
    age: Optional[int] = None
    weight_kg: Optional[float] = None
    height_cm: Optional[float] = None
    gender: Optional[GenderType] = None
    activity_level: Optional[ActivityLevelType] = None
    avatar: ImageMetaSchema = Field(default_factory=ImageMetaSchema)
    created_at: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class TextAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=500)
    hint: str = Field(default="", max_length=300)


class NutritionSchema(BaseModel):
    calories: float = 0
    carbs: float = 0
    protein: float = 0
    fat: float = 0
    fiber: float = 0


class PortionEstimationSchema(BaseModel):
    estimated_weight_grams: float = 0
    portion_size: str = "1 serving"
    visual_reasoning: str = ""


class FoodItemSchema(BaseModel):
    name: str
    grams: float = 0
    calories: float = 0


class MealSavePayload(BaseModel):
    date: Optional[str] = None
    logged_at: Optional[str] = None
    meal_category: Optional[MealCategory] = None
    image_url: str = ""
    hint: str = ""
    portion_factor: float = Field(default=1.0, ge=0.25, le=3.0)
    is_favorite: bool = False
    label: str = Field(..., min_length=1, max_length=200)
    cuisine: str = ""
    confidence: int = Field(default=0, ge=0, le=100)
    description: str = ""
    alternatives: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    items: List[FoodItemSchema] = Field(default_factory=list)
    portion_estimation: PortionEstimationSchema
    nutrition: NutritionSchema
    health_score: Optional[int] = Field(default=None, ge=1, le=10)
    health_notes: str = ""
    palette: List[str] = Field(default_factory=list)

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not DATE_RE.match(v):
            raise ValueError("date must be formatted as YYYY-MM-DD.")
        return v


class MealUpdatePayload(BaseModel):
    portion_factor: Optional[float] = Field(default=None, ge=0.25, le=3.0)
    label: Optional[str] = Field(default=None, min_length=1, max_length=200)
    meal_category: Optional[MealCategory] = None
    is_favorite: Optional[bool] = None
    items: Optional[List[FoodItemSchema]] = None
    nutrition: Optional[NutritionSchema] = None
    portion_estimation: Optional[PortionEstimationSchema] = None


class MealRelogRequest(BaseModel):
    date: Optional[str] = None
    logged_at: Optional[str] = None
    meal_category: Optional[MealCategory] = None

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not DATE_RE.match(v):
            raise ValueError("date must be formatted as YYYY-MM-DD.")
        return v


class FoodCardOut(BaseModel):
    id: str
    user_id: str
    date: str
    logged_at: str
    meal_category: MealCategory = "snack"
    image: ImageMetaSchema
    is_favorite: bool = False
    label: str
    cuisine: str = ""
    confidence: int = 0
    description: str = ""
    alternatives: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    hint: str = ""
    portion_factor: float = 1.0
    base_portion_estimation: PortionEstimationSchema
    base_nutrition: NutritionSchema
    base_items: List[FoodItemSchema] = Field(default_factory=list)
    portion_estimation: PortionEstimationSchema
    nutrition: NutritionSchema
    items: List[FoodItemSchema] = Field(default_factory=list)
    health_score: Optional[int] = None
    health_notes: str = ""
    palette: List[str] = Field(default_factory=list)


class DailyTotalsSchema(BaseModel):
    calories: float = 0
    carbs: float = 0
    protein: float = 0
    fat: float = 0
    fiber: float = 0
    weight_grams: float = 0
    meal_count: int = 0


class DayDetailOut(BaseModel):
    date: str
    daily_calorie_goal: int
    daily_water_goal_ml: int = 2500
    water_ml: int = 0
    macro_goals: MacroGoalsSchema = Field(default_factory=MacroGoalsSchema)
    totals: DailyTotalsSchema
    meals: List[FoodCardOut]


class DaySummaryOut(BaseModel):
    date: str
    daily_calorie_goal: int
    daily_water_goal_ml: int = 2500
    water_ml: int = 0
    totals: DailyTotalsSchema
    preview_images: List[str] = Field(default_factory=list)
    meal_labels: List[str] = Field(default_factory=list)


class WaterUpdateRequest(BaseModel):
    date: Optional[str] = None
    delta_ml: Optional[int] = Field(default=None, ge=-5000, le=5000)
    water_ml: Optional[int] = Field(default=None, ge=0, le=20000)

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not DATE_RE.match(v):
            raise ValueError("date must be formatted as YYYY-MM-DD.")
        return v


class WaterStatusResponse(BaseModel):
    date: str
    water_ml: int
    daily_water_goal_ml: int


class HistoryResponse(BaseModel):
    days: List[DaySummaryOut]


class AnalyticsDayPoint(BaseModel):
    date: str
    calories: float = 0
    protein: float = 0
    carbs: float = 0
    fat: float = 0
    fiber: float = 0
    meal_count: int = 0
    met_goal: bool = False


class AnalyticsAverages(BaseModel):
    calories: float = 0
    protein: float = 0
    carbs: float = 0
    fat: float = 0
    fiber: float = 0


class TopFoodItem(BaseModel):
    label: str
    count: int
    avg_calories: float = 0


class AnalyticsResponse(BaseModel):
    days_window: int
    daily_calorie_goal: int
    active_days: int
    logging_streak: int
    goal_streak: int
    averages: AnalyticsAverages
    series: List[AnalyticsDayPoint]
    top_foods: List[TopFoodItem]


class CoachSummaryRequest(BaseModel):
    date: Optional[str] = None
    days: int = Field(default=1, ge=1, le=30)

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not DATE_RE.match(v):
            raise ValueError("date must be formatted as YYYY-MM-DD.")
        return v


class CoachSummaryResponse(BaseModel):
    headline: str
    summary: str
    suggestions: List[str] = Field(default_factory=list)
    focus_macro: str = "balanced"
