"""Request and response models. Invalid input is rejected with status 422."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["Poor", "Average", "Good"]


class StudentInput(BaseModel):
    # strict: "12" or 12.5 is not accepted where a whole number is expected.
    # forbid: unknown fields (including G3) are rejected.
    model_config = ConfigDict(
        strict=True, extra="forbid",
        json_schema_extra={"example": {
            "G1": 12, "G2": 13, "failures": 0, "absences": 4, "studytime": 2,
            "Medu": 3, "Fedu": 2, "internet": "yes", "age": 17,
            "subject": "Math"}})

    G1: int = Field(ge=0, le=20, description="First period grade")
    G2: int = Field(ge=0, le=20, description="Second period grade")
    failures: int = Field(ge=0, le=4, description="Past class failures")
    absences: int = Field(ge=0, le=93, description="School absences")
    studytime: int = Field(ge=1, le=4, description="Weekly study time level")
    Medu: int = Field(ge=0, le=4, description="Mother's education level")
    Fedu: int = Field(ge=0, le=4, description="Father's education level")
    internet: Literal["yes", "no"]
    age: int = Field(ge=15, le=22)
    subject: Literal["Math", "Portuguese"]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[StudentInput] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    prediction_id: int
    predicted_category: Category
    probabilities: dict[str, float]
    model_name: str
    model_version: str


class BatchResponse(BaseModel):
    count: int
    predictions: list[Prediction]


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: Literal["ok", "degraded"]
    model_loaded: bool


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    model_version: str
    training_date: str
    n_input_features: int
    input_features: list[str]
    categories: list[str]
