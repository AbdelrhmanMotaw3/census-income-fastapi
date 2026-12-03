from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.data import CAT_FEATURES, FEATURE_COLUMNS, process_data
from starter.ml.model import inference, load_artifacts


class CensusRecord(BaseModel):
    """Census fields used by the trained income classifier."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        str_min_length=1,
        json_schema_extra={
            "examples": [{
                "age": 39,
                "workclass": "State-gov",
                "fnlgt": 77516,
                "education": "Bachelors",
                "education-num": 13,
                "marital-status": "Never-married",
                "occupation": "Adm-clerical",
                "relationship": "Not-in-family",
                "race": "White",
                "sex": "Male",
                "capital-gain": 2174,
                "capital-loss": 0,
                "hours-per-week": 40,
                "native-country": "United-States",
            }]
        },
    )

    age: int = Field(gt=0)
    workclass: str
    fnlgt: int = Field(gt=0)
    education: str
    education_num: int = Field(alias="education-num", ge=1)
    marital_status: str = Field(alias="marital-status")
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(alias="capital-gain", ge=0)
    capital_loss: int = Field(alias="capital-loss", ge=0)
    hours_per_week: int = Field(alias="hours-per-week", gt=0)
    native_country: str = Field(alias="native-country")


class Prediction(BaseModel):
    prediction: Literal["<=50K", ">50K"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.artifacts = load_artifacts()
    yield


app = FastAPI(title="Census Income API", lifespan=lifespan)


@app.get("/", summary="Read the welcome message")
def welcome() -> dict[str, str]:
    return {"message": "Welcome to the Census Income API"}


@app.post("/model", summary="Predict income")
def predict(record: CensusRecord, request: Request) -> Prediction:
    artifacts = request.app.state.artifacts
    frame = pd.DataFrame([record.model_dump(by_alias=True)], columns=FEATURE_COLUMNS)
    features, _, _, _ = process_data(
        frame, categorical_features=CAT_FEATURES,
        training=False, encoder=artifacts.encoder,
    )
    prediction = inference(artifacts.model, features)
    salary = artifacts.label_binarizer.inverse_transform(prediction)[0]
    return Prediction(prediction=salary)
