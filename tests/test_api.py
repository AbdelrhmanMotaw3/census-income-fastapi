import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def census_record():
    return {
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
    }


def test_welcome(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Census Income API"}


def test_predict_at_most_50k(client, census_record):
    response = client.post("/model", json=census_record)
    assert response.status_code == 200
    assert response.json() == {"prediction": "<=50K"}


def test_predict_above_50k(client, census_record):
    higher_income_record = {
        **census_record,
        "age": 52,
        "workclass": "Private",
        "education": "Doctorate",
        "education-num": 16,
        "marital-status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "capital-gain": 15024,
        "hours-per-week": 50,
    }
    response = client.post("/model", json=higher_income_record)
    assert response.status_code == 200
    assert response.json() == {"prediction": ">50K"}


def test_openapi_example_has_all_census_fields(census_record):
    schema = app.openapi()["components"]["schemas"]["CensusRecord"]
    assert set(schema["examples"][0]) == set(schema["required"]) == set(census_record)
