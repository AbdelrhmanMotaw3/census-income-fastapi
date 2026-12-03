import argparse

import truststore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Request a prediction from the live API."
    )
    parser.add_argument("base_url", help="Base URL of the deployed API")
    args = parser.parse_args()

    truststore.inject_into_ssl()
    import requests

    payload = {
        "age": 52,
        "workclass": "Private",
        "fnlgt": 77516,
        "education": "Doctorate",
        "education-num": 16,
        "marital-status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital-gain": 15024,
        "capital-loss": 0,
        "hours-per-week": 50,
        "native-country": "United-States",
    }
    url = f"{args.base_url.rstrip('/')}/model"
    print(f"POST {url}")
    try:
        response = requests.post(url, json=payload, timeout=90)
        print(f"HTTP status code: {response.status_code}")
        response.raise_for_status()
        print(f"Prediction: {response.json()['prediction']}")
    except (requests.RequestException, KeyError, ValueError) as exc:
        parser.exit(1, f"Request failed: {exc}\n")


if __name__ == "__main__":
    main()
