# Census Income FastAPI

This Udacity project trains a classifier to predict whether annual income is `<=50K` or `>50K` from 14 census attributes. It serves the trained model with FastAPI and runs tests and lint in GitHub Actions.

[GitHub repository](https://github.com/AbdelrhmanMotaw3/census-income-fastapi) · [CI runs](https://github.com/AbdelrhmanMotaw3/census-income-fastapi/actions/workflows/ci.yml)

## Run locally

Use Python 3.13.3. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` on Windows.

```sh
python -m pip install -r requirements.txt
python -m pip install -e .
python -m uvicorn main:app
```

`GET /` returns a welcome message. `POST /model` returns a JSON object such as `{"prediction": ">50K"}`. The request uses the original field names from `data/census.csv`, including `education-num` and `hours-per-week`. The [local Swagger docs](http://127.0.0.1:8000/docs) show a complete request example. The API loads [the committed classifier and fitted preprocessors](model/census_model.joblib) on startup.

## Train and verify

```sh
python -m starter.train_model
python -m pytest
python -m flake8
python sanitycheck.py
```

Retraining is optional for inference. The training command regenerates the model bundle and [the education slice report](slice_output.txt). The [model card](model_card.md) describes the holdout results and intended use. Enter `tests/test_api.py` at the sanity-check prompt.

## Continuous integration and deployment

[GitHub Actions](.github/workflows/ci.yml) runs `pytest` and `flake8` on pushes and pull requests targeting `main`. The required check for branch protection is named `pytest and flake8`.

[The Render Blueprint](render.yaml) defines a free Python web service linked to `main`, with auto-deploy set to **After CI Checks Pass**. Connect the GitHub repository as a Render Blueprint after the first successful run on protected `main`. Render's GitHub integration handles repository access and deployment.

Run the live POST script with the service's deployed URL.

```sh
python live_api.py https://your-service.onrender.com
```

## Submission evidence

- [Swagger request example](screenshots/example.png)
- [Successful GitHub Actions runs](https://github.com/AbdelrhmanMotaw3/census-income-fastapi/actions/workflows/ci.yml)
- The deployment screenshot and live GET and POST screenshots are captured after the Render service is online.
