# Census Income FastAPI

This Udacity project trains a classifier to predict whether annual income is `<=50K` or `>50K` from 14 census attributes. It serves the trained model with FastAPI and runs tests and lint in GitHub Actions.

[Live API](https://census-income-fastapi.vercel.app/) · [Live Swagger docs](https://census-income-fastapi.vercel.app/docs)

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

[GitHub Actions](.github/workflows/ci.yml) runs `pytest` and `flake8` on pushes and pull requests targeting `main`. Branch protection requires the check named `pytest and flake8`. The Vercel deployment job runs only after that check succeeds for the current protected `main` commit. [Vercel configuration](vercel.json) bundles the fitted model, selects the FastAPI framework, and disables Vercel's direct Git-triggered deployments so GitHub Actions controls production releases.

### One-time Vercel setup

1. Create or select a Vercel **Hobby** project. To create an empty project from this checkout, sign in with the [Vercel CLI](https://vercel.com/docs/cli), then run `vercel link`. Select your Hobby team and create `census-income-fastapi` when prompted.
2. Set the GitHub Actions repository variables `VERCEL_ORG_ID` and `VERCEL_PROJECT_ID` to `orgId` and `projectId` from the local `.vercel/project.json`.
3. Create a Vercel access token for this project or its Hobby team and store it as the `VERCEL_TOKEN` GitHub Actions secret.
4. In GitHub Actions, run **CI** on `main`. Future updates to protected `main` deploy automatically after both checks pass.

Run the live POST script with the public production URL shown in the Vercel project.

```sh
python live_api.py https://census-income-fastapi.vercel.app
```

## Submission evidence

- [Swagger request example](screenshots/example.png)
- [Successful GitHub Actions runs](https://github.com/AbdelrhmanMotaw3/census-income-fastapi/actions/workflows/ci.yml)
- [Live browser GET](screenshots/live_get.png)
- [Live prediction script output](screenshots/live_post.png)
- [Continuous deployment screenshot](screenshots/continuous_deployment.png) and [successful Vercel deployment run](https://github.com/AbdelrhmanMotaw3/census-income-fastapi/actions/runs/47181861494)
