# Voices of the City (ML II, Project 3)

Multilingual topic discovery, generative models, fairness audit and a routing API.
Data: SIB-200 (Apache-2.0 repository, pinned revision), downloaded automatically. Languages: en, ru, kk, tr, de.

## Run (Python 3.12)
    python -m venv .venv
    .venv\Scripts\activate            # Windows;  macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python run.py                     # all stages; CPU, roughly 20-40 minutes
    pytest -q && ruff check .
    uvicorn api.app:app               # http://127.0.0.1:8000/docs
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Outputs: `results/` (JSON + figures), `report/report.pdf`, `MODEL_CARD.md`, `artifacts/model.joblib`.
Offline baseline without the neural encoder: set `ENCODER=tfidf` (PowerShell: `$env:ENCODER="tfidf"`).

## Docker (run `python run.py` first, the image copies the trained model)
    docker build -t voices:1.0.0 .
    docker run -p 8000:8000 voices:1.0.0
    curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text":"Ауруханада кезек өте ұзын","lang":"kk"}'

## Monitoring and rollback
`python -m src.drift` compares confidence and novelty with held-out reference scores. Alert: PSI > 0.2 and KS p < 0.01.

On alert: (1) inspect recent messages; input drift alone is not concept drift, so label a sample;
(2) if quality dropped, roll back; (3) retrain only on reviewed labels.

Rollback: every release is an immutable image tag that contains its model.

    docker stop voices-api && docker rm voices-api
    docker run -d --name voices-api -p 8000:8000 voices:<previous-tag>
    curl localhost:8000/health        # check model_version

Bump `version` in `src/train.py` and the image tag together. CI checks lint, tests (TF-IDF model) and the
image build. It does NOT check model quality, the neural encoder or drift.

## AI assistance
Claude (Anthropic) was used to draft code and text. Add what you changed and verified yourself.
