"""Stage 4: train the router, save artifacts/model.joblib, log to MLflow."""
import json

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .common import ART, OUT, ROOT, prepare, seed_all
from .stage3 import center, fit_router, language_means


def build(x, y, lang, alpha):
    means = language_means(x, lang)
    z = center(x, lang, means, alpha)
    clf = fit_router(z, y)
    topics = clf.classes_
    centroids = np.stack([z[y == t].mean(0) for t in topics])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    return {"clf": clf, "means": means, "alpha": alpha, "centroids": centroids}


def scores(model, x, lang):
    """Returns probabilities, confidence, novelty (distance to nearest topic centroid)."""
    z = center(x, lang, model["means"], model["alpha"])
    p = model["clf"].predict_proba(z)
    return p, p.max(1), 1 - (z @ model["centroids"].T).max(1)


def main():
    import mlflow
    seed_all()
    df, x, enc = prepare()
    s3 = OUT / "stage3.json"
    alpha = json.loads(s3.read_text(encoding="utf-8"))["alpha_chosen_on_dev"] if s3.exists() else 0.0
    tr, te = (df.split == "train").values, (df.split == "test").values
    model = build(x[tr], df.topic[tr].values, df.lang[tr].values, alpha)
    p, conf, novelty = scores(model, x[te], df.lang[te].values)
    pred = model["clf"].classes_[p.argmax(1)]
    metrics = {"accuracy": accuracy_score(df.topic[te], pred),
               "macro_f1": f1_score(df.topic[te], pred, average="macro")}
    # reference for drift = held-out scores (train scores would be optimistic)
    model.update(encoder=enc, reference={"confidence": conf, "novelty": novelty}, version="1.0.0")
    ART.mkdir(exist_ok=True)
    joblib.dump(model, ART / "model.joblib")
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("voices-of-the-city")
    with mlflow.start_run():
        mlflow.log_params({"encoder": enc.name, "alpha": alpha, "C": 10, "seed": 0})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(ART / "model.joblib"))
    print(metrics)


if __name__ == "__main__":
    main()
