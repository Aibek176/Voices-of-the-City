"""Stage 3: fairness of topic routing across languages, mitigation, Model Card."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .common import FIG, ROOT, prepare, save_json, seed_all

URGENT = "health"  # the queue where a missed message hurts most


def center(x, lang, means, alpha):
    """Mitigation: move each language's centroid towards the global one."""
    z = x - alpha * np.stack([means.get(g, np.zeros(x.shape[1])) for g in lang])
    return z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-9, None)


def language_means(x, lang):
    g = x.mean(0)
    return {name: x[lang == name].mean(0) - g for name in np.unique(lang)}


def fit_router(x, y):
    return LogisticRegression(max_iter=2000, C=10).fit(x, y)


def metrics(d):
    acc = d.groupby("lang").ok.mean()
    urgent = d[d.topic == URGENT].groupby("lang").ok.mean()
    rate = (d.pred == URGENT).groupby(d.lang).mean()
    return {"accuracy_gap": acc.max() - acc.min(), "equal_opportunity_gap": urgent.max() - urgent.min(),
            "demographic_parity_gap": rate.max() - rate.min()}


def bootstrap(d, fn, n=1000):
    """Resample sentence ids, not rows: translations of one sentence are not independent."""
    rng = np.random.default_rng(0)
    groups = [g.index.values for _, g in d.groupby("index_id")]
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(fn(d.loc[idx]))
    t = pd.DataFrame(vals)
    point = fn(d)
    return {k: {"value": point[k], "lo": t[k].quantile(0.025), "hi": t[k].quantile(0.975)}
            for k in point}


def main():
    seed_all()
    FIG.mkdir(parents=True, exist_ok=True)
    df, x, _ = prepare()
    lang = df.lang.values
    tr, dv, te = [(df.split == s).values for s in ("train", "dev", "test")]
    means = language_means(x[tr], lang[tr])

    def run(alpha, mask):
        z = center(x, lang, means, alpha)
        clf = fit_router(z[tr], df.topic[tr])
        d = df[mask].reset_index(drop=True)
        d["pred"] = clf.predict(z[mask])
        d["ok"] = d.pred == d.topic
        return d

    base = run(0.0, te)
    per_lang = bootstrap(base, lambda d: d.groupby("lang").ok.mean().to_dict())
    fairness = bootstrap(base, metrics)

    cut = df[tr].text.str.len().groupby(df[tr].lang).median()  # per-language: lengths differ
    base["length"] = np.where(base.text.str.len() <= base.lang.map(cut), "short", "long")
    inter = base.groupby(["lang", "length"]).ok.agg(["mean", "size"]).reset_index().to_dict("records")

    script = np.where(df.lang.isin(["ru", "kk"]), "cyrillic", "latin")
    lang_clf = fit_router(x[tr], lang[tr])
    script_clf = fit_router(x[tr], script[tr])
    proxy = {"language_from_embedding_acc": float((lang_clf.predict(x[te]) == lang[te]).mean()),
             "script_from_embedding_acc": float((script_clf.predict(x[te]) == script[te]).mean()),
             "chance_language": 1 / df.lang.nunique()}

    curve = []
    for alpha in (0, 0.25, 0.5, 0.75, 1.0):
        for split, mask in (("dev", dv), ("test", te)):
            d = run(alpha, mask)
            curve.append({"alpha": alpha, "split": split, "accuracy": d.ok.mean(),
                          "macro_f1": f1_score(d.topic, d.pred, average="macro"), **metrics(d)})
    c = pd.DataFrame(curve)
    best = float(c[c.split == "dev"].sort_values(["accuracy_gap", "accuracy"],
                                                 ascending=[True, False]).alpha.iloc[0])
    t = c[c.split == "test"]
    plt.figure(figsize=(5, 3.5))
    plt.plot(t.accuracy_gap, t.accuracy, "o-")
    for r in t.itertuples():
        plt.annotate(f"a={r.alpha}", (r.accuracy_gap, r.accuracy), fontsize=7)
    plt.xlabel("accuracy gap between languages")
    plt.ylabel("overall accuracy")
    plt.tight_layout()
    plt.savefig(FIG / "tradeoff.png", dpi=150)
    plt.close()

    save_json("stage3", {"per_language_accuracy": per_lang, "fairness": fairness,
                         "intersectional": inter, "proxy": proxy, "tradeoff": curve,
                         "alpha_chosen_on_dev": best,
                         "mitigated_fairness": bootstrap(run(best, te), metrics)})
    model_card(per_lang, fairness, base.ok.mean(), best)


def model_card(per_lang, fairness, acc, alpha):
    def ci(v):
        return f"{v['value']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"

    rows = "\n".join(f"| {k} | {ci(v)} |" for k, v in per_lang.items())
    gaps = "\n".join(f"| {k} | {ci(v)} |" for k, v in fairness.items())
    (ROOT / "MODEL_CARD.md").write_text(f"""# Model Card: Voices of the City topic router

**Model.** Multilingual sentence embeddings + logistic regression, 7 topics.
**Intended use.** Suggest a queue for a hotline message in en, ru, kk, tr, de. A human decides.
**Out of scope.** Urgency or emergency detection, decisions about a person, other languages, mixed-language or slang-heavy text.
**Data.** SIB-200 (translated news/wiki sentences, 7 topics). It is NOT real citizen messages.

**Test accuracy:** {acc:.3f} (95% bootstrap intervals below)

| Language | Accuracy [95% CI] |
|---|---|
{rows}

| Fairness gap (max - min over languages) | Value [95% CI] |
|---|---|
{gaps}

**Mitigation.** Per-language mean centering; alpha chosen on dev = {alpha}. The API needs `lang` to apply it.
**Limitations.** Translated text is cleaner than real messages; small test set (204 sentences per language); labels come from English and are copied to translations.
**Risks.** A misrouted health message is delayed. Keep a manual queue for low-confidence predictions (< 0.5).
**Monitoring.** PSI and KS on confidence and novelty, see README. Retrain or roll back on alert.
""", encoding="utf-8")


if __name__ == "__main__":
    main()
