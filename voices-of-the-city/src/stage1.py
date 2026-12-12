"""Stage 1: EDA, clustering, dimensionality reduction, stability, null model."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (adjusted_rand_score as ari, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score as nmi,
                             silhouette_score)

from .common import FIG, SEEDS, prepare, save_json, seed_all

KS = range(2, 16)


def km(x, k, seed=0):
    return KMeans(k, n_init=4, random_state=seed).fit_predict(x)


def choose_k(x):
    rows = []
    for k in KS:
        lab = km(x, k)
        rows.append({"k": k, "silhouette": silhouette_score(x, lab),
                     "davies_bouldin": davies_bouldin_score(x, lab),
                     "calinski_harabasz": calinski_harabasz_score(x, lab),
                     "stability_ari": stability(x, k, n=5)[0]})
    t = pd.DataFrame(rows)
    votes = {"silhouette": t.k[t.silhouette.idxmax()], "davies_bouldin": t.k[t.davies_bouldin.idxmin()],
             "calinski_harabasz": t.k[t.calinski_harabasz.idxmax()],
             "stability_ari": t.k[t.stability_ari.idxmax()]}
    votes = {m: int(k) for m, k in votes.items()}
    return t, votes, int(np.median(list(votes.values())))


def stability(x, k, n=20):
    """ARI between the full-data clustering and models refitted on bootstrap samples."""
    ref = km(x, k)
    rng = np.random.default_rng(0)
    scores = []
    for b in range(n):
        idx = rng.integers(0, len(x), len(x))
        model = KMeans(k, n_init=4, random_state=b).fit(x[idx])
        scores.append(ari(ref, model.predict(x)))
    return float(np.mean(scores)), float(np.std(scores))


def profiles(df, x, lab):
    vec = TfidfVectorizer(max_features=20000, token_pattern=r"(?u)\b\w{4,}\b")
    m = vec.fit_transform(df.text)
    words = np.array(vec.get_feature_names_out())
    out = []
    for c in np.unique(lab):
        i = np.where(lab == c)[0]
        d = df.iloc[i]
        top = words[np.argsort(np.asarray(m[i].mean(0) - m.mean(0)).ravel())[::-1][:8]]
        rep = i[np.argmax(x[i] @ x[i].mean(0))]
        out.append({"cluster": int(c), "size": len(i), "top_words": ", ".join(top),
                    "language": d.lang.value_counts(normalize=True).round(2).head(3).to_dict(),
                    "topic": d.topic.value_counts(normalize=True).round(2).head(3).to_dict(),
                    "representative": df.text.iloc[rep]})
    return out


def main():
    seed_all()
    FIG.mkdir(parents=True, exist_ok=True)
    df, x, _ = prepare()
    lengths = df.text.str.len()
    eda = {"rows": len(df), "unique_sentences": int(df.index_id.nunique()),
           "per_language": df.lang.value_counts().to_dict(),
           "per_topic": df.topic.value_counts().to_dict(),
           "median_chars": lengths.groupby(df.lang).median().to_dict(),
           "duplicates": int(df.duplicated(["text", "lang"]).sum())}
    pd.crosstab(df.lang, df.topic).plot.barh(stacked=True, figsize=(8, 3.5))
    plt.legend(fontsize=7, bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig(FIG / "eda.png", dpi=150)
    plt.close()

    spaces = {"raw": x, "pca50": PCA(50, random_state=0).fit_transform(x),
              "umap10": umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0,
                                  metric="cosine", random_state=0).fit_transform(x)}
    comparison, chosen = [], {}
    for name, z in spaces.items():
        table, votes, k = choose_k(z)
        chosen[name] = {"votes": votes, "k": k, "table": table.to_dict("records")}
        for method in ("kmeans", "agglomerative"):
            lab = km(z, k) if method == "kmeans" else AgglomerativeClustering(k).fit_predict(z)
            comparison.append({"space": name, "method": method, "k": k,
                               "silhouette": silhouette_score(z, lab),
                               "nmi_language": nmi(df.lang, lab), "nmi_topic": nmi(df.topic, lab)})
    # NMI at k = number of languages / topics, mean and std over seeds
    fixed = []
    for name, z in spaces.items():
        for k in (df.lang.nunique(), df.topic.nunique()):
            labs = [km(z, k, s) for s in SEEDS]
            row = {"space": name, "k": k}
            for col in ("lang", "topic"):
                v = [nmi(df[col], lb) for lb in labs]
                row[f"nmi_{col}"] = f"{np.mean(v):.3f} ± {np.std(v):.3f}"
            fixed.append(row)

    k = chosen["umap10"]["k"]
    lab = km(spaces["umap10"], k)
    stab = stability(spaces["umap10"], k)

    # Null model: shuffle every raw dimension independently -> no joint structure left.
    # A second null keeps the covariance (one Gaussian blob) and runs the same UMAP pipeline.
    rng = np.random.default_rng(0)
    nulls = {"shuffled": np.column_stack([rng.permutation(c) for c in x.T]),
             "gaussian": rng.multivariate_normal(x.mean(0), np.cov(x.T), len(x))}
    null = {}
    for name, n in nulls.items():
        z = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, random_state=0).fit_transform(n)
        nl = km(z, k)
        null[name] = {"silhouette_umap": silhouette_score(z, nl), "stability_umap": stability(z, k)[0],
                      "silhouette_raw": silhouette_score(n, km(n, k))}
    null["real"] = {"silhouette_umap": silhouette_score(spaces["umap10"], lab),
                    "stability_umap": stab[0], "silhouette_raw": silhouette_score(x, km(x, k))}

    two = {"PCA": PCA(2, random_state=0).fit_transform(x),
           "UMAP": umap.UMAP(random_state=0, metric="cosine").fit_transform(x)}
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.5))
    for row, (name, z) in zip(ax, two.items()):
        for a, (title, col) in zip(row, [("language", df.lang), ("topic", df.topic), ("cluster", lab)]):
            a.scatter(*z.T, c=pd.factorize(col)[0], s=2, cmap="tab20")
            a.set_title(f"{name}: {title}")
            a.set_xticks([])
            a.set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG / "clusters.png", dpi=150)
    plt.close()

    save_json("stage1", {"eda": eda, "choice": chosen, "comparison": comparison, "fixed_k": fixed,
                         "final_k": k, "stability_20_bootstrap": {"mean": stab[0], "std": stab[1]},
                         "profiles": profiles(df, x, lab), "null_model": null})


if __name__ == "__main__":
    main()
