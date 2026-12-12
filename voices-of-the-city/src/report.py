"""Builds report/report.pdf from results/*.json, so every number is reproducible."""
import json
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

from .common import ENCODER, FIG, OUT, ROOT

fonts = matplotlib.get_data_path() + "/fonts/ttf/"  # DejaVu: Cyrillic + Kazakh letters
pdfmetrics.registerFont(TTFont("DV", fonts + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", fonts + "DejaVuSans-Bold.ttf"))
S = getSampleStyleSheet()
for st in S.byName.values():
    st.fontName = "DVB" if st.name.startswith(("Title", "Heading")) else "DV"
story = []


def H(t):
    story.append(Paragraph(t, S["Heading2"]))


def P(t):
    story.append(Paragraph(escape(t), S["BodyText"]))


def T(rows):
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.3f}"
        if isinstance(v, dict) and "lo" in v:
            return f"{v['value']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"
        if isinstance(v, dict):
            return ", ".join(f"{k} {x}" for k, x in v.items())
        return str(v)

    small = S["BodyText"].clone("s", fontSize=7, leading=9)
    keys = list(rows[0])
    data = [[Paragraph(escape(k), small) for k in keys]]
    data += [[Paragraph(escape(fmt(r[k])), small) for k in keys] for r in rows]
    story.append(Table(data, repeatRows=1, style=[("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                                                  ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(Spacer(1, 8))


def F(name):
    img = Image(str(FIG / name))
    scale = 480 / img.imageWidth
    img.drawWidth, img.drawHeight = 480, img.imageHeight * scale
    story.append(img)


def main():
    r = {n: json.loads((OUT / f"{n}.json").read_text(encoding="utf-8"))
         for n in ("stage1", "stage2", "stage3", "drift")}
    s1, s2, s3, dr = r.values()
    story.append(Paragraph("Voices of the City: routing multilingual citizen messages", S["Title"]))
    P(f"Machine Learning II, RK2, Project 3. Author: ______. Encoder: {ENCODER}.")
    H("1. Problem and thesis")
    P("A hotline receives messages in several languages and staff cannot read them all. We look for topics "
      "without labels, then build and audit a router. Thesis: in multilingual text, clusters capture "
      "language before meaning.")
    H("2. Data")
    e = s1["eda"]
    P(f"SIB-200 (Adelani et al.), pinned GitHub revision: {e['rows']} rows, {e['unique_sentences']} sentences "
      f"translated into en, ru, kk, tr, de; 7 topics; official train/dev/test split by sentence, so no "
      f"translation of a test sentence is in training. Duplicates: {e['duplicates']}. It is a public proxy, "
      "not real hotline traffic.")
    T([{"language": k, "rows": v, "median characters": float(e["median_chars"][k])}
       for k, v in e["per_language"].items()])
    F("eda.png")
    H("3. Methods")
    P("Unit-normalised sentence embeddings. PCA(50) and UMAP(10) against raw vectors; KMeans and Ward "
      "agglomerative. k by silhouette, Davies-Bouldin, Calinski-Harabasz and bootstrap stability (median of "
      "votes). Conditional VAE and conditional WGAN-GP (MLP, 32-d noise, 5 seeds). Router: logistic "
      "regression. Uncertainty: std over seeds, or 95% bootstrap over sentence ids.")

    H("4. Stage 1: clustering")
    T([{"space": k, **v["votes"], "chosen": v["k"]} for k, v in s1["choice"].items()])
    T(s1["comparison"])
    P("Mutual information at k = number of languages (5) and topics (7), mean ± std over 5 seeds:")
    T(s1["fixed_k"])
    five = [x for x in s1["fixed_k"] if x["k"] == 5 and x["space"] == "umap10"][0]
    lang, topic = (float(five[c].split()[0]) for c in ("nmi_lang", "nmi_topic"))
    P(f"Verdict on the thesis (UMAP, k=5): NMI with language {lang:.3f}, with topic {topic:.3f}. "
      + ("Clusters follow language more than topic: the thesis holds for this encoder." if lang > topic else
         "Clusters follow topic more than language: the thesis is NOT supported for this encoder."))
    st = s1["stability_20_bootstrap"]
    P(f"Stability over 20 bootstrap samples at k={s1['final_k']}: ARI {st['mean']:.3f} ± {st['std']:.3f}.")
    F("clusters.png")
    P("t-SNE/UMAP distances between far-apart islands and island sizes should not be interpreted.")
    P("Cluster profiles:")
    T([{k: p[k] for k in ("cluster", "size", "language", "topic", "top_words", "representative")}
       for p in s1["profiles"]])
    H("Null model (the trap)")
    T([{"data": k, **v} for k, v in s1["null_model"].items()])
    P("'shuffled' destroys all dependence between dimensions, 'gaussian' is one blob with the real covariance. "
      "Where their UMAP scores approach the real ones, a good-looking cluster picture means nothing.")

    H("5. Stage 2: generative models")
    T([{"metric": k, "cVAE": s2["vae"][k], "cWGAN-GP": s2["gan"][k]} for k in s2["vae"]])
    P(f"Reference: train-real/test-real macro-F1 {s2['train_real_test_real_f1']:.3f}; Frechet distance between "
      f"real train and real test {s2['frechet_real_train_vs_test']:.3f} (noise floor). Mode collapse: 20 real "
      "KMeans modes; a mode is covered if it gets at least 25% of its real share. closer_to_train_share near 0.5 "
      "means no sign of memorisation; this check cannot prove privacy.")
    P("Beta sweep (VAE):")
    T(s2["beta_sweep"])
    F("latent.png")
    P("Latent interpolation between two sentences of one topic (nearest real neighbours):")
    for i, t in enumerate(s2["interpolation"]):
        P(f"{i}. {t}")
    P("Nearest real sentence to one synthetic embedding per topic:")
    T([{"condition": k, "cVAE": s2["retrieval"]["vae"][k], "cWGAN-GP": s2["retrieval"]["gan"][k]}
       for k in s2["retrieval"]["vae"]])

    H("6. Stage 3: bias")
    P("Test accuracy by language with 95% bootstrap intervals:")
    T([{"language": k, "accuracy": v} for k, v in s3["per_language_accuracy"].items()])
    T([{"fairness metric": k, "baseline": v, "mitigated": s3["mitigated_fairness"][k]}
       for k, v in s3["fairness"].items()])
    worst = min(s3["per_language_accuracy"], key=lambda k: s3["per_language_accuracy"][k]["value"])
    px = s3["proxy"]
    P(f"Worst served language: {worst}. Proxy: language is predicted from the embedding with accuracy "
      f"{px['language_from_embedding_acc']:.3f} (chance {px['chance_language']:.2f}) and script with "
      f"{px['script_from_embedding_acc']:.3f}, so removing the language field does not remove language.")
    P("Intersection language x message length:")
    T(s3["intersectional"])
    P(f"Mitigation: language-mean centering, alpha chosen on dev = {s3['alpha_chosen_on_dev']}.")
    T([c for c in s3["tradeoff"] if c["split"] == "test"])
    F("tradeoff.png")

    H("7. Stage 4: deployment and drift")
    P("FastAPI (/predict, /health) with Pydantic validation, Docker, pytest, GitHub Actions, MLflow. Alert when "
      "PSI > 0.2 and KS p < 0.01. Low confidence goes to a human. Rollback: redeploy the previous image tag.")
    T([{"stream": s, "score": k, **v} for s, d in dr.items() for k, v in d.items()])
    P("The simulated slang and new-topic streams are synthetic. PSI measures input/score drift, not concept "
      "drift: the latter needs fresh labels.")

    H("8. Limitations")
    P("Translated, edited sentences instead of real messages; no code-switching or typos; 204 test sentences "
      "per language; topic labels copied across translations; small MLP generators working on embeddings, "
      "not text; one encoder per run.")
    story.append(PageBreak())
    for title, file in (("9. Case study: Microsoft Tay", "case_tay.md"),
                        ("10. My project in 2030", "essay_2030.md")):
        H(title)
        for para in (ROOT / "docs" / file).read_text(encoding="utf-8").split("\n\n"):
            P(para)
    H("AI assistance")
    P("Claude (Anthropic) was used to draft code and text. State here what you changed and checked yourself.")
    (ROOT / "report").mkdir(exist_ok=True)
    SimpleDocTemplate(str(ROOT / "report" / "report.pdf"), pagesize=A4, leftMargin=45, rightMargin=45,
                      topMargin=40, bottomMargin=40).build(story)


if __name__ == "__main__":
    main()
