"""Data loading, text encoder, shared helpers. Everything else imports from here."""
import json
import os
import random
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, ART, OUT = ROOT / "data", ROOT / "artifacts", ROOT / "results"
FIG = OUT / "figures"
LANGS = {"eng_Latn": "en", "rus_Cyrl": "ru", "kaz_Cyrl": "kk", "tur_Latn": "tr", "deu_Latn": "de"}
COMMIT = "efad32e0fc601cfbfdf5ca80672f29697f6f401f"  # pinned SIB-200 revision
URL = "https://raw.githubusercontent.com/dadelani/sib-200/{}/data/annotated/{}/{}.tsv"
# "tfidf" = offline baseline for tests/CI; any sentence-transformers name otherwise
ENCODER = os.getenv("ENCODER", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
SEEDS = [0, 1, 2, 3, 4]


def seed_all(s=0):
    random.seed(s)
    np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s)
    except ImportError:
        pass


def load_data() -> pd.DataFrame:
    """SIB-200: the same sentences in every language, 7 topic labels, official splits."""
    frames = []
    for code, lang in LANGS.items():
        for split in ("train", "dev", "test"):
            path = DATA / f"{code}_{split}.tsv"
            if not path.exists():
                DATA.mkdir(exist_ok=True)
                urllib.request.urlretrieve(URL.format(COMMIT, code, split), path)
            df = pd.read_csv(path, sep="\t", quoting=3)
            frames.append(df.assign(lang=lang, split=split))
    return pd.concat(frames, ignore_index=True).rename(columns={"category": "topic"})


class Encoder:
    def __init__(self, name=ENCODER, fit_texts=None):
        self.name, self._st = name, None
        if name == "tfidf":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import make_pipeline
            fit_texts = list(fit_texts)
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=30000)
            dim = min(256, len(fit_texts) - 1)
            self.pipe = make_pipeline(vec, TruncatedSVD(dim, random_state=0)).fit(fit_texts)

    def __call__(self, texts) -> np.ndarray:
        if self.name == "tfidf":
            x = self.pipe.transform(list(texts))
        else:
            if self._st is None:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.name, device="cpu")
            x = self._st.encode(list(texts), batch_size=64, show_progress_bar=False)
        x = np.asarray(x, dtype=np.float32)
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)

    def __getstate__(self):  # never pickle the neural model, reload it by name
        return {**self.__dict__, "_st": None}


def prepare():
    df = load_data()
    enc = Encoder(fit_texts=df.loc[df.split == "train", "text"])
    return df, enc(df.text), enc


def save_json(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
