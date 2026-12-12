"""Stage 4: PSI + KS drift check, and a simulation of new slang and a new topic."""
import joblib
import numpy as np
from scipy.stats import ks_2samp

from .common import ART, load_data, save_json
from .train import scores

SLANG = ["кринж", "имба", "вайб", "чилл", "рофл", "bruh", "sus", "no cap", "ауф", "жиза"]
NEW_TOPIC = [
    "The scooter sharing app blocked my account and charged me twice",
    "Электросамокаты бросают прямо на тротуаре, пройти невозможно",
    "Самокат қосымшасы ақшамды екі рет алып қойды",
    "Kiralık scooterlar kaldırımda duruyor, yürüyemiyoruz",
    "Die Leihroller blockieren wieder den ganzen Gehweg",
    "Crypto ATM near the metro swallowed my cash",
    "Дрон постоянно летает под окнами по ночам",
    "Доставщики на электровелосипедах гоняют по двору",
]


def psi(ref, new, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1]
    a, b = [np.bincount(np.searchsorted(edges, v), minlength=bins) / len(v) for v in (ref, new)]
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def check(ref, new):
    out = {}
    for k in ref:
        p, ks = psi(ref[k], new[k]), ks_2samp(ref[k], new[k])
        out[k] = {"psi": p, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                  "alert": bool(p > 0.2 and ks.pvalue < 0.01)}
    return out


def main():
    model = joblib.load(ART / "model.joblib")
    df = load_data()
    dev = df[df.split == "dev"]
    rng = np.random.default_rng(0)

    def slangify(t):
        w = t.split()
        for _ in range(max(2, len(w) // 3)):
            w.insert(rng.integers(0, len(w) + 1), str(rng.choice(SLANG)))
        return " ".join(w[: max(6, len(w) // 2)])

    new_topic = NEW_TOPIC * 40  # ponytail: hand-written templates; use real tickets when available
    streams = {"no_drift (dev split)": (dev.text.tolist(), dev.lang.tolist()),
               "new_slang": ([slangify(t) for t in dev.text], dev.lang.tolist()),
               "new_topic": (new_topic, [None] * len(new_topic))}
    out = {}
    for name, (texts, lang) in streams.items():
        _, conf, nov = scores(model, model["encoder"](texts), lang)
        out[name] = check(model["reference"], {"confidence": conf, "novelty": nov})
    save_json("drift", out)


if __name__ == "__main__":
    main()
